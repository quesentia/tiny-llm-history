"""Unified MPS/CUDA/CPU training harness for Act I architectural comparisons.

Guarantees apples-to-apples fairness across all model eras:
  - Identical deterministic token stream for a given seed & dataset
  - Identical optimizer, schedule, warmup, gradient clipping, and token budget
  - Exact validation bits-per-byte (val_bpb) overall + per domain (narrative/educational)
  - Structured JSONL logs, summary JSON, checkpoints, and autoresearch-style TSV ledger

Usage:
    uv run python train.py --model gpt2  --preset small --data-dir data/processed/en_small
    uv run python train.py --model llama --preset small --data-dir data/processed/en_small
    uv run python train.py --model moe   --preset small --data-dir data/processed/en_small
    uv run python train.py --model moe   --preset small --max-steps 5 --eval-batches 4  # smoke test
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from tokenizers import Tokenizer
import torch
import torch.nn as nn

from models import MODEL_REGISTRY, build_model
from models.common import (
    ModelConfig,
    autocast_context,
    get_autocast_dtype,
    get_device,
    get_memory_mb,
    reset_peak_memory,
    sync_device,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DeterministicShardLoader:
    """Draws deterministic, non-overlapping random-offset sequences from a uint16 .bin shard.

    Because the RNG state depends only on `seed` (never on model internals),
    every model era sees the exact same token batches in the exact same order.
    """

    def __init__(self, bin_path: Path, seq_len: int, batch_size: int, seed: int) -> None:
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.n_chunks = (len(self.data) - 1) // seq_len
        assert self.n_chunks >= batch_size, (
            f"Shard {bin_path} has only {self.n_chunks} chunks of len {seq_len} (need >= {batch_size})"
        )
        self.rng = np.random.default_rng(seed)
        self._order = self.rng.permutation(self.n_chunks)
        self._cursor = 0

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cursor + self.batch_size > self.n_chunks:
            self._order = self.rng.permutation(self.n_chunks)
            self._cursor = 0
        chunk_ids = self._order[self._cursor : self._cursor + self.batch_size]
        self._cursor += self.batch_size

        starts = chunk_ids * self.seq_len
        x_np = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y_np = np.stack([self.data[s + 1 : s + self.seq_len + 1] for s in starts]).astype(np.int64)
        return torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)


@torch.no_grad()
def evaluate_shard(
    model: nn.Module,
    bin_path: Path,
    byte_lut: torch.Tensor,
    seq_len: int,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    autocast_dtype: torch.dtype,
) -> dict[str, float]:
    """Compute exact validation cross-entropy (nats) and bits-per-byte (val_bpb)."""
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n_chunks = (len(data) - 1) // seq_len
    n_batches = min(max_batches, n_chunks // batch_size)
    assert n_batches >= 1, f"Validation shard {bin_path} too small for batch_size={batch_size}, seq_len={seq_len}"

    # Deterministic evenly spaced chunks covering the whole validation shard
    total_chunks_needed = n_batches * batch_size
    stride = max(n_chunks // total_chunks_needed, 1)
    chunk_indices = np.arange(0, total_chunks_needed * stride, stride)[:total_chunks_needed]

    was_training = model.training
    model.eval()
    total_nats = 0.0
    total_tokens = 0
    total_bytes = 0.0

    try:
        for b_idx in range(n_batches):
            c_ids = chunk_indices[b_idx * batch_size : (b_idx + 1) * batch_size]
            starts = c_ids * seq_len
            x_np = np.stack([data[s : s + seq_len] for s in starts]).astype(np.int64)
            y_np = np.stack([data[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int64)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)

            with autocast_context(device, autocast_dtype):
                logits, _, _ = model(x)
            # Compute loss in float32 for exact numerical precision
            per_tok_loss = nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="none",
            )
            total_nats += float(per_tok_loss.sum().item())
            total_tokens += int(y.numel())
            total_bytes += float(byte_lut[y].sum().item())
    finally:
        if was_training:
            model.train()

    val_loss = total_nats / max(total_tokens, 1)
    val_bpb = total_nats / (math.log(2.0) * max(total_bytes, 1.0))
    return {"val_loss": val_loss, "val_bpb": val_bpb, "eval_tokens": float(total_tokens)}


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Apply weight decay to 2D+ linear weights only (never norms, biases, or embeddings)."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()

    emb_param_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            for p in module.parameters():
                emb_param_ids.add(id(p))

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and id(p) not in emb_param_ids:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def get_lr(step: int, max_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


def append_experiment_ledger(runs_root: Path, summary: dict) -> None:
    """Append a single tab-separated row to runs/experiments.tsv (autoresearch-style)."""
    ledger = runs_root / "experiments.tsv"
    columns = [
        "run_name",
        "model",
        "preset",
        "active_non_emb_M",
        "total_non_emb_M",
        "kv_B_per_tok",
        "tokens_M",
        "best_val_bpb",
        "val_narrative_bpb",
        "val_educational_bpb",
        "tok_per_sec",
        "peak_mem_mb",
        "wall_s",
    ]
    write_header = not ledger.exists()
    with ledger.open("a", encoding="utf-8") as f:
        if write_header:
            f.write("\t".join(columns) + "\n")
        ps = summary["param_summary"]
        row = [
            summary["run_name"],
            summary["model"],
            summary["preset"],
            f"{ps['active_non_emb_params'] / 1e6:.2f}",
            f"{ps['total_non_emb_params'] / 1e6:.2f}",
            f"{ps['kv_bytes_per_token_bf16']:.0f}",
            f"{summary['tokens_seen'] / 1e6:.2f}",
            f"{summary['best_val_bpb']:.4f}",
            f"{summary.get('final_val_narrative_bpb', float('nan')):.4f}",
            f"{summary.get('final_val_educational_bpb', float('nan')):.4f}",
            f"{summary['mean_tok_per_sec']:.0f}",
            f"{summary['peak_mem_mb']:.1f}",
            f"{summary['wall_seconds']:.1f}",
        ]
        f.write("\t".join(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tiny-llm-history model era")
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY), required=True)
    parser.add_argument("--preset", choices=["small", "large"], default="small")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/en_small"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float32"], default="auto")
    # Training budget & optimization
    parser.add_argument("--total-tokens", type=int, default=32_768_000, help="Total training tokens (~32.8M default)")
    parser.add_argument("--max-steps", type=int, default=None, help="Override total-tokens with exact step count")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    # Logging & evaluation
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--sample-prompt", type=str, default="Once upon a time, a curious")
    parser.add_argument("--no-load-balance", action="store_true", help="Ablation: disable MoE bias load balancing")
    parser.add_argument("--no-engram", action="store_true", help="Ablation: disable Mini-Engram memory in Era 4")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile (recommended on CUDA L4/A100)")
    parser.add_argument("--no-ledger", action="store_true", help="Do not append run to runs/experiments.tsv")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    if args.dtype == "auto":
        autocast_dtype = get_autocast_dtype(device)
    elif args.dtype == "bfloat16":
        autocast_dtype = torch.bfloat16
    else:
        autocast_dtype = torch.float32

    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))
    vocab_size = int(meta["vocab_size"])
    byte_lut = torch.tensor(meta["token_byte_lengths"], dtype=torch.float32, device=device)

    config = ModelConfig.from_preset(
        args.preset,
        vocab_size=vocab_size,
        use_load_balancing=not args.no_load_balance,
        use_engram=not args.no_engram,
    )
    model = build_model(args.model, config).to(device)
    param_summary = model.param_summary()
    raw_model = model
    if args.compile:
        if device.type == "cuda":
            print("Compiling model with torch.compile()...")
            model = torch.compile(model)
        else:
            print(f"Skipping --compile on device={device} (enabled only for CUDA).")

    tokens_per_step = args.batch_size * args.grad_accum * config.seq_len
    max_steps = args.max_steps if args.max_steps is not None else max(args.total_tokens // tokens_per_step, 1)
    warmup_steps = max(int(max_steps * args.warmup_frac), 1)

    run_name = args.run_name or f"{args.model}_{args.preset}_s{args.seed}"
    run_dir = args.runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    print(f"=== Training {run_name} ({param_summary['era']}) ===")
    print(f"Device / dtype    : {device} / {autocast_dtype}")
    print(
        f"Params (non-emb)  : active={param_summary['active_non_emb_params'] / 1e6:.2f}M | "
        f"total={param_summary['total_non_emb_params'] / 1e6:.2f}M | "
        f"all={param_summary['total_params'] / 1e6:.2f}M"
    )
    print(
        f"KV cache (BF16)   : {param_summary['kv_bytes_per_token_bf16']:,.0f} bytes/token "
        f"(FP4 est: {param_summary['kv_bytes_per_token_fp4_est']:,.0f} B/tok)"
    )
    if "encoder_active_params" in param_summary:
        print(
            f"CED + Engram      : enc={param_summary['encoder_active_params'] / 1e6:.2f}M / "
            f"dec={param_summary['decoder_active_params'] / 1e6:.2f}M | "
            f"engram_tables={param_summary['engram_table_params'] / 1e6:.2f}M | "
            f"asymp_kv={param_summary['kv_bytes_per_token_bf16_asymp']:,} B/tok"
        )
    print(
        f"Schedule          : {max_steps:,} steps x {tokens_per_step:,} tok/step = "
        f"{max_steps * tokens_per_step / 1e6:.2f}M tokens (warmup={warmup_steps})"
    )

    loader = DeterministicShardLoader(args.data_dir / "train.bin", config.seq_len, args.batch_size, seed=args.seed)
    val_bin = args.data_dir / "val.bin"
    val_narr_bin = args.data_dir / "val_narrative.bin"
    val_edu_bin = args.data_dir / "val_educational.bin"

    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    best_val_bpb = float("inf")
    peak_mem_mb = 0.0
    total_step_time = 0.0
    timed_tokens = 0
    wall_start = time.perf_counter()
    reset_peak_memory(device)

    final_val: dict[str, float] = {}
    final_val_narr: dict[str, float] = {}
    final_val_edu: dict[str, float] = {}

    with metrics_path.open("w", encoding="utf-8") as mf:
        for step in range(1, max_steps + 1):
            lr = get_lr(step - 1, max_steps, args.lr, args.min_lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            sync_device(device)
            t0 = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0

            for _ in range(args.grad_accum):
                x, y = loader.next_batch(device)
                with autocast_context(device, autocast_dtype):
                    _, loss, _ = model(x, targets=y)
                    assert loss is not None
                    scaled_loss = loss / args.grad_accum
                scaled_loss.backward()
                loss_accum += float(loss.detach().item()) / args.grad_accum

            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
            optimizer.step()
            raw_model.update_moe_biases()

            sync_device(device)
            dt = time.perf_counter() - t0
            mem_mb = get_memory_mb(device)
            peak_mem_mb = max(peak_mem_mb, mem_mb)

            # Skip step 1 in throughput average (warm-up / Metal kernel compilation)
            if step > 1 or max_steps == 1:
                total_step_time += dt
                timed_tokens += tokens_per_step

            tokens_seen = step * tokens_per_step
            tok_per_sec = tokens_per_step / max(dt, 1e-6)

            is_eval_step = (step == 1) or (step % args.eval_every == 0) or (step == max_steps)
            is_log_step = is_eval_step or (step % args.log_every == 0)

            record: dict = {
                "step": step,
                "tokens_seen": tokens_seen,
                "train_loss": round(loss_accum, 5),
                "lr": round(lr, 7),
                "grad_norm": round(grad_norm, 4),
                "step_ms": round(dt * 1000.0, 2),
                "tok_per_sec": round(tok_per_sec, 1),
                "mem_mb": round(mem_mb, 1),
                **raw_model.get_aux_metrics(),
            }

            if is_eval_step:
                val_metrics = evaluate_shard(
                    model, val_bin, byte_lut, config.seq_len, args.batch_size,
                    args.eval_batches, device, autocast_dtype,
                )
                record["val_loss"] = round(val_metrics["val_loss"], 5)
                record["val_bpb"] = round(val_metrics["val_bpb"], 5)
                final_val = val_metrics

                if val_narr_bin.exists() and (step == max_steps or step % (args.eval_every * 2) == 0):
                    final_val_narr = evaluate_shard(
                        model, val_narr_bin, byte_lut, config.seq_len, args.batch_size,
                        max(args.eval_batches // 2, 1), device, autocast_dtype,
                    )
                    record["val_narrative_bpb"] = round(final_val_narr["val_bpb"], 5)
                if val_edu_bin.exists() and (step == max_steps or step % (args.eval_every * 2) == 0):
                    final_val_edu = evaluate_shard(
                        model, val_edu_bin, byte_lut, config.seq_len, args.batch_size,
                        max(args.eval_batches // 2, 1), device, autocast_dtype,
                    )
                    record["val_educational_bpb"] = round(final_val_edu["val_bpb"], 5)

                if val_metrics["val_bpb"] < best_val_bpb:
                    best_val_bpb = val_metrics["val_bpb"]
                    torch.save(
                        {
                            "model_name": args.model,
                            "config": asdict(config),
                            "model_state_dict": raw_model.state_dict(),
                            "step": step,
                            "tokens_seen": tokens_seen,
                            "val_bpb": best_val_bpb,
                        },
                        run_dir / "best.pt",
                    )

            if is_log_step:
                mf.write(json.dumps(record) + "\n")
                mf.flush()
                val_str = f" | val_bpb={record['val_bpb']:.4f}" if "val_bpb" in record else ""
                aux_str = ""
                if "moe_load_cv" in record:
                    aux_str += f" | moe_cv={record['moe_load_cv']:.3f}"
                if "engram_gate_mean" in record:
                    aux_str += f" | eng_g={record['engram_gate_mean']:.3f}"
                print(
                    f"step {step:>5}/{max_steps} | tok={tokens_seen / 1e6:>5.2f}M | "
                    f"loss={loss_accum:.4f}{val_str} | {tok_per_sec:>6.0f} tok/s | "
                    f"mem={mem_mb:>6.1f} MB{aux_str}"
                )

    wall_seconds = time.perf_counter() - wall_start
    mean_tok_per_sec = timed_tokens / max(total_step_time, 1e-6)

    # Generate a qualitative sample from the final model
    sample_text = ""
    tok_path = args.data_dir / "tokenizer.json"
    if tok_path.exists():
        tokenizer = Tokenizer.from_file(str(tok_path))
        prompt_ids = tokenizer.encode(args.sample_prompt, add_special_tokens=False).ids
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out_ids = raw_model.generate(
            idx, max_new_tokens=64, temperature=0.8, top_k=40, eos_token_id=meta["eos_token_id"]
        )[0].tolist()
        sample_text = tokenizer.decode(out_ids, skip_special_tokens=True)

    torch.save(
        {
            "model_name": args.model,
            "config": asdict(config),
            "model_state_dict": raw_model.state_dict(),
            "step": max_steps,
            "tokens_seen": max_steps * tokens_per_step,
            "val_bpb": final_val.get("val_bpb", float("nan")),
        },
        run_dir / "final.pt",
    )

    summary = {
        "run_name": run_name,
        "model": args.model,
        "preset": args.preset,
        "device": str(device),
        "autocast_dtype": str(autocast_dtype),
        "seed": args.seed,
        "config": asdict(config),
        "param_summary": param_summary,
        "steps": max_steps,
        "tokens_seen": max_steps * tokens_per_step,
        "best_val_bpb": round(best_val_bpb, 5),
        "final_val_bpb": round(final_val.get("val_bpb", float("nan")), 5),
        "final_val_loss": round(final_val.get("val_loss", float("nan")), 5),
        "final_val_narrative_bpb": round(final_val_narr.get("val_bpb", float("nan")), 5),
        "final_val_educational_bpb": round(final_val_edu.get("val_bpb", float("nan")), 5),
        "mean_tok_per_sec": round(mean_tok_per_sec, 1),
        "peak_mem_mb": round(peak_mem_mb, 1),
        "wall_seconds": round(wall_seconds, 2),
        "aux_metrics": raw_model.get_aux_metrics(),
        "sample_prompt": args.sample_prompt,
        "sample_output": sample_text,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not args.no_ledger:
        append_experiment_ledger(args.runs_dir, summary)

    print("\n=== Run Complete ===")
    print(f"Best val_bpb      : {summary['best_val_bpb']:.4f} (final={summary['final_val_bpb']:.4f})")
    if final_val_narr and final_val_edu:
        print(
            f"Domain val_bpb    : narrative={summary['final_val_narrative_bpb']:.4f} | "
            f"educational={summary['final_val_educational_bpb']:.4f}"
        )
    print(f"Throughput / Mem  : {summary['mean_tok_per_sec']:,.0f} tok/s | peak {summary['peak_mem_mb']:.1f} MB | {wall_seconds:.1f}s")
    if sample_text:
        print(f"Sample            : {sample_text!r}")


if __name__ == "__main__":
    main()
