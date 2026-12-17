"""Side-by-side evaluation, KV-cache profiling, agent latency benchmark & sample generation.

Measures every architectural & quality metric required for Act I slides:
  1. KV-cache scaling curve across seq_len = [256, 512, 2048, 8192] (BF16 + FP4 est)
     plus live measured KVCache bytes at seq_len = 256 and 512
  2. Agent-workload prefill vs. decode latency (long prompt + short KV-cached decode)
  3. Validation val_bpb (overall, narrative, educational) on all trained checkpoints
  4. MoE per-expert load distribution on validation data (balanced vs. unbalanced)
  5. Qualitative side-by-side sample generations on shared presentation prompts

Usage:
    # Profile all 4 architectures right away (even before full training):
    uv run python eval/benchmark.py --preset small --profile-only

    # Full evaluation on trained checkpoints in runs/:
    uv run python eval/benchmark.py --preset small --runs-dir runs --data-dir data/processed/en_small
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from tokenizers import Tokenizer
import torch

from models import MODEL_REGISTRY, build_model
from models.common import (
    BaseLanguageModel,
    ModelConfig,
    autocast_context,
    get_autocast_dtype,
    get_device,
    get_memory_mb,
    reset_peak_memory,
    sync_device,
)
from train import evaluate_shard

ERA_ORDER = ["gpt2", "llama", "moe", "deepseek_flash"]
KV_SEQ_LENS = [256, 512, 2048, 8192]

SAMPLE_PROMPTS: list[dict[str, str]] = [
    {"id": "narrative", "label": "Narrative Prose", "prompt": "Once upon a time, a curious little fox"},
    {"id": "factual", "label": "Factual / Science", "prompt": "The solar system consists of the Sun and"},
    {"id": "mechanism", "label": "Explanatory Text", "prompt": "Water boils when it is heated to"},
]


def load_checkpoint_model(ckpt_path: Path, device: torch.device) -> tuple[str, BaseLanguageModel, dict]:
    """Load a trained era model from a best.pt / final.pt checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_name = ckpt["model_name"]
    cfg = ModelConfig(**ckpt["config"])
    model = build_model(model_name, cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()
    return model_name, model, ckpt


def profile_kv_scaling(models_map: dict[str, BaseLanguageModel], device: torch.device) -> dict[str, Any]:
    """Compute analytical KV-cache scaling across seq_lens + verify live measured KV bytes."""
    scaling: dict[str, Any] = {"seq_lens": KV_SEQ_LENS, "models": {}}

    for name, model in models_map.items():
        per_len: dict[str, Any] = {}
        for seq_len in KV_SEQ_LENS:
            bf16_bpt = model.kv_cache_bytes_per_token(bytes_per_elem=2, seq_len=seq_len)
            fp4_bpt = bf16_bpt / 4.0
            total_mb_b1 = bf16_bpt * seq_len / (1024 * 1024)
            total_mb_b16 = total_mb_b1 * 16
            per_len[str(seq_len)] = {
                "bf16_bytes_per_tok": round(bf16_bpt, 2),
                "fp4_est_bytes_per_tok": round(fp4_bpt, 2),
                "total_mb_b1_bf16": round(total_mb_b1, 4),
                "total_mb_b16_bf16": round(total_mb_b16, 3),
                "total_mb_b16_fp4_est": round(total_mb_b16 / 4.0, 3),
            }

        # Live measured KV cache check at seq_len=min(512, config.seq_len) in fp32 (4B/elem)
        probe_len = min(512, model.config.seq_len)
        with torch.no_grad():
            x = torch.randint(0, model.config.vocab_size, (1, probe_len), device=device)
            _, _, cache = model(x, use_cache=True)
            assert cache is not None
            measured_bpt_fp32 = cache.measured_bytes_per_token()
            analytical_bpt_fp32 = model.kv_cache_bytes_per_token(bytes_per_elem=4, seq_len=probe_len)
            assert abs(measured_bpt_fp32 - analytical_bpt_fp32) < 1e-4, (
                f"{name}: measured KV ({measured_bpt_fp32}) != analytical ({analytical_bpt_fp32})"
            )

        scaling["models"][name] = {
            "era": model.era_name,
            "by_seq_len": per_len,
            "verified_measured_seq_len": probe_len,
            "verified_measured_bf16_equiv_bpt": round(measured_bpt_fp32 / 2.0, 2),
        }
    return scaling


@torch.no_grad()
def profile_agent_prefill_decode(
    models_map: dict[str, BaseLanguageModel],
    device: torch.device,
    autocast_dtype: torch.dtype,
    prompt_len: int = 384,
    decode_steps: int = 64,
    batch_size: int = 1,
    repeats: int = 3,
) -> dict[str, Any]:
    """Benchmark long-prompt prefill vs. short autoregressive decode (agentic workload)."""
    results: dict[str, Any] = {
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "batch_size": batch_size,
        "device": str(device),
        "dtype": str(autocast_dtype),
        "models": {},
    }

    for name, model in models_map.items():
        model.eval()
        eff_prompt = min(prompt_len, model.config.seq_len - decode_steps)
        x_prompt = torch.randint(0, model.config.vocab_size, (batch_size, eff_prompt), device=device)

        # Warmup pass (kernel compilation / Metal cache warmup)
        with autocast_context(device, autocast_dtype):
            logits, _, cache = model(x_prompt, use_cache=True)
            tok = logits[:, -1:, :].argmax(dim=-1)
            for _ in range(4):
                logits, _, cache = model(tok, kv_cache=cache, use_cache=True)
                tok = logits[:, -1:, :].argmax(dim=-1)
        sync_device(device)

        prefill_times: list[float] = []
        decode_times: list[float] = []
        kv_bytes_final = 0
        reset_peak_memory(device)

        for _ in range(repeats):
            # 1) Prefill timing
            sync_device(device)
            t0 = time.perf_counter()
            with autocast_context(device, autocast_dtype):
                logits, _, cache = model(x_prompt, use_cache=True)
            sync_device(device)
            prefill_times.append(time.perf_counter() - t0)

            # 2) Incremental decode timing
            tok = logits[:, -1:, :].argmax(dim=-1)
            sync_device(device)
            t1 = time.perf_counter()
            with autocast_context(device, autocast_dtype):
                for _ in range(decode_steps):
                    logits, _, cache = model(tok, kv_cache=cache, use_cache=True)
                    tok = logits[:, -1:, :].argmax(dim=-1)
            sync_device(device)
            decode_times.append(time.perf_counter() - t1)
            assert cache is not None
            kv_bytes_final = cache.measured_bytes()

        peak_mem = get_memory_mb(device)
        med_prefill = float(np.median(prefill_times))
        med_decode = float(np.median(decode_times))

        results["models"][name] = {
            "era": model.era_name,
            "prefill_ms": round(med_prefill * 1000.0, 2),
            "prefill_tok_per_sec": round((batch_size * eff_prompt) / max(med_prefill, 1e-9), 1),
            "decode_total_ms": round(med_decode * 1000.0, 2),
            "decode_ms_per_tok": round((med_decode * 1000.0) / max(decode_steps, 1), 3),
            "decode_tok_per_sec": round((batch_size * decode_steps) / max(med_decode, 1e-9), 1),
            "kv_cache_kb_measured": round(kv_bytes_final / 1024.0, 2),
            "peak_mem_mb": round(peak_mem, 1),
        }
    return results


@torch.no_grad()
def extract_moe_expert_loads(
    model: BaseLanguageModel,
    val_bin: Path,
    seq_len: int,
    device: torch.device,
    autocast_dtype: torch.dtype,
    n_batches: int = 8,
    batch_size: int = 8,
) -> dict[str, Any] | None:
    """Measure per-layer, per-expert routing load distribution over validation batches."""
    if not hasattr(model, "blocks") or not hasattr(model.blocks[0], "moe"):
        return None

    data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    n_layers = len(model.blocks)
    n_routed = model.blocks[0].moe.n_routed
    accum = torch.zeros((n_layers, n_routed), dtype=torch.float64)

    model.eval()
    for b_idx in range(n_batches):
        starts = np.arange(b_idx * batch_size, (b_idx + 1) * batch_size) * seq_len
        if starts[-1] + seq_len >= len(data):
            break
        x = torch.from_numpy(np.stack([data[s : s + seq_len] for s in starts]).astype(np.int64)).to(device)
        with autocast_context(device, autocast_dtype):
            model(x)
        for li, blk in enumerate(model.blocks):
            accum[li] += blk.moe.last_load_frac.detach().cpu().double()

    per_layer = (accum / accum.sum(dim=-1, keepdim=True).clamp_min(1e-12)).tolist()
    mean_across_layers = (accum.sum(dim=0) / accum.sum().clamp_min(1e-12)).tolist()
    mean_arr = np.array(mean_across_layers)
    cv = float(mean_arr.std() / (1.0 / n_routed))
    return {
        "n_layers": n_layers,
        "n_routed_experts": n_routed,
        "mean_load_per_expert": [round(float(v), 5) for v in mean_across_layers],
        "per_layer_loads": [[round(float(v), 5) for v in row] for row in per_layer],
        "overall_load_cv": round(cv, 4),
    }


def generate_samples(
    trained_models: dict[str, BaseLanguageModel],
    tokenizer: Tokenizer,
    eos_id: int,
    device: torch.device,
    max_new_tokens: int = 80,
) -> list[dict[str, Any]]:
    """Generate side-by-side samples across all trained eras on shared prompts."""
    out: list[dict[str, Any]] = []
    for item in SAMPLE_PROMPTS:
        prompt = item["prompt"]
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        gens: dict[str, str] = {}
        for run_label, model in trained_models.items():
            torch.manual_seed(42)
            gen_ids = model.generate(
                idx, max_new_tokens=max_new_tokens, temperature=0.7, top_k=40, eos_token_id=eos_id
            )[0].tolist()
            gens[run_label] = tokenizer.decode(gen_ids, skip_special_tokens=True)
        out.append({"id": item["id"], "label": item["label"], "prompt": prompt, "generations": gens})
    return out


def discover_trained_runs(runs_dir: Path, preset: str) -> dict[str, Path]:
    """Find best.pt (or final.pt) checkpoints in runs_dir for known eras & ablations."""
    found: dict[str, Path] = {}
    if not runs_dir.exists():
        return found
    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir():
            continue
        if f"_{preset}_" not in sub.name and not sub.name.endswith(f"_{preset}"):
            continue
        ckpt = sub / "best.pt" if (sub / "best.pt").exists() else sub / "final.pt"
        if ckpt.exists():
            found[sub.name] = ckpt
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark & profile tiny-llm-history models")
    parser.add_argument("--preset", choices=["small", "large"], default="small")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/en_small"))
    parser.add_argument("--out-dir", type=Path, default=Path("eval/results"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--profile-only", action="store_true", help="Profile fresh models without loading checkpoints")
    parser.add_argument("--prompt-len", type=int, default=384)
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--eval-batches", type=int, default=32)
    args = parser.parse_args()

    device = get_device(args.device)
    autocast_dtype = get_autocast_dtype(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = args.data_dir / "meta.json"
    vocab_size = 8192
    meta: dict[str, Any] | None = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        vocab_size = int(meta["vocab_size"])

    # 1. Build fresh parameter-matched models for clean architecture profiling
    cfg = ModelConfig.from_preset(args.preset, vocab_size=vocab_size)
    arch_models: dict[str, BaseLanguageModel] = {}
    param_summaries: dict[str, Any] = {}
    for name in ERA_ORDER:
        m = build_model(name, cfg).to(device).eval()
        arch_models[name] = m
        param_summaries[name] = m.param_summary()

    print(f"=== Architecture & Inference Profiling ({args.preset} | {device} / {autocast_dtype}) ===")
    kv_scaling = profile_kv_scaling(arch_models, device)
    agent_perf = profile_agent_prefill_decode(
        arch_models,
        device=device,
        autocast_dtype=autocast_dtype,
        prompt_len=args.prompt_len,
        decode_steps=args.decode_steps,
    )

    print("\n--- KV-Cache Scaling (BF16 bytes/token) ---")
    header = f"{'Model':<16} | " + " | ".join(f"T={s:<5}" for s in KV_SEQ_LENS) + " | T=8192 (FP4 est)"
    print(header)
    print("-" * len(header))
    for name in ERA_ORDER:
        row = kv_scaling["models"][name]["by_seq_len"]
        vals = " | ".join(f"{row[str(s)]['bf16_bytes_per_tok']:>7,.0f}" for s in KV_SEQ_LENS)
        fp4_8k = row["8192"]["fp4_est_bytes_per_tok"]
        print(f"{name:<16} | {vals} | {fp4_8k:>8,.0f} B/tok")

    print(f"\n--- Agent Workload (prefill={args.prompt_len} tok -> decode={args.decode_steps} tok) ---")
    print(f"{'Model':<16} | {'Prefill ms':>10} | {'Prefill tok/s':>13} | {'Decode ms/tok':>13} | {'Decode tok/s':>12} | {'KV (KB)':>8}")
    for name in ERA_ORDER:
        r = agent_perf["models"][name]
        print(
            f"{name:<16} | {r['prefill_ms']:>10.2f} | {r['prefill_tok_per_sec']:>13,.1f} | "
            f"{r['decode_ms_per_tok']:>13.3f} | {r['decode_tok_per_sec']:>12,.1f} | {r['kv_cache_kb_measured']:>8.1f}"
        )

    # 2. Evaluate trained checkpoints if available (and not --profile-only)
    trained_evals: dict[str, Any] = {}
    moe_loads: dict[str, Any] = {}
    samples: list[dict[str, Any]] = []

    if not args.profile_only and meta is not None:
        discovered = discover_trained_runs(args.runs_dir, args.preset)
        if discovered:
            print(f"\n=== Evaluating {len(discovered)} Trained Checkpoints in {args.runs_dir} ===")
            byte_lut = torch.tensor(meta["token_byte_lengths"], dtype=torch.float32, device=device)
            val_bin = args.data_dir / "val.bin"
            val_narr = args.data_dir / "val_narrative.bin"
            val_edu = args.data_dir / "val_educational.bin"
            loaded_models: dict[str, BaseLanguageModel] = {}

            for run_name, ckpt_path in discovered.items():
                model_name, model, ckpt = load_checkpoint_model(ckpt_path, device)
                loaded_models[run_name] = model
                ev_all = evaluate_shard(
                    model, val_bin, byte_lut, model.config.seq_len, 16, args.eval_batches, device, autocast_dtype
                )
                rec: dict[str, Any] = {
                    "model_name": model_name,
                    "checkpoint": str(ckpt_path),
                    "step": ckpt.get("step"),
                    "tokens_seen": ckpt.get("tokens_seen"),
                    "val_bpb": round(ev_all["val_bpb"], 5),
                    "val_loss": round(ev_all["val_loss"], 5),
                    "param_summary": model.param_summary(),
                }
                if val_narr.exists():
                    ev_n = evaluate_shard(
                        model, val_narr, byte_lut, model.config.seq_len, 16, max(args.eval_batches // 2, 1), device, autocast_dtype
                    )
                    rec["val_narrative_bpb"] = round(ev_n["val_bpb"], 5)
                if val_edu.exists():
                    ev_e = evaluate_shard(
                        model, val_edu, byte_lut, model.config.seq_len, 16, max(args.eval_batches // 2, 1), device, autocast_dtype
                    )
                    rec["val_educational_bpb"] = round(ev_e["val_bpb"], 5)

                trained_evals[run_name] = rec
                print(
                    f"  {run_name:<28} | val_bpb={rec['val_bpb']:.4f} | "
                    f"narr={rec.get('val_narrative_bpb', float('nan')):.4f} | "
                    f"edu={rec.get('val_educational_bpb', float('nan')):.4f}"
                )

                loads = extract_moe_expert_loads(model, val_bin, model.config.seq_len, device, autocast_dtype)
                if loads is not None:
                    moe_loads[run_name] = loads

            tok_path = args.data_dir / "tokenizer.json"
            if tok_path.exists():
                tokenizer = Tokenizer.from_file(str(tok_path))
                samples = generate_samples(loaded_models, tokenizer, int(meta["eos_token_id"]), device)
                (args.out_dir / "samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
                md_lines = ["# Side-by-Side Model Samples\n"]
                for s in samples:
                    md_lines.append(f"## {s['label']}: `{s['prompt']}`\n")
                    for run_label, text in s["generations"].items():
                        md_lines.append(f"**{run_label}**\n> {text.replace(chr(10), ' ')}\n")
                (args.out_dir / "samples.md").write_text("\n".join(md_lines), encoding="utf-8")
        else:
            print(f"\nNo trained checkpoints found in {args.runs_dir} for preset={args.preset} (profile metrics saved).")

    report = {
        "preset": args.preset,
        "device": str(device),
        "autocast_dtype": str(autocast_dtype),
        "param_summaries": param_summaries,
        "kv_scaling": kv_scaling,
        "agent_prefill_decode": agent_perf,
        "trained_evals": trained_evals,
        "moe_expert_loads": moe_loads,
    }
    out_json = args.out_dir / "benchmark.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report to {out_json}")


if __name__ == "__main__":
    main()
