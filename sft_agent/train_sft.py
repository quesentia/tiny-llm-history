"""Act II Part 1: Lightweight Reasoning & Tool-Use SFT on Pretrained MiniDeepSeekFlash.

Zero architectural changes to Era 4 — only post-training on synthetic ReAct traces:
  - Assistant-only loss masking: ignores `<|user|>...<|assistant|>` prompt tokens
    AND `<|obs|>...<|/obs|>` tool-output tokens (ignore_index = -100) so the model
    never wastes capacity memorizing external tool outputs.
  - Evaluates live ReAct accuracy (format_ok, tool_valid, exact_answer) on held-out
    validation questions BEFORE SFT (pretrained baseline) and AFTER SFT.

Usage:
    uv run python sft_agent/train_sft.py \
        --base-ckpt runs/deepseek_flash_small_s42/best.pt \
        --sft-dir data/processed/sft_agent \
        --tok-path data/processed/en_small/tokenizer.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from models import build_model
from models.common import (
    BaseLanguageModel,
    ModelConfig,
    autocast_context,
    get_autocast_dtype,
    get_device,
    sync_device,
)
from sft_agent.tools import run_react_rollout, score_agent_trace
from train import build_optimizer, get_lr, seed_everything


def encode_sft_example(
    text: str,
    tokenizer: Tokenizer,
    max_seq_len: int,
    assistant_id: int,
    obs_start_id: int,
    obs_end_id: int,
) -> tuple[list[int], list[int]]:
    """Tokenize an SFT trace and mask prompt + `<|obs|>...<|/obs|>` target positions to -100."""
    ids = tokenizer.encode(text, add_special_tokens=False).ids[:max_seq_len]
    if len(ids) < 2:
        return [], []

    x = ids[:-1]
    y = list(ids[1:])

    # Mask all targets up to and including `<|assistant|>`, plus `<|obs|>...<|/obs|>` spans
    seen_assistant = False
    in_obs = False
    for idx in range(len(y)):
        tok = y[idx]
        if not seen_assistant:
            y[idx] = -100
            if tok == assistant_id:
                seen_assistant = True
            continue
        if tok == obs_start_id:
            in_obs = True
            y[idx] = -100
            continue
        if in_obs:
            y[idx] = -100
            if tok == obs_end_id:
                in_obs = False
            continue

    return x, y


def load_sft_dataset(
    jsonl_path: Path,
    tokenizer: Tokenizer,
    max_seq_len: int,
) -> tuple[list[tuple[list[int], list[int]]], list[dict[str, Any]]]:
    assistant_id = tokenizer.token_to_id("<|assistant|>")
    obs_start_id = tokenizer.token_to_id("<|obs|>")
    obs_end_id = tokenizer.token_to_id("<|/obs|>")

    raw_rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    encoded: list[tuple[list[int], list[int]]] = []
    for row in raw_rows:
        x, y = encode_sft_example(row["text"], tokenizer, max_seq_len, assistant_id, obs_start_id, obs_end_id)
        if x and any(t != -100 for t in y):
            encoded.append((x, y))
    return encoded, raw_rows


def collate_padded(
    batch: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x, _ in batch)
    bsz = len(batch)
    x_t = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    y_t = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        x_t[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        y_t[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return x_t.to(device), y_t.to(device)


@torch.no_grad()
def evaluate_sft_loss(
    model: BaseLanguageModel,
    val_encoded: list[tuple[list[int], list[int]]],
    batch_size: int,
    pad_id: int,
    device: torch.device,
    autocast_dtype: torch.dtype,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        for i in range(0, len(val_encoded), batch_size):
            x, y = collate_padded(val_encoded[i : i + batch_size], pad_id, device)
            with autocast_context(device, autocast_dtype):
                logits, _, _ = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100, reduction="sum")
            n_valid = int((y != -100).sum().item())
            total_loss += float(loss.item())
            total_tokens += n_valid
    finally:
        if was_training:
            model.train()
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def evaluate_agent_live(
    model: BaseLanguageModel,
    tokenizer: Tokenizer,
    val_rows: list[dict[str, Any]],
    device: torch.device,
    max_eval: int = 40,
) -> dict[str, Any]:
    """Run real greedy ReAct rollouts on held-out questions and measure exact accuracy."""
    subset = val_rows[:max_eval]
    fmt_ok = 0
    tool_ok = 0
    exact_ok = 0
    rewards: list[float] = []
    by_type: dict[str, dict[str, int]] = {}
    examples: list[dict[str, Any]] = []

    for idx, row in enumerate(subset):
        roll = run_react_rollout(model, tokenizer, row["question"], device=device, max_new_tokens=160, temperature=0.0)
        sc = score_agent_trace(roll["assistant_text"], row["expected_answer"], roll["tool_results"])
        fmt_ok += int(sc["format_ok"])
        tool_ok += int(sc["tool_valid"])
        exact_ok += int(sc["exact_answer"])
        rewards.append(sc["reward"])

        tt = row["task_type"]
        by_type.setdefault(tt, {"n": 0, "exact": 0, "tool_valid": 0})
        by_type[tt]["n"] += 1
        by_type[tt]["exact"] += int(sc["exact_answer"])
        by_type[tt]["tool_valid"] += int(sc["tool_valid"])

        if idx < 4:
            examples.append(
                {
                    "question": row["question"],
                    "expected": row["expected_answer"],
                    "predicted": sc["predicted_answer"],
                    "exact": sc["exact_answer"],
                    "trace": roll["assistant_text"],
                }
            )

    n = max(len(subset), 1)
    return {
        "n_eval": len(subset),
        "format_ok_rate": round(fmt_ok / n, 4),
        "tool_valid_rate": round(tool_ok / n, 4),
        "exact_match_rate": round(exact_ok / n, 4),
        "mean_reward": round(float(np.mean(rewards)) if rewards else 0.0, 4),
        "by_task_type": {
            k: {
                "n": v["n"],
                "exact_rate": round(v["exact"] / max(v["n"], 1), 4),
                "tool_valid_rate": round(v["tool_valid"] / max(v["n"], 1), 4),
            }
            for k, v in sorted(by_type.items())
        },
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Act II Reasoning & Tool-Use SFT on MiniDeepSeekFlash")
    parser.add_argument("--base-ckpt", type=Path, default=Path("runs/deepseek_flash_small_s42/best.pt"))
    parser.add_argument("--sft-dir", type=Path, default=Path("data/processed/sft_agent"))
    parser.add_argument("--tok-path", type=Path, default=Path("data/processed/en_small/tokenizer.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/sft_agent_deepseek_flash"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on optimizer steps (for smoke tests)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--eval-samples", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    autocast_dtype = get_autocast_dtype(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer.from_file(str(args.tok_path))
    eos_id = tokenizer.token_to_id("<|eos|>")

    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    model_name = ckpt["model_name"]
    cfg = ModelConfig(**ckpt["config"])
    model = build_model(model_name, cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    train_enc, _ = load_sft_dataset(args.sft_dir / "train.jsonl", tokenizer, cfg.seq_len)
    val_enc, val_rows = load_sft_dataset(args.sft_dir / "val.jsonl", tokenizer, cfg.seq_len)

    print(f"=== Act II SFT on {model_name} ({args.base_ckpt}) ===")
    print(f"Device / dtype : {device} / {autocast_dtype}")
    print(f"SFT Examples   : train={len(train_enc):,} | val={len(val_enc):,}")

    # 1. Pretrained baseline live ReAct evaluation (before any SFT!)
    pre_eval = evaluate_agent_live(model, tokenizer, val_rows, device=device, max_eval=args.eval_samples)
    print(
        f"[Pretrained] format={pre_eval['format_ok_rate']*100:.1f}% | "
        f"tool_valid={pre_eval['tool_valid_rate']*100:.1f}% | "
        f"exact={pre_eval['exact_match_rate']*100:.1f}% | reward={pre_eval['mean_reward']:.3f}"
    )

    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(len(train_enc) // (args.batch_size * args.grad_accum), 1)
    total_steps = args.max_steps if args.max_steps is not None else args.epochs * steps_per_epoch
    warmup_steps = max(int(total_steps * 0.05), 1)

    rng = random.Random(args.seed)
    best_val_loss = float("inf")
    metrics_path = args.out_dir / "metrics.jsonl"
    t_start = time.perf_counter()

    step = 0
    order = list(range(len(train_enc)))
    rng.shuffle(order)
    cursor = 0

    with metrics_path.open("w", encoding="utf-8") as mf:
        while step < total_steps:
            step += 1
            lr = get_lr(step - 1, total_steps, args.lr, args.min_lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0

            for _ in range(args.grad_accum):
                if cursor + args.batch_size > len(order):
                    rng.shuffle(order)
                    cursor = 0
                batch_items = [train_enc[i] for i in order[cursor : cursor + args.batch_size]]
                cursor += args.batch_size

                x, y = collate_padded(batch_items, eos_id, device)
                with autocast_context(device, autocast_dtype):
                    logits, _, _ = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
                    scaled = loss / args.grad_accum
                scaled.backward()
                loss_accum += float(loss.detach().item()) / args.grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            model.update_moe_biases()
            sync_device(device)

            is_eval = (step == 1) or (step % max(total_steps // 6, 1) == 0) or (step == total_steps)
            if is_eval or step % 20 == 0:
                rec: dict[str, Any] = {"step": step, "train_loss": round(loss_accum, 5), "lr": round(lr, 7)}
                if is_eval:
                    v_loss = evaluate_sft_loss(model, val_enc, args.batch_size, eos_id, device, autocast_dtype)
                    rec["val_loss"] = round(v_loss, 5)
                    if v_loss < best_val_loss:
                        best_val_loss = v_loss
                        torch.save(
                            {
                                "model_name": model_name,
                                "config": asdict(cfg),
                                "model_state_dict": model.state_dict(),
                                "stage": "sft",
                                "step": step,
                                "val_loss": best_val_loss,
                            },
                            args.out_dir / "best.pt",
                        )
                    print(f"step {step:>4}/{total_steps} | train_loss={loss_accum:.4f} | val_loss={v_loss:.4f} | lr={lr:.2e}")
                mf.write(json.dumps(rec) + "\n")
                mf.flush()

    # Reload best checkpoint for final live ReAct evaluation
    best_ckpt = torch.load(args.out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    post_eval = evaluate_agent_live(model, tokenizer, val_rows, device=device, max_eval=args.eval_samples)
    wall_s = time.perf_counter() - t_start

    summary = {
        "model_name": model_name,
        "base_ckpt": str(args.base_ckpt),
        "steps": total_steps,
        "best_val_loss": round(best_val_loss, 5),
        "wall_seconds": round(wall_s, 1),
        "pretrained_eval": pre_eval,
        "sft_eval": post_eval,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Act II SFT Complete ===")
    print(
        f"[After SFT]  format={post_eval['format_ok_rate']*100:.1f}% | "
        f"tool_valid={post_eval['tool_valid_rate']*100:.1f}% | "
        f"exact={post_eval['exact_match_rate']*100:.1f}% | reward={post_eval['mean_reward']:.3f} ({wall_s:.1f}s)"
    )


if __name__ == "__main__":
    main()
