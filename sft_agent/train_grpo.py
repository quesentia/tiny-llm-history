"""Act II Part 2 (Stretch): Mini-GRPO Verifiable-Reward RL (DeepSeek-R1 style).

Pure-PyTorch ~180-line Group Relative Policy Optimization (GRPO):
  1. Start from the SFT checkpoint (policy pi_theta) + frozen copy (pi_ref).
  2. For each held-out arithmetic / multi-tool prompt, sample G=4 (or 8) live
     ReAct rollouts using real `calc` and `lookup` tool execution.
  3. Score each rollout deterministically:
       reward = 0.2 * format_ok + 0.3 * tool_valid + 1.0 * exact_answer
  4. Compute group-normalized advantages A_i = (r_i - mean(r)) / (std(r) + 1e-6).
  5. Apply clipped surrogate policy loss + unbiased per-token KL penalty to pi_ref
     strictly over assistant-generated tokens (masking prompt & `<|obs|>` spans).

Usage:
    uv run python sft_agent/train_grpo.py \
        --sft-ckpt runs/sft_agent_deepseek_flash/best.pt \
        --sft-dir data/processed/sft_agent \
        --tok-path data/processed/en_small/tokenizer.json
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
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
from sft_agent.train_sft import evaluate_agent_live
from train import seed_everything


def token_logprobs(
    model: BaseLanguageModel,
    seq_ids: list[int],
    device: torch.device,
    autocast_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute per-token log-probabilities log p(x_{t+1} | x_{<=t}) of shape (T-1,)."""
    ids_t = torch.tensor([seq_ids], dtype=torch.long, device=device)
    x = ids_t[:, :-1]
    y = ids_t[:, 1:]
    with autocast_context(device, autocast_dtype):
        logits, _, _ = model(x)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1).squeeze(0)  # (T-1,)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Mini-GRPO verifiable-reward RL on Act II SFT checkpoint")
    parser.add_argument("--sft-ckpt", type=Path, default=Path("runs/sft_agent_deepseek_flash/best.pt"))
    parser.add_argument("--sft-dir", type=Path, default=Path("data/processed/sft_agent"))
    parser.add_argument("--tok-path", type=Path, default=Path("data/processed/en_small/tokenizer.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/grpo_agent_deepseek_flash"))
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--prompts-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4, help="G sampled rollouts per prompt")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--eval-samples", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    autocast_dtype = get_autocast_dtype(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer.from_file(str(args.tok_path))

    ckpt = torch.load(args.sft_ckpt, map_location="cpu", weights_only=False)
    model_name = ckpt["model_name"]
    cfg = ModelConfig(**ckpt["config"])

    policy = build_model(model_name, cfg).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])

    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    grpo_prompts = [
        json.loads(line)
        for line in (args.sft_dir / "grpo_prompts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_rows = [
        json.loads(line)
        for line in (args.sft_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    print(f"=== Act II Mini-GRPO on {model_name} (G={args.group_size}, beta={args.kl_beta}) ===")
    sft_eval = evaluate_agent_live(policy, tokenizer, val_rows, device=device, max_eval=args.eval_samples)
    print(
        f"[Before GRPO] format={sft_eval['format_ok_rate']*100:.1f}% | "
        f"tool_valid={sft_eval['tool_valid_rate']*100:.1f}% | "
        f"exact={sft_eval['exact_match_rate']*100:.1f}% | reward={sft_eval['mean_reward']:.3f}"
    )

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(args.seed)
    metrics_path = args.out_dir / "metrics.jsonl"
    best_exact = sft_eval["exact_match_rate"]
    t0 = time.perf_counter()

    # Save initial checkpoint as fallback best
    torch.save(
        {
            "model_name": model_name,
            "config": asdict(cfg),
            "model_state_dict": policy.state_dict(),
            "stage": "grpo",
            "step": 0,
            "exact_match_rate": best_exact,
        },
        args.out_dir / "best.pt",
    )

    with metrics_path.open("w", encoding="utf-8") as mf:
        for step in range(1, args.steps + 1):
            batch_prompts = rng.sample(grpo_prompts, min(args.prompts_per_step, len(grpo_prompts)))
            rollout_records: list[dict[str, Any]] = []
            step_rewards: list[float] = []

            # 1) Sample G live ReAct rollouts per prompt & score deterministically
            for item in batch_prompts:
                group_rolls = []
                group_rewards = []
                for _ in range(args.group_size):
                    roll = run_react_rollout(
                        policy,
                        tokenizer,
                        item["question"],
                        device=device,
                        max_new_tokens=args.max_new_tokens,
                        temperature=args.temperature,
                        top_k=40,
                    )
                    sc = score_agent_trace(roll["assistant_text"], item["expected_answer"], roll["tool_results"])
                    group_rolls.append(roll)
                    group_rewards.append(sc["reward"])
                    step_rewards.append(sc["reward"])

                r_arr = np.array(group_rewards, dtype=np.float32)
                r_std = float(r_arr.std())
                if r_std < 1e-6:
                    # Zero variance in group -> zero advantage, skip to save compute
                    continue
                r_mean = float(r_arr.mean())
                for roll, r_val in zip(group_rolls, group_rewards):
                    if len(roll["seq_ids"]) < 3 or sum(roll["assistant_mask"][1:]) == 0:
                        continue
                    adv = (r_val - r_mean) / (r_std + 1e-6)
                    with torch.no_grad():
                        old_lp = token_logprobs(policy, roll["seq_ids"], device, autocast_dtype)
                        ref_lp = token_logprobs(ref_model, roll["seq_ids"], device, autocast_dtype)
                    rollout_records.append(
                        {
                            "seq_ids": roll["seq_ids"],
                            "mask": torch.tensor(roll["assistant_mask"][1:], dtype=torch.float32, device=device),
                            "adv": adv,
                            "old_lp": old_lp,
                            "ref_lp": ref_lp,
                        }
                    )

            # 2) GRPO clipped policy update + unbiased per-token KL penalty
            policy_loss_val = 0.0
            kl_val = 0.0
            if rollout_records:
                policy.train()
                optimizer.zero_grad(set_to_none=True)
                n_rec = len(rollout_records)
                for rec in rollout_records:
                    new_lp = token_logprobs(policy, rec["seq_ids"], device, autocast_dtype)
                    mask = rec["mask"]
                    denom = mask.sum().clamp_min(1.0)

                    log_ratio = (new_lp - rec["old_lp"]).clamp(-10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    adv = rec["adv"]
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                    pg_loss = -(torch.minimum(surr1, surr2) * mask).sum() / denom

                    # DeepSeek-R1 unbiased KL estimator: exp(ref - new) - (ref - new) - 1 >= 0
                    diff_ref = (rec["ref_lp"] - new_lp).clamp(-10.0, 10.0)
                    kl = ((torch.exp(diff_ref) - diff_ref - 1.0) * mask).sum() / denom

                    loss = (pg_loss + args.kl_beta * kl) / n_rec
                    loss.backward()
                    policy_loss_val += float(pg_loss.detach().item()) / n_rec
                    kl_val += float(kl.detach().item()) / n_rec

                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                policy.update_moe_biases()
                sync_device(device)

            mean_r = float(np.mean(step_rewards)) if step_rewards else 0.0
            log_rec: dict[str, Any] = {
                "step": step,
                "mean_reward": round(mean_r, 4),
                "active_rollouts": len(rollout_records),
                "pg_loss": round(policy_loss_val, 5),
                "kl": round(kl_val, 5),
            }

            if step % max(args.steps // 3, 1) == 0 or step == args.steps:
                ev = evaluate_agent_live(policy, tokenizer, val_rows, device=device, max_eval=args.eval_samples)
                log_rec["val_exact_match"] = ev["exact_match_rate"]
                log_rec["val_tool_valid"] = ev["tool_valid_rate"]
                log_rec["val_reward"] = ev["mean_reward"]
                if ev["exact_match_rate"] >= best_exact:
                    best_exact = ev["exact_match_rate"]
                    torch.save(
                        {
                            "model_name": model_name,
                            "config": asdict(cfg),
                            "model_state_dict": policy.state_dict(),
                            "stage": "grpo",
                            "step": step,
                            "exact_match_rate": best_exact,
                        },
                        args.out_dir / "best.pt",
                    )
                print(
                    f"step {step:>3}/{args.steps} | roll_r={mean_r:.3f} | kl={kl_val:.4f} | "
                    f"val_exact={ev['exact_match_rate']*100:.1f}% | val_tool={ev['tool_valid_rate']*100:.1f}%"
                )
            else:
                print(f"step {step:>3}/{args.steps} | roll_r={mean_r:.3f} | active={len(rollout_records)} | kl={kl_val:.4f}")

            mf.write(json.dumps(log_rec) + "\n")
            mf.flush()

    best_ckpt = torch.load(args.out_dir / "best.pt", map_location="cpu", weights_only=False)
    policy.load_state_dict(best_ckpt["model_state_dict"])
    grpo_eval = evaluate_agent_live(policy, tokenizer, val_rows, device=device, max_eval=args.eval_samples)
    wall_s = time.perf_counter() - t0

    summary = {
        "model_name": model_name,
        "sft_ckpt": str(args.sft_ckpt),
        "steps": args.steps,
        "group_size": args.group_size,
        "kl_beta": args.kl_beta,
        "wall_seconds": round(wall_s, 1),
        "sft_eval": sft_eval,
        "grpo_eval": grpo_eval,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Act II Mini-GRPO Complete ===")
    print(
        f"[After GRPO] format={grpo_eval['format_ok_rate']*100:.1f}% | "
        f"tool_valid={grpo_eval['tool_valid_rate']*100:.1f}% | "
        f"exact={grpo_eval['exact_match_rate']*100:.1f}% | reward={grpo_eval['mean_reward']:.3f} ({wall_s:.1f}s)"
    )


if __name__ == "__main__":
    main()
