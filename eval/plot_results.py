"""Generate presentation-ready matplotlib figures for Act I & Phase 1.

Reads structured outputs from `runs/*/metrics.jsonl`, `runs/*/summary.json`,
`eval/results/benchmark.json`, and `data/processed/*/meta.json`, saving clean
high-DPI PNG charts to `eval/figures/`. Gracefully skips any plot whose input
runs have not been executed yet.

Usage:
    uv run python eval/plot_results.py --preset small --runs-dir runs --data-dir data/processed/en_small
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Consistent, high-contrast presentation palette across all figures
ERA_META: dict[str, dict[str, str]] = {
    "gpt2": {"label": "Era 1: MiniGPT2 (2019)", "short": "MiniGPT2", "color": "#64748b"},
    "llama": {"label": "Era 2: MiniLlama (2023-24)", "short": "MiniLlama", "color": "#2563eb"},
    "moe": {"label": "Era 3: MiniMoE (2024-25)", "short": "MiniMoE", "color": "#d97706"},
    "deepseek_flash": {"label": "Era 4: MiniDeepSeekFlash (2026)", "short": "MiniDeepSeekFlash", "color": "#10b981"},
}
ERA_ORDER = ["gpt2", "llama", "moe", "deepseek_flash"]


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8)
    ax.set_axisbelow(True)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def plot_val_bpb_curves(runs_dir: Path, preset: str, seed: int, out_dir: Path) -> bool:
    """Fig 1: Validation val_bpb vs. training tokens across all 4 eras + domain breakdown."""
    curves: dict[str, tuple[list[float], list[float]]] = {}
    summaries: dict[str, dict[str, Any]] = {}

    for key in ERA_ORDER:
        run_dir = runs_dir / f"{key}_{preset}_s{seed}"
        m_path = run_dir / "metrics.jsonl"
        s_path = run_dir / "summary.json"
        if not m_path.exists():
            continue
        rows = [r for r in load_jsonl(m_path) if "val_bpb" in r]
        if rows:
            curves[key] = ([r["tokens_seen"] / 1e6 for r in rows], [r["val_bpb"] for r in rows])
        if s_path.exists():
            summaries[key] = json.loads(s_path.read_text(encoding="utf-8"))

    if len(curves) < 2:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    for key in ERA_ORDER:
        if key not in curves:
            continue
        xs, ys = curves[key]
        meta = ERA_META[key]
        lw = 2.6 if key == "deepseek_flash" else 2.0
        ax1.plot(xs, ys, label=meta["label"], color=meta["color"], linewidth=lw, marker="o", markersize=3.5)

    style_axes(ax1)
    ax1.set_title("Act I: Validation Bits-Per-Byte vs. Training Tokens", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Training Tokens (Millions)", fontsize=10.5)
    ax1.set_ylabel("Validation Bits-Per-Byte (val_bpb ↓)", fontsize=10.5)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.8)

    # Right panel: final overall, narrative, educational val_bpb bars
    present = [k for k in ERA_ORDER if k in summaries]
    x = np.arange(len(present))
    w = 0.26
    overall = [summaries[k]["best_val_bpb"] for k in present]
    narr = [summaries[k].get("final_val_narrative_bpb", np.nan) for k in present]
    edu = [summaries[k].get("final_val_educational_bpb", np.nan) for k in present]

    b1 = ax2.bar(x - w, overall, width=w, label="Overall (best)", color="#1e293b")
    b2 = ax2.bar(x, narr, width=w, label="Narrative", color="#38bdf8")
    b3 = ax2.bar(x + w, edu, width=w, label="Educational", color="#f59e0b")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    style_axes(ax2)
    ax2.set_title("Final Quality by Domain (Matched Active Params)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels([ERA_META[k]["short"] for k in present], fontsize=9)
    ax2.set_ylabel("Validation val_bpb (↓ lower is better)", fontsize=10.5)
    valid_vals = [v for v in overall + narr + edu if np.isfinite(v)]
    if valid_vals:
        ax2.set_ylim(max(0.0, min(valid_vals) - 0.15), max(valid_vals) + 0.18)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_val_bpb_curves.png", dpi=200)
    plt.close(fig)
    return True


def plot_kv_cache_scaling(bench: dict[str, Any], out_dir: Path) -> bool:
    """Fig 2: KV-cache bytes/token scaling curve (256 -> 8192) & batch-16 memory at 8K."""
    kv = bench.get("kv_scaling")
    if not kv:
        return False

    seq_lens = kv["seq_lens"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    for key in ERA_ORDER:
        if key not in kv["models"]:
            continue
        meta = ERA_META[key]
        by_len = kv["models"][key]["by_seq_len"]
        ys = [by_len[str(s)]["bf16_bytes_per_tok"] for s in seq_lens]
        lw = 2.8 if key == "deepseek_flash" else 2.2
        ls = ":" if key == "moe" else "-"
        marker = "D" if key == "moe" else "o"
        ax1.plot(
            seq_lens,
            ys,
            label=f"{meta['short']} (BF16)",
            color=meta["color"],
            linewidth=lw,
            linestyle=ls,
            marker=marker,
            markersize=5.5,
        )

    # Analytical FP4 KV quantization projection for Era 4 (as in real DeepSeek-V4.1-Flash)
    if "deepseek_flash" in kv["models"]:
        by_len = kv["models"]["deepseek_flash"]["by_seq_len"]
        ys_fp4 = [by_len[str(s)]["fp4_est_bytes_per_tok"] for s in seq_lens]
        ax1.plot(
            seq_lens,
            ys_fp4,
            label="MiniDeepSeekFlash (FP4 est.)",
            color="#059669",
            linestyle="--",
            linewidth=2.2,
            marker="s",
            markersize=4.8,
        )

    style_axes(ax1)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(seq_lens)
    ax1.set_xticklabels([str(s) for s in seq_lens])
    ax1.set_title("KV-Cache Footprint per Token Across Context Lengths", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Context Length (tokens)", fontsize=10.5)
    ax1.set_ylabel("KV Cache (Bytes / Token ↓)", fontsize=10.5)
    ax1.legend(frameon=True, facecolor="white", fontsize=8.5, loc="center right")

    # Right panel: Total KV memory (MB) for 16 concurrent 8K agent sessions
    labels = []
    vals_mb = []
    colors = []
    short_bar_names = {
        "gpt2": "MiniGPT2\n(BF16)",
        "llama": "MiniLlama\n(BF16)",
        "moe": "MiniMoE\n(BF16)",
        "deepseek_flash": "Era 4 Flash\n(BF16)",
    }
    for key in ERA_ORDER:
        if key in kv["models"]:
            labels.append(short_bar_names[key])
            vals_mb.append(kv["models"][key]["by_seq_len"]["8192"]["total_mb_b16_bf16"])
            colors.append(ERA_META[key]["color"])
    if "deepseek_flash" in kv["models"]:
        labels.append("Era 4 Flash\n(FP4 est.)")
        vals_mb.append(kv["models"]["deepseek_flash"]["by_seq_len"]["8192"]["total_mb_b16_fp4_est"])
        colors.append("#059669")

    bars = ax2.bar(np.arange(len(labels)), vals_mb, color=colors, width=0.58)
    gpt2_mb = vals_mb[0]
    for idx, bar in enumerate(bars):
        h = bar.get_height()
        ratio = gpt2_mb / max(h, 1e-9)
        tag = f"{h:.0f} MB" if idx == 0 else f"{h:.0f} MB\n({ratio:.1f}x↓)"
        ax2.text(bar.get_x() + bar.get_width() / 2, h + max(vals_mb) * 0.02, tag, ha="center", va="bottom", fontsize=8.5, fontweight="bold" if idx >= 3 else "normal")

    style_axes(ax2)
    ax2.set_title("Total KV Memory: 16 Agent Sessions @ 8K Context", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xticks(np.arange(len(labels)))
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Total KV Cache (MB ↓)", fontsize=10.5)
    ax2.set_ylim(0, max(vals_mb) * 1.18)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_kv_cache_scaling.png", dpi=200)
    plt.close(fig)
    return True


def plot_engram_ablation(runs_dir: Path, preset: str, seed: int, out_dir: Path) -> bool:
    """Fig 3: Era 4 controlled ablation — with Mini-Engram vs. without Mini-Engram."""
    s_on_path = runs_dir / f"deepseek_flash_{preset}_s{seed}" / "summary.json"
    s_off_path = runs_dir / f"deepseek_flash_no_engram_{preset}_s{seed}" / "summary.json"
    if not s_on_path.exists() or not s_off_path.exists():
        return False

    s_on = json.loads(s_on_path.read_text(encoding="utf-8"))
    s_off = json.loads(s_off_path.read_text(encoding="utf-8"))

    categories = ["Overall\n(best val_bpb)", "Narrative\n(TinyStories)", "Educational\n(FineWeb-Edu)"]
    vals_off = [
        s_off["best_val_bpb"],
        s_off.get("final_val_narrative_bpb", np.nan),
        s_off.get("final_val_educational_bpb", np.nan),
    ]
    vals_on = [
        s_on["best_val_bpb"],
        s_on.get("final_val_narrative_bpb", np.nan),
        s_on.get("final_val_educational_bpb", np.nan),
    ]

    x = np.arange(len(categories))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    b_off = ax.bar(x - w / 2, vals_off, width=w, label="Without Engram (CED+CSA2+MoE only)", color="#94a3b8")
    b_on = ax.bar(x + w / 2, vals_on, width=w, label="With Mini-Engram (+O(1) n-gram lookup)", color="#10b981")

    for i in range(len(categories)):
        v0, v1 = vals_off[i], vals_on[i]
        if np.isfinite(v0):
            ax.text(b_off[i].get_x() + w / 2, v0 + 0.008, f"{v0:.4f}", ha="center", va="bottom", fontsize=8.5)
        if np.isfinite(v1):
            delta = v1 - v0
            ax.text(
                b_on[i].get_x() + w / 2,
                v1 + 0.008,
                f"{v1:.4f}\n({delta:+.4f})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#047857" if delta < 0 else "#b91c1c",
            )

    style_axes(ax)
    ax.set_title("Era 4 Ablation: Mini-Engram Conditional Memory (Matched Active FLOPs)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylabel("Validation Bits-Per-Byte (val_bpb ↓)", fontsize=10.5)
    valid = [v for v in vals_off + vals_on if np.isfinite(v)]
    if valid:
        ax.set_ylim(max(0.0, min(valid) - 0.12), max(valid) + 0.14)
    ax.legend(frameon=True, facecolor="white", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_engram_ablation.png", dpi=200)
    plt.close(fig)
    return True


def plot_agent_prefill_decode(bench: dict[str, Any], out_dir: Path) -> bool:
    """Fig 4: Agent workload prefill vs. decode latency & measured KV cache."""
    ap = bench.get("agent_prefill_decode")
    if not ap:
        return False

    present = [k for k in ERA_ORDER if k in ap["models"]]
    labels = [ERA_META[k]["short"] for k in present]
    colors = [ERA_META[k]["color"] for k in present]
    prefill_ms = [ap["models"][k]["prefill_ms"] for k in present]
    decode_ms = [ap["models"][k]["decode_ms_per_tok"] for k in present]
    kv_kb = [ap["models"][k]["kv_cache_kb_measured"] for k in present]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.4))
    x = np.arange(len(present))

    for ax, vals, title, ylabel, fmt in [
        (ax1, prefill_ms, f"Prefill Latency ({ap['prompt_len']} tok)", "Latency (ms ↓)", "{:.1f} ms"),
        (ax2, decode_ms, f"Decode Latency ({ap['decode_steps']} steps)", "ms / token (↓)", "{:.2f} ms"),
        (ax3, kv_kb, f"Measured KV Cache ({ap['prompt_len'] + ap['decode_steps']} tok)", "KV Memory (KB ↓)", "{:.0f} KB"),
    ]:
        bars = ax.bar(x, vals, color=colors, width=0.58)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.025, fmt.format(v), ha="center", va="bottom", fontsize=8.5)
        style_axes(ax)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5, rotation=12)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_ylim(0, max(vals) * 1.18)

    fig.suptitle(f"Agent Workload Profile ({ap['device']} / {ap['dtype'].replace('torch.', '')})", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_prefill_decode_agent.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_moe_load_balance(bench: dict[str, Any], runs_dir: Path, preset: str, seed: int, out_dir: Path) -> bool:
    """Fig 5: MoE expert load distribution & CV trajectory (aux-loss-free balancing on vs. off)."""
    bal_name = f"moe_{preset}_s{seed}"
    unbal_name = f"moe_no_lb_{preset}_s{seed}"
    loads_map = bench.get("moe_expert_loads", {})
    bal_metrics = runs_dir / bal_name / "metrics.jsonl"
    unbal_metrics = runs_dir / unbal_name / "metrics.jsonl"

    if bal_name not in loads_map or unbal_name not in loads_map:
        return False

    bal_loads = [v * 100.0 for v in loads_map[bal_name]["mean_load_per_expert"]]
    unbal_loads = [v * 100.0 for v in loads_map[unbal_name]["mean_load_per_expert"]]
    n_exp = len(bal_loads)
    ideal = 100.0 / n_exp

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(n_exp)
    w = 0.36
    ax1.bar(x - w / 2, bal_loads, width=w, label=f"Aux-Loss-Free Balanced (CV={loads_map[bal_name]['overall_load_cv']:.2f})", color="#10b981")
    ax1.bar(x + w / 2, unbal_loads, width=w, label=f"No Load Balancing (CV={loads_map[unbal_name]['overall_load_cv']:.2f})", color="#ef4444", alpha=0.85)
    ax1.axhline(ideal, color="#1e293b", linestyle="--", linewidth=1.3, label=f"Ideal Uniform ({ideal:.1f}%)")

    style_axes(ax1)
    ax1.set_title("MoE Routed Expert Load Distribution (Val Split)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"E{i}" for i in range(n_exp)], fontsize=9.5)
    ax1.set_ylabel("Assigned Token Share (%)", fontsize=10.5)
    ax1.legend(frameon=True, facecolor="white", fontsize=8.5)

    # Right panel: CV trajectory during training
    for label, path, color, ls in [
        ("Aux-Loss-Free Balanced", bal_metrics, "#10b981", "-"),
        ("No Load Balancing", unbal_metrics, "#ef4444", "--"),
    ]:
        if path.exists():
            rows = [r for r in load_jsonl(path) if "moe_load_cv" in r]
            if rows:
                ax2.plot([r["tokens_seen"] / 1e6 for r in rows], [r["moe_load_cv"] for r in rows], label=label, color=color, linestyle=ls, linewidth=2.0)

    style_axes(ax2)
    ax2.set_title("Routing Load Imbalance (CV) During Training", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Training Tokens (Millions)", fontsize=10.5)
    ax2.set_ylabel("Expert Load Coefficient of Variation (CV ↓)", fontsize=10.5)
    ax2.legend(frameon=True, facecolor="white", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_moe_load_balance.png", dpi=200)
    plt.close(fig)
    return True


def plot_tokenizer_fertility(data_dir: Path, out_dir: Path) -> bool:
    """Fig 6: Parallel EN vs. TR tokenizer fertility & compression (motivates val_bpb)."""
    meta_path = data_dir / "meta.json"
    if not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fert = meta.get("fertility_analysis")
    if not fert:
        return False

    en = fert["parallel_en"]
    tr = fert["parallel_tr"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
    langs = ["English", "Turkish"]
    colors = ["#2563eb", "#f97316"]

    # Fertility (tokens / word)
    f_vals = [en["fertility_tok_per_word"], tr["fertility_tok_per_word"]]
    bars1 = ax1.bar(langs, f_vals, color=colors, width=0.48)
    for bar, v in zip(bars1, f_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f} tok/word", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    style_axes(ax1)
    ax1.set_title(f"Fertility ({fert['tr_to_en_fertility_ratio']:.2f}x Higher for Turkish)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylabel("Tokens per Word (↓)", fontsize=10)
    ax1.set_ylim(0, max(f_vals) * 1.2)

    # Compression (bytes / token)
    c_vals = [en["bytes_per_token"], tr["bytes_per_token"]]
    bars2 = ax2.bar(langs, c_vals, color=colors, width=0.48)
    for bar, v in zip(bars2, c_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f} B/tok", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    style_axes(ax2)
    ax2.set_title(f"Compression ({fert['tr_to_en_token_overhead']:.2f}x Total Token Overhead)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylabel("UTF-8 Bytes per Token (↑)", fontsize=10)
    ax2.set_ylim(0, max(c_vals) * 1.2)

    fig.suptitle("Custom 8,192-Vocab EN BPE on Parallel Passages → Why We Evaluate with val_bpb", fontsize=11.8, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig6_tokenizer_fertility.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_act2_progression(runs_dir: Path, out_dir: Path) -> bool:
    """Fig 7: Act II post-training progression (Pretrained -> SFT -> GRPO)."""
    sft_path = runs_dir / "sft_agent_deepseek_flash" / "summary.json"
    grpo_path = runs_dir / "grpo_agent_deepseek_flash" / "summary.json"
    if not sft_path.exists():
        return False

    sft_sum = json.loads(sft_path.read_text(encoding="utf-8"))
    stages: list[tuple[str, dict[str, Any]]] = [
        ("Pretrained\n(Era 4 Base)", sft_sum["pretrained_eval"]),
        ("+ Tool-Use\nSFT", sft_sum["sft_eval"]),
    ]
    if grpo_path.exists():
        grpo_sum = json.loads(grpo_path.read_text(encoding="utf-8"))
        stages.append(("+ Mini-GRPO\n(RL)", grpo_sum["grpo_eval"]))

    x = np.arange(len(stages))
    w = 0.25
    fmt_vals = [s["format_ok_rate"] * 100.0 for _, s in stages]
    tool_vals = [s["tool_valid_rate"] * 100.0 for _, s in stages]
    exact_vals = [s["exact_match_rate"] * 100.0 for _, s in stages]

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    b1 = ax.bar(x - w, fmt_vals, width=w, label="Format OK (<think>+<tool>)", color="#64748b")
    b2 = ax.bar(x, tool_vals, width=w, label="Valid Tool Execution", color="#2563eb")
    b3 = ax.bar(x + w, exact_vals, width=w, label="Exact Answer Match", color="#10b981")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    style_axes(ax)
    ax.set_title("Act II: Post-Training Unlocks Reasoning & Tool Use (Zero Architecture Changes)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in stages], fontsize=10)
    ax.set_ylabel("Held-Out Accuracy (% ↑)", fontsize=10.5)
    ax.set_ylim(0, 114)
    ax.legend(frameon=True, facecolor="white", fontsize=9, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig7_act2_sft_grpo.png", dpi=200)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate presentation plots for tiny-llm-history")
    parser.add_argument("--preset", choices=["small", "large"], default="small")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/en_small"))
    parser.add_argument("--bench-json", type=Path, default=Path("eval/results/benchmark.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("eval/figures"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bench = json.loads(args.bench_json.read_text(encoding="utf-8")) if args.bench_json.exists() else {}

    generated: list[str] = []
    skipped: list[str] = []

    checks = [
        ("fig1_val_bpb_curves.png", plot_val_bpb_curves(args.runs_dir, args.preset, args.seed, args.out_dir)),
        ("fig2_kv_cache_scaling.png", plot_kv_cache_scaling(bench, args.out_dir)),
        ("fig3_engram_ablation.png", plot_engram_ablation(args.runs_dir, args.preset, args.seed, args.out_dir)),
        ("fig4_prefill_decode_agent.png", plot_agent_prefill_decode(bench, args.out_dir)),
        ("fig5_moe_load_balance.png", plot_moe_load_balance(bench, args.runs_dir, args.preset, args.seed, args.out_dir)),
        ("fig6_tokenizer_fertility.png", plot_tokenizer_fertility(args.data_dir, args.out_dir)),
        ("fig7_act2_sft_grpo.png", plot_act2_progression(args.runs_dir, args.out_dir)),
    ]

    for fname, ok in checks:
        if ok:
            generated.append(fname)
        else:
            skipped.append(fname)

    print(f"=== Figure Generation Summary ({args.out_dir}) ===")
    for f in generated:
        print(f"  [OK]      {args.out_dir / f}")
    for f in skipped:
        print(f"  [PENDING] {f} (waiting for trained runs)")


if __name__ == "__main__":
    main()
