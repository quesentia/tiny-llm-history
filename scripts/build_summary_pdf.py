"""Render the concise 1-page AI201 project summary as a clean vector PDF.

Uses matplotlib's PDF backend with TrueType font embedding (selectable text,
crisp vector rules, zero extra dependencies).

Usage:
    uv run python scripts/build_summary_pdf.py
"""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT_PDF = Path("submission/AI201_Project_Summary.pdf")


def build_summary_pdf() -> None:
    plt.rcParams["pdf.fonttype"] = 42  # TrueType selectable text in PDF
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

    # US Letter portrait (8.5 x 11 inches)
    fig = plt.figure(figsize=(8.5, 11.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 8.5)
    ax.set_ylim(0, 11.0)
    ax.axis("off")

    # Subtle top accent bar matching slide deck emerald
    ax.add_patch(Rectangle((0, 10.88), 8.5, 0.12, facecolor="#10B981", edgecolor="none"))

    # Course pill badge
    ax.add_patch(
        FancyBboxPatch(
            (0.95, 10.18),
            2.15,
            0.30,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor="#ECFDF5",
            edgecolor="#10B981",
            linewidth=1.0,
        )
    )
    ax.text(2.025, 10.33, "AI201 FINAL PROJECT", fontsize=9, fontweight="bold", color="#047857", ha="center", va="center")

    # Title & Author metadata
    ax.text(0.95, 9.72, "LLM History Project", fontsize=24, fontweight="bold", color="#0F172A", ha="left", va="center")
    ax.text(
        0.95,
        9.34,
        "Enes Onaran   ·   MacBook Pro M4 (16 GB)   ·   github.com/quesentia/tiny-llm-history",
        fontsize=10.2,
        color="#475569",
        ha="left",
        va="center",
    )

    # Clean horizontal divider
    ax.plot([0.95, 7.55], [9.06, 9.06], color="#E2E8F0", linewidth=1.2)

    # User's exact approved paragraphs (only double-space cleaned)
    paragraphs = [
        (
            "Motivation & Goal",
            "For this project, I wanted to understand how modern LLMs work and how they evolved "
            "to get where they are today. I think this is important because for most people, LLMs "
            "are black boxes, and making them easier to understand, and showing that different "
            "modern architectures can be implemented on a single laptop, can be valuable.",
        ),
        (
            "Approach & Key Findings",
            "I used a fixed, custom-curated dataset to make a fair comparison between the "
            "architectures, from GPT-2 → Llama → DeepSeek-style Mixture-of-Experts → "
            "DeepSeek-V4.1-Flash. The results showed steady progress from the first iteration to "
            "the last. I tried to understand what each step in the evolution contributed to model "
            "training. I observed how post-training makes LLMs useful by unlocking tool use and "
            "agency. I also added a ‘look into the future’ section on looped transformers.",
        ),
    ]

    y = 8.62
    for heading, body in paragraphs:
        ax.text(0.95, y, heading, fontsize=12.5, fontweight="bold", color="#0F172A", ha="left", va="top")
        y -= 0.34
        wrapped = textwrap.fill(body, width=76)
        n_lines = wrapped.count("\n") + 1
        ax.text(
            0.95,
            y,
            wrapped,
            fontsize=11.3,
            color="#1E293B",
            ha="left",
            va="top",
            linespacing=1.55,
        )
        y -= n_lines * 0.275 + 0.42

    # Clean compact reference card at bottom summarizing the 4 eras & live demo
    card_top = y - 0.05
    card_h = 1.65
    ax.add_patch(
        FancyBboxPatch(
            (0.95, card_top - card_h),
            6.60,
            card_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor="#F8FAFC",
            edgecolor="#E2E8F0",
            linewidth=1.0,
        )
    )
    ax.text(1.18, card_top - 0.26, "Project Snapshot", fontsize=11, fontweight="bold", color="#047857", ha="left", va="center")
    snapshot_lines = [
        "•  Act I (Architectures): MiniGPT2 → MiniLlama → MiniMoE → MiniDeepSeekFlash (~14.2M active each)",
        "•  Controlled Setup: 180 MB curated mix (TinyStories + FineWeb-Edu), 8,192 BPE, 32.8M tokens",
        "•  Act II (Post-Training): Tool-use SFT + Mini-GRPO on Era 4 (0% → 98% exact match, live CLI)",
        "•  Future Section: Looped / Recurrent-Depth Transformers for latent test-time reasoning",
    ]
    sy = card_top - 0.56
    for ln in snapshot_lines:
        ax.text(1.18, sy, ln, fontsize=8.8, color="#334155", ha="left", va="center")
        sy -= 0.28

    # Subtle footer
    ax.plot([0.95, 7.55], [0.85, 0.85], color="#E2E8F0", linewidth=0.9)
    ax.text(0.95, 0.62, "AI201 Final Project Summary  ·  Enes Onaran", fontsize=8.8, color="#64748B", ha="left", va="center")
    ax.text(7.55, 0.62, "Page 1 of 1", fontsize=8.8, color="#64748B", ha="right", va="center")

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf")
    plt.close(fig)
    print(f"Saved {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_summary_pdf()
