"""Render the plain black-and-white project summary PDF with only the user's exact text.

Usage:
    uv run python scripts/build_summary_pdf.py
"""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_PDF = Path("submission/AI201_Project_Summary.pdf")


def build_summary_pdf() -> None:
    plt.rcParams["pdf.fonttype"] = 42  # TrueType selectable text
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

    fig = plt.figure(figsize=(8.5, 11.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 8.5)
    ax.set_ylim(0, 11.0)
    ax.axis("off")

    title = "LLM History Project"
    p1 = (
        "For this project, I wanted to understand how modern LLMs work and how they evolved "
        "to get where they are today. I think this is important because for most people, LLMs "
        "are black boxes, and making them easier to understand, and showing that different "
        "modern architectures can be implemented on a single laptop, can be valuable."
    )
    p2 = (
        "I used a fixed, custom-curated dataset to make a fair comparison between the "
        "architectures, from GPT-2 → Llama → DeepSeek-style Mixture-of-Experts → "
        "DeepSeek-V4.1-Flash. The results showed steady progress from the first iteration to "
        "the last. I tried to understand what each step in the evolution contributed to model "
        "training. I observed how post-training makes LLMs useful by unlocking tool use and "
        "agency. I also added a ‘look into the future’ section on looped transformers."
    )

    y = 9.95
    ax.text(1.0, y, title, fontsize=16, fontweight="bold", color="#000000", ha="left", va="top")
    y -= 0.50

    for para in (p1, p2):
        wrapped = textwrap.fill(para, width=76)
        n_lines = wrapped.count("\n") + 1
        ax.text(1.0, y, wrapped, fontsize=11.5, color="#000000", ha="left", va="top", linespacing=1.55)
        y -= n_lines * 0.28 + 0.30

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf")
    plt.close(fig)
    print(f"Saved plain {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_summary_pdf()
