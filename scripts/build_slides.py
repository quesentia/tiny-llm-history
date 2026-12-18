"""Generate a presentation-ready 13-slide 16:9 PowerPoint deck (.pptx).

Embeds all 7 real figures from `eval/figures/` with exact aspect-ratio
preservation, custom architectural diagrams, data tables, code diffs,
live CLI output, and presenter notes on every slide.

Opens natively in PowerPoint, Apple Keynote, and Google Slides.

Usage:
    uv run --with python-pptx python scripts/build_slides.py
"""

from __future__ import annotations

from pathlib import Path
import re
import zipfile
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Palette & Layout Constants (matches eval/plot_results.py exactly)
# ---------------------------------------------------------------------------
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BG_SOFT = RGBColor(0xF8, 0xFA, 0xFC)
C_BORDER = RGBColor(0xE2, 0xE8, 0xF0)
C_NAVY = RGBColor(0x0F, 0x17, 0x2A)
C_SLATE_DARK = RGBColor(0x1E, 0x29, 0x3B)
C_MUTED = RGBColor(0x47, 0x55, 0x69)
C_LIGHT_TEXT = RGBColor(0xCB, 0xD5, 0xE1)

# Era accents
C_ERA1 = RGBColor(0x64, 0x74, 0x8B)  # GPT-2 slate
C_ERA2 = RGBColor(0x25, 0x63, 0xEB)  # Llama royal blue
C_ERA3 = RGBColor(0xD9, 0x77, 0x06)  # MoE amber
C_ERA4 = RGBColor(0x10, 0xB9, 0x81)  # DeepSeekFlash emerald
C_ERA4_DARK = RGBColor(0x04, 0x78, 0x57)
C_CORAL = RGBColor(0xEF, 0x44, 0x44)
C_PURPLE = RGBColor(0x7C, 0x3A, 0xED)

# Soft tinted fills
C_EMERALD_TINT = RGBColor(0xEC, 0xFD, 0xF5)
C_BLUE_TINT = RGBColor(0xEF, 0xF6, 0xFF)
C_AMBER_TINT = RGBColor(0xFF, 0xFB, 0xEB)
C_PURPLE_TINT = RGBColor(0xF5, 0xF3, 0xFF)
C_CORAL_TINT = RGBColor(0xFE, 0xF2, 0xF2)

FONT_SANS = "Helvetica Neue"
FONT_MONO = "Menlo"

FIG_DIR = Path("eval/figures")
OUT_PATH = Path("slides/AI201_Tiny_LLM_History.pptx")
TOTAL_SLIDES = 13


# ---------------------------------------------------------------------------
# Reusable Drawing Helpers
# ---------------------------------------------------------------------------
def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    line_pt: float = 1.0,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        shape.adjustments[0] = 0.06
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if line_color is not None:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_pt)
    else:
        shape.line.fill.background()
    return shape


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_size: int = 14,
    bold: bool = False,
    color: RGBColor = C_NAVY,
    font_name: str = FONT_SANS,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: int = 13,
    text_color: RGBColor = C_SLATE_DARK,
    lead_color: RGBColor = C_NAVY,
    space_after: int = 6,
):
    """Add clean bullets where each item is (bold_lead, body_text)."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r_dot = p.add_run()
        r_dot.text = "•  "
        r_dot.font.name = FONT_SANS
        r_dot.font.size = Pt(font_size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = C_ERA4_DARK

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_SANS
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = lead_color

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_SANS
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = text_color
    return tb


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    """Embed image preserving exact aspect ratio, centered inside (left, top, max_w, max_h)."""
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    aspect = px_w / px_h
    box_aspect = max_w / max_h
    if aspect >= box_aspect:
        w = max_w
        h = max_w / aspect
    else:
        h = max_h
        w = max_h * aspect
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_chrome(
    slide,
    section: str,
    title: str,
    subtitle: str,
    slide_num: int,
    accent: RGBColor = C_ERA4,
) -> None:
    """Standard clean white header & footer chrome for content slides."""
    set_bg(slide, C_WHITE)
    # Top slim accent bar
    add_rect(slide, 0, 0, 13.333, 0.08, accent)

    # Category pill
    pill = add_rect(slide, 0.6, 0.28, 2.55, 0.28, C_BG_SOFT, line_color=accent, line_pt=1.0, rounded=True)
    pill.text_frame.word_wrap = False
    pill.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = pill.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = section.upper()
    r.font.name = FONT_SANS
    r.font.size = Pt(9.5)
    r.font.bold = True
    r.font.color.rgb = accent

    # Title & subtitle
    add_textbox(slide, 0.6, 0.60, 12.1, 0.48, title, font_size=24, bold=True, color=C_NAVY)
    if subtitle:
        add_textbox(slide, 0.6, 1.07, 12.1, 0.34, subtitle, font_size=13, color=C_MUTED)

    # Subtle header divider
    add_rect(slide, 0.6, 1.43, 12.133, 0.015, C_BORDER)

    # Footer
    add_rect(slide, 0.6, 7.08, 12.133, 0.012, C_BORDER)
    add_textbox(
        slide,
        0.6,
        7.12,
        9.5,
        0.28,
        "From GPT-2 to Agentic LLMs (2019–2026)  ·  AI201 Final Project  ·  MacBook Pro M4 (16 GB)",
        font_size=9.5,
        color=C_MUTED,
    )
    add_textbox(
        slide,
        11.2,
        7.12,
        1.533,
        0.28,
        f"{slide_num} / {TOTAL_SLIDES}",
        font_size=9.5,
        bold=True,
        color=C_MUTED,
        align=PP_ALIGN.RIGHT,
    )


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


def style_table_cell(
    cell,
    text: str,
    font_size: int = 11.5,
    bold: bool = False,
    color: RGBColor = C_NAVY,
    fill_color: RGBColor | None = None,
    align: PP_ALIGN = PP_ALIGN.LEFT,
) -> None:
    if fill_color is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill_color
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.1)
    cell.margin_right = Inches(0.1)
    cell.margin_top = Inches(0.05)
    cell.margin_bottom = Inches(0.05)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_SANS
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color


def add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    accent: RGBColor,
    bg: RGBColor = C_BG_SOFT,
) -> None:
    add_rect(slide, left, top, width, height, bg, line_color=accent, line_pt=1.3, rounded=True)
    add_textbox(slide, left + 0.12, top + 0.08, width - 0.24, height * 0.55, value, font_size=19, bold=True, color=accent, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(slide, left + 0.12, top + height * 0.56, width - 0.24, height * 0.38, label, font_size=10.5, color=C_SLATE_DARK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.TOP)


def fix_keynote_ooxml(pptx_path: Path) -> None:
    """Fix python-pptx's missing <p:notesMasterIdLst> and stale screen4x3 attribute.

    Apple Keynote strictly validates OOXML presentation.xml:
      1. When notes slides exist, <p:notesMasterIdLst> must reference the
         notesMaster relationship ID right after </p:sldMasterIdLst>.
      2. Custom 16:9 slide sizes should not carry a conflicting type="screen4x3".
    """
    tmp_path = pptx_path.with_suffix(".tmp.pptx")
    with zipfile.ZipFile(pptx_path, "r") as src:
        rels_xml = src.read("ppt/_rels/presentation.xml.rels").decode("utf-8")
        m = re.search(
            r'Id="(rId\d+)"[^>]*Type="http://schemas\.openxmlformats\.org/officeDocument/2006/relationships/notesMaster"',
            rels_xml,
        )
        notes_rid = m.group(1) if m else None

        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as dst:
            for item in src.infolist():
                data = src.read(item.filename)
                if item.filename == "ppt/presentation.xml":
                    txt = data.decode("utf-8")
                    if notes_rid and "<p:notesMasterIdLst>" not in txt:
                        txt = txt.replace(
                            "</p:sldMasterIdLst>",
                            f'</p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="{notes_rid}"/></p:notesMasterIdLst>',
                            1,
                        )
                    txt = txt.replace(' type="screen4x3"', "")
                    data = txt.encode("utf-8")
                dst.writestr(item, data)
    tmp_path.replace(pptx_path)


# ---------------------------------------------------------------------------
# Build Individual Slides (1..13)
# ---------------------------------------------------------------------------
def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # =======================================================================
    # SLIDE 1 — Title Slide (Dark Navy Hero)
    # =======================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_NAVY)
    add_rect(s1, 0, 0, 13.333, 0.12, C_ERA4)

    # Top badge
    b = add_rect(s1, 0.8, 0.85, 3.6, 0.38, C_SLATE_DARK, line_color=C_ERA4, line_pt=1.2, rounded=True)
    b.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = b.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "AI201 FINAL PROJECT  ·  2026"
    r.font.name = FONT_SANS
    r.font.size = Pt(11)
    r.font.bold = True
    r.font.color.rgb = C_ERA4

    add_textbox(
        s1, 0.8, 1.50, 11.7, 1.4,
        "From GPT-2 to Agentic LLMs",
        font_size=44, bold=True, color=C_WHITE,
    )
    add_textbox(
        s1, 0.8, 2.55, 11.5, 0.9,
        "A Controlled, Laptop-Trainable Study of Open-Source LLM Architecture (2019–2026)\n"
        "& MiniDeepSeekFlash Post-Training",
        font_size=21, color=C_LIGHT_TEXT,
    )

    # 5 progression pills across middle-bottom
    eras = [
        ("2019", "MiniGPT2", "MHA · GELU", C_ERA1),
        ("2023–24", "MiniLlama", "RoPE · GQA · SwiGLU", C_ERA2),
        ("2024–25", "MiniMoE", "DeepSeek-V3 MoE", C_ERA3),
        ("2026", "MiniDeepSeekFlash", "CED · CSA2 · Engram", C_ERA4),
        ("Act II", "R1 Micro-Agent", "SFT + Mini-GRPO", C_PURPLE),
    ]
    start_x = 0.8
    card_w = 2.18
    gap = 0.21
    for i, (yr, name, desc, col) in enumerate(eras):
        x = start_x + i * (card_w + gap)
        add_rect(s1, x, 4.15, card_w, 1.35, C_SLATE_DARK, line_color=col, line_pt=1.5, rounded=True)
        add_rect(s1, x, 4.15, card_w, 0.08, col)
        add_textbox(s1, x + 0.12, 4.30, card_w - 0.24, 0.28, yr, font_size=10.5, bold=True, color=col)
        add_textbox(s1, x + 0.12, 4.58, card_w - 0.24, 0.36, name, font_size=14.5, bold=True, color=C_WHITE)
        add_textbox(s1, x + 0.12, 4.98, card_w - 0.24, 0.42, desc, font_size=10.5, color=C_LIGHT_TEXT)

    add_textbox(
        s1, 0.8, 6.25, 11.7, 0.65,
        "Enes Onaran   ·   Trained end-to-end from scratch on a MacBook Pro M4 (16 GB, PyTorch MPS bfloat16)\n"
        "Code & Reproducible Benchmarks: github.com/quesentia/tiny-llm-history",
        font_size=12.5, color=C_LIGHT_TEXT,
    )
    set_notes(
        s1,
        "Welcome! Inspired by the prompt to build a minimalistic, laptop-trainable version of DeepSeek-V4.1-Flash-1017 "
        "and its dataset, I reconstructed 7 years of open-source LLM history in one controlled laboratory on a single "
        "MacBook Pro M4—matching all 4 architectural eras on ~14.2M active parameters, then applying R1-style SFT and "
        "GRPO post-training without changing a single layer.",
    )

    # =======================================================================
    # SLIDE 2 — The Two Coupled Axes of LLM Progress
    # =======================================================================
    s2 = prs.slides.add_slide(blank)
    add_chrome(
        s2,
        "Narrative Arc",
        "The Two Coupled Axes of Open-Source LLM Progress",
        "Why DeepSeek-V4.1-Flash exists: R1's reasoning revolution broke inference economics and forced an architectural redesign.",
        2,
        accent=C_ERA2,
    )

    # Top band: Act I Architecture axis
    add_rect(s2, 0.6, 1.65, 12.13, 2.35, C_BG_SOFT, line_color=C_BORDER, rounded=True)
    add_textbox(s2, 0.8, 1.75, 11.7, 0.35, "AXIS 1 (ACT I) — ARCHITECTURAL EVOLUTION: HOW WE MAP TOKENS TO LOGITS EFFICIENTLY", font_size=11.5, bold=True, color=C_ERA2)

    arch_boxes = [
        ("Era 1 · GPT-2 (2019)", "Classic dense Transformer.\nLearned wpe, LayerNorm,\nfull MHA, 4x GELU.", C_ERA1),
        ("Era 2 · Llama (2023–24)", "Modern dense standard.\nRoPE, RMSNorm, SwiGLU,\nGQA (3x smaller KV).", C_ERA2),
        ("Era 3 · DeepSeek-V3 MoE", "Sparse capacity scaling.\n1 shared + 8 routed (top-2),\naux-loss-free balancing.", C_ERA3),
        ("Era 4 · DeepSeek-V4.1-Flash", "Built for agentic inference.\nCED split, CSA2 KV reuse,\nSWA, Engram memory.", C_ERA4),
    ]
    for i, (h, body, col) in enumerate(arch_boxes):
        x = 0.85 + i * 2.95
        add_rect(s2, x, 2.20, 2.68, 1.55, C_WHITE, line_color=col, line_pt=1.8, rounded=True)
        add_textbox(s2, x + 0.12, 2.28, 2.44, 0.34, h, font_size=11.5, bold=True, color=col)
        add_textbox(s2, x + 0.12, 2.65, 2.44, 1.02, body, font_size=10.8, color=C_SLATE_DARK)
        if i < 3:
            add_textbox(s2, x + 2.69, 2.78, 0.26, 0.4, "→", font_size=18, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Bottom band: Act II Training Paradigm & Feedback Loop
    add_rect(s2, 0.6, 4.25, 12.13, 2.55, C_PURPLE_TINT, line_color=C_PURPLE, line_pt=1.4, rounded=True)
    add_textbox(s2, 0.8, 4.38, 11.7, 0.35, "AXIS 2 (ACT II) — TRAINING PARADIGM SHIFT: TURNING A BASE PREDICTOR INTO A REASONER & AGENT", font_size=11.5, bold=True, color=C_PURPLE)
    add_bullets(
        s2, 0.85, 4.80, 11.6, 1.9,
        [
            ("DeepSeek-R1 (Jan 2025) changed ZERO neural network layers:", "It used the exact DeepSeek-V3 architecture, but added verifiable-reward RL (GRPO) to unlock <think>...</think> reasoning and multi-turn tool loops."),
            ("Why that broke inference economics:", "Agentic workloads produce massive repeated prefills (tool outputs, codebases) and multi-thousand-token CoT trajectories that explode KV-cache VRAM."),
            ("Direct architectural response (Era 4, 2026):", "DeepSeek-V4.1-Flash redesigned the Transformer around a lighter prefill Encoder (CED), cross-layer KV reuse + SWA (8–12x smaller KV), and sparse O(1) Engram memory."),
        ],
        font_size=12.5,
        space_after=8,
    )
    set_notes(
        s2,
        "The single most important insight of this project is that LLM architecture and post-training co-evolve. "
        "DeepSeek-R1 didn't change a single layer of DeepSeek-V3, yet by unleashing long chain-of-thought and multi-turn "
        "agent loops, it made KV-cache memory and prefill cost the #1 bottleneck—directly motivating DeepSeek-V4.1-Flash.",
    )

    # =======================================================================
    # SLIDE 3 — Curated Dataset & Why val_bpb Matters
    # =======================================================================
    s3 = prs.slides.add_slide(blank)
    add_chrome(
        s3,
        "Phase 1 · Data & Tokenizer",
        "Curated Corpus Pipeline & Why We Evaluate with val_bpb",
        "180 MB clean English mix (60% narrative / 40% educational) + custom 8,192-vocab byte-level BPE tokenizer.",
        3,
        accent=C_ERA2,
    )

    # Left card: Curation funnel
    add_rect(s3, 0.6, 1.65, 5.25, 5.15, C_BG_SOFT, line_color=C_BORDER, rounded=True)
    add_textbox(s3, 0.8, 1.78, 4.85, 0.35, "Transparent Curation Funnel (data/build_dataset.py)", font_size=13.5, bold=True, color=C_NAVY)
    add_bullets(
        s3, 0.8, 2.22, 4.85, 4.4,
        [
            ("60% TinyStories (108 MB):", "128,216 streamed → 127,088 kept (99.1%). Dropped 1,100 exact duplicates & 28 short fragments. Ensures fluent grammar at 14M scale."),
            ("40% FineWeb-Edu (72 MB):", "23,905 streamed → 22,124 kept (92.5%). Dropped 1,561 long outliers, 191 URL-heavy docs, 22 low-alpha. Supplies facts & n-grams for MoE + Engram."),
            ("Zero-Leakage Splits:", "142,620 train docs (45.7M tok) / 6,592 val docs (2.13M tok), stratified by domain, verified 0 exact overlap."),
            ("Custom 8,192-Vocab BPE:", "Byte-level (0 <unk>), with 10 Act II special tokens (<|think|>, <|tool|>, <|obs|>...) reserved at IDs 0..9 and exact per-token UTF-8 byte lengths."),
        ],
        font_size=12.5,
        space_after=11,
    )

    # Right: fig6 + callout
    add_picture_fit(s3, FIG_DIR / "fig6_tokenizer_fertility.png", 6.05, 1.68, 6.68, 3.65)
    add_rect(s3, 6.05, 5.48, 6.68, 1.32, C_BLUE_TINT, line_color=C_ERA2, line_pt=1.3, rounded=True)
    add_textbox(s3, 6.22, 5.56, 6.34, 0.30, "Why Bits-Per-Byte (val_bpb) Instead of Perplexity?", font_size=12.5, bold=True, color=C_ERA2)
    add_textbox(
        s3, 6.22, 5.88, 6.34, 0.85,
        "On 5 matched English/Turkish passages, our EN-trained tokenizer splits Turkish into 2.74× more tokens (4.62 vs. 1.42 tok/word). "
        "Token-level perplexity is biased by fertility; val_bpb = total_nats / (ln 2 · UTF-8 bytes) is completely tokenizer-agnostic.",
        font_size=11, color=C_SLATE_DARK,
    )
    set_notes(
        s3,
        "Instead of dumping raw web text, we built a reproducible streaming curation pipeline combining 60% TinyStories "
        "and 40% FineWeb-Edu. Notice the parallel English vs Turkish fertility chart: Turkish uses 2.74x more tokens for "
        "identical meaning, proving why bits-per-byte (val_bpb) is the right universal evaluation metric.",
    )

    # =======================================================================
    # SLIDE 4 — Scientific Fairness Protocol & Parameter Parity
    # =======================================================================
    s4 = prs.slides.add_slide(blank)
    add_chrome(
        s4,
        "Act I · Experimental Protocol",
        "Apples-to-Apples Scientific Fairness Across All 4 Eras",
        "Every model matched within ±1.2% on active non-embedding parameters, identical 32.8M-token stream, optimizer & seed=42.",
        4,
        accent=C_ERA4,
    )

    # Parity table
    rows, cols = 5, 6
    tbl_shape = s4.shapes.add_table(rows, cols, Inches(0.6), Inches(1.70), Inches(12.13), Inches(3.25))
    tbl = tbl_shape.table
    col_widths = [2.45, 1.75, 1.85, 2.05, 1.95, 2.08]
    for ci, w in enumerate(col_widths):
        tbl.columns[ci].width = Inches(w)

    headers = ["Era / Model", "Active Non-Emb", "Parity vs GPT-2", "Total Non-Emb", "KV @ 512 (BF16)", "KV @ 8K (BF16)"]
    for ci, h in enumerate(headers):
        style_table_cell(tbl.cell(0, ci), h, font_size=11.5, bold=True, color=C_WHITE, fill_color=C_NAVY, align=PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT)

    data = [
        ["1. MiniGPT2 (2019)", "14.20M", "ref (+0.00%)", "14.20M", "12,288 B/tok", "12,288 B/tok"],
        ["2. MiniLlama (2023–24)", "14.36M", "+1.14%", "14.36M", "4,096 B/tok (3.0×↓)", "4,096 B/tok (3.0×↓)"],
        ["3. MiniMoE (2024–25)", "14.24M", "+0.28%", "36.35M (2.56×)", "4,096 B/tok (3.0×↓)", "4,096 B/tok (3.0×↓)"],
        ["4. MiniDeepSeekFlash (2026)", "14.29M", "+0.64%", "41.57M (+4.19M Eng)", "1,408 B/tok (8.7×↓)", "1,048 B/tok (11.7×↓)"],
    ]
    for ri, row in enumerate(data, start=1):
        is_hero = ri == 4
        bg = C_EMERALD_TINT if is_hero else (C_BG_SOFT if ri % 2 == 0 else C_WHITE)
        for ci, val in enumerate(row):
            style_table_cell(
                tbl.cell(ri, ci),
                val,
                font_size=11.5,
                bold=is_hero or ci == 0,
                color=C_ERA4_DARK if is_hero else C_NAVY,
                fill_color=bg,
                align=PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT,
            )

    # Bottom verification cards
    add_textbox(s4, 0.6, 5.20, 12.1, 0.35, "Automated Pre-Training Verification Suite (tests/test_models.py — All Passed Before Sweeps)", font_size=12.5, bold=True, color=C_NAVY)
    add_kpi_card(s4, 0.6, 5.62, 3.85, 1.18, "0.00 Leakage", "Causal-mask invariance (plain & cached prefill)", C_ERA2, C_BLUE_TINT)
    add_kpi_card(s4, 4.74, 5.62, 3.85, 1.18, "≤ 4.8e-7 Diff", "KV-cache equivalence incl. SWA eviction & Engram", C_ERA4_DARK, C_EMERALD_TINT)
    add_kpi_card(s4, 8.88, 5.62, 3.85, 1.18, "Exact Match", "Live measured KVCache bytes == analytical formula", C_ERA3, C_AMBER_TINT)
    set_notes(
        s4,
        "Scientific fairness is the backbone of Act I. All 4 eras match active non-embedding parameters within 1.14% "
        "around 14.2M, and train on the exact same 32.8M-token batch stream with identical AdamW + cosine schedule. "
        "Before running a single training step, every architecture passed strict causal leakage, SWA KV-cache equivalence, "
        "and finite-loss overfit tests.",
    )

    # =======================================================================
    # SLIDE 5 — Architectural Diff: Era 1 -> Era 2 -> Era 3
    # =======================================================================
    s5 = prs.slides.add_slide(blank)
    add_chrome(
        s5,
        "Act I · Architectural Diffs",
        "Seven Years of Architectural Upgrades: Eras 1 → 2 → 3",
        "Self-contained nanoGPT-style files let us isolate every single architectural leap cleanly.",
        5,
        accent=C_ERA3,
    )

    cards = [
        (
            "Era 1 · MiniGPT2 (2019)",
            "models/era1_gpt2.py",
            C_ERA1,
            C_BG_SOFT,
            "x = wte(idx) + wpe(pos)\n\n"
            "# Pre-Norm LayerNorm (w/ bias)\n"
            "x = x + MHA_6Q_6KV(LN(x))\n"
            "x = x + GELU_4x(LN(x))\n\n"
            "# KV: 6 heads x 8L = 12,288 B/tok",
            "Classic baseline: learned absolute positions can't extrapolate; full MHA stores 3x redundant K/V heads.",
        ),
        (
            "Era 2 · MiniLlama (2023–24)",
            "models/era2_llama.py",
            C_ERA2,
            C_BLUE_TINT,
            "x = tok_emb(idx)  # No wpe!\n\n"
            "# RMSNorm + RoPE + GQA (no bias)\n"
            "q, k = apply_rope(q, k, cos, sin)\n"
            "x = x + GQA_6Q_2KV(RMS(x))\n"
            "x = x + SwiGLU_1216(RMS(x))\n\n"
            "# KV: 2 heads x 8L = 4,096 B/tok",
            "4 clean upgrades: RoPE relative positions, faster RMSNorm, 3x smaller GQA KV cache, and wider SwiGLU.",
        ),
        (
            "Era 3 · MiniMoE (2024–25)",
            "models/era3_moe.py",
            C_ERA3,
            C_AMBER_TINT,
            "# Identical RMSNorm + RoPE + GQA\n"
            "s = sigmoid(router(x))\n"
            "idx = topk(s + e_bias, k=2)\n"
            "w = norm(s[idx])\n"
            "out = shared_exp(x) + sum(w*E[idx])\n\n"
            "# Aux-loss-free bias update:\n"
            "e_bias += gamma * sign(1/E - load)",
            "Pure FFN diff over Era 2: 2.56x total capacity (36.4M) at identical 14.2M active params via DeepSeek-V3 MoE.",
        ),
    ]
    for i, (title_c, fname, col, tint, code, takeaway) in enumerate(cards):
        x = 0.6 + i * 4.11
        add_rect(s5, x, 1.68, 3.91, 5.15, tint, line_color=col, line_pt=1.5, rounded=True)
        add_rect(s5, x, 1.68, 3.91, 0.09, col)
        add_textbox(s5, x + 0.16, 1.84, 3.59, 0.36, title_c, font_size=14, bold=True, color=col)
        add_textbox(s5, x + 0.16, 2.18, 3.59, 0.26, fname, font_size=10, color=C_MUTED, font_name=FONT_MONO)

        # Code box
        add_rect(s5, x + 0.14, 2.52, 3.63, 2.40, C_NAVY, rounded=True)
        add_textbox(s5, x + 0.22, 2.66, 3.47, 2.20, code, font_size=10.6, color=C_WHITE, font_name=FONT_MONO)

        # Takeaway
        add_textbox(s5, x + 0.16, 5.10, 3.59, 1.55, takeaway, font_size=12, color=C_SLATE_DARK)
    set_notes(
        s5,
        "Following Karpathy's nanoGPT philosophy, each era is a single clean file. Era 1 to Era 2 swaps in RoPE, "
        "RMSNorm, GQA, and SwiGLU. Era 2 to Era 3 holds attention 100% identical and replaces only the FFN with "
        "DeepSeek-V3 fine-grained MoE plus auxiliary-loss-free bias load balancing.",
    )

    # =======================================================================
    # SLIDE 6 — Deep Dive: Era 4 MiniDeepSeekFlash Architecture
    # =======================================================================
    s6 = prs.slides.add_slide(blank)
    add_chrome(
        s6,
        "Era 4 · DeepSeek-V4.1-Flash",
        "Inside MiniDeepSeekFlash: CED + CSA2 KV Reuse + SWA + Mini-Engram",
        "Faithfully preserves the 4 defining innovations of DeepSeek-V4.1-Flash-1017 at laptop scale (14.29M active non-emb).",
        6,
        accent=C_ERA4,
    )

    # Left visual stack: Causal Encoder (L0..L3)
    add_rect(s6, 0.6, 1.65, 5.85, 3.55, C_BLUE_TINT, line_color=C_ERA2, line_pt=1.5, rounded=True)
    add_textbox(s6, 0.8, 1.75, 5.45, 0.34, "CAUSAL ENCODER (L0–L3) · Lighter Prefill: 4.83M Active", font_size=12, bold=True, color=C_ERA2)
    add_textbox(s6, 0.8, 2.07, 5.45, 0.25, "1 Shared + 8 Routed (top-1 active, d_expert=352)", font_size=10, color=C_MUTED)

    enc_layers = [
        ("L0", "Full GQA (Anchor #0)", "Stores global KV", C_ERA2),
        ("L1", "SWA (W=128) + Mini-Engram #1", "Bounded O(W) KV + O(1) n-gram lookup", C_ERA4_DARK),
        ("L2", "CSA2 Reuse (→ L0)", "0 extra KV bytes · 0 K/V projections", C_ERA3),
        ("L3", "SWA (W=128)", "Local encoder refinement", C_ERA2),
    ]
    for i, (lid, mode, desc, col) in enumerate(enc_layers):
        y = 2.40 + i * 0.66
        add_rect(s6, 0.8, y, 5.45, 0.56, C_WHITE, line_color=col, line_pt=1.2, rounded=True)
        add_textbox(s6, 0.90, y + 0.08, 0.55, 0.40, lid, font_size=12, bold=True, color=col, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s6, 1.45, y + 0.06, 2.45, 0.44, mode, font_size=10.5, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s6, 3.90, y + 0.06, 2.28, 0.44, desc, font_size=9.5, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE)

    # Arrow between Encoder and Decoder
    add_textbox(s6, 6.45, 3.15, 0.43, 0.55, "→", font_size=26, bold=True, color=C_ERA4_DARK, align=PP_ALIGN.CENTER)

    # Right visual stack: Causal Decoder (L4..L7)
    add_rect(s6, 6.88, 1.65, 5.85, 3.55, C_EMERALD_TINT, line_color=C_ERA4, line_pt=1.5, rounded=True)
    add_textbox(s6, 7.08, 1.75, 5.45, 0.34, "CAUSAL DECODER (L4–L7) · 1.96× Heavier: 9.45M Active", font_size=12, bold=True, color=C_ERA4_DARK)
    add_textbox(s6, 7.08, 2.07, 5.45, 0.25, "1 Shared + 8 Routed (top-2 active, d_expert=576) — mirrors 16B/8B CED", font_size=10, color=C_MUTED)

    dec_layers = [
        ("L4", "Full GQA (Anchor #1)", "Stores global decoder KV", C_ERA4_DARK),
        ("L5", "CSA2 Reuse (→ L4) + Engram #2", "0 KV bytes + O(1) n-gram lookup", C_ERA4_DARK),
        ("L6", "SWA (W=128)", "Local decoder refinement", C_ERA2),
        ("L7", "CSA2 Reuse (→ L4)", "0 extra KV bytes · 0 K/V projections", C_ERA3),
    ]
    for i, (lid, mode, desc, col) in enumerate(dec_layers):
        y = 2.40 + i * 0.66
        add_rect(s6, 7.08, y, 5.45, 0.56, C_WHITE, line_color=col, line_pt=1.2, rounded=True)
        add_textbox(s6, 7.18, y + 0.08, 0.55, 0.40, lid, font_size=12, bold=True, color=col, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s6, 7.73, y + 0.06, 2.45, 0.44, mode, font_size=10.5, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s6, 10.18, y + 0.06, 2.28, 0.44, desc, font_size=9.5, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE)

    # Bottom 2 boxes: Preserved vs Simplified
    add_rect(s6, 0.6, 5.38, 5.85, 1.50, C_BG_SOFT, line_color=C_ERA4, line_pt=1.2, rounded=True)
    add_textbox(s6, 0.8, 5.46, 5.45, 0.30, "Mini-Engram Conditional Memory (4.19M Sparse Params)", font_size=11.5, bold=True, color=C_ERA4_DARK)
    add_textbox(
        s6, 0.8, 5.78, 5.45, 1.02,
        "Hashes strictly causal bigrams (xₜ₋₁, xₜ) & trigrams (xₜ₋₂, xₜ₋₁, xₜ) into 4 prime-sized tables (16,381 × 32) "
        "and fuses retrieved memory into the residual stream via a learned RMSNorm + sigmoid context gate.",
        font_size=10.8, color=C_SLATE_DARK,
    )

    add_rect(s6, 6.88, 5.38, 5.85, 1.50, C_BG_SOFT, line_color=C_BORDER, line_pt=1.2, rounded=True)
    add_textbox(s6, 7.08, 5.46, 5.45, 0.30, "Honest Laptop Simplifications vs. Real 552B+196B Model", font_size=11.5, bold=True, color=C_NAVY)
    add_textbox(
        s6, 7.08, 5.78, 5.45, 1.02,
        "Text-only (no native vision encoder) and clean pure-PyTorch reference ops (no custom CUDA DeepGEMM or FP4 KV kernels; "
        "analytical FP4 savings are plotted alongside exact measured BF16 KV cache).",
        font_size=10.5, color=C_SLATE_DARK,
    )
    set_notes(
        s6,
        "Here is MiniDeepSeekFlash layer by layer. Only 2 of 8 layers (L0 and L4) ever grow with sequence length—the "
        "other 6 are bounded sliding-window or zero-byte KV-reuse layers. Meanwhile, the Decoder allocates 1.96x more "
        "active parameters per layer than the Encoder, mirroring DeepSeek-V4.1-Flash's 16B/8B CED split, and Mini-Engram "
        "injects O(1) hashed bigram/trigram memory at L1 and L5.",
    )

    # =======================================================================
    # SLIDE 7 — Act I Quality Results (fig1)
    # =======================================================================
    s7 = prs.slides.add_slide(blank)
    add_chrome(
        s7,
        "Act I · Quality Results",
        "Monotonic Quality Improvement Across All 4 Eras (Matched Active Params)",
        "MiniDeepSeekFlash achieves #1 val_bpb overall, on narrative prose, and on educational text—despite 6/8 layers using SWA or KV reuse.",
        7,
        accent=C_ERA4,
    )
    add_picture_fit(s7, FIG_DIR / "fig1_val_bpb_curves.png", 0.55, 1.52, 12.23, 4.18)

    add_kpi_card(s7, 0.6, 5.82, 2.85, 1.12, "1.253 → 1.069", "Overall val_bpb (-14.6% drop)", C_ERA4_DARK, C_EMERALD_TINT)
    add_kpi_card(s7, 3.69, 5.82, 2.85, 1.12, "2.5× Fewer Tokens", "Era 4 @ 13.1M beats GPT-2 @ 32.8M", C_ERA2, C_BLUE_TINT)
    add_kpi_card(s7, 6.78, 5.82, 2.85, 1.12, "#1 Both Domains", "0.7364 Narr · 1.6224 Edu bpb", C_ERA3, C_AMBER_TINT)
    add_kpi_card(s7, 9.87, 5.82, 2.85, 1.12, "8.7× Smaller KV", "1,408 vs. 12,288 B/tok @ 512", C_ERA4_DARK, C_EMERALD_TINT)
    set_notes(
        s7,
        "Every single architectural era produced a clean, monotonic drop in validation bits-per-byte across the full "
        "32.8M-token run: 1.2527 for GPT-2, 1.1077 for Llama, 1.0799 for MoE, and 1.0694 for MiniDeepSeekFlash. "
        "That equals a 2.5x architectural data/compute multiplier: Era 4 at 13.1M tokens (1.2295) already beats GPT-2's "
        "full 32.8M-token run (1.2527) at identical 14.2M active parameters—and beats Llama's 32.8M run by 24.6M tokens (1.33x)!",
    )

    # =======================================================================
    # SLIDE 8 — Act I Efficiency: KV Scaling & Agent Latency (fig2 + fig4)
    # =======================================================================
    s8 = prs.slides.add_slide(blank)
    add_chrome(
        s8,
        "Act I · Inference Economics",
        "KV-Cache Scaling (11.7×↓ BF16 / 46.9×↓ FP4) & Agent Latency Profile",
        "Architectural memory savings vs. eager-Python MoE kernel-launch reality on Apple Silicon M4.",
        8,
        accent=C_ERA4,
    )
    add_picture_fit(s8, FIG_DIR / "fig2_kv_cache_scaling.png", 0.55, 1.48, 12.23, 2.68)
    add_picture_fit(s8, FIG_DIR / "fig4_prefill_decode_agent.png", 0.55, 4.20, 8.75, 2.75)

    add_rect(s8, 9.45, 4.30, 3.28, 2.58, C_AMBER_TINT, line_color=C_ERA3, line_pt=1.3, rounded=True)
    add_textbox(s8, 9.60, 4.40, 2.98, 0.34, "Systems Reality Check", font_size=12.5, bold=True, color=C_ERA3)
    add_textbox(
        s8, 9.60, 4.78, 2.98, 2.02,
        "• Measured KV at 448 tok drops 8.4× (5,376 KB → 640 KB).\n\n"
        "• At batch=1 in eager PyTorch, MoE/Flash decode is kernel-launch bound (~9–10 ms/tok vs. 1.2–2.1 ms dense).\n\n"
        "• Production engines (DeepGEMM fused CUDA kernels) eliminate dispatch overhead.",
        font_size=10.3, color=C_SLATE_DARK,
    )
    set_notes(
        s8,
        "Top: across 256 to 8,192 tokens, Era 4's SWA layers amortize out so KV cache drops to 1,048 bytes/token (11.7x "
        "smaller than GPT-2, or 46.9x with FP4)—shrinking 16 concurrent 8K agent sessions from 1.5 GB to 131 MB. "
        "Bottom: honest systems measurement on M4—in eager Python at batch=1, MoE dispatch is kernel-launch bound, "
        "highlighting why real frontier MoE models pair architecture with fused grouped-GEMM CUDA kernels.",
    )

    # =======================================================================
    # SLIDE 9 — Controlled Ablation 1: Mini-Engram (fig3)
    # =======================================================================
    s9 = prs.slides.add_slide(blank)
    add_chrome(
        s9,
        "Act I · Ablation 1",
        "Mini-Engram Conditional Memory: 3.2× Larger Gain on Factual Text",
        "Controlled A/B test on MiniDeepSeekFlash (with vs. without Engram) at matched active FLOPs & 32.8M tokens.",
        9,
        accent=C_ERA4,
    )
    add_picture_fit(s9, FIG_DIR / "fig3_engram_ablation.png", 0.55, 1.62, 7.85, 5.20)

    # Right stacked insight cards
    insights = [
        ("Key Discovery: 25× Domain Inversion!", "CED+CSA2+SWA alone boosts Narrative (-0.0073) but leaves Factual flat (-0.0010, 0.13×). Adding Engram flips this to 3.21× (-0.0096 Factual)—delivering 90% of Era 4's factual gain over MoE!", C_ERA4_DARK, C_EMERALD_TINT),
        ("Coupled Division of Labor (< 1.4% Cost)", "CED/SWA buys an 8.7×–12× smaller KV cache & local fluency; Engram pays back the factual-recall tax in O(1) sparse memory (7,370 vs. 7,474 tok/s).", C_ERA2, C_BLUE_TINT),
        ("Context Gate Opened Organically", "The learned RMSNorm+sigmoid context gate jumped from 0.497 → 0.700 in the first 200 steps and stayed ~0.69—actively routing n-gram memory.", C_ERA3, C_AMBER_TINT),
    ]
    for i, (t, body, col, tint) in enumerate(insights):
        y = 1.72 + i * 1.72
        add_rect(s9, 8.60, y, 4.13, 1.54, tint, line_color=col, line_pt=1.3, rounded=True)
        add_textbox(s9, 8.76, y + 0.08, 3.81, 0.32, t, font_size=11.5, bold=True, color=col)
        add_textbox(s9, 8.76, y + 0.41, 3.81, 1.08, body, font_size=10.2, color=C_SLATE_DARK)
    set_notes(
        s9,
        "This is the most original finding of the whole project: CED+CSA2/SWA and Engram are NOT independent tricks—"
        "they form a coupled division of labor. Moving from MoE to Flash WITHOUT Engram improved narrative by -0.0073 "
        "but left educational/factual nearly flat at -0.0010 (a 0.13x edu/narr ratio). Turning on Engram flipped that "
        "ratio by 25x to 3.21x (-0.0096 educational vs -0.0030 narrative), accounting for 90% of Era 4's entire factual "
        "gain over MoE at less than 1.4% throughput cost!",
    )

    # =======================================================================
    # SLIDE 10 — Controlled Ablation 2: MoE Load Balancing (fig5)
    # =======================================================================
    s10 = prs.slides.add_slide(blank)
    add_chrome(
        s10,
        "Act I · Ablation 2",
        "DeepSeek-V3 Aux-Loss-Free Balancing: Both Higher Quality & +71% Speed",
        "Controlled A/B test on MiniMoE comparing non-grad expert bias balancing vs. --no-load-balance.",
        10,
        accent=C_ERA3,
    )
    add_picture_fit(s10, FIG_DIR / "fig5_moe_load_balance.png", 0.55, 1.52, 12.23, 3.92)

    add_rect(s10, 0.6, 5.58, 5.90, 1.35, C_EMERALD_TINT, line_color=C_ERA4, line_pt=1.3, rounded=True)
    add_textbox(s10, 0.78, 5.66, 5.54, 0.30, "Quality & Utilization Win (Zero Auxiliary Loss Distortion)", font_size=12, bold=True, color=C_ERA4_DARK)
    add_textbox(
        s10, 0.78, 5.98, 5.54, 0.88,
        "Balanced routing stays razor-flat at 12.5% per expert (val CV=0.02, per-layer 0.06) and achieves better val_bpb "
        "(1.0799 vs. 1.0838), without adding any auxiliary loss gradient that fights the language modeling objective.",
        font_size=10.8, color=C_SLATE_DARK,
    )

    add_rect(s10, 6.83, 5.58, 5.90, 1.35, C_CORAL_TINT, line_color=C_CORAL, line_pt=1.3, rounded=True)
    add_textbox(s10, 7.01, 5.66, 5.54, 0.30, "Major Systems Surprise: +71% Training Throughput!", font_size=12, bold=True, color=C_CORAL)
    add_textbox(
        s10, 7.01, 5.98, 5.54, 0.88,
        "Without load balancing, expert shares swung 8.2%–17.0% (per-layer CV=0.68), creating overloaded straggler experts "
        "that dragged M4 training speed down from 7,621 tok/s to 4,459 tok/s (-41% slower!).",
        font_size=10.8, color=C_SLATE_DARK,
    )
    set_notes(
        s10,
        "This was one of the coolest unexpected systems findings of the project. Turning off DeepSeek-V3's non-gradient "
        "bias balancing not only caused wild expert imbalance (CV 0.68 vs 0.06) and worse val_bpb, it slowed down M4 "
        "training by 41% because overloaded experts became hardware stragglers.",
    )

    # =======================================================================
    # SLIDE 11 — Act II: R1 Post-Training (fig7)
    # =======================================================================
    s11 = prs.slides.add_slide(blank)
    add_chrome(
        s11,
        "Act II · Post-Training",
        "The R1 Paradigm Shift: 0% → 96% → 98% With Zero Architecture Changes",
        "Same pretrained 14.29M MiniDeepSeekFlash weights—post-trained with masked Tool-Use SFT (9.5m) + Mini-GRPO RL (5.5m).",
        11,
        accent=C_PURPLE,
    )
    add_picture_fit(s11, FIG_DIR / "fig7_act2_sft_grpo.png", 0.55, 1.62, 7.45, 5.20)

    act2_cards = [
        ("1. Assistant-Only Masked SFT (9.5 min)", "8,000 synthetic ReAct traces using calc(expr) & lookup(topic). Masking <|user|> and <|obs|> targets to -100 prevents hallucinating tool outputs. Jumps 0% → 96% exact match!", C_ERA2, C_BLUE_TINT),
        ("2. Pure-PyTorch Mini-GRPO (5.5 min)", "G=4 live ReAct rollouts/prompt, deterministic reward (format +0.2, tool +0.3, exact +1.0), group-normalized advantages + unbiased KL penalty → pushes exact match to 98%!", C_ERA4_DARK, C_EMERALD_TINT),
        ("3. Honest RL Insight: Advantage Collapse", "At 96% SFT accuracy, most GRPO groups scored 1.50/1.50 (std=0, zero gradient). Verifiable-reward RL delivers peak gains in the 30–80% solvable zone.", C_PURPLE, C_PURPLE_TINT),
    ]
    for i, (t, body, col, tint) in enumerate(act2_cards):
        y = 1.72 + i * 1.72
        add_rect(s11, 8.20, y, 4.53, 1.54, tint, line_color=col, line_pt=1.3, rounded=True)
        add_textbox(s11, 8.36, y + 0.09, 4.21, 0.34, t, font_size=12, bold=True, color=col)
        add_textbox(s11, 8.36, y + 0.44, 4.21, 1.04, body, font_size=10.6, color=C_SLATE_DARK)
    set_notes(
        s11,
        "In Act II, we kept the Era 4 architecture 100% frozen—zero extra layers. The pretrained model scores 0% on "
        "tool-calling tasks. Just 9.5 minutes of assistant-only masked SFT takes it to 96% exact match on 50 held-out "
        "problems, and 5.5 minutes of pure-PyTorch Mini-GRPO lifts it to 98%—while also letting us observe GRPO's "
        "textbook zero-variance saturation firsthand.",
    )

    # =======================================================================
    # SLIDE 12 — Live Micro-Agent Demo & Honest Error Analysis
    # =======================================================================
    s12 = prs.slides.add_slide(blank)
    add_chrome(
        s12,
        "Act II · Live Demo",
        "Live 14M Micro-Agent Demo & Honest Error Analysis",
        "Real captured traces from sft_agent/agent_cli.py running MiniDeepSeekFlash (GRPO) on M4 MPS.",
        12,
        accent=C_PURPLE,
    )

    # Left: Dark Terminal Mockup
    add_rect(s12, 0.6, 1.65, 7.65, 5.20, C_NAVY, line_color=C_SLATE_DARK, line_pt=1.5, rounded=True)
    # macOS traffic light dots
    for idx, col in enumerate([RGBColor(0xFF, 0x5F, 0x56), RGBColor(0xFF, 0xBD, 0x2E), RGBColor(0x27, 0xC9, 0x3F)]):
        dot = s12.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.82 + idx * 0.22), Inches(1.80), Inches(0.13), Inches(0.13))
        dot.fill.solid()
        dot.fill.fore_color.rgb = col
        dot.line.fill.background()
    add_textbox(s12, 1.55, 1.75, 6.4, 0.28, "MiniDeepSeekFlash Micro-Agent (grpo | mps) — live output", font_size=10, color=C_LIGHT_TEXT, font_name=FONT_MONO)

    term_text = (
        "$ uv run python sft_agent/agent_cli.py \\\n"
        "    --ckpt runs/grpo_agent_deepseek_flash/best.pt --demo\n\n"
        "User: Alice buys 6 notebooks at $14 and 3 pens at $5.\n"
        "      What is the total cost?   # 'pens' is OOD!\n"
        "  [Think]  Compute cost separately, then add them.\n"
        "  [Tool]   calc(6 * 14)   -> [Obs] 84\n"
        "  [Tool]   calc(3 * 5)    -> [Obs] 15\n"
        "  [Tool]   calc(84 + 15)  -> [Obs] 99\n"
        "  [Answer] Final answer: 99   ✓\n\n"
        "User: Explain deepseek r1.\n"
        "  [Think]  I should look up deepseek r1.\n"
        "  [Tool]   lookup(deepseek_r1)\n"
        "  [Obs]    DeepSeek-R1 (2025) unlocked CoT reasoning\n"
        "           using GRPO RL without changing DeepSeek-V3.\n"
        "  [Answer] Final answer: DeepSeek-R1 (2025)...  ✓"
    )
    add_textbox(s12, 0.80, 2.18, 7.25, 4.55, term_text, font_size=11.2, color=C_WHITE, font_name=FONT_MONO)

    # Right top: What works
    add_rect(s12, 8.48, 1.65, 4.25, 2.35, C_EMERALD_TINT, line_color=C_ERA4, line_pt=1.3, rounded=True)
    add_textbox(s12, 8.65, 1.75, 3.91, 0.34, "What Works Reliably (98% Held-Out)", font_size=12, bold=True, color=C_ERA4_DARK)
    add_bullets(
        s12, 8.65, 2.12, 3.91, 1.80,
        [
            ("Multi-step arithmetic:", "100% exact on 1-step & 3-tool chained word problems—even with unseen nouns ('pens')."),
            ("Self-referential lookup:", "Queries its own architecture history (GPT-2, MoE, R1, Engram, GRPO) without hallucination."),
        ],
        font_size=10.8,
        space_after=6,
    )

    # Right bottom: Honest error analysis
    add_rect(s12, 8.48, 4.18, 4.25, 2.67, C_CORAL_TINT, line_color=C_CORAL, line_pt=1.3, rounded=True)
    add_textbox(s12, 8.65, 4.28, 3.91, 0.34, "Honest Error Mode (14M Scale)", font_size=12, bold=True, color=C_CORAL)
    add_textbox(
        s12, 8.65, 4.65, 3.91, 2.10,
        "On 'How many moons do Mars and Saturn have combined?':\n"
        "  [Think] Look up Mars and Saturn, then add.\n"
        "  [Tool]  lookup(saturn) -> 146\n"
        "  [Tool]  lookup(saturn) -> 146  (duplicate!)\n"
        "  [Tool]  calc(146 + 146) -> 292  ✗\n\n"
        "Cause: hybrid multi-entity queries were only 3.25% of SFT traces—clear data-mix lesson.",
        font_size=10.3, color=C_SLATE_DARK,
    )
    set_notes(
        s12,
        "Now let's switch to the terminal for a quick 2-minute live demo! Watch how this tiny 14M model chains three "
        "calculator calls even on an unseen item ('pens'), looks up DeepSeek-R1 accurately, and also shows an honest "
        "failure mode on the 4th prompt where it duplicates lookup(saturn) due to rare hybrid training data.",
    )

    # =======================================================================
    # SLIDE 13 — Closing: "The Future" — Looped Transformers & Takeaways
    # =======================================================================
    s13 = prs.slides.add_slide(blank)
    add_chrome(
        s13,
        "The Future · Closing Synthesis",
        "What's Next: Looped Transformers & the Four-Substrate Hierarchy",
        "Core thesis: don't cram everything into dense weights—route each capability to its cheapest computational substrate.",
        13,
        accent=C_PURPLE,
    )

    # 4-row decoupling synthesis table
    tbl2_shape = s13.shapes.add_table(5, 4, Inches(0.6), Inches(1.65), Inches(12.13), Inches(3.25))
    tbl2 = tbl2_shape.table
    for ci, w in enumerate([2.75, 4.15, 2.85, 2.38]):
        tbl2.columns[ci].width = Inches(w)

    h2 = ["Mechanism / Paradigm", "What It Decouples", "Key Trade-Off", "In This Project"]
    for ci, h in enumerate(h2):
        style_table_cell(tbl2.cell(0, ci), h, font_size=11.5, bold=True, color=C_WHITE, fill_color=C_NAVY)

    rows2 = [
        ["MoE (DeepSeek-V3)", "Scale PARAMETERS without scaling FLOPs/token", "Higher VRAM + needs bias load balancing", "Era 3 (MiniMoE)"],
        ["Engram (DeepSeek-V4.1-Flash)", "Scale STATIC MEMORY at O(1) lookup (0 dense FFN FLOPs)", "Great for facts/n-grams, not logic", "Era 4 (3.2× factual gain)"],
        ["R1 / GRPO (Explicit CoT)", "Scale TEST-TIME COMPUTE via <think> tokens", "Bloats KV cache & decode cost → forced Era 4", "Act II (0% → 98%)"],
        ["Looped Transformers (Future)", "Scale TEST-TIME COMPUTE via LATENT recurrent depth (R loops)", "Extra depth with same weights & no verbose token bloat", "Next Frontier (Huginn / Ouro)"],
    ]
    for ri, rdata in enumerate(rows2, start=1):
        is_fut = ri == 4
        bg = C_PURPLE_TINT if is_fut else (C_BG_SOFT if ri % 2 == 0 else C_WHITE)
        for ci, val in enumerate(rdata):
            style_table_cell(
                tbl2.cell(ri, ci),
                val,
                font_size=11.2,
                bold=is_fut or ci == 0,
                color=C_PURPLE if is_fut else C_NAVY,
                fill_color=bg,
            )

    # Bottom 3 Key Lessons Learned
    add_textbox(s13, 0.6, 5.10, 12.1, 0.34, "Three Practical Lessons Learned Along the Way", font_size=12.5, bold=True, color=C_NAVY)
    lessons = [
        ("1. Architecture + Systems Co-Design", "Removing per-expert syncs (+29%) & aux-loss-free balancing (+71%) mattered as much as model math.", C_ERA2, C_BLUE_TINT),
        ("2. Unit Tests Before 8-Hour Sweeps", "Causal leakage & SWA eviction tests caught a real KV prefill bug before training ever started.", C_ERA4_DARK, C_EMERALD_TINT),
        ("3. Small Models + Tools > Guessing", "14M weights can't memorize arithmetic—but 15 min of SFT+GRPO unlocks 98% reliable tool reasoning.", C_PURPLE, C_PURPLE_TINT),
    ]
    for i, (t, body, col, tint) in enumerate(lessons):
        x = 0.6 + i * 4.11
        add_rect(s13, x, 5.48, 3.91, 1.42, tint, line_color=col, line_pt=1.2, rounded=True)
        add_textbox(s13, x + 0.14, 5.56, 3.63, 0.32, t, font_size=11.5, bold=True, color=col)
        add_textbox(s13, x + 0.14, 5.90, 3.63, 0.94, body, font_size=10.5, color=C_SLATE_DARK)

    set_notes(
        s13,
        "To wrap up: the last seven years of open-source LLMs are a story of progressive decoupling—MoE decoupled "
        "parameters from FLOPs, Engram decoupled static memory from dense layers, and R1 unlocked test-time compute "
        "in token space. The natural next frontier—Looped or Recurrent-Depth Transformers like Huginn and Ouro—brings "
        "test-time compute back inside the architecture in latent space. Thank you—happy to take questions!",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))
    fix_keynote_ooxml(OUT_PATH)
    print(f"Saved {len(prs.slides)}-slide widescreen deck to {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_deck()
