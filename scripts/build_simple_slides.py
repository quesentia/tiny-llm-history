"""Generate a clean, jargon-free 9-slide general-audience PowerPoint deck (.pptx).

Designed directly around Prof. Huseyin Kaya's feedback:
  - Minimal acronyms, plain-English explanations, generous whitespace
  - Step-by-step "Model X-Ray" walkthrough with exact tensor shapes
  - Dedicated live demo slides for both the interactive Model X-Ray Debugger
    (`xray/server.py`) and the ReAct Micro-Agent CLI (`sft_agent/agent_cli.py`)
  - Keynote-compatible OOXML (`fix_keynote_ooxml`) + presenter notes on every slide

Usage:
    uv run --offline --with python-pptx python scripts/build_simple_slides.py
"""

from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from scripts.build_slides import (
    C_AMBER_TINT,
    C_BG_SOFT,
    C_BLUE_TINT,
    C_BORDER,
    C_CORAL,
    C_CORAL_TINT,
    C_EMERALD_TINT,
    C_ERA1,
    C_ERA2,
    C_ERA3,
    C_ERA4,
    C_ERA4_DARK,
    C_LIGHT_TEXT,
    C_MUTED,
    C_NAVY,
    C_PURPLE,
    C_PURPLE_TINT,
    C_SLATE_DARK,
    C_WHITE,
    FIG_DIR,
    FONT_MONO,
    FONT_SANS,
    SLIDE_H,
    SLIDE_W,
    add_bullets,
    add_kpi_card,
    add_picture_fit,
    add_rect,
    add_textbox,
    fix_keynote_ooxml,
    set_bg,
    set_notes,
)

OUT_PATH = Path("slides/AI201_LLM_XRay_Simple.pptx")
TOTAL = 9


def add_simple_chrome(
    slide,
    section: str,
    title: str,
    subtitle: str,
    num: int,
    accent: RGBColor = C_ERA4,
) -> None:
    set_bg(slide, C_WHITE)
    add_rect(slide, 0, 0, 13.333, 0.08, accent)

    pill = add_rect(slide, 0.65, 0.30, 2.75, 0.30, C_BG_SOFT, line_color=accent, line_pt=1.0, rounded=True)
    pill.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = pill.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = section.upper()
    r.font.name = FONT_SANS
    r.font.size = Pt(9.5)
    r.font.bold = True
    r.font.color.rgb = accent

    add_textbox(slide, 0.65, 0.66, 12.0, 0.50, title, font_size=26, bold=True, color=C_NAVY)
    if subtitle:
        add_textbox(slide, 0.65, 1.18, 12.0, 0.36, subtitle, font_size=14, color=C_MUTED)

    add_rect(slide, 0.65, 1.56, 12.03, 0.015, C_BORDER)

    add_rect(slide, 0.65, 7.06, 12.03, 0.012, C_BORDER)
    add_textbox(
        slide, 0.65, 7.11, 9.5, 0.28,
        "Inside a Modern AI Brain  ·  AI201 Final Project  ·  github.com/quesentia/tiny-llm-history",
        font_size=10, color=C_MUTED,
    )
    add_textbox(
        slide, 11.2, 7.11, 1.48, 0.28,
        f"{num} / {TOTAL}",
        font_size=10, bold=True, color=C_MUTED, align=PP_ALIGN.RIGHT,
    )


def build_simple_deck() -> None:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # =======================================================================
    # SLIDE 1 — Clean Hero Title
    # =======================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_NAVY)
    add_rect(s1, 0, 0, 13.333, 0.12, C_ERA4)

    badge = add_rect(s1, 0.85, 0.95, 3.3, 0.40, C_SLATE_DARK, line_color=C_ERA4, line_pt=1.3, rounded=True)
    badge.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = badge.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "AI201 FINAL PROJECT"
    r.font.name = FONT_SANS
    r.font.size = Pt(11.5)
    r.font.bold = True
    r.font.color.rgb = C_ERA4

    add_textbox(
        s1, 0.85, 1.70, 11.6, 1.3,
        "Inside a Modern AI Brain",
        font_size=48, bold=True, color=C_WHITE,
    )
    add_textbox(
        s1, 0.85, 2.85, 11.2, 1.1,
        "Opening the Black Box: How Language Models Evolved (2019–2026)\n"
        "& Debugging One Step-by-Step on a Single Laptop",
        font_size=22, color=C_LIGHT_TEXT,
    )

    pillars = [
        ("1. Four Generations", "Built & compared fairly on one MacBook", C_ERA2),
        ("2. Live Model X-Ray", "Step through every tensor like a code debugger", C_ERA4),
        ("3. Live Tool-Using Agent", "Teaching the same model to think & use tools", C_PURPLE),
    ]
    for i, (t, d, col) in enumerate(pillars):
        x = 0.85 + i * 3.92
        add_rect(s1, x, 4.45, 3.68, 1.28, C_SLATE_DARK, line_color=col, line_pt=1.5, rounded=True)
        add_rect(s1, x, 4.45, 3.68, 0.08, col)
        add_textbox(s1, x + 0.18, 4.66, 3.32, 0.38, t, font_size=15.5, bold=True, color=C_WHITE)
        add_textbox(s1, x + 0.18, 5.08, 3.32, 0.52, d, font_size=12, color=C_LIGHT_TEXT)

    add_textbox(
        s1, 0.85, 6.28, 11.6, 0.60,
        "Enes Onaran   ·   MacBook Pro M4 (16 GB)   ·   Public Repo: github.com/quesentia/tiny-llm-history",
        font_size=13, color=C_LIGHT_TEXT,
    )
    set_notes(
        s1,
        "Hi everyone! Most people use ChatGPT or DeepSeek every day, yet have no idea what actually happens between "
        "typing a prompt and getting a word back. In this project, I built a small modern language model from scratch "
        "on my laptop, compared 4 generations of designs fairly, and built an interactive 'Model X-Ray' so we can step "
        "inside it just like debugging a computer program.",
    )

    # =======================================================================
    # SLIDE 2 — Why This Project?
    # =======================================================================
    s2 = prs.slides.add_slide(blank)
    add_simple_chrome(
        s2,
        "Motivation",
        "Why Open the Black Box on a Laptop?",
        "Frontier AI models have hundreds of billions of numbers—making them feel like magic instead of engineering.",
        2,
        accent=C_ERA2,
    )

    boxes = [
        (
            "The Problem",
            C_CORAL,
            C_CORAL_TINT,
            [
                ("Black-box confusion:", "Modern AI papers throw dozens of acronyms at readers without showing what happens to a single sentence."),
                ("Unfair comparisons:", "Big models differ in data, size, and budget—so you can't tell which design idea actually helped."),
                ("Memory explosion:", "When AI thinks step-by-step or uses tools, its short-term memory grows huge and slows everything down."),
            ],
        ),
        (
            "What I Built to Solve It",
            C_ERA4_DARK,
            C_EMERALD_TINT,
            [
                ("One fair laboratory:", "Curated one clean 180 MB reading set (stories + educational articles) and trained 4 generations under identical rules."),
                ("An X-Ray Debugger:", "Built a visual step-by-step web app to watch one short sentence turn into numbers, attention maps, and next-word guesses."),
                ("A working mini-agent:", "Without changing a single layer, taught our laptop model to think step-by-step and call a real calculator & encyclopedia."),
            ],
        ),
    ]
    for i, (heading, col, tint, items) in enumerate(boxes):
        x = 0.65 + i * 6.18
        add_rect(s2, x, 1.85, 5.85, 4.85, tint, line_color=col, line_pt=1.5, rounded=True)
        add_textbox(s2, x + 0.25, 2.05, 5.35, 0.45, heading, font_size=18, bold=True, color=col)
        add_bullets(s2, x + 0.25, 2.65, 5.35, 3.85, items, font_size=13.5, space_after=14)

    set_notes(
        s2,
        "I chose this project because I didn't want LLMs to stay a black box. By shrinking four famous architectures down "
        "to ~14 million active numbers each, everything runs right on my MacBook Pro—and we can inspect every layer directly.",
    )

    # =======================================================================
    # SLIDE 3 — 7 Years of Progress in 4 Plain-English Ideas
    # =======================================================================
    s3 = prs.slides.add_slide(blank)
    add_simple_chrome(
        s3,
        "The Evolution",
        "Seven Years of AI Progress in Four Simple Ideas",
        "Each era kept the exact same active brain size (~14.2M active numbers) and fixed one bottleneck from the era before.",
        3,
        accent=C_ERA3,
    )

    ideas = [
        ("2019", "Generation 1", "GPT-2 Style", "The Classic Baseline", "Reads every word and saves a full memory note for every head in every layer.\n\nBottleneck: huge memory cost.", C_ERA1, C_BG_SOFT),
        ("2023", "Generation 2", "Llama Style", "Smarter Memory", "Shares memory notes across attention heads and upgrades word-order math.\n\nWin: 3× smaller memory & cleaner learning.", C_ERA2, C_BLUE_TINT),
        ("2024", "Generation 3", "DeepSeek MoE", "Hiring Specialists", "Splits the brain into 8 specialist sub-networks, waking up only 2 per word.\n\nWin: 2.5× bigger brain, same work per word.", C_ERA3, C_AMBER_TINT),
        ("2026", "Generation 4", "DeepSeek Flash", "Memory-Saver + Dictionary", "Reuses memory notes across layers + adds a fast n-gram fact dictionary.\n\nWin: 9× smaller memory & #1 accuracy!", C_ERA4_DARK, C_EMERALD_TINT),
    ]
    for i, (yr, gen, name, metaphor, desc, col, tint) in enumerate(ideas):
        x = 0.65 + i * 3.07
        add_rect(s3, x, 1.85, 2.82, 4.85, tint, line_color=col, line_pt=1.6, rounded=True)
        add_rect(s3, x, 1.85, 2.82, 0.10, col)
        add_textbox(s3, x + 0.16, 2.08, 2.50, 0.30, f"{yr}  ·  {gen}", font_size=11, bold=True, color=col)
        add_textbox(s3, x + 0.16, 2.40, 2.50, 0.38, name, font_size=16, bold=True, color=C_NAVY)
        add_textbox(s3, x + 0.16, 2.84, 2.50, 0.38, f"“{metaphor}”", font_size=12.5, bold=True, color=col)
        add_rect(s3, x + 0.16, 3.30, 2.50, 0.015, C_BORDER)
        add_textbox(s3, x + 0.16, 3.48, 2.50, 3.00, desc, font_size=12.5, color=C_SLATE_DARK)
        if i < 3:
            add_textbox(s3, x + 2.83, 3.95, 0.24, 0.45, "→", font_size=20, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    set_notes(
        s3,
        "You don't need to memorize twenty acronyms to understand modern LLMs. Seven years of progress comes down to four "
        "intuitive upgrades: classic baseline, shared memory notes, specialist sub-networks, and reusing memory plus an "
        "instant fact dictionary.",
    )

    # =======================================================================
    # SLIDE 4 — Controlled Results (Simple Visual + 3 Big Numbers)
    # =======================================================================
    s4 = prs.slides.add_slide(blank)
    add_simple_chrome(
        s4,
        "Fair Comparison",
        "Every Generation Improved — Using the Exact Same Budget",
        "All 4 models read the exact same 32.8 million word-pieces on one MacBook Pro. Lower score = better predictions.",
        4,
        accent=C_ERA4,
    )

    add_picture_fit(s4, FIG_DIR / "fig1_val_bpb_curves.png", 0.55, 1.68, 12.23, 3.85)

    add_kpi_card(s4, 0.65, 5.68, 3.80, 1.20, "2.5× Faster Learning", "2026 model matches GPT-2's full run in 40% of the reading", C_ERA2, C_BLUE_TINT)
    add_kpi_card(s4, 4.76, 5.68, 3.80, 1.20, "9× Less Memory", "Drops to 12× less on long chats (reusing memory notes)", C_ERA4_DARK, C_EMERALD_TINT)
    add_kpi_card(s4, 8.88, 5.68, 3.80, 1.20, "3.2× Better on Facts", "Fast fact dictionary boosts educational articles most", C_ERA3, C_AMBER_TINT)
    set_notes(
        s4,
        "Here is the proof that those four ideas genuinely work even on a laptop. All four models saw the exact same "
        "stories and science articles in the exact same order. The 2026 design reached GPT-2's final accuracy in 2.5x "
        "fewer training tokens while using nearly 9x less memory!",
    )

    # =======================================================================
    # SLIDE 5 — X-Ray Part 1: Debugging a Sentence (Input -> Attention)
    # =======================================================================
    s5 = prs.slides.add_slide(blank)
    add_simple_chrome(
        s5,
        "Model X-Ray · Part 1",
        "Debugging an LLM Like a Program: Text → Numbers → Context",
        "Watch what happens to one real input sentence (“Once upon a time, a little”) — tracking exact tensor shapes at every step.",
        5,
        accent=C_ERA2,
    )

    flow1 = [
        (
            "Step 1 · Split Text",
            "INPUT",
            "[1, 7]",
            "7 integer IDs",
            "Break text into 7 pieces:\n[Once] [upon] [a] [time]\n[,] [a] [little]\n\nEach piece gets a dictionary ID\n(e.g. 'little' → #481).",
            C_ERA2,
            C_BLUE_TINT,
        ),
        (
            "Step 2 · Meaning Vectors",
            "EMBEDDING",
            "[1, 7, 384]",
            "7 words × 384 numbers",
            "Look up a row of 384 numbers\nfor each piece.\n\n(In our Ultra-Tiny Glass-Box mode:\n[1, 7, 8] — every single number\nis readable on screen!)",
            C_PURPLE,
            C_PURPLE_TINT,
        ),
        (
            "Step 3 · Read Earlier Words",
            "ATTENTION",
            "[1, 7, 384]",
            "Same shape, smarter vectors",
            "Each word looks ONLY at earlier\nwords (future words are blocked!)\nto figure out context.\n\nMemory trick: only 2 of 8 layers\nsave full notes; others reuse them!",
            C_ERA4_DARK,
            C_EMERALD_TINT,
        ),
    ]
    for i, (st_title, tag, shape, shape_sub, body, col, tint) in enumerate(flow1):
        x = 0.65 + i * 4.10
        add_rect(s5, x, 1.80, 3.82, 4.95, tint, line_color=col, line_pt=1.6, rounded=True)
        add_rect(s5, x, 1.80, 3.82, 0.10, col)
        add_textbox(s5, x + 0.18, 2.00, 3.46, 0.30, tag, font_size=10.5, bold=True, color=col)
        add_textbox(s5, x + 0.18, 2.30, 3.46, 0.40, st_title, font_size=16, bold=True, color=C_NAVY)

        # Tensor shape badge
        add_rect(s5, x + 0.18, 2.82, 3.46, 0.78, C_NAVY, rounded=True)
        add_textbox(s5, x + 0.24, 2.88, 3.34, 0.38, f"Shape: {shape}", font_size=14, bold=True, color=C_ERA4, font_name=FONT_MONO, align=PP_ALIGN.CENTER)
        add_textbox(s5, x + 0.24, 3.26, 3.34, 0.28, shape_sub, font_size=10.5, color=C_LIGHT_TEXT, align=PP_ALIGN.CENTER)

        add_textbox(s5, x + 0.18, 3.78, 3.46, 2.80, body, font_size=12.5, color=C_SLATE_DARK)
        if i < 2:
            add_textbox(s5, x + 3.83, 4.00, 0.27, 0.45, "→", font_size=22, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    set_notes(
        s5,
        "Let's trace our model just like setting breakpoints in a debugger. Start with 7 word pieces: shape [1, 7]. "
        "Step 2 turns each piece into a vector of numbers: shape [1, 7, 384] (or [1, 7, 8] in our tiny glass-box mode). "
        "Step 3 lets each word look back at earlier words—never forward—to understand context.",
    )

    # =======================================================================
    # SLIDE 6 — X-Ray Part 2: Fact Dictionary -> Specialists -> Next Word!
    # =======================================================================
    s6 = prs.slides.add_slide(blank)
    add_simple_chrome(
        s6,
        "Model X-Ray · Part 2",
        "From Context to Final Word Prediction (Exact Tensor Shapes)",
        "Continuing the same [1, 7, 384] tensor through the Fact Dictionary, Specialists, and final probability scores.",
        6,
        accent=C_ERA4,
    )

    flow2 = [
        (
            "Step 4 · Fact Dictionary",
            "MINI-ENGRAM",
            "[1, 7, 384]",
            "Instant phrase lookup",
            "Checks common 2- and 3-word\nphrases like ('Once', 'upon') in\na fast lookup table.\n\nA learned valve (gate α ≈ 0.69)\ndecides how much memory to mix in.",
            C_ERA4_DARK,
            C_EMERALD_TINT,
        ),
        (
            "Step 5 · Pick Specialists",
            "MIXTURE OF EXPERTS",
            "[1, 7, 384]",
            "Only 2 of 8 wake up",
            "A quick router inspects each word\nand sends it to 1 Generalist +\nthe top 1 or 2 Specialists.\n\nThe other specialists sleep—saving\ncompute while keeping capacity!",
            C_ERA3,
            C_AMBER_TINT,
        ),
        (
            "Step 6 · Predict Next Word!",
            "FINAL OUTPUT",
            "[1, 7, 8192]",
            "1 score per word in vocab",
            "Score all 8,192 possible next pieces\nfor the last position ('little'):\n\n  ★ 'girl'  →  63.8%\n    'boy'   →  15.9%\n    'bird'  →   7.6%",
            C_PURPLE,
            C_PURPLE_TINT,
        ),
    ]
    for i, (st_title, tag, shape, shape_sub, body, col, tint) in enumerate(flow2):
        x = 0.65 + i * 4.10
        add_rect(s6, x, 1.80, 3.82, 4.95, tint, line_color=col, line_pt=1.6, rounded=True)
        add_rect(s6, x, 1.80, 3.82, 0.10, col)
        add_textbox(s6, x + 0.18, 2.00, 3.46, 0.30, tag, font_size=10.5, bold=True, color=col)
        add_textbox(s6, x + 0.18, 2.30, 3.46, 0.40, st_title, font_size=16, bold=True, color=C_NAVY)

        add_rect(s6, x + 0.18, 2.82, 3.46, 0.78, C_NAVY, rounded=True)
        add_textbox(s6, x + 0.24, 2.88, 3.34, 0.38, f"Shape: {shape}", font_size=14, bold=True, color=C_ERA4, font_name=FONT_MONO, align=PP_ALIGN.CENTER)
        add_textbox(s6, x + 0.24, 3.26, 3.34, 0.28, shape_sub, font_size=10.5, color=C_LIGHT_TEXT, align=PP_ALIGN.CENTER)

        add_textbox(s6, x + 0.18, 3.78, 3.46, 2.80, body, font_size=12.5, color=C_SLATE_DARK)
        if i < 2:
            add_textbox(s6, x + 3.83, 4.00, 0.27, 0.45, "→", font_size=22, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    set_notes(
        s6,
        "Next, the tensor passes through our fast Fact Dictionary, which checks 2- and 3-word phrases in O(1) time, "
        "then visits only the top specialist sub-networks. Finally, we project [1, 7, 384] up to [1, 7, 8192]—one "
        "probability for every piece in the dictionary—and our real laptop model predicts 'girl' at 63.8%! Then we "
        "append 'girl' and repeat the whole loop.",
    )

    # =======================================================================
    # SLIDE 7 — LIVE DEMO #1: Interactive Model X-Ray Web UI
    # =======================================================================
    s7 = prs.slides.add_slide(blank)
    add_simple_chrome(
        s7,
        "Live Demo #1",
        "Live Walkthrough: Interactive Model X-Ray Debugger",
        "Switch to the browser to step through both our Ultra-Tiny Glass-Box (d=8) and our Real Trained Model.",
        7,
        accent=C_ERA4,
    )

    # Left: Browser mockup showing what we'll inspect live
    add_rect(s7, 0.65, 1.80, 7.60, 4.95, C_NAVY, line_color=C_ERA4, line_pt=1.5, rounded=True)
    for idx, col in enumerate([RGBColor(0xFF, 0x5F, 0x56), RGBColor(0xFF, 0xBD, 0x2E), RGBColor(0x27, 0xC9, 0x3F)]):
        dot = s7.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.88 + idx * 0.22), Inches(1.96), Inches(0.13), Inches(0.13))
        dot.fill.solid()
        dot.fill.fore_color.rgb = col
        dot.line.fill.background()
    add_textbox(s7, 1.62, 1.91, 6.4, 0.28, "http://127.0.0.1:8765  —  LLM Model X-Ray Debugger", font_size=10.5, color=C_LIGHT_TEXT, font_name=FONT_MONO)

    mock = (
        "$ uv run python xray/server.py --open\n\n"
        "Prompt: [ Once upon a time, a little ]   [Trace Model]\n"
        "Controls: [⏮ Reset] [◀ Prev] [Step Next ▶] [+ Append Winner]\n\n"
        "CALL STACK                 SHAPE            WHAT WE SEE LIVE\n"
        "─────────────────────────────────────────────────────────────\n"
        "● 1. Tokenize Input        [1, 7]           7 colored word IDs\n"
        "● 2. Look Up Embeddings    [1, 7, 8 / 384]  Live number heatmap\n"
        "● 3. Layer 0 · Attention   [1, 7, D]        7×7 Causal Heatmap\n"
        "● 4. Layer 1 · Fact Dict   [1, 7, D]        Hash slots + Gate α\n"
        "● 5. Layer 1 · Specialists [1, 7, D]        Glowing experts\n"
        "● 6. Final · Next Word     [1, 7, 8192]     'girl' 63.8%  ★"
    )
    add_textbox(s7, 0.88, 2.38, 7.15, 4.20, mock, font_size=11.3, color=C_WHITE, font_name=FONT_MONO)

    # Right: Two interactive modes card
    add_rect(s7, 8.50, 1.80, 4.18, 2.35, C_BLUE_TINT, line_color=C_ERA2, line_pt=1.4, rounded=True)
    add_textbox(s7, 8.68, 1.94, 3.82, 0.36, "Mode 1: Ultra-Tiny Glass Box", font_size=14, bold=True, color=C_ERA2)
    add_textbox(
        s7, 8.68, 2.34, 3.82, 1.68,
        "Only 2 layers and 8 numbers per word ([1, T, 8]).\n\n"
        "Every single floating-point number is shown on screen—zero hiding, pure clarity!",
        font_size=12, color=C_SLATE_DARK,
    )

    add_rect(s7, 8.50, 4.38, 4.18, 2.37, C_EMERALD_TINT, line_color=C_ERA4, line_pt=1.4, rounded=True)
    add_textbox(s7, 8.68, 4.52, 3.82, 0.36, "Mode 2: Real Trained Model", font_size=14, bold=True, color=C_ERA4_DARK)
    add_textbox(
        s7, 8.68, 4.92, 3.82, 1.70,
        "Runs our actual trained 14.29M Era 4 model live on any prompt you suggest.\n\n"
        "Click '+ Append Winner' to watch it write a story word-by-word!",
        font_size=12, color=C_SLATE_DARK,
    )
    set_notes(
        s7,
        "Now let's switch to the browser for Demo #1! First I'll toggle Ultra-Tiny Glass Box mode so we can read every "
        "single number in an 8-dimensional tensor, then switch to our Real Trained Model and step through Attention, "
        "the Fact Dictionary, Specialist routing, and live next-word generation.",
    )

    # =======================================================================
    # SLIDE 8 — LIVE DEMO #2: Teaching the Same Model to Think & Use Tools
    # =======================================================================
    s8 = prs.slides.add_slide(blank)
    add_simple_chrome(
        s8,
        "Live Demo #2 · Post-Training",
        "Same Brain, New Skills: Teaching It to Think & Use Tools",
        "Without changing a single layer, 15 minutes of tool-use & reward training jumped accuracy from 0% → 98%.",
        8,
        accent=C_PURPLE,
    )

    add_picture_fit(s8, FIG_DIR / "fig7_act2_sft_grpo.png", 0.55, 1.72, 6.55, 5.05)

    # Right top: Clean live example
    add_rect(s8, 7.30, 1.80, 5.38, 3.15, C_NAVY, line_color=C_PURPLE, line_pt=1.5, rounded=True)
    add_textbox(s8, 7.50, 1.94, 4.98, 0.32, "Live Terminal Agent (sft_agent/agent_cli.py)", font_size=11, bold=True, color=C_ERA4, font_name=FONT_MONO)
    demo_txt = (
        "User: Alice buys 6 notebooks at $14 and\n"
        "      3 pens at $5. What is the total?\n\n"
        "[Think] Compute each cost, then add.\n"
        "[Tool]  calc(6 * 14)   →  84\n"
        "[Tool]  calc(3 * 5)    →  15\n"
        "[Tool]  calc(84 + 15)  →  99\n"
        "[Answer] Final answer: 99  ✓"
    )
    add_textbox(s8, 7.50, 2.34, 4.98, 2.50, demo_txt, font_size=11.5, color=C_WHITE, font_name=FONT_MONO)

    # Right bottom: Honest limitation
    add_rect(s8, 7.30, 5.15, 5.38, 1.60, C_CORAL_TINT, line_color=C_CORAL, line_pt=1.2, rounded=True)
    add_textbox(s8, 7.50, 5.26, 4.98, 0.32, "Honest Limitation at Tiny Scale", font_size=12.5, bold=True, color=C_CORAL)
    add_textbox(
        s8, 7.50, 5.60, 4.98, 1.08,
        "A tiny model still slips on rare combinations (e.g., looking up Saturn twice instead of Mars + Saturn)—"
        "showing how strongly agent reliability depends on balanced training examples.",
        font_size=11.2, color=C_SLATE_DARK,
    )
    set_notes(
        s8,
        "Here is the second half of the story: a tiny pretrained model guesses randomly on math (0%). In just 15 minutes "
        "of post-training—with zero architecture changes—it learns to think step-by-step and call a calculator or "
        "encyclopedia, jumping to 98% accuracy on unseen questions!",
    )

    # =======================================================================
    # SLIDE 9 — Looking Ahead & Key Takeaways
    # =======================================================================
    s9 = prs.slides.add_slide(blank)
    add_simple_chrome(
        s9,
        "The Future & Takeaways",
        "What's Next (Looped Thinking) & What I Learned",
        "Modern AI isn't just about bigger brains—it's about using the right tool for each job.",
        9,
        accent=C_PURPLE,
    )

    # Top future highlight banner
    add_rect(s9, 0.65, 1.82, 12.03, 1.95, C_PURPLE_TINT, line_color=C_PURPLE, line_pt=1.6, rounded=True)
    add_textbox(s9, 0.90, 1.98, 11.5, 0.38, "A Look Into the Future: Looped Transformers (Thinking Inside the Layers)", font_size=16, bold=True, color=C_PURPLE)
    add_textbox(
        s9, 0.90, 2.42, 11.5, 1.20,
        "Today's reasoning models think out loud by writing thousands of extra words—which fills up memory fast. "
        "The next frontier (Looped Transformers) lets a model loop through the SAME layers multiple times on hard "
        "questions, thinking deeper internally without adding more parameters or writing huge chains of text.",
        font_size=13.5, color=C_SLATE_DARK,
    )

    # Bottom 3 simple takeaways
    add_textbox(s9, 0.65, 4.02, 12.0, 0.38, "Three Simple Takeaways From Building This on a Laptop", font_size=15, bold=True, color=C_NAVY)
    tks = [
        ("1. Not a Black Box", "An LLM is just matrix math, memory tables, and probability bars—debuggable step-by-step.", C_ERA2, C_BLUE_TINT),
        ("2. Design Beats Brute Force", "Smart memory reuse + fact lookup beat a 2019 model in 2.5× fewer steps with 9× less memory.", C_ERA4_DARK, C_EMERALD_TINT),
        ("3. Tools Unlock Small Models", "A tiny laptop model can't memorize math—but teaching it to use tools turns 0% into 98%.", C_ERA3, C_AMBER_TINT),
    ]
    for i, (h, body, col, tint) in enumerate(tks):
        x = 0.65 + i * 4.10
        add_rect(s9, x, 4.50, 3.82, 2.18, tint, line_color=col, line_pt=1.4, rounded=True)
        add_textbox(s9, x + 0.18, 4.68, 3.46, 0.38, h, font_size=14, bold=True, color=col)
        add_textbox(s9, x + 0.18, 5.12, 3.46, 1.40, body, font_size=12.5, color=C_SLATE_DARK)

    set_notes(
        s9,
        "To wrap up: LLMs don't have to be black boxes. By tracing one sentence layer by layer, we can see every tensor "
        "shape and prediction live. And looking ahead, Looped Transformers point to a future where models think deeper "
        "inside their layers rather than flooding memory with long text. The full public code and X-Ray app are live on "
        "GitHub—thank you!",
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PATH))
    fix_keynote_ooxml(OUT_PATH)
    print(f"Saved simplified {len(prs.slides)}-slide Keynote-ready deck to {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_simple_deck()
