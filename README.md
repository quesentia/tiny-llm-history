# From GPT-2 to Agentic LLMs: A Controlled History of Open-Source LLM Architecture (2019–2026)

A controlled, laptop-trainable (Apple Silicon M4 MPS & NVIDIA CUDA) study of how open-source LLM architectures evolved from **GPT-2** to **DeepSeek-V4.1-Flash** — how **DeepSeek-R1**'s reasoning & agentic post-training shift connects to modern architectural design — and where **Looped / Recurrent-Depth Transformers** point next.

Built as a solo AI201 final project: every single experiment, ablation, live agent demo, and interactive **Model X-Ray Debugger** below was trained and built from scratch on a **MacBook M4 (16 GB)** in native PyTorch `bfloat16`.

---

## Quick Start: Try It Yourself in 2 Commands

Clone the repo and run either interactive demo — the tokenizer is included in the repository, and the trained weights (~104 MB) download automatically on first launch from [GitHub Releases](https://github.com/quesentia/tiny-llm-history/releases/tag/v1.0-checkpoints):

```bash
git clone https://github.com/quesentia/tiny-llm-history.git
cd tiny-llm-history

# 1. Interactive Model X-Ray Debugger (opens in your browser)
uv run python xray/server.py --open

# 2. Live Tool-Using Micro-Agent (4-question showcase, or omit --demo to chat interactively)
uv run python sft_agent/agent_cli.py --demo --device cpu
```

> **Prerequisites:** [`uv`](https://docs.astral.sh/uv/) (recommended; auto-installs Python 3.12 + PyTorch). Runs cleanly on any Mac, Linux, or Windows CPU.

---

## Interactive Model X-Ray Debugger ("Debug an LLM Like Code")

Launch the browser-based step-by-step debugger to traverse a short prompt through every layer—inspecting exact tensor shapes (`[1, T] → [1, T, D] → [1, T, 8192]`), live numerical heatmaps, causal attention matrices, Mini-Engram n-gram hash lookups & context gates, MoE specialist routing, and top-10 next-word probabilities:

```bash
uv run python xray/server.py --open
```

Supports two interactive modes right in the UI:
- **Ultra-Tiny Glass-Box Mode (`2 layers, d=8`):** Every single floating-point number in every tensor is visible on screen.
- **Real Trained `MiniDeepSeekFlash` Mode (`14.29M active, 8 layers, d=384`):** Runs the actual trained Era 4 checkpoint live with one-click `+ Append Winner` autoregressive stepping.

---

## Headline Results

### Act I — Architectural Evolution (Matched ~14.2M Active Non-Emb Params, 32.8M Tokens)

All 4 eras were trained on the **exact same curated dataset (`en_small`: 60% TinyStories / 40% FineWeb-Edu), custom 8,192-vocab BPE tokenizer, batch order, optimizer schedule, and seed (`42`)**, evaluated with tokenizer-agnostic **validation bits-per-byte (`val_bpb`)**:

| Era / Experiment | Active Non-Emb | Total Non-Emb | KV Cache @ 512 / 8K (BF16) | Best `val_bpb` ↓ | Narrative ↓ | Educational ↓ | Train Speed (M4) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. `MiniGPT2` (2019)** | 14.20M | 14.20M | 12,288 / 12,288 B/tok | 1.2527 | 0.8970 | 1.8370 | 12,840 tok/s |
| **2. `MiniLlama` (2023–24)** | 14.36M | 14.36M | 4,096 / 4,096 B/tok (3.0×↓) | 1.1077 | 0.7713 | 1.6646 | 9,995 tok/s |
| **3. `MiniMoE` (2024–25)** | 14.24M | 36.35M | 4,096 / 4,096 B/tok (3.0×↓) | 1.0799 | 0.7467 | 1.6330 | 7,621 tok/s |
| **4. `MiniDeepSeekFlash` (2026)** | **14.29M** | **41.57M** *(+4.19M Engram)* | **1,408 / 1,048 B/tok (8.7× / 11.7×↓)** | **1.0694** | **0.7364** | **1.6224** | 7,370 tok/s |
| *Ablation: Era 4 `--no-engram`* | 14.09M | 41.37M | 1,408 / 1,048 B/tok | 1.0736 | 0.7394 | 1.6320 | 7,474 tok/s |
| *Ablation: Era 3 `--no-load-balance`* | 14.24M | 36.35M | 4,096 / 4,096 B/tok | 1.0838 | 0.7514 | 1.6354 | 4,459 tok/s |

**Key Findings:**
1. **Monotonic Quality + Efficiency Gains:** Every era lowered `val_bpb` (`1.2527 → 1.1077 → 1.0799 → 1.0694`) at matched active parameters, while Era 4 cut measured KV cache by **8.4×** at 448 tokens (`640 KB` vs `5,376 KB`), scaling to **11.7×** at 8K context (**46.9×** with analytical FP4 KV quantization).
2. **Mini-Engram Offloads Static Factual Recall:** Sparse `O(1)` causal bigram/trigram lookup improved **educational/factual `val_bpb` by `-0.0096` vs. `-0.0030` on narrative stories (3.2× bigger factual gain!)** with < 1.4% throughput difference.
3. **Aux-Loss-Free MoE Balancing Is a Double Win:** Disabling DeepSeek-V3 bias balancing caused per-layer load CV to jump from `0.06` to `0.68`, hurting both `val_bpb` (`+0.0039`) **and** training speed (**41% slower** due to overloaded straggler experts).

![Act I Validation Curves](eval/figures/fig1_val_bpb_curves.png)
![KV Cache Scaling](eval/figures/fig2_kv_cache_scaling.png)

---

### Act II — Post-Training: R1 Reasoning & Micro-Agent Demo (Zero Architecture Changes)

Starting directly from the pretrained `MiniDeepSeekFlash` checkpoint (`runs/deepseek_flash_small_s42/best.pt`) without modifying a single layer:

| Stage | Format OK (`<think>+<tool>`) | Valid Tool Execution | Exact Answer Match (50 held-out) | Mean Reward (max 1.50) | Time (M4) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Pretrained Era 4 Base** | 0.0% | 0.0% | **0.0%** | 0.000 | — |
| **+ Tool-Use SFT** (8K traces, masked loss) | 100.0% | 100.0% | **96.0%** | 1.460 | 9.5 min |
| **+ Mini-GRPO RL** (30 steps, `G=4` rollouts) | 100.0% | 96.0% | **98.0%** | **1.468** | 5.5 min |

![Act II Progression](eval/figures/fig7_act2_sft_grpo.png)

---

### Closing Thesis — The Future: Looped / Recurrent-Depth Transformers

| Mechanism | What It Decouples | Where in This Project |
| :--- | :--- | :--- |
| **MoE** (DeepSeek-V3) | More **parameters**, same FLOPs/token | Era 3 |
| **Engram** (DeepSeek-V4.1-Flash) | More **static memory**, zero extra dense FFN FLOPs | Era 4 |
| **R1 / GRPO** | More **test-time compute** via explicit `<think>` tokens | Act II |
| **Looped Transformers** *(The Future)* | More **test-time compute** via *latent* recurrent depth (`R` shared-layer loops) — same params, no KV-bloating CoT tokens | Closing Section |

See [PRESENTATION_GUIDE.md](PRESENTATION_GUIDE.md) for the complete slide-by-slide narrative, talking points, and live demo script.

---

## Repository Layout

```text
tiny-llm-history/
├── PROJECT_PLAN.md              # Detailed specs, budgets & milestones
├── PRESENTATION_GUIDE.md        # Slide-by-slide narrative, talking points & live demo script
├── data/
│   ├── build_dataset.py         # Streaming curation pipeline (cleaning, quality, SimHash dedup)
│   └── train_tokenizer.py       # 8,192-vocab byte-level BPE + EN/TR fertility analysis + uint16 shards
├── models/
│   ├── common.py                # Portable device helpers, RoPE, RMSNorm, SWA/Reuse KVCache
│   ├── era1_gpt2.py             # Era 1: MiniGPT2 (wpe, LayerNorm, MHA, GELU)
│   ├── era2_llama.py            # Era 2: MiniLlama (RoPE, RMSNorm, GQA, SwiGLU)
│   ├── era3_moe.py              # Era 3: MiniMoE (1 shared + 8 routed top-2, aux-loss-free bias)
│   └── era4_deepseek_flash.py   # Era 4: MiniDeepSeekFlash (1.96x CED, CSA2 Reuse+SWA, MoE, Mini-Engram)
├── train.py                     # Unified MPS/CUDA trainer logging exact val_bpb, speed & memory
├── ablations.py                 # Turnkey Act I + ablation sweep runner (--skip-existing, --compile)
├── sft_agent/
│   ├── tools.py                 # Safe AST calc(expr), mini-encyclopedia lookup(topic), ReAct loop
│   ├── make_tool_data.py        # Synthetic multi-step & hybrid tool-use dataset generator
│   ├── train_sft.py             # Assistant-only masked SFT on pretrained Era 4
│   ├── train_grpo.py            # Pure-PyTorch Mini-GRPO verifiable-reward RL
│   └── agent_cli.py             # Colorized interactive ReAct terminal demo
├── eval/
│   ├── benchmark.py             # KV scaling, agent prefill/decode profiling, domain val_bpb, samples
│   ├── plot_results.py          # Generates all 7 presentation figures (eval/figures/)
│   ├── results/                 # Saved Act I & Act II JSON/TSV metrics and samples.md
│   └── figures/                 # All 7 high-DPI PNG charts ready for slides
└── tests/
    ├── test_models.py           # Parity, causal-mask leakage, KV-cache & SWA eviction, overfit tests
    └── test_act2.py             # Tool safety, SFT loss masking & end-to-end Act II smoke tests
```

---

## Reproducing Everything

```bash
# 1. Install environment (Python 3.12 + PyTorch MPS/CUDA)
uv sync

# 2. Verify all 4 architectures & Act II pipeline
uv run python tests/test_models.py
uv run python tests/test_act2.py

# 3. Curate dataset (~1 min) & train custom 8,192-vocab BPE tokenizer (~15s)
uv run python data/build_dataset.py --lang en --preset small
uv run python data/train_tokenizer.py --data-dir data/processed/en_small

# 4. Run full Act I 4-era benchmark + ablations + evaluation + plots
uv run python ablations.py --preset small --total-tokens 32768000 --skip-existing
# (On a cloud L4/A100, add: --batch-size 64 --grad-accum 1 --compile)

# 5. Run Act II post-training on Era 4 checkpoint & launch live Micro-Agent demo
uv run python sft_agent/make_tool_data.py
uv run python sft_agent/train_sft.py --base-ckpt runs/deepseek_flash_small_s42/best.pt
uv run python sft_agent/train_grpo.py --sft-ckpt runs/sft_agent_deepseek_flash/best.pt --steps 30 --temperature 0.9
uv run python eval/plot_results.py --preset small
uv run python sft_agent/agent_cli.py --ckpt runs/grpo_agent_deepseek_flash/best.pt --demo
```
