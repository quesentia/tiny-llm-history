# From GPT-2 to Agentic LLMs: A Brief History of Open-Source LLM Architecture (2019–2026)

A controlled, laptop-trainable (Apple Silicon MPS & NVIDIA CUDA) study of how open-source LLM architectures evolved from GPT-2 to DeepSeek-V4.1-Flash — and how the DeepSeek-R1 reasoning/agentic post-training shift connects to modern architectural design.

## Project Structure (Two Acts)

### Act I — Architectural Evolution (Pretraining Showdown)
Four model eras trained on the **exact same curated dataset, tokenizer, and active-parameter / compute budget**, evaluated with **validation bits-per-byte (`val_bpb`)**, throughput (`tok/s`), peak memory, and **KV-cache bytes/token**:

| Era | Model | Key Mechanisms | Core Motivation |
| :--- | :--- | :--- | :--- |
| **1. Classic (2019)** | `MiniGPT2` | Learned pos emb, LayerNorm, MHA, GELU | Baseline autoregressive Transformer |
| **2. Modern Dense (2023–24)** | `MiniLlama` | RoPE, RMSNorm, SwiGLU, GQA | Training stability, length generalization, smaller KV cache |
| **3. Sparse MoE (2024–25)** | `MiniMoE` | Shared + top-k routed experts, load balancing | Decouple total parameter capacity from per-token FLOPs |
| **4. DeepSeek-V4.1-Flash (2026)** | `MiniDeepSeekFlash` | Causal Encoder-Decoder (CED) split, cross-layer KV reuse, MoE, mini-Engram conditional memory | Cheap prefill & tiny KV cache for long-context / agentic workloads + sparse factual lookup |

### Act II — The R1 & Agentic Paradigm Shift (Post-Training on Era 4)
Without changing a single layer of `MiniDeepSeekFlash`:
1. **Tool-Use & Reasoning SFT:** Teach `<think>...</think>` + `<tool>...</tool>` formatting and wrap the model in a lightweight ReAct loop for a live CLI demo.
2. **Mini-GRPO (Stretch):** Lightweight verifiable-reward RL (exact match + format reward on arithmetic/tool tasks) demonstrating how DeepSeek-R1 unlocked reasoning through post-training rather than architecture changes.

## Repository Layout

```text
tiny-llm-history/
├── PROJECT_PLAN.md          # Detailed architecture specs, budgets & milestones
├── data/
│   ├── build_dataset.py     # Curated corpus pipeline (cleaning, dedup, filtering, stats)
│   └── train_tokenizer.py   # Custom BPE tokenizer + EN/TR fertility analysis
├── models/
│   ├── common.py            # Shared building blocks & KV-cache accounting
│   ├── era1_gpt2.py
│   ├── era2_llama.py
│   ├── era3_moe.py
│   └── era4_deepseek_flash.py
├── train.py                 # Unified MPS/CUDA trainer logging val_bpb, speed & memory
├── ablations.py             # Era 4 ablations (Engram on/off, CED/KV-reuse analysis)
├── sft_agent/
│   ├── make_tool_data.py    # Synthetic reasoning + tool-use SFT dataset
│   ├── train_sft.py         # Lightweight SFT on Era 4 checkpoint
│   ├── train_grpo.py        # Stretch: mini-GRPO verifiable-reward RL
│   └── agent_cli.py         # Minimal ReAct tool-calling loop for live demo
└── eval/
    ├── benchmark.py         # Side-by-side eval, KV-cache profiling, sample generation
    └── plot_results.py      # Presentation-ready plots
```

## Quickstart

```bash
uv sync
```
