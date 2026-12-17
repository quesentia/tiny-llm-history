# Project Plan & Experimental Design

## 0. Course Context, Constraints & Reference Specs
- **Course / Format:** AI201 Final Project (solo, >1 week timeline, presentation language TBD — English or Turkish).
- **Professor's Prompt Inspiration:** *"Create a minimalistic version of DeepSeek V4.1 Flash 1017, together with a corresponding dataset that can be used to train it... small enough to train on a regular laptop... explain the characteristics of the model and things you have learned along the way."*
- **Hardware:**
  - Local: **MacBook Pro M4 (16 GB unified memory)** running Python 3.12 (`uv`) + PyTorch MPS.
  - Optional Cloud Burst: Unused Google / Microsoft cloud credits available if we want to run the `large` hero sweep (~30M active params) on a single L4/A100 for cleaner final samples and plots.
- **Real `DeepSeek-V4.1-Flash-1017` Reference Characteristics (vs. Our Laptop Simplifications):**
  - *Real model:* ~552B total MoE backbone + ~196B Engram conditional memory, 1M context, native multimodal; 40-layer **Causal Encoder-Decoder (CED)** split (20-layer encoder activating 8B/token during prefill, 20-layer decoder activating 16B/token during decode); **CSA2** cross-layer KV cache reuse (`Full` / `Reindex` / `Reuse` layer modes), SWA bounded replay, and FP4 KV cache quantization (~890 bytes/token).
  - *Preserved faithfully in `MiniDeepSeekFlash`:* CED split (lighter prefill encoder / heavier decoder), cross-layer KV reuse + SWA modes, fine-grained MoE (shared + routed experts with auxiliary-loss-free load balancing), and mini-Engram hashed n-gram conditional memory.
  - *Deliberately simplified for laptop scale:* Text-only (no native vision encoder) and clean pure-PyTorch reference implementations (no custom CUDA/FP4 KV quantization kernels; analytical FP4 savings can still be plotted in slides alongside measured FP16/BF16 KV reuse savings).

---

## 1. Narrative Arc & Inspirations

### The Two Coupled Axes of Open-Source LLM History
Open-source LLM progress happened along **two coupled axes**:
1. **Architecture (Act I):** How we map tokens to next-token probabilities efficiently (`GPT-2` -> `Llama` -> `DeepSeek-V3 MoE` -> `DeepSeek-V4.1-Flash`).
2. **Training Paradigm (Act II):** How we turn a base next-token predictor into a reasoner and agent. Crucially, **DeepSeek-R1 (Jan 2025) did NOT change the neural network architecture** — it used the exact same architecture as DeepSeek-V3, but introduced GRPO / verifiable-reward RL (`<think>...</think>`) and fueled multi-turn agent loops. That shift broke inference economics (massive repeated prefills + exploding KV caches), which directly forced **Era 4 (`DeepSeek-V4.1-Flash`)** to redesign the Transformer around CED, KV reuse, and Engram memory.

### Design Patterns Borrowed from Andrej Karpathy's Mini-LLM Projects
- **`nanoGPT`:** Keep each era's model in a short, readable, self-contained PyTorch file so side-by-side architectural diffs can be shown directly in presentation slides.
- **`nanochat`:**
  - Use **validation bits-per-byte (`val_bpb`)** as the universal, tokenizer-agnostic evaluation metric.
  - Use clean compute/parameter-matched scaling across experiments.
  - Inject minimal tool-use special tokens (`<|tool|>...<|/tool|>`, inspired by `nanochat`'s `<|python_start|>...<|python_end|>` calculator pattern) + a tiny interactive CLI for the Act II live agent demo.
- **`autoresearch`:** Adopt its disciplined **fixed-budget apples-to-apples experiment harness** (strict token/wall-clock budget + structured experiment log table comparing `val_bpb`, throughput, peak memory, and KV footprint across every run).
- **`minbpe` / `microgpt`:** Conceptual inspiration only (for intuitive slide explanations of BPE tokenization and scalar autograd/attention — not used as training runtime).
- **`llm.c`:** Out of scope (bare-metal C/CUDA systems optimization).

---

## 2. Dataset & Tokenizer Design (Phase 1)

### Language Strategy
- **Configurable (`--lang en | tr | bilingual`)**, defaulting to **`en`** (safest for an English presentation + richest clean small-scale datasets), with a **tokenizer fertility comparison** on English vs. Turkish to highlight why custom BPE + `val_bpb` matters.
- Can switch to `bilingual` (e.g., 75% EN / 25% TR) or `tr` at any time without changing model code.

### Curated Corpus Composition (Target: ~30M–80M clean tokens for M4 / up to 200M for cloud burst)
Instead of dumping raw uncurated web text, we build a transparent, reproducible curation pipeline (`data/build_dataset.py`) with logged filtering stats:
1. **Simple Narrative Prose (~60%):** e.g., `TinyStories` — ensures fluent, grammatical text even at 10M–15M parameters.
2. **Educational / Factual Text (~40%):** e.g., `FineWeb-Edu` (filtered slice) or `Simple English Wikipedia` — introduces structured facts and recurring n-grams where **Engram conditional memory** and **MoE capacity** show measurable gains.
3. **Cleaning & Quality Pipeline (documented for presentation):**
   - Unicode normalization & whitespace cleanup
   - Length filtering (drop fragments/outliers)
   - Exact + near-duplicate document deduplication (hash-based)
   - Clean train / validation split (document-level, zero leakage)

### Tokenizer (`data/train_tokenizer.py`)
- Custom byte-level BPE trained on our curated train split (`vocab_size = 8192` — compact enough that embeddings don't dominate parameter count at 10M–15M scale, while preserving clean subwords).
- Special tokens reserved up front for Act II: `<|bos|>`, `<|eos|>`, `<|user|>`, `<|assistant|>`, `<|think|>`, `<|/think|>`, `<|tool|>`, `<|/tool|>`, `<|obs|>`, `<|/obs|>`.

---

## 3. Scale & Fairness Protocol (Act I)

Two preset scales so we can iterate fast on M4 (16 GB) and optionally do a clean hero sweep on a cloud GPU:

| Preset | Target Hardware | Active Params (non-emb) | Total Params (Era 3/4) | Context Len | Training Tokens |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`small` (default)** | MacBook Pro M4 (MPS) | ~10M | ~25M–35M (MoE + Engram) | 512 | ~25M–40M |
| **`large` (optional)** | Cloud L4 / A100 (CUDA) | ~30M | ~80M–110M | 1024 | ~150M–250M |

### Matching Rule
- All 4 eras are matched on **active non-embedding parameters per decode token** and trained on the **exact same token stream, optimizer schedule, and seed**.
- Primary quality metric: **Validation Bits-Per-Byte (`val_bpb`)**.
- Primary efficiency metrics:
  - **KV-cache bytes per token** (exact analytical + measured cache tensor size)
  - **Prefill latency vs. Decode throughput** (critical for demonstrating Era 4's CED advantage!)
  - **Peak memory** during training & inference

---

## 4. Exact Model Specifications (Small Preset)

- Shared defaults (`small`): `vocab_size=8192`, `seq_len=512`, `d_model=384`, `n_layers=8`, `n_heads=6` (`head_dim=64`).
  *(Exact layer/width dims will be tuned by `models/common.py` parameter-parity checks before running the benchmark.)*

1. **Era 1 — `MiniGPT2`:**
   - Learned absolute positional embeddings, LayerNorm (pre-norm), full MHA (`6 Q / 6 KV` heads), 4x GELU MLP.
2. **Era 2 — `MiniLlama`:**
   - RoPE, RMSNorm, GQA (`6 Q / 2 KV` heads -> 3x smaller KV cache), SwiGLU MLP (`~8/3 * d_model` rounded to multiple of 64).
3. **Era 3 — `MiniMoE` (DeepSeek-V3 style):**
   - Era 2 attention (or lightweight MLA low-rank KV projection) + **Fine-grained MoE** on FFN layers: `1 shared expert + 8 routed experts (top-2 active)` with auxiliary-loss-free bias load balancing (DeepSeek-V3 style) + routing entropy / utilization logging.
4. **Era 4 — `MiniDeepSeekFlash` (DeepSeek-V4.1-Flash style):**
   - **Causal Encoder-Decoder (CED) Split:** First 4 layers = lighter Causal Encoder (smaller active expert count / narrower FFN during prefill); last 4 layers = Decoder layers that project KV states from encoder hidden states / reuse KV across layers.
   - **Cross-Layer KV Reuse (CSA2-inspired):** Layer modes (`Full`, `Reuse`, and bounded Sliding Window Attention on alternating layers) slashing KV-cache footprint per token dramatically compared to Eras 1–3.
   - **Mini-Engram Conditional Memory:** Sparsely accessed hashed n-gram (bigram + trigram) embedding table gated into selected layers via a learned context gate — zero extra dense matmul FLOPs, boosts factual/pattern recall.

### Era 4 Controlled Ablations (`ablations.py`)
1. `MiniDeepSeekFlash` **with Engram vs. without Engram** (does sparse lookup memory lower `val_bpb` at matched active FLOPs?)
2. **KV-cache scaling curve** (`seq_len` = 256 -> 512 -> 2048 -> 8192) comparing Era 1 vs. Era 2 vs. Era 3 vs. Era 4.
3. **Prefill vs. Decode speed** under an agent-like workload (long prompt, short output).
4. **MoE expert load distribution** (with vs. without bias-based load balancing).

---

## 5. Act II — Post-Training: R1 & Micro-Agent Demo

Built on the pretrained `MiniDeepSeekFlash` checkpoint (no architecture changes!):
1. **Synthetic Tool-Use & Reasoning SFT (`sft_agent/`):**
   - Generate ~5,000–10,000 clean multi-step examples using 2 deterministic tools:
     - `calc(expr)` — arithmetic & multi-step word problems
     - `lookup(topic)` — tiny curated mini-encyclopedia lookup
   - Format: `<|user|> ... <|assistant|> <|think|> ... <|/think|> <|tool|> calc(...) <|/tool|> <|obs|> ... <|/obs|> Final answer`
   - Live interactive CLI (`agent_cli.py`) for presentation demo.
2. **Stretch — Mini-GRPO (`train_grpo.py`):**
   - ~100-line pure PyTorch GRPO implementation on a held-out arithmetic + tool-calling task:
     - Sample `G = 4` or `8` completions per prompt
     - Deterministic verifiable reward: `format_ok (+0.2) + tool_valid (+0.3) + exact_answer (+1.0)`
     - Group-normalized advantages + clipped policy update + KL penalty to SFT reference
   - Plot: **Pretrained -> SFT -> GRPO** exact-match accuracy & tool-call reliability.

---

## 6. Milestones

- [x] **Phase 1:** Environment setup (`uv sync`), verify PyTorch MPS on M4, build `data/build_dataset.py` + `data/train_tokenizer.py`
- [x] **Phase 2:** Build unified `train.py` harness + `models/common.py` + Eras 1, 2, 3 (`MiniGPT2`, `MiniLlama`, `MiniMoE`)
- [x] **Phase 3:** Build Era 4 (`MiniDeepSeekFlash`: CED + KV-reuse + MoE + mini-Engram) + unit tests for causal masking & KV cache
- [ ] **Phase 4:** Run Act I 4-era benchmark + Era 4 ablations + generate comparison plots
- [ ] **Phase 5:** Build Act II SFT + `agent_cli.py` (and Mini-GRPO stretch)
- [ ] **Phase 6:** Polish charts, qualitative samples, presentation talking points, and **"The Future: Looped / Recurrent-Depth Transformers"** closing section (connecting Act I efficiency + Act II R1 token-space CoT to latent test-time depth scaling)
