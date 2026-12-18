# Presentation Guide & Talking Points (AI201 Final Project)

**Title:** *From GPT-2 to Agentic LLMs: A Controlled History of Open-Source LLM Architecture (2019–2026)*  
**Format:** ~12–15 minutes + 2-minute live Micro-Agent CLI demo  
**Hardware:** Everything trained from scratch on a single **MacBook Pro M4 (16 GB)** in PyTorch `bfloat16`.

---

## Slide-by-Slide Blueprint (13 Slides)

### Slide 1 — Title & Motivation
- **Prompt anchor:** Build a minimalistic laptop-trainable version of **DeepSeek-V4.1-Flash-1017** + its dataset, and explain what makes it tick and what we learned along the way.
- **Core Hook:** Instead of building DeepSeek-V4.1-Flash in a vacuum, we reconstruct **7 years of open-source LLM evolution (`2019 → 2026`)** in a single controlled laboratory—matching every era on **~14.2M active non-embedding parameters**, identical data stream, tokenizer, and 32.8M-token budget.

### Slide 2 — The Two Coupled Axes of LLM Progress
- **Thesis:** Modern LLMs didn't evolve by accident—**Architecture (Act I)** and **Training Paradigm (Act II)** co-evolved:
  1. `2019` **GPT-2** → Classic dense Transformer baseline.
  2. `2023–24` **Llama** → Better stability, length generalization & 3× smaller KV cache.
  3. `2024–25` **DeepSeek-V3 MoE** → Decouple total capacity from per-token FLOPs.
  4. `Jan 2025` **DeepSeek-R1** *(ZERO architecture changes!)* → GRPO RL unlocked long `<think>` chains & agent loops—which **broke inference economics** (huge repeated prefills + exploding KV caches).
  5. `2026` **DeepSeek-V4.1-Flash** → Directly redesigned the Transformer around **CED, CSA2 KV reuse, SWA, and Engram** to survive the agentic/reasoning era.

### Slide 3 — Dataset Curation & Why `val_bpb` Matters
- **Visual:** `eval/figures/fig6_tokenizer_fertility.png`
- **Data Curation Funnel (`data/build_dataset.py`):**
  - 180 MB clean text: **60% TinyStories** (fluent grammar at 14M scale) + **40% FineWeb-Edu** (structured facts & recurring n-grams to test MoE & Engram).
  - Real filtering impact: dropped **1,100 exact duplicates** from TinyStories; dropped **1,561 length outliers** & **191 URL-heavy docs** from FineWeb-Edu. Verified **0 overlap** across 142,620 train / 6,592 val docs.
- **Tokenizer Fertility Finding:** On 5 parallel English vs. Turkish passages with our 8,192-vocab EN BPE:
  - English: `1.42 tok/word` (`4.50 B/tok`) vs. Turkish: **`4.62 tok/word`** (`1.68 B/tok`) — **2.74× more tokens** for identical meaning!
  - **Lesson:** Token-level perplexity is biased by tokenization; **bits-per-byte (`val_bpb`)** is the universal, fair metric.

### Slide 4 — Scientific Fairness Protocol (Parameter Parity)
- Show the exact parity table across all 4 eras (~14.2M active non-emb params, within ±1.14%):
  - `MiniGPT2`: `14.20M` active | `14.20M` total | `12,288 B/tok` KV
  - `MiniLlama`: `14.36M` active | `14.36M` total | `4,096 B/tok` KV (**3×↓**)
  - `MiniMoE`: `14.24M` active | `36.35M` total (**2.56× capacity**) | `4,096 B/tok` KV
  - `MiniDeepSeekFlash`: `14.29M` active (`4.83M` Enc / `9.45M` Dec) | `41.57M` + `4.19M` Engram | `1,408 B/tok` @ 512 (**8.7×↓**)
- Mention our verification suite (`tests/test_models.py`): `0.00` causal-mask leakage, `< 5e-7` KV-cache equivalence (even under SWA eviction), and exact measured-vs-analytical KV byte accounting.

### Slide 5 — Architectural Diff: Era 1 (`MiniGPT2`) → Era 2 (`MiniLlama`) → Era 3 (`MiniMoE`)
- Show clean 10-line side-by-side diffs from `models/era1_gpt2.py`, `models/era2_llama.py`, and `models/era3_moe.py`:
  - **Era 1 → Era 2:** `wpe → RoPE`, `LayerNorm → RMSNorm`, `MHA (6Q/6KV) → GQA (6Q/2KV)`, `GELU → SwiGLU`.
  - **Era 2 → Era 3:** Dense SwiGLU → **1 Shared + 8 Routed Experts (top-2 active)** with DeepSeek-V3 **auxiliary-loss-free bias load balancing** (non-grad bias shifts selection without distorting the language modeling loss).

### Slide 6 — Deep Dive: Era 4 (`MiniDeepSeekFlash`) vs. Real `DeepSeek-V4.1-Flash-1017`
- Clearly distinguish what we preserved faithfully vs. simplified for a laptop:
  - **Preserved faithfully:**
    1. **Causal Encoder-Decoder (CED) Split:** 4 lighter Encoder layers (`top-1`, `d_exp=352` → `4.83M`) + 4 heavier Decoder layers (`top-2`, `d_exp=576` → `9.45M`) = **`1.96×` decoder/encoder ratio** (matching real DeepSeek-V4.1-Flash's `16B / 8B = 2.0×`).
    2. **CSA2 Cross-Layer KV Reuse + Bounded SWA (`W=128`):** `L0=Full, L1=SWA, L2=Reuse(0), L3=SWA | L4=Full, L5=Reuse(4), L6=SWA, L7=Reuse(4)`. Only **2** layers grow with sequence length!
    3. **Mini-Engram Conditional Memory:** 4 prime-sized causal bigram/trigram lookup tables (`4.19M` sparse params) fused via RMSNorm + context-aware sigmoid gate at `L1` and `L5`.
  - **Honest laptop simplifications:** Text-only (no native vision encoder), pure-PyTorch reference ops (no custom CUDA DeepGEMM or FP4 KV kernels—FP4 plotted analytically alongside measured BF16).

### Slide 7 — Act I Results: Quality vs. Training Tokens
- **Visual:** `eval/figures/fig1_val_bpb_curves.png`
- **Headline:** Strict monotonic drop across all 4 eras on **both** domains at matched active parameters:
  - `MiniGPT2` **`1.2527`** → `MiniLlama` **`1.1077`** (`-0.1450`) → `MiniMoE` **`1.0799`** (`-0.0278`) → `MiniDeepSeekFlash` **`1.0694`** (`-0.0105`).
- **2.5× Architectural Data/Compute Multiplier:** `MiniDeepSeekFlash` at **13.1M tokens** (`1.2295`) already beats `MiniGPT2`'s full **32.8M-token** run (`1.2527`) at identical `14.2M` active parameters (and beats `MiniLlama`'s 32.8M run by **24.6M tokens**, `1.33×` fewer tokens).
- **Biggest surprise:** Even with 6 of 8 attention layers restricted to SWA or KV Reuse, Era 4 didn't lose quality—it **won #1 overall (`1.0694`), narrative (`0.7364`), and educational (`1.6224`)!**

### Slide 8 — Act I Efficiency: KV-Cache Scaling & Agent Latency Reality Check
- **Visuals:** `eval/figures/fig2_kv_cache_scaling.png` + `eval/figures/fig4_prefill_decode_agent.png`
- **KV-Cache Win:** For 16 concurrent 8K-context agent sessions, KV cache drops from **1,536 MB** (`GPT-2`) → **512 MB** (`Llama/MoE`, 3×↓) → **131 MB** (`MiniDeepSeekFlash` BF16, **11.7×↓**) → **33 MB** (FP4 est., **46.9×↓**).
- **Systems Reality Check (great Q&A insight!):** On M4 MPS batch=1 in eager Python, `MiniMoE` & `MiniDeepSeekFlash` decode at ~9–10 ms/tok vs. 1.2–2.1 ms/tok for dense models because per-expert Python dispatch is **kernel-launch bound**, not FLOP-bound. Real serving engines (DeepGEMM / fused grouped-GEMM CUDA) eliminate that gap—proving why **architecture and systems kernels must co-design**.

### Slide 9 — Controlled Ablation 1: Mini-Engram & the 25× Domain-Inversion Discovery
- **Visual:** `eval/figures/fig3_engram_ablation.png`
- **Centerpiece Original Insight (Coupled Division of Labor):**
  - `MoE → Flash w/o Engram` (CED + CSA2 + SWA alone): Narrative drops **`-0.0073`**, while Educational/Factual barely moves (**`-0.0010`**, `edu/narr = 0.13×`)!
  - `Flash w/o Engram → Flash w/ Engram`: Ratio **inverts by 25× (`0.13× → 3.21×`)** — Narrative drops `-0.0030`, while **Educational/Factual drops `-0.0096`** (**90% of Era 4's entire factual gain over MoE!**).
  - **Takeaway:** CED + CSA2/SWA buys an `8.7×–12×` smaller KV cache & fluent local modeling, while Engram pays back the factual-recall tax in `O(1)` sparse memory (`< 1.4%` throughput cost: `7,370` vs `7,474 tok/s`).
- **Organic Gate Trajectory:** The learned Engram context gate rose from `0.497 → 0.700` over the first 200 steps and held steady at `~0.69`.

### Slide 10 — Controlled Ablation 2: DeepSeek-V3 Aux-Loss-Free MoE Load Balancing
- **Visual:** `eval/figures/fig5_moe_load_balance.png`
- **Headline:** A rare **double win** (both quality AND hardware speed):
  - **Balanced:** Expert loads sit razor-flat at **12.5%** (`val CV = 0.02`, per-layer `0.06`), `val_bpb = 1.0799`, speed = **`7,621 tok/s`**.
  - **Unbalanced (`--no-load-balance`):** Loads swing **8.2%–17.0%** (`per-layer CV = 0.68`), `val_bpb` worsens to `1.0838`, AND training slows down **41%** (`4,459 tok/s`) because overloaded experts become stragglers!

### Slide 11 — Act II: The R1 Paradigm Shift (Zero Architecture Changes!)
- **Visual:** `eval/figures/fig7_act2_sft_grpo.png`
- **Story:** A 14M pretrained base model writes fluent TinyStories but hallucinates on *"Water boils when it is heated to..."* (`eval/results/samples.md`) and scores **0.0%** on tool-calling/math tasks.
- Without changing a single weight shape of `MiniDeepSeekFlash`:
  1. **9.5 min of assistant-only masked SFT** (masking `<|user|>` and `<|obs|>...<|/obs|>` so it never hallucinates tool outputs) jumps held-out exact match from **`0.0% → 96.0%`** (`100%` on single-calc, 3-step multi-calc, and encyclopedia lookup; `60%` on hybrid `lookup+calc`).
  2. **5.5 min of pure-PyTorch Mini-GRPO** (`G=4` live ReAct rollouts, verifiable reward `format +0.2 / tool +0.3 / exact +1.0`, unbiased KL penalty) pushes exact match to **`98.0%`** (`reward 1.460 → 1.468`)!
- **Honest RL Lesson:** Once SFT hits 96%, most GRPO prompt groups score all `1.500` → zero group variance (`std = 0`, advantage collapse). RL shines most when tasks sit in the **30%–80% solvable zone**!

### Slide 12 — LIVE DEMO: 14M Micro-Agent in the Terminal (2 min)
Run live right in front of the class:
```bash
uv run python sft_agent/agent_cli.py --ckpt runs/grpo_agent_deepseek_flash/best.pt --demo
```
**Demo talking points:**
1. **Multi-step parentheses:** `What is (18 + 24) * 7?` → chains `calc(18 + 24) = 42` → `calc(42 * 7) = 294`.
2. **OOD 3-tool word problem:** `Alice buys 6 notebooks at 14 dollars each and 3 pens at 5 dollars each.` (note: `"pens"` was *never* in the training vocabulary of items!) → 3 chained `calc()` calls → `99`.
3. **Self-referential lookup:** `Explain deepseek r1.` → calls `lookup(deepseek_r1)` and explains the very algorithm that trained it!
4. **Honest Error Analysis (bonus credit!):** Point out the 4th prompt (`Mars and Saturn moons`) where it plans both planets in `<|think|>` yet calls `lookup(saturn)` twice (`146 + 146 = 292`)—showing what happens when a task family makes up only `3.25%` of SFT data at 14M scale.
5. Optional audience question: launch interactive REPL (`agent_cli.py` without `--demo`) and let the professor try a math expression or topic like `Explain engram.` or `What is 73 * 19?`!

### Slide 13 — Closing: "The Future" — Looped / Recurrent-Depth Transformers
- **Visual/Table:** The 4-Row Decoupling Synthesis:

| Paradigm | What It Decouples | Trade-off |
| :--- | :--- | :--- |
| **MoE** *(Era 3)* | More **parameters** at fixed FLOPs/token | Needs higher VRAM + load balancing |
| **Engram** *(Era 4)* | More **static memory** at zero extra dense FFN FLOPs | Great for recurring facts/n-grams, not multi-step logic |
| **R1 / GRPO** *(Act II)* | More **test-time compute** via explicit `<think>` tokens | Bloats KV cache & decode latency → forced Era 4! |
| **Looped Transformers** *(The Future: Huginn / Ouro)* | More **test-time compute** via *latent* recurrent depth (looping shared layers `R` times per token) | Scales thinking depth **without** adding parameters or emitting verbose CoT tokens |

- **Closing Line:** *"The last 7 years taught us how to decouple parameters (MoE), static memory (Engram), and KV-cache footprint (GQA/CSA2/SWA). After R1 proved test-time compute works in token space, the next frontier—Looped Transformers—brings test-time compute back inside the architecture in latent space."*

---

## Key Lessons Learned (For Professor Q&A)
1. **Hardware-aware Python matters:** Replacing per-expert `torch.where` syncs with a single `argsort + bincount` boosted M4 MPS MoE throughput by **+29%** immediately—and aux-loss-free balancing added another **+71%** (`4,459 → 7,621 tok/s`).
2. **Catch bugs with unit tests BEFORE 8-hour sweeps:** Our `tests/test_models.py` caught a subtle per-layer `KVCache.seq_len` prefill bug and verified exact SWA eviction (`W=6 < T=18`) to `1.79e-7` before we ever spent a minute training.
3. **Small models need tools, not bigger weights, for exact facts & math:** A 14M model cannot memorize `47 * 23` or encyclopedia trivia reliably, yet 9.5 minutes of masked SFT + GRPO turns it into a **98%-accurate** multi-step tool user.
