---
description: Core engineering & experimental conventions for tiny-llm-history
---

# Project Guidelines (`tiny-llm-history`)

1. **Read the Plan First:** Check `PROJECT_PLAN.md` before changing model architectures, dataset splits, or experiment budgets.
2. **Environment:** Always run Python scripts via `uv run python ...` (uses pinned Python 3.12 with PyTorch MPS/CUDA).
3. **Device Portability:** Never hardcode `cuda` or `mps` — always use a shared device helper (`cuda` -> `mps` -> `cpu`) and keep precision safe on Apple Silicon MPS (`bfloat16`/`float32` fallbacks where needed).
4. **Scientific Fairness (Act I):**
   - Match all 4 model eras (`MiniGPT2`, `MiniLlama`, `MiniMoE`, `MiniDeepSeekFlash`) on **active non-embedding parameters per decode token**, dataset shards, tokenizer, seed, and training token budget.
   - Always log **validation bits-per-byte (`val_bpb`)**, throughput (`tok/s`), peak memory, and **KV-cache bytes/token**.
5. **Code Clarity:** Keep each era's model file (`models/era1_gpt2.py` through `models/era4_deepseek_flash.py`) clean, self-contained, and readable so architectural diffs can be shown directly in presentation slides.
6. **Verification:** Every model architecture must pass causal-mask leakage tests, shape checks, KV-cache equivalence checks, and a short finite-loss overfit test before running full training.
