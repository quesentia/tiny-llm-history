"""Step-by-step forward-pass X-Ray tracer for MiniDeepSeekFlash.

Captures exact tensor shapes, numerical previews, causal attention heatmaps,
KV-cache reuse/SWA behavior, Mini-Engram n-gram hash lookups & context gates,
MoE specialist routing weights, and final next-token probability distributions.

Supports two interactive teaching modes:
  - "glassbox": Ultra-tiny 2-layer, d_model=8 MiniDeepSeekFlash where EVERY
    number in every (1, T, 8) tensor is visible on screen.
  - "trained" : Loads the real trained Era 4 checkpoint (`best.pt`) so live
    attention maps, Engram gates, MoE routing, and next-word predictions are
    100% genuine.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from models import build_model
from models.common import ModelConfig, apply_rope, repeat_kv
from models.era4_deepseek_flash import MiniDeepSeekFlash
from models.hub import ensure_checkpoint

DEFAULT_CKPT = Path("runs/deepseek_flash_small_s42/best.pt")
DEFAULT_TOK = Path("data/processed/en_small/tokenizer.json")
MAX_TRACE_TOKENS = 24
MAX_PREVIEW_COLS = 12


def _fmt_tok(raw: str) -> str:
    if raw == "\n":
        return "↵"
    if raw.startswith(" "):
        return "·" + raw[1:]
    return raw


def _tensor_preview(
    x: torch.Tensor,
    token_labels: list[str],
    prev: torch.Tensor | None = None,
    max_cols: int = MAX_PREVIEW_COLS,
) -> dict[str, Any]:
    """Summarize a (1, T, D) activation tensor for visual heatmap & debugger inspection."""
    t_mat = x[0].detach().float().cpu()  # (T, D)
    t_len, d_full = t_mat.shape
    d_show = min(d_full, max_cols)
    sub = t_mat[:, :d_show]

    delta_l2: list[float] = []
    if prev is not None and prev.shape == x.shape:
        diff = (x[0].detach().float().cpu() - prev[0].detach().float().cpu()).norm(dim=-1)
        delta_l2 = [round(float(v), 3) for v in diff.tolist()]

    return {
        "shape": [1, t_len, d_full],
        "shown_dims": d_show,
        "total_dims": d_full,
        "truncated": d_full > d_show,
        "rows": token_labels,
        "cols": [f"d{i}" for i in range(d_show)],
        "values": [[round(float(v), 3) for v in row] for row in sub.tolist()],
        "min": round(float(t_mat.min().item()), 3),
        "max": round(float(t_mat.max().item()), 3),
        "mean": round(float(t_mat.mean().item()), 3),
        "std": round(float(t_mat.std().item()), 3),
        "abs_max": round(float(t_mat.abs().max().item()), 3),
        "delta_l2": delta_l2,
    }


def _manual_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact causal (+ optional SWA) attention AND return explicit attention weights."""
    # q, k, v: (1, H, T, D)
    t = q.size(2)
    scale = 1.0 / math.sqrt(q.size(-1))
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale  # (1, H, T, T)

    pos = torch.arange(t, device=q.device)
    q_pos = pos.unsqueeze(1)
    k_pos = pos.unsqueeze(0)
    if window_size is None:
        allowed = k_pos <= q_pos
    else:
        allowed = (k_pos <= q_pos) & (k_pos > q_pos - window_size)

    scores = scores.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))
    weights = F.softmax(scores, dim=-1)  # (1, H, T, T)
    out = torch.matmul(weights, v.float()).to(q.dtype)
    return out, weights[0]  # weights: (H, T, T)


class ModelXRayEngine:
    """Loads both the Ultra-Tiny Glass-Box model and the real Trained MiniDeepSeekFlash."""

    def __init__(self, ckpt_path: Path = DEFAULT_CKPT, tok_path: Path = DEFAULT_TOK) -> None:
        self.tok_path = tok_path
        self.ckpt_path = ckpt_path
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.vocab_size = self.tokenizer.get_vocab_size()
        self.device = torch.device("cpu")  # Fast (<40ms) and zero MPS startup lag for single prompts

        # 1) Build deterministic Ultra-Tiny Glass-Box MiniDeepSeekFlash (2 layers, d=8!)
        torch.manual_seed(42)
        gb_cfg = ModelConfig(
            vocab_size=self.vocab_size,
            seq_len=64,
            d_model=8,
            n_layers=2,
            n_heads=2,
            n_kv_heads=1,
            n_shared_experts=1,
            n_routed_experts=4,
            moe_top_k=2,
            flash_enc_top_k=1,
            flash_dec_top_k=2,
            flash_enc_d_expert=12,
            flash_dec_d_expert=16,
            swa_window=4,
            use_engram=True,
            engram_table_size=257,
            engram_head_dim=4,
        )
        self.glassbox_model: MiniDeepSeekFlash = build_model("deepseek_flash", gb_cfg).to(self.device)
        # Quick ~1s micro-fit on 3 short teaching sentences so Glass-Box predictions are intuitive
        self._fit_glassbox_presets()
        self.glassbox_model.eval()

        # 2) Load real trained MiniDeepSeekFlash checkpoint (auto-downloading if needed)
        self.trained_model: MiniDeepSeekFlash | None = None
        if not ckpt_path.exists():
            ensure_checkpoint(ckpt_path, allow_fail=True)
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg = ModelConfig(**ckpt["config"])
            m = build_model(ckpt["model_name"], cfg).to(self.device).eval()
            m.load_state_dict(ckpt["model_state_dict"])
            self.trained_model = m

    def _fit_glassbox_presets(self) -> None:
        sents = [
            "Once upon a time, a little girl found a red ball.",
            "The curious fox saw a shiny blue bird in the forest.",
            "The solar system consists of the Sun and eight planets.",
        ]
        m = self.glassbox_model.train()
        opt = torch.optim.AdamW(m.parameters(), lr=0.05)
        encoded = [torch.tensor([self.tokenizer.encode(s, add_special_tokens=False).ids], device=self.device) for s in sents]
        for _ in range(35):
            opt.zero_grad(set_to_none=True)
            total_loss = torch.tensor(0.0, device=self.device)
            for seq in encoded:
                _, loss, _ = m(seq[:, :-1], targets=seq[:, 1:])
                assert loss is not None
                total_loss = total_loss + loss
            total_loss.backward()
            opt.step()
            m.update_moe_biases()

    def status(self) -> dict[str, Any]:
        return {
            "has_trained": self.trained_model is not None,
            "ckpt_path": str(self.ckpt_path),
            "vocab_size": self.vocab_size,
            "modes": {
                "trained": self.trained_model.param_summary() if self.trained_model is not None else None,
                "glassbox": self.glassbox_model.param_summary(),
            },
        }

    @torch.no_grad()
    def trace(self, prompt: str, mode: str = "trained", temperature: float = 0.0) -> dict[str, Any]:
        if mode == "trained" and self.trained_model is not None:
            model = self.trained_model
            actual_mode = "trained"
            mode_label = "Trained MiniDeepSeekFlash (14.29M Active · 8 Layers · d=384)"
        else:
            model = self.glassbox_model
            actual_mode = "glassbox"
            mode_label = "Ultra-Tiny Glass-Box MiniDeepSeekFlash (2 Layers · d=8 — Every Number Visible!)"

        prompt = prompt.strip() or "Once upon a time"
        enc = self.tokenizer.encode(prompt, add_special_tokens=False)
        ids = enc.ids[:MAX_TRACE_TOKENS]
        if not ids:
            ids = [0]

        t_len = len(ids)
        token_objs: list[dict[str, Any]] = []
        token_labels: list[str] = []
        for pos, tid in enumerate(ids):
            raw = self.tokenizer.decode([tid], skip_special_tokens=False)
            disp = _fmt_tok(raw)
            token_objs.append(
                {
                    "pos": pos,
                    "id": int(tid),
                    "raw": raw,
                    "display": disp,
                    "utf8_bytes": len(raw.encode("utf-8")),
                }
            )
            token_labels.append(f"{pos}:{disp}")

        idx = torch.tensor([ids], dtype=torch.long, device=self.device)  # (1, T)
        cfg = model.config
        steps: list[dict[str, Any]] = []

        # ------------------------------------------------------------------
        # STEP 0: Tokenization (Text -> Integer Token IDs)
        # ------------------------------------------------------------------
        steps.append(
            {
                "step_idx": len(steps),
                "kind": "tokenize",
                "badge": "INPUT",
                "short_name": "1. Tokenize Input",
                "title": "Break Text Into Word Pieces (Token IDs)",
                "explanation": (
                    "Computers can't do math on raw text. First, our custom 8,192-piece dictionary splits "
                    f"your prompt into {t_len} integer IDs — producing a 2D integer tensor of shape [1, {t_len}]."
                ),
                "input_shape": f"string ({len(prompt)} chars)",
                "output_shape": f"[1, {t_len}]  (int64)",
                "formula": "prompt  →  BPE Tokenizer  →  token_ids [1, T]",
                "tokens": token_objs,
            }
        )

        # ------------------------------------------------------------------
        # STEP 1: Token Embedding (Integer IDs -> Continuous Vectors)
        # ------------------------------------------------------------------
        x = model.tok_emb(idx)  # (1, T, D)
        steps.append(
            {
                "step_idx": len(steps),
                "kind": "embed",
                "badge": "EMBED",
                "short_name": "2. Look Up Embeddings",
                "title": f"Turn Each Token ID Into a {cfg.d_model}-Number Meaning Vector",
                "explanation": (
                    f"Each token ID looks up its own row of {cfg.d_model} learned numbers in the embedding table. "
                    f"Now our data is a 3D floating-point tensor of shape [1, {t_len}, {cfg.d_model}]: "
                    f"1 sentence × {t_len} tokens × {cfg.d_model} features."
                ),
                "input_shape": f"[1, {t_len}]",
                "output_shape": f"[1, {t_len}, {cfg.d_model}]",
                "formula": f"token_ids [1, {t_len}]  →  tok_emb[{cfg.vocab_size} × {cfg.d_model}]  →  h [1, {t_len}, {cfg.d_model}]",
                "tensor": _tensor_preview(x, token_labels),
            }
        )

        # Precompute RoPE & causal padded_idx for Mini-Engram
        cos, sin = model._get_rope(0, t_len, self.device)
        prefix = torch.zeros((1, 2), dtype=torch.long, device=self.device)
        padded_idx = torch.cat((prefix, idx), dim=1)  # (1, T + 2)
        shared_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        # ------------------------------------------------------------------
        # STEP 2..N: Traverse Every Layer (Attention -> Optional Engram -> MoE)
        # ------------------------------------------------------------------
        for blk in model.blocks:
            spec = blk.spec
            stage_label = "Encoder (Light)" if spec.stage == "encoder" else "Decoder (Heavy)"
            stage_badge = "ENCODER" if spec.stage == "encoder" else "DECODER"
            li = spec.layer_idx

            # --- A) CSA2 Attention ---
            x_before_attn = x
            h_norm = blk.norm1(x)
            attn = blk.attn
            b, t, c = h_norm.shape
            q = attn.q_proj(h_norm).view(b, t, attn.n_heads, attn.head_dim).transpose(1, 2)
            q = apply_rope(q, cos, sin)

            if attn.attn_mode == "reuse":
                assert attn.reuse_source is not None
                k, v = shared_kv[attn.reuse_source]
                kv_bytes_layer = 0
                mode_plain = f"Reuses Layer {attn.reuse_source}'s Memory (0 extra KV bytes!)"
                attn_expl = (
                    f"Layer {li} does NOT compute new Key/Value memory — it asks its own fresh Questions (Q) "
                    f"against Layer {attn.reuse_source}'s already-saved memory! That saves 100% of KV memory for this layer."
                )
            else:
                assert attn.k_proj is not None and attn.v_proj is not None
                k = attn.k_proj(h_norm).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
                v = attn.v_proj(h_norm).view(b, t, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
                k = apply_rope(k, cos, sin)
                if attn.attn_mode == "full":
                    shared_kv[li] = (k, v)
                    kv_bytes_layer = 2 * attn.n_kv_heads * attn.head_dim * 2 * t  # BF16 bytes for T tokens
                    mode_plain = "Full Global Memory (Anchor Layer)"
                    attn_expl = (
                        f"Every word looks back at ALL earlier words (future words are strictly blocked!) to gather context. "
                        f"Layer {li} saves a compact {attn.n_kv_heads}-head KV memory anchor that later layers can reuse."
                    )
                else:
                    eff_w = min(t, attn.window_size or t)
                    kv_bytes_layer = 2 * attn.n_kv_heads * attn.head_dim * 2 * eff_w
                    mode_plain = f"Local Sliding Window (Last {attn.window_size} words only)"
                    attn_expl = (
                        f"Each word only checks the nearest {attn.window_size} preceding words for sharp local grammar, "
                        f"keeping KV memory strictly bounded even on huge documents."
                    )

            k_exp = repeat_kv(k, attn.n_rep)
            v_exp = repeat_kv(v, attn.n_rep)
            attn_out, attn_weights = _manual_causal_attention(q, k_exp, v_exp, window_size=attn.window_size)
            attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, c)
            attn_delta = attn.o_proj(attn_out)
            x = x_before_attn + attn_delta

            avg_weights = attn_weights.mean(dim=0)  # (T, T)
            per_head_weights = [
                [[round(float(val), 3) for val in row] for row in attn_weights[h].tolist()]
                for h in range(attn_weights.size(0))
            ]

            steps.append(
                {
                    "step_idx": len(steps),
                    "kind": "attention",
                    "badge": stage_badge,
                    "layer_idx": li,
                    "stage": stage_label,
                    "short_name": f"L{li} · Attention ({attn.attn_mode.upper()})",
                    "title": f"Layer {li} ({stage_label}) — Reading Context: {mode_plain}",
                    "explanation": attn_expl,
                    "input_shape": f"[1, {t_len}, {cfg.d_model}]",
                    "output_shape": f"[1, {t_len}, {cfg.d_model}]",
                    "formula": (
                        f"Q[1,{attn.n_heads},{t_len},{attn.head_dim}] · Kᵀ[1,{attn.n_kv_heads}→{attn.n_heads},{attn.head_dim},{t_len}] "
                        f"→ Softmax(causal) · V → + residual"
                    ),
                    "attention": {
                        "mode": attn.attn_mode,
                        "mode_plain": mode_plain,
                        "reuse_source": attn.reuse_source,
                        "window_size": attn.window_size,
                        "n_q_heads": attn.n_heads,
                        "n_kv_heads": attn.n_kv_heads,
                        "kv_bytes_bf16": kv_bytes_layer,
                        "tokens": [to["display"] for to in token_objs],
                        "avg_matrix": [[round(float(val), 3) for val in row] for row in avg_weights.tolist()],
                        "head_matrices": per_head_weights,
                    },
                    "tensor": _tensor_preview(x, token_labels, prev=x_before_attn),
                }
            )

            # --- B) Optional Mini-Engram Conditional Memory ---
            if blk.engram is not None:
                x_before_eng = x
                eng = blk.engram
                t2, t1, t0 = padded_idx[:, :-2], padded_idx[:, 1:-1], padded_idx[:, 2:]
                h_bi0 = (t1 * eng._BI_PRIMES[0][0] + t0 * eng._BI_PRIMES[0][1]) % eng.table_size
                h_bi1 = (t1 * eng._BI_PRIMES[1][0] + t0 * eng._BI_PRIMES[1][1]) % eng.table_size
                h_tri0 = (t2 * eng._TRI_PRIMES[0][0] + t1 * eng._TRI_PRIMES[0][1] + t0 * eng._TRI_PRIMES[0][2]) % eng.table_size
                h_tri1 = (t2 * eng._TRI_PRIMES[1][0] + t1 * eng._TRI_PRIMES[1][1] + t0 * eng._TRI_PRIMES[1][2]) % eng.table_size

                mem = torch.cat(
                    (eng.tables[0](h_bi0), eng.tables[1](h_bi1), eng.tables[2](h_tri0), eng.tables[3](h_tri1)),
                    dim=-1,
                )
                q_ctx = eng.q_norm(x_before_eng)
                k_mem = eng.k_norm(eng.k_proj(mem))
                gate = torch.sigmoid((q_ctx * k_mem).sum(dim=-1, keepdim=True) / math.sqrt(eng.d_model))
                eng_delta = gate.to(x.dtype) * eng.v_proj(mem)
                x = x_before_eng + eng_delta

                engram_rows = []
                for pos in range(t_len):
                    prev_w = token_objs[pos - 1]["display"] if pos >= 1 else "∅"
                    prev2_w = token_objs[pos - 2]["display"] if pos >= 2 else "∅"
                    cur_w = token_objs[pos]["display"]
                    engram_rows.append(
                        {
                            "pos": pos,
                            "token": cur_w,
                            "bigram": f"({prev_w}, {cur_w})",
                            "trigram": f"({prev2_w}, {prev_w}, {cur_w})",
                            "bi_slot": int(h_bi0[0, pos].item()),
                            "tri_slot": int(h_tri0[0, pos].item()),
                            "gate": round(float(gate[0, pos, 0].item()), 3),
                        }
                    )

                steps.append(
                    {
                        "step_idx": len(steps),
                        "kind": "engram",
                        "badge": "ENGRAM",
                        "layer_idx": li,
                        "stage": stage_label,
                        "short_name": f"L{li} · Fact Dictionary (Engram)",
                        "title": f"Layer {li} — Fast N-Gram Memory Lookup (Mini-Engram)",
                        "explanation": (
                            f"Instead of burning big matrix multiplications to memorize common word pairs and facts, "
                            f"Mini-Engram hashes each 2-word and 3-word phrase directly into O(1) memory slots, then uses a "
                            f"learned valve (gate α) to decide how much retrieved memory to mix into each word."
                        ),
                        "input_shape": f"[1, {t_len}, {cfg.d_model}] + token_ids",
                        "output_shape": f"[1, {t_len}, {cfg.d_model}]",
                        "formula": f"hash(xₜ₋₂,xₜ₋₁,xₜ) → Lookup[{eng.table_size}×{eng.head_dim}]×4 → gate α · v + residual",
                        "engram": {
                            "table_size": eng.table_size,
                            "mean_gate": round(float(gate.mean().item()), 3),
                            "rows": engram_rows,
                        },
                        "tensor": _tensor_preview(x, token_labels, prev=x_before_eng),
                    }
                )

            # --- C) DeepSeek Fine-Grained MoE Specialists ---
            x_before_moe = x
            h_moe_in = blk.norm2(x_before_moe)
            moe = blk.moe
            flat_x = h_moe_in.reshape(-1, moe.d_model)
            scores = torch.sigmoid(moe.router(flat_x).float())
            sel_scores = scores + moe.expert_bias if moe.use_load_balancing else scores
            topk_idx = torch.topk(sel_scores, k=moe.top_k, dim=-1).indices  # (T, K)
            topk_s = scores.gather(-1, topk_idx)
            topk_w = topk_s / (topk_s.sum(dim=-1, keepdim=True) + 1e-9)

            # Run actual MoE forward for exact output
            moe_delta = moe(h_moe_in)
            x = x_before_moe + moe_delta

            per_tok_routing = []
            expert_hits = [0] * moe.n_routed
            for pos in range(t_len):
                chosen = [int(e) for e in topk_idx[pos].tolist()]
                weights_p = [round(float(w), 3) for w in topk_w[pos].tolist()]
                for e in chosen:
                    expert_hits[e] += 1
                per_tok_routing.append(
                    {
                        "pos": pos,
                        "token": token_objs[pos]["display"],
                        "chosen": chosen,
                        "weights": weights_p,
                        "all_scores": [round(float(v), 3) for v in scores[pos].tolist()],
                    }
                )

            steps.append(
                {
                    "step_idx": len(steps),
                    "kind": "moe",
                    "badge": "MOE",
                    "layer_idx": li,
                    "stage": stage_label,
                    "short_name": f"L{li} · Specialists (top-{moe.top_k}/{moe.n_routed})",
                    "title": f"Layer {li} ({stage_label}) — Routing Each Word to Specialists",
                    "explanation": (
                        f"Every word always visits 1 Generalist (Shared Expert), plus a fast router picks only the "
                        f"top {moe.top_k} out of {moe.n_routed} Specialist sub-networks (each width {moe.d_expert}). "
                        f"The other {moe.n_routed - moe.top_k} specialists sleep — giving huge brain capacity at low compute!"
                    ),
                    "input_shape": f"[1, {t_len}, {cfg.d_model}]",
                    "output_shape": f"[1, {t_len}, {cfg.d_model}]",
                    "formula": f"1 Shared({moe.d_expert}) + Top-{moe.top_k} of {moe.n_routed} Specialists({moe.d_expert}) + residual",
                    "moe": {
                        "n_shared": moe.n_shared,
                        "n_routed": moe.n_routed,
                        "top_k": moe.top_k,
                        "d_expert": moe.d_expert,
                        "expert_hits": expert_hits,
                        "routing": per_tok_routing,
                    },
                    "tensor": _tensor_preview(x, token_labels, prev=x_before_moe),
                }
            )

        # ------------------------------------------------------------------
        # FINAL STEP: Final Norm -> Vocabulary Projection -> Next-Word Probs
        # ------------------------------------------------------------------
        x_final = model.norm_f(x)
        logits = model.lm_head(x_final)  # (1, T, V)

        per_pos_top: list[list[dict[str, Any]]] = []
        for pos in range(t_len):
            l_pos = logits[0, pos].float()
            probs = F.softmax(l_pos / max(temperature, 1.0) if temperature > 0 else l_pos, dim=-1)
            top_p, top_i = torch.topk(probs, k=10)
            row_cands = []
            for p_val, tid_val in zip(top_p.tolist(), top_i.tolist()):
                raw_tok = self.tokenizer.decode([int(tid_val)], skip_special_tokens=False)
                row_cands.append(
                    {
                        "id": int(tid_val),
                        "raw": raw_tok,
                        "display": _fmt_tok(raw_tok),
                        "prob": round(float(p_val), 4),
                        "logit": round(float(l_pos[int(tid_val)].item()), 2),
                    }
                )
            per_pos_top.append(row_cands)

        winner = per_pos_top[-1][0]
        next_prompt = prompt + winner["raw"]

        steps.append(
            {
                "step_idx": len(steps),
                "kind": "output",
                "badge": "OUTPUT",
                "short_name": "Final · Predict Next Word",
                "title": f"Convert Final Vector Into {cfg.vocab_size:,} Word Probabilities",
                "explanation": (
                    f"We compare the final word's {cfg.d_model}-number vector against all {cfg.vocab_size:,} pieces "
                    f"in our dictionary (dot product → Softmax probabilities). The highest-probability next piece is "
                    f"\"{winner['display']}\" ({winner['prob'] * 100:.1f}%). Click '+ Append Winner' to repeat the loop!"
                ),
                "input_shape": f"[1, {t_len}, {cfg.d_model}]",
                "output_shape": f"[1, {t_len}, {cfg.vocab_size}]",
                "formula": f"RMSNorm(h) · W_vocab[{cfg.d_model} × {cfg.vocab_size}]  →  Softmax  →  P(next token)",
                "output": {
                    "vocab_size": cfg.vocab_size,
                    "tokens": [to["display"] for to in token_objs],
                    "per_position_top10": per_pos_top,
                    "winner": winner,
                    "next_prompt": next_prompt,
                },
                "tensor": _tensor_preview(x_final, token_labels),
            }
        )

        return {
            "prompt": prompt,
            "mode": actual_mode,
            "mode_label": mode_label,
            "model_summary": model.param_summary(),
            "tokens": token_objs,
            "num_steps": len(steps),
            "steps": steps,
        }
