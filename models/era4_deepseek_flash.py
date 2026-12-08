"""Era 4 (2026): MiniDeepSeekFlash — DeepSeek-V4.1-Flash Inspired Architecture.

Built directly for the post-R1 / agentic inference regime (long repeated prefills,
KV-cache bottlenecks, and static factual recall):
  1. Causal Encoder-Decoder (CED) Split:
       - First half of layers = lighter Causal Encoder (1 shared + top-1 routed,
         narrower experts) -> ~2x cheaper per layer during prefill.
       - Second half of layers = heavier Causal Decoder (1 shared + top-2 routed,
         wider experts) -> concentrates compute on reasoning & token generation.
  2. CSA2 Cross-Layer KV Reuse + Bounded Sliding Window Attention (SWA):
       - Layer modes: Full (global anchor), SWA (O(W) bounded local window),
         and Reuse (fresh Q attending to an earlier anchor layer's K, V -> 0 KV bytes!).
       - Cuts KV-cache footprint by 8.7x at seq=512 (and ~11.7x at seq=8192) vs. GPT-2.
  3. Fine-Grained MoE with Auxiliary-Loss-Free Load Balancing (DeepSeek-V3/V4).
  4. Mini-Engram Conditional Memory:
       - O(1) hashed causal bigram & trigram lookup tables gated into selected
         layers via a context-dependent sigmoid gate — zero extra dense FFN FLOPs,
         accelerating factual/pattern recall (togglable via config.use_engram).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common import (
    BaseLanguageModel,
    KVCache,
    ModelConfig,
    RMSNorm,
    apply_rope,
    causal_sdpa,
    precompute_rope_cos_sin,
    repeat_kv,
)
from models.era3_moe import DeepSeekMoEFFN


@dataclass(frozen=True)
class FlashLayerSpec:
    layer_idx: int
    stage: str              # "encoder" or "decoder"
    attn_mode: str          # "full", "swa", or "reuse"
    reuse_source: int | None
    has_engram: bool


def build_flash_layer_schedule(n_layers: int, use_engram: bool = True) -> list[FlashLayerSpec]:
    """Build the CED + CSA2 + SWA + Engram layer schedule for any n_layers >= 2.

    For n_layers=8 (small preset):
      Encoder (light): L0=Full, L1=SWA+Engram, L2=Reuse(0), L3=SWA
      Decoder (heavy): L4=Full, L5=Reuse(4)+Engram, L6=SWA, L7=Reuse(4)
    """
    assert n_layers >= 2, "MiniDeepSeekFlash requires at least 2 layers for CED split"
    n_enc = n_layers // 2
    enc_engram = min(1, n_enc - 1)
    dec_engram = min(n_enc + 1, n_layers - 1)
    engram_layers = {enc_engram, dec_engram} if use_engram else set()

    schedule: list[FlashLayerSpec] = []
    for i in range(n_layers):
        if i < n_enc:
            stage = "encoder"
            if i == 0:
                mode, src = "full", None
            elif i % 2 == 1:
                mode, src = "swa", None
            else:
                mode, src = "reuse", 0
        else:
            stage = "decoder"
            rel = i - n_enc
            if rel == 0:
                mode, src = "full", None
            elif rel % 2 == 1:
                mode, src = "reuse", n_enc
            else:
                mode, src = "swa", None

        schedule.append(
            FlashLayerSpec(
                layer_idx=i,
                stage=stage,
                attn_mode=mode,
                reuse_source=src,
                has_engram=(i in engram_layers),
            )
        )
    return schedule


class CSA2Attention(nn.Module):
    """Cross-layer KV-reusing GQA with Full, SWA (bounded), and Reuse modes."""

    def __init__(self, config: ModelConfig, spec: FlashLayerSpec) -> None:
        super().__init__()
        assert config.n_heads % config.n_kv_heads == 0
        self.layer_idx = spec.layer_idx
        self.attn_mode = spec.attn_mode
        self.reuse_source = spec.reuse_source
        self.window_size = config.swa_window if spec.attn_mode == "swa" else None

        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = config.n_heads // config.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        if self.attn_mode != "reuse":
            self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        else:
            self.k_proj = None
            self.v_proj = None
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_len: int,
        shared_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)

        if self.attn_mode == "reuse":
            assert self.reuse_source is not None
            if kv_cache is not None:
                k, v = kv_cache.get(self.reuse_source)
            else:
                k, v = shared_kv[self.reuse_source]
        else:
            assert self.k_proj is not None and self.v_proj is not None
            k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            k = apply_rope(k, cos, sin)

            if kv_cache is not None:
                if self.attn_mode == "swa":
                    assert self.window_size is not None
                    k, v = kv_cache.update_swa(self.layer_idx, k, v, self.window_size)
                else:
                    k, v = kv_cache.update(self.layer_idx, k, v)
            elif self.attn_mode == "full":
                shared_kv[self.layer_idx] = (k, v)

        k_exp = repeat_kv(k, self.n_rep)
        v_exp = repeat_kv(v, self.n_rep)
        out = causal_sdpa(
            q,
            k_exp,
            v_exp,
            past_len=past_len,
            dropout_p=self.dropout if self.training else 0.0,
            window_size=self.window_size,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.o_proj(out)


class MiniEngramMemory(nn.Module):
    """Sparse O(1) causal n-gram conditional memory with context-aware sigmoid gating.

    Hashes strictly causal bigrams (x_{t-1}, x_t) and trigrams (x_{t-2}, x_{t-1}, x_t)
    into 4 prime-sized embedding tables (2 bigram + 2 trigram heads) and gates the
    retrieved static memory against the contextual hidden state h_t.
    """

    # Coprime odd multipliers for deterministic multi-head n-gram hashing
    _BI_PRIMES: tuple[tuple[int, int], ...] = ((1315423911, 2654435761), (2246822519, 3266489917))
    _TRI_PRIMES: tuple[tuple[int, int, int], ...] = (
        (668265263, 2147483647, 374761393),
        (1640531527, 2654435769, 1013904223),
    )

    def __init__(
        self,
        d_model: int,
        table_size: int = 16381,
        head_dim: int = 32,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.table_size = table_size
        self.head_dim = head_dim
        self.mem_dim = 4 * head_dim  # 2 bigram + 2 trigram heads

        self.tables = nn.ModuleList([nn.Embedding(table_size, head_dim) for _ in range(4)])
        self.q_norm = RMSNorm(d_model, eps=norm_eps)
        self.k_norm = RMSNorm(d_model, eps=norm_eps)
        self.k_proj = nn.Linear(self.mem_dim, d_model, bias=False)
        self.v_proj = nn.Linear(self.mem_dim, d_model, bias=False)
        self._last_gate_mean: float = 0.5

    def table_param_count(self) -> int:
        return sum(t.weight.numel() for t in self.tables)

    def forward(self, h: torch.Tensor, padded_idx: torch.Tensor) -> torch.Tensor:
        """Retrieve and context-gate n-gram memory.

        Args:
            h: contextual hidden states (B, T, D)
            padded_idx: token IDs prefixed with 2 causal history tokens (B, T + 2)
        """
        t2 = padded_idx[:, :-2]
        t1 = padded_idx[:, 1:-1]
        t0 = padded_idx[:, 2:]

        h_bi0 = (t1 * self._BI_PRIMES[0][0] + t0 * self._BI_PRIMES[0][1]) % self.table_size
        h_bi1 = (t1 * self._BI_PRIMES[1][0] + t0 * self._BI_PRIMES[1][1]) % self.table_size
        h_tri0 = (
            t2 * self._TRI_PRIMES[0][0] + t1 * self._TRI_PRIMES[0][1] + t0 * self._TRI_PRIMES[0][2]
        ) % self.table_size
        h_tri1 = (
            t2 * self._TRI_PRIMES[1][0] + t1 * self._TRI_PRIMES[1][1] + t0 * self._TRI_PRIMES[1][2]
        ) % self.table_size

        mem = torch.cat(
            (
                self.tables[0](h_bi0),
                self.tables[1](h_bi1),
                self.tables[2](h_tri0),
                self.tables[3](h_tri1),
            ),
            dim=-1,
        )  # (B, T, mem_dim)

        q = self.q_norm(h)
        k = self.k_norm(self.k_proj(mem))
        gate = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model))
        v = self.v_proj(mem)

        with torch.no_grad():
            self._last_gate_mean = float(gate.float().mean().item())

        return gate.to(v.dtype) * v


class FlashBlock(nn.Module):
    """Single CED block: CSA2 Attention + optional Mini-Engram + stage-sized DeepSeek MoE."""

    def __init__(self, config: ModelConfig, spec: FlashLayerSpec) -> None:
        super().__init__()
        self.spec = spec
        self.norm1 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CSA2Attention(config, spec)
        self.engram = (
            MiniEngramMemory(
                d_model=config.d_model,
                table_size=config.engram_table_size,
                head_dim=config.engram_head_dim,
                norm_eps=config.norm_eps,
            )
            if spec.has_engram
            else None
        )
        self.norm2 = RMSNorm(config.d_model, eps=config.norm_eps)
        is_enc = spec.stage == "encoder"
        self.moe = DeepSeekMoEFFN(
            d_model=config.d_model,
            d_expert=config.flash_enc_d_expert if is_enc else config.flash_dec_d_expert,
            n_shared=config.n_shared_experts,
            n_routed=config.n_routed_experts,
            top_k=config.flash_enc_top_k if is_enc else config.flash_dec_top_k,
            bias_update_speed=config.moe_bias_update_speed,
            use_load_balancing=config.use_load_balancing,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_len: int,
        padded_idx: torch.Tensor,
        shared_kv: dict[int, tuple[torch.Tensor, torch.Tensor]],
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, past_len=past_len, shared_kv=shared_kv, kv_cache=kv_cache)
        if self.engram is not None:
            x = x + self.engram(x, padded_idx)
        x = x + self.moe(self.norm2(x))
        return x


class MiniDeepSeekFlash(BaseLanguageModel):
    """Era 4 model: CED + CSA2 KV Reuse + SWA + MoE + Mini-Engram (~14.29M active non-emb)."""

    era_name = "era4_deepseek_flash"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.schedule = build_flash_layer_schedule(config.n_layers, use_engram=config.use_engram)
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([FlashBlock(config, spec) for spec in self.schedule])
        self.norm_f = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        cos, sin = precompute_rope_cos_sin(config.seq_len, config.head_dim, theta=config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        residual_projs: list[nn.Linear] = []
        for blk in self.blocks:
            residual_projs.append(blk.attn.o_proj)
            if blk.engram is not None:
                residual_projs.append(blk.engram.v_proj)
            for exp in blk.moe.shared_experts:
                residual_projs.append(exp.w_down)
            for exp in blk.moe.routed_experts:
                residual_projs.append(exp.w_down)
        self._apply_residual_scaling(residual_projs)

    def engram_table_param_count(self) -> int:
        return sum(blk.engram.table_param_count() for blk in self.blocks if blk.engram is not None)

    def embedding_param_count(self) -> int:
        # Both token embeddings and Engram n-gram tables are O(1) sparse lookup tables,
        # not dense matmul FLOPs (engram_table_params is reported separately in param_summary).
        return self.tok_emb.weight.numel() + self.engram_table_param_count()

    def active_non_emb_param_count(self) -> int:
        inactive = sum(blk.moe.inactive_param_count() for blk in self.blocks)
        return self.total_non_emb_param_count() - inactive

    def ced_stage_active_params(self) -> dict[str, int]:
        """Return active non-embedding params per stage (demonstrates ~2x CED asymmetry)."""
        enc_active = 0
        dec_active = 0
        for blk in self.blocks:
            blk_total = sum(p.numel() for p in blk.parameters())
            if blk.engram is not None:
                blk_total -= blk.engram.table_param_count()
            blk_active = blk_total - blk.moe.inactive_param_count()
            if blk.spec.stage == "encoder":
                enc_active += blk_active
            else:
                dec_active += blk_active
        return {"encoder_active_params": enc_active, "decoder_active_params": dec_active}

    def kv_cache_bytes_per_token(self, bytes_per_elem: int = 2, seq_len: int | None = None) -> float:
        """Exact analytical KV-cache bytes/token at sequence length `seq_len`.

        - Full layers : 1.0x per-layer KV footprint
        - SWA layers  : min(seq_len, W) / seq_len per-layer KV footprint (amortizes to 0!)
        - Reuse layers: 0.0 (share anchor layer's cached K, V)
        """
        t = seq_len if seq_len is not None else self.config.seq_len
        per_layer = 2 * self.config.n_kv_heads * self.config.head_dim * bytes_per_elem
        n_full = sum(1 for s in self.schedule if s.attn_mode == "full")
        n_swa = sum(1 for s in self.schedule if s.attn_mode == "swa")
        swa_frac = min(t, self.config.swa_window) / max(t, 1)
        return float(n_full * per_layer + n_swa * swa_frac * per_layer)

    def param_summary(self) -> dict[str, Any]:
        summary = super().param_summary()
        ced = self.ced_stage_active_params()
        summary["engram_table_params"] = self.engram_table_param_count()
        summary["encoder_active_params"] = ced["encoder_active_params"]
        summary["decoder_active_params"] = ced["decoder_active_params"]
        summary["kv_bytes_per_token_bf16_asymp"] = int(
            sum(1 for s in self.schedule if s.attn_mode == "full")
            * 2
            * self.config.n_kv_heads
            * self.config.head_dim
            * 2
        )
        summary["layer_modes"] = [f"{s.stage[:3]}:{s.attn_mode}" + ("+eng" if s.has_engram else "") for s in self.schedule]
        return summary

    def update_moe_biases(self) -> None:
        for blk in self.blocks:
            blk.moe.update_bias()

    def get_aux_metrics(self) -> dict[str, float]:
        entropies = [blk.moe._last_entropy for blk in self.blocks]
        loads = torch.stack([blk.moe.last_load_frac for blk in self.blocks])
        max_entropy = math.log(self.config.n_routed_experts)
        mean_load = 1.0 / self.config.n_routed_experts
        cv = float((loads.std(dim=-1) / mean_load).mean().item())
        metrics = {
            "moe_entropy_norm": round(sum(entropies) / (len(entropies) * max_entropy), 4),
            "moe_load_cv": round(cv, 4),
            "moe_load_min": round(float(loads.min().item()), 4),
            "moe_load_max": round(float(loads.max().item()), 4),
        }
        engram_gates = [blk.engram._last_gate_mean for blk in self.blocks if blk.engram is not None]
        if engram_gates:
            metrics["engram_gate_mean"] = round(sum(engram_gates) / len(engram_gates), 4)
        return metrics

    def _get_rope(self, past_len: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        end = past_len + seq_len
        if end > self.rope_cos.size(0):
            cos, sin = precompute_rope_cos_sin(end, self.config.head_dim, theta=self.config.rope_theta, device=device)
            return cos[past_len:end], sin[past_len:end]
        return self.rope_cos[past_len:end], self.rope_sin[past_len:end]

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, KVCache | None]:
        b, t = idx.shape
        if use_cache and kv_cache is None:
            kv_cache = KVCache(self.config.n_layers)

        past_len = kv_cache.seq_len if kv_cache is not None else 0
        cos, sin = self._get_rope(past_len, t, idx.device)

        # Prefix 2 causal history tokens for Engram n-gram hashing (zeros at start of sequence)
        if kv_cache is not None and kv_cache.engram_tail is not None:
            prefix = kv_cache.engram_tail
        else:
            prefix = torch.zeros((b, 2), dtype=idx.dtype, device=idx.device)
        padded_idx = torch.cat((prefix, idx), dim=1)  # (B, T + 2)

        x = self.tok_emb(idx)
        shared_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for block in self.blocks:
            x = block(
                x,
                cos,
                sin,
                past_len=past_len,
                padded_idx=padded_idx,
                shared_kv=shared_kv,
                kv_cache=kv_cache,
            )

        if kv_cache is not None:
            kv_cache.advance(t)
            kv_cache.engram_tail = padded_idx[:, -2:].detach()

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, kv_cache if use_cache else None
