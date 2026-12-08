"""Era 2 (2023-24): MiniLlama — Modern Dense Transformer.

Architectural upgrades over Era 1 (MiniGPT2):
  1. Learned absolute wpe  -> Rotary Position Embeddings (RoPE) on Q and K
  2. LayerNorm (w/ bias)   -> RMSNorm (no mean centering, no bias)
  3. Full MHA (6Q / 6KV)   -> Grouped-Query Attention (GQA: 6Q / 2KV -> 3x smaller KV cache)
  4. 4x GELU MLP (w/ bias) -> SwiGLU MLP (no bias, width tuned to match Era 1 active params)
"""

from __future__ import annotations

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


class LlamaAttention(nn.Module):
    """Grouped-Query Causal Self-Attention with RoPE (6 Q heads / 2 KV heads)."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        assert config.n_heads % config.n_kv_heads == 0
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = config.n_heads // config.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        past_len = 0
        if kv_cache is not None:
            past_len = kv_cache.layer_seq_len(self.layer_idx)
            k, v = kv_cache.update(self.layer_idx, k, v)

        k_exp = repeat_kv(k, self.n_rep)
        v_exp = repeat_kv(v, self.n_rep)
        out = causal_sdpa(
            q, k_exp, v_exp,
            past_len=past_len,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    """Gated Linear Unit with SiLU activation: down(silu(gate(x)) * up(x))."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class LlamaBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = LlamaAttention(config, layer_idx)
        self.norm2 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.mlp = SwiGLUMLP(config.d_model, config.llama_d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache)
        x = x + self.mlp(self.norm2(x))
        return x


class MiniLlama(BaseLanguageModel):
    """Era 2 dense model: Llama-3 style Transformer (~14.36M active non-emb params on small)."""

    era_name = "era2_llama"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([LlamaBlock(config, i) for i in range(config.n_layers)])
        self.norm_f = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        cos, sin = precompute_rope_cos_sin(config.seq_len, config.head_dim, theta=config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        self._apply_residual_scaling([blk.attn.o_proj for blk in self.blocks] + [blk.mlp.w_down for blk in self.blocks])

    def embedding_param_count(self) -> int:
        return self.tok_emb.weight.numel()

    def kv_cache_bytes_per_token(self, bytes_per_elem: int = 2, seq_len: int | None = None) -> float:
        # 2 (K and V) * n_layers * n_kv_heads * head_dim * bytes_per_elem
        return float(2 * self.config.n_layers * self.config.n_kv_heads * self.config.head_dim * bytes_per_elem)

    def _get_rope(self, past_len: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        end = past_len + seq_len
        if end > self.rope_cos.size(0):
            # Support dynamic length extrapolation cleanly during long-context KV benchmarks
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
        _, t = idx.shape
        if use_cache and kv_cache is None:
            kv_cache = KVCache(self.config.n_layers)

        past_len = kv_cache.seq_len if kv_cache is not None else 0
        cos, sin = self._get_rope(past_len, t, idx.device)

        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x, cos, sin, kv_cache=kv_cache)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, kv_cache if use_cache else None
