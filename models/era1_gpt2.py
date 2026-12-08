"""Era 1 (2019): MiniGPT2 — Classic Pre-Norm Autoregressive Transformer.

Key architectural characteristics:
  - Learned token embeddings (wte) + learned absolute positional embeddings (wpe)
  - Pre-norm LayerNorm (weight + bias)
  - Full Multi-Head Attention (MHA: n_kv_heads == n_heads, with bias)
  - 4x GELU feed-forward MLP (with bias)
  - Weight-tied output projection (lm_head shares wte.weight)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common import BaseLanguageModel, KVCache, ModelConfig, causal_sdpa


class GPT2Attention(nn.Module):
    """Full Multi-Head Causal Self-Attention (6 Q heads / 6 KV heads)."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.c_attn = nn.Linear(config.d_model, 3 * config.d_model, bias=True)
        self.c_proj = nn.Linear(config.d_model, config.d_model, bias=True)

    def forward(self, x: torch.Tensor, kv_cache: KVCache | None = None) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.c_attn(x).split(c, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        past_len = 0
        if kv_cache is not None:
            past_len = kv_cache.layer_seq_len(self.layer_idx)
            k, v = kv_cache.update(self.layer_idx, k, v)

        out = causal_sdpa(
            q, k, v,
            past_len=past_len,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.c_proj(out)


class GPT2MLP(nn.Module):
    """Classic 4x expansion GELU feed-forward network."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.d_model, config.gpt2_d_ff, bias=True)
        self.c_proj = nn.Linear(config.gpt2_d_ff, config.d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class GPT2Block(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model, eps=config.norm_eps)
        self.attn = GPT2Attention(config, layer_idx)
        self.ln_2 = nn.LayerNorm(config.d_model, eps=config.norm_eps)
        self.mlp = GPT2MLP(config)

    def forward(self, x: torch.Tensor, kv_cache: KVCache | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), kv_cache=kv_cache)
        x = x + self.mlp(self.ln_2(x))
        return x


class MiniGPT2(BaseLanguageModel):
    """Era 1 baseline: GPT-2 style Transformer (~14.20M active non-emb params on small)."""

    era_name = "era1_gpt2"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        self.wpe = nn.Embedding(config.seq_len, config.d_model)
        self.blocks = nn.ModuleList([GPT2Block(config, i) for i in range(config.n_layers)])
        self.ln_f = nn.LayerNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight  # weight tying

        self.apply(self._init_weights)
        self._apply_residual_scaling([blk.attn.c_proj for blk in self.blocks] + [blk.mlp.c_proj for blk in self.blocks])

    def embedding_param_count(self) -> int:
        # lm_head shares wte.weight, so only count wte + wpe
        return self.wte.weight.numel() + self.wpe.weight.numel()

    def kv_cache_bytes_per_token(self, bytes_per_elem: int = 2, seq_len: int | None = None) -> float:
        # 2 (K and V) * n_layers * n_heads * head_dim * bytes_per_elem
        return float(2 * self.config.n_layers * self.config.n_heads * self.config.head_dim * bytes_per_elem)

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
        assert past_len + t <= self.config.seq_len, (
            f"Sequence length {past_len + t} exceeds learned wpe limit {self.config.seq_len}"
        )

        pos = torch.arange(past_len, past_len + t, device=idx.device)
        x = self.wte(idx) + self.wpe(pos).unsqueeze(0)

        for block in self.blocks:
            x = block(x, kv_cache=kv_cache)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, kv_cache if use_cache else None
