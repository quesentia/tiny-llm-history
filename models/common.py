"""Shared device, precision, KV-cache, RoPE, and accounting helpers for tiny-llm-history.

All model eras import these utilities so architectural files stay short,
self-contained, and directly comparable in presentation slides.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Portable Device & Precision Helpers (cuda -> mps -> cpu)
# ---------------------------------------------------------------------------
def get_device(preferred: str | None = None) -> torch.device:
    """Return the best available torch.device (cuda -> mps -> cpu)."""
    if preferred is not None and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def get_autocast_dtype(device: torch.device) -> torch.dtype:
    """Return a safe mixed-precision dtype for the given device."""
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        try:
            a = torch.ones((2, 2), device=device, dtype=torch.bfloat16)
            _ = float((a @ a)[0, 0].item())
            return torch.bfloat16
        except Exception:
            return torch.float32
    return torch.float32


def autocast_context(device: torch.device, dtype: torch.dtype | None = None):
    """Return a safe autocast context manager for cuda/mps/cpu."""
    if dtype is None:
        dtype = get_autocast_dtype(device)
    if dtype == torch.float32 or device.type == "cpu":
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def sync_device(device: torch.device) -> None:
    """Synchronize accelerator queues for accurate wall-clock benchmarking."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def reset_peak_memory(device: torch.device) -> None:
    """Reset accelerator peak memory stats where supported."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elif device.type == "mps":
        torch.mps.empty_cache()


def get_memory_mb(device: torch.device) -> float:
    """Return current/peak allocated memory in MiB (0.0 on CPU)."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / (1024 * 1024)
    return 0.0


# ---------------------------------------------------------------------------
# Unified Model Configuration (parameter-matched presets across all eras)
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """Shared hyperparameters for parameter-matched experiments across Eras 1-4.

    Small preset (~14.2M active non-embedding params across all 4 eras):
      - Era 1 MiniGPT2  : 8L, d=384, 6Q/6KV, 4x GELU (d_ff=1536)      -> 14.20M active
      - Era 2 MiniLlama : 8L, d=384, 6Q/2KV, SwiGLU (d_ff=1216)       -> 14.36M active
      - Era 3 MiniMoE   : 8L, d=384, 6Q/2KV, 1S+8R top-2 (d_exp=400)  -> 14.24M active (36.35M total non-emb)
    """

    vocab_size: int = 8192
    seq_len: int = 512
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    # Dense FFN widths (tuned to match active non-embedding params to Era 1)
    gpt2_d_ff: int = 1536
    llama_d_ff: int = 1216
    # Era 3 MoE hyperparameters (DeepSeek-V3 fine-grained style)
    n_shared_experts: int = 1
    n_routed_experts: int = 8
    moe_top_k: int = 2
    moe_d_expert: int = 400
    moe_bias_update_speed: float = 0.01
    use_load_balancing: bool = True
    # Era 4 MiniDeepSeekFlash hyperparameters (CED + CSA2 + SWA + Mini-Engram)
    flash_enc_top_k: int = 1
    flash_dec_top_k: int = 2
    flash_enc_d_expert: int = 352
    flash_dec_d_expert: int = 576
    swa_window: int = 128
    use_engram: bool = True
    engram_table_size: int = 16381  # prime table size for clean modular hashing
    engram_head_dim: int = 32       # 2 bigram + 2 trigram heads -> 128-dim memory vector
    # Shared norms / RoPE / regularization
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        return self.d_model // self.n_heads

    @classmethod
    def from_preset(cls, preset: str = "small", **overrides: Any) -> "ModelConfig":
        if preset == "small":
            cfg = cls()
        elif preset == "large":
            # ~34.7M active non-embedding params across all eras (for cloud L4/A100)
            cfg = cls(
                seq_len=1024,
                d_model=512,
                n_layers=11,
                n_heads=8,
                n_kv_heads=2,
                gpt2_d_ff=2048,
                llama_d_ff=1664,
                moe_d_expert=544,
                flash_enc_d_expert=464,
                flash_dec_d_expert=752,
                swa_window=256,
            )
        else:
            raise ValueError(f"Unknown preset={preset!r}; expected 'small' or 'large'")
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise ValueError(f"Unknown ModelConfig field: {k!r}")
            setattr(cfg, k, v)
        return cfg


# ---------------------------------------------------------------------------
# Core Building Blocks (RMSNorm, Real-Valued RoPE, GQA Causal Attention)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in Llama, DeepSeek-V3/V4)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def precompute_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    theta: float = 10_000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute real-valued cos/sin RoPE tables of shape (seq_len, head_dim // 2)."""
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary position embeddings to x of shape (B, H, T, D).

    Uses pure real arithmetic (no complex views) for full MPS/CUDA portability.
    """
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)  # (1, 1, T, D/2)
    sin = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads (B, H_kv, T, D) -> (B, H_kv * n_rep, T, D) for GQA."""
    if n_rep == 1:
        return x
    b, h_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)


def causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    past_len: int = 0,
    dropout_p: float = 0.0,
    window_size: int | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention with exact causal (+ optional sliding-window) masking.

    Args:
        q: (B, H, T_q, D)
        k: (B, H, T_k, D) containing the T_k most recent tokens ending at past_len + T_q - 1
        v: (B, H, T_k, D)
        past_len: total number of tokens preceding q
        window_size: if set, restrict attention to [q_pos - window_size + 1, q_pos]
    """
    t_q = q.size(2)
    t_k = k.size(2)
    if window_size is None:
        if past_len == 0 and t_q == t_k:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout_p)
        if t_q == 1:
            return F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=dropout_p)
        q_pos = torch.arange(past_len, past_len + t_q, device=q.device).unsqueeze(1)
        k_pos = torch.arange(t_k, device=q.device).unsqueeze(0)
        mask = k_pos <= q_pos
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p)

    # Sliding Window Attention (SWA)
    if t_q == 1 and t_k <= window_size:
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=dropout_p)
    k_start = past_len + t_q - t_k
    q_pos = torch.arange(past_len, past_len + t_q, device=q.device).unsqueeze(1)
    k_pos = torch.arange(k_start, past_len + t_q, device=q.device).unsqueeze(0)
    mask = (k_pos <= q_pos) & (k_pos > q_pos - window_size)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p)


# ---------------------------------------------------------------------------
# KV-Cache Container & Accounting
# ---------------------------------------------------------------------------
class KVCache:
    """Per-layer (K, V) cache supporting Full, SWA (bounded), and Reuse layers + Engram context."""

    def __init__(self, n_layers: int) -> None:
        self.n_layers = n_layers
        self.layers: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_layers
        self.total_seq_len: int = 0
        self.batch_size: int = 0
        self.engram_tail: torch.Tensor | None = None  # last 2 token IDs (B, 2) for causal n-grams

    @property
    def seq_len(self) -> int:
        if self.total_seq_len > 0:
            return self.total_seq_len
        for entry in self.layers:
            if entry is not None:
                return entry[0].size(2)
        return 0

    def layer_seq_len(self, layer_idx: int) -> int:
        entry = self.layers[layer_idx]
        return entry[0].size(2) if entry is not None else 0

    def get(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self.layers[layer_idx]
        assert entry is not None, f"KV cache layer {layer_idx} was not populated before reuse"
        return entry

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prev = self.layers[layer_idx]
        if prev is None:
            k_full, v_full = k, v
        else:
            k_full = torch.cat((prev[0], k), dim=2)
            v_full = torch.cat((prev[1], v), dim=2)
        self.layers[layer_idx] = (k_full, v_full)
        self.batch_size = k_full.size(0)
        return k_full, v_full

    def update_swa(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, window_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return full window-covering (K, V) for current chunk, while caching only last `window_size`."""
        prev = self.layers[layer_idx]
        if prev is None:
            k_attn, v_attn = k, v
        else:
            k_attn = torch.cat((prev[0], k), dim=2)
            v_attn = torch.cat((prev[1], v), dim=2)
        if k_attn.size(2) > window_size:
            k_store = k_attn[:, :, -window_size:, :].contiguous()
            v_store = v_attn[:, :, -window_size:, :].contiguous()
        else:
            k_store, v_store = k_attn, v_attn
        self.layers[layer_idx] = (k_store, v_store)
        self.batch_size = k_store.size(0)
        return k_attn, v_attn

    def advance(self, n_new_tokens: int) -> None:
        self.total_seq_len += n_new_tokens

    def measured_bytes(self) -> int:
        """Exact byte size of all stored KV tensors (counting unique storage only)."""
        seen: set[int] = set()
        total = 0
        for entry in self.layers:
            if entry is None:
                continue
            for tensor in entry:
                ptr = tensor.data_ptr()
                if ptr not in seen:
                    seen.add(ptr)
                    total += tensor.numel() * tensor.element_size()
        return total

    def measured_bytes_per_token(self) -> float:
        """Measured KV bytes per token per batch item across the full sequence seen so far."""
        t = self.seq_len
        b = self.batch_size
        if b == 0:
            for entry in self.layers:
                if entry is not None:
                    b = entry[0].size(0)
                    break
        if b == 0 or t == 0:
            return 0.0
        return self.measured_bytes() / (b * t)


# ---------------------------------------------------------------------------
# Parameter & KV-Cache Accounting + Shared Generation Loop
# ---------------------------------------------------------------------------
class BaseLanguageModel(nn.Module):
    """Common interface shared by all 4 eras for training, eval, accounting, and generation."""

    era_name: str = "base"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

    def embedding_param_count(self) -> int:
        raise NotImplementedError

    def active_non_emb_param_count(self) -> int:
        """Active non-embedding parameters used per decode token."""
        return self.total_non_emb_param_count()

    def total_non_emb_param_count(self) -> int:
        total = sum(p.numel() for p in self.parameters())
        return total - self.embedding_param_count()

    def kv_cache_bytes_per_token(self, bytes_per_elem: int = 2, seq_len: int | None = None) -> float:
        """Analytical KV-cache footprint per token at sequence length `seq_len` (default config.seq_len)."""
        raise NotImplementedError

    def update_moe_biases(self) -> None:
        """Hook for auxiliary-loss-free MoE load balancing (no-op for dense eras)."""

    def get_aux_metrics(self) -> dict[str, float]:
        """Optional architecture-specific diagnostics (e.g. MoE routing entropy / load CV)."""
        return {}

    def param_summary(self) -> dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embedding_param_count()
        total_non_emb = total - emb
        active_non_emb = self.active_non_emb_param_count()
        kv_bf16 = self.kv_cache_bytes_per_token(bytes_per_elem=2)
        return {
            "era": self.era_name,
            "total_params": total,
            "embedding_params": emb,
            "total_non_emb_params": total_non_emb,
            "active_non_emb_params": active_non_emb,
            "kv_bytes_per_token_bf16": round(kv_bf16, 1),
            "kv_bytes_per_token_fp4_est": round(kv_bf16 / 4.0, 1),
        }

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _apply_residual_scaling(self, residual_modules: list[nn.Linear]) -> None:
        """GPT-2 / Llama residual projection scaling: std = 0.02 / sqrt(2 * n_layers)."""
        scale_std = 0.02 / math.sqrt(2.0 * self.config.n_layers)
        for mod in residual_modules:
            nn.init.normal_(mod.weight, mean=0.0, std=scale_std)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive generation using the model's KV cache."""
        was_training = self.training
        self.eval()
        try:
            # Trim prompt if it exceeds max context length
            if idx.size(1) > self.config.seq_len:
                idx = idx[:, -self.config.seq_len :]

            logits, _, kv_cache = self(idx, use_cache=True)
            generated = idx

            for _ in range(max_new_tokens):
                if generated.size(1) >= self.config.seq_len:
                    break
                next_logits = logits[:, -1, :]
                if temperature <= 0.0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / temperature
                    if top_k is not None and 0 < top_k < scaled.size(-1):
                        v, _ = torch.topk(scaled, top_k)
                        scaled = scaled.masked_fill(scaled < v[:, [-1]], float("-inf"))
                    probs = F.softmax(scaled, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                generated = torch.cat((generated, next_token), dim=1)
                if eos_token_id is not None and bool((next_token == eos_token_id).all()):
                    break
                logits, _, kv_cache = self(next_token, kv_cache=kv_cache, use_cache=True)

            return generated
        finally:
            if was_training:
                self.train()
