"""Era 3 (2024-25): MiniMoE — DeepSeek-V3 Style Fine-Grained Mixture-of-Experts.

Architectural upgrades over Era 2 (MiniLlama):
  - Keeps RMSNorm + RoPE + GQA (6Q / 2KV) identical so the diff is purely FFN!
  - Replaces dense SwiGLU MLP with Fine-Grained MoE:
      * 1 always-active shared expert (captures common syntax/knowledge)
      * 8 routed experts with top-2 routing per token (3 active experts total)
      * Auxiliary-loss-free load balancing (DeepSeek-V3): non-grad expert bias
        shifts routing selection without distorting the language-modeling loss
  - Matches Era 1 & Era 2 on active non-embedding parameters (~14.24M), while
    providing ~2.55x total non-embedding parameter capacity (~36.35M).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common import (
    BaseLanguageModel,
    KVCache,
    ModelConfig,
    RMSNorm,
    precompute_rope_cos_sin,
)
from models.era2_llama import LlamaAttention, SwiGLUMLP


class DeepSeekMoEFFN(nn.Module):
    """Fine-grained MoE with shared expert(s) + auxiliary-loss-free bias load balancing."""

    def __init__(
        self,
        d_model: int,
        d_expert: int,
        n_shared: int = 1,
        n_routed: int = 8,
        top_k: int = 2,
        bias_update_speed: float = 0.001,
        use_load_balancing: bool = True,
    ) -> None:
        super().__init__()
        assert 1 <= top_k <= n_routed
        self.d_model = d_model
        self.d_expert = d_expert
        self.n_shared = n_shared
        self.n_routed = n_routed
        self.top_k = top_k
        self.bias_update_speed = bias_update_speed
        self.use_load_balancing = use_load_balancing

        self.shared_experts = nn.ModuleList([SwiGLUMLP(d_model, d_expert) for _ in range(n_shared)])
        self.routed_experts = nn.ModuleList([SwiGLUMLP(d_model, d_expert) for _ in range(n_routed)])
        self.router = nn.Linear(d_model, n_routed, bias=False)

        # Auxiliary-loss-free load balancing state (non-gradient buffers)
        self.register_buffer("expert_bias", torch.zeros(n_routed, dtype=torch.float32))
        self.register_buffer("_accum_counts", torch.zeros(n_routed, dtype=torch.float32), persistent=False)
        self.register_buffer("last_load_frac", torch.full((n_routed,), 1.0 / n_routed, dtype=torch.float32), persistent=False)
        self._last_entropy: float = math.log(n_routed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat_x = x.reshape(-1, self.d_model)  # (N, D)
        n_tokens = flat_x.size(0)

        # DeepSeek-V3 sigmoid affinity routing + additive bias for selection only
        router_logits = self.router(flat_x).float()
        scores = torch.sigmoid(router_logits)  # (N, E)
        selection_scores = scores + self.expert_bias if self.use_load_balancing else scores

        topk_idx = torch.topk(selection_scores, k=self.top_k, dim=-1).indices  # (N, K)
        topk_scores = scores.gather(-1, topk_idx)
        topk_weights = (topk_scores / (topk_scores.sum(dim=-1, keepdim=True) + 1e-9)).to(x.dtype)

        # Dispatch tokens to selected routed experts via single argsort + bincount
        # (avoids per-expert torch.where GPU->CPU syncs on Apple Silicon MPS)
        flat_experts = topk_idx.reshape(-1)  # (N * K,)
        flat_weights = topk_weights.reshape(-1, 1)  # (N * K, 1)
        order = torch.argsort(flat_experts)
        sorted_tok_ids = order // self.top_k
        sorted_x = flat_x[sorted_tok_ids]
        sorted_w = flat_weights[order]

        counts = torch.bincount(flat_experts, minlength=self.n_routed)
        counts_list = counts.tolist()

        out_chunks: list[torch.Tensor] = []
        offset = 0
        for e_idx, n_assigned in enumerate(counts_list):
            if n_assigned == 0:
                continue
            chunk_x = sorted_x[offset : offset + n_assigned]
            chunk_w = sorted_w[offset : offset + n_assigned]
            out_chunks.append(self.routed_experts[e_idx](chunk_x) * chunk_w)
            offset += n_assigned

        routed_out = torch.zeros_like(flat_x)
        if out_chunks:
            sorted_out = torch.cat(out_chunks, dim=0).to(routed_out.dtype)
            routed_out.index_add_(0, sorted_tok_ids, sorted_out)
        counts = counts.to(dtype=torch.float32)

        # Shared expert(s) always run on all tokens
        if self.n_shared > 0:
            shared_out = self.shared_experts[0](flat_x)
            for exp in self.shared_experts[1:]:
                shared_out = shared_out + exp(flat_x)
            combined = shared_out + routed_out
        else:
            combined = routed_out

        # Track routing statistics (no gradients)
        with torch.no_grad():
            total_assignments = max(float(n_tokens * self.top_k), 1.0)
            load_frac = counts / total_assignments
            self.last_load_frac.copy_(load_frac)
            if self.training:
                self._accum_counts.add_(counts)
            probs = load_frac.clamp_min(1e-12)
            self._last_entropy = float(-(probs * probs.log()).sum().item())

        return combined.view_as(x)

    @torch.no_grad()
    def update_bias(self) -> None:
        """Update non-grad expert bias after an optimizer step (DeepSeek-V3 rule)."""
        total = float(self._accum_counts.sum().item())
        if total <= 0.0:
            return
        load_frac = self._accum_counts / total
        self.last_load_frac.copy_(load_frac)
        self._accum_counts.zero_()

        if not self.use_load_balancing:
            return

        target = 1.0 / self.n_routed
        # Push up underloaded experts, push down overloaded experts
        delta = torch.sign(target - load_frac) * self.bias_update_speed
        self.expert_bias.add_(delta)
        # Keep bias zero-centered so sigmoid selection stays well-conditioned
        self.expert_bias.sub_(self.expert_bias.mean())

    def inactive_param_count(self) -> int:
        n_inactive = self.n_routed - self.top_k
        per_expert = sum(p.numel() for p in self.routed_experts[0].parameters())
        return n_inactive * per_expert


class MoEBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = LlamaAttention(config, layer_idx)
        self.norm2 = RMSNorm(config.d_model, eps=config.norm_eps)
        self.moe = DeepSeekMoEFFN(
            d_model=config.d_model,
            d_expert=config.moe_d_expert,
            n_shared=config.n_shared_experts,
            n_routed=config.n_routed_experts,
            top_k=config.moe_top_k,
            bias_update_speed=config.moe_bias_update_speed,
            use_load_balancing=config.use_load_balancing,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache)
        x = x + self.moe(self.norm2(x))
        return x


class MiniMoE(BaseLanguageModel):
    """Era 3 sparse model: DeepSeek-V3 style MoE (~14.24M active / ~36.35M total non-emb)."""

    era_name = "era3_moe"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([MoEBlock(config, i) for i in range(config.n_layers)])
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
            for exp in blk.moe.shared_experts:
                residual_projs.append(exp.w_down)
            for exp in blk.moe.routed_experts:
                residual_projs.append(exp.w_down)
        self._apply_residual_scaling(residual_projs)

    def embedding_param_count(self) -> int:
        return self.tok_emb.weight.numel()

    def active_non_emb_param_count(self) -> int:
        inactive = sum(blk.moe.inactive_param_count() for blk in self.blocks)
        return self.total_non_emb_param_count() - inactive

    def kv_cache_bytes_per_token(self, bytes_per_elem: int = 2, seq_len: int | None = None) -> float:
        # Same GQA KV cache as Era 2 (2 * n_layers * n_kv_heads * head_dim * bytes_per_elem)
        return float(2 * self.config.n_layers * self.config.n_kv_heads * self.config.head_dim * bytes_per_elem)

    def update_moe_biases(self) -> None:
        for blk in self.blocks:
            blk.moe.update_bias()

    def get_aux_metrics(self) -> dict[str, float]:
        entropies = [blk.moe._last_entropy for blk in self.blocks]
        loads = torch.stack([blk.moe.last_load_frac for blk in self.blocks])  # (L, E)
        max_entropy = math.log(self.config.n_routed_experts)
        mean_load = 1.0 / self.config.n_routed_experts
        cv = float((loads.std(dim=-1) / mean_load).mean().item())
        max_load = float(loads.max().item())
        min_load = float(loads.min().item())
        return {
            "moe_entropy_norm": round(sum(entropies) / (len(entropies) * max_entropy), 4),
            "moe_load_cv": round(cv, 4),
            "moe_load_min": round(min_load, 4),
            "moe_load_max": round(max_load, 4),
        }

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
