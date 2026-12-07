"""Verification suite for all model eras (AGENTS.md Rule 6).

Checks:
  1. Active non-embedding parameter parity across eras (small & large presets)
  2. Output shapes & analytical vs. measured KV-cache bytes/token
  3. Causal-mask leakage (both plain forward and prefill with use_cache=True)
  4. KV-cache equivalence (full forward vs. prefill + 1-tok decode + chunk decode)
  5. MoE auxiliary-loss-free bias update mechanics
  6. Short finite-loss overfit test on every registered model

Run with:
    uv run python tests/test_models.py
"""

from __future__ import annotations

import torch

from models import MODEL_REGISTRY, build_model
from models.common import ModelConfig, get_device


def make_tiny_config(**overrides) -> ModelConfig:
    """Fast miniature config for thorough unit tests."""
    cfg = ModelConfig(
        vocab_size=256,
        seq_len=64,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        gpt2_d_ff=256,
        llama_d_ff=192,
        n_shared_experts=1,
        n_routed_experts=4,
        moe_top_k=2,
        moe_d_expert=64,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_parameter_parity() -> None:
    print("\n[1] Parameter Parity & KV-Cache Footprint Check")
    for preset in ("small", "large"):
        cfg = ModelConfig.from_preset(preset)
        summaries = {}
        for name in MODEL_REGISTRY:
            model = build_model(name, cfg)
            summaries[name] = model.param_summary()

        ref_active = summaries["gpt2"]["active_non_emb_params"]
        print(f"  Preset: {preset}")
        for name, s in summaries.items():
            rel_diff = (s["active_non_emb_params"] - ref_active) / ref_active * 100.0
            print(
                f"    {name:<15} | active={s['active_non_emb_params'] / 1e6:>6.2f}M ({rel_diff:+5.2f}%) | "
                f"total_non_emb={s['total_non_emb_params'] / 1e6:>6.2f}M | "
                f"kv_bf16={s['kv_bytes_per_token_bf16']:>6,} B/tok"
            )
            assert abs(rel_diff) <= 2.0, (
                f"Preset {preset} model {name} active params diverge by {rel_diff:+.2f}% (>2%)"
            )

        # Verify Era 2 & Era 3 GQA achieves exact n_heads/n_kv_heads KV savings vs Era 1
        expected_ratio = cfg.n_heads // cfg.n_kv_heads
        assert summaries["gpt2"]["kv_bytes_per_token_bf16"] == expected_ratio * summaries["llama"]["kv_bytes_per_token_bf16"]
        assert summaries["llama"]["kv_bytes_per_token_bf16"] == summaries["moe"]["kv_bytes_per_token_bf16"]


def test_shapes_and_causal_leakage() -> None:
    print("\n[2] Shape & Causal-Mask Leakage Tests")
    torch.manual_seed(0)
    cfg = make_tiny_config()
    b, t = 2, 16
    x1 = torch.randint(0, cfg.vocab_size, (b, t))
    x2 = x1.clone()
    cutoff = 8
    # Perturb every token strictly after `cutoff`
    x2[:, cutoff + 1 :] = (x2[:, cutoff + 1 :] + 17) % cfg.vocab_size

    for name in MODEL_REGISTRY:
        torch.manual_seed(42)
        model = build_model(name, cfg).eval()
        with torch.no_grad():
            logits1, loss1, _ = model(x1, targets=x1)
            logits2, _, _ = model(x2)
            assert logits1.shape == (b, t, cfg.vocab_size), f"{name}: bad logits shape {logits1.shape}"
            assert loss1 is not None and torch.isfinite(loss1), f"{name}: non-finite loss"

            max_diff = (logits1[:, : cutoff + 1] - logits2[:, : cutoff + 1]).abs().max().item()
            assert max_diff < 1e-5, f"{name}: causal leakage without cache! max_diff={max_diff}"

            # Also verify causal masking during prefill with use_cache=True
            c_logits1, _, _ = model(x1, use_cache=True)
            c_logits2, _, _ = model(x2, use_cache=True)
            c_diff = (c_logits1[:, : cutoff + 1] - c_logits2[:, : cutoff + 1]).abs().max().item()
            assert c_diff < 1e-5, f"{name}: causal leakage WITH use_cache=True! max_diff={c_diff}"
        print(f"    {name:<15} | shapes OK | no-cache diff={max_diff:.2e} | prefill-cache diff={c_diff:.2e}")


def test_kv_cache_equivalence() -> None:
    print("\n[3] KV-Cache Equivalence & Measured Byte Accounting Tests")
    torch.manual_seed(123)
    cfg = make_tiny_config()
    b, t = 2, 18
    x = torch.randint(0, cfg.vocab_size, (b, t))

    for name in MODEL_REGISTRY:
        torch.manual_seed(7)
        model = build_model(name, cfg).eval()
        with torch.no_grad():
            full_logits, _, _ = model(x, use_cache=False)

            # Prefill first 10 tokens, decode 4 tokens one-by-one, then 4 tokens as a chunk
            prefill_logits, _, cache = model(x[:, :10], use_cache=True)
            assert cache is not None
            pieces = [prefill_logits]
            for pos in range(10, 14):
                step_logits, _, cache = model(x[:, pos : pos + 1], kv_cache=cache, use_cache=True)
                pieces.append(step_logits)
            chunk_logits, _, cache = model(x[:, 14:], kv_cache=cache, use_cache=True)
            pieces.append(chunk_logits)

            cached_logits = torch.cat(pieces, dim=1)
            max_diff = (full_logits - cached_logits).abs().max().item()
            assert max_diff < 1e-4, f"{name}: KV cache mismatch! max_diff={max_diff}"

            # Measured float32 bytes/token must match analytical formula (bytes_per_elem=4)
            measured = cache.measured_bytes_per_token()
            analytical = float(model.kv_cache_bytes_per_token(bytes_per_elem=4))
            assert abs(measured - analytical) < 1e-6, (
                f"{name}: KV byte accounting mismatch: measured={measured}, analytical={analytical}"
            )
        print(
            f"    {name:<15} | prefill+decode+chunk diff={max_diff:.2e} | "
            f"kv_fp32={measured:.0f} B/tok (exact match)"
        )


def test_moe_load_balancing() -> None:
    print("\n[4] MoE Auxiliary-Loss-Free Load Balancing Check")
    torch.manual_seed(0)
    cfg = make_tiny_config(moe_bias_update_speed=0.05)
    model = build_model("moe", cfg).train()
    x = torch.randint(0, cfg.vocab_size, (4, 32))

    # Skew router weights heavily toward expert 0 so load is imbalanced initially
    with torch.no_grad():
        for blk in model.blocks:
            blk.moe.router.weight[0].mul_(5.0)

    model(x)
    initial_bias = model.blocks[0].moe.expert_bias.clone()
    model.update_moe_biases()
    updated_bias = model.blocks[0].moe.expert_bias.clone()

    assert not torch.allclose(initial_bias, updated_bias), "expert_bias did not update!"
    assert abs(float(updated_bias.mean().item())) < 1e-6, "expert_bias should stay zero-centered!"
    assert updated_bias[0].item() < 0.0, "Overloaded expert 0 should receive a negative bias shift!"
    aux = model.get_aux_metrics()
    assert 0.0 <= aux["moe_entropy_norm"] <= 1.0 + 1e-6
    print(f"    moe bias shift OK | expert0_bias={updated_bias[0].item():+.4f} | aux={aux}")


def test_short_overfit() -> None:
    print("\n[5] Short Finite-Loss Overfit Tests (25 steps)")
    cfg = make_tiny_config()
    torch.manual_seed(99)
    x = torch.randint(0, cfg.vocab_size, (4, 32))
    y = torch.roll(x, shifts=-1, dims=1)

    for name in MODEL_REGISTRY:
        torch.manual_seed(99)
        model = build_model(name, cfg).train()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
        losses = []
        for _ in range(25):
            opt.zero_grad(set_to_none=True)
            _, loss, _ = model(x, targets=y)
            assert loss is not None and torch.isfinite(loss), f"{name}: non-finite loss during overfit!"
            loss.backward()
            for p in model.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"{name}: non-finite grad!"
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.update_moe_biases()
            losses.append(float(loss.item()))

        reduction = (1.0 - losses[-1] / losses[0]) * 100.0
        assert losses[-1] < losses[0] * 0.5, f"{name}: failed to overfit ({losses[0]:.3f} -> {losses[-1]:.3f})"
        print(f"    {name:<15} | loss {losses[0]:.3f} -> {losses[-1]:.3f} (-{reduction:.1f}%) OK")


def main() -> None:
    print(f"Running tiny-llm-history model verification (default device={get_device()})...")
    test_parameter_parity()
    test_shapes_and_causal_leakage()
    test_kv_cache_equivalence()
    test_moe_load_balancing()
    test_short_overfit()
    print("\nALL MODEL VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
