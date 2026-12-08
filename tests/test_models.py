"""Verification suite for all 4 model eras (AGENTS.md Rule 6).

Checks:
  1. Active non-embedding parameter parity across all 4 eras (small & large presets)
     plus Era 4 CED asymmetry (~2x decoder/encoder) and KV-cache scaling curve
  2. Output shapes & causal-mask leakage (both plain forward and prefill with use_cache=True)
  3. KV-cache equivalence (full forward vs. prefill + 1-tok decode + chunk decode),
     explicitly exercising SWA cache eviction (swa_window < seq_len) and Reuse + Engram tail
  4. MoE auxiliary-loss-free bias update mechanics & Engram gradient flow / toggle
  5. Short finite-loss overfit test on every registered model

Run with:
    uv run python tests/test_models.py
"""

from __future__ import annotations

import torch

from models import MODEL_REGISTRY, build_model
from models.common import ModelConfig, get_device


def make_tiny_config(**overrides) -> ModelConfig:
    """Fast miniature config exercising Full, SWA (evicting!), Reuse, MoE, and Engram."""
    cfg = ModelConfig(
        vocab_size=256,
        seq_len=64,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        gpt2_d_ff=256,
        llama_d_ff=192,
        n_shared_experts=1,
        n_routed_experts=4,
        moe_top_k=2,
        moe_d_expert=64,
        flash_enc_top_k=1,
        flash_dec_top_k=2,
        flash_enc_d_expert=48,
        flash_dec_d_expert=80,
        swa_window=6,  # intentionally smaller than test seq_len=18 to exercise SWA eviction!
        engram_table_size=257,
        engram_head_dim=8,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_parameter_parity() -> None:
    print("\n[1] Parameter Parity, CED Asymmetry & KV-Cache Footprint Check")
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
                f"kv_bf16={s['kv_bytes_per_token_bf16']:>7,.0f} B/tok"
            )
            assert abs(rel_diff) <= 2.0, (
                f"Preset {preset} model {name} active params diverge by {rel_diff:+.2f}% (>2%)"
            )

        # Verify Era 2 & Era 3 GQA achieves exact n_heads/n_kv_heads KV savings vs Era 1
        expected_ratio = cfg.n_heads // cfg.n_kv_heads
        assert summaries["gpt2"]["kv_bytes_per_token_bf16"] == expected_ratio * summaries["llama"]["kv_bytes_per_token_bf16"]
        assert summaries["llama"]["kv_bytes_per_token_bf16"] == summaries["moe"]["kv_bytes_per_token_bf16"]

        # Verify Era 4 achieves substantial KV reduction vs Era 2/3 AND ~2x CED asymmetry
        flash_s = summaries["deepseek_flash"]
        assert flash_s["kv_bytes_per_token_bf16"] < summaries["llama"]["kv_bytes_per_token_bf16"] * 0.5
        enc_per_layer = flash_s["encoder_active_params"] / (cfg.n_layers // 2)
        dec_per_layer = flash_s["decoder_active_params"] / (cfg.n_layers - cfg.n_layers // 2)
        ced_ratio = dec_per_layer / enc_per_layer
        assert 1.7 <= ced_ratio <= 2.4, f"Expected ~2x CED dec/enc ratio, got {ced_ratio:.2f}x"
        print(
            f"    -> Era 4 CED dec/enc ratio: {ced_ratio:.2f}x | "
            f"KV savings vs GPT-2: {summaries['gpt2']['kv_bytes_per_token_bf16'] / flash_s['kv_bytes_per_token_bf16']:.1f}x "
            f"(asymp: {summaries['gpt2']['kv_bytes_per_token_bf16'] / flash_s['kv_bytes_per_token_bf16_asymp']:.1f}x)"
        )

        # Also check Era 4 without Engram stays within ±2% parity
        no_eng_cfg = ModelConfig.from_preset(preset, use_engram=False)
        no_eng_s = build_model("deepseek_flash", no_eng_cfg).param_summary()
        no_eng_diff = (no_eng_s["active_non_emb_params"] - ref_active) / ref_active * 100.0
        assert abs(no_eng_diff) <= 2.0, f"Era 4 no-engram diverges by {no_eng_diff:+.2f}%"
        assert no_eng_s["engram_table_params"] == 0


def test_shapes_and_causal_leakage() -> None:
    print("\n[2] Shape & Causal-Mask Leakage Tests (incl. Engram, SWA & Reuse)")
    torch.manual_seed(0)
    cfg = make_tiny_config()
    b, t = 2, 16
    x1 = torch.randint(0, cfg.vocab_size, (b, t))
    x2 = x1.clone()
    cutoff = 8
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

            c_logits1, _, _ = model(x1, use_cache=True)
            c_logits2, _, _ = model(x2, use_cache=True)
            c_diff = (c_logits1[:, : cutoff + 1] - c_logits2[:, : cutoff + 1]).abs().max().item()
            assert c_diff < 1e-5, f"{name}: causal leakage WITH use_cache=True! max_diff={c_diff}"
        print(f"    {name:<15} | shapes OK | no-cache diff={max_diff:.2e} | prefill-cache diff={c_diff:.2e}")


def test_kv_cache_equivalence() -> None:
    print("\n[3] KV-Cache Equivalence & Exact Measured Byte Accounting Tests")
    torch.manual_seed(123)
    cfg = make_tiny_config()  # swa_window=6 < t=18 -> tests real SWA eviction + Reuse + Engram tail!
    b, t = 2, 18
    x = torch.randint(0, cfg.vocab_size, (b, t))

    for name in MODEL_REGISTRY:
        torch.manual_seed(7)
        model = build_model(name, cfg).eval()
        with torch.no_grad():
            full_logits, _, _ = model(x, use_cache=False)

            # Prefill 10 tokens (> swa_window=6), decode 4 tokens one-by-one, then 4 tokens as a chunk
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

            # Measured float32 bytes/token at seq_len=t must match analytical formula exactly
            measured = cache.measured_bytes_per_token()
            analytical = model.kv_cache_bytes_per_token(bytes_per_elem=4, seq_len=t)
            assert abs(measured - analytical) < 1e-5, (
                f"{name}: KV byte accounting mismatch: measured={measured}, analytical={analytical}"
            )
        print(
            f"    {name:<15} | prefill+decode+chunk diff={max_diff:.2e} | "
            f"kv_fp32={measured:.1f} B/tok (exact match)"
        )


def test_moe_and_engram_mechanics() -> None:
    print("\n[4] MoE Load Balancing & Mini-Engram Gradient / Toggle Checks")
    torch.manual_seed(0)
    cfg = make_tiny_config(moe_bias_update_speed=0.05)
    x = torch.randint(0, cfg.vocab_size, (4, 32))
    y = torch.roll(x, shifts=-1, dims=1)

    for name in ("moe", "deepseek_flash"):
        model = build_model(name, cfg).train()
        _, loss, _ = model(x, targets=y)
        assert loss is not None
        loss.backward()

        load_before = model.blocks[0].moe.last_load_frac.clone()
        overloaded = int(load_before.argmax().item())
        underloaded = int(load_before.argmin().item())
        initial_bias = model.blocks[0].moe.expert_bias.clone()
        model.update_moe_biases()
        updated_bias = model.blocks[0].moe.expert_bias.clone()

        assert not torch.allclose(initial_bias, updated_bias), f"{name}: expert_bias did not update!"
        assert abs(float(updated_bias.mean().item())) < 1e-6, f"{name}: expert_bias not zero-centered!"
        assert updated_bias[overloaded].item() < updated_bias[underloaded].item(), (
            f"{name}: overloaded expert {overloaded} should shift below underloaded expert {underloaded}!"
        )
        aux = model.get_aux_metrics()
        assert 0.0 <= aux["moe_entropy_norm"] <= 1.0 + 1e-6

        if name == "deepseek_flash":
            assert "engram_gate_mean" in aux
            engram_blocks = [blk for blk in model.blocks if blk.engram is not None]
            assert len(engram_blocks) == 2
            for blk in engram_blocks:
                assert blk.engram.k_proj.weight.grad is not None and blk.engram.k_proj.weight.grad.abs().sum() > 0
                assert blk.engram.v_proj.weight.grad is not None and blk.engram.v_proj.weight.grad.abs().sum() > 0
                for tbl in blk.engram.tables:
                    assert tbl.weight.grad is not None and tbl.weight.grad.abs().sum() > 0
        print(
            f"    {name:<15} | bias shift OK (exp{overloaded}={updated_bias[overloaded].item():+.4f} < "
            f"exp{underloaded}={updated_bias[underloaded].item():+.4f}) | aux={aux}"
        )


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
    print(f"Running tiny-llm-history 4-era model verification (default device={get_device()})...")
    test_parameter_parity()
    test_shapes_and_causal_leakage()
    test_kv_cache_equivalence()
    test_moe_and_engram_mechanics()
    test_short_overfit()
    print("\nALL 4-ERA MODEL VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
