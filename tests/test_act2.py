"""End-to-end verification tests for Act II (tools, SFT masking, GRPO, and agent CLI).

Runs quickly on CPU so it never contends with MPS training jobs.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
import sys

from tokenizers import Tokenizer
import torch

from models import build_model
from models.common import ModelConfig
from sft_agent.tools import execute_tool, score_agent_trace
from sft_agent.train_sft import encode_sft_example


def test_tools_and_scoring() -> None:
    print("[1] Tools & Reward Scoring Checks")
    ok, name, out = execute_tool("calc((18 + 24) * 7)")
    assert ok and name == "calc" and out == "294", f"Bad calc result: {(ok, name, out)}"

    # Ensure unsafe code is rejected cleanly by AST evaluator
    ok_bad, _, _ = execute_tool("calc(__import__('os').system('echo pwned'))")
    assert not ok_bad, "Unsafe calc expression was not rejected!"

    ok_l, name_l, out_l = execute_tool("lookup(deepseek r1)")
    assert ok_l and name_l == "lookup" and "GRPO" in out_l, f"Bad lookup result: {(ok_l, name_l, out_l)}"

    trace = "<|think|> Multiply 7 and 8. <|/think|><|tool|> calc(7 * 8) <|/tool|><|obs|> 56 <|/obs|> Final answer: 56<|eos|>"
    sc = score_agent_trace(trace, "56", [(True, "calc", "56")])
    assert sc["format_ok"] and sc["tool_valid"] and sc["exact_answer"] and sc["reward"] == 1.5, f"Bad score: {sc}"
    print("    calc, lookup, injection guard, and reward=1.5 OK")


def test_sft_loss_masking() -> None:
    print("[2] Assistant-Only SFT Loss Masking Check")
    tok = Tokenizer.from_file("data/processed/en_small/tokenizer.json")
    sample = (
        "<|user|> What is 7 * 8? <|assistant|>"
        "<|think|> Multiply. <|/think|><|tool|> calc(7 * 8) <|/tool|>"
        "<|obs|> 56 <|/obs|> Final answer: 56<|eos|>"
    )
    a_id = tok.token_to_id("<|assistant|>")
    os_id = tok.token_to_id("<|obs|>")
    oe_id = tok.token_to_id("<|/obs|>")
    th_id = tok.token_to_id("<|think|>")
    eos_id = tok.token_to_id("<|eos|>")

    x, y = encode_sft_example(sample, tok, 256, a_id, os_id, oe_id)
    assert len(x) == len(y)
    # Prompt and <|obs|>...<|/obs|> must never appear as unmasked targets
    assert a_id not in y, "<|assistant|> target should be masked"
    assert os_id not in y, "<|obs|> target should be masked"
    assert oe_id not in y, "<|/obs|> target should be masked"
    # Assistant tokens (<|think|>, <|eos|>) must remain unmasked
    assert th_id in y, "<|think|> target was unexpectedly masked"
    assert eos_id in y, "<|eos|> target was unexpectedly masked"
    print(f"    masked {sum(t == -100 for t in y)}/{len(y)} prompt+obs target tokens OK")


def test_end_to_end_sft_grpo_cli_smoke() -> None:
    print("[3] End-to-End SFT -> Mini-GRPO -> Agent CLI Smoke Test (CPU)")
    tmp = Path("/tmp/act2_smoke_test")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    try:
        cfg = ModelConfig(
            vocab_size=8192,
            seq_len=192,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            n_shared_experts=1,
            n_routed_experts=4,
            moe_top_k=2,
            flash_enc_top_k=1,
            flash_dec_top_k=2,
            flash_enc_d_expert=48,
            flash_dec_d_expert=64,
            swa_window=32,
            engram_table_size=257,
            engram_head_dim=8,
        )
        model = build_model("deepseek_flash", cfg)
        base_ckpt = tmp / "base.pt"
        torch.save(
            {
                "model_name": "deepseek_flash",
                "config": asdict(cfg),
                "model_state_dict": model.state_dict(),
                "step": 0,
            },
            base_ckpt,
        )

        py = sys.executable
        sft_out = tmp / "sft"
        grpo_out = tmp / "grpo"

        # 1) SFT smoke (2 steps, 4 eval samples)
        subprocess.run(
            [
                py, "sft_agent/train_sft.py",
                "--base-ckpt", str(base_ckpt),
                "--sft-dir", "data/processed/sft_agent",
                "--tok-path", "data/processed/en_small/tokenizer.json",
                "--out-dir", str(sft_out),
                "--max-steps", "2",
                "--batch-size", "4",
                "--grad-accum", "1",
                "--eval-samples", "4",
                "--device", "cpu",
            ],
            check=True,
        )
        assert (sft_out / "best.pt").exists() and (sft_out / "summary.json").exists()

        # 2) Mini-GRPO smoke (2 steps, G=2, 4 eval samples)
        subprocess.run(
            [
                py, "sft_agent/train_grpo.py",
                "--sft-ckpt", str(sft_out / "best.pt"),
                "--sft-dir", "data/processed/sft_agent",
                "--tok-path", "data/processed/en_small/tokenizer.json",
                "--out-dir", str(grpo_out),
                "--steps", "2",
                "--prompts-per-step", "2",
                "--group-size", "2",
                "--max-new-tokens", "32",
                "--eval-samples", "4",
                "--device", "cpu",
            ],
            check=True,
        )
        assert (grpo_out / "best.pt").exists() and (grpo_out / "summary.json").exists()

        # 3) Agent CLI smoke
        subprocess.run(
            [
                py, "sft_agent/agent_cli.py",
                "--ckpt", str(grpo_out / "best.pt"),
                "--tok-path", "data/processed/en_small/tokenizer.json",
                "--prompt", "What is 7 * 8?",
                "--max-new-tokens", "24",
                "--device", "cpu",
            ],
            check=True,
        )
        print("    SFT -> Mini-GRPO -> agent_cli end-to-end smoke OK!")
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def main() -> None:
    test_tools_and_scoring()
    test_sft_loss_masking()
    test_end_to_end_sft_grpo_cli_smoke()
    print("\nALL ACT II VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
