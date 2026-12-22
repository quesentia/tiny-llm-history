"""Lightweight auto-downloader for pretrained release checkpoints.

Allows anyone cloning `tiny-llm-history` from GitHub to launch the live
Model X-Ray (`xray/server.py`) or ReAct Micro-Agent (`sft_agent/agent_cli.py`)
out-of-the-box without re-running multi-hour pretraining.
"""

from __future__ import annotations

from pathlib import Path
import sys
import urllib.error
import urllib.request

RELEASE_BASE_URL = (
    "https://github.com/quesentia/tiny-llm-history/releases/download/v1.0-checkpoints"
)

RELEASE_CHECKPOINTS: dict[str, str] = {
    "runs/deepseek_flash_small_s42/best.pt": f"{RELEASE_BASE_URL}/deepseek_flash_small_s42_best.pt",
    "runs/grpo_agent_deepseek_flash/best.pt": f"{RELEASE_BASE_URL}/grpo_agent_deepseek_flash_best.pt",
}


def ensure_checkpoint(ckpt_path: Path, allow_fail: bool = False) -> Path:
    """Return `ckpt_path`, downloading it from GitHub Releases if missing."""
    if ckpt_path.exists():
        return ckpt_path

    key = ckpt_path.as_posix().lstrip("./")
    url = RELEASE_CHECKPOINTS.get(key)
    if url is None:
        if allow_fail:
            return ckpt_path
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".pt.part")
    print(f"Checkpoint not found locally at {ckpt_path}.")
    print(f"Downloading pretrained weights (~104 MB) from GitHub Releases:\n  {url}")

    def _report(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        done = min(block_num * block_size, total_size)
        pct = 100.0 * done / total_size
        mb_done = done / 1e6
        mb_tot = total_size / 1e6
        sys.stdout.write(f"\r  Downloading... {mb_done:5.1f} / {mb_tot:5.1f} MB ({pct:5.1f}%)")
        sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, tmp_path, reporthook=_report)
        sys.stdout.write("\n")
        tmp_path.replace(ckpt_path)
        print(f"Saved checkpoint to {ckpt_path}\n")
    except (urllib.error.URLError, OSError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        msg = (
            f"\nCould not download {url} ({exc}).\n"
            f"You can download it manually from the GitHub Releases page and place it at {ckpt_path}."
        )
        if allow_fail:
            print(msg + "\nContinuing in Ultra-Tiny Glass-Box mode.\n")
            return ckpt_path
        raise RuntimeError(msg) from exc

    return ckpt_path
