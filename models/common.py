"""Shared device, precision, and architectural helpers for tiny-llm-history.

Device selection follows the project portability rule: cuda -> mps -> cpu.
"""

from __future__ import annotations

from contextlib import nullcontext
import torch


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
        # Apple Silicon M3/M4 supports bfloat16 cleanly on modern PyTorch;
        # fall back to float32 if a probe matmul fails.
        try:
            a = torch.ones((2, 2), device=device, dtype=torch.bfloat16)
            _ = (a @ a).item() if a.numel() == 1 else float((a @ a)[0, 0].item())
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
