"""Accelerator device, dtype, and host/VRAM memory utilities (lazy torch import)."""
from __future__ import annotations

import ctypes
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def trim_host_ram() -> None:
    """Ask glibc to return unused freed arenas to the OS on Linux."""
    if sys.platform != "linux":
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def resolve_device(device: str = "auto") -> str:
    """Resolve `'auto'` to the best available PyTorch accelerator (`cuda`/`mps`/`xpu`/`cpu`)."""
    dev = (device or "auto").strip().lower()
    if dev != "auto":
        return dev
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps_ok = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    if mps_ok:
        return "mps"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    return "cpu"


def _device_kind(device: str | None) -> str:
    """Return canonical device family (`'cuda'`, `'mps'`, `'xpu'`, `'cpu'`), handling `'cuda:0'`."""
    return (device or "").strip().lower().split(":", 1)[0]


def resolve_dtype(device: str, dtype: str = "auto", *, prefer_fp16: bool = False) -> "torch.dtype":
    """Resolve `'auto'` or explicit dtype strings into a `torch.dtype` appropriate for `device`."""
    import torch

    raw = (dtype or "auto").strip().lower()
    if raw in ("fp16", "float16", "half"):
        return torch.float16
    if raw in ("bf16", "bfloat16"):
        return torch.bfloat16
    if raw in ("fp32", "float32", "float"):
        return torch.float32

    kind = _device_kind(device)
    if kind == "cuda" and torch.cuda.is_available():
        if prefer_fp16:
            return torch.float16
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
        return torch.float16
    if kind == "mps":
        return torch.float16
    if kind == "xpu":
        return torch.bfloat16
    cpu_bf16 = getattr(getattr(torch, "cpu", None), "is_bf16_supported", None)
    if callable(cpu_bf16):
        try:
            if cpu_bf16():
                return torch.bfloat16
        except Exception:
            pass
    return torch.float32


def sync_device(device: str) -> None:
    kind = _device_kind(device)
    if kind not in ("cuda", "mps", "xpu"):
        return
    import torch

    if kind == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device if ":" in str(device) else None)
    elif kind == "mps" and getattr(torch, "mps", None) is not None:
        torch.mps.synchronize()
    elif kind == "xpu" and getattr(torch, "xpu", None) is not None:
        torch.xpu.synchronize()


def empty_device_cache(device: str) -> None:
    kind = _device_kind(device)
    if kind not in ("cuda", "mps", "xpu"):
        return
    import torch

    if kind == "cuda" and torch.cuda.is_available():
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
    elif kind == "mps" and getattr(torch, "mps", None) is not None:
        torch.mps.empty_cache()
    elif kind == "xpu" and getattr(torch, "xpu", None) is not None:
        torch.xpu.empty_cache()


def device_vram_mb(device: str) -> float:
    kind = _device_kind(device)
    if kind not in ("cuda", "mps"):
        return 0.0
    import torch

    if kind == "cuda" and torch.cuda.is_available():
        return torch.cuda.memory_allocated(device if ":" in str(device) else None) / (1024 * 1024)
    if kind == "mps" and getattr(torch, "mps", None) is not None:
        try:
            return torch.mps.current_allocated_memory() / (1024 * 1024)
        except Exception:
            return 0.0
    return 0.0


def vram_stats_mb(device: str | None) -> tuple[float, float]:
    """Return `(allocated_mb, reserved_mb)` without importing torch for CPU-only backends."""
    kind = _device_kind(device)
    if kind not in ("cuda", "mps"):
        return 0.0, 0.0
    import torch

    if kind == "cuda" and torch.cuda.is_available():
        dev_arg = device if (device and ":" in str(device)) else None
        return (
            round(torch.cuda.memory_allocated(dev_arg) / 1048576.0, 1),
            round(torch.cuda.memory_reserved(dev_arg) / 1048576.0, 1),
        )
    alloc = round(device_vram_mb(kind), 1)
    return alloc, alloc


__all__: list[str] = [
    "device_vram_mb",
    "empty_device_cache",
    "resolve_device",
    "resolve_dtype",
    "sync_device",
    "trim_host_ram",
    "vram_stats_mb",
]
