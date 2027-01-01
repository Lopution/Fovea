"""Optional fused Triton W4A8 & NF4-dequant kernels for NVIDIA GPUs (sm_75+).

Design:
- Zero `bitsandbytes` dependency: reads raw double-quantized NF4 tensors directly from
  `PackedNF4Linear` buffers.
- Gracefully degrades when `triton` is unavailable (Windows, macOS MPS, AMD ROCm, CPU).
- Unpacks double-quant NF4 blocks directly to per-row INT8 (`uint16` coalesced stores)
  and runs `torch._int_mm` on INT8 Tensor Cores (Turing / Ampere / Ada / Hopper / Blackwell).
- Keeps massive-activation `down_proj` layers (e.g. L1, L19, L21) and short sequences
  (`M < 80`) in exact FP16 via `_nf4_dq_to_fp16_kernel` + `F.linear`.
"""
from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - optional accelerator on non-CUDA / Windows / macOS
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

W4A8_MIN_M = 80
W4A8_M_TILE = 1024

_NF4_LUT_VALUES = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
)
_NF4_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_nf4_lut(device: torch.device) -> torch.Tensor:
    lut = _NF4_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(_NF4_LUT_VALUES, device=device, dtype=torch.float32)
        _NF4_LUT_CACHE[device] = lut
    return lut


def _extract_nf4_buffers(lin: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, int, int, int]:
    """Extract raw NF4 double-quant buffers from `PackedNF4Linear` (or duck-typed equivalent)."""
    return (
        lin.w_packed,
        lin.absmax,
        lin.nested_absmax,
        lin.nested_quant_map,
        float(lin.nested_offset),
        int(lin.nested_blocksize),
        int(lin.out_features),
        int(lin.in_features),
    )


def can_use_triton_nf4(device: str, sample_linear: Any | None = None) -> bool:
    """True when Triton NF4 unpacking is supported on the active NVIDIA CUDA GPU."""
    if not TRITON_AVAILABLE:
        return False
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return False
    if getattr(torch.version, "hip", None) is not None:
        return False
    if sample_linear is not None:
        if getattr(sample_linear, "blocksize", 0) != 64:
            return False
        if getattr(sample_linear, "in_features", 0) // 64 > 256:
            return False
    return True


def can_use_w4a8(device: str, sample_linear: Any | None = None) -> bool:
    """True when Triton W4A8 (`torch._int_mm`) is supported and enabled."""
    flag = os.getenv("FOVEA_W4A8", os.getenv("SPOTLIGHT_W4A8", "1")).strip().lower()
    if flag in ("0", "false", "no"):
        return False
    if not can_use_triton_nf4(device, sample_linear):
        return False
    if not hasattr(torch, "_int_mm"):
        return False
    major, minor = torch.cuda.get_device_capability()
    return (major * 10 + minor) >= 75


def tile_bounds(m: int, m_tile: int = W4A8_M_TILE) -> list[tuple[int, int]]:
    """Split [0, m) into tiles, ensuring every tile has > 16 rows (`torch._int_mm` requirement)."""
    if m <= m_tile:
        return [(0, m)]
    bounds: list[tuple[int, int]] = []
    m0 = 0
    while m0 < m:
        m1 = min(m0 + m_tile, m)
        if 0 < m - m1 <= 16:
            m1 = m
        bounds.append((m0, m1))
        m0 = m1
    return bounds


if TRITON_AVAILABLE:

    @triton.jit
    def _nf4_dq_to_i8_kernel(
        W_packed_ptr,
        Absmax_u8_ptr,
        S2_absmax_ptr,
        S2_code_ptr,
        offset,
        Lut_ptr,
        Out_u16_ptr,
        Scale_f32_ptr,
        K: tl.constexpr,
        N_BLOCKS: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
        S2_BLOCKSIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        n_bytes = K // 2
        blk_base = row * N_BLOCKS

        b_offs = tl.arange(0, 256)
        b_mask = b_offs < N_BLOCKS
        g_blk = blk_base + b_offs
        am_idx = tl.load(Absmax_u8_ptr + g_blk, mask=b_mask, other=0).to(tl.int32)
        am_code = tl.load(S2_code_ptr + am_idx, mask=b_mask, other=0.0)
        am_s2 = tl.load(S2_absmax_ptr + (g_blk // S2_BLOCKSIZE), mask=b_mask, other=0.0)
        am_fp32 = tl.where(b_mask, am_code * am_s2 + offset, 0.0)

        row_max = tl.maximum(tl.max(tl.abs(am_fp32), axis=0), 1e-8)
        tl.store(Scale_f32_ptr + row, row_max / 127.0)
        inv_row_scale = 127.0 / row_max

        offs = tl.arange(0, BLOCK_BYTES)
        byte_base = row * n_bytes
        for b0 in range(0, n_bytes, BLOCK_BYTES):
            bi = b0 + offs
            mask = bi < n_bytes
            packed = tl.load(W_packed_ptr + byte_base + bi, mask=mask, other=0).to(tl.int32)
            v_hi = tl.load(Lut_ptr + ((packed >> 4) & 0xF))
            v_lo = tl.load(Lut_ptr + (packed & 0xF))

            g_b = blk_base + (bi >> 5)
            c_idx = tl.load(Absmax_u8_ptr + g_b, mask=mask, other=0).to(tl.int32)
            a = (
                tl.load(S2_code_ptr + c_idx)
                * tl.load(S2_absmax_ptr + (g_b // S2_BLOCKSIZE), mask=mask, other=0.0)
                + offset
            ) * inv_row_scale

            q_hi = tl.clamp(tl.extra.cuda.libdevice.rint(v_hi * a), -127.0, 127.0).to(tl.int8)
            q_lo = tl.clamp(tl.extra.cuda.libdevice.rint(v_lo * a), -127.0, 127.0).to(tl.int8)
            u_hi = q_hi.to(tl.uint8, bitcast=True).to(tl.uint16)
            u_lo = q_lo.to(tl.uint8, bitcast=True).to(tl.uint16)
            tl.store(Out_u16_ptr + byte_base + bi, u_hi | (u_lo << 8), mask=mask)

    @triton.jit
    def _nf4_dq_to_fp16_kernel(
        W_packed_ptr,
        Absmax_u8_ptr,
        S2_absmax_ptr,
        S2_code_ptr,
        offset,
        Lut_ptr,
        Out_u32_ptr,
        K: tl.constexpr,
        N_BLOCKS: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
        S2_BLOCKSIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        n_bytes = K // 2
        blk_base = row * N_BLOCKS
        offs = tl.arange(0, BLOCK_BYTES)
        byte_base = row * n_bytes
        for b0 in range(0, n_bytes, BLOCK_BYTES):
            bi = b0 + offs
            mask = bi < n_bytes
            packed = tl.load(W_packed_ptr + byte_base + bi, mask=mask, other=0).to(tl.int32)
            v_hi = tl.load(Lut_ptr + ((packed >> 4) & 0xF))
            v_lo = tl.load(Lut_ptr + (packed & 0xF))

            g_b = blk_base + (bi >> 5)
            c_idx = tl.load(Absmax_u8_ptr + g_b, mask=mask, other=0).to(tl.int32)
            a = (
                tl.load(S2_code_ptr + c_idx)
                * tl.load(S2_absmax_ptr + (g_b // S2_BLOCKSIZE), mask=mask, other=0.0)
                + offset
            )
            f_hi = (v_hi * a).to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)
            f_lo = (v_lo * a).to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)
            tl.store(Out_u32_ptr + byte_base + bi, f_hi | (f_lo << 16), mask=mask)

    @triton.jit
    def _rms_norm_quant_i8_kernel(
        X_ptr,
        W_ptr,
        Q_ptr,
        S_ptr,
        eps,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        base = row * K
        x = tl.load(X_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / K + eps)
        y = x * rstd * w
        scale = tl.maximum(tl.max(tl.abs(y), axis=0) / 127.0, 1e-8)
        tl.store(S_ptr + row, scale)
        q = tl.clamp(tl.extra.cuda.libdevice.rint(y * (1.0 / scale)), -127.0, 127.0).to(tl.int8)
        tl.store(Q_ptr + base + offs, q, mask=mask)

    @triton.jit
    def _quant_row_i8_kernel(X_ptr, Q_ptr, S_ptr, K: tl.constexpr, BLOCK_K: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_K)
        base = row * K
        amax = 0.0
        for k0 in range(0, K, BLOCK_K):
            k = k0 + offs
            mask = k < K
            v = tl.load(X_ptr + base + k, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
        scale = tl.maximum(amax / 127.0, 1e-8)
        tl.store(S_ptr + row, scale)
        inv = 1.0 / scale
        for k0 in range(0, K, BLOCK_K):
            k = k0 + offs
            mask = k < K
            v = tl.load(X_ptr + base + k, mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(tl.extra.cuda.libdevice.rint(v * inv), -127.0, 127.0).to(tl.int8)
            tl.store(Q_ptr + base + k, q, mask=mask)

    @triton.jit
    def _dequant_qkv_rope_bmhd_kernel(
        C_i32_ptr,
        Sx_ptr,
        Sw_ptr,
        Cos_ptr,
        Sin_ptr,
        Q_out_ptr,
        K_out_ptr,
        V_out_ptr,
        NH: tl.constexpr,
        NKV: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        h_idx = tl.program_id(1)
        total_dim = (NH + 2 * NKV) * D
        sx = tl.load(Sx_ptr + row)
        c_row = C_i32_ptr + row * total_dim + h_idx * D
        sw_base = Sw_ptr + h_idx * D
        offs = tl.arange(0, HALF_D)
        x1 = tl.load(c_row + offs).to(tl.float32) * sx * tl.load(sw_base + offs)
        x2 = tl.load(c_row + HALF_D + offs).to(tl.float32) * sx * tl.load(sw_base + HALF_D + offs)

        if h_idx < NH + NKV:
            c1 = tl.load(Cos_ptr + row * D + offs).to(tl.float32)
            s1 = tl.load(Sin_ptr + row * D + offs).to(tl.float32)
            o1 = (x1 * c1 - x2 * s1).to(tl.float16)
            o2 = (x2 * c1 + x1 * s1).to(tl.float16)
            if h_idx < NH:
                dst = Q_out_ptr + (row * NH + h_idx) * D
            else:
                dst = K_out_ptr + (row * NKV + (h_idx - NH)) * D
            tl.store(dst + offs, o1)
            tl.store(dst + HALF_D + offs, o2)
        else:
            dst = V_out_ptr + (row * NKV + (h_idx - NH - NKV)) * D
            tl.store(dst + offs, x1.to(tl.float16))
            tl.store(dst + HALF_D + offs, x2.to(tl.float16))

    @triton.jit
    def _dequant_swiglu_to_fp16_kernel(
        C_i32_ptr,
        Sx_ptr,
        Sw_ptr,
        Out_fp16_ptr,
        Out_s_ptr,
        INTER: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        sx = tl.load(Sx_ptr + row)
        c_gate = C_i32_ptr + row * (2 * INTER)
        c_up = c_gate + INTER
        out_row = Out_fp16_ptr + row * INTER
        offs = tl.arange(0, BLOCK_N)
        amax = 0.0
        for n0 in range(0, INTER, BLOCK_N):
            n = n0 + offs
            mask = n < INTER
            g = tl.load(c_gate + n, mask=mask, other=0).to(tl.float32) * sx * tl.load(Sw_ptr + n, mask=mask, other=0.0)
            u = tl.load(c_up + n, mask=mask, other=0).to(tl.float32) * sx * tl.load(Sw_ptr + INTER + n, mask=mask, other=0.0)
            y = tl.clamp((g * tl.sigmoid(g)) * u, -65504.0, 65504.0)
            amax = tl.maximum(amax, tl.max(tl.abs(y), axis=0))
            tl.store(out_row + n, y.to(tl.float16), mask=mask)
        tl.store(Out_s_ptr + row, tl.maximum(amax / 127.0, 1e-8))

    @triton.jit
    def _quant_with_scale_kernel(Src_fp16_ptr, S_ptr, Out_i8_ptr, INTER: tl.constexpr, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        inv = 1.0 / tl.load(S_ptr + row)
        src_row = Src_fp16_ptr + row * INTER
        out_row = Out_i8_ptr + row * INTER
        offs = tl.arange(0, BLOCK_N)
        for n0 in range(0, INTER, BLOCK_N):
            n = n0 + offs
            mask = n < INTER
            y = tl.load(src_row + n, mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(tl.extra.cuda.libdevice.rint(y * inv), -127.0, 127.0).to(tl.int8)
            tl.store(out_row + n, q, mask=mask)

    @triton.jit
    def _dequant_i32_add_residual_kernel(C_i32_ptr, Sx_ptr, Sw_ptr, Res_ptr, N: tl.constexpr, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        sx = tl.load(Sx_ptr + row)
        sw = tl.load(Sw_ptr + cols, mask=mask, other=0.0)
        c = tl.load(C_i32_ptr + row * N + cols, mask=mask, other=0).to(tl.float32)
        r = tl.load(Res_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(Res_ptr + row * N + cols, (r + c * sx * sw).to(tl.float16), mask=mask)


def unpack_nf4_dq_to_i8(lin: Any) -> tuple[torch.Tensor, torch.Tensor]:
    w_packed, absmax, s2_absmax, s2_code, offset, s2_bs, n, k = _extract_nf4_buffers(lin)
    dev = w_packed.device
    w_i8 = torch.empty((n, k), device=dev, dtype=torch.int8)
    sw = torch.empty((n,), device=dev, dtype=torch.float32)
    _nf4_dq_to_i8_kernel[(n,)](
        w_packed,
        absmax,
        s2_absmax,
        s2_code,
        offset,
        _get_nf4_lut(dev),
        w_i8.view(torch.uint16),
        sw,
        K=k,
        N_BLOCKS=k // 64,
        BLOCK_BYTES=512,
        S2_BLOCKSIZE=s2_bs,
        num_warps=4,
    )
    return w_i8, sw


def unpack_nf4_dq_to_fp16(lin: Any) -> torch.Tensor:
    w_packed, absmax, s2_absmax, s2_code, offset, s2_bs, n, k = _extract_nf4_buffers(lin)
    dev = w_packed.device
    w_fp16 = torch.empty((n, k), device=dev, dtype=torch.float16)
    _nf4_dq_to_fp16_kernel[(n,)](
        w_packed,
        absmax,
        s2_absmax,
        s2_code,
        offset,
        _get_nf4_lut(dev),
        w_fp16.view(torch.uint32),
        K=k,
        N_BLOCKS=k // 64,
        BLOCK_BYTES=512,
        S2_BLOCKSIZE=s2_bs,
        num_warps=4,
    )
    return w_fp16


def triton_nf4_linear(x: torch.Tensor, lin: Any) -> torch.Tensor:
    w = unpack_nf4_dq_to_fp16(lin)
    if w.dtype != x.dtype:
        w = w.to(x.dtype)
    return F.linear(x, w)


def fused_rms_norm_quant_i8(x2d: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x2d.shape
    q = torch.empty((m, k), device=x2d.device, dtype=torch.int8)
    s = torch.empty((m,), device=x2d.device, dtype=torch.float32)
    _rms_norm_quant_i8_kernel[(m,)](
        x2d, weight, q, s, eps, K=k, BLOCK_K=triton.next_power_of_2(k), num_warps=4
    )
    return q, s


def quant_row_i8(x2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x2d.shape
    q = torch.empty((m, k), device=x2d.device, dtype=torch.int8)
    s = torch.empty((m,), device=x2d.device, dtype=torch.float32)
    _quant_row_i8_kernel[(m,)](x2d, q, s, K=k, BLOCK_K=1024, num_warps=4)
    return q, s


def fused_dequant_qkv_rope_bmhd(
    c_i32: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    nh: int,
    nkv: int,
    hd: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = c_i32.shape[0]
    dev = c_i32.device
    q_m = torch.empty((1, m, nh, hd), device=dev, dtype=torch.float16)
    k_m = torch.empty((1, m, nkv, hd), device=dev, dtype=torch.float16)
    v_m = torch.empty((1, m, nkv, hd), device=dev, dtype=torch.float16)
    _dequant_qkv_rope_bmhd_kernel[(m, nh + 2 * nkv)](
        c_i32, sx, sw, cos, sin, q_m, k_m, v_m,
        NH=nh, NKV=nkv, D=hd, HALF_D=hd // 2, num_warps=2,
    )
    return q_m.transpose(1, 2), k_m.transpose(1, 2), v_m.transpose(1, 2)


def fused_swiglu_dequant_fp16(
    c_gu: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor, out_fp16: torch.Tensor, out_s: torch.Tensor
) -> None:
    mt, inter = out_fp16.shape
    _dequant_swiglu_to_fp16_kernel[(mt,)](
        c_gu, sx, sw, out_fp16, out_s, INTER=inter, BLOCK_N=1024, num_warps=4
    )


def quant_fp16_with_scale_to_i8(src_fp16: torch.Tensor, scale_s: torch.Tensor, out_i8: torch.Tensor) -> None:
    mt, inter = src_fp16.shape
    _quant_with_scale_kernel[(mt,)](
        src_fp16, scale_s, out_i8, INTER=inter, BLOCK_N=1024, num_warps=4
    )


def fused_dequant_add_residual(
    c_i32: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor, residual_2d: torch.Tensor
) -> None:
    m, n = c_i32.shape
    _dequant_i32_add_residual_kernel[(m, triton.cdiv(n, 512))](
        c_i32, sx, sw, residual_2d, N=n, BLOCK_N=512, num_warps=4
    )
