"""Universal multi-hardware, multi-OS inference engine for Fovea-3B.

Supports two checkpoint formats automatically via `load_fovea_engine`:
  1. Packed NF4 (`model_nf4_packed.safetensors` + `pack_meta.json`, ~2.0 GB on disk):
     - NVIDIA CUDA SM >= 7.5 + Triton: fused W4A8 INT8 Tensor Core fast path (`triton_w4a8_int_mm`)
       with Triton NF4->FP16 for massive-activation layers and short prompts (ZERO `bitsandbytes`).
     - Any CUDA / AMD ROCm / Apple Silicon MPS / Intel XPU / CPU without Triton:
       zero-dependency pure-PyTorch NF4 LUT dequantization (`torch_nf4_<dtype>`).
  2. Standard HuggingFace BF16/FP16/FP32 (`config.json` + `model*.safetensors` + `heads_l22/`):
     - Loads via `transformers.AutoModel` (or remote HuggingFace Hub repo ID) on CUDA/ROCm/MPS/XPU/CPU.
"""
from __future__ import annotations

import ctypes
import gc
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModel, AutoTokenizer

from fovea import triton_w4a8 as w4
from fovea.bundle import (
    MmapInt8EmbeddingModule,
    SafeOpenInt8Embedding,
    is_fovea_bundle_v1,
    load_policy_from_bundle,
    load_v1_head_from_bundle,
    read_manifest_v1,
)
from fovea.prompt import PromptWindow, build_sandwich_windows, expand_long_lines
from fovea.qk_probe import LlamaQKProbeCapture, compute_layer_probe_line_feats
from fovea.runtime import (
    CompiledResult,
    build_hop_query,
    configure_bidirectional_layers,
    discover_exit_dirs,
    forward_llama_with_heads,
    load_heads_checkpoint,
    resolve_exit_name,
    select_hop_anchors,
)
from fovea.v1 import (
    AuxLayerCapture,
    ExpectileSafetyPolicy,
    FoveaV1Head,
    FoveaV1Output,
    bounded_xwin_penalty_np,
    extract_policy_telemetry,
    extract_universal_layout_feats,
)


from fovea.device import (
    device_vram_mb as _device_vram_mb,
    empty_device_cache as _empty_device_cache,
    resolve_device,
    resolve_dtype,
    sync_device as _sync_device,
    trim_host_ram as _trim_host_ram,
)


def _unit_rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_single(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (t * cos) + (_rotate_half(t) * sin)


def _eval_expectile_policy(policy: dict[str, Any], logits: np.ndarray, abstain_prob: float, safe_prob: float) -> bool:
    """Evaluate offline conservative Expectile MLP policy (tau=0.88, anchor=FOCUS_MAP)."""
    if not policy or "w1" not in policy:
        return safe_prob >= 0.55
    n = len(logits)
    if n == 0:
        return False
    s_sorted = np.sort(logits)[::-1]
    x = np.array(
        [
            float(s_sorted[0]),
            float(s_sorted[: min(5, n)].mean()),
            float(np.median(logits)),
            float(s_sorted[0] - np.median(logits)),
            float(s_sorted[0] - np.percentile(logits, 90)),
            float(np.std(logits)),
            float(np.mean(logits > 0.0)),
            abstain_prob,
            safe_prob,
            float(np.log1p(n)),
        ],
        dtype=np.float32,
    )
    mu = np.asarray(policy["norm_mu"], dtype=np.float32)
    sd = np.asarray(policy["norm_sd"], dtype=np.float32)
    xn = (x - mu) / np.maximum(sd, 1e-4)
    h = xn @ np.asarray(policy["w1"], dtype=np.float32).T + np.asarray(policy["b1"], dtype=np.float32)
    h = 0.5 * h * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h + 0.044715 * (h ** 3))))
    score = float((h @ np.asarray(policy["w2"], dtype=np.float32).T + np.asarray(policy["b2"], dtype=np.float32)).reshape(-1)[0])
    return score > float(policy.get("threshold", 0.25))


class _FastRMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.variance_epsilon = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            try:
                return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.variance_epsilon)
            except Exception:
                pass
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return y.to(x.dtype) * self.weight.to(x.dtype)


class MmapInt8Embedding(nn.Module):
    """Cross-platform read-only mmap INT8 embedding table backed by `model_nf4_packed.safetensors`."""

    def __init__(self, packed_file: Path) -> None:
        super().__init__()
        with open(packed_file, "rb") as fp:
            hdr_len = struct.unpack("<Q", fp.read(8))[0]
            hdr = json.loads(fp.read(hdr_len))
            data_off = 8 + hdr_len
        em = hdr["embed.weight_int8"]
        es = hdr["embed.scales"]
        self._w_mm = np.memmap(
            packed_file,
            dtype=np.int8,
            mode="r",
            offset=data_off + em["data_offsets"][0],
            shape=tuple(em["shape"]),
        )
        self._s_mm = np.memmap(
            packed_file,
            dtype=np.float16,
            mode="r",
            offset=data_off + es["data_offsets"][0],
            shape=tuple(es["shape"]),
        )

    def embed_to_device(self, ids_cpu: torch.Tensor, device: str, dtype: torch.dtype) -> torch.Tensor:
        bsz, seq_len = ids_cpu.shape
        flat = ids_cpu.numpy().reshape(-1)
        uniq, inv = np.unique(flat, return_inverse=True)
        q_u = torch.from_numpy(np.array(self._w_mm[uniq], copy=True)).to(device=device)
        s_u = torch.from_numpy(np.array(self._s_mm[uniq], copy=True)).to(device=device)
        emb_u = q_u.to(dtype) * s_u.to(dtype)
        inv_dev = torch.from_numpy(inv).to(device=device, dtype=torch.long)
        return emb_u.index_select(0, inv_dev).view(bsz, seq_len, -1)


class PackedNF4Linear(nn.Module):
    """Zero-`bitsandbytes` double-quantized NF4 linear layer for CUDA / ROCm / MPS / XPU / CPU."""

    def __init__(
        self,
        w_packed: torch.Tensor,
        absmax: torch.Tensor,
        nested_absmax: torch.Tensor,
        nested_quant_map: torch.Tensor,
        quant_map: torch.Tensor,
        nested_offset: float,
        blocksize: int,
        nested_blocksize: int,
        out_features: int,
        in_features: int,
        *,
        use_triton_fp16: bool = False,
    ) -> None:
        super().__init__()
        self.w_packed = w_packed.contiguous()
        self.absmax = absmax.contiguous()
        self.nested_absmax = nested_absmax.contiguous()
        self.nested_quant_map = nested_quant_map.contiguous()
        self.quant_map = quant_map.contiguous()
        self.nested_offset = float(nested_offset)
        self.blocksize = int(blocksize)
        self.nested_blocksize = int(nested_blocksize)
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.use_triton_fp16 = bool(use_triton_fp16)

    @classmethod
    def from_reader(
        cls,
        reader: Any,
        qs_keys: list[str],
        prefix: str,
        in_features: int,
        out_features: int,
        device: str,
        *,
        use_triton_fp16: bool = False,
    ) -> PackedNF4Linear:
        w_bytes = reader.get_tensor(f"{prefix}.weight").view(-1).to(device)
        qs_prefix = f"{prefix}.qs."
        qs_dict = {key[len(qs_prefix) :]: reader.get_tensor(key) for key in qs_keys}
        meta_raw = bytes(qs_dict["quant_state.bitsandbytes__nf4"].tolist()).decode("utf-8")
        qs_json = json.loads(meta_raw)
        shape = qs_json.get("shape")
        if isinstance(shape, list) and len(shape) == 2:
            out_features, in_features = int(shape[0]), int(shape[1])
        return cls(
            w_packed=w_bytes,
            absmax=qs_dict["absmax"].view(-1).to(device),
            nested_absmax=qs_dict["nested_absmax"].view(-1).float().to(device),
            nested_quant_map=qs_dict["nested_quant_map"].view(-1).float().to(device),
            quant_map=qs_dict["quant_map"].view(-1).float().to(device),
            nested_offset=float(qs_json["nested_offset"]),
            blocksize=int(qs_json["blocksize"]),
            nested_blocksize=int(qs_json["nested_blocksize"]),
            out_features=out_features,
            in_features=in_features,
            use_triton_fp16=use_triton_fp16,
        )

    @classmethod
    def from_bundle_v1(
        cls,
        reader: Any,
        layer_meta: dict[str, Any],
        prefix: str,
        quant_map: torch.Tensor,
        nested_quant_map: torch.Tensor,
        device: str,
        *,
        use_triton_fp16: bool = False,
    ) -> PackedNF4Linear:
        shape = layer_meta["shape"]
        out_features, in_features = int(shape[0]), int(shape[1])
        return cls(
            w_packed=reader.get_tensor(f"{prefix}.weight").view(-1).to(device),
            absmax=reader.get_tensor(f"{prefix}.absmax").view(-1).to(device),
            nested_absmax=reader.get_tensor(f"{prefix}.nested_absmax").view(-1).float().to(device),
            nested_quant_map=nested_quant_map,
            quant_map=quant_map,
            nested_offset=float(layer_meta["nested_offset"]),
            blocksize=int(layer_meta.get("blocksize", 64)),
            nested_blocksize=int(layer_meta.get("nested_blocksize", 256)),
            out_features=out_features,
            in_features=in_features,
            use_triton_fp16=use_triton_fp16,
        )

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        if self.use_triton_fp16 and self.w_packed.is_cuda:
            w = w4.unpack_nf4_dq_to_fp16(self)
            return w if w.dtype == dtype else w.to(dtype)
        # Pure-PyTorch bit-exact NF4 double-quant dequantization (CUDA / ROCm / MPS / XPU / CPU)
        absmax = (
            self.nested_quant_map[self.absmax.int()].view(-1, self.nested_blocksize)
            * self.nested_absmax.view(-1, 1)
            + self.nested_offset
        ).view(-1, 1)
        wb = self.w_packed
        hi = ((wb >> 4) & 0x0F).int()
        lo = (wb & 0x0F).int()
        qmap = self.quant_map
        w_hi = qmap[hi]
        w_lo = qmap[lo]
        w = torch.stack((w_hi, w_lo), dim=-1).view(-1, self.blocksize)
        return (w * absmax).view(self.out_features, self.in_features).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize(x.dtype)
        return F.linear(x, w)


class PackedInt8Linear(nn.Module):
    """Zero-QAT symmetric per-row INT8 linear layer for direct W8A8 `torch._int_mm` (no NF4 unpack overhead)."""

    def __init__(self, w_int8: torch.Tensor, scales: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("w_int8", w_int8.contiguous(), persistent=False)
        self.register_buffer("scales", scales.to(torch.float32).contiguous(), persistent=False)
        self.out_features = int(w_int8.shape[0])
        self.in_features = int(w_int8.shape[1])
        self.use_triton_fp16 = False

    @classmethod
    def from_bundle_w8a8(cls, reader: Any, prefix: str, device: str) -> "PackedInt8Linear":
        w_i8 = reader.get_tensor(f"{prefix}.weight_int8").to(device=device, dtype=torch.int8)
        sc = reader.get_tensor(f"{prefix}.scales").to(device=device, dtype=torch.float32)
        return cls(w_i8, sc)

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        return (self.w_int8.to(dtype) * self.scales.to(dtype).unsqueeze(1)).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequantize(x.dtype))


def _get_i8_weights(lin: PackedNF4Linear | PackedInt8Linear) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(w_int8, row_scales_fp32)` directly for `PackedInt8Linear`, or unpack NF4 via Triton."""
    if isinstance(lin, PackedInt8Linear):
        return lin.w_int8, lin.scales
    return w4.unpack_nf4_dq_to_i8(lin)


class _PackedAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv_proj: PackedNF4Linear | PackedInt8Linear | None = None
        self.o_proj: PackedNF4Linear | PackedInt8Linear | None = None


class _PackedMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj: PackedNF4Linear | PackedInt8Linear | None = None
        self.down_proj: PackedNF4Linear | PackedInt8Linear | None = None


class _PackedDecoderLayer(nn.Module):
    def __init__(self, norm_in: _FastRMSNorm, norm_post: _FastRMSNorm, attn: _PackedAttention, mlp: _PackedMLP) -> None:
        super().__init__()
        self.input_layernorm = norm_in
        self.post_attention_layernorm = norm_post
        self.self_attn = attn
        self.mlp = mlp


class _FoveaBaseEngine:
    """Shared Matryoshka L16/L22 multi-window + multi-hop scoring & Expectile routing."""

    model_dir: Path
    exit_layer: str
    device: str
    dtype: torch.dtype
    tokenizer: Any
    heads_by_exit: dict[str, Any]
    policy_by_exit: dict[str, dict[str, Any]]
    heads: Any
    policy: dict[str, Any]
    use_w4a8: bool
    compute_kernel: str
    packed_checkpoint: bool
    load_time_s: float
    static_vram_mb: float
    offload_count: int
    last_wake_ms: float
    _resident_on_gpu: bool

    @property
    def backend_name(self) -> str:
        return "fovea"

    @property
    def available_exits(self) -> list[str]:
        return sorted(self.heads_by_exit.keys())

    @property
    def resident_on_gpu(self) -> bool:
        return self._resident_on_gpu

    def _load_heads(self, exits_to_load: list[str] | None = None) -> None:
        self.heads_by_exit = {}
        self.policy_by_exit = {}
        self._is_v1_bundle = False
        self.crc_lambda: float | None = None
        self.safety_policy: ExpectileSafetyPolicy | None = None
        self.max_native_tokens: int = 8192

        if is_fovea_bundle_v1(self.model_dir):
            head, manifest = load_v1_head_from_bundle(self.model_dir, device=self.device)
            tag = str(head.cfg.layer_tag or f"L{getattr(self, 'num_layers', 24)}").upper()
            self.heads_by_exit = {tag: head}
            self.policy_by_exit = {tag: {}}
            self.fast_exit = tag
            self.fast_exit_idx = int(tag[1:]) if (tag.startswith("L") and tag[1:].isdigit()) else int(getattr(self, "num_layers", 24))
            self.deep_exit = tag
            self.exit_layer = tag
            self.heads = head
            self.policy = {}
            self.safety_policy = load_policy_from_bundle(self.model_dir)
            self.bidir_from_layer = int(manifest.get("bidir_from_layer", head.cfg.bidir_from_layer) or 0)
            self._is_v1_bundle = True
            cal = manifest.get("calibration") or {}
            self.crc_lambda = float(cal["crc_lambda"]) if "crc_lambda" in cal else None
            self.max_native_tokens = int(manifest.get("max_native_tokens", 16384))
            self.model_id = str(manifest.get("model_id", self.model_dir.name))
            return

        discovered = discover_exit_dirs(self.model_dir)
        allowed = set(exits_to_load) if exits_to_load is not None else None
        for _, ex, sub in discovered:
            if allowed is not None and ex not in allowed:
                continue
            self.heads_by_exit[ex] = load_heads_checkpoint(sub, device=self.device)
            cfg_json = json.loads((sub / "spotlight_config.json").read_text(encoding="utf-8"))
            self.policy_by_exit[ex] = (cfg_json.get("meta") or {}).get("policy", {})
        if not self.heads_by_exit:
            raise FileNotFoundError(f"No heads_l<N>/ directories or fovea_manifest.json found under {self.model_dir}")
        ordered = sorted(
            self.heads_by_exit.keys(),
            key=lambda s: int(s[1:]) if s.startswith("L") and s[1:].isdigit() else 999,
        )
        self.fast_exit = ordered[0]
        self.fast_exit_idx = int(self.fast_exit[1:]) if (self.fast_exit.startswith("L") and self.fast_exit[1:].isdigit()) else 16
        self.deep_exit = ordered[-1]
        self.exit_layer = resolve_exit_name(self.exit_layer, ordered)
        default_k = self.deep_exit if self.exit_layer == "AUTO" else self.exit_layer
        self.heads = self.heads_by_exit[default_k]
        self.policy = self.policy_by_exit[default_k]
        meta_bidir = int(getattr(self, "meta", {}).get("bidir_from_layer", 0) or 0) if isinstance(getattr(self, "meta", None), dict) else 0
        head_bidir = max((int(getattr(h.cfg, "bidir_from_layer", 0) or 0) for h in self.heads_by_exit.values()), default=0)
        self.bidir_from_layer = meta_bidir or head_bidir

    @property
    def supports_offload(self) -> bool:
        return (
            not getattr(self, "_is_bnb_int8", False)
            and self.device.split(":", 1)[0] in ("cuda", "mps", "xpu")
        )

    def offload_resident_to_cpu(self) -> float:
        return 0.0

    def ensure_resident_on_gpu(self) -> float:
        return 0.0

    def _forward_window(
        self,
        win: PromptWindow,
        *,
        exit_layer: str | None = None,
        layout5: np.ndarray | None = None,
    ) -> Any:
        raise NotImplementedError

    def _score_single_pass(
        self,
        query: str,
        lines: list[str],
        *,
        source: str = "",
        history: str = "",
        max_tokens: int = 8192,
        exit_layer: str | None = None,
        full_line_scan: bool = False,
    ) -> tuple[np.ndarray, float, float, float, int, list[float] | None, float | None]:
        max_chunks = 0 if full_line_scan else 16
        work_lines, line_map = expand_long_lines(lines, max_line_chars=1200, max_chunks_per_line=max_chunks)
        windows = build_sandwich_windows(
            query, work_lines, self.tokenizer, source=source, history=history, max_tokens=max_tokens, max_line_chars=1200
        )
        n_work = len(work_lines)
        pass_logits = np.full(n_work, -1e9, dtype=np.float32)
        fb_logits = np.full(n_work, -1e9, dtype=np.float32)
        v1_probs_arr: np.ndarray | None = None
        v1_fb_probs: np.ndarray | None = None
        interior_written = np.zeros(n_work, dtype=np.bool_)
        v1_spans_acc: list[tuple[int, int]] = []
        abs_ps, safe_ps, esc_ps = [], [], []
        brisk_list: list[np.ndarray] = []
        best_win_peak = -1e9
        best_doc_tau: float | None = None
        tok_total = 0
        n_wins = len(windows)
        is_v1 = bool(getattr(self, "_is_v1_bundle", False))
        v1_head_ref = None
        if is_v1:
            resolved_ex = resolve_exit_name((exit_layer or self.exit_layer).upper(), list(self.heads_by_exit.keys()))
            if resolved_ex == "AUTO":
                resolved_ex = self.deep_exit
            v1_head_ref = self.heads_by_exit.get(resolved_ex, getattr(self, "heads", None))
        v1_arch_ver = int(getattr(v1_head_ref.cfg, "arch_version", 1)) if isinstance(v1_head_ref, FoveaV1Head) else 1
        v1_include_bm25 = bool(isinstance(v1_head_ref, FoveaV1Head) and getattr(v1_head_ref.cfg, "struct_dim", 5) >= 7)
        all_layout5 = extract_universal_layout_feats(work_lines, query=query, include_bm25=v1_include_bm25) if is_v1 else None
        v1_win_outputs: list[tuple[int, PromptWindow, np.ndarray, float, dict[str, float]]] = []
        for wi, w in enumerate(windows):
            tok_total += len(w.input_ids)
            w_layout5 = all_layout5[w.line_start : w.line_end] if (is_v1 and all_layout5 is not None) else None
            ho = self._forward_window(w, exit_layer=exit_layer, layout5=w_layout5)
            if isinstance(ho, FoveaV1Output):
                u_np = ho.line_logits.cpu().numpy()
                e_w_logit = float(ho.exists_logit.item())
                cog = ho.cognitive_probs_dict()
                v1_win_outputs.append((wi, w, u_np, e_w_logit, cog))
                abs_ps.append(1.0 - cog["exists"])
                safe_ps.append(cog["exists"] * cog["is_closed"] * (1.0 - cog["conflict_or_override"]))
                esc_ps.append(0.0)
            else:
                w_logits = ho.line_logits.cpu().numpy()
                pass_logits[w.line_start : w.line_end] = np.maximum(
                    pass_logits[w.line_start : w.line_end], w_logits
                )
                if ho.doc_threshold is not None and w_logits.size > 0:
                    w_peak = float(np.max(w_logits))
                    if w_peak > best_win_peak:
                        best_win_peak = w_peak
                        best_doc_tau = float(ho.doc_threshold.item())
                abs_ps.append(float(ho.abstain_prob.item()))
                safe_ps.append(float(ho.safe_fold_prob.item()))
                esc_ps.append(float(ho.escalate_deep_prob.item()))
                if ho.budget_risk_probs is not None:
                    brisk_list.append(ho.budget_risk_probs.detach().cpu().numpy().astype(np.float32))
        doc_cog: dict[str, float] | None = None
        win_peak_gap = 0.0
        if v1_win_outputs:
            v1_probs_arr = np.zeros(n_work, dtype=np.float32)
            v1_fb_probs = np.zeros(n_work, dtype=np.float32)
            e_max_logit = max(item[3] for item in v1_win_outputs)
            sp_max = bounded_xwin_penalty_np(e_max_logit) if v1_arch_ver >= 2 else float(np.logaddexp(0.0, -e_max_logit))
            win_peaks = [float(np.max(item[2])) if item[2].size > 0 else -10.0 for item in v1_win_outputs]
            if len(win_peaks) >= 2:
                sp_sorted = sorted(win_peaks, reverse=True)
                win_peak_gap = sp_sorted[0] - sp_sorted[1]
            # Aggregate 3-dim cognitive state across windows conservatively
            best_idx = max(range(len(v1_win_outputs)), key=lambda idx_i: v1_win_outputs[idx_i][3])
            pos_cogs = [item[4] for item in v1_win_outputs if item[4]["exists"] >= 0.50] or [v1_win_outputs[best_idx][4]]
            doc_cog = {
                "exists": max(item[4]["exists"] for item in v1_win_outputs),
                "is_closed": min(c["is_closed"] for c in pos_cogs),
                "conflict_or_override": max(c["conflict_or_override"] for c in pos_cogs),
            }
            for wi, w, u_np, e_w_logit, cog in v1_win_outputs:
                sp_w = bounded_xwin_penalty_np(e_w_logit) if v1_arch_ver >= 2 else float(np.logaddexp(0.0, -e_w_logit))
                # Relative cross-window suppression keeps 1-win vs 2-win line logits & probs aligned without step jumps.
                delta_w = max(0.0, sp_w - sp_max) if n_wins > 1 else 0.0
                w_logits = u_np if n_wins == 1 else (u_np - delta_w).astype(np.float32)
                w_probs = (1.0 / (1.0 + np.exp(-np.clip(u_np.astype(np.float64) - delta_w, -30.0, 30.0)))).astype(np.float32)
                # Adaptive interior-only stitching matched to actual adjacent window overlap
                ov_l = max(0, windows[wi - 1].line_end - w.line_start) if wi > 0 else 0
                ov_r = max(0, w.line_end - windows[wi + 1].line_start) if (wi + 1 < n_wins) else 0
                trim_l = ov_l // 2
                trim_r = ov_r // 2
                if trim_l + trim_r >= len(w_logits):
                    trim_l, trim_r = 0, 0
                lo_i = w.line_start + trim_l
                hi_i = w.line_end - trim_r
                pass_logits[lo_i:hi_i] = np.maximum(pass_logits[lo_i:hi_i], w_logits[trim_l : len(w_logits) - trim_r])
                v1_probs_arr[lo_i:hi_i] = np.maximum(v1_probs_arr[lo_i:hi_i], w_probs[trim_l : len(w_probs) - trim_r])
                interior_written[lo_i:hi_i] = True
                fb_logits[w.line_start : w.line_end] = np.maximum(fb_logits[w.line_start : w.line_end], w_logits)
                v1_fb_probs[w.line_start : w.line_end] = np.maximum(v1_fb_probs[w.line_start : w.line_end], w_probs)
                # Clean zero-CRF discrete spans from calibrated probability >= 0.50 (with 1-line gap bridge)
                if cog["exists"] >= 0.50:
                    active = [i for i in range(trim_l, len(w_probs) - trim_r) if float(w_probs[i]) >= 0.50]
                    if active:
                        sa = active[0]
                        sb = active[0]
                        for idx_a in active[1:]:
                            if idx_a <= sb + 2:
                                sb = idx_a
                            else:
                                v1_spans_acc.append((w.line_start + sa, w.line_start + sb))
                                sa = sb = idx_a
                        v1_spans_acc.append((w.line_start + sa, w.line_start + sb))
        if v1_probs_arr is not None and v1_fb_probs is not None:
            missing_m = ~interior_written
            if np.any(missing_m):
                pass_logits[missing_m] = fb_logits[missing_m]
                v1_probs_arr[missing_m] = v1_fb_probs[missing_m]
        if line_map is not None:
            orig_logits = np.full(len(lines), -1e9, dtype=np.float32)
            np.maximum.at(orig_logits, np.asarray(line_map, dtype=np.int64), pass_logits)
            pass_logits = orig_logits
            if v1_probs_arr is not None:
                orig_probs = np.zeros(len(lines), dtype=np.float32)
                np.maximum.at(orig_probs, np.asarray(line_map, dtype=np.int64), v1_probs_arr)
                v1_probs_arr = orig_probs
                v1_spans_acc = [(line_map[a], line_map[b]) for a, b in v1_spans_acc if 0 <= a < len(line_map) and 0 <= b < len(line_map)]
        # Merge overlapping/adjacent spans cleanly
        merged_spans: list[tuple[int, int]] = []
        for a, b in sorted(v1_spans_acc):
            if merged_spans and a <= merged_spans[-1][1] + 1:
                merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], b))
            else:
                merged_spans.append((a, b))
        self._last_v1_probs = v1_probs_arr
        self._last_v1_spans = tuple(merged_spans)
        self._last_v1_cog = doc_cog
        self._last_win_peak_gap = win_peak_gap
        self._last_n_windows = max(1, n_wins)
        doc_abs = float(min(abs_ps)) if abs_ps else 1.0
        if doc_cog is not None:
            doc_safe = float(doc_cog["exists"] * doc_cog["is_closed"] * (1.0 - doc_cog["conflict_or_override"]))
        else:
            doc_safe = float(min(safe_ps)) if safe_ps else 0.0
        doc_esc = float(max(esc_ps)) if esc_ps else 0.0
        # Conservative worst-window miss probability per token-budget bin [10%, 20%, 30%, 50%]
        doc_brisk = np.max(np.stack(brisk_list, axis=0), axis=0).tolist() if brisk_list else None
        return pass_logits, doc_abs, doc_safe, doc_esc, tok_total, doc_brisk, best_doc_tau

    @torch.inference_mode()
    def score_document(
        self,
        query: str,
        lines: list[str],
        *,
        source: str = "",
        history: str = "",
        max_tokens: int | None = None,
        abstain_thresh: float = 0.55,
        keep_frac: float = 0.20,
        context_pad: int = 2,
        exit_layer: str | None = None,
        max_hops: int = 1,
        global_rerank: bool = False,
        full_line_scan: bool = False,
        hop_min_logit: float = 0.0,
        hop_peak_frac: float = 0.25,
        hop_rel_margin: float = 1.5,
        hop_max_anchors: int = 2,
        is_explicit_file_read: bool = False,
        intent_hits: int = 0,
    ) -> CompiledResult:
        if not self._resident_on_gpu:
            self.ensure_resident_on_gpu()
        eff_max_tokens = (
            int(max_tokens)
            if (max_tokens is not None and int(max_tokens) > 0)
            else int(getattr(self, "max_native_tokens", 8192))
        )
        requested_exit = (exit_layer or self.exit_layer).upper()
        active_exit = resolve_exit_name(requested_exit, list(self.heads_by_exit.keys()))

        _sync_device(self.device)
        t0 = time.perf_counter()

        n = len(lines)
        max_hops = max(1, int(max_hops))
        actual_exit = active_exit
        rerank_applied = False
        rerank_cand_count = 0
        windows_scored = 1

        # Determine whether global cross-window rerank is actually needed:
        # if tokenizer is available and the document fits in 1 window, run active_exit directly in 1 pass (never silently downgrade to fast_exit!).
        fast_ex = getattr(self, "fast_exit", "L16")
        deep_ex = getattr(self, "deep_exit", "L22")
        use_global_rerank = bool(
            global_rerank
            and fast_ex != deep_ex
            and (not getattr(self, "_is_v1_bundle", False))
            and fast_ex in self.heads_by_exit
            and deep_ex in self.heads_by_exit
            and n > 64
        )
        if use_global_rerank and getattr(self, "tokenizer", None) is not None:
            wl, _ = expand_long_lines(lines, max_line_chars=1200, max_chunks_per_line=(0 if full_line_scan else 16))
            pre_wins = build_sandwich_windows(query, wl, self.tokenizer, source=source, history=history, max_tokens=eff_max_tokens, max_line_chars=1200)
            windows_scored = max(1, len(pre_wins))
            if len(pre_wins) <= 1:
                use_global_rerank = False

        def _call_single_pass(q_in: str, ls_in: list[str], ex_in: str) -> tuple[np.ndarray, float, float, float, int, list[float] | None, float | None]:
            kw: dict[str, Any] = {"source": source, "max_tokens": eff_max_tokens, "exit_layer": ex_in}
            if history:
                kw["history"] = history
            if full_line_scan:
                kw["full_line_scan"] = True
            return self._score_single_pass(q_in, ls_in, **kw)

        if use_global_rerank:
            # Stage 1: L16 high-recall coarse scan across all windows
            coarse_logits, doc_abs, doc_safe, doc_esc, total_toks, doc_brisk, doc_tau = _call_single_pass(query, lines, fast_ex)
            merged = coarse_logits.copy()
            actual_exit = fast_ex
            windows_scored = max(windows_scored, max(1, int(math.ceil(total_toks / max(eff_max_tokens, 1)))))
            # Only trigger Stage 2 global L22 rerank when doc actually spanned multiple windows (total_toks > eff_max_tokens)
            if total_toks > eff_max_tokens and doc_abs < abstain_thresh:
                # Score-priority candidate packing (position-independent!):
                # 1) Reserve top anchors in strict descending L16 score order + spatial window quotas so head/mid/tail evidence ALWAYS fits.
                # 2) Preserve nearest preceding structural/section header line (within 20 lines) so L22 never loses block context.
                # 3) Expand +/-1..3 neighbor context ONLY with remaining char budget.
                # 4) Sort selected lines by original line number for coherent L22 global rerank.
                max_pack_chars = max(1024, int(eff_max_tokens * 2.8))
                k_cand = min(n, max(80, int(round(n * 0.28))))
                rank_order = np.argsort(-coarse_logits).tolist()
                selected: set[int] = set()
                used_chars = 0

                def _try_add(idx_i: int) -> bool:
                    nonlocal used_chars
                    if idx_i in selected or idx_i < 0 or idx_i >= n:
                        return False
                    cost = min(len(lines[idx_i]), 1200) + 18  # +18 overhead headroom for gap markers/newlines
                    if used_chars + cost > max_pack_chars and selected:
                        return False
                    selected.add(idx_i)
                    used_chars += cost
                    return True

                def _is_struct_header(ln_s: str) -> bool:
                    s = ln_s.strip()
                    if not s or len(s) > 160:
                        return False
                    if s.startswith(("def ", "async def ", "class ", "fn ", "pub fn ", "func ", "function ", "struct ", "impl ", "diff --git ", "@@ ", "### ", "## ", "# ", "=== ")):
                        return True
                    # Block/section banner ending with ':' (e.g. "NEEDLES (...):", "ERRORS:", "SECTION 1:")
                    if s.endswith(":") and len(s) <= 96 and s[0].isupper():
                        return True
                    return False

                # 1a. Guarantee global top anchors first (strict descending L16 score)
                anchors_locked: list[int] = []
                for idx_i in rank_order[:k_cand]:
                    if _try_add(idx_i):
                        anchors_locked.append(idx_i)
                    elif used_chars >= max_pack_chars - 64:
                        break

                # 1b. Guarantee spatial segment quota (up to 2 strong anchors per segment) if budget remains
                n_segs = max(2, min(8, n // 200))
                top_score = float(coarse_logits[rank_order[0]]) if rank_order else 0.0
                seg_sz = max(1, (n + n_segs - 1) // n_segs)
                for s_i in range(n_segs):
                    lo = s_i * seg_sz
                    hi = min(n, (s_i + 1) * seg_sz)
                    if lo >= hi:
                        continue
                    seg_top = np.argsort(-coarse_logits[lo:hi])[:2]
                    for rel_j in seg_top:
                        g_idx = lo + int(rel_j)
                        if float(coarse_logits[g_idx]) >= max(0.0, top_score - 2.5):
                            if _try_add(g_idx):
                                anchors_locked.append(g_idx)

                # 1c. Preserve nearest preceding structural/section header within 20 lines of locked anchors
                for a_idx in anchors_locked:
                    if used_chars >= max_pack_chars - 64:
                        break
                    for back in range(1, min(21, a_idx + 1)):
                        if _is_struct_header(lines[a_idx - back]):
                            _try_add(a_idx - back)
                            break

                # 2. Adaptive context expansion (radius 1 -> 2 -> 3) around locked anchors in descending score order
                for rad in (1, 2, 3):
                    if used_chars >= max_pack_chars - 64:
                        break
                    for a_idx in anchors_locked:
                        _try_add(a_idx - rad)
                        _try_add(a_idx + rad)

                cand_set = sorted(selected)
                packed_lines: list[str] = []
                packed_map: list[int] = []  # -1 for gap marker lines
                prev_idx = -1
                for idx_i in cand_set:
                    if prev_idx >= 0 and idx_i > prev_idx + 1:
                        packed_lines.append(f"… [lines {prev_idx + 2}-{idx_i}]")
                        packed_map.append(-1)
                    packed_lines.append(lines[idx_i])
                    packed_map.append(idx_i)
                    prev_idx = idx_i

                if packed_lines:
                    rr_logits, rr_abs, rr_safe, rr_esc, rr_toks, rr_brisk, rr_tau = _call_single_pass(query, packed_lines, deep_ex)
                    total_toks += rr_toks
                    windows_scored += max(1, int(math.ceil(rr_toks / max(eff_max_tokens, 1))))
                    # Confidence-collapse guard: if detached deep packing drops peak >2.5 logits below fast, keep fast honestly
                    rr_cand_vals = [float(rr_logits[pi]) for pi, orig_i in enumerate(packed_map) if orig_i >= 0]
                    rr_top = max(rr_cand_vals) if rr_cand_vals else -1e9
                    coarse_top = float(np.max(coarse_logits)) if n > 0 else -1e9
                    if rr_top >= coarse_top - 2.5:
                        actual_exit = deep_ex
                        rerank_applied = True
                        rerank_cand_count = len(cand_set)
                        # Preserve relative L16 ordering among non-reranked lines cleanly shifted below reranked minimum
                        reranked_mask = np.zeros(n, dtype=bool)
                        for orig_i in cand_set:
                            reranked_mask[orig_i] = True
                        rr_min = float(np.min(rr_logits))
                        if not np.all(reranked_mask):
                            non_cand_max = float(np.max(coarse_logits[~reranked_mask]))
                            shift = max(0.0, non_cand_max - (rr_min - 1.0))
                            merged = coarse_logits.astype(np.float32, copy=True) - shift
                        else:
                            merged = coarse_logits.astype(np.float32, copy=True)
                        for pi, orig_i in enumerate(packed_map):
                            if orig_i >= 0:
                                merged[orig_i] = float(rr_logits[pi])
                        doc_abs = min(doc_abs, rr_abs)
                        doc_safe = rr_safe
                        doc_esc = rr_esc
                        if rr_tau is not None:
                            doc_tau = rr_tau
                        if rr_brisk is not None:
                            doc_brisk = rr_brisk
        else:
            merged, doc_abs, doc_safe, doc_esc, total_toks, doc_brisk, doc_tau = _call_single_pass(query, lines, active_exit)
            actual_exit = active_exit
            windows_scored = max(windows_scored, max(1, int(math.ceil(total_toks / max(eff_max_tokens, 1)))))
        v1_probs = getattr(self, "_last_v1_probs", None)
        v1_spans = getattr(self, "_last_v1_spans", ())
        v1_cog_agg: dict[str, float] | None = (
            dict(getattr(self, "_last_v1_cog")) if isinstance(getattr(self, "_last_v1_cog", None), dict) else None
        )
        win_peak_gap_agg = float(getattr(self, "_last_win_peak_gap", 0.0))
        base_n_windows = int(getattr(self, "_last_n_windows", 1))
        hops_used = 1

        if max_hops > 1 and doc_abs < abstain_thresh and n > 0:
            hop1_top = float(np.max(merged))
            eff_min_logit = max(hop_min_logit, hop_peak_frac * hop1_top)
            seen_anchors: set[int] = set()
            frontier_idx = select_hop_anchors(
                merged,
                lines,
                seen_anchors,
                min_logit=hop_min_logit,
                rel_margin=hop_rel_margin,
                max_anchors=hop_max_anchors,
            )
            seen_anchors.update(frontier_idx)
            while frontier_idx and hops_used < max_hops:
                hop_query = build_hop_query(query, [lines[i] for i in frontier_idx])
                hop_logits, hop_abs, hop_safe, hop_esc, hop_toks, hop_brisk, _ = _call_single_pass(
                    hop_query, lines, active_exit
                )
                total_toks += hop_toks
                hops_used += 1
                merged = np.maximum(merged, hop_logits)
                hop_vp = getattr(self, "_last_v1_probs", None)
                if v1_probs is not None and hop_vp is not None and len(hop_vp) == len(v1_probs):
                    v1_probs = np.maximum(v1_probs, hop_vp)
                hop_vs = getattr(self, "_last_v1_spans", None)
                if hop_vs:
                    raw_sp = sorted(set((v1_spans or ()) + tuple(hop_vs)))
                    m_sp: list[tuple[int, int]] = []
                    for sa, sb in raw_sp:
                        if m_sp and sa <= m_sp[-1][1] + 1:
                            m_sp[-1] = (m_sp[-1][0], max(m_sp[-1][1], sb))
                        else:
                            m_sp.append((sa, sb))
                    v1_spans = tuple(m_sp)
                hop_cog = getattr(self, "_last_v1_cog", None)
                if v1_cog_agg is not None and isinstance(hop_cog, dict):
                    def _cf_val(d: dict[str, Any]) -> float:
                        if "conflict_or_override" in d:
                            return float(d["conflict_or_override"])
                        return max(float(d.get("override_risk", 0.0)), float(d.get("has_conflict", 0.0)))

                    v1_cog_agg["exists"] = max(float(v1_cog_agg.get("exists", 0.0)), float(hop_cog.get("exists", 0.0)))
                    v1_cog_agg["is_closed"] = min(float(v1_cog_agg.get("is_closed", 1.0)), float(hop_cog.get("is_closed", 1.0)))
                    v1_cog_agg["conflict_or_override"] = max(_cf_val(v1_cog_agg), _cf_val(hop_cog))
                win_peak_gap_agg = max(win_peak_gap_agg, float(getattr(self, "_last_win_peak_gap", 0.0)))
                doc_abs = min(doc_abs, hop_abs)
                if v1_cog_agg is not None:
                    agg_cf = (
                        float(v1_cog_agg["conflict_or_override"])
                        if "conflict_or_override" in v1_cog_agg
                        else max(float(v1_cog_agg.get("override_risk", 0.0)), float(v1_cog_agg.get("has_conflict", 0.0)))
                    )
                    doc_safe = float(
                        float(v1_cog_agg.get("exists", 0.0))
                        * float(v1_cog_agg.get("is_closed", 1.0))
                        * (1.0 - agg_cf)
                    )
                else:
                    doc_safe = max(doc_safe, hop_safe)
                doc_esc = max(doc_esc, hop_esc)
                if hop_brisk is not None and doc_brisk is not None:
                    doc_brisk = [min(a, b) for a, b in zip(doc_brisk, hop_brisk)]
                frontier_idx = select_hop_anchors(
                    hop_logits,
                    lines,
                    seen_anchors,
                    min_logit=eff_min_logit,
                    rel_margin=hop_rel_margin,
                    max_anchors=hop_max_anchors,
                )
                seen_anchors.update(frontier_idx)

        _sync_device(self.device)
        ms = (time.perf_counter() - t0) * 1000.0
        windows_scored = max(windows_scored, base_n_windows)

        policy = self.policy_by_exit.get(actual_exit, self.policy_by_exit.get(active_exit, self.policy))
        crc_lam = getattr(self, "crc_lambda", None)
        v1_cog: dict[str, float] | None = v1_cog_agg
        safety_pol: ExpectileSafetyPolicy | None = getattr(self, "safety_policy", None)
        if v1_cog is not None and safety_pol is not None and n > 0:
            doc_chars = sum(len(ln) + 1 for ln in lines)
            tel = extract_policy_telemetry(
                merged,
                v1_cog,
                n_lines=n,
                doc_chars=doc_chars,
                budget_chars=max(1, int(doc_chars * keep_frac)),
                n_windows=base_n_windows,
                win_peak_gap=win_peak_gap_agg,
            )
            r_mode, _ = safety_pol.route(
                tel,
                v1_cog,
                is_explicit_file_read=is_explicit_file_read,
                intent_hits=intent_hits,
            )
            if r_mode == "NO_MATCH":
                mode = "ABSTAIN"
                kept = []
            else:
                mode = r_mode
                k = max(1, int(round(n * keep_frac)))
                top = np.argsort(-merged)[:k].tolist()
                kept = sorted({j for i in top for j in range(max(0, i - context_pad), min(n, i + context_pad + 1))})
        elif v1_cog is not None and n > 0:
            # Conservative cognitive guardrail fallback when no Expectile policy is attached yet
            if v1_cog["exists"] < 0.15:
                mode = "ABSTAIN"
                kept = []
            else:
                k = max(1, int(round(n * keep_frac)))
                top = np.argsort(-merged)[:k].tolist()
                kept = sorted({j for i in top for j in range(max(0, i - context_pad), min(n, i + context_pad + 1))})
                v1_cf = (
                    float(v1_cog["conflict_or_override"])
                    if "conflict_or_override" in v1_cog
                    else max(float(v1_cog.get("override_risk", 0.0)), float(v1_cog.get("has_conflict", 0.0)))
                )
                safe_cog = (
                    float(v1_cog.get("exists", 0.0)) >= 0.55
                    and float(v1_cog.get("is_closed", 0.0)) >= 0.50
                    and v1_cf <= 0.35
                )
                if safe_cog and v1_probs is not None and crc_lam is not None and crc_lam > 0.0:
                    tok_w = np.asarray([max(1.0, len(ln) / 4.0) for ln in lines], dtype=np.float64)
                    c_req = float(tok_w[v1_probs >= crc_lam].sum())
                    mode = "SAFE_FOLD" if c_req <= float(tok_w.sum()) * keep_frac else "FOCUS_MAP"
                else:
                    mode = "FOCUS_MAP"
        elif doc_abs >= abstain_thresh:
            mode = "ABSTAIN"
            kept = []
        else:
            k = max(1, int(round(n * keep_frac)))
            top = np.argsort(-merged)[:k].tolist()
            kept = sorted({j for i in top for j in range(max(0, i - context_pad), min(n, i + context_pad + 1))})
            mode = "SAFE_FOLD" if _eval_expectile_policy(policy, merged, doc_abs, doc_safe) else "FOCUS_MAP"

        return CompiledResult(
            mode=mode,
            line_logits=merged,
            abstain_prob=doc_abs,
            safe_fold_prob=doc_safe,
            escalate_deep_prob=doc_esc,
            kept_indices=kept,
            ms=ms,
            hops_used=hops_used,
            input_tokens=total_toks,
            exit_layer=actual_exit,
            budget_risk_probs=doc_brisk,
            requested_exit_layer=requested_exit,
            rerank_applied=rerank_applied,
            windows_scored=windows_scored,
            rerank_candidate_count=rerank_cand_count,
            doc_threshold=doc_tau,
            line_probs=v1_probs,
            spans=v1_spans,
            conformal_threshold=crc_lam,
            cognitive_probs=v1_cog,
        )


class FoveaNF4Engine(_FoveaBaseEngine):
    """Self-contained NF4 inference engine (Triton W4A8 on CUDA SM>=7.5; pure-PyTorch NF4 everywhere else)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        exit_layer: str = "L22",
        device: str = "auto",
        dtype: str = "auto",
        use_w4a8: bool | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.exit_layer = exit_layer.upper()
        self.device = resolve_device(device)
        self.packed_checkpoint = True

        # Check Triton W4A8 eligibility before choosing dtype (Triton W4A8 kernels emit FP16)
        want_w4a8 = w4.can_use_w4a8(self.device) if use_w4a8 is None else (bool(use_w4a8) and w4.can_use_w4a8(self.device))
        self.dtype = resolve_dtype(self.device, dtype, prefer_fp16=want_w4a8)
        if self.dtype != torch.float16:
            want_w4a8 = False
        self._use_triton_fp16 = w4.can_use_triton_nf4(self.device) and self.dtype == torch.float16

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True, local_files_only=True)
        self._bundle_v1_format = is_fovea_bundle_v1(self.model_dir)
        self._backbone_format = "nf4_legacy"
        if self._bundle_v1_format:
            manifest = read_manifest_v1(self.model_dir)
            self._backbone_format = str(manifest.get("backbone_format", "nf4_packed"))
            hf_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
            self.meta = manifest
            self.hidden_size = int(hf_cfg["hidden_size"])
            self.intermediate_size = int(hf_cfg["intermediate_size"])
            self.num_heads = int(hf_cfg["num_attention_heads"])
            self.num_kv_heads = int(hf_cfg.get("num_key_value_heads", self.num_heads))
            self.head_dim = int(hf_cfg.get("head_dim") or (self.hidden_size // self.num_heads))
            self.rms_norm_eps = float(hf_cfg.get("rms_norm_eps", 1e-5))
            rp = hf_cfg.get("rope_parameters") or {}
            self.rope_theta = float(hf_cfg.get("rope_theta") or rp.get("rope_theta") or 10000.0)
            self.fp16_down_layers = set(int(x) for x in manifest.get("fp16_down_layers", []))
            self.num_layers = int(hf_cfg["num_hidden_layers"])
            self._load_heads()
            self.num_active_layers = self.num_layers
            default_bb = "backbone_int8.safetensors" if self._backbone_format == "int8_w8a8" else "backbone_nf4.safetensors"
            self._packed_file = self.model_dir / str(manifest.get("backbone_file", default_bb))
            self.int8_embed: Any = SafeOpenInt8Embedding(self.model_dir / str(manifest.get("embed_file", "embed_int8.safetensors")))
        else:
            self.meta = json.loads((self.model_dir / "pack_meta.json").read_text(encoding="utf-8"))
            self.hidden_size = int(self.meta["hidden_size"])
            self.intermediate_size = int(self.meta["intermediate_size"])
            self.num_heads = int(self.meta["num_attention_heads"])
            self.num_kv_heads = int(self.meta["num_key_value_heads"])
            self.head_dim = int(self.meta["head_dim"])
            self.rms_norm_eps = float(self.meta["rms_norm_eps"])
            self.rope_theta = float(self.meta["rope_theta"])
            self.fp16_down_layers = set(int(x) for x in self.meta.get("fp16_down_layers", [1, 19, 21]))
            self.num_layers = int(self.meta["num_layers"])
            self._load_heads()
            self.num_active_layers = self.fast_exit_idx if self.exit_layer == self.fast_exit and self.fast_exit != self.deep_exit else self.num_layers
            self._packed_file = self.model_dir / "model_nf4_packed.safetensors"
            self.int8_embed = MmapInt8Embedding(self._packed_file)
        self.layers: list[_PackedDecoderLayer] = []
        self.norm: _FastRMSNorm | None = None
        self._resident_on_gpu = False
        self.offload_count = 0
        self.last_wake_ms = 0.0

        self.inv_freq: torch.Tensor | None = self._make_inv_freq()

        self._load_layers_to_device()

        l0 = self.layers[0]
        sample_lins = [l0.self_attn.qkv_proj, l0.self_attn.o_proj, l0.mlp.gate_up_proj, l0.mlp.down_proj]
        if self._backbone_format == "int8_w8a8":
            int_mm_ok = want_w4a8 and w4.can_use_w4a8(self.device) and all(
                ln is not None and (ln.in_features % 8 == 0) and (ln.out_features % 8 == 0) for ln in sample_lins
            )
            self.use_w4a8 = int_mm_ok
            self._use_triton_fp16 = False
            if self.use_w4a8:
                self.compute_kernel = "triton_w8a8_int_mm"
            else:
                dtag = str(self.dtype).replace("torch.", "")
                self.compute_kernel = f"torch_w8a8_{dtag}"
        else:
            self.use_w4a8 = want_w4a8 and all(w4.can_use_w4a8(self.device, ln) for ln in sample_lins)
            self._use_triton_fp16 = self._use_triton_fp16 and all(w4.can_use_triton_nf4(self.device, ln) for ln in sample_lins)
            if not self._use_triton_fp16:
                for lay in self.layers:
                    for ln in (lay.self_attn.qkv_proj, lay.self_attn.o_proj, lay.mlp.gate_up_proj, lay.mlp.down_proj):
                        if ln is not None:
                            ln.use_triton_fp16 = False
            if self.use_w4a8:
                self.compute_kernel = "triton_w4a8_int_mm"
            elif self._use_triton_fp16:
                self.compute_kernel = "triton_nf4_fp16"
            else:
                dtag = str(self.dtype).replace("torch.", "")
                self.compute_kernel = f"torch_nf4_{dtag}"

        _sync_device(self.device)
        self.load_time_s = time.perf_counter() - t0
        self.static_vram_mb = _device_vram_mb(self.device)

    def _load_layers_to_device(self) -> None:
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        self.layers = []
        self.norm = None

        with safe_open(str(self._packed_file), framework="pt", device="cpu") as reader:
            all_keys = list(reader.keys())
            is_w8a8 = getattr(self, "_backbone_format", "") == "int8_w8a8"
            is_v1_nf4 = (not is_w8a8) and (bool(getattr(self, "_bundle_v1_format", False)) or ("nf4.quant_map" in all_keys))
            qs_by_pfx: dict[str, list[str]] = {}
            q_meta_v1: dict[str, dict[str, Any]] = {}
            shared_qmap: torch.Tensor | None = None
            shared_nqmap: torch.Tensor | None = None
            if is_v1_nf4:
                meta_dict = reader.metadata() or {}
                q_meta_v1 = json.loads(meta_dict["nf4_layers"])
                shared_qmap = reader.get_tensor("nf4.quant_map").view(-1).float().to(self.device)
                shared_nqmap = reader.get_tensor("nf4.nested_quant_map").view(-1).float().to(self.device)
            elif not is_w8a8:
                for k in all_keys:
                    if ".qs." in k:
                        pfx = k.split(".qs.", 1)[0]
                        qs_by_pfx.setdefault(pfx, []).append(k)

            total_layers = int(getattr(self, "num_layers", self.meta.get("num_layers", 22)))
            if self.num_active_layers >= total_layers and "norm.weight" in all_keys:
                self.norm = _FastRMSNorm(reader.get_tensor("norm.weight").to(device=self.device, dtype=self.dtype), self.rms_norm_eps)

            def _load_lin(pfx_name: str, in_f: int, out_f: int) -> PackedNF4Linear | PackedInt8Linear:
                if is_w8a8:
                    return PackedInt8Linear.from_bundle_w8a8(reader, pfx_name, self.device)
                if is_v1_nf4:
                    assert shared_qmap is not None and shared_nqmap is not None
                    return PackedNF4Linear.from_bundle_v1(
                        reader, q_meta_v1[pfx_name], pfx_name, shared_qmap, shared_nqmap, self.device, use_triton_fp16=self._use_triton_fp16
                    )
                return PackedNF4Linear.from_reader(
                    reader, qs_by_pfx[pfx_name], pfx_name, in_f, out_f, self.device, use_triton_fp16=self._use_triton_fp16
                )

            for i in range(self.num_active_layers):
                pfx = f"layers.{i}"
                attn = _PackedAttention()
                mlp = _PackedMLP()
                attn.qkv_proj = _load_lin(f"{pfx}.self_attn.qkv_proj", self.hidden_size, q_dim + 2 * kv_dim)
                attn.o_proj = _load_lin(f"{pfx}.self_attn.o_proj", q_dim, self.hidden_size)
                mlp.gate_up_proj = _load_lin(f"{pfx}.mlp.gate_up_proj", self.hidden_size, 2 * self.intermediate_size)
                mlp.down_proj = _load_lin(f"{pfx}.mlp.down_proj", self.intermediate_size, self.hidden_size)
                lay = _PackedDecoderLayer(
                    _FastRMSNorm(reader.get_tensor(f"{pfx}.input_layernorm.weight").to(device=self.device, dtype=self.dtype), self.rms_norm_eps),
                    _FastRMSNorm(reader.get_tensor(f"{pfx}.post_attention_layernorm.weight").to(device=self.device, dtype=self.dtype), self.rms_norm_eps),
                    attn,
                    mlp,
                )
                self.layers.append(lay)
        self._resident_on_gpu = True

    def _make_inv_freq(self) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.int64, device=self.device).float() / self.head_dim)
        )

    def offload_resident_to_cpu(self) -> float:
        """Release resident GPU weights while idle (0 MB GPU weights, reloaded from OS page cache on wake)."""
        if self.device.split(":", 1)[0] not in ("cuda", "mps", "xpu") or not self._resident_on_gpu:
            return 0.0
        t0 = time.perf_counter()
        self.layers.clear()
        self.norm = None
        self.inv_freq = None
        w4._NF4_LUT_CACHE.clear()
        for h in self.heads_by_exit.values():
            h.to("cpu")
        self._resident_on_gpu = False
        self.offload_count += 1
        gc.collect()
        _empty_device_cache(self.device)
        _trim_host_ram()
        return (time.perf_counter() - t0) * 1000.0

    def ensure_resident_on_gpu(self) -> float:
        """Reload packed NF4 weights from OS page cache to accelerator."""
        if self.device.split(":", 1)[0] not in ("cuda", "mps", "xpu") or self._resident_on_gpu:
            return 0.0
        t0 = time.perf_counter()
        self.inv_freq = self._make_inv_freq()
        self._load_layers_to_device()
        for h in self.heads_by_exit.values():
            h.to(self.device)
        _sync_device(self.device)
        self.last_wake_ms = (time.perf_counter() - t0) * 1000.0
        return self.last_wake_ms

    def _compute_rope(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.inv_freq is None:
            self.inv_freq = self._make_inv_freq()
        pos = torch.arange(0, seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(self.dtype).unsqueeze(0).unsqueeze(0), emb.sin().to(self.dtype).unsqueeze(0).unsqueeze(0)

    @torch.inference_mode()
    def _forward_window(
        self,
        win: PromptWindow,
        *,
        exit_layer: str | None = None,
        layout5: np.ndarray | None = None,
    ):
        if not self._resident_on_gpu:
            self.ensure_resident_on_gpu()
        active_exit = resolve_exit_name((exit_layer or self.exit_layer).upper(), list(self.heads_by_exit.keys()))
        auto_mode = (
            active_exit == "AUTO"
            and self.fast_exit != self.deep_exit
            and self.fast_exit in self.heads_by_exit
            and self.deep_exit in self.heads_by_exit
            and len(self.layers) >= self.fast_exit_idx
        )
        if not auto_mode and active_exit not in self.heads_by_exit:
            active_exit = self.deep_exit
        target_layers = self.fast_exit_idx if (not auto_mode and active_exit == self.fast_exit and self.fast_exit != self.deep_exit) else len(self.layers)

        seq_len = len(win.input_ids)
        ids_cpu = torch.tensor([win.input_ids], dtype=torch.long, device="cpu")
        hidden_states = self.int8_embed.embed_to_device(ids_cpu, self.device, self.dtype)
        cos, sin = self._compute_rope(seq_len)

        use_w4a8 = self.use_w4a8 and self.device.startswith("cuda") and seq_len >= w4.W4A8_MIN_M
        tiles = w4.tile_bounds(seq_len, w4.W4A8_M_TILE) if use_w4a8 else [(i, min(i + 2048, seq_len)) for i in range(0, seq_len, 2048)]
        max_mt = max(m1 - m0 for m0, m1 in tiles)
        swiglu_tmp = (
            torch.empty((max_mt, self.intermediate_size), device=self.device, dtype=self.dtype)
            if use_w4a8
            else None
        )
        mid_i8_tmp = (
            torch.empty((max_mt, self.intermediate_size), device=self.device, dtype=torch.int8)
            if use_w4a8
            else None
        )
        smid_tmp = (
            torch.empty((max_mt,), device=self.device, dtype=torch.float32)
            if use_w4a8
            else None
        )

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        eval_heads_list = [self.heads_by_exit[self.fast_exit], self.heads_by_exit[self.deep_exit]] if auto_mode else [self.heads_by_exit[active_exit]]
        want_aux = {int(x) for h in eval_heads_list for x in (getattr(h.cfg, "aux_layers", None) or [])}
        want_v1_aux = {
            int(x) for h in eval_heads_list if isinstance(h, FoveaV1Head) for x in (getattr(h.cfg, "aux_layers", None) or [])
        }
        want_attn = {
            int(x) for h in eval_heads_list if getattr(h.cfg, "attn_dim", 0) > 0 for x in (getattr(h.cfg, "attn_layers", None) or [])
        }
        idx_t = torch.tensor(win.line_end_pos, dtype=torch.long, device=self.device) if (want_aux - want_v1_aux) else None
        aux_buf: dict[int, torch.Tensor] = {}
        v1_aux_buf: dict[int, torch.Tensor] = {}
        attn_feats_by_layer: dict[int, torch.Tensor] = {}
        tok_idx_t: torch.Tensor | None = None
        line_ids_t: torch.Tensor | None = None
        n_win_lines = len(win.line_end_pos)
        if want_attn:
            tok_pos_list: list[int] = []
            line_id_list: list[int] = []
            for li_idx, rels in enumerate(win.line_rel_toks):
                if rels:
                    for r in rels:
                        ap = win.doc_start + r
                        if 0 <= ap <= win.dec_pos:
                            tok_pos_list.append(ap)
                            line_id_list.append(li_idx)
                else:
                    tok_pos_list.append(int(win.line_end_pos[li_idx]))
                    line_id_list.append(li_idx)
            tok_idx_t = torch.tensor(tok_pos_list, dtype=torch.long, device=self.device)
            line_ids_t = torch.tensor(line_id_list, dtype=torch.long, device=self.device)

        def _score_heads(h_mod: Any, hs_seq: torch.Tensor) -> Any:
            if isinstance(h_mod, FoveaV1Head):
                lf_t = torch.from_numpy(layout5).to(self.device) if layout5 is not None else None
                v1_aux = None
                if h_mod.cfg.aux_layers:
                    missing_aux = [int(li) for li in h_mod.cfg.aux_layers if int(li) not in v1_aux_buf]
                    if missing_aux:
                        raise RuntimeError(
                            f"Missing aux_layers {missing_aux} (captured={sorted(v1_aux_buf)}, active_layers={target_layers})"
                        )
                    v1_aux = [v1_aux_buf[int(li)] for li in h_mod.cfg.aux_layers]
                return h_mod.forward_from_sequence(
                    hs_seq,
                    win.line_end_pos,
                    win.line_rel_toks,
                    win.doc_start,
                    win.dec_pos,
                    layout_feats=lf_t,
                    aux_hs_seq=v1_aux,
                    query_start=win.query_start,
                    query_end=win.query_end,
                    window_idx=win.window_idx,
                    total_windows=win.total_windows,
                    doc_n_lines=win.doc_n_lines,
                    line_start=win.line_start,
                )
            h_aux = (
                [aux_buf[li] for li in h_mod.cfg.aux_layers if li in aux_buf]
                if getattr(h_mod.cfg, "aux_layers", None)
                else None
            )
            h_attn: torch.Tensor | None = None
            if getattr(h_mod.cfg, "attn_dim", 0) > 0 and getattr(h_mod.cfg, "attn_layers", None):
                ord_a = [attn_feats_by_layer[li] for li in h_mod.cfg.attn_layers if li in attn_feats_by_layer]
                if len(ord_a) == len(h_mod.cfg.attn_layers):
                    h_attn = torch.cat(ord_a, dim=-1)
            sf_t: torch.Tensor | None = None
            if getattr(h_mod.cfg, "struct_feat_dim", 0) > 0 and getattr(win, "line_struct_feats", None) is not None:
                sf_t = torch.tensor(win.line_struct_feats, dtype=torch.float32, device=self.device)
            return h_mod.forward_from_sequence(
                hs_seq, win.line_end_pos, win.line_rel_toks, win.doc_start, win.dec_pos, h_attn,
                aux_h_lines=h_aux, struct_feats=sf_t,
            )

        for phys_idx in range(target_layers):
            layer = self.layers[phys_idx]
            attn = layer.self_attn
            mlp = layer.mlp
            assert attn.qkv_proj is not None and attn.o_proj is not None
            assert mlp.gate_up_proj is not None and mlp.down_proj is not None
            hs_2d = hidden_states.view(seq_len, self.hidden_size)

            if use_w4a8:
                x_i8, sx = w4.fused_rms_norm_quant_i8(
                    hs_2d, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon
                )
                w_qkv, sw_qkv = _get_i8_weights(attn.qkv_proj)
                if len(tiles) == 1:
                    c_qkv = torch._int_mm(x_i8, w_qkv.t())
                    q, k, v = w4.fused_dequant_qkv_rope_bmhd(
                        c_qkv, sx, sw_qkv, cos, sin, self.num_heads, self.num_kv_heads, self.head_dim
                    )
                    del c_qkv
                else:
                    # Sequence-tiled W4A8 QKV: caps c_qkv int32 scratch to ~33 MB even at 32K!
                    q = torch.empty((1, self.num_heads, seq_len, self.head_dim), device=self.device, dtype=torch.float16)
                    k = torch.empty((1, self.num_kv_heads, seq_len, self.head_dim), device=self.device, dtype=torch.float16)
                    v = torch.empty((1, self.num_kv_heads, seq_len, self.head_dim), device=self.device, dtype=torch.float16)
                    for m0, m1 in tiles:
                        c_t = torch._int_mm(x_i8[m0:m1], w_qkv.t())
                        qt, kt, vt = w4.fused_dequant_qkv_rope_bmhd(
                            c_t, sx[m0:m1], sw_qkv, cos[:, :, m0:m1, :].contiguous(), sin[:, :, m0:m1, :].contiguous(),
                            self.num_heads, self.num_kv_heads, self.head_dim,
                        )
                        q[:, :, m0:m1, :] = qt
                        k[:, :, m0:m1, :] = kt
                        v[:, :, m0:m1, :] = vt
                        del c_t, qt, kt, vt
                del x_i8, w_qkv, sx, sw_qkv
            else:
                w_qkv_fp = attn.qkv_proj.dequantize(self.dtype)
                if len(tiles) == 1:
                    h = layer.input_layernorm(hidden_states)
                    qkv = F.linear(h, w_qkv_fp)
                    del h
                    q = qkv[..., :q_dim].view(1, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                    k = qkv[..., q_dim : q_dim + kv_dim].view(1, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                    v = qkv[..., q_dim + kv_dim :].view(1, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                    del qkv
                    q = _apply_rope_single(q, cos, sin)
                    k = _apply_rope_single(k, cos, sin)
                else:
                    q = torch.empty((1, self.num_heads, seq_len, self.head_dim), device=self.device, dtype=self.dtype)
                    k = torch.empty((1, self.num_kv_heads, seq_len, self.head_dim), device=self.device, dtype=self.dtype)
                    v = torch.empty((1, self.num_kv_heads, seq_len, self.head_dim), device=self.device, dtype=self.dtype)
                    for m0, m1 in tiles:
                        ht = layer.input_layernorm(hidden_states[:, m0:m1, :])
                        qkvt = F.linear(ht, w_qkv_fp)
                        qt = qkvt[..., :q_dim].view(1, m1 - m0, self.num_heads, self.head_dim).transpose(1, 2)
                        kt = qkvt[..., q_dim : q_dim + kv_dim].view(1, m1 - m0, self.num_kv_heads, self.head_dim).transpose(1, 2)
                        vt = qkvt[..., q_dim + kv_dim :].view(1, m1 - m0, self.num_kv_heads, self.head_dim).transpose(1, 2)
                        q[:, :, m0:m1, :] = _apply_rope_single(qt, cos[:, :, m0:m1, :], sin[:, :, m0:m1, :])
                        k[:, :, m0:m1, :] = _apply_rope_single(kt, cos[:, :, m0:m1, :], sin[:, :, m0:m1, :])
                        v[:, :, m0:m1, :] = vt
                        del ht, qkvt, qt, kt, vt
                del w_qkv_fp

            # Inline O(L) probe-attention reduction per layer: ZERO K-tensor cloning & <0.1 MB peak extra VRAM!
            if (phys_idx + 1) in want_attn and tok_idx_t is not None and line_ids_t is not None:
                attn_feats_by_layer[phys_idx + 1] = compute_layer_probe_line_feats(
                    q[0, :, win.dec_pos : win.dec_pos + 1, :],
                    k[0, :, : win.dec_pos + 1, :],
                    tok_idx_t,
                    line_ids_t,
                    n_win_lines,
                )
            bidir_from = int(getattr(self, "bidir_from_layer", 0) or 0)
            layer_is_causal = not (bidir_from > 0 and (phys_idx + 1) >= bidir_from)
            # Guard long CUDA sequences against silent O(L^2) Math-SDPA fallback
            sdpa_ctx = None
            if self.device.startswith("cuda") and seq_len > 4096 and hasattr(torch.nn, "attention"):
                from torch.nn.attention import SDPBackend, sdpa_kernel
                backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
                if hasattr(SDPBackend, "CUDNN_ATTENTION"):
                    backends.insert(0, SDPBackend.CUDNN_ATTENTION)
                sdpa_ctx = sdpa_kernel(backends)
            if sdpa_ctx is not None:
                sdpa_ctx.__enter__()
            try:
                try:
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=layer_is_causal, enable_gqa=True)
                except (TypeError, RuntimeError):
                    rep = self.num_heads // self.num_kv_heads
                    if seq_len >= 8192 and rep > 1:
                        out = torch.empty_like(q)
                        for g in range(self.num_kv_heads):
                            out[:, g * rep : (g + 1) * rep] = F.scaled_dot_product_attention(
                                q[:, g * rep : (g + 1) * rep],
                                k[:, g : g + 1].expand(-1, rep, -1, -1),
                                v[:, g : g + 1].expand(-1, rep, -1, -1),
                                is_causal=layer_is_causal,
                            )
                    else:
                        out = F.scaled_dot_product_attention(
                            q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=layer_is_causal
                        )
            finally:
                if sdpa_ctx is not None:
                    sdpa_ctx.__exit__(None, None, None)
            del q, k, v

            if use_w4a8:
                o_2d = out.transpose(1, 2).contiguous().view(seq_len, q_dim)
                del out
                o_i8, so = w4.quant_row_i8(o_2d)
                del o_2d
                w_o, sw_o = _get_i8_weights(attn.o_proj)
                for m0, m1 in tiles:
                    c_o = torch._int_mm(o_i8[m0:m1], w_o.t())
                    w4.fused_dequant_add_residual(c_o, so[m0:m1], sw_o, hs_2d[m0:m1])
                    del c_o
                del o_i8, so, w_o, sw_o

                h2_i8, sh2 = w4.fused_rms_norm_quant_i8(
                    hs_2d, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.variance_epsilon
                )
                w_gu, sw_gu = _get_i8_weights(mlp.gate_up_proj)
                assert swiglu_tmp is not None and mid_i8_tmp is not None and smid_tmp is not None
                if phys_idx in self.fp16_down_layers:
                    w_dn_fp = mlp.down_proj.dequantize(self.dtype)
                    for m0, m1 in tiles:
                        mt = m1 - m0
                        c_gu = torch._int_mm(h2_i8[m0:m1], w_gu.t())
                        tmp_slice = swiglu_tmp[:mt]
                        w4.fused_swiglu_dequant_fp16(c_gu, sh2[m0:m1], sw_gu, tmp_slice, smid_tmp[:mt])
                        del c_gu
                        hs_2d[m0:m1].add_(F.linear(tmp_slice, w_dn_fp))
                    del w_dn_fp
                else:
                    w_dn, sw_dn = _get_i8_weights(mlp.down_proj)
                    for m0, m1 in tiles:
                        mt = m1 - m0
                        c_gu = torch._int_mm(h2_i8[m0:m1], w_gu.t())
                        tmp_slice = swiglu_tmp[:mt]
                        w4.fused_swiglu_dequant_fp16(c_gu, sh2[m0:m1], sw_gu, tmp_slice, smid_tmp[:mt])
                        del c_gu
                        w4.quant_fp16_with_scale_to_i8(tmp_slice, smid_tmp[:mt], mid_i8_tmp[:mt])
                        c_dn = torch._int_mm(mid_i8_tmp[:mt], w_dn.t())
                        w4.fused_dequant_add_residual(c_dn, smid_tmp[:mt], sw_dn, hs_2d[m0:m1])
                        del c_dn
                    del w_dn, sw_dn
                del h2_i8, sh2, w_gu, sw_gu
            else:
                out_2d = out.transpose(1, 2).contiguous().view(seq_len, q_dim)
                del out
                w_o_fp = attn.o_proj.dequantize(self.dtype)
                for m0, m1 in tiles:
                    hs_2d[m0:m1].add_(F.linear(out_2d[m0:m1], w_o_fp))
                del out_2d, w_o_fp

                w_gu_fp = mlp.gate_up_proj.dequantize(self.dtype)
                w_dn_fp = mlp.down_proj.dequantize(self.dtype)
                for m0, m1 in tiles:
                    h2_t = layer.post_attention_layernorm(hs_2d[m0:m1])
                    gu_t = F.linear(h2_t, w_gu_fp)
                    g_t, u_t = gu_t.chunk(2, dim=-1)
                    hs_2d[m0:m1].add_(F.linear(F.silu(g_t) * u_t, w_dn_fp))
                    del h2_t, gu_t, g_t, u_t
                del w_gu_fp, w_dn_fp

            if (phys_idx + 1) in want_v1_aux:
                # Clone raw decoder hidden state before next layer mutates `hidden_states` in place
                v1_aux_buf[phys_idx + 1] = hidden_states[0].clone()
            if (phys_idx + 1) in want_aux and idx_t is not None:
                aux_buf[phys_idx + 1] = _unit_rms_norm(hidden_states[0, idx_t], self.rms_norm_eps)

            # True zero-recompute Matryoshka adaptive early-exit at fast_exit (e.g. L16):
            if auto_mode and (phys_idx + 1) == self.fast_exit_idx:
                hs16_auto = _unit_rms_norm(hidden_states[0], self.rms_norm_eps)
                o16_auto = _score_heads(self.heads_by_exit[self.fast_exit], hs16_auto)
                del hs16_auto
                l16_clear_abs = float(o16_auto.abstain_prob.item()) >= 0.85
                l16_brisk_ok = (
                    o16_auto.budget_risk_probs is None
                    or float(o16_auto.budget_risk_probs[min(1, o16_auto.budget_risk_probs.shape[0] - 1)].item()) < 0.30
                )
                l16_clear_safe = (
                    float(o16_auto.safe_fold_prob.item()) >= 0.72
                    and float(o16_auto.escalate_deep_prob.item()) < 0.30
                    and l16_brisk_ok
                )
                if l16_clear_abs or l16_clear_safe:
                    del swiglu_tmp, mid_i8_tmp, smid_tmp
                    attn_feats_by_layer.clear()
                    return o16_auto

        del swiglu_tmp, mid_i8_tmp, smid_tmp
        final_exit = self.deep_exit if auto_mode else active_exit
        final_head = self.heads_by_exit[final_exit]
        if final_exit == self.deep_exit and self.norm is not None:
            normed = self.norm(hidden_states)[0]
            # FoveaV1Head projects chunkwise directly from FP16/BF16 (eliminates 403 MB @32K FP32 copy!)
            hs_final = normed if isinstance(final_head, FoveaV1Head) else normed.float()
        else:
            hs_final = _unit_rms_norm(hidden_states[0], self.rms_norm_eps)

        out_final = _score_heads(final_head, hs_final)
        attn_feats_by_layer.clear()
        v1_aux_buf.clear()
        return out_final


def _move_bnb4_module(mod: nn.Module, target_device: str | torch.device) -> None:
    """Move a 4-bit `bitsandbytes` module AND every `Params4bit.quant_state` to `target_device`."""
    dev_t = torch.device(target_device)
    nn.Module.to(mod, dev_t)
    for p in mod.parameters():
        qs = getattr(p, "quant_state", None)
        if qs is not None:
            qs.to(dev_t)


class FoveaHFEngine(_FoveaBaseEngine):
    """Standard HuggingFace `AutoModel` engine for BF16/FP16/FP32, `bnb_int8`, and `bnb_nf4` Fovea bundles."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        exit_layer: str = "L22",
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        from transformers import AutoConfig
        from fovea.bundle import _hf_dir_has_embed_weight

        self.model_dir = Path(model_dir)
        self.exit_layer = exit_layer.upper()
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(self.device, dtype)
        self.packed_checkpoint = False
        self.use_w4a8 = False
        self._backbone_format = (
            str(read_manifest_v1(self.model_dir).get("backbone_format", "hf_bf16"))
            if is_fovea_bundle_v1(self.model_dir)
            else "hf"
        )
        self._is_bnb_int8 = self._backbone_format == "bnb_int8"
        self._is_bnb_nf4 = self._backbone_format == "bnb_nf4"
        if self._is_bnb_int8:
            self.dtype = torch.float16
            self.compute_kernel = "bnb_int8_fp16"
        elif self._is_bnb_nf4:
            dtag = str(self.dtype).replace("torch.", "")
            self.compute_kernel = f"bnb_nf4_{dtag}"
        else:
            dtag = str(self.dtype).replace("torch.", "")
            self.compute_kernel = f"hf_{dtag}"
        self.offload_count = 0
        self.last_wake_ms = 0.0

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True)
        if self._is_bnb_int8 or self._is_bnb_nf4:
            emb_i8 = self.model_dir / "embed_int8.safetensors"
            lcfg = AutoConfig.from_pretrained(self.model_dir)
            orig_vocab: int | None = None
            orig_pad: Any = None
            orig_eos: Any = None
            if self._is_bnb_nf4 and isinstance(getattr(lcfg, "quantization_config", None), dict):
                lcfg.quantization_config["bnb_4bit_compute_dtype"] = str(self.dtype).replace("torch.", "")
            if emb_i8.is_file() and not _hf_dir_has_embed_weight(self.model_dir):
                # Avoid a +973 MiB dummy embed_tokens GPU/CPU startup spike before replacing with CPU mmap.
                # Clear pad_token_id/eos_token_id while vocab_size=1 so models with pad_token_id>=1 (e.g. MiniCPM5-1B)
                # do not fail nn.Embedding(1, H, padding_idx=1).
                orig_vocab = int(lcfg.vocab_size)
                orig_pad = getattr(lcfg, "pad_token_id", None)
                orig_eos = getattr(lcfg, "eos_token_id", None)
                lcfg.vocab_size = 1
                lcfg.pad_token_id = None
                lcfg.eos_token_id = None
            self.backbone = AutoModel.from_pretrained(
                self.model_dir,
                config=lcfg,
                dtype=self.dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
                device_map={"": self.device},
            ).eval()
            if orig_vocab is not None:
                self.backbone.config.vocab_size = orig_vocab
                self.backbone.config.pad_token_id = orig_pad
                self.backbone.config.eos_token_id = orig_eos
                if hasattr(self.backbone, "vocab_size"):
                    self.backbone.vocab_size = orig_vocab
                if hasattr(self.backbone, "padding_idx"):
                    self.backbone.padding_idx = orig_pad
            if emb_i8.is_file():
                self.backbone.embed_tokens = MmapInt8EmbeddingModule(emb_i8, out_dtype=self.dtype)
                gc.collect()
                _empty_device_cache(self.device)
        else:
            self.backbone = AutoModel.from_pretrained(
                self.model_dir,
                dtype=self.dtype,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
            )
            self.backbone.to(self.device).eval()
        self.rms_norm_eps = float(getattr(self.backbone.config, "rms_norm_eps", 1e-5))
        self.num_layers = int(getattr(self.backbone.config, "num_hidden_layers", 22))
        self._load_heads()
        if self.bidir_from_layer > 0:
            configure_bidirectional_layers(self.backbone, self.bidir_from_layer)
        all_attn_layers = sorted(
            {int(x) for h in self.heads_by_exit.values() if getattr(h.cfg, "attn_dim", 0) > 0 for x in (getattr(h.cfg, "attn_layers", None) or [])}
        )
        self._qk_capture = LlamaQKProbeCapture(self.backbone, all_attn_layers) if all_attn_layers else None
        v1_aux_layers = sorted(
            {int(x) for h in self.heads_by_exit.values() if isinstance(h, FoveaV1Head) for x in (h.cfg.aux_layers or ())}
        )
        self._v1_aux_capture = AuxLayerCapture(self.backbone, v1_aux_layers) if v1_aux_layers else None
        self._resident_on_gpu = True

        _sync_device(self.device)
        self.load_time_s = time.perf_counter() - t0
        self.static_vram_mb = _device_vram_mb(self.device)

    def offload_resident_to_cpu(self) -> float:
        if getattr(self, "_is_bnb_int8", False):
            return 0.0
        if self.device.split(":", 1)[0] not in ("cuda", "mps", "xpu") or not self._resident_on_gpu:
            return 0.0
        t0 = time.perf_counter()
        if getattr(self, "_is_bnb_nf4", False):
            _move_bnb4_module(self.backbone, "cpu")
        else:
            self.backbone.to("cpu")
        for h in self.heads_by_exit.values():
            h.to("cpu")
        self._resident_on_gpu = False
        self.offload_count += 1
        gc.collect()
        _empty_device_cache(self.device)
        _trim_host_ram()
        return (time.perf_counter() - t0) * 1000.0

    def ensure_resident_on_gpu(self) -> float:
        if self.device.split(":", 1)[0] not in ("cuda", "mps", "xpu") or self._resident_on_gpu:
            return 0.0
        t0 = time.perf_counter()
        if getattr(self, "_is_bnb_nf4", False):
            _move_bnb4_module(self.backbone, self.device)
        else:
            self.backbone.to(self.device)
        for h in self.heads_by_exit.values():
            h.to(self.device)
        _sync_device(self.device)
        self._resident_on_gpu = True
        self.last_wake_ms = (time.perf_counter() - t0) * 1000.0
        return self.last_wake_ms

    @torch.inference_mode()
    def _forward_window(
        self,
        win: PromptWindow,
        *,
        exit_layer: str | None = None,
        layout5: np.ndarray | None = None,
    ):
        if not self._resident_on_gpu:
            self.ensure_resident_on_gpu()
        active_exit = resolve_exit_name((exit_layer or self.exit_layer).upper(), list(self.heads_by_exit.keys()))
        if active_exit == "AUTO":
            active_exit = self.deep_exit
        head = self.heads_by_exit[active_exit]
        if isinstance(head, FoveaV1Head):
            ids = torch.tensor([win.input_ids], dtype=torch.long, device=self.device)
            use_aux = self._v1_aux_capture is not None and bool(head.cfg.aux_layers)
            aux_raw = None
            if use_aux:
                self._v1_aux_capture.begin()
            try:
                hs = self.backbone(input_ids=ids, use_cache=False).last_hidden_state[0]
                if use_aux:
                    aux_raw = self._v1_aux_capture.end()
            finally:
                if use_aux:
                    self._v1_aux_capture.active = False
                    self._v1_aux_capture.captured.clear()
            aux_seq = None
            if head.cfg.aux_layers:
                by_li = dict(zip(self._v1_aux_capture.aux_layers, aux_raw or [])) if self._v1_aux_capture is not None else {}
                missing_aux = [int(li) for li in head.cfg.aux_layers if int(li) not in by_li]
                if missing_aux:
                    raise RuntimeError(f"Missing aux_layers {missing_aux} during HF forward (captured={sorted(by_li)})")
                aux_seq = [by_li[int(li)][0] for li in head.cfg.aux_layers]
            lf_t = torch.from_numpy(layout5).to(self.device) if layout5 is not None else None
            return head.forward_from_sequence(
                hs,
                win.line_end_pos,
                win.line_rel_toks,
                win.doc_start,
                win.dec_pos,
                layout_feats=lf_t,
                aux_hs_seq=aux_seq,
                query_start=win.query_start,
                query_end=win.query_end,
                window_idx=win.window_idx,
                total_windows=win.total_windows,
                doc_n_lines=win.doc_n_lines,
                line_start=win.line_start,
            )
        return forward_llama_with_heads(
            self.backbone,
            head,
            win,
            self.device,
            self.rms_norm_eps,
            qk_capture=self._qk_capture,
        )


def resolve_model_dir(model_dir_or_id: str | Path) -> Path:
    """Resolve a local directory path or download a HuggingFace Hub repo ID via `huggingface_hub`."""
    p = Path(model_dir_or_id).expanduser()
    if p.is_dir():
        return p.resolve()
    raw = str(model_dir_or_id).strip()
    if "/" in raw and not raw.startswith(("/", ".", "~")):
        from huggingface_hub import snapshot_download

        local = snapshot_download(repo_id=raw)
        return Path(local).resolve()
    raise FileNotFoundError(f"Fovea model directory not found: {model_dir_or_id}")


def load_fovea_engine(
    model_dir_or_id: str | Path,
    *,
    exit_layer: str = "DEEP",
    device: str = "auto",
    dtype: str = "auto",
    use_w4a8: bool | None = None,
) -> FoveaNF4Engine | FoveaHFEngine:
    """Load either a packed NF4 checkpoint (`fovea_bundle_v1` or legacy `v0.x`) or standard HF checkpoint."""
    resolved = resolve_model_dir(model_dir_or_id)
    is_v1_packed = is_fovea_bundle_v1(resolved) and read_manifest_v1(resolved).get("backbone_format") in ("nf4_packed", "int8_w8a8")
    is_legacy_nf4 = (resolved / "model_nf4_packed.safetensors").is_file() and (resolved / "pack_meta.json").is_file()
    if is_v1_packed or is_legacy_nf4:
        return FoveaNF4Engine(
            resolved,
            exit_layer=exit_layer,
            device=device,
            dtype=dtype,
            use_w4a8=use_w4a8,
        )
    return FoveaHFEngine(
        resolved,
        exit_layer=exit_layer,
        device=device,
        dtype=dtype,
    )
