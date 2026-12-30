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
from fovea.prompt import PromptWindow, build_sandwich_windows, expand_long_lines
from fovea.qk_probe import LlamaQKProbeCapture, compute_layer_probe_line_feats
from fovea.runtime import CompiledResult, build_hop_query, forward_llama_with_heads, load_heads_checkpoint, select_hop_anchors


def _trim_host_ram() -> None:
    if sys.platform != "linux":
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def resolve_device(device: str = "auto") -> str:
    dev = (device or "auto").strip().lower()
    if dev != "auto":
        return dev
    if torch.cuda.is_available():
        return "cuda"
    mps_ok = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    if mps_ok:
        return "mps"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    return "cpu"


def resolve_dtype(device: str, dtype: str = "auto", *, prefer_fp16: bool = False) -> torch.dtype:
    raw = (dtype or "auto").strip().lower()
    if raw in ("fp16", "float16", "half"):
        return torch.float16
    if raw in ("bf16", "bfloat16"):
        return torch.bfloat16
    if raw in ("fp32", "float32", "float"):
        return torch.float32

    if device == "cuda" and torch.cuda.is_available():
        if prefer_fp16:
            return torch.float16
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
        return torch.float16
    if device == "mps":
        return torch.float16
    if device == "xpu":
        return torch.bfloat16
    # CPU: BF16 if hardware supports fast BF16, otherwise FP32
    cpu_bf16 = getattr(getattr(torch, "cpu", None), "is_bf16_supported", None)
    if callable(cpu_bf16):
        try:
            if cpu_bf16():
                return torch.bfloat16
        except Exception:
            pass
    return torch.float32


def _sync_device(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and getattr(torch, "mps", None) is not None:
        torch.mps.synchronize()
    elif device == "xpu" and getattr(torch, "xpu", None) is not None:
        torch.xpu.synchronize()


def _empty_device_cache(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
            torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
    elif device == "mps" and getattr(torch, "mps", None) is not None:
        torch.mps.empty_cache()
    elif device == "xpu" and getattr(torch, "xpu", None) is not None:
        torch.xpu.empty_cache()


def _device_vram_mb(device: str) -> float:
    if device == "cuda" and torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    if device == "mps" and getattr(torch, "mps", None) is not None:
        try:
            return torch.mps.current_allocated_memory() / (1024 * 1024)
        except Exception:
            return 0.0
    return 0.0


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


class _PackedAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv_proj: PackedNF4Linear | None = None
        self.o_proj: PackedNF4Linear | None = None


class _PackedMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj: PackedNF4Linear | None = None
        self.down_proj: PackedNF4Linear | None = None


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
    def resident_on_gpu(self) -> bool:
        return self._resident_on_gpu

    def _load_heads(self, exits_to_load: list[str]) -> None:
        self.heads_by_exit = {}
        self.policy_by_exit = {}
        for ex in exits_to_load:
            sub = self.model_dir / ("heads_l16" if ex == "L16" else "heads_l22")
            if sub.is_dir():
                self.heads_by_exit[ex] = load_heads_checkpoint(sub, device=self.device)
                cfg_json = json.loads((sub / "spotlight_config.json").read_text(encoding="utf-8"))
                self.policy_by_exit[ex] = (cfg_json.get("meta") or {}).get("policy", {})
        if self.exit_layer != "AUTO" and self.exit_layer not in self.heads_by_exit:
            if not self.heads_by_exit:
                raise FileNotFoundError(f"No heads_l16/ or heads_l22/ found under {self.model_dir}")
            self.exit_layer = sorted(self.heads_by_exit.keys())[-1]
        default_k = "L22" if ("L22" in self.heads_by_exit and self.exit_layer == "AUTO") else (
            self.exit_layer if self.exit_layer in self.heads_by_exit else sorted(self.heads_by_exit.keys())[-1]
        )
        self.heads = self.heads_by_exit[default_k]
        self.policy = self.policy_by_exit[default_k]

    def offload_resident_to_cpu(self) -> float:
        return 0.0

    def ensure_resident_on_gpu(self) -> float:
        return 0.0

    def _forward_window(self, win: PromptWindow, *, exit_layer: str | None = None) -> Any:
        raise NotImplementedError

    def _score_single_pass(
        self,
        query: str,
        lines: list[str],
        *,
        source: str = "",
        max_tokens: int = 8192,
        exit_layer: str | None = None,
        full_line_scan: bool = False,
    ) -> tuple[np.ndarray, float, float, float, int, list[float] | None]:
        max_chunks = 0 if full_line_scan else 16
        work_lines, line_map = expand_long_lines(lines, max_line_chars=1200, max_chunks_per_line=max_chunks)
        windows = build_sandwich_windows(
            query, work_lines, self.tokenizer, source=source, max_tokens=max_tokens, max_line_chars=1200
        )
        n_work = len(work_lines)
        pass_logits = np.full(n_work, -1e9, dtype=np.float32)
        abs_ps, safe_ps, esc_ps = [], [], []
        brisk_list: list[np.ndarray] = []
        tok_total = 0
        for w in windows:
            tok_total += len(w.input_ids)
            ho = self._forward_window(w, exit_layer=exit_layer)
            pass_logits[w.line_start : w.line_end] = np.maximum(
                pass_logits[w.line_start : w.line_end], ho.line_logits.cpu().numpy()
            )
            abs_ps.append(float(ho.abstain_prob.item()))
            safe_ps.append(float(ho.safe_fold_prob.item()))
            esc_ps.append(float(ho.escalate_deep_prob.item()))
            if ho.budget_risk_probs is not None:
                brisk_list.append(ho.budget_risk_probs.detach().cpu().numpy().astype(np.float32))
        if line_map is not None:
            orig_logits = np.full(len(lines), -1e9, dtype=np.float32)
            np.maximum.at(orig_logits, np.asarray(line_map, dtype=np.int64), pass_logits)
            pass_logits = orig_logits
        doc_abs = float(min(abs_ps)) if abs_ps else 1.0
        doc_safe = float(min(safe_ps)) if safe_ps else 0.0
        doc_esc = float(max(esc_ps)) if esc_ps else 0.0
        # Conservative worst-window miss probability per token-budget bin [10%, 20%, 30%, 50%]
        doc_brisk = np.max(np.stack(brisk_list, axis=0), axis=0).tolist() if brisk_list else None
        return pass_logits, doc_abs, doc_safe, doc_esc, tok_total, doc_brisk

    @torch.inference_mode()
    def score_document(
        self,
        query: str,
        lines: list[str],
        *,
        source: str = "",
        max_tokens: int = 8192,
        abstain_thresh: float = 0.55,
        keep_frac: float = 0.20,
        context_pad: int = 2,
        exit_layer: str | None = None,
        max_hops: int = 1,
        global_rerank: bool = False,
        full_line_scan: bool = False,
        hop_min_logit: float = 1.5,
        hop_peak_frac: float = 0.35,
        hop_rel_margin: float = 1.5,
        hop_max_anchors: int = 2,
    ) -> CompiledResult:
        if not self._resident_on_gpu:
            self.ensure_resident_on_gpu()
        requested_exit = (exit_layer or self.exit_layer).upper()
        active_exit = requested_exit
        if active_exit != "AUTO" and active_exit not in self.heads_by_exit:
            active_exit = self.exit_layer

        _sync_device(self.device)
        t0 = time.perf_counter()

        n = len(lines)
        max_hops = max(1, int(max_hops))
        actual_exit = active_exit
        rerank_applied = False
        rerank_cand_count = 0
        windows_scored = 1

        # Determine whether global cross-window rerank is actually needed:
        # if tokenizer is available and the document fits in 1 window, run active_exit directly in 1 pass (never silently downgrade to L16!).
        use_global_rerank = bool(global_rerank and "L16" in self.heads_by_exit and "L22" in self.heads_by_exit and n > 64)
        if use_global_rerank and getattr(self, "tokenizer", None) is not None:
            wl, _ = expand_long_lines(lines, max_line_chars=1200, max_chunks_per_line=(0 if full_line_scan else 16))
            pre_wins = build_sandwich_windows(query, wl, self.tokenizer, source=source, max_tokens=max_tokens, max_line_chars=1200)
            windows_scored = max(1, len(pre_wins))
            if len(pre_wins) <= 1:
                use_global_rerank = False

        def _call_single_pass(q_in: str, ls_in: list[str], ex_in: str) -> tuple[np.ndarray, float, float, float, int, list[float] | None]:
            if full_line_scan:
                return self._score_single_pass(q_in, ls_in, source=source, max_tokens=max_tokens, exit_layer=ex_in, full_line_scan=True)
            return self._score_single_pass(q_in, ls_in, source=source, max_tokens=max_tokens, exit_layer=ex_in)

        if use_global_rerank:
            # Stage 1: L16 high-recall coarse scan across all windows
            coarse_logits, doc_abs, doc_safe, doc_esc, total_toks, doc_brisk = _call_single_pass(query, lines, "L16")
            merged = coarse_logits.copy()
            actual_exit = "L16"
            windows_scored = max(windows_scored, max(1, int(math.ceil(total_toks / max(max_tokens, 1)))))
            # Only trigger Stage 2 global L22 rerank when doc actually spanned multiple windows (total_toks > max_tokens)
            if total_toks > max_tokens and doc_abs < abstain_thresh:
                # Score-priority candidate packing (position-independent!):
                # 1) Reserve top anchors in strict descending L16 score order + spatial window quotas so head/mid/tail evidence ALWAYS fits.
                # 2) Expand +/-1..3 neighbor context ONLY with remaining char budget.
                # 3) Sort selected lines by original line number for coherent L22 global rerank.
                max_pack_chars = max(1024, int(max_tokens * 2.8))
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
                    rr_logits, rr_abs, rr_safe, rr_esc, rr_toks, rr_brisk = _call_single_pass(query, packed_lines, "L22")
                    total_toks += rr_toks
                    actual_exit = "L22"
                    rerank_applied = True
                    rerank_cand_count = len(cand_set)
                    windows_scored += max(1, int(math.ceil(rr_toks / max(max_tokens, 1))))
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
                    if rr_brisk is not None:
                        doc_brisk = rr_brisk
        else:
            merged, doc_abs, doc_safe, doc_esc, total_toks, doc_brisk = _call_single_pass(query, lines, active_exit)
            actual_exit = active_exit
            windows_scored = max(windows_scored, max(1, int(math.ceil(total_toks / max(max_tokens, 1)))))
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
                hop_logits, hop_abs, hop_safe, hop_esc, hop_toks, hop_brisk = self._score_single_pass(
                    hop_query, lines, source=source, max_tokens=max_tokens, exit_layer=active_exit
                )
                total_toks += hop_toks
                hops_used += 1
                merged = np.maximum(merged, hop_logits)
                doc_abs = min(doc_abs, hop_abs)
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

        policy = self.policy_by_exit.get(actual_exit, self.policy_by_exit.get(active_exit, self.policy))
        if doc_abs >= abstain_thresh:
            mode = "ABSTAIN"
            kept: list[int] = []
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
        assert self.exit_layer in ("L16", "L22", "AUTO")
        self.device = resolve_device(device)
        self.packed_checkpoint = True

        # Check Triton W4A8 eligibility before choosing dtype (Triton W4A8 kernels emit FP16)
        want_w4a8 = w4.can_use_w4a8(self.device) if use_w4a8 is None else (bool(use_w4a8) and w4.can_use_w4a8(self.device))
        self.dtype = resolve_dtype(self.device, dtype, prefer_fp16=want_w4a8)
        if self.dtype != torch.float16:
            want_w4a8 = False
        self._use_triton_fp16 = w4.can_use_triton_nf4(self.device) and self.dtype == torch.float16

        t0 = time.perf_counter()
        self.meta = json.loads((self.model_dir / "pack_meta.json").read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True, local_files_only=True)

        self.hidden_size = int(self.meta["hidden_size"])
        self.intermediate_size = int(self.meta["intermediate_size"])
        self.num_heads = int(self.meta["num_attention_heads"])
        self.num_kv_heads = int(self.meta["num_key_value_heads"])
        self.head_dim = int(self.meta["head_dim"])
        self.rms_norm_eps = float(self.meta["rms_norm_eps"])
        self.rope_theta = float(self.meta["rope_theta"])
        self.fp16_down_layers = set(int(x) for x in self.meta.get("fp16_down_layers", [1, 19, 21]))
        self.num_active_layers = 16 if self.exit_layer == "L16" else int(self.meta["num_layers"])

        self._packed_file = self.model_dir / "model_nf4_packed.safetensors"
        self.int8_embed = MmapInt8Embedding(self._packed_file)
        self.layers: list[_PackedDecoderLayer] = []
        self.norm: _FastRMSNorm | None = None
        self._resident_on_gpu = False
        self.offload_count = 0
        self.last_wake_ms = 0.0

        self.inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.int64, device=self.device).float() / self.head_dim)
        )

        exits_to_load = ["L16", "L22"] if self.num_active_layers >= 22 else ["L16"]
        self._load_heads(exits_to_load)
        self._load_layers_to_device()

        sample_lin = self.layers[0].self_attn.qkv_proj
        self.use_w4a8 = want_w4a8 and w4.can_use_w4a8(self.device, sample_lin)
        self._use_triton_fp16 = self._use_triton_fp16 and w4.can_use_triton_nf4(self.device, sample_lin)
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
            qs_by_pfx: dict[str, list[str]] = {}
            for k in all_keys:
                if ".qs." in k:
                    pfx = k.split(".qs.", 1)[0]
                    qs_by_pfx.setdefault(pfx, []).append(k)

            if self.num_active_layers >= 22:
                self.norm = _FastRMSNorm(reader.get_tensor("norm.weight").to(device=self.device, dtype=self.dtype), self.rms_norm_eps)

            for i in range(self.num_active_layers):
                pfx = f"layers.{i}"
                attn = _PackedAttention()
                mlp = _PackedMLP()
                attn.qkv_proj = PackedNF4Linear.from_reader(
                    reader,
                    qs_by_pfx[f"{pfx}.self_attn.qkv_proj"],
                    f"{pfx}.self_attn.qkv_proj",
                    self.hidden_size,
                    q_dim + 2 * kv_dim,
                    self.device,
                    use_triton_fp16=self._use_triton_fp16,
                )
                attn.o_proj = PackedNF4Linear.from_reader(
                    reader,
                    qs_by_pfx[f"{pfx}.self_attn.o_proj"],
                    f"{pfx}.self_attn.o_proj",
                    q_dim,
                    self.hidden_size,
                    self.device,
                    use_triton_fp16=self._use_triton_fp16,
                )
                mlp.gate_up_proj = PackedNF4Linear.from_reader(
                    reader,
                    qs_by_pfx[f"{pfx}.mlp.gate_up_proj"],
                    f"{pfx}.mlp.gate_up_proj",
                    self.hidden_size,
                    2 * self.intermediate_size,
                    self.device,
                    use_triton_fp16=self._use_triton_fp16,
                )
                mlp.down_proj = PackedNF4Linear.from_reader(
                    reader,
                    qs_by_pfx[f"{pfx}.mlp.down_proj"],
                    f"{pfx}.mlp.down_proj",
                    self.intermediate_size,
                    self.hidden_size,
                    self.device,
                    use_triton_fp16=self._use_triton_fp16,
                )
                lay = _PackedDecoderLayer(
                    _FastRMSNorm(reader.get_tensor(f"{pfx}.input_layernorm.weight").to(device=self.device, dtype=self.dtype), self.rms_norm_eps),
                    _FastRMSNorm(reader.get_tensor(f"{pfx}.post_attention_layernorm.weight").to(device=self.device, dtype=self.dtype), self.rms_norm_eps),
                    attn,
                    mlp,
                )
                self.layers.append(lay)
        self._resident_on_gpu = True

    def offload_resident_to_cpu(self) -> float:
        """Release resident GPU weights while idle (0 MB GPU weights, reloaded from OS page cache on wake)."""
        if self.device not in ("cuda", "mps", "xpu") or not self._resident_on_gpu:
            return 0.0
        t0 = time.perf_counter()
        self.layers.clear()
        self.norm = None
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
        if self.device not in ("cuda", "mps", "xpu") or self._resident_on_gpu:
            return 0.0
        t0 = time.perf_counter()
        self._load_layers_to_device()
        for h in self.heads_by_exit.values():
            h.to(self.device)
        _sync_device(self.device)
        self.last_wake_ms = (time.perf_counter() - t0) * 1000.0
        return self.last_wake_ms

    def _compute_rope(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(0, seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(self.dtype).unsqueeze(0).unsqueeze(0), emb.sin().to(self.dtype).unsqueeze(0).unsqueeze(0)

    @torch.inference_mode()
    def _forward_window(self, win: PromptWindow, *, exit_layer: str | None = None):
        if not self._resident_on_gpu:
            self.ensure_resident_on_gpu()
        active_exit = (exit_layer or self.exit_layer).upper()
        auto_mode = (
            active_exit == "AUTO"
            and "L16" in self.heads_by_exit
            and "L22" in self.heads_by_exit
            and len(self.layers) >= 16
        )
        if not auto_mode and active_exit not in self.heads_by_exit:
            active_exit = self.exit_layer
        target_layers = 16 if (not auto_mode and active_exit == "L16") else len(self.layers)

        seq_len = len(win.input_ids)
        ids_cpu = torch.tensor([win.input_ids], dtype=torch.long, device="cpu")
        hidden_states = self.int8_embed.embed_to_device(ids_cpu, self.device, self.dtype)
        cos, sin = self._compute_rope(seq_len)

        use_w4a8 = self.use_w4a8 and self.device == "cuda" and seq_len >= w4.W4A8_MIN_M
        tiles = w4.tile_bounds(seq_len, w4.W4A8_M_TILE) if use_w4a8 else []
        swiglu_tmp = (
            torch.empty((max(m1 - m0 for m0, m1 in tiles), self.intermediate_size), device=self.device, dtype=self.dtype)
            if use_w4a8
            else None
        )

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        eval_heads_list = [self.heads_by_exit["L16"], self.heads_by_exit["L22"]] if auto_mode else [self.heads_by_exit[active_exit]]
        want_aux = {int(x) for h in eval_heads_list for x in (getattr(h.cfg, "aux_layers", None) or [])}
        want_attn = {
            int(x) for h in eval_heads_list if h.cfg.attn_dim > 0 for x in (getattr(h.cfg, "attn_layers", None) or [])
        }
        idx_t = torch.tensor(win.line_end_pos, dtype=torch.long, device=self.device) if want_aux else None
        aux_buf: dict[int, torch.Tensor] = {}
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
            h_aux = (
                [aux_buf[li] for li in h_mod.cfg.aux_layers if li in aux_buf]
                if getattr(h_mod.cfg, "aux_layers", None)
                else None
            )
            h_attn: torch.Tensor | None = None
            if h_mod.cfg.attn_dim > 0 and getattr(h_mod.cfg, "attn_layers", None):
                ord_a = [attn_feats_by_layer[li] for li in h_mod.cfg.attn_layers if li in attn_feats_by_layer]
                if len(ord_a) == len(h_mod.cfg.attn_layers):
                    h_attn = torch.cat(ord_a, dim=-1)
            return h_mod.forward_from_sequence(
                hs_seq, win.line_end_pos, win.line_rel_toks, win.doc_start, win.dec_pos, h_attn, aux_h_lines=h_aux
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
                w_qkv, sw_qkv = w4.unpack_nf4_dq_to_i8(attn.qkv_proj)
                c_qkv = torch._int_mm(x_i8, w_qkv.t())
                del x_i8, w_qkv
                q, k, v = w4.fused_dequant_qkv_rope_bmhd(
                    c_qkv, sx, sw_qkv, cos, sin, self.num_heads, self.num_kv_heads, self.head_dim
                )
                del c_qkv, sx, sw_qkv
            else:
                residual = hidden_states
                h = layer.input_layernorm(hidden_states)
                qkv = attn.qkv_proj(h)
                q = qkv[..., :q_dim].view(1, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                k = qkv[..., q_dim : q_dim + kv_dim].view(1, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = qkv[..., q_dim + kv_dim :].view(1, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                del qkv
                q = _apply_rope_single(q, cos, sin)
                k = _apply_rope_single(k, cos, sin)

            # Inline O(L) probe-attention reduction per layer: ZERO K-tensor cloning & <0.1 MB peak extra VRAM!
            if (phys_idx + 1) in want_attn and tok_idx_t is not None and line_ids_t is not None:
                attn_feats_by_layer[phys_idx + 1] = compute_layer_probe_line_feats(
                    q[0, :, win.dec_pos : win.dec_pos + 1, :],
                    k[0, :, : win.dec_pos + 1, :],
                    tok_idx_t,
                    line_ids_t,
                    n_win_lines,
                )
            try:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            except TypeError:
                rep = self.num_heads // self.num_kv_heads
                out = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=True
                )
            del q, k, v

            if use_w4a8:
                o_i8, so = w4.quant_row_i8(out.transpose(1, 2).contiguous().view(seq_len, q_dim))
                del out
                w_o, sw_o = w4.unpack_nf4_dq_to_i8(attn.o_proj)
                c_o = torch._int_mm(o_i8, w_o.t())
                del o_i8, w_o
                w4.fused_dequant_add_residual(c_o, so, sw_o, hs_2d)
                del c_o, so, sw_o

                h2_i8, sh2 = w4.fused_rms_norm_quant_i8(
                    hs_2d, layer.post_attention_layernorm.weight, layer.post_attention_layernorm.variance_epsilon
                )
                w_gu, sw_gu = w4.unpack_nf4_dq_to_i8(mlp.gate_up_proj)
                if phys_idx in self.fp16_down_layers:
                    mid_fp16 = torch.empty((seq_len, self.intermediate_size), device=self.device, dtype=self.dtype)
                    dummy_s = torch.empty((seq_len,), device=self.device, dtype=torch.float32)
                    for m0, m1 in tiles:
                        c_gu = torch._int_mm(h2_i8[m0:m1], w_gu.t())
                        w4.fused_swiglu_dequant_fp16(c_gu, sh2[m0:m1], sw_gu, mid_fp16[m0:m1], dummy_s[m0:m1])
                        del c_gu
                    del h2_i8, sh2, w_gu, sw_gu, dummy_s
                    hs_2d.add_(mlp.down_proj(mid_fp16))
                    del mid_fp16
                else:
                    assert swiglu_tmp is not None
                    mid_i8 = torch.empty((seq_len, self.intermediate_size), device=self.device, dtype=torch.int8)
                    smid = torch.empty((seq_len,), device=self.device, dtype=torch.float32)
                    for m0, m1 in tiles:
                        mt = m1 - m0
                        c_gu = torch._int_mm(h2_i8[m0:m1], w_gu.t())
                        tmp_slice = swiglu_tmp[:mt]
                        w4.fused_swiglu_dequant_fp16(c_gu, sh2[m0:m1], sw_gu, tmp_slice, smid[m0:m1])
                        del c_gu
                        w4.quant_fp16_with_scale_to_i8(tmp_slice, smid[m0:m1], mid_i8[m0:m1])
                    del h2_i8, sh2, w_gu, sw_gu
                    w_dn, sw_dn = w4.unpack_nf4_dq_to_i8(mlp.down_proj)
                    c_dn = torch._int_mm(mid_i8, w_dn.t())
                    del mid_i8, w_dn
                    w4.fused_dequant_add_residual(c_dn, smid, sw_dn, hs_2d)
                    del c_dn, smid, sw_dn
            else:
                out = out.transpose(1, 2).contiguous().view(1, seq_len, q_dim)
                hidden_states = residual + attn.o_proj(out)
                del out
                residual = hidden_states
                h2 = layer.post_attention_layernorm(hidden_states)
                gu = mlp.gate_up_proj(h2)
                g, u = gu.chunk(2, dim=-1)
                hidden_states = residual + mlp.down_proj(F.silu(g) * u)
                del gu, g, u

            if (phys_idx + 1) in want_aux and idx_t is not None:
                aux_buf[phys_idx + 1] = _unit_rms_norm(hidden_states[0, idx_t], self.rms_norm_eps)

            # True zero-recompute Matryoshka adaptive early-exit at L16:
            # If L16 is high-confidence (clear abstain or safe fold), exit immediately (~55ms);
            # otherwise resume seamlessly into layers 16..21 on the SAME hidden_states tensor (~78ms vs 133ms)!
            if auto_mode and (phys_idx + 1) == 16:
                hs16_auto = _unit_rms_norm(hidden_states[0], self.rms_norm_eps)
                o16_auto = _score_heads(self.heads_by_exit["L16"], hs16_auto)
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
                    del swiglu_tmp
                    attn_feats_by_layer.clear()
                    return o16_auto

        del swiglu_tmp
        final_exit = "L22" if auto_mode else active_exit
        if final_exit == "L22" and self.norm is not None:
            hs_final = self.norm(hidden_states)[0].float()
        else:
            hs_final = _unit_rms_norm(hidden_states[0], self.rms_norm_eps)

        out_final = _score_heads(self.heads_by_exit[final_exit], hs_final)
        attn_feats_by_layer.clear()
        return out_final


class FoveaHFEngine(_FoveaBaseEngine):
    """Standard HuggingFace `AutoModel` engine for BF16/FP16/FP32 Fovea checkpoints on any GPU/MPS/CPU."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        exit_layer: str = "L22",
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.exit_layer = exit_layer.upper()
        assert self.exit_layer in ("L16", "L22", "AUTO")
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(self.device, dtype)
        self.packed_checkpoint = False
        self.use_w4a8 = False
        dtag = str(self.dtype).replace("torch.", "")
        self.compute_kernel = f"hf_{dtag}"
        self.offload_count = 0
        self.last_wake_ms = 0.0

        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True)
        self.backbone = AutoModel.from_pretrained(
            self.model_dir,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        self.backbone.to(self.device).eval()
        self.rms_norm_eps = float(getattr(self.backbone.config, "rms_norm_eps", 1e-5))
        n_layers = int(getattr(self.backbone.config, "num_hidden_layers", 22))
        self._load_heads(["L16", "L22"] if n_layers >= 22 else ["L16"])
        all_attn_layers = sorted(
            {int(x) for h in self.heads_by_exit.values() if h.cfg.attn_dim > 0 for x in (getattr(h.cfg, "attn_layers", None) or [])}
        )
        self._qk_capture = LlamaQKProbeCapture(self.backbone, all_attn_layers) if all_attn_layers else None
        self._resident_on_gpu = True

        _sync_device(self.device)
        self.load_time_s = time.perf_counter() - t0
        self.static_vram_mb = _device_vram_mb(self.device)

    def offload_resident_to_cpu(self) -> float:
        if self.device not in ("cuda", "mps", "xpu") or not self._resident_on_gpu:
            return 0.0
        t0 = time.perf_counter()
        self.backbone.to("cpu")
        for h in self.heads_by_exit.values():
            h.to("cpu")
        self._resident_on_gpu = False
        self.offload_count += 1
        gc.collect()
        _empty_device_cache(self.device)
        return (time.perf_counter() - t0) * 1000.0

    def ensure_resident_on_gpu(self) -> float:
        if self.device not in ("cuda", "mps", "xpu") or self._resident_on_gpu:
            return 0.0
        t0 = time.perf_counter()
        self.backbone.to(self.device)
        for h in self.heads_by_exit.values():
            h.to(self.device)
        _sync_device(self.device)
        self._resident_on_gpu = True
        self.last_wake_ms = (time.perf_counter() - t0) * 1000.0
        return self.last_wake_ms

    @torch.inference_mode()
    def _forward_window(self, win: PromptWindow, *, exit_layer: str | None = None):
        if not self._resident_on_gpu:
            self.ensure_resident_on_gpu()
        active_exit = (exit_layer or self.exit_layer).upper()
        if active_exit not in self.heads_by_exit:
            active_exit = "L22" if "L22" in self.heads_by_exit else sorted(self.heads_by_exit.keys())[-1]
        return forward_llama_with_heads(
            self.backbone,
            self.heads_by_exit[active_exit],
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
    exit_layer: str = "L22",
    device: str = "auto",
    dtype: str = "auto",
    use_w4a8: bool | None = None,
) -> FoveaNF4Engine | FoveaHFEngine:
    """Load either a packed NF4 checkpoint or a standard HuggingFace checkpoint on any hardware/OS."""
    resolved = resolve_model_dir(model_dir_or_id)
    if (resolved / "model_nf4_packed.safetensors").is_file() and (resolved / "pack_meta.json").is_file():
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
