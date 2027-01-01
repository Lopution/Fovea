"""Pluggable line-scoring backend protocol & registry for the Fovea Shaper server.

Decouples the deterministic shaper (`omp_shaper.py`), HTTP server (`server.py`),
and coding-agent adapters (`adapters/`) from any specific neural model:
  - `"fovea"` (default): native `Fovea-3B` NF4/HF engine (`load_fovea_engine`)
  - `"bm25"`: zero-GPU, zero-weight lexical BM25 baseline (`BM25LineScorer`)
  - `"swe-pruner"`: optional external `ayanami-kitasan/code-pruner` (0.6B) backend
  - `"module.path:callable"` or `register_backend(name, factory)`: custom user plugins
"""
from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from fovea.metrics import bm25_score_lines


@dataclass
class CompiledResult:
    mode: str  # "SAFE_FOLD" | "FOCUS_MAP" | "ABSTAIN" | "LOOP2_ESCALATE"
    line_logits: np.ndarray
    abstain_prob: float
    safe_fold_prob: float
    escalate_deep_prob: float
    kept_indices: list[int] = field(default_factory=list)
    ms: float = 0.0
    hops_used: int = 1
    input_tokens: int = 0
    exit_layer: str = "L22"
    budget_risk_probs: list[float] | None = None  # v0.3+ [P(miss_90% | 10%, 20%, 30%, 50% token budget)]
    requested_exit_layer: str = "L22"
    rerank_applied: bool = False
    windows_scored: int = 1
    rerank_candidate_count: int = 0
    doc_threshold: float | None = None  # v0.6 Exp T1 per-doc dynamic logit cutoff
    # v1+ minimalist contract fields (populated by FoveaV1Head / fovea_bundle_v1; None/empty for legacy or BM25)
    line_probs: np.ndarray | None = None
    spans: tuple[tuple[int, int], ...] = ()
    conformal_threshold: float | None = None
    cognitive_probs: dict[str, float] | None = None

    @property
    def exists_prob(self) -> float:
        return max(0.0, min(1.0, 1.0 - float(self.abstain_prob)))


@runtime_checkable
class LineScorer(Protocol):
    """Minimal contract any line-level scorer must implement to power Fovea Server & Shaper."""

    backend_name: str
    model_dir: str | Path
    device: str
    dtype: Any
    compute_kernel: str
    packed_checkpoint: bool
    available_exits: list[str]
    resident_on_gpu: bool
    static_vram_mb: float
    load_time_s: float
    offload_count: int
    last_wake_ms: float

    def score_document(
        self,
        query: str,
        lines: list[str],
        *,
        source: str = "",
        max_tokens: int = 8192,
        exit_layer: str | None = None,
        max_hops: int = 1,
        **kwargs: Any,
    ) -> CompiledResult: ...

    def ensure_resident_on_gpu(self) -> float: ...

    def offload_resident_to_cpu(self) -> float: ...


class BM25LineScorer:
    """Zero-GPU, zero-checkpoint BM25 lexical line scorer implementing `LineScorer`.

    Useful both as a CPU fallback when no model weights are installed and for strict
    controlled `BM25 + Shaper` vs `Fovea-3B + Shaper` ablation benchmarks.
    """

    backend_name = "bm25"
    model_dir: str | Path = "bm25"
    device = "cpu"
    dtype = "float32"
    compute_kernel = "bm25_cpu"
    packed_checkpoint = False
    available_exits = ["BM25"]
    resident_on_gpu = False
    static_vram_mb = 0.0
    load_time_s = 0.0
    offload_count = 0
    last_wake_ms = 0.0

    def ensure_resident_on_gpu(self) -> float:
        return 0.0

    def offload_resident_to_cpu(self) -> float:
        return 0.0

    def score_document(
        self,
        query: str,
        lines: list[str],
        *,
        source: str = "",
        max_tokens: int = 8192,
        exit_layer: str | None = None,
        max_hops: int = 1,
        **kwargs: Any,
    ) -> CompiledResult:
        del source, max_tokens, exit_layer, max_hops, kwargs
        t0 = time.perf_counter()
        n = len(lines)
        if n == 0:
            return CompiledResult(
                mode="ABSTAIN",
                line_logits=np.zeros(0, dtype=np.float32),
                abstain_prob=1.0,
                safe_fold_prob=0.0,
                escalate_deep_prob=0.0,
                ms=0.0,
                exit_layer="BM25",
                requested_exit_layer="BM25",
            )

        raw = np.asarray(bm25_score_lines(query, lines), dtype=np.float32)
        max_raw = float(np.max(raw)) if raw.size else 0.0
        est_tokens = sum(max(1, len(ln) // 4) for ln in lines)

        if max_raw <= 1e-8:
            logits = np.full(n, -3.5, dtype=np.float32)
            ms = (time.perf_counter() - t0) * 1000.0
            return CompiledResult(
                mode="ABSTAIN",
                line_logits=logits,
                abstain_prob=0.90,
                safe_fold_prob=0.0,
                escalate_deep_prob=0.0,
                ms=ms,
                input_tokens=est_tokens,
                exit_layer="BM25",
                requested_exit_layer="BM25",
            )

        # Map positive BM25 scores to centered logits in [-2.5, +3.5] while preserving exact rank order.
        norm = raw / max_raw
        logits = np.where(raw > 0.0, -0.5 + 4.0 * norm, -2.5).astype(np.float32)
        kept = [int(i) for i in range(n) if logits[i] >= 0.0]
        ms = (time.perf_counter() - t0) * 1000.0
        return CompiledResult(
            mode="FOCUS_MAP",
            line_logits=logits,
            abstain_prob=0.05,
            safe_fold_prob=0.60,
            escalate_deep_prob=0.0,
            kept_indices=kept,
            ms=ms,
            input_tokens=est_tokens,
            exit_layer="BM25",
            requested_exit_layer="BM25",
        )


class SWEPrunerLineScorer:
    """Optional external backend wrapping official `swe_pruner` (`ayanami-kitasan/code-pruner`).

    Requires `pip install swe-pruner`; fails loudly with an actionable ImportError otherwise.
    """

    backend_name = "swe-pruner"
    packed_checkpoint = False
    available_exits = ["L28"]

    def __init__(
        self,
        model_dir: str | Path = "ayanami-kitasan/code-pruner",
        *,
        device: str = "auto",
        dtype: str = "auto",
    ) -> None:
        del dtype
        try:
            import torch
            from swe_pruner.prune_wrapper import (
                SwePrunerForCodePruning,
                aggregate_token_scores_to_lines,
                estimate_token_count,
                format_instruction,
                merge_token_scores_from_chunks,
                split_code_into_chunks,
            )
        except ImportError as exc:
            raise ImportError(
                "Backend 'swe-pruner' requires the official `swe-pruner` package: pip install swe-pruner"
            ) from exc

        from fovea.device import device_vram_mb, empty_device_cache, resolve_device

        t0 = time.perf_counter()
        self._torch = torch
        self._device_vram_mb = device_vram_mb
        self._empty_device_cache = empty_device_cache
        self._helpers = {
            "aggregate_token_scores_to_lines": aggregate_token_scores_to_lines,
            "estimate_token_count": estimate_token_count,
            "format_instruction": format_instruction,
            "merge_token_scores_from_chunks": merge_token_scores_from_chunks,
            "split_code_into_chunks": split_code_into_chunks,
        }

        self.model_dir = str(model_dir) or "ayanami-kitasan/code-pruner"
        self.device = resolve_device(device)
        self.model = SwePrunerForCodePruning.from_pretrained(self.model_dir).to(self.device)
        self.model._device = torch.device(self.device)
        self.model.eval()
        self.dtype = next(self.model.parameters()).dtype
        self.compute_kernel = f"swe_pruner_{self.device}"
        self.resident_on_gpu = self.device in ("cuda", "mps", "xpu")
        self.static_vram_mb = float(device_vram_mb(self.device)) if self.resident_on_gpu else 0.0
        self.load_time_s = time.perf_counter() - t0
        self.offload_count = 0
        self.last_wake_ms = 0.0

    def ensure_resident_on_gpu(self) -> float:
        if self.device not in ("cuda", "mps", "xpu") or self.resident_on_gpu:
            return 0.0
        t0 = time.perf_counter()
        self.model.to(self.device)
        self.model._device = self._torch.device(self.device)
        self.resident_on_gpu = True
        self.last_wake_ms = (time.perf_counter() - t0) * 1000.0
        return self.last_wake_ms

    def offload_resident_to_cpu(self) -> float:
        if self.device not in ("cuda", "mps", "xpu") or not self.resident_on_gpu:
            return 0.0
        t0 = time.perf_counter()
        self.model.to("cpu")
        self.model._device = self._torch.device("cpu")
        self._empty_device_cache(self.device)
        self.resident_on_gpu = False
        self.offload_count += 1
        return (time.perf_counter() - t0) * 1000.0

    def score_document(
        self,
        query: str,
        lines: list[str],
        *,
        source: str = "",
        max_tokens: int = 8192,
        exit_layer: str | None = None,
        max_hops: int = 1,
        **kwargs: Any,
    ) -> CompiledResult:
        del source, exit_layer, max_hops, kwargs
        t0 = time.perf_counter()
        n = len(lines)
        if n == 0:
            return CompiledResult(
                mode="ABSTAIN",
                line_logits=np.zeros(0, dtype=np.float32),
                abstain_prob=1.0,
                safe_fold_prob=0.0,
                escalate_deep_prob=0.0,
                ms=0.0,
                exit_layer="L28",
                requested_exit_layer="L28",
            )

        text = "\n".join(lines)
        tok = self.model.tokenizer
        instr = getattr(self.model, "instruction", None)
        q_toks = self._helpers["estimate_token_count"](self._helpers["format_instruction"](instr, query), tok)
        c_toks = self._helpers["estimate_token_count"](text, tok)
        max_len = min(8192, max(512, int(max_tokens)))
        code_max = max_len - q_toks - 128

        if code_max < 100:
            probs = np.full(n, 0.5, dtype=np.float32)
            doc_score = 0.5
            n_wins = 1
        elif c_toks > code_max:
            chunks = self._helpers["split_code_into_chunks"](text, tok, chunk_max_tokens=code_max, overlap_tokens=50)
            c_scores, c_res = [], []
            for c_txt, s_ch, e_ch in chunks:
                sc, t_sc, offs = self.model._process_single_chunk(query, c_txt, tok, max_length=max_len, instruction=instr)
                c_scores.append(float(sc))
                c_res.append((t_sc, offs, s_ch, e_ch))
            doc_score = max(c_scores) if c_scores else 0.0
            tok_scores, tok_offs = self._helpers["merge_token_scores_from_chunks"](text, c_res)
            lmap = self._helpers["aggregate_token_scores_to_lines"](text, tok_scores, tok_offs)
            probs = np.zeros(n, dtype=np.float32)
            for ln1, sc in lmap.items():
                if 0 <= int(ln1) - 1 < n:
                    probs[int(ln1) - 1] = float(sc)
            n_wins = len(chunks)
        else:
            sc, tok_scores, tok_offs = self.model._process_single_chunk(query, text, tok, max_length=max_len, instruction=instr)
            doc_score = float(sc)
            lmap = self._helpers["aggregate_token_scores_to_lines"](text, tok_scores, tok_offs)
            probs = np.zeros(n, dtype=np.float32)
            for ln1, v in lmap.items():
                if 0 <= int(ln1) - 1 < n:
                    probs[int(ln1) - 1] = float(v)
            n_wins = 1

        clipped = np.clip(probs, 1e-4, 1.0 - 1e-4)
        logits = np.log(clipped / (1.0 - clipped)).astype(np.float32)
        abstain_prob = float(np.clip(1.0 - doc_score, 0.0, 1.0))
        kept = [int(i) for i in range(n) if logits[i] >= 0.0]
        ms = (time.perf_counter() - t0) * 1000.0
        return CompiledResult(
            mode="ABSTAIN" if abstain_prob >= 0.85 else "FOCUS_MAP",
            line_logits=logits,
            abstain_prob=abstain_prob,
            safe_fold_prob=float(np.clip(doc_score, 0.0, 1.0)),
            escalate_deep_prob=0.0,
            kept_indices=kept,
            ms=ms,
            input_tokens=q_toks + c_toks,
            exit_layer="L28",
            requested_exit_layer="L28",
            windows_scored=n_wins,
        )


BackendFactory = Callable[..., LineScorer]


def _build_fovea_backend(
    *,
    model_dir: str | Path,
    exit_layer: str = "L22",
    device: str = "auto",
    dtype: str = "auto",
    use_w4a8: bool | None = None,
    **kwargs: Any,
) -> LineScorer:
    from fovea.nf4_engine import load_fovea_engine

    return load_fovea_engine(
        model_dir,
        exit_layer=exit_layer,
        device=device,
        dtype=dtype,
        use_w4a8=use_w4a8,
        **kwargs,
    )


def _build_bm25_backend(**kwargs: Any) -> LineScorer:
    del kwargs
    return BM25LineScorer()


def _build_swe_pruner_backend(
    *,
    model_dir: str | Path = "ayanami-kitasan/code-pruner",
    device: str = "auto",
    dtype: str = "auto",
    **kwargs: Any,
) -> LineScorer:
    del kwargs
    return SWEPrunerLineScorer(model_dir=model_dir, device=device, dtype=dtype)


_REGISTRY: dict[str, BackendFactory] = {
    "fovea": _build_fovea_backend,
    "bm25": _build_bm25_backend,
    "swe-pruner": _build_swe_pruner_backend,
    "swe_pruner": _build_swe_pruner_backend,
}


def register_backend(name: str, factory: BackendFactory) -> None:
    """Register a custom `LineScorer` factory under `name` (case-insensitive)."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Backend name must be non-empty")
    _REGISTRY[key] = factory


def list_backends() -> list[str]:
    """Return canonical registered backend names."""
    return sorted({k for k in _REGISTRY if k != "swe_pruner"})


def load_scorer_backend(
    backend: str = "fovea",
    *,
    model_dir: str | Path = "",
    exit_layer: str = "L22",
    device: str = "auto",
    dtype: str = "auto",
    use_w4a8: bool | None = None,
    **kwargs: Any,
) -> LineScorer:
    """Load a registered backend by name or dynamically via `module.path:factory`."""
    spec = (backend or "fovea").strip()
    key = spec.lower()
    if key in _REGISTRY:
        factory = _REGISTRY[key]
    elif ":" in spec:
        mod_name, attr_name = spec.split(":", 1)
        if not mod_name or not attr_name:
            raise ValueError(f"Invalid backend plugin spec {spec!r}; expected 'module.path:callable'")
        mod = importlib.import_module(mod_name)
        factory = getattr(mod, attr_name)
        if not callable(factory):
            raise TypeError(f"Backend plugin {spec!r} is not callable")
    else:
        raise ValueError(
            f"Unknown scorer backend {spec!r}. Registered: {list_backends()} (or pass 'module.path:factory')."
        )

    scorer = factory(
        model_dir=model_dir,
        exit_layer=exit_layer,
        device=device,
        dtype=dtype,
        use_w4a8=use_w4a8,
        **kwargs,
    )
    if not isinstance(scorer, LineScorer):
        raise TypeError(f"Backend {spec!r} returned {type(scorer).__name__}, which does not satisfy LineScorer")
    return scorer
