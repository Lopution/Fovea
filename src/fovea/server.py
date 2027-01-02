"""Clean, minimal Fovea HTTP & Streamable-HTTP MCP daemon.

Provides:
  - `GET /health`
  - `POST /v1/rank`    — Spotlight-wire compatible multi-question item ranking (`fovea diff/find`)
  - `POST /v1/shape`   — Neural-first `omp`-grade tool output shaper
  - `POST /v1/offload` — Explicit idle VRAM offload (truthful `offloaded` status)
  - `POST /mcp`        — Read-only MCP tools (`fovea_find`, `fovea_rank`, `fovea_read`, `fovea_search`)

Rewritten from scratch to eliminate all legacy v0.x/v1 contract drift:
  - `is_calibrated` honors both `cognitive_probs` (v1/v2) and `conformal_threshold`.
  - `_score_locked` forwards the real `keep_frac = budget_chars / len(text)` + read/intent flags.
  - Clean 4-tier cognitive risk routing (`no_match` / `safe_fold` / `focus_map [1.15x]` / `uncertain [1.60x]`).
  - Idle offload loop spawns only when `eng.supports_offload` is True and never logs fake completions.
  - Unified `_extract_line_probs` across all HTTP & MCP paths; `source_whole` never mangled by dump compaction.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import time
import uuid
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any

import anyio
import numpy as np
import torch
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from fovea.backends import LineScorer, load_scorer_backend
from fovea.metrics import bm25_score_lines
from fovea.shaper import (
    EXEMPT_DIFF_MAX,
    OUTLINE_WHOLE_MAX,
    OmpShapeOutput,
    collapse_carriage_returns,
    collapse_short_seen,
    compact_data_dump,
    extract_identifiers,
    extract_words,
    fold_markdown_doc,
    is_diff,
    is_grid,
    outline_source,
    shape_test_run,
    shape_window_calibrated,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("fovea.server")

MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_SHAPE_SCORE_CHARS = 80_000
MAX_SHAPE_HARD_CHARS = 320_000
MAX_MCP_READ_BYTES = 8 * 1024 * 1024

_SOURCE_EXT_RE = re.compile(
    r"\.(?:dart|pyi?|js|jsx|ts|tsx|mts|cts|mjs|cjs|rs|go|java|kts?|c|cc|cpp|h|hpp|"
    r"cu|cuh|m|mm|cs|rb|php|scala|swift|lua|luau|vue|svelte|qml|css|sh|bash|zsh|fish|cmake|zig)$",
    re.IGNORECASE,
)
_DOC_EXT_RE = re.compile(r"\.(?:md|mdx|rst)$", re.IGNORECASE)
_SKIP_WALK_DIRS = frozenset(
    {
        ".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
        "target", ".mypy_cache", ".pytest_cache", "vendor", ".tox", ".dart_tool",
    }
)


class _ServerState:
    engine: LineScorer | None = None
    backend: str = "fovea"
    model_dir: str = ""
    lock: asyncio.Lock | None = None
    last_activity_mono: float = 0.0
    idle_offload_s: float = 300.0
    offload_task: asyncio.Task[None] | None = None
    spill_dir: Path = Path.home() / ".local" / "share" / "fovea" / "spills"
    trace_path: Path | None = None


state = _ServerState()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=30.0, neginf=-30.0)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -30.0, 30.0)))


def _extract_line_probs(res: Any, expected_len: int) -> np.ndarray:
    lp = getattr(res, "line_probs", None)
    if lp is not None and len(lp) == expected_len:
        return np.clip(np.nan_to_num(np.asarray(lp, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    lg = getattr(res, "line_logits", None)
    if lg is not None and len(lg) == expected_len:
        return _sigmoid(np.asarray(lg, dtype=np.float64))
    return np.zeros(expected_len, dtype=np.float64)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _vram_stats_mb(device: str) -> tuple[float, float]:
    base = device.split(":", 1)[0]
    if base == "cuda" and torch.cuda.is_available():
        return (
            round(torch.cuda.memory_allocated() / 1e6, 1),
            round(torch.cuda.memory_reserved() / 1e6, 1),
        )
    if base == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        cur = torch.mps.current_allocated_memory() / 1e6 if hasattr(torch.mps, "current_allocated_memory") else 0.0
        return round(cur, 1), round(cur, 1)
    return 0.0, 0.0


def _rss_mb() -> float:
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                return round(int(ln.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def _count_intent_hits(text: str, intent: str) -> int:
    """Count distinct meaningful intent words present in `text` (case-insensitive)."""
    words = extract_words(intent)
    if not words or not text:
        return 0
    low = text[:120_000].lower()
    return sum(1 for w in words if w in low)


def _clean_query(raw: str, *, fallback: str = "") -> str:
    s = re.sub(r"\s+", " ", (raw or "").strip())
    if len(s) < 6 and fallback:
        s = re.sub(r"\s+", " ", fallback.strip())
    return s[:480] or "Locate the most important code, errors, or definitions."


def resolve_shape_risk_mode(
    *,
    abstain_prob: float,
    safe_fold_prob: float,
    max_logit: float,
    budget_chars: int,
    text_len: int,
    is_explicit_file_read: bool = False,
    intent_hits: int = 0,
    engine_mode: str = "FOCUS_MAP",
    conformal_threshold: float | None = None,
    required_chars: int | None = None,
    exists_prob: float | None = None,
    cognitive_probs: dict[str, float] | None = None,
) -> tuple[str, int]:
    """Clean 4-tier cognitive risk router for calibrated v1/v2 bundles (+ minimal fallback).

    Tiers:
      - `no_match`: high-confidence irrelevant non-read with 0 intent hits -> `min(budget, 1400)`.
      - `safe_fold`: localized, closed, non-conflicting evidence fitting budget -> exact `budget`.
      - `focus_map`: localized, closed, non-conflicting evidence slightly wider than budget -> gentle `1.15x` cushion (`<=6000`).
      - `uncertain`: uncertain, unclosed (global), or conflicting evidence -> safety cushion `1.60x` (`<=9000`, `<=72%` of text).
    """
    em = str(engine_mode or "FOCUS_MAP").upper()

    if cognitive_probs is not None:
        ex = float(cognitive_probs.get("exists", exists_prob if exists_prob is not None else max(0.0, 1.0 - float(abstain_prob))))
        cl = float(cognitive_probs.get("is_closed", 1.0))
        cf = float(
            cognitive_probs["conflict_or_override"]
            if "conflict_or_override" in cognitive_probs
            else max(float(cognitive_probs.get("override_risk", 0.0)), float(cognitive_probs.get("has_conflict", 0.0)))
        )
        if (not is_explicit_file_read) and intent_hits == 0 and (em in ("ABSTAIN", "NO_MATCH") or ex < 0.15) and max_logit < 0.0:
            return "no_match", min(budget_chars, 1400)
        if ex >= 0.55 and cl >= 0.50 and cf <= 0.35:
            if em == "SAFE_FOLD":
                return "safe_fold", budget_chars
            cushion = min(round(budget_chars * 1.15), 6000, max(budget_chars, round(text_len * 0.55)))
            return "focus_map", max(budget_chars, cushion)
        widened = min(round(budget_chars * 1.60), 9000, max(budget_chars, round(text_len * 0.72)))
        return "uncertain", max(budget_chars, widened)

    if conformal_threshold is not None and required_chars is not None:
        eff_ex = float(exists_prob) if exists_prob is not None else max(0.0, 1.0 - float(abstain_prob))
        if (not is_explicit_file_read) and eff_ex < 0.15 and intent_hits == 0:
            return "no_match", min(budget_chars, 1400)
        if float(conformal_threshold) <= 0.0 or eff_ex < 0.55:
            widened = min(round(budget_chars * 1.60), 9000, max(budget_chars, round(text_len * 0.72)))
            return "uncertain", max(budget_chars, widened)
        if int(required_chars) <= budget_chars:
            return "safe_fold", budget_chars
        return "uncertain", max(budget_chars, min(int(required_chars), 9000))

    # Minimal fallback for uncalibrated / BM25 backends
    if (not is_explicit_file_read) and abstain_prob >= 0.85 and max_logit <= -1.5 and intent_hits == 0:
        return "no_match", min(budget_chars, 1400)
    if abstain_prob >= 0.50 or max_logit < 0.5 or (is_explicit_file_read and safe_fold_prob < 0.45):
        widened = min(round(budget_chars * 1.60), 9000, max(budget_chars, round(text_len * 0.72)))
        return "uncertain", max(budget_chars, widened)
    return "safe_fold", budget_chars


def _resolve_routing(thinking: str, exit_override: str | None = None, max_hops_override: int | None = None) -> tuple[str | None, int]:
    t = str(thinking or "low").strip().lower()
    ex: str | None = str(exit_override).strip() if exit_override else None
    if ex is None and t == "fast":
        ex = "FAST"
    if max_hops_override is not None and max_hops_override != "":
        if isinstance(max_hops_override, bool):
            raise ValueError("`max_hops` must be an integer")
        hops = max(1, min(6, int(max_hops_override)))
    elif t == "max":
        hops = 4
    else:
        hops = 1
    return ex, hops


def _append_trace(entry: dict[str, Any]) -> None:
    if state.trace_path is None:
        return
    try:
        state.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with state.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


async def _read_json_body(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if len(raw) > MAX_BODY_BYTES:
        raise ValueError(f"Request body exceeds {MAX_BODY_BYTES} bytes")
    if request.headers.get("content-encoding", "").lower() == "gzip":
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        raw = dec.decompress(raw, MAX_BODY_BYTES + 1)
        if len(raw) > MAX_BODY_BYTES or dec.unconsumed_tail:
            raise ValueError(f"Decompressed body exceeds {MAX_BODY_BYTES} bytes")
        tail = dec.flush()
        if len(raw) + len(tail) > MAX_BODY_BYTES:
            raise ValueError(f"Decompressed body exceeds {MAX_BODY_BYTES} bytes")
        raw += tail
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("JSON body must be an object")
    return obj


async def _score_locked(
    query: str,
    lines: list[str],
    *,
    source: str = "",
    max_tokens: int | None = None,
    keep_frac: float = 0.25,
    exit_layer: str | None = None,
    max_hops: int = 1,
    is_explicit_file_read: bool = False,
    intent_hits: int = 0,
    request: Request | None = None,
):
    assert state.engine is not None and state.lock is not None
    if request is not None and await request.is_disconnected():
        return None
    async with state.lock:
        if request is not None and await request.is_disconnected():
            return None
        try:
            if not state.engine.resident_on_gpu:
                wake_ms = await anyio.to_thread.run_sync(state.engine.ensure_resident_on_gpu)
                if wake_ms > 0.0:
                    log.info("Woke %s weights to GPU in %.1f ms", state.engine.backend_name, wake_ms)
            return await anyio.to_thread.run_sync(
                lambda: state.engine.score_document(
                    query,
                    lines,
                    source=source,
                    max_tokens=max_tokens,
                    keep_frac=keep_frac,
                    exit_layer=exit_layer,
                    max_hops=max_hops,
                    is_explicit_file_read=is_explicit_file_read,
                    intent_hits=intent_hits,
                )
            )
        finally:
            state.last_activity_mono = time.monotonic()


async def _idle_offload_loop() -> None:
    poll_s = min(15.0, max(1.0, state.idle_offload_s / 4.0))
    while True:
        await asyncio.sleep(poll_s)
        eng = state.engine
        if eng is None or state.lock is None or not getattr(eng, "supports_offload", False):
            return
        if (not eng.resident_on_gpu) or state.lock.locked():
            continue
        if (time.monotonic() - state.last_activity_mono) < state.idle_offload_s:
            continue
        try:
            async with state.lock:
                if (not eng.resident_on_gpu) or (time.monotonic() - state.last_activity_mono) < state.idle_offload_s:
                    continue
                off_ms = await anyio.to_thread.run_sync(eng.offload_resident_to_cpu)
                if not eng.resident_on_gpu:
                    alloc_mb, resv_mb = _vram_stats_mb(eng.device)
                    log.info(
                        "Idle offload completed after %.0fs in %.0f ms (alloc=%.1f MB, reserved=%.1f MB)",
                        time.monotonic() - state.last_activity_mono,
                        off_ms,
                        alloc_mb,
                        resv_mb,
                    )
        except Exception as exc:
            log.warning("Idle offload failed (will retry): %s", exc)


async def _score_text_with_guard(
    query: str,
    lines: list[str],
    *,
    source: str,
    budget_chars: int,
    exit_layer: str | None,
    max_hops: int,
    quality_mode: bool,
    is_explicit_file_read: bool,
    intent_hits: int,
    request: Request | None = None,
) -> tuple[Any, np.ndarray, np.ndarray | None, float, list[list[int]]] | None:
    total_chars = sum(len(ln) + 1 for ln in lines)
    native_max = int(getattr(state.engine, "max_native_tokens", 8192)) if state.engine is not None else 8192
    req_kf = max(0.05, min(0.95, budget_chars / max(total_chars, 1)))
    unscored_ranges: list[list[int]] = []

    if total_chars <= MAX_SHAPE_HARD_CHARS or quality_mode:
        eff_ex = "FAST" if (total_chars > MAX_SHAPE_SCORE_CHARS and not quality_mode and max_hops <= 1 and exit_layer is None) else exit_layer
        res = await _score_locked(
            query,
            lines,
            source=source,
            max_tokens=native_max,
            keep_frac=req_kf,
            exit_layer=eff_ex,
            max_hops=max_hops,
            is_explicit_file_read=is_explicit_file_read,
            intent_hits=intent_hits,
            request=request,
        )
        if res is None:
            return None
        probs = _extract_line_probs(res, len(lines))
        if getattr(res, "line_logits", None) is not None:
            raw_lg = np.nan_to_num(np.asarray(res.line_logits, dtype=np.float32), nan=0.0, posinf=30.0, neginf=-30.0)
            logits = raw_lg if (raw_lg.ndim == 1 and len(raw_lg) == len(lines)) else None
            max_logit = float(np.max(raw_lg)) if (raw_lg.ndim == 1 and len(raw_lg) > 0) else -10.0
        else:
            logits = None
            max_logit = -10.0
    else:
        eff_ex = "FAST" if (max_hops <= 1 and exit_layer is None) else exit_layer
        acc_h, h_end = 0, 0
        while h_end < len(lines) and acc_h + len(lines[h_end]) + 1 <= 48_000:
            acc_h += len(lines[h_end]) + 1
            h_end += 1
        acc_t, t_start = 0, len(lines)
        while t_start > h_end and acc_t + len(lines[t_start - 1]) + 1 <= 48_000:
            t_start -= 1
            acc_t += len(lines[t_start]) + 1
        sub_lines = lines[:h_end] + lines[t_start:]
        if not sub_lines:
            # Every line exceeds 48K chars -> skip empty GPU call and use BM25 fallback directly
            bm = bm25_score_lines(query, lines)
            bm_max = float(np.max(bm)) if len(bm) else 0.0
            probs = (0.05 + 0.60 * np.clip(bm / bm_max, 0.0, 1.0)) if bm_max > 1e-6 else np.full(len(lines), 0.05, dtype=np.float64)
            unscored_ranges.append([1, len(lines)])
            from fovea.backends import CompiledResult
            res = CompiledResult(
                mode="FOCUS_MAP", line_logits=np.zeros(len(lines), dtype=np.float32),
                abstain_prob=0.5, safe_fold_prob=0.0, escalate_deep_prob=0.0,
                exit_layer=str(getattr(state.engine, "exit_layer", "DEEP")) if state.engine else "DEEP",
            )
            logits = None
            max_logit = 0.0
        else:
            res = await _score_locked(
                query,
                sub_lines,
                source=source,
                max_tokens=native_max,
                keep_frac=req_kf,
                exit_layer=eff_ex,
                max_hops=1,
                is_explicit_file_read=is_explicit_file_read,
                intent_hits=intent_hits,
                request=request,
            )
            if res is None:
                return None
            sub_probs = _extract_line_probs(res, len(sub_lines))
            probs = np.zeros(len(lines), dtype=np.float64)
            probs[:h_end] = sub_probs[:h_end]
            tail_n = len(lines) - t_start
            probs[t_start:] = sub_probs[h_end : h_end + tail_n]
            if t_start > h_end:
                bm = bm25_score_lines(query, lines[h_end:t_start])
                bm_max = float(np.max(bm)) if len(bm) else 0.0
                probs[h_end:t_start] = (0.05 + 0.60 * np.clip(bm / bm_max, 0.0, 1.0)) if bm_max > 1e-6 else 0.05
                unscored_ranges.append([h_end + 1, t_start])
            logits = None
            if getattr(res, "line_logits", None) is not None:
                raw_lg = np.nan_to_num(np.asarray(res.line_logits, dtype=np.float32), nan=0.0, posinf=30.0, neginf=-30.0)
                max_logit = float(np.max(raw_lg)) if (raw_lg.ndim == 1 and len(raw_lg) > 0) else -10.0
            else:
                max_logit = -10.0

    for i, ln in enumerate(lines):
        if not ln.strip():
            probs[i] = 0.0
    return res, probs, logits, max_logit, unscored_ranges


def _group_paths_as_tree(paths: list[str]) -> tuple[list[str], list[int | None]]:
    groups: OrderedDict[str, list[tuple[int, str]]] = OrderedDict()
    for idx, p in enumerate(paths):
        d, fn = p.rsplit("/", 1) if "/" in p else (".", p)
        groups.setdefault(d, []).append((idx, fn))
    lines: list[str] = []
    line_to_path: list[int | None] = []
    for d, entries in groups.items():
        lines.append(f"{d}/")
        line_to_path.append(None)
        for idx, fn in entries:
            lines.append(f"  {fn}")
            line_to_path.append(idx)
    return lines, line_to_path


def _discover_repo_files(root: Path, max_files: int = 800) -> list[str]:
    out: list[str] = []
    for r, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_WALK_DIRS and not d.startswith("."))
        for fn in sorted(files):
            if fn.startswith("."):
                continue
            p = Path(r) / fn
            try:
                if p.stat().st_size == 0 or p.stat().st_size > MAX_MCP_READ_BYTES:
                    continue
            except OSError:
                continue
            out.append(p.relative_to(root).as_posix())
            if len(out) >= max_files:
                return out
    return out


# ── HTTP Endpoints ───────────────────────────────────────────────────────────────────────────

async def health(_request: Request) -> JSONResponse:
    eng = state.engine
    if eng is None:
        return JSONResponse({"status": "loading"}, status_code=503)
    alloc_mb, resv_mb = _vram_stats_mb(eng.device)
    quant = (
        "bnb_nf4" if getattr(eng, "_is_bnb_nf4", False)
        else "bnb_int8" if getattr(eng, "_is_bnb_int8", False)
        else "w8a8" if "w8a8" in str(getattr(eng, "compute_kernel", ""))
        else "nf4" if getattr(eng, "packed_checkpoint", False)
        else "none"
    )
    return JSONResponse(
        {
            "status": "ok",
            "backend": eng.backend_name,
            "model": getattr(eng, "model_id", Path(state.model_dir).name),
            "model_dir": state.model_dir,
            "device": eng.device,
            "dtype": str(eng.dtype).replace("torch.", ""),
            "default_exit": getattr(eng, "exit_layer", eng.available_exits[-1] if getattr(eng, "available_exits", None) else "DEEP"),
            "available_exits": eng.available_exits,
            "quant": quant,
            "compute_kernel": getattr(eng, "compute_kernel", "hf"),
            "supports_offload": bool(getattr(eng, "supports_offload", False)),
            "resident_on_gpu": eng.resident_on_gpu,
            "idle_offload_s": state.idle_offload_s,
            "idle_for_s": round(max(0.0, time.monotonic() - state.last_activity_mono), 1),
            "offload_count": int(getattr(eng, "offload_count", 0)),
            "last_wake_ms": round(float(getattr(eng, "last_wake_ms", 0.0)), 1),
            "load_time_s": round(float(getattr(eng, "load_time_s", 0.0)), 2),
            "static_vram_mb": round(float(getattr(eng, "static_vram_mb", 0.0)), 1),
            "current_vram_mb": alloc_mb,
            "reserved_vram_mb": resv_mb,
            "rss_mb": _rss_mb(),
            "endpoints": {"rank": "/v1/rank", "shape": "/v1/shape", "offload": "/v1/offload", "mcp": "/mcp"},
        }
    )


async def offload_now(_request: Request) -> JSONResponse:
    eng = state.engine
    if eng is None or state.lock is None:
        return JSONResponse({"error": "engine not ready"}, status_code=503)
    async with state.lock:
        was_on_gpu = eng.resident_on_gpu
        off_ms = await anyio.to_thread.run_sync(eng.offload_resident_to_cpu) if getattr(eng, "supports_offload", False) else 0.0
    alloc_mb, resv_mb = _vram_stats_mb(eng.device)
    return JSONResponse(
        {
            "offloaded": bool(was_on_gpu and not eng.resident_on_gpu),
            "supports_offload": bool(getattr(eng, "supports_offload", False)),
            "resident_on_gpu": eng.resident_on_gpu,
            "offload_ms": round(off_ms, 1),
            "current_vram_mb": alloc_mb,
            "reserved_vram_mb": resv_mb,
        }
    )


async def rank_v1(request: Request) -> Response:
    if request.method == "GET":
        return Response(status_code=204)
    req_id = uuid.uuid4().hex[:10]
    try:
        payload = await _read_json_body(request)
    except Exception as exc:
        return JSONResponse({"error": "bad_request", "message": str(exc)}, status_code=400)

    items = payload.get("items")
    questions = payload.get("questions")
    if not isinstance(items, list) or not isinstance(questions, dict) or not questions:
        return JSONResponse({"error": "bad_request", "message": "`items` list and non-empty `questions` map required"}, status_code=400)
    if len(items) == 0:
        return JSONResponse(
            {"answers": {str(qid): {"scores": []} for qid in questions}, "usage": {"input_tokens": 0}},
            headers={"x-request-id": req_id, "stencil-cost-usd": "0"},
        )

    raw_st = payload.get("state")
    if raw_st is None:
        st_in: dict[str, Any] = {}
    elif isinstance(raw_st, dict):
        st_in = raw_st
    else:
        return JSONResponse({"error": "bad_request", "message": "`state` must be an object"}, status_code=400)
    source = str(payload.get("source") or "")
    thinking = str(payload.get("thinking") or "low")
    try:
        ex, max_hops = _resolve_routing(thinking, payload.get("exit_layer"), payload.get("max_hops"))
    except ValueError as exc:
        return JSONResponse({"error": "bad_request", "message": str(exc)}, status_code=400)
    intent_txt = str(st_in.get("intent") or "").strip()
    task_txt = str(st_in.get("task") or "").strip()
    said_txt = str(st_in.get("said") or "").strip()

    flat_lines: list[str] = []
    item_spans: list[tuple[int, int]] = []
    for it in items:
        sub = str(it).split("\n") or [""]
        lo = len(flat_lines)
        flat_lines.extend(sub)
        item_spans.append((lo, len(flat_lines)))

    native_max = int(getattr(state.engine, "max_native_tokens", 8192)) if state.engine is not None else 8192
    answers_out: dict[str, dict[str, list[float]]] = {}
    total_toks = 0
    for qid, qspec in questions.items():
        raw_p = (qspec.get("probe") if isinstance(qspec, dict) else qspec)
        raw_probe = str(raw_p if raw_p is not None else "").strip()
        if "{intent}" in raw_probe:
            raw_probe = raw_probe.replace("{intent}", intent_txt or task_txt)
        parts = [p for p in (raw_probe, intent_txt if intent_txt not in raw_probe else "", task_txt[:220] if task_txt and task_txt[:60] not in raw_probe else "", said_txt[:160] if not raw_probe else "") if p]
        query = _clean_query(" | ".join(parts))
        res = await _score_locked(query, flat_lines, source=source, max_tokens=native_max, exit_layer=ex, max_hops=max_hops, request=request)
        if res is None:
            return Response(status_code=499)
        total_toks += int(res.input_tokens)
        probs = _extract_line_probs(res, len(flat_lines))
        sc_list = [round(_safe_float(np.max(probs[lo:hi]) if hi > lo else 0.0, 0.0), 5) for lo, hi in item_spans]
        answers_out[str(qid)] = {"scores": sc_list}

    return JSONResponse(
        {
            "answers": answers_out,
            "usage": {"input_tokens": total_toks},
        },
        headers={"x-request-id": req_id, "stencil-cost-usd": "0"},
    )


async def shape_v1(request: Request) -> Response:
    req_id = uuid.uuid4().hex[:10]
    t0 = time.perf_counter()
    try:
        payload = await _read_json_body(request)
    except Exception as exc:
        return JSONResponse({"error": "bad_request", "message": str(exc)}, status_code=400)

    raw_text_val = payload.get("text")
    if raw_text_val is None or raw_text_val == "":
        return JSONResponse({"shaped_text": "", "in_chars": 0, "out_chars": 0, "saved_ratio": 0.0, "kept_lines": 0, "total_lines": 0, "steps": ["none"], "mode": "bypass_empty"})
    if not isinstance(raw_text_val, str):
        return JSONResponse({"error": "bad_request", "message": "`text` must be a string"}, status_code=400)
    raw_text = raw_text_val

    text, _ = collapse_carriage_returns(raw_text)
    orig_in_chars = len(text)
    lines = text.split("\n")
    orig_total_lines = len(lines)

    source = str(payload.get("source") or "output")
    intent = str(payload.get("intent") or "")
    said = str(payload.get("said") or "")
    task = str(payload.get("task") or "")
    shape_kind = str(payload.get("shape_kind") or "auto").strip().lower()
    raw_is_read = payload.get("is_read")
    if raw_is_read is not None and not isinstance(raw_is_read, bool):
        return JSONResponse({"error": "bad_request", "message": "`is_read` must be a boolean"}, status_code=400)
    is_read = raw_is_read if raw_is_read is not None else source.startswith("read ")
    try:
        raw_bud = payload.get("budget_chars")
        raw_fl = payload.get("first_line")
        if isinstance(raw_bud, bool) or isinstance(raw_fl, bool):
            raise ValueError("`budget_chars` and `first_line` must be integers")
        budget_chars = max(800, int(raw_bud if raw_bud not in (None, "") else 3000))
        first_line = max(1, int(raw_fl if raw_fl not in (None, "") else 1))
        ex_tmp, max_hops_tmp = _resolve_routing(str(payload.get("thinking") or "low"), payload.get("exit_layer"), payload.get("max_hops"))
    except (TypeError, ValueError) as exc:
        return JSONResponse({"error": "bad_request", "message": str(exc)}, status_code=400)
    number_lines = bool(payload.get("number_lines", False))
    save_spill = bool(payload.get("save_spill", not is_read))
    thinking = str(payload.get("thinking") or "low")
    raw_seen = payload.get("seen_lines")
    raw_cnames = payload.get("conversation_names")
    raw_qnames = payload.get("query_names")
    if (raw_seen is not None and not isinstance(raw_seen, list)) or (
        raw_cnames is not None and not isinstance(raw_cnames, list)
    ) or (raw_qnames is not None and not isinstance(raw_qnames, list)):
        return JSONResponse({"error": "bad_request", "message": "`seen_lines`, `conversation_names`, and `query_names` must be lists"}, status_code=400)
    seen_lines = {int(x) for x in (raw_seen or []) if isinstance(x, int) and not isinstance(x, bool)}
    wrote_text = str(payload.get("wrote_text") or "")
    conv_names = {str(x) for x in (raw_cnames or []) if isinstance(x, str) and len(x) >= 4}
    # Honor explicit `query_names: []` (prose queries) without falling back to prose identifier extraction
    if "query_names" in payload and raw_qnames is not None:
        query_names = {str(x) for x in raw_qnames if isinstance(x, str) and len(x) >= 4}
    else:
        query_names = extract_identifiers(intent or said)

    if shape_kind == "auto":
        target_name = source[5:].strip() if source.startswith("read ") else ""
        if is_read and target_name and _SOURCE_EXT_RE.search(target_name) and len(lines) >= 180:
            shape_kind = "source_whole"
        elif is_read and target_name and _DOC_EXT_RE.search(target_name) and len(lines) >= 80:
            shape_kind = "doc_whole"
        else:
            shape_kind = "other"

    def _bypass_resp(mode_tag: str) -> JSONResponse:
        out_t = "\n".join(f"{first_line + i}|{ln}" for i, ln in enumerate(lines)) if number_lines else text
        return JSONResponse(
            {
                "shaped_text": out_t,
                "in_chars": orig_in_chars,
                "out_chars": len(out_t),
                "saved_ratio": 0.0,
                "kept_lines": len(lines),
                "total_lines": len(lines),
                "kept_line_numbers": list(range(first_line, first_line + len(lines))),
                "folded_spans": [],
                "hidden_norms": [],
                "collapsed_norms": [],
                "steps": ["none"],
                "spill_path": None,
                "input_tokens": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "mode": mode_tag,
            },
            headers={"x-request-id": req_id, "x-fovea-mode": mode_tag},
        )

    # 0. Zero-GPU short seen-only collapse (`omp` short/seenOnly mode)
    if shape_kind == "short_seen":
        s_out = collapse_short_seen(
            lines,
            seen_lines=seen_lines,
            wrote_text=wrote_text,
            first_line=first_line,
            number_lines=number_lines,
            is_read=is_read,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        saved = round(1.0 - (s_out.out_chars / max(orig_in_chars, 1)), 4)
        return JSONResponse(
            {
                "shaped_text": s_out.shaped_text,
                "in_chars": orig_in_chars,
                "out_chars": s_out.out_chars,
                "saved_ratio": saved,
                "kept_lines": s_out.kept_lines,
                "total_lines": len(lines),
                "kept_line_numbers": list(s_out.kept_line_numbers),
                "folded_spans": [],
                "hidden_norms": list(s_out.hidden_norms),
                "collapsed_norms": list(s_out.collapsed_norms),
                "steps": list(s_out.steps),
                "spill_path": None,
                "input_tokens": 0,
                "latency_ms": wall_ms,
                "mode": "omp_short_seen",
            },
            headers={"x-request-id": req_id, "x-fovea-mode": "omp_short_seen"},
        )

    # Exempt ASCII grids and small diffs <= 12K
    if is_grid(lines) or (is_diff(lines) and orig_in_chars <= EXEMPT_DIFF_MAX):
        return _bypass_resp("bypass_exempt")

    # 1. Strictly lossless JSON/CSV compaction (runs on data reads & non-code outputs; NEVER on source/doc/test_run)
    dump_step: tuple[str, ...] = ()
    dump_spill: str | None = None
    target_is_code_or_doc = bool(_SOURCE_EXT_RE.search(source) or _DOC_EXT_RE.search(source))
    if shape_kind not in ("source_whole", "source_ranged", "doc_whole", "test_run") and not target_is_code_or_doc:
        d_out = compact_data_dump(text, spill_dir=state.spill_dir if save_spill else None, source_label=source)
        if d_out is not None:
            if d_out.out_chars <= max(budget_chars, 4_500):
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                saved = round(1.0 - (d_out.out_chars / max(orig_in_chars, 1)), 4)
                _append_trace({"ts": round(time.time(), 2), "source": source[:120], "shape_kind": shape_kind, "steps": ["dump"], "in_chars": orig_in_chars, "out_chars": d_out.out_chars, "saved_ratio": saved, "mode": "omp_dump", "ms": wall_ms})
                return JSONResponse(
                    {
                        "shaped_text": d_out.shaped_text,
                        "in_chars": orig_in_chars,
                        "out_chars": d_out.out_chars,
                        "saved_ratio": saved,
                        "kept_lines": d_out.kept_lines,
                        "total_lines": orig_total_lines,
                        "kept_line_numbers": [],
                        "folded_spans": [],
                        "hidden_norms": [],
                        "collapsed_norms": [],
                        "steps": ["dump"],
                        "spill_path": d_out.spill_path,
                        "input_tokens": 0,
                        "latency_ms": wall_ms,
                        "mode": "omp_dump",
                    },
                    headers={"x-request-id": req_id, "x-fovea-mode": "omp_dump"},
                )
            text = d_out.shaped_text
            lines = text.split("\n")
            seen_lines = set()
            first_line = 1
            dump_step = ("dump",)
            dump_spill = d_out.spill_path

    # 2. Deterministic CPU-only test/lint shaper (0 ms GPU)
    existing_test_spill: str | None = None
    test_line_spans: tuple[tuple[int, int], ...] | None = None
    test_folded_spans: tuple[tuple[int, int], ...] = ()
    if shape_kind == "test_run":
        t_out = shape_test_run(lines, first_line=first_line, number_lines=number_lines, spill_dir=state.spill_dir if save_spill else None, source_label=source)
        if t_out is not None and t_out.out_chars <= 7_800:
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            saved = round(1.0 - (t_out.out_chars / max(orig_in_chars, 1)), 4)
            _append_trace({"ts": round(time.time(), 2), "source": source[:120], "shape_kind": "test_run", "steps": ["tests"], "in_chars": orig_in_chars, "out_chars": t_out.out_chars, "saved_ratio": saved, "mode": "omp_test_run", "ms": wall_ms})
            return JSONResponse(
                {
                    "shaped_text": t_out.shaped_text,
                    "in_chars": orig_in_chars,
                    "out_chars": t_out.out_chars,
                    "saved_ratio": saved,
                    "kept_lines": t_out.kept_lines,
                    "total_lines": orig_total_lines,
                    "kept_line_numbers": list(t_out.kept_line_numbers),
                    "folded_spans": [list(sp) for sp in t_out.folded_spans],
                    "hidden_norms": list(t_out.hidden_norms),
                    "collapsed_norms": list(t_out.collapsed_norms),
                    "steps": ["tests"],
                    "spill_path": t_out.spill_path,
                    "input_tokens": 0,
                    "latency_ms": wall_ms,
                    "mode": "omp_test_run",
                },
                headers={"x-request-id": req_id, "x-fovea-mode": "omp_test_run"},
            )
        if t_out is None and len(text) <= max(budget_chars, 7_800):
            return _bypass_resp("bypass_test_short")
        if t_out is not None:
            # Preserve exact unnumbered lines & file line spans (zero double-numbering on secondary window!)
            lines = list(t_out.raw_view_lines)
            text = "\n".join(lines)
            test_line_spans = t_out.line_spans
            test_folded_spans = t_out.folded_spans
            budget_chars = max(budget_chars, 6000)
            existing_test_spill = t_out.spill_path

    # Short inputs that don't need outline/docs/seen collapse pass straight through
    if shape_kind not in ("source_whole", "doc_whole") and not dump_step and not test_line_spans and len(text) <= budget_chars and not seen_lines and not wrote_text and not any(len(ln) > 400 for ln in lines):
        return _bypass_resp("bypass_short")

    # 3. Clean focused query + full neural scoring with real `keep_frac`
    query = _clean_query(intent, fallback=said or task)
    intent_hits = _count_intent_hits(text, intent or query)
    ex, max_hops = ex_tmp, max_hops_tmp
    quality_mode = bool(payload.get("quality", False)) or thinking.strip().lower() in ("high", "max")

    scored = await _score_text_with_guard(
        query,
        lines,
        source=source,
        budget_chars=budget_chars,
        exit_layer=ex,
        max_hops=max_hops,
        quality_mode=quality_mode,
        is_explicit_file_read=is_read,
        intent_hits=intent_hits,
        request=request,
    )
    if scored is None:
        return Response(status_code=499)
    res, probs, rank_logits, max_logit, unscored_ranges = scored

    # Calibrated flag honors BOTH v1/v2 cognitive bundles and Split CRC bundles
    is_calibrated = ((res.cognitive_probs is not None) or (res.conformal_threshold is not None)) and (not unscored_ranges)
    required_chars: int | None = None
    if is_calibrated and res.conformal_threshold is not None:
        lam = float(res.conformal_threshold)
        required_chars = int(sum(len(lines[i]) + 1 for i in range(len(lines)) if float(probs[i]) >= lam))

    # 4. Whole-file code outline or Markdown section fold
    base_shaped: OmpShapeOutput | None = None
    if shape_kind == "source_whole":
        base_shaped = outline_source(
            lines,
            probs,
            conversation_names=conv_names,
            query_names=query_names,
            first_line=first_line,
            number_lines=number_lines,
        )
    elif shape_kind == "doc_whole":
        base_shaped = fold_markdown_doc(
            lines,
            probs,
            conversation_names=conv_names,
            intent_words=extract_words(intent or said),
            first_line=first_line,
            number_lines=number_lines,
        )

    if base_shaped is not None:
        b_name_out = state.engine.backend_name if state.engine is not None else state.backend
        if base_shaped.out_chars <= max(OUTLINE_WHOLE_MAX, budget_chars):
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            saved = round(1.0 - (base_shaped.out_chars / max(orig_in_chars, 1)), 4)
            step_tag = base_shaped.steps[0] if base_shaped.steps else "outline"
            mode_label = f"{b_name_out}_{res.exit_layer.lower()}_{step_tag}"
            _append_trace({"ts": round(time.time(), 2), "source": source[:120], "query": query[:220], "shape_kind": shape_kind, "steps": list(base_shaped.steps), "total_lines": orig_total_lines, "kept_lines": base_shaped.kept_lines, "in_chars": orig_in_chars, "out_chars": base_shaped.out_chars, "saved_ratio": saved, "max_logit": round(max_logit, 3), "mode": mode_label, "ms": wall_ms})
            return JSONResponse(
                {
                    "shaped_text": base_shaped.shaped_text,
                    "in_chars": orig_in_chars,
                    "out_chars": base_shaped.out_chars,
                    "saved_ratio": saved,
                    "kept_lines": base_shaped.kept_lines,
                    "total_lines": orig_total_lines,
                    "kept_line_numbers": list(base_shaped.kept_line_numbers),
                    "folded_spans": [list(sp) for sp in base_shaped.folded_spans],
                    "unscored_neural_ranges": unscored_ranges,
                    "hidden_norms": list(base_shaped.hidden_norms),
                    "collapsed_norms": list(base_shaped.collapsed_norms),
                    "steps": list(base_shaped.steps),
                    "spill_path": base_shaped.spill_path,
                    "input_tokens": res.input_tokens,
                    "latency_ms": wall_ms,
                    "mode": mode_label,
                },
                headers={"x-request-id": req_id, "x-fovea-mode": mode_label},
            )
        # Huge outline/doc > 9K -> secondary neural window cut preserving file line spans
        view_probs = np.array(
            [float(probs[sp[0] - first_line]) if (sp[0] == sp[1] and 0 <= sp[0] - first_line < len(probs)) else 0.0 for sp in base_shaped.line_spans],
            dtype=np.float64,
        )
        view_rank = (
            np.array(
                [float(rank_logits[sp[0] - first_line]) if (sp[0] == sp[1] and 0 <= sp[0] - first_line < len(rank_logits)) else -10.0 for sp in base_shaped.line_spans],
                dtype=np.float64,
            )
            if rank_logits is not None
            else None
        )
        named_set = set(base_shaped.named_line_numbers)
        win_budget = max(budget_chars, 6500)
        win = shape_window_calibrated(
            lines=base_shaped.raw_view_lines,
            probs=view_probs,
            budget_chars=win_budget,
            intent=query,
            is_read=True,
            is_markdown=(shape_kind == "doc_whole"),
            spill_dir=None,
            source_label=source,
            number_lines=number_lines,
            first_line=first_line,
            seen_lines=seen_lines,
            prior_steps=base_shaped.steps,
            line_spans=base_shaped.line_spans,
            named_lines=named_set,
            source_peaks=base_shaped.source_peaks,
            calibrated=is_calibrated,
            rank_scores=view_rank,
        )
        raw_merged_folds = sorted(set(base_shaped.folded_spans) | set(win.folded_spans))
        all_folds: list[tuple[int, int]] = []
        for fa, fb in raw_merged_folds:
            if all_folds and fa <= all_folds[-1][1] + 1:
                all_folds[-1] = (all_folds[-1][0], max(all_folds[-1][1], fb))
            else:
                all_folds.append((fa, fb))
        comb_hid = tuple(dict.fromkeys([*base_shaped.hidden_norms, *win.hidden_norms]))[:500]
        comb_col = tuple(dict.fromkeys([*base_shaped.collapsed_norms, *win.collapsed_norms]))[:500]
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        saved = round(1.0 - (win.out_chars / max(orig_in_chars, 1)), 4)
        mode_label = f"{b_name_out}_{res.exit_layer.lower()}_{'+'.join(win.steps)}"
        _append_trace({"ts": round(time.time(), 2), "source": source[:120], "query": query[:220], "shape_kind": shape_kind, "steps": list(win.steps), "total_lines": orig_total_lines, "kept_lines": win.kept_lines, "in_chars": orig_in_chars, "out_chars": win.out_chars, "saved_ratio": saved, "max_logit": round(max_logit, 3), "mode": mode_label, "ms": wall_ms})
        return JSONResponse(
            {
                "shaped_text": win.shaped_text,
                "in_chars": orig_in_chars,
                "out_chars": win.out_chars,
                "saved_ratio": saved,
                "kept_lines": win.kept_lines,
                "total_lines": orig_total_lines,
                "kept_line_numbers": list(win.kept_line_numbers),
                "folded_spans": [list(sp) for sp in all_folds],
                "unscored_neural_ranges": unscored_ranges,
                "hidden_norms": list(comb_hid),
                "collapsed_norms": list(comb_col),
                "steps": list(win.steps),
                "spill_path": win.spill_path,
                "input_tokens": res.input_tokens,
                "latency_ms": wall_ms,
                "mode": mode_label,
            },
            headers={"x-request-id": req_id, "x-fovea-mode": mode_label},
        )

    # 5. Calibrated neural window shaper with 4-tier cognitive routing
    eff_mode, eff_budget = resolve_shape_risk_mode(
        abstain_prob=float(res.abstain_prob),
        safe_fold_prob=float(res.safe_fold_prob),
        max_logit=max_logit,
        budget_chars=budget_chars,
        text_len=len(text),
        is_explicit_file_read=is_read,
        intent_hits=intent_hits,
        engine_mode=res.mode,
        conformal_threshold=res.conformal_threshold,
        required_chars=required_chars,
        exists_prob=res.exists_prob,
        cognitive_probs=res.cognitive_probs,
    )
    prior_steps = tuple([*dump_step, *(("tests",) if test_line_spans is not None else ())])
    eff_spill = existing_test_spill or dump_spill
    is_md = shape_kind == "doc_whole" or bool(_DOC_EXT_RE.search(source))
    shaped = shape_window_calibrated(
        lines=lines,
        probs=probs,
        budget_chars=eff_budget,
        intent=query,
        is_read=is_read,
        is_markdown=is_md,
        spill_dir=state.spill_dir if (save_spill and eff_spill is None) else None,
        source_label=source,
        number_lines=number_lines and (not dump_step),
        first_line=first_line,
        seen_lines=seen_lines,
        wrote_text=wrote_text,
        prior_steps=prior_steps,
        line_spans=test_line_spans,
        existing_spill_path=eff_spill,
        calibrated=is_calibrated,
        rank_scores=rank_logits,
    )
    out_text = shaped.shaped_text
    b_name = state.engine.backend_name if state.engine is not None else state.backend
    b_tag = "Fovea" if b_name == "fovea" else b_name
    if eff_mode == "no_match":
        out_text = f"# [{b_tag}-{res.exit_layer} NO_MATCH p={_safe_float(res.abstain_prob):.2f}: no match for current intent; expand [A-B] if needed]\n" + out_text
    elif eff_mode == "uncertain" and _safe_float(res.abstain_prob) >= 0.55:
        out_text = f"# [{b_tag}-{res.exit_layer} UNCERTAIN p={_safe_float(res.abstain_prob):.2f}: widened budget to avoid dropping evidence]\n" + out_text

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    saved = round(1.0 - (len(out_text) / max(orig_in_chars, 1)), 4)
    mode_label = f"{b_name}_{res.exit_layer.lower()}_{eff_mode}"
    merged_folds = sorted(set(test_folded_spans) | set(shaped.folded_spans)) if test_folded_spans else list(shaped.folded_spans)
    _append_trace(
        {
            "ts": round(time.time(), 2),
            "source": source[:120],
            "query": query[:220],
            "shape_kind": shape_kind,
            "steps": list(shaped.steps),
            "explicit_read": is_read,
            "eff_budget": eff_budget,
            "hops": res.hops_used,
            "total_lines": orig_total_lines,
            "kept_lines": shaped.kept_lines,
            "in_chars": orig_in_chars,
            "out_chars": len(out_text),
            "saved_ratio": saved,
            "abstain_prob": round(_safe_float(res.abstain_prob), 3),
            "safe_fold_prob": round(_safe_float(res.safe_fold_prob), 3),
            "max_logit": round(_safe_float(max_logit, -10.0), 3),
            "mode": mode_label,
            "ms": wall_ms,
        }
    )
    return JSONResponse(
        {
            "shaped_text": out_text,
            "in_chars": orig_in_chars,
            "out_chars": len(out_text),
            "saved_ratio": saved,
            "kept_lines": shaped.kept_lines,
            "total_lines": orig_total_lines,
            "kept_line_numbers": ([] if dump_step else list(shaped.kept_line_numbers)),
            "folded_spans": ([] if dump_step else [list(sp) for sp in merged_folds]),
            "unscored_neural_ranges": unscored_ranges,
            "hidden_norms": ([] if dump_step else list(shaped.hidden_norms)),
            "collapsed_norms": ([] if dump_step else list(shaped.collapsed_norms)),
            "steps": list(shaped.steps),
            "spill_path": shaped.spill_path,
            "input_tokens": res.input_tokens,
            "latency_ms": wall_ms,
            "mode": mode_label,
        },
        headers={"x-request-id": req_id, "x-fovea-mode": mode_label},
    )


# ── Streamable-HTTP MCP Endpoint (4 Read-Only Tools) ─────────────────────────────────────────

_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "fovea_find",
        "description": "Semantically rank repository file paths for a query using Fovea.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "root": {"type": "string", "description": "Repository root directory"},
                "query": {"type": "string", "description": "What files or functionality to find"},
                "top_k": {"type": "integer", "default": 15},
                "max_candidates": {"type": "integer", "default": 600},
                "thinking": {"type": "string", "default": "low"},
            },
            "required": ["root", "query"],
        },
    },
    {
        "name": "fovea_read",
        "description": "Read and shape a large file by semantic intent, returning numbered lines and [A-B] fold markers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path to file"},
                "intent": {"type": "string", "description": "What you need from this file"},
                "budget_chars": {"type": "integer", "default": 3600},
                "thinking": {"type": "string", "default": "low"},
            },
            "required": ["path", "intent"],
        },
    },
    {
        "name": "fovea_search",
        "description": "Two-wave semantic repository search: rank candidate files, then extract top matching excerpts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "root": {"type": "string", "description": "Repository root directory"},
                "query": {"type": "string", "description": "Search intent"},
                "top_files": {"type": "integer", "default": 5},
                "budget_per_file": {"type": "integer", "default": 1800},
                "thinking": {"type": "string", "default": "low"},
            },
            "required": ["root", "query"],
        },
    },
    {
        "name": "fovea_rank",
        "description": "Rank an arbitrary list of text items against a query using Fovea.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "items": {"type": "array", "items": {"type": "string"}},
                "top_k": {"type": "integer", "default": 10},
                "thinking": {"type": "string", "default": "low"},
            },
            "required": ["query", "items"],
        },
    },
]


async def _mcp_call_tool(name: str, args: dict[str, Any]) -> str:
    if name == "fovea_find":
        root = Path(str(args["root"])).expanduser().resolve()
        if not root.is_dir():
            return f"Error: directory not found: {root}"
        query = _clean_query(str(args["query"]))
        top_k = max(1, min(100, int(args.get("top_k", 15))))
        max_cands = max(10, min(1500, int(args.get("max_candidates", 600))))
        ex, hops = _resolve_routing(str(args.get("thinking", "low")))
        paths = _discover_repo_files(root, max_files=max_cands)
        if not paths:
            return "(no files found)"
        tree_lines, line_to_path = _group_paths_as_tree(paths)
        native_max = int(getattr(state.engine, "max_native_tokens", 8192)) if state.engine else 8192
        res = await _score_locked(query, tree_lines, source=f"find {root}", max_tokens=native_max, exit_layer=ex, max_hops=hops)
        if res is None:
            return "Error: cancelled"
        probs = _extract_line_probs(res, len(tree_lines))
        scored = [(float(probs[i]), paths[p_idx]) for i, p_idx in enumerate(line_to_path) if p_idx is not None]
        scored.sort(key=lambda x: -x[0])
        return "\n".join(f"{sc:.4f}\t{p}" for sc, p in scored[:top_k])

    if name == "fovea_read":
        p = Path(str(args["path"])).expanduser().resolve()
        if not p.is_file():
            return f"Error: file not found: {p}"
        if p.stat().st_size > MAX_MCP_READ_BYTES:
            return f"Error: file exceeds {MAX_MCP_READ_BYTES} bytes: {p}"
        raw = p.read_bytes()
        if b"\x00" in raw[:8192]:
            return f"Error: binary file refused: {p}"
        text, _ = collapse_carriage_returns(raw.decode("utf-8", errors="replace"))
        lines = text.split("\n")
        query = _clean_query(str(args["intent"]))
        budget = max(800, int(args.get("budget_chars", 3600)))
        ex, hops = _resolve_routing(str(args.get("thinking", "low")))
        scored = await _score_text_with_guard(
            query, lines, source=f"read {p}", budget_chars=budget, exit_layer=ex, max_hops=hops,
            quality_mode=(str(args.get("thinking", "low")).lower() in ("high", "max")),
            is_explicit_file_read=True, intent_hits=_count_intent_hits(text, query),
        )
        if scored is None:
            return "Error: cancelled"
        res, probs, rank_logits, max_logit, unscored_ranges = scored
        is_cal = ((res.cognitive_probs is not None) or (res.conformal_threshold is not None)) and (not unscored_ranges)
        req_chars = (
            int(sum(len(lines[i]) + 1 for i in range(len(lines)) if float(probs[i]) >= float(res.conformal_threshold)))
            if (is_cal and res.conformal_threshold is not None)
            else None
        )
        _, eff_budget = resolve_shape_risk_mode(
            abstain_prob=float(res.abstain_prob), safe_fold_prob=float(res.safe_fold_prob), max_logit=max_logit,
            budget_chars=budget, text_len=len(text), is_explicit_file_read=True,
            intent_hits=_count_intent_hits(text, query), engine_mode=res.mode,
            conformal_threshold=res.conformal_threshold, required_chars=req_chars,
            exists_prob=res.exists_prob, cognitive_probs=res.cognitive_probs,
        )
        shaped = shape_window_calibrated(
            lines=lines, probs=probs, budget_chars=eff_budget, intent=query, is_read=True,
            is_markdown=bool(_DOC_EXT_RE.search(p.name)),
            number_lines=True, first_line=1, calibrated=is_cal, rank_scores=rank_logits,
        )
        return shaped.shaped_text

    if name == "fovea_search":
        root = Path(str(args["root"])).expanduser().resolve()
        if not root.is_dir():
            return f"Error: directory not found: {root}"
        query = _clean_query(str(args["query"]))
        top_files = max(1, min(12, int(args.get("top_files", 5))))
        budget_pf = max(600, int(args.get("budget_per_file", 1800)))
        thinking_str = str(args.get("thinking", "low"))
        ex, hops = _resolve_routing(thinking_str)
        paths = _discover_repo_files(root, max_files=600)
        if not paths:
            return "(no files found)"
        tree_lines, line_to_path = _group_paths_as_tree(paths)
        native_max = int(getattr(state.engine, "max_native_tokens", 8192)) if state.engine else 8192
        w1 = await _score_locked(query, tree_lines, source=f"find {root}", max_tokens=native_max, exit_layer=ex, max_hops=1)
        if w1 is None:
            return "Error: cancelled"
        w1_probs = _extract_line_probs(w1, len(tree_lines))
        ranked = sorted([(float(w1_probs[i]), paths[pi]) for i, pi in enumerate(line_to_path) if pi is not None], key=lambda x: -x[0])[:top_files]
        blocks: list[str] = []
        for fscore, rel in ranked:
            fp = (root / rel).resolve()
            try:
                fp.relative_to(root)
            except ValueError:
                continue  # Never follow symlinks escaping `root`
            try:
                raw = fp.read_bytes()
                if b"\x00" in raw[:4096]:
                    continue
                txt, _ = collapse_carriage_returns(raw.decode("utf-8", errors="replace"))
            except OSError:
                continue
            flines = txt.split("\n")
            sc = await _score_text_with_guard(
                query, flines, source=f"read {rel}", budget_chars=budget_pf, exit_layer=ex, max_hops=hops,
                quality_mode=(thinking_str.lower() in ("high", "max")),
                is_explicit_file_read=True, intent_hits=_count_intent_hits(txt, query),
            )
            if sc is None:
                continue
            res2, p2, rl2, _, unscored = sc
            is_cal = ((res2.cognitive_probs is not None) or (res2.conformal_threshold is not None)) and (not unscored)
            sh = shape_window_calibrated(
                lines=flines, probs=p2, budget_chars=budget_pf, intent=query, is_read=True,
                is_markdown=bool(_DOC_EXT_RE.search(fp.name)),
                number_lines=True, first_line=1, calibrated=is_cal, rank_scores=rl2,
            )
            blocks.append(f"## {rel} (file_score={fscore:.3f})\n{sh.shaped_text}")
        return "\n\n".join(blocks) if blocks else "(no readable matching files)"

    if name == "fovea_rank":
        query = _clean_query(str(args["query"]))
        items = [str(x) for x in (args.get("items") or [])]
        top_k = max(1, min(len(items) or 1, int(args.get("top_k", 10))))
        if not items:
            return "[]"
        ex, hops = _resolve_routing(str(args.get("thinking", "low")))
        flat: list[str] = []
        spans: list[tuple[int, int]] = []
        for it in items:
            sub = it.split("\n") or [""]
            lo = len(flat)
            flat.extend(sub)
            spans.append((lo, len(flat)))
        native_max = int(getattr(state.engine, "max_native_tokens", 8192)) if state.engine else 8192
        res = await _score_locked(query, flat, source="rank", max_tokens=native_max, exit_layer=ex, max_hops=hops)
        if res is None:
            return "[]"
        probs = _extract_line_probs(res, len(flat))
        scored = [
            {"index": idx, "score": round(float(np.max(probs[lo:hi])) if hi > lo else 0.0, 5), "preview": items[idx][:180]}
            for idx, (lo, hi) in enumerate(spans)
        ]
        scored.sort(key=lambda x: -x["score"])
        return json.dumps(scored[:top_k], ensure_ascii=False, indent=2)

    return f"Error: unknown tool '{name}'"


async def mcp_endpoint(request: Request) -> Response:
    try:
        msg = await _read_json_body(request)
    except Exception as exc:
        return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}, status_code=400)

    mid = msg.get("id")
    method = str(msg.get("method") or "")
    raw_params = msg.get("params")
    if raw_params is None:
        params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = raw_params
    else:
        return JSONResponse({"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "`params` must be an object"}}, status_code=400)
    if method == "notifications/initialized" or (mid is None and method.startswith("notifications/")):
        return Response(status_code=202)
    if method == "initialize":
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "protocolVersion": str(params.get("protocolVersion") or "2025-03-26"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fovea", "version": "2.0.0"},
                },
            }
        )
    if method == "tools/list":
        return JSONResponse({"jsonrpc": "2.0", "id": mid, "result": {"tools": _MCP_TOOLS}})
    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") or {}
        try:
            out = await _mcp_call_tool(tname, targs)
            return JSONResponse({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": out}]}})
        except Exception as exc:
            return JSONResponse({"jsonrpc": "2.0", "id": mid, "result": {"isError": True, "content": [{"type": "text", "text": f"Error: {exc}"}]}})
    return JSONResponse({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}})


@contextlib.asynccontextmanager
async def _lifespan(_app: Starlette):
    state.lock = asyncio.Lock()
    state.backend = os.getenv("FOVEA_BACKEND", "fovea").strip().lower()
    state.model_dir = os.getenv("FOVEA_MODEL_DIR", "").strip()
    exit_layer = os.getenv("FOVEA_EXIT_LAYER", "DEEP").strip()
    device = os.getenv("FOVEA_DEVICE", "auto").strip()
    dtype = os.getenv("FOVEA_DTYPE", "auto").strip()
    state.idle_offload_s = float(os.getenv("FOVEA_IDLE_OFFLOAD_S", "300"))
    tp = os.getenv("FOVEA_TRACE_PATH", "").strip()
    state.trace_path = Path(tp) if tp else None

    log.info("Loading backend=%s model_dir=%s device=%s exit=%s", state.backend, state.model_dir, device, exit_layer)
    state.engine = load_scorer_backend(
        backend=state.backend,
        model_dir=state.model_dir,
        exit_layer=exit_layer,
        device=device,
        dtype=dtype,
    )
    state.last_activity_mono = time.monotonic()
    log.info(
        "Fovea ready: backend=%s device=%s kernel=%s static_vram=%.1fMB supports_offload=%s",
        state.engine.backend_name,
        state.engine.device,
        getattr(state.engine, "compute_kernel", "hf"),
        float(getattr(state.engine, "static_vram_mb", 0.0)),
        bool(getattr(state.engine, "supports_offload", False)),
    )
    if state.idle_offload_s > 0 and getattr(state.engine, "supports_offload", False):
        state.offload_task = asyncio.create_task(_idle_offload_loop())
    try:
        yield
    finally:
        if state.offload_task is not None:
            state.offload_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await state.offload_task


app = Starlette(
    routes=[
        Route("/health", health, methods=["GET"]),
        Route("/v1/rank", rank_v1, methods=["GET", "POST"]),
        Route("/v1/shape", shape_v1, methods=["POST"]),
        Route("/v1/offload", offload_now, methods=["POST"]),
        Route("/mcp", mcp_endpoint, methods=["POST"]),
    ],
    lifespan=_lifespan,
)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="fovea serve", description="Run the local Fovea HTTP + MCP server.")
    ap.add_argument("--host", default=os.getenv("FOVEA_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.getenv("FOVEA_PORT", "8787")))
    ap.add_argument("--backend", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--exit-layer", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--idle-offload-s", type=float, default=None)
    ap.add_argument("--trace-path", default=None)
    ns = ap.parse_args()
    if ns.backend is not None:
        os.environ["FOVEA_BACKEND"] = ns.backend
    if ns.model_dir is not None:
        os.environ["FOVEA_MODEL_DIR"] = ns.model_dir
    if ns.exit_layer is not None:
        os.environ["FOVEA_EXIT_LAYER"] = ns.exit_layer
    if ns.device is not None:
        os.environ["FOVEA_DEVICE"] = ns.device
    if ns.dtype is not None:
        os.environ["FOVEA_DTYPE"] = ns.dtype
    if ns.idle_offload_s is not None:
        os.environ["FOVEA_IDLE_OFFLOAD_S"] = str(ns.idle_offload_s)
    if ns.trace_path is not None:
        os.environ["FOVEA_TRACE_PATH"] = ns.trace_path
    uvicorn.run(app, host=ns.host, port=ns.port, log_level="info")


if __name__ == "__main__":
    main()
