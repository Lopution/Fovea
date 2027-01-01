"""Production Resident Server for Fovea-3B (100% drop-in replacement for `spotlight-local.service` on `:8787`).

Serves all 5 endpoints on one resident W4A8/NF4 GPU daemon (~1.59 GB VRAM active, 0 MB VRAM after idle offload):
  1. `GET/POST /v1/spotlight` — 100% wire-compatible with `oh-my-pi` & `spotlight diff/find` (identity/gzip/zstd, 1..32 probes)
  2. `POST /v1/shape`         — calibrated Fovea probability shaper + risk-aware adaptive budgeting + optional `max_hops`
  3. `POST /mcp`              — Streamable HTTP MCP server (`spotlight_read`, `spotlight_find`, `spotlight_search`, `spotlight_rank`)
  4. `POST /v1/offload`       — manual GPU VRAM release (0 MB extra host RAM via safetensors page cache)
  5. `GET /health`            — runtime health, VRAM/RSS, offload & Matryoshka routing metrics
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import anyio
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from mcp.server.mcpserver import MCPServer

try:
    import zstandard as zstd
except ImportError:  # pragma: no cover - optional zstd body decompression
    zstd = None  # type: ignore[assignment]

from fovea.backends import LineScorer, load_scorer_backend
from fovea.device import empty_device_cache, vram_stats_mb
from fovea.metrics import bm25_score_lines
from fovea.omp_shaper import (
    DOC_EXT_RE,
    EXEMPT_DIFF_MAX,
    OUTLINE_WHOLE_MAX,
    SOURCE_EXT_RE,
    OmpShapeOutput,
    SourcePeak,
    collapse_carriage_returns,
    compact_data_dump,
    extract_identifiers,
    extract_words,
    find_wrote_seen_lines,
    fold_markdown_doc,
    is_diff,
    is_grid,
    is_test_source,
    outline_source,
    shape_seen_only,
    shape_test_run,
    shape_window_calibrated,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("fovea-spotlight")

def _default_fovea_home() -> Path:
    env = os.getenv("FOVEA_HOME") or os.getenv("SPOTLIGHT_HOME")
    if env:
        return Path(env).expanduser()
    xdg = os.getenv("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    primary = base / "fovea"
    legacy = base / "local-spotlight"
    if not primary.exists() and legacy.exists():
        return legacy
    return primary


FOVEA_HOME = _default_fovea_home()
MAX_SPOTLIGHT_BODY_BYTES = 32 * 1024 * 1024
MAX_READ_FILE_BYTES = 8 * 1024 * 1024
MAX_SHAPE_SCORE_CHARS = int(os.getenv("FOVEA_MAX_SCORE_CHARS", "80000"))
MAX_SHAPE_HARD_CHARS = int(os.getenv("FOVEA_MAX_HARD_CHARS", "320000"))
MAX_QUESTIONS = 32
DEFAULT_MODEL_DIR = FOVEA_HOME / "models" / "Fovea-3B-v0.2-NF4-Packed"

_RISK_STOPWORDS = frozenset(
    {
        "this", "that", "with", "from", "have", "what", "when", "where", "which", "about",
        "check", "find", "read", "show", "inspect", "look", "locate", "most", "important",
        "code", "file", "files", "line", "lines", "output", "tool", "error", "errors",
        "details", "info", "list", "task", "current", "search", "query", "via", "into",
    }
)


def _count_intent_hits(text: str, intent: str) -> int:
    """Count distinct meaningful intent keywords present in `text` (case-insensitive)."""
    if not intent or not text:
        return 0
    terms = [w for w in extract_words(intent) if len(w) >= 4 and w not in _RISK_STOPWORDS]
    if not terms:
        return 0
    low = text.lower()
    return sum(1 for w in terms[:16] if w in low)


def resolve_shape_risk_mode(
    *,
    abstain_prob: float,
    safe_fold_prob: float,
    max_logit: float,
    budget_chars: int,
    text_len: int,
    is_explicit_file_read: bool,
    intent_hits: int,
    engine_mode: str = "FOCUS_MAP",
    budget_risk_probs: list[float] | None = None,
    conformal_threshold: float | None = None,
    required_chars: int | None = None,
    exists_prob: float | None = None,
    cognitive_probs: dict[str, float] | None = None,
) -> tuple[str, int]:
    """Three-way + Cognitive/Expectile (v1.0) / Split CRC / legacy budget-aware risk router.

    - Cognitive / Expectile v1.0 path (`cognitive_probs is not None`):
      Honors `engine_mode` (`SAFE_FOLD` / `FOCUS_MAP` / `ABSTAIN`) and 3-dim `[exists, is_closed, conflict_or_override]`.
    - Split CRC path (`conformal_threshold is not None and required_chars is not None`):
      * `no_match`: `exists_prob < 0.15` (non-explicit-read, zero intent hits) -> compact `<= 1400`.
      * `safe_fold`: conformal set `required_chars <= budget_chars` -> keep budget.
      * `uncertain`: conformal set exceeds budget -> widen to `min(required_chars, 9000)`.
    - Legacy v0.x path: preserves exact 3-way + `budget_risk_probs` routing.
    """
    if cognitive_probs is not None:
        ex = float(cognitive_probs.get("exists", exists_prob if exists_prob is not None else max(0.0, 1.0 - float(abstain_prob))))
        cl = float(cognitive_probs.get("is_closed", 1.0))
        cf = float(cognitive_probs.get("conflict_or_override", 0.0))
        em = engine_mode.upper()
        if (not is_explicit_file_read) and intent_hits == 0 and (em in ("ABSTAIN", "NO_MATCH") or ex < 0.15):
            return "no_match", min(budget_chars, 1400)
        if em == "SAFE_FOLD" and ex >= 0.55 and cl >= 0.50 and cf <= 0.35:
            return "safe_fold", budget_chars
        proposed = min(int(budget_chars * 1.75), 9000, max(budget_chars, int(text_len * 0.72)))
        return "uncertain", max(budget_chars, proposed)

    if conformal_threshold is not None and required_chars is not None:
        eff_ex = float(exists_prob) if exists_prob is not None else max(0.0, 1.0 - float(abstain_prob))
        if (not is_explicit_file_read) and eff_ex < 0.15 and intent_hits == 0:
            return "no_match", min(budget_chars, 1400)
        # Gate uncertain existence or invalid/infeasible CRC (`<= 0`) BEFORE conformal sizing so low confidence
        # NEVER shrinks `required_chars` into a false `safe_fold`!
        if float(conformal_threshold) <= 0.0 or eff_ex < 0.55:
            proposed = min(int(budget_chars * 1.75), 9000, max(budget_chars, int(text_len * 0.72)))
            return "uncertain", max(budget_chars, proposed)
        if int(required_chars) <= budget_chars:
            return "safe_fold", budget_chars
        widened = max(budget_chars, min(int(required_chars), 9000))
        return "uncertain", widened

    is_no_match = (
        (not is_explicit_file_read)
        and abstain_prob >= 0.85
        and max_logit <= -1.5
        and intent_hits == 0
    )
    if is_no_match:
        return "no_match", min(budget_chars, 1400)

    is_uncertain = (
        abstain_prob >= 0.45
        or max_logit < 0.8
        or (is_explicit_file_read and safe_fold_prob < 0.50)
    )
    if is_uncertain:
        proposed = min(
            int(budget_chars * 1.75),
            9000,
            max(budget_chars, int(text_len * 0.72)),
        )
        widened = max(budget_chars, proposed)
        return "uncertain", widened

    # v0.3+/v0.4 budget-aware risk control: P(miss_90% | 10%, 20%, 30%, 50% token budget)
    if budget_risk_probs and len(budget_risk_probs) >= 4 and text_len > budget_chars:
        bins = (0.10, 0.20, 0.30, 0.50)
        cur_frac = budget_chars / max(text_len, 1)
        cur_idx = 0
        for bi, bf in enumerate(bins):
            if cur_frac >= bf:
                cur_idx = bi
        if float(budget_risk_probs[cur_idx]) >= 0.35:
            target_frac = 0.65
            for bi in range(cur_idx + 1, len(bins)):
                if float(budget_risk_probs[bi]) < 0.25:
                    target_frac = bins[bi]
                    break
            widened = max(budget_chars, min(int(text_len * target_frac), 9000))
            return "uncertain", widened

    if safe_fold_prob >= 0.50 and max_logit >= 1.0:
        return "safe_fold", budget_chars
    eff_mode = "focus_map" if engine_mode.upper() == "ABSTAIN" else engine_mode.lower()
    return eff_mode, budget_chars


def _append_fetchback(entry: dict[str, Any]) -> None:
    """Opt-in FetchBack telemetry log (only writes when FOVEA_FETCHBACK_LOG is explicitly configured)."""
    p_str = os.getenv("FOVEA_FETCHBACK_LOG", "").strip()
    if not p_str:
        return
    try:
        p = Path(p_str).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


class _ServerState:
    engine: LineScorer | None = None
    lock: asyncio.Lock | None = None
    spill_dir: Path = FOVEA_HOME / "spills"
    trace_path: Path | None = None
    backend: str = "fovea"
    exit_layer: str = "L22"
    device: str = "auto"
    dtype: str = "auto"
    use_w4a8: bool | None = None
    model_dir: str | Path = DEFAULT_MODEL_DIR
    model_id: str = "fovea-3b-v0.2"
    idle_offload_s: float = 300.0
    last_activity_mono: float = 0.0
    idle_task: asyncio.Task | None = None


state = _ServerState()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


_SHELL_PRELUDE_RE = re.compile(
    r"^(?:(?:bash|sh|zsh)\s*:\s*)?(?:(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*(?:cd\s+[^&;|\n]+?\s*(?:&&|;)\s*))*",
    re.IGNORECASE,
)
_FILE_SLICE_CMD_RE = re.compile(
    r"^(?:sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*\b|--quiet|--silent)|head\b|tail\b|nl\b|cat\b|bat\b)(?:\s|$)",
    re.IGNORECASE,
)
_HAS_SEARCH_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:rg|grep|egrep|fgrep|fd|find|git\s+grep|git\s+ls-files)\b",
    re.IGNORECASE,
)


def _strip_shell_prelude(text: str) -> str:
    return _SHELL_PRELUDE_RE.sub("", text.strip()).strip()


def _is_explicit_file_read(source: str) -> bool:
    s = _strip_shell_prelude(source).lower()
    if s.startswith("read "):
        return True
    if _HAS_SEARCH_CMD_RE.search(s):
        return False
    return bool(_FILE_SLICE_CMD_RE.match(s))


def _clean_query(raw_q: str, fallback: str = "") -> str:
    # Split on " | " (Pi/AGY segment delimiter), never bare "|" (which splits grep regex `a\|b`).
    segs = [s.strip() for s in re.split(r"\s+\|\s+", raw_q.strip()) if s.strip()]
    kept: list[str] = []
    for seg in segs:
        cleaned = _strip_shell_prelude(seg)
        if not cleaned or _FILE_SLICE_CMD_RE.match(cleaned):
            continue
        kept.append(cleaned)
    if kept:
        return " | ".join(kept)
    fb = fallback.strip()
    if fb:
        return fb[:400]
    stripped = _strip_shell_prelude(raw_q)
    return stripped or raw_q.strip()


def _append_trace(entry: dict[str, Any]) -> None:
    tp = state.trace_path
    if tp is None:
        return
    try:
        tp.parent.mkdir(parents=True, exist_ok=True)
        with tp.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _error_response(status: int, code: str, message: str, request_id: str | None = None) -> JSONResponse:
    headers = {"Cache-Control": "no-store"}
    if request_id:
        headers["x-request-id"] = request_id
    return JSONResponse(status_code=status, content={"error": code, "message": message}, headers=headers)


def _rss_mb() -> float:
    if sys.platform == "linux":
        try:
            for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if ln.startswith("VmRSS:"):
                    return round(int(ln.split()[1]) / 1024.0, 1)
        except OSError:
            pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux/BSD reports KiB
        return round(ru / (1048576.0 if sys.platform == "darwin" else 1024.0), 1)
    except Exception:
        return 0.0


def _vram_stats_mb(device: str | None) -> tuple[float, float]:
    return vram_stats_mb(device)


async def _read_json_body(request: Request, request_id: str) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    raw = await request.body()
    if len(raw) > MAX_SPOTLIGHT_BODY_BYTES:
        return None, _error_response(413, "payload_too_large", "Body exceeds 32 MB limit", request_id)
    encoding = (request.headers.get("content-encoding") or "identity").strip().lower()
    if encoding not in ("identity", "gzip", "zstd"):
        return None, _error_response(
            415, "unsupported_content_encoding", "Fovea accepts identity, gzip or zstd", request_id
        )
    try:
        if encoding == "gzip":
            decoded = gzip.decompress(raw)
        elif encoding == "zstd":
            if zstd is None:
                return None, _error_response(
                    415, "unsupported_content_encoding", "Install `zstandard` to enable zstd decoding", request_id
                )
            dctx = zstd.ZstdDecompressor()
            decoded = dctx.decompress(raw, max_output_size=MAX_SPOTLIGHT_BODY_BYTES)
        else:
            decoded = raw
        payload = json.loads(decoded.decode("utf-8"))
    except Exception as exc:
        return None, _error_response(400, "invalid_request", f"Failed to decode JSON body: {exc}", request_id)
    if not isinstance(payload, dict):
        return None, _error_response(400, "invalid_request", "JSON body must be an object", request_id)
    return payload, None


def _resolve_routing(
    thinking: str = "low",
    exit_override: str | None = None,
    max_hops_override: int | None = None,
) -> tuple[str, int]:
    t = (thinking or "low").strip().lower()
    req_ex = (exit_override or "").strip().upper()
    if req_ex in ("FAST", "DEEP", "AUTO") or re.fullmatch(r"L\d+", req_ex):
        ex = req_ex
    elif t == "fast":
        ex = "FAST"
    elif t in ("balanced", "auto"):
        ex = "AUTO"
    else:
        ex = state.exit_layer
    if max_hops_override is not None:
        hops = max(1, min(6, int(max_hops_override)))
    elif t == "max":
        hops = 4
    else:
        hops = 1
    return ex, hops


async def _score_locked(
    query: str,
    lines: list[str],
    *,
    source: str = "",
    max_tokens: int = 8192,
    exit_layer: str | None = None,
    max_hops: int = 1,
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
                    log.info("Woke %s weights from OS page cache to GPU in %.1f ms", state.engine.backend_name, wake_ms)
            return await anyio.to_thread.run_sync(
                lambda: state.engine.score_document(
                    query,
                    lines,
                    source=source,
                    max_tokens=max_tokens,
                    exit_layer=exit_layer,
                    max_hops=max_hops,
                )
            )
        finally:
            state.last_activity_mono = time.monotonic()


async def _idle_offload_loop() -> None:
    poll_s = min(15.0, max(1.0, state.idle_offload_s / 4.0))
    while True:
        await asyncio.sleep(poll_s)
        eng = state.engine
        if eng is None or state.lock is None or not eng.resident_on_gpu or state.lock.locked():
            continue
        if (time.monotonic() - state.last_activity_mono) < state.idle_offload_s:
            continue
        async with state.lock:
            if not eng.resident_on_gpu:
                continue
            if (time.monotonic() - state.last_activity_mono) < state.idle_offload_s:
                continue
            off_ms = await anyio.to_thread.run_sync(eng.offload_resident_to_cpu)
            alloc_mb, resv_mb = _vram_stats_mb(eng.device)
            log.info(
                "Idle offload completed after %.0fs in %.0f ms (accel alloc=%.1f MB, reserved=%.1f MB)",
                time.monotonic() - state.last_activity_mono,
                off_ms,
                alloc_mb,
                resv_mb,
            )


def _group_paths_as_tree(paths: list[str]) -> tuple[list[str], list[int | None]]:
    groups: OrderedDict[str, list[tuple[int, str]]] = OrderedDict()
    for idx, p in enumerate(paths):
        d, fn = p.rsplit("/", 1) if "/" in p else (".", p)
        groups.setdefault(d, []).append((idx, fn))
    lines: list[str] = []
    line_to_path: list[int | None] = []
    for d, entries in groups.items():
        if len(entries) == 1:
            idx, _ = entries[0]
            lines.append(paths[idx])
            line_to_path.append(idx)
        else:
            lines.append(f"{d}/")
            line_to_path.append(None)
            for idx, fn in entries:
                lines.append(f"  {fn}")
                line_to_path.append(idx)
    return lines, line_to_path


def _list_repo_files(root: Path, max_candidates: int) -> list[str]:
    try:
        proc = subprocess.run(
            ["fd", "--type", "f", "--color", "never"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            paths = [ln.strip().lstrip("./") for ln in proc.stdout.splitlines() if ln.strip()]
            paths.sort()
            return paths[:max_candidates]
    except Exception:
        pass
    skip_dirs = {".git", "node_modules", ".venv", "venv", "target", "__pycache__", "dist", "build", ".next"}
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs and not d.startswith("."))
        rel_dir = Path(dirpath).relative_to(root)
        for fn in sorted(filenames):
            rel = str(rel_dir / fn) if str(rel_dir) != "." else fn
            found.append(rel)
            if len(found) >= max_candidates:
                return found
    return found


def _flatten_items_for_scoring(items: list[str]) -> tuple[list[str], list[tuple[int, int]]]:
    flat: list[str] = []
    ranges: list[tuple[int, int]] = []
    for item in items:
        sub = item.splitlines() or [item]
        lo = len(flat)
        flat.extend(sub)
        ranges.append((lo, len(flat)))
    return flat, ranges


def _aggregate_item_probs(line_logits: np.ndarray, ranges: list[tuple[int, int]]) -> list[float]:
    probs = _sigmoid(line_logits)
    out: list[float] = []
    for lo, hi in ranges:
        if hi <= lo:
            out.append(0.0)
        else:
            out.append(round(float(np.max(probs[lo:hi])), 6))
    return out


# ---------------------------------------------------------------------------
# Streamable HTTP MCP Server (4 read-only tools, zero shell execution)
# ---------------------------------------------------------------------------

mcp_server = MCPServer(
    "spotlight",
    instructions=(
        "Local Fovea-3B-v0.2 attention model (0 output tokens, 1.59 GB VRAM active, auto-offloads to 0 MB idle). "
        "Use `spotlight_search` for two-wave repo file discovery + calibrated key-line extraction, "
        "`spotlight_read` for large files (>300 lines; `thinking='max'` enables 4-hop chain tracing), "
        "`spotlight_find` for semantic path ranking, and `spotlight_rank` for arbitrary item lists."
    ),
)


@mcp_server.tool()
async def spotlight_read(
    path: str,
    intent: str,
    budget_chars: int = 3200,
    thinking: Literal["low", "max"] = "low",
) -> str:
    """Read a large text file and use Fovea-3B-v0.2 to keep lines relevant to `intent`.

    Hidden regions are replaced by `… [A-B]` (1-based line numbers). Use `thinking="max"` for 4-hop chain tracing.
    """
    p = Path(path).expanduser()
    if not p.is_file():
        raise ValueError(f"File not found: {p}")
    size = p.stat().st_size
    if size > MAX_READ_FILE_BYTES:
        raise ValueError(f"File too large for spotlight_read ({size:,} bytes > {MAX_READ_FILE_BYTES:,} byte limit)")
    raw_bytes = p.read_bytes()
    if b"\x00" in raw_bytes[:8192]:
        raise ValueError(f"Refusing to read binary file: {p}")
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    budget = max(800, min(int(budget_chars), 24000))

    if len(text) <= budget or len(lines) <= 20:
        numbered = "\n".join(f"{i + 1}|{ln}" for i, ln in enumerate(lines))
        return f"# {p} ({len(lines)} lines, shown whole)\n{numbered}"

    ex, hops = _resolve_routing(thinking)
    q = intent.strip() or "Locate the most important code, errors, or definitions."
    native_max_toks = int(getattr(state.engine, "max_native_tokens", 8192)) if state.engine is not None else 8192
    t0 = time.perf_counter()
    res = await _score_locked(q, lines, source=f"read {p}", max_tokens=native_max_toks, exit_layer=ex, max_hops=hops)
    assert res is not None
    probs = (
        res.line_probs.astype(np.float64)
        if (res.line_probs is not None and len(res.line_probs) == len(lines))
        else _sigmoid(res.line_logits).astype(np.float64)
    )
    for i, ln in enumerate(lines):
        if not ln.strip():
            probs[i] = 0.0
    shaped = shape_window_calibrated(
        lines=lines,
        probs=probs,
        budget_chars=budget,
        intent=q,
        is_read=True,
        spill_dir=None,
        source_label=str(p),
        number_lines=True,
        calibrated=(res.conformal_threshold is not None),
        rank_scores=res.line_logits,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    saved_pct = (1.0 - shaped.out_chars / max(shaped.in_chars, 1)) * 100.0
    mode_lbl = f"fovea_{res.exit_layer.lower()}_{res.mode.lower()}"
    header = (
        f"# {p} ({shaped.kept_lines}/{shaped.total_lines} lines shown, saved {saved_pct:.0f}%, "
        f"mode={mode_lbl}, hops={res.hops_used}, {ms:.0f}ms, {res.input_tokens} tok)\n"
        f"# Gap markers `… [A-B]` are 1-based line ranges in {p}.\n"
    )
    return header + shaped.shaped_text


@mcp_server.tool()
async def spotlight_find(
    root: str,
    query: str,
    top_k: int = 20,
    max_candidates: int = 600,
    thinking: Literal["low", "max"] = "low",
) -> str:
    """Semantically rank repository file paths under `root` for `query` using Fovea-3B-v0.2."""
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise ValueError(f"Directory not found: {root_path}")
    cap = max(20, min(int(max_candidates), 2000))
    k = max(1, min(int(top_k), 100))

    paths = await anyio.to_thread.run_sync(_list_repo_files, root_path, cap)
    if not paths:
        return f"No files found under {root_path}"
    if len(paths) <= k:
        return f"# {root_path} ({len(paths)} files, all shown)\n" + "\n".join(paths)

    ex = "FAST" if thinking == "low" else "DEEP"
    t0 = time.perf_counter()
    tree_lines, line_to_path = _group_paths_as_tree(paths)
    q = f"Find the source files in this repository that implement: {query}"
    res = await _score_locked(q, tree_lines, source="git ls-files", exit_layer=ex, max_hops=1)
    assert res is not None
    tree_probs = _sigmoid(res.line_logits)
    scores = [0.0] * len(paths)
    for li, pidx in enumerate(line_to_path):
        if pidx is not None:
            scores[pidx] = float(tree_probs[li])
    order = sorted(range(len(paths)), key=lambda i: -scores[i])[:k]
    ms = (time.perf_counter() - t0) * 1000.0
    out_lines = [
        f"# spotlight_find under {root_path} (top {len(order)} of {len(paths)} files, mode=fovea_{res.exit_layer.lower()}, {ms:.0f}ms)"
    ]
    for rank, idx in enumerate(order, 1):
        out_lines.append(f"{rank:2d}. [{scores[idx]:.3f}] {paths[idx]}")
    return "\n".join(out_lines)


@mcp_server.tool()
async def spotlight_search(
    root: str,
    query: str,
    top_files: int = 5,
    budget_per_file: int = 1800,
    max_candidates: int = 600,
    thinking: Literal["low", "max"] = "low",
) -> str:
    """Two-wave cascade search: Wave 1 ranks repository paths (fast L16), Wave 2 extracts calibrated line ranges (L22)."""
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise ValueError(f"Directory not found: {root_path}")
    cap = max(20, min(int(max_candidates), 2000))
    n_files = max(1, min(int(top_files), 10))
    budget = max(600, min(int(budget_per_file), 6000))

    paths = await anyio.to_thread.run_sync(_list_repo_files, root_path, cap)
    if not paths:
        return f"No files found under {root_path}"

    t0 = time.perf_counter()
    if len(paths) > n_files:
        tree_lines, line_to_path = _group_paths_as_tree(paths)
        q_find = f"Find the source files in this repository that implement: {query}"
        w1 = await _score_locked(q_find, tree_lines, source="git ls-files", exit_layer="FAST", max_hops=1)
        assert w1 is not None
        tree_probs = _sigmoid(w1.line_logits)
        scores = [0.0] * len(paths)
        for li, pidx in enumerate(line_to_path):
            if pidx is not None:
                scores[pidx] = float(tree_probs[li])
        ranked = sorted(range(len(paths)), key=lambda i: -scores[i])
    else:
        scores = [1.0] * len(paths)
        ranked = list(range(len(paths)))

    ex_w2, hops_w2 = _resolve_routing(thinking)
    sections: list[str] = []
    shown_indices: set[int] = set()
    for idx in ranked:
        if len(sections) >= n_files:
            break
        rel = paths[idx]
        fp = root_path / rel
        try:
            if not fp.is_file():
                continue
            size = fp.stat().st_size
            if size == 0 or size > MAX_READ_FILE_BYTES:
                continue
            raw_bytes = fp.read_bytes()
            if b"\x00" in raw_bytes[:8192]:
                continue
            text = raw_bytes.decode("utf-8", errors="replace")
        except OSError:
            continue

        shown_indices.add(idx)
        lines = text.splitlines()
        if len(text) <= budget or len(lines) <= 25:
            numbered = "\n".join(f"{i + 1}|{ln}" for i, ln in enumerate(lines))
            sections.append(f"## [{scores[idx]:.3f}] {rel} ({len(lines)} lines, whole)\n{numbered}")
            continue

        native_max_toks = int(getattr(state.engine, "max_native_tokens", 8192)) if state.engine is not None else 8192
        res = await _score_locked(query, lines, source=f"read {fp}", max_tokens=native_max_toks, exit_layer=ex_w2, max_hops=hops_w2)
        assert res is not None
        probs = (
            res.line_probs.astype(np.float64)
            if (res.line_probs is not None and len(res.line_probs) == len(lines))
            else _sigmoid(res.line_logits).astype(np.float64)
        )
        for li, ln in enumerate(lines):
            if not ln.strip():
                probs[li] = 0.0
        shaped = shape_window_calibrated(
            lines=lines,
            probs=probs,
            budget_chars=budget,
            intent=query,
            is_read=True,
            spill_dir=None,
            source_label=str(fp),
            number_lines=True,
            calibrated=(res.conformal_threshold is not None),
            rank_scores=res.line_logits,
        )
        saved_pct = (1.0 - shaped.out_chars / max(shaped.in_chars, 1)) * 100.0
        sections.append(
            f"## [{scores[idx]:.3f}] {rel} ({shaped.kept_lines}/{shaped.total_lines} lines, saved {saved_pct:.0f}%, mode=fovea_{res.exit_layer.lower()})\n"
            + shaped.shaped_text
        )

    other_cands = [f"[{scores[i]:.3f}] {paths[i]}" for i in ranked if i not in shown_indices][:10]
    total_ms = (time.perf_counter() - t0) * 1000.0
    out = [
        f"# spotlight_search under {root_path} (extracted {len(sections)} of {len(paths)} files, {total_ms:.0f}ms)",
        "# Gap markers `… [A-B]` are 1-based line ranges in each file.",
        "",
        "\n\n".join(sections),
    ]
    if other_cands:
        out.append("\n# Other top candidate files:\n" + "\n".join(f"- {c}" for c in other_cands))
    return "\n".join(out)


@mcp_server.tool()
async def spotlight_rank(
    items: list[str],
    intent: str,
    source: str = "items",
    top_k: int = 20,
    thinking: Literal["low", "max"] = "low",
) -> str:
    """Rank an arbitrary list of text items (log lines, commits, grep hits, turns) by relevance to `intent`."""
    if not items:
        return "No items provided."
    k = max(1, min(int(top_k), len(items)))
    ex, hops = _resolve_routing(thinking)
    q = intent.strip() or "Locate the most relevant items."
    flat, ranges = _flatten_items_for_scoring(items)
    t0 = time.perf_counter()
    res = await _score_locked(q, flat, source=source, exit_layer=ex, max_hops=hops)
    assert res is not None
    scores = _aggregate_item_probs(res.line_logits, ranges)
    order = sorted(range(len(items)), key=lambda i: -scores[i])[:k]
    ms = (time.perf_counter() - t0) * 1000.0
    out_lines = [
        f"# spotlight_rank (top {len(order)} of {len(items)} items, mode=fovea_{res.exit_layer.lower()}, {ms:.0f}ms, {res.input_tokens} tok)"
    ]
    for idx in order:
        preview = items[idx].replace("\n", " ↵ ")
        if len(preview) > 260:
            preview = preview[:260] + "…"
        out_lines.append(f"[{idx}] ({scores[idx]:.3f}) {preview}")
    return "\n".join(out_lines)


mcp_http_app = mcp_server.streamable_http_app(streamable_http_path="/mcp")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.lock = asyncio.Lock()
    state.last_activity_mono = time.monotonic()
    if state.engine is None:
        log.info(
            "Loading backend=%s model=%s (exit=%s, device=%s, dtype=%s, idle_offload=%.0fs) from %s ...",
            state.backend,
            state.model_id,
            state.exit_layer,
            state.device,
            state.dtype,
            state.idle_offload_s,
            state.model_dir,
        )
        state.engine = load_scorer_backend(
            state.backend,
            model_dir=state.model_dir,
            exit_layer=state.exit_layer,
            device=state.device,
            dtype=state.dtype,
            use_w4a8=state.use_w4a8,
        )
    exits = list(getattr(state.engine, "available_exits", None) or sorted(getattr(state.engine, "heads_by_exit", {}).keys()))
    log.info(
        "Fovea Server ready! backend=%s model=%s device=%s kernel=%s exits=%s idle_offload=%.0fs static_vram=%.1f MB load=%.2fs mcp=/mcp",
        state.engine.backend_name,
        state.model_id,
        state.engine.device,
        state.engine.compute_kernel,
        exits,
        state.idle_offload_s,
        state.engine.static_vram_mb,
        state.engine.load_time_s,
    )
    if state.idle_offload_s > 0 and state.engine.device in ("cuda", "mps", "xpu"):
        state.idle_task = asyncio.create_task(_idle_offload_loop())
    try:
        async with mcp_server.session_manager.run():
            yield
    finally:
        if state.idle_task is not None:
            state.idle_task.cancel()
            try:
                await state.idle_task
            except asyncio.CancelledError:
                pass
        if state.engine is not None:
            empty_device_cache(state.engine.device)


app = FastAPI(title="Fovea-3B Spotlight & MCP Service", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    eng = state.engine
    alloc_mb, resv_mb = _vram_stats_mb(eng.device if eng else None)
    idle_for = round(max(0.0, time.monotonic() - state.last_activity_mono), 1) if state.last_activity_mono else 0.0
    exits = list(getattr(eng, "available_exits", None) or sorted(getattr(eng, "heads_by_exit", {}).keys())) if eng else []
    return {
        "status": "ok",
        "backend": eng.backend_name if eng else state.backend,
        "model": getattr(eng, "model_id", None) or state.model_id,
        "model_dir": str(eng.model_dir if eng else state.model_dir),
        "device": eng.device if eng else state.device,
        "dtype": str(eng.dtype).replace("torch.", "") if eng else state.dtype,
        "default_exit": getattr(eng, "exit_layer", state.exit_layer) if eng else state.exit_layer,
        "available_exits": exits,
        "quant": (
            "bnb_int8"
            if (eng and getattr(eng, "_is_bnb_int8", False))
            else ("nf4" if (eng and eng.packed_checkpoint) else "none")
        ),
        "compute_kernel": eng.compute_kernel if eng else None,
        "packed_checkpoint": eng.packed_checkpoint if eng else False,
        "resident_on_gpu": eng.resident_on_gpu if eng else False,
        "idle_offload_s": state.idle_offload_s,
        "idle_for_s": idle_for,
        "offload_count": eng.offload_count if eng else 0,
        "last_wake_ms": round(eng.last_wake_ms, 1) if eng else 0.0,
        "load_time_s": round(eng.load_time_s, 2) if eng else 0.0,
        "static_vram_mb": round(eng.static_vram_mb, 1) if eng else 0.0,
        "current_vram_mb": alloc_mb,
        "reserved_vram_mb": resv_mb,
        "rss_mb": _rss_mb(),
        "endpoints": {
            "spotlight": "/v1/spotlight",
            "shape": "/v1/shape",
            "offload": "/v1/offload",
            "mcp": "/mcp",
        },
        "modes": {
            "fast": "Matryoshka L16 exit (16 layers, fastest path/coarse ranking)",
            "default": f"Matryoshka {state.exit_layer} exit (calibrated SpotlightHeads + Expectile risk gate)",
            "max": "Matryoshka L22 + 4-hop iterative query expansion (multi-hop chains)",
        },
    }


@app.post("/v1/offload")
async def manual_offload_http() -> JSONResponse:
    eng = state.engine
    if eng is None or state.lock is None:
        return _error_response(503, "not_ready", "Engine not initialized")
    async with state.lock:
        was_on_gpu = eng.resident_on_gpu
        off_ms = await anyio.to_thread.run_sync(eng.offload_resident_to_cpu) if was_on_gpu else 0.0
    alloc_mb, resv_mb = _vram_stats_mb(eng.device)
    return JSONResponse(
        status_code=200,
        content={
            "offloaded": was_on_gpu,
            "offload_ms": round(off_ms, 1),
            "resident_on_gpu": eng.resident_on_gpu,
            "current_vram_mb": alloc_mb,
            "reserved_vram_mb": resv_mb,
            "rss_mb": _rss_mb(),
        },
    )


@app.get("/v1/spotlight")
async def spotlight_access_probe() -> Response:
    """Exact `oh-my-pi` access probe: MUST return HTTP 204 No Content."""
    return Response(status_code=204, headers={"Cache-Control": "no-store", "x-request-id": str(uuid.uuid4())})


@app.post("/v1/spotlight")
async def spotlight_rank_http(request: Request) -> Response:
    """Wire-compatible with `oh-my-pi` `SpotlightClient.rank` & `spotlight diff/find` (`POST /v1/spotlight`)."""
    req_id = str(uuid.uuid4())
    payload, err = await _read_json_body(request, req_id)
    if err is not None:
        return err
    assert payload is not None

    items = payload.get("items")
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        return _error_response(400, "invalid_request", "`items` must be a string[]", req_id)
    raw_q = payload.get("questions")
    if not isinstance(raw_q, dict) or not raw_q or len(raw_q) > MAX_QUESTIONS:
        return _error_response(400, "invalid_request", f"`questions` must be a non-empty object (1..{MAX_QUESTIONS})", req_id)

    st = payload.get("state") if isinstance(payload.get("state"), dict) else {}
    task = str(st.get("task") or payload.get("task") or "")
    said = str(st.get("said") or payload.get("said") or "")
    intent = str(payload.get("intent") or st.get("intent") or "")
    source = str(payload.get("source") or "items")
    thinking = str(payload.get("thinking") or "low")
    ex, hops = _resolve_routing(thinking, payload.get("exit_layer"), payload.get("max_hops"))

    if not items:
        return JSONResponse(
            status_code=200,
            content={"answers": {str(qid): {"scores": []} for qid in raw_q}, "usage": {"input_tokens": 0}},
            headers={"x-request-id": req_id, "stencil-cost-usd": "0", "x-spotlight-mode": f"fovea_{ex.lower()}"},
        )

    flat_lines, item_ranges = _flatten_items_for_scoring(items)
    answers: dict[str, dict[str, list[float]]] = {}
    total_toks = 0
    ctx_base = " | ".join(p for p in (intent.strip(), task.strip()[:300], said.strip()[:200]) if p)

    for qid, qval in raw_q.items():
        if isinstance(qval, dict):
            probe = str(qval.get("probe") or qval.get("query") or "")
        elif isinstance(qval, str):
            probe = qval
        else:
            return _error_response(400, "invalid_request", f"Invalid question entry for {qid!r}", req_id)
        if "{intent}" in probe and intent.strip():
            probe = probe.replace("{intent}", intent.strip())
        # Clean trailing backtick probe phrasing into natural query + context
        clean_probe = probe.rstrip("` ").strip()
        q_str = f"{clean_probe} | {ctx_base}".strip(" |") if ctx_base and ctx_base not in clean_probe else (clean_probe or ctx_base or "Find the most important items.")
        res = await _score_locked(q_str, flat_lines, source=source, exit_layer=ex, max_hops=hops, request=request)
        if res is None:
            return Response(status_code=499)
        total_toks += res.input_tokens
        answers[str(qid)] = {"scores": _aggregate_item_probs(res.line_logits, item_ranges)}

    return JSONResponse(
        status_code=200,
        content={"answers": answers, "usage": {"input_tokens": total_toks}},
        headers={
            "x-request-id": req_id,
            "stencil-cost-usd": "0",
            "x-spotlight-mode": f"fovea_{ex.lower()}",
        },
    )


@app.post("/v1/shape")
async def shape_http(request: Request) -> Response:
    req_id = str(uuid.uuid4())
    payload, err = await _read_json_body(request, req_id)
    if err is not None:
        return err
    assert payload is not None

    text = payload.get("text")
    if not isinstance(text, str):
        return _error_response(400, "invalid_request", "`text` must be a string", req_id)

    t0 = time.perf_counter()
    orig_in_chars = len(text)
    text, cr_saved = collapse_carriage_returns(text)

    task = str(payload.get("task") or "")
    said = str(payload.get("said") or "")
    intent = str(payload.get("intent") or "")
    source = str(payload.get("source") or "tool")
    thinking = str(payload.get("thinking") or "low")
    budget_chars = max(600, min(int(payload.get("budget_chars") or 3000), 24000))
    save_spill = bool(payload.get("save_spill", True))
    number_lines = bool(payload.get("number_lines", False))
    first_line = max(1, int(payload.get("first_line") or 1))
    raw_seen = payload.get("seen_lines")
    seen_lines = {int(x) for x in raw_seen} if isinstance(raw_seen, list) and raw_seen else set()
    wrote_text = str(payload.get("wrote_text") or "")
    shape_kind = str(payload.get("shape_kind") or "auto").strip().lower()
    raw_names = payload.get("conversation_names")
    conv_names: set[str] = {str(x) for x in raw_names if isinstance(x, str) and len(x) >= 4} if isinstance(raw_names, list) else set()
    conv_names |= extract_identifiers(f"{intent}\n{said}\n{task}")

    is_explicit_file_read = (
        bool(payload["is_read"])
        if ("is_read" in payload and payload["is_read"] is not None)
        else _is_explicit_file_read(source)
    )
    lines = text.splitlines()

    # Merge `CallCuts.wrote` same-call echo lines (for THIS call only; never persisted to session seenPairs!)
    if wrote_text and not is_explicit_file_read:
        wrote_min_run = 3 if shape_kind == "short_seen" else 4
        wrote_hits = find_wrote_seen_lines(lines, wrote_text, first_line=first_line, min_run=wrote_min_run)
        if wrote_hits:
            seen_lines |= wrote_hits
    eff_seen_lines: set[int] | None = seen_lines or None

    def _bypass_resp(mode_tag: str) -> JSONResponse:
        rendered = "\n".join(f"{first_line + i}|{ln}" for i, ln in enumerate(lines)) if number_lines else text
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        saved_r = round(1.0 - (len(rendered) / max(orig_in_chars, 1)), 4) if cr_saved > 0 else 0.0
        return JSONResponse(
            status_code=200,
            content={
                "shaped_text": rendered,
                "in_chars": orig_in_chars,
                "out_chars": len(rendered),
                "saved_ratio": max(0.0, saved_r),
                "kept_lines": len(lines),
                "total_lines": len(lines),
                "kept_line_numbers": [first_line + i for i in range(len(lines))],
                "folded_spans": [],
                "hidden_norms": [],
                "collapsed_norms": [],
                "steps": ["cr"] if cr_saved > 0 else ["none"],
                "spill_path": None,
                "input_tokens": 0,
                "latency_ms": wall_ms,
                "mode": mode_tag,
            },
            headers={"x-request-id": req_id, "x-spotlight-mode": mode_tag},
        )

    # 1. Short, ASCII grid, or <=12K unified diff -> bypass verbatim (0 ms GPU)
    if shape_kind == "short_seen":
        seen_out = shape_seen_only(
            lines,
            eff_seen_lines or set(),
            is_read=is_explicit_file_read,
            first_line=first_line,
            number_lines=number_lines,
        )
        if seen_out is None:
            return _bypass_resp("bypass_short")
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        saved_r = round(1.0 - (seen_out.out_chars / max(orig_in_chars, 1)), 4)
        return JSONResponse(
            status_code=200,
            content={
                "shaped_text": seen_out.shaped_text,
                "in_chars": orig_in_chars,
                "out_chars": seen_out.out_chars,
                "saved_ratio": saved_r,
                "kept_lines": seen_out.kept_lines,
                "total_lines": seen_out.total_lines,
                "kept_line_numbers": list(seen_out.kept_line_numbers),
                "folded_spans": [],
                "hidden_norms": [],
                "collapsed_norms": list(seen_out.collapsed_norms),
                "steps": list(seen_out.steps),
                "spill_path": None,
                "input_tokens": 0,
                "latency_ms": wall_ms,
                "mode": "omp_seen_only",
            },
            headers={"x-request-id": req_id, "x-spotlight-mode": "omp_seen_only"},
        )

    if len(lines) <= 10 or is_grid(lines):
        return _bypass_resp("bypass_grid" if is_grid(lines) else "bypass_short")
    if is_diff(lines) and len(text) <= EXEMPT_DIFF_MAX:
        return _bypass_resp("bypass_diff")

    # Determine effective `shape_kind` when caller leaves `"auto"`
    src_path_hint = source.strip().split()[-1] if source.strip() else ""
    if shape_kind == "auto":
        if is_test_source(source) and not is_explicit_file_read:
            shape_kind = "test_run"
        elif is_explicit_file_read and first_line == 1:
            if SOURCE_EXT_RE.search(src_path_hint):
                shape_kind = "source_whole"
            elif DOC_EXT_RE.search(src_path_hint):
                shape_kind = "doc_whole"

    # 1b. Lossless data dump compaction (omp dumps.ts + compact.ts, 0 ms GPU!)
    dump_step: tuple[str, ...] = ()
    dump_spill: str | None = None
    if shape_kind not in ("test_run", "doc_whole", "source_ranged"):
        is_src_like = shape_kind == "source_whole" or bool(SOURCE_EXT_RE.search(src_path_hint))
        verbatim_ref = src_path_hint if is_explicit_file_read else None
        compacted = compact_data_dump(text, is_source=is_src_like, verbatim_ref=verbatim_ref)
        if compacted is not None:
            comp_text, _ = compacted
            if (not is_explicit_file_read) and save_spill:
                from fovea.omp_shaper import _write_spill
                dump_spill = _write_spill(text, state.spill_dir, source)
                if dump_spill and comp_text.startswith("[display only:"):
                    comp_text = comp_text.replace("]", f"; verbatim: {dump_spill}]", 1)
            text = comp_text
            lines = text.splitlines()
            dump_step = ("dump",)
            # If compaction alone brought output under valve threshold (3900), return with 0 ms GPU!
            if len(text) <= max(budget_chars, 3_900):
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                saved_r = round(1.0 - (len(text) / max(orig_in_chars, 1)), 4)
                return JSONResponse(
                    status_code=200,
                    content={
                        "shaped_text": text,
                        "in_chars": orig_in_chars,
                        "out_chars": len(text),
                        "saved_ratio": saved_r,
                        "kept_lines": len(lines),
                        "total_lines": len(lines),
                        "kept_line_numbers": [first_line + i for i in range(len(lines))],
                        "folded_spans": [],
                        "hidden_norms": [],
                        "collapsed_norms": [],
                        "steps": ["dump"],
                        "spill_path": dump_spill,
                        "input_tokens": 0,
                        "latency_ms": wall_ms,
                        "mode": "omp_dump",
                    },
                    headers={"x-request-id": req_id, "x-spotlight-mode": "omp_dump"},
                )

    # Short check (for non-outline/non-doc/non-test paths)
    if shape_kind not in ("source_whole", "doc_whole", "test_run") and len(text) <= budget_chars:
        return _bypass_resp("bypass_short")

    # 2. Deterministic CPU-only test/lint shaper (omp test-runs.ts, 0 ms GPU!)
    if shape_kind == "test_run":
        test_out = shape_test_run(
            lines,
            first_line=first_line,
            number_lines=number_lines,
            spill_dir=state.spill_dir if save_spill else None,
            source_label=source,
        )
        if test_out is not None and test_out.out_chars <= 7_800:
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            saved_ratio = round(1.0 - (test_out.out_chars / max(orig_in_chars, 1)), 4)
            _append_trace(
                {
                    "ts": round(time.time(), 2),
                    "source": source[:120],
                    "shape_kind": "test_run",
                    "steps": list(test_out.steps),
                    "total_lines": len(lines),
                    "kept_lines": test_out.kept_lines,
                    "in_chars": orig_in_chars,
                    "out_chars": test_out.out_chars,
                    "saved_ratio": saved_ratio,
                    "mode": "omp_test_run",
                    "ms": wall_ms,
                }
            )
            return JSONResponse(
                status_code=200,
                content={
                    "shaped_text": test_out.shaped_text,
                    "in_chars": orig_in_chars,
                    "out_chars": test_out.out_chars,
                    "saved_ratio": saved_ratio,
                    "kept_lines": test_out.kept_lines,
                    "total_lines": test_out.total_lines,
                    "kept_line_numbers": list(test_out.kept_line_numbers),
                    "folded_spans": [],
                    "hidden_norms": list(test_out.hidden_norms),
                    "collapsed_norms": list(test_out.collapsed_norms),
                    "steps": list(test_out.steps),
                    "spill_path": test_out.spill_path,
                    "input_tokens": 0,
                    "latency_ms": wall_ms,
                    "mode": "omp_test_run",
                },
                headers={"x-request-id": req_id, "x-spotlight-mode": "omp_test_run"},
            )
        if test_out is None and len(text) <= max(budget_chars, 7_800):
            return _bypass_resp("bypass_test_short")
        if test_out is not None and test_out.out_chars > 7_800:
            # Still > 7.8K after folding passing lines: score the cleaned failure lines & window to 2x budget
            test_lines = test_out.shaped_text.splitlines()
            if test_lines and test_lines[-1].startswith("[cut: "):
                test_lines = test_lines[:-1]
            lines = test_lines
            budget_chars = max(budget_chars, 6000)
            existing_test_spill = test_out.spill_path
        else:
            existing_test_spill = None
    else:
        existing_test_spill = None

    fallback_q = f"{said.strip()[:240]} | {task.strip()[:280]}".strip(" |")
    if intent.strip():
        query = _clean_query(intent, fallback=fallback_q)
    elif said.strip():
        query = _clean_query(f"{said.strip()[:300]} | {task.strip()[:280]}".strip(" |"))
    elif task.strip():
        query = _clean_query(task)
    else:
        query = "Locate the most important code, errors, or definitions."

    ex, max_hops = _resolve_routing(thinking, payload.get("exit_layer"), payload.get("max_hops"))
    quality_mode = bool(payload.get("quality", False)) or str(thinking).strip().lower() in ("high", "max")
    # Oversized document handling (eliminates >80K zero-padding blind spots):
    # - `<= MAX_SHAPE_SCORE_CHARS` (80K): full neural pass with requested exit layer.
    # - `80K .. MAX_SHAPE_HARD_CHARS` (320K) or `quality_mode`: full sliding-window neural scan
    #   using fast L16 when thinking=="low" (58-250ms/window, matching L22 ranking AUC).
    # - `> MAX_SHAPE_HARD_CHARS` in fast mode: head 48K + tail 48K neural scan + normalized BM25
    #   lexical fallback for the middle span (never zero-padded; reported in `unscored_neural_ranges`).
    total_chars_now = len(text)
    native_max_toks = int(getattr(state.engine, "max_native_tokens", 8192)) if state.engine is not None else 8192
    unscored_neural_ranges: list[list[int]] = []
    if total_chars_now <= MAX_SHAPE_SCORE_CHARS:
        res = await _score_locked(
            query, lines, source=source, max_tokens=native_max_toks, exit_layer=ex, max_hops=max_hops, request=request
        )
        if res is None:
            return Response(status_code=499)
        probs = (
            res.line_probs.astype(np.float64)
            if (res.line_probs is not None and len(res.line_probs) == len(lines))
            else _sigmoid(res.line_logits).astype(np.float64)
        )
        rank_logits_full: np.ndarray | None = res.line_logits
        max_logit = float(np.max(res.line_logits)) if len(res.line_logits) else -10.0
    elif quality_mode or total_chars_now <= MAX_SHAPE_HARD_CHARS:
        eff_ex = "FAST" if (not quality_mode and max_hops <= 1 and not payload.get("exit_layer")) else ex
        res = await _score_locked(
            query, lines, source=source, max_tokens=native_max_toks, exit_layer=eff_ex, max_hops=max_hops, request=request
        )
        if res is None:
            return Response(status_code=499)
        probs = (
            res.line_probs.astype(np.float64)
            if (res.line_probs is not None and len(res.line_probs) == len(lines))
            else _sigmoid(res.line_logits).astype(np.float64)
        )
        rank_logits_full = res.line_logits
        max_logit = float(np.max(res.line_logits)) if len(res.line_logits) else -10.0
    else:
        eff_ex = "FAST" if (max_hops <= 1 and not payload.get("exit_layer")) else ex
        acc_h, h_end = 0, 0
        while h_end < len(lines) and acc_h + len(lines[h_end]) + 1 <= 48_000:
            acc_h += len(lines[h_end]) + 1
            h_end += 1
        acc_t, t_start = 0, len(lines)
        while t_start > h_end and acc_t + len(lines[t_start - 1]) + 1 <= 48_000:
            t_start -= 1
            acc_t += len(lines[t_start]) + 1
        sub_lines = lines[:h_end] + lines[t_start:]
        res = await _score_locked(
            query, sub_lines, source=source, max_tokens=native_max_toks, exit_layer=eff_ex, max_hops=1, request=request
        )
        if res is None:
            return Response(status_code=499)
        full_logits = np.full(len(lines), -10.0, dtype=np.float32)
        full_logits[:h_end] = res.line_logits[:h_end]
        full_logits[t_start:] = res.line_logits[h_end : h_end + (len(lines) - t_start)]
        if res.line_probs is not None and len(res.line_probs) == len(sub_lines):
            probs = np.zeros(len(lines), dtype=np.float64)
            probs[:h_end] = res.line_probs[:h_end]
            probs[t_start:] = res.line_probs[h_end : h_end + (len(lines) - t_start)]
        else:
            probs = _sigmoid(full_logits).astype(np.float64)
        if t_start > h_end:
            mid_lines = lines[h_end:t_start]
            bm = bm25_score_lines(query, mid_lines)
            bm_max = float(np.max(bm)) if len(bm) else 0.0
            if bm_max > 1e-6:
                probs[h_end:t_start] = 0.05 + 0.60 * np.clip(bm / bm_max, 0.0, 1.0)
            else:
                probs[h_end:t_start] = 0.05
            unscored_neural_ranges.append([h_end + 1, t_start])
        rank_logits_full = None if unscored_neural_ranges else full_logits
        max_logit = float(np.max(res.line_logits)) if len(res.line_logits) else -10.0

    for i, ln in enumerate(lines):
        if not re.search(r"\S", ln):
            probs[i] = 0.0

    # Never let uncalibrated >320K BM25 middle fallback pollute Split CRC or disable lexical fallback
    is_calibrated = (res.conformal_threshold is not None) and (not unscored_neural_ranges)
    required_chars: int | None = None
    if is_calibrated and res.conformal_threshold is not None:
        crc_lam = float(res.conformal_threshold)
        required_chars = int(sum(len(lines[i]) + 1 for i in range(len(lines)) if float(probs[i]) >= crc_lam))

    # 3. Structural Code Outline (`source_whole`) or Markdown Fold (`doc_whole`)
    # NOTE (v1.0 security boundary): HTTP `/v1/shape` is strictly pure-text and NEVER reads local files via bash_command/cwd.
    base_shaped: OmpShapeOutput | None = None

    if shape_kind == "source_whole":
        base_shaped = outline_source(
            lines,
            probs,
            conversation_names=conv_names,
            first_line=first_line,
            number_lines=number_lines,
        )
    elif shape_kind == "doc_whole":
        base_shaped = fold_markdown_doc(
            lines,
            probs,
            conversation_names=conv_names,
            intent_words=extract_words(f"{intent} {said}"),
            first_line=first_line,
            number_lines=number_lines,
        )

    if base_shaped is not None:
        # Clean outlines / folded docs <= 9,000 chars bypass secondary window cutting (exact `omp` rule!)
        if base_shaped.out_chars <= max(OUTLINE_WHOLE_MAX, budget_chars):
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            saved_ratio = round(1.0 - (base_shaped.out_chars / max(orig_in_chars, 1)), 4)
            step_tag = base_shaped.steps[0] if base_shaped.steps else "outline"
            mode_label = f"fovea_{res.exit_layer.lower()}_{step_tag}"
            _append_trace(
                {
                    "ts": round(time.time(), 2),
                    "source": source[:120],
                    "query": query[:220],
                    "shape_kind": shape_kind,
                    "steps": list(base_shaped.steps),
                    "total_lines": len(lines),
                    "kept_lines": base_shaped.kept_lines,
                    "folded_spans": len(base_shaped.folded_spans),
                    "in_chars": orig_in_chars,
                    "out_chars": base_shaped.out_chars,
                    "saved_ratio": saved_ratio,
                    "max_logit": round(max_logit, 3),
                    "mode": mode_label,
                    "ms": wall_ms,
                }
            )
            return JSONResponse(
                status_code=200,
                content={
                    "shaped_text": base_shaped.shaped_text,
                    "in_chars": orig_in_chars,
                    "out_chars": base_shaped.out_chars,
                    "saved_ratio": saved_ratio,
                    "kept_lines": base_shaped.kept_lines,
                    "total_lines": base_shaped.total_lines,
                    "kept_line_numbers": list(base_shaped.kept_line_numbers),
                    "folded_spans": [list(sp) for sp in base_shaped.folded_spans],
                    "hidden_norms": list(base_shaped.hidden_norms),
                    "collapsed_norms": list(base_shaped.collapsed_norms),
                    "steps": list(base_shaped.steps),
                    "spill_path": base_shaped.spill_path,
                    "input_tokens": res.input_tokens,
                    "latency_ms": wall_ms,
                    "mode": mode_label,
                },
                headers={"x-request-id": req_id, "x-spotlight-mode": mode_label},
            )
        # Huge outline/doc > 9,000 chars -> secondary window cut preserving exact 1-based file `line_spans`
        # and growing budget (up to 12K) to hold conversation-named bodies (omp shape.ts:673-677)!
        view_probs = np.array(
            [
                float(probs[sp[0] - first_line]) if (sp[0] == sp[1] and 0 <= sp[0] - first_line < len(probs)) else 0.0
                for sp in base_shaped.line_spans
            ],
            dtype=np.float64,
        )
        named_set = set(base_shaped.named_line_numbers)
        named_chars = sum(
            len(base_shaped.raw_view_lines[idx]) + 1
            for idx, sp in enumerate(base_shaped.line_spans)
            if sp[0] == sp[1] and sp[0] in named_set
        )
        win_budget = max(budget_chars, min(EXEMPT_DIFF_MAX, max(budget_chars, 6500) + named_chars))
        view_rank = (
            np.array(
                [
                    float(rank_logits_full[sp[0] - first_line])
                    if (sp[0] == sp[1] and 0 <= sp[0] - first_line < len(rank_logits_full))
                    else -10.0
                    for sp in base_shaped.line_spans
                ],
                dtype=np.float64,
            )
            if rank_logits_full is not None
            else None
        )
        win = shape_window_calibrated(
            lines=base_shaped.raw_view_lines,
            probs=view_probs,
            budget_chars=win_budget,
            intent=intent or query,
            is_read=True,
            spill_dir=None,
            source_label=source,
            number_lines=number_lines,
            first_line=first_line,
            seen_lines=eff_seen_lines,
            prior_steps=base_shaped.steps,
            line_spans=base_shaped.line_spans,
            named_lines=named_set,
            source_peaks=base_shaped.source_peaks,
            calibrated=is_calibrated,
            rank_scores=view_rank,
        )
        comb_hid = tuple(dict.fromkeys([*base_shaped.hidden_norms, *win.hidden_norms]))[:500]
        comb_col = tuple(dict.fromkeys([*base_shaped.collapsed_norms, *win.collapsed_norms]))[:500]
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        saved_ratio = round(1.0 - (win.out_chars / max(orig_in_chars, 1)), 4)
        mode_label = f"fovea_{res.exit_layer.lower()}_{'+'.join(win.steps)}"
        return JSONResponse(
            status_code=200,
            content={
                "shaped_text": win.shaped_text,
                "in_chars": orig_in_chars,
                "out_chars": win.out_chars,
                "saved_ratio": saved_ratio,
                "kept_lines": win.kept_lines,
                "total_lines": len(lines),
                "kept_line_numbers": list(win.kept_line_numbers),
                "folded_spans": [list(sp) for sp in base_shaped.folded_spans],
                "hidden_norms": list(comb_hid),
                "collapsed_norms": list(comb_col),
                "steps": list(win.steps),
                "spill_path": win.spill_path,
                "input_tokens": res.input_tokens,
                "latency_ms": wall_ms,
                "mode": mode_label,
            },
            headers={"x-request-id": req_id, "x-spotlight-mode": mode_label},
        )

    # 4. Calibrated Fovea Window Shaper with explicit 3-way + Split CRC / budget-aware risk routing
    intent_hits = _count_intent_hits(text, intent or query)
    eff_mode, eff_budget = resolve_shape_risk_mode(
        abstain_prob=float(res.abstain_prob),
        safe_fold_prob=float(res.safe_fold_prob),
        max_logit=max_logit,
        budget_chars=budget_chars,
        text_len=len(text),
        is_explicit_file_read=is_explicit_file_read,
        intent_hits=intent_hits,
        engine_mode=res.mode,
        budget_risk_probs=res.budget_risk_probs,
        conformal_threshold=res.conformal_threshold,
        required_chars=required_chars,
        exists_prob=res.exists_prob,
        cognitive_probs=res.cognitive_probs,
    )

    prior_w_steps = tuple([*dump_step, *(("tests",) if existing_test_spill else ())])
    eff_existing_spill = existing_test_spill or dump_spill
    shaped = shape_window_calibrated(
        lines=lines,
        probs=probs,
        budget_chars=eff_budget,
        intent=intent or query,
        is_read=is_explicit_file_read,
        spill_dir=state.spill_dir if (save_spill and eff_existing_spill is None) else None,
        source_label=source,
        number_lines=number_lines and (not dump_step),
        first_line=first_line,
        seen_lines=eff_seen_lines,
        prior_steps=prior_w_steps,
        existing_spill_path=eff_existing_spill,
        preview_chars=orig_in_chars,
        calibrated=is_calibrated,
        rank_scores=rank_logits_full,
    )
    out_text = shaped.shaped_text
    b_name = state.engine.backend_name if state.engine is not None else state.backend
    b_tag = "Fovea" if b_name == "fovea" else b_name
    if eff_mode == "no_match":
        note = (
            f"# [{b_tag}-{res.exit_layer} NO_MATCH p={res.abstain_prob:.2f}: no match for current intent; "
            f"showing compact overview — expand [A-B] if needed]\n"
        )
        out_text = note + out_text
    elif eff_mode == "uncertain" and res.abstain_prob >= 0.55:
        note = (
            f"# [{b_tag}-{res.exit_layer} UNCERTAIN p={res.abstain_prob:.2f}: widened budget to avoid dropping evidence]\n"
        )
        out_text = note + out_text

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    saved_ratio = round(1.0 - (len(out_text) / max(orig_in_chars, 1)), 4)
    mode_label = f"{b_name}_{res.exit_layer.lower()}_{eff_mode}"

    _append_trace(
        {
            "ts": round(time.time(), 2),
            "source": source[:120],
            "query": query[:220],
            "shape_kind": shape_kind,
            "steps": list(shaped.steps),
            "explicit_read": is_explicit_file_read,
            "eff_budget": eff_budget,
            "hops": res.hops_used,
            "total_lines": len(lines),
            "kept_lines": shaped.kept_lines,
            "in_chars": orig_in_chars,
            "out_chars": len(out_text),
            "saved_ratio": saved_ratio,
            "abstain_prob": round(res.abstain_prob, 3),
            "safe_fold_prob": round(res.safe_fold_prob, 3),
            "budget_risk_probs": [round(float(x), 3) for x in res.budget_risk_probs] if res.budget_risk_probs else None,
            "max_logit": round(max_logit, 3),
            "mode": mode_label,
            "ms": wall_ms,
        }
    )

    return JSONResponse(
        status_code=200,
        content={
            "shaped_text": out_text,
            "in_chars": orig_in_chars,
            "out_chars": len(out_text),
            "saved_ratio": saved_ratio,
            "kept_lines": shaped.kept_lines,
            "total_lines": shaped.total_lines,
            "kept_line_numbers": list(shaped.kept_line_numbers),
            "folded_spans": [list(sp) for sp in shaped.folded_spans],
            "unscored_neural_ranges": unscored_neural_ranges,
            "folded_by_path": {},
            "hidden_norms": list(shaped.hidden_norms),
            "collapsed_norms": list(shaped.collapsed_norms),
            "steps": list(shaped.steps),
            "spill_path": shaped.spill_path,
            "input_tokens": res.input_tokens,
            "latency_ms": wall_ms,
            "mode": mode_label,
            "required_chars": required_chars,
        },
        headers={"x-request-id": req_id, "x-spotlight-mode": mode_label},
    )


@app.post("/v1/fetchback")
async def fetchback_http(request: Request) -> Response:
    """Optional opt-in endpoint for adapters to record turn-t fold-recovery events (`FOVEA_FETCHBACK_LOG`)."""
    req_id = str(uuid.uuid4())
    payload, err = await _read_json_body(request, req_id)
    if err is not None:
        return err
    assert payload is not None
    enabled = bool(os.getenv("FOVEA_FETCHBACK_LOG", "").strip())
    if enabled:
        _append_fetchback(
            {
                "ts": round(time.time(), 2),
                "source": str(payload.get("source") or "")[:200],
                "original_query": str(payload.get("original_query") or "")[:1200],
                "recovered_span": payload.get("recovered_span"),
                "folded_spans": payload.get("folded_spans"),
                "event": str(payload.get("event") or "fold_recovery")[:64],
            }
        )
    return JSONResponse(status_code=200, content={"recorded": enabled})


# Mount MCP Streamable HTTP app at `/` last so exact `/mcp` resolves with zero 307 redirect
app.mount("/", mcp_http_app)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fovea Shaper & MCP Resident Server")
    ap.add_argument(
        "--backend",
        default=os.getenv("FOVEA_BACKEND", "fovea"),
        help="Scorer backend: 'fovea' (default), 'bm25', 'swe-pruner', or 'module.path:factory'",
    )
    ap.add_argument(
        "--model-dir",
        "--model",
        dest="model_dir",
        default=os.getenv("FOVEA_MODEL_DIR", os.getenv("SPOTLIGHT_MODEL_DIR", str(DEFAULT_MODEL_DIR))),
        help="Local checkpoint directory (packed NF4 or standard HF) or HuggingFace repo ID",
    )
    ap.add_argument(
        "--device",
        default=os.getenv("FOVEA_DEVICE", os.getenv("SPOTLIGHT_DEVICE", "auto")),
        choices=["auto", "cuda", "mps", "xpu", "cpu"],
        help="Target accelerator device (default: auto -> cuda/mps/xpu/cpu)",
    )
    ap.add_argument(
        "--dtype",
        default=os.getenv("FOVEA_DTYPE", os.getenv("SPOTLIGHT_DTYPE", "auto")),
        choices=["auto", "fp16", "bf16", "fp32"],
        help="Compute dtype (default: auto)",
    )
    ap.add_argument(
        "--no-w4a8",
        action="store_true",
        help="Disable Triton W4A8 INT8 Tensor Core path and use NF4 FP16/BF16/FP32",
    )
    ap.add_argument(
        "--exit-layer",
        default=os.getenv("FOVEA_EXIT_LAYER", os.getenv("SPOTLIGHT_EXIT_LAYER", "DEEP")),
        help="Exit layer selector: DEEP (default), FAST, AUTO, or explicit layer tag such as L16/L22/L24",
    )
    ap.add_argument("--host", default=os.getenv("FOVEA_HOST", os.getenv("SPOTLIGHT_HOST", "127.0.0.1")))
    ap.add_argument("--port", type=int, default=int(os.getenv("FOVEA_PORT", os.getenv("SPOTLIGHT_PORT", "8787"))))
    ap.add_argument(
        "--idle-offload-s",
        type=float,
        default=float(os.getenv("FOVEA_IDLE_OFFLOAD_S", os.getenv("SPOTLIGHT_IDLE_OFFLOAD_S", "300"))),
    )
    ap.add_argument(
        "--trace-path",
        type=Path,
        default=Path(os.environ["FOVEA_TRACE_PATH"]) if os.getenv("FOVEA_TRACE_PATH") else None,
    )
    args = ap.parse_args()

    state.backend = args.backend
    state.model_dir = args.model_dir
    state.device = args.device
    state.dtype = args.dtype
    state.use_w4a8 = False if args.no_w4a8 else None
    state.exit_layer = args.exit_layer.upper()
    state.idle_offload_s = max(0.0, float(args.idle_offload_s))
    state.trace_path = args.trace_path
    uvicorn.run(app, host=args.host, port=args.port, workers=1, log_level="info")


if __name__ == "__main__":
    main()
