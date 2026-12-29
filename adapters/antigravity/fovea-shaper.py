#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Antigravity PostToolUse transparent `omp`-grade Spotlight shaper.

Automatically shapes large `read_file` / `view_file`, `run_command`, and MCP (`call_mcp_tool` /
`read_resource`) results in place via `overwriteResult` using the local Fovea-3B-v0.2 daemon
(`http://127.0.0.1:8787/v1/shape`):
  - Full `oh-my-pi` safety invariants:
      * Structural code outlining (`source_whole` >200L & >5.5K, incl. `.dart`) + `<=9K` outline exemption.
      * Markdown section folding (`doc_whole` >100L & >6K, all `#` headings kept; `AGENTS/CLAUDE/GEMINI/SKILL/CONTRIBUTING.md` exempt).
      * Deterministic CPU test/lint shaper (`test_run`: `\r` collapse + keep all failures/asserts/diffs/summaries/tail, 0 ms GPU).
      * Full per-conversation `ShapeState` persisted with file locking:
          - `folded[absPath]` recovery -> re-reads of folded spans (`<=12K`) returned 100% verbatim!
          - `hidden` (`>=24` chars) & `last_collapsed` (`>=12` chars) re-ask detection (`<=12K`) -> 100% verbatim!
          - Automatic compaction detection (`cache_read_tokens` drop >40% or `stepIdx` rollback) -> resets stale seen/folded state (prevents post-compaction `↺ [1-N]` black holes!).
          - `edit_file`/`write_file` mutation tracking -> clears `last_collapsed` (and `sig=[mtime_ns, size]` auto-invalidates edited file folds).
      * Category exemptions: spill page-backs (`isPageBack`), unified diffs `<=12K`, agent programs (`python3`/heredoc) 2x threshold (`>7.8K/80L`), narrow ranged reads & shell slices verbatim.
  - 100% fail-open: Linux/WSL2 only; daemon unreachable, timeout, error, or low savings -> returns `{}` untouched.
"""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

SPOTLIGHT_URL = os.getenv("FOVEA_URL", os.getenv("SPOTLIGHT_LOCAL_URL", "http://127.0.0.1:8787")).rstrip("/") + "/v1/shape"
HTTP_TIMEOUT_S = 15.0
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_SEEN_DIR = Path("/tmp/spotlight-hook-seen")
_MAX_FILE_BYTES = 8 * 1024 * 1024
_MAX_READ_GPU_CHARS = 256_000
_MAX_CMD_GPU_CHARS = 64_000
_MAX_SEEN_PAIRS = 12_000
_MAX_HIDDEN_LINES = 4_000
_MAX_CONV_NAMES = 400
_MIN_PAIR_DEDUP_RUN = 4

_EXEMPT_MAX_CHARS = 12_000
_WITNESS_CHARS = 12
_AGAIN_CHARS = 24
_REASK_MIN_LINES = 3

_SOURCE_WHOLE_MIN_LINES = 200
_SOURCE_WHOLE_MIN_CHARS = 4_500
_DOC_WHOLE_MIN_LINES = 80
_DOC_WHOLE_MIN_CHARS = 6_000
_OTHER_WHOLE_MIN_LINES = 250
_OTHER_WHOLE_MIN_CHARS = 8_000
_WHOLE_ABS_CAP_CHARS = 14_000

_NARROW_MAX_LINES = 220
_NARROW_MAX_CHARS = 9_500
_EXPAND_MAX_LINES = 350
_EXPAND_MAX_CHARS = 14_000
_WIDE_MIN_CHARS = 9_500

_CMD_SEARCH_MIN_CHARS = 2_600
_CMD_SEARCH_MIN_LINES = 40
_CMD_PROGRAM_MIN_CHARS = 7_800
_CMD_PROGRAM_MIN_LINES = 40
_CMD_OTHER_MIN_CHARS = 3_900
_CMD_OTHER_MIN_LINES = 40
_SHELL_SLICE_MAX_LINES = 300
_SHELL_SLICE_MAX_CHARS = 14_000
_MCP_MIN_CHARS = 3_900
_MCP_MIN_LINES = 40

_READ_MIN_SAVED_CHARS = 1_000
_READ_MIN_SAVED_RATIO = 0.20
_CMD_MIN_SAVED_CHARS = 400
_CMD_MIN_SAVED_RATIO = 0.20

_READ_TOOLS = {"read_file", "view_file"}
_MCP_TOOLS = {"call_mcp_tool", "read_resource"}
_PATH_ARG_KEYS = ("Path", "TargetFile", "AbsolutePath", "file_path", "path")
_EXEMPT_PREFIXES: tuple[Path, ...] = (
    (Path.home() / ".gemini").resolve(),
    (Path.home() / ".claude").resolve(),
    (Path.home() / ".codex").resolve(),
    (Path.home() / ".config" / "agent-rules").resolve(),
    (Path.home() / ".local" / "share" / "fovea" / "spills").resolve(),
)
_EXEMPT_BASENAMES = {
    "AGENTS.md", "CLAUDE.md", "GEMINI.md", "SKILL.md", "CONTRIBUTING.md",
    "hooks.json", "config.json", "mcp_config.json",
}
_BINARY_MEDIA_EXTS = {
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".heif", ".ico", ".bmp",
    ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".odt", ".odp",
    ".xls", ".xlsx", ".ods",
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac",
    ".mp4", ".webm", ".mkv", ".mov",
    ".zip", ".tar", ".gz", ".zst", ".7z", ".apk", ".jar", ".ttf", ".otf", ".woff2",
    ".so", ".dll", ".exe", ".bin", ".o", ".a", ".safetensors", ".sqlite", ".db",
}
_MAX_THINKING_CHARS = 12_000
_FOCUSED_THINKING_CHARS = 360
_TRANSCRIPT_TAIL_BYTES = 196_608

_SOURCE_EXT_RE = re.compile(
    r"\.(?:dart|pyi?|js|jsx|ts|tsx|mts|cts|mjs|cjs|rs|go|java|kts?|c|cc|cpp|h|hpp|"
    r"cu|cuh|m|mm|cs|rb|php|scala|swift|lua|luau|vue|svelte|qml|css|sh|bash|zsh|fish|cmake|zig)$",
    re.IGNORECASE,
)
_DOC_EXT_RE = re.compile(r"\.(?:md|mdx|rst)$", re.IGNORECASE)
_BARE_DELIM_RE = re.compile(r"^[{}()\[\];,.*|:=+\-`\"'\\/#\s]*$")
_SEARCH_CMD_RE = re.compile(r"(?:^|[;&|]\s*)(?:rg|grep|egrep|fgrep|fd|find|git\s+grep|git\s+ls-files)\b")
_SPOTLIGHT_CMD_RE = re.compile(r"(?:^|[|;&]\s*)(?:[^\s|;&]*\/)?spotlight(?:\s|$)")
_SPILL_PATH_RE = re.compile(
    r"(?:\.local/share/(?:fovea|local-spotlight)/spills/spotlight-[a-zA-Z0-9_-]+\.log|\.system_generated/steps/\d+/output\.txt)"
)
_TEST_CMD_RE = re.compile(
    r"(?:^|[;&|\n]\s*)(?:[A-Za-z_]\w*=\S+\s+|systemd-run\s+(?:--\S+(?:=\S+)?|-p\s+\S+|\s)+|"
    r"(?:bash|sh)\s+(?:-[A-Za-z]+\s+)?|npx\s+|bunx\s+|uv\s+run\s+|poetry\s+run\s+|python3?\s+-m\s+)*"
    r"(?:(?:\S*/)?(?:flutter\s+(?:test|analyze)|dart\s+(?:test|analyze)|"
    r"(?:bench_verify|verify|run_tests)\.sh|pytest|py\.test|vitest|jest|mocha|tox|nox|"
    r"eslint|ruff|mypy|tsc|biome|playwright\s+test|cargo\s+(?:test|clippy|check)|go\s+test|"
    r"golangci-lint|(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:test|lint|typecheck)|"
    r"make\s+(?:test|lint|check)|gradle\w*\s+.*test))\b",
    re.IGNORECASE,
)
_PROGRAM_CMD_RE = re.compile(r"<<-?\s*['\"]?\w+|(?:^|[;&|\n]\s*)(?:python3?|node|perl|Rscript|ruby|julia)\b")
_CR_IMPORTANT_FRAME_RE = re.compile(
    r"\[E\]|\b(?:FAIL(?:ED|URE)?|ERROR|Exception|AssertionError|panicked|Some tests failed)\b"
)
_SHELL_PRELUDE_RE = re.compile(
    r"^(?:(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*(?:cd\s+[^&;|\n]+?\s*(?:&&|;)\s*))*",
    re.IGNORECASE,
)
_SHELL_SLICE_SINGLE_RE = re.compile(
    r"^(?:"
    r"sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*\s+|--quiet\s+|--silent\s+)"
    r"|head\s+(?:-n\s*\+?\d+|-\d+)\s+"
    r"|tail\s+(?:-n\s*\+?\d+|-\d+)\s+"
    r"|awk\s+(?:-[a-zA-Z]+\s+\S+\s+)*['\"][^'\"]*\bNR\b"
    r")"
)
_SHELL_SLICE_PIPE_RE = re.compile(
    r"^(?:nl(?:\s+-[a-zA-Z0-9]+)*|cat(?:\s+-[a-zA-Z]*n[a-zA-Z]*)?|sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*|--quiet|--silent))\s+[^|;&]+\|\s*"
    r"(?:"
    r"sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*|--quiet|--silent)"
    r"|head\s+(?:-n\s*\+?\d+|-\d+)"
    r"|tail\s+(?:-n\s*\+?\d+|-\d+)"
    r"|nl(?:\s+-[a-zA-Z0-9]+)*"
    r"|awk\s+(?:-[a-zA-Z]+\s+\S+\s+)*['\"][^'\"]*\bNR\b"
    r")"
)
_SHELL_WHOLE_FILE_RE = re.compile(
    r"^(?:cat(?:\s+-[a-zA-Z]+)*|nl(?:\s+-[a-zA-Z0-9]+)*|bat(?:\s+-[a-zA-Z0-9=-]+)*)\s+[^|;&>]+$"
)
_SHELL_TRIVIAL_SEG_RE = re.compile(r"^(?:cd\s+[^|;&>]+|echo(?:\s+[^|;&>]+)?|printf\s+[^|;&>]+)$")
_GENERIC_PATH_TOKENS = {
    "test", "tests", "page", "dart", "core", "spec", "app", "lib", "src", "file",
    "impl", "util", "utils", "main", "index", "mod", "init", "helper", "helpers",
    "feature", "features", "widget", "widgets", "common", "shared", "types", "model",
}
_STOP_IDENTS = {
    "const", "final", "class", "async", "await", "return", "import", "export", "static",
    "override", "void", "bool", "true", "false", "null", "this", "super", "switch", "while",
    "catch", "throw", "finally", "function", "interface", "typedef", "struct", "trait",
    "public", "private", "protected", "abstract", "extends", "implements", "package", "module",
    "default", "continue", "break", "yield", "typeof", "instanceof", "undefined", "none", "self",
    "find", "check", "read", "inspect", "show", "lines", "line", "file", "files", "code", "output",
}
_TARGET_FILE_RE = re.compile(
    r"([A-Za-z0-9_.-]+\.(?:dart|py|ts|tsx|js|jsx|go|rs|java|kt|c|cc|cpp|h|hpp|md|mdx|yaml|yml|json|toml|sh))"
)
_TARGET_DIR_RE = re.compile(r"(?:^|[\s\"'=/])([A-Za-z0-9_-]+)/")
_EXIT_HEADER_RE = re.compile(
    r"^(?:Duration:\s*[^\n]+\n)?Command exited with code (\d+)\.\n+(?:Command output:\n)?",
    re.DOTALL,
)


def _to_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _is_under_exempt(resolved: Path) -> bool:
    if resolved.name in _EXEMPT_BASENAMES:
        return True
    for root in _EXEMPT_PREFIXES:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _clean_text(s: str, limit: int) -> str:
    s = re.sub(r"</?(?:USER_REQUEST|ADDITIONAL_METADATA|SYSTEM_MESSAGE)>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:limit]


def _unquote_arg(val: Any) -> str:
    s = str(val or "").strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                return decoded
        except Exception:
            pass
    return s


def _extract_identifiers(text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for ident in re.findall(r"[A-Za-z_$][\w$]*", text):
        if len(ident) < 4 or ident.lower() in _STOP_IDENTS or ident in seen:
            continue
        seen.add(ident)
        out.append(ident)
    return out


def _extract_target_tokens(raw: str) -> list[str]:
    if not raw:
        return []
    toks: list[str] = []
    seen: set[str] = set()

    def _add(t: str) -> None:
        low = t.lower()
        if len(low) >= 4 and low not in _GENERIC_PATH_TOKENS and low not in seen:
            seen.add(low)
            toks.append(low)

    for m in _TARGET_FILE_RE.finditer(raw):
        stem = m.group(1).rsplit(".", 1)[0]
        _add(stem)
        _add(re.sub(r"[_.-]+", "", stem))
        for part in re.split(r"[_.-]+", stem):
            _add(part)
    for m in _TARGET_DIR_RE.finditer(raw):
        _add(m.group(1))
    toks.sort(key=len, reverse=True)
    return toks


def _collapse_carriage_returns(text: str) -> tuple[str, int]:
    """Collapse terminal `\\r` progress overwrites while preserving any failure frames."""
    if "\r" not in text:
        return text, 0
    out: list[str] = []
    for ln in text.split("\n"):
        if "\r" not in ln:
            out.append(ln)
            continue
        frames = [seg.rstrip() for seg in ln.split("\r") if seg.rstrip()]
        if not frames:
            out.append("")
            continue
        final = frames[-1]
        for fr in frames[:-1]:
            if _CR_IMPORTANT_FRAME_RE.search(fr) and fr != final:
                out.append(fr)
        out.append(final)
    collapsed = "\n".join(out)
    return collapsed, max(0, len(text) - len(collapsed))


def _is_diff_text(lines: list[str]) -> bool:
    has_hunk = any(ln.startswith("@@ -") for ln in lines)
    if not has_hunk:
        return False
    return any(ln.startswith(("diff --git ", "+++ ", "--- a/")) for ln in lines)


def _compact_task_for_query(task_text: str, max_chars: int = 440) -> str:
    raw = task_text.strip()
    if not raw:
        return ""
    if len(raw) <= max_chars:
        return _clean_text(raw, max_chars)
    nl_items = [ln.strip() for ln in raw.splitlines() if re.match(r"^\d+[.)、]\s*\S", ln.strip())]
    items = nl_items
    if len(items) < 2:
        inline = [
            s.strip()
            for s in re.split(r"(?=(?:^|\s)\d+[.)、]\s)", raw)
            if re.match(r"^\d+[.)、]\s*\S", s.strip())
        ]
        if len(inline) >= 2:
            items = inline
    if len(items) >= 2:
        per_item = max(36, (max_chars - len(items) * 3) // len(items))
        return " ; ".join(_clean_text(it, per_item) for it in items)[:max_chars]
    return _clean_text(raw, max_chars)


def _find_match_window(text: str, tokens: list[str], window_chars: int) -> str | None:
    if not text or not tokens:
        return None
    low = text.lower()
    for tok in tokens:
        pos = low.rfind(tok)
        if pos != -1:
            lo = max(0, pos - window_chars // 2)
            hi = min(len(text), pos + len(tok) + window_chars // 2)
            if lo > 0:
                sp = text.find(" ", lo, pos)
                if sp != -1:
                    lo = sp + 1
            if hi < len(text):
                sp = text.rfind(" ", pos + len(tok), hi)
                if sp != -1:
                    hi = sp
            return text[lo:hi].strip()
    return None


def _extract_call_context(
    payload: dict[str, Any],
    extra_hint: str = "",
    *,
    target_raw: str = "",
) -> dict[str, Any]:
    """Extract per-target focused CallContext + compaction/edit signals (<3 ms)."""
    task = ""
    latest_user = _clean_text(str(payload.get("lastUserInput") or ""), 800)
    said = ""
    thinking = ""
    focus = ""
    commands: list[str] = []
    batch_targets: list[list[str]] = []
    latest_cache_read = 0
    last_edit_step = 0
    conv_names: list[str] = []

    tp = str(payload.get("transcriptPath") or "")
    if tp:
        p_tp = Path(tp)
        if p_tp.name == "transcript.jsonl":
            p_full = p_tp.with_name("transcript_full.jsonl")
            if p_full.is_file():
                p_tp = p_full
    else:
        p_tp = None
    if p_tp is not None and p_tp.is_file():
        try:
            with open(p_tp, "r", encoding="utf-8", errors="ignore") as f:
                head_lines: list[str] = []
                for _ in range(10):
                    ln = f.readline()
                    if not ln:
                        break
                    head_lines.append(ln)
            size = p_tp.stat().st_size
            with open(p_tp, "rb") as f:
                if size > _TRANSCRIPT_TAIL_BYTES:
                    f.seek(size - _TRANSCRIPT_TAIL_BYTES)
                    f.readline()
                tail_lines = f.read().decode("utf-8", errors="ignore").splitlines()[-60:]

            for ln in head_lines:
                try:
                    o = json.loads(ln)
                except Exception:
                    continue
                if o.get("type") in ("USER_INPUT", "SYSTEM_MESSAGE"):
                    raw_c = str(o.get("content") or "")
                    raw_c = re.sub(r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>[\s\S]*?</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE)>", " ", raw_c)
                    raw_c = re.sub(r"^[\s\S]*?\[Message\][^\n]*?\bcontent=", "", raw_c, count=1)
                    raw_c = re.sub(r"</?(?:USER_REQUEST|ADDITIONAL_METADATA|SYSTEM_MESSAGE)>", " ", raw_c).strip()
                    if raw_c:
                        task = raw_c[:4000]
                        break

            for ln in tail_lines:
                try:
                    o = json.loads(ln)
                except Exception:
                    continue
                ot = o.get("type")
                if ot == "USER_INPUT":
                    c = _clean_text(str(o.get("content") or ""), 800)
                    if c:
                        latest_user = c
                elif ot == "PLANNER_RESPONSE":
                    cr = _to_int(o.get("cache_read_tokens"))
                    if cr and cr > 0:
                        latest_cache_read = cr
                    c = _clean_text(str(o.get("content") or ""), 500)
                    th = _clean_text(str(o.get("thinking") or ""), _MAX_THINKING_CHARS)
                    said = c
                    if th:
                        thinking = th
                    elif c:
                        thinking = ""
                    cur_batch: list[list[str]] = []
                    o_step = _to_int(o.get("step_index")) or 0
                    for tc in o.get("tool_calls") or []:
                        nm = tc.get("name")
                        a = tc.get("args") or {}
                        if nm in ("edit_file", "write_file", "replace_file_content", "multi_replace_file_content"):
                            if o_step > last_edit_step:
                                last_edit_step = o_step
                        elif nm == "update_focus" and a.get("focus"):
                            focus = _clean_text(_unquote_arg(a["focus"]), 200)
                        elif nm == "run_command" and a.get("CommandLine"):
                            cl = _unquote_arg(a["CommandLine"])
                            commands.append(_clean_text(cl, 240))
                            cur_batch.append(_extract_target_tokens(cl))
                        elif nm in _READ_TOOLS:
                            rp = next((_unquote_arg(a[k]) for k in _PATH_ARG_KEYS if a.get(k)), "")
                            cur_batch.append(_extract_target_tokens(rp))
                        elif nm in _MCP_TOOLS:
                            cur_batch.append(_extract_target_tokens(_mcp_query_hint(a)))
                    if cur_batch:
                        batch_targets = cur_batch
        except OSError:
            pass

    if not task:
        task = latest_user

    eff_target_raw = target_raw or extra_hint
    target_tokens = _extract_target_tokens(eff_target_raw)
    focused_think = ""
    if thinking:
        matched = _find_match_window(thinking, target_tokens, _FOCUSED_THINKING_CHARS)
        if matched:
            focused_think = matched
        else:
            low_th = thinking.lower()
            target_set = set(target_tokens)
            sibling_matched = (
                len(batch_targets) > 1
                and bool(target_tokens)
                and any(
                    any(tok not in target_set and tok in low_th for tok in sib)
                    for sib in batch_targets
                )
            )
            if not sibling_matched:
                focused_think = thinking[-_FOCUSED_THINKING_CHARS:].strip()

    task_snippet = (
        (_find_match_window(task, target_tokens, 320) if target_tokens else None)
        or _compact_task_for_query(task, 280 if focused_think else 460)
    )

    if focused_think and said and focused_think != said:
        eff_said = f"{focused_think} | {said}"[:600]
    else:
        eff_said = (focused_think or said)[:600]
    intent_parts = [
        p
        for p in (
            extra_hint,
            focus,
            focused_think,
            latest_user[:200] if latest_user and latest_user != task else "",
            task_snippet,
        )
        if p
    ]
    intent = " | ".join(dict.fromkeys(intent_parts))[:600]
    conv_names = _extract_identifiers(f"{extra_hint}\n{focused_think}\n{said}\n{task[:1200]}")[:200]
    return {
        "task": _clean_text(task, 1200),
        "said": eff_said,
        "commands": commands[-3:],
        "intent": intent,
        "names": conv_names,
        "cache_read_tokens": latest_cache_read,
        "last_edit_step": last_edit_step,
    }


def _norm_line(line: str, *, strip_grep: bool = False) -> str:
    s = line.strip()
    if strip_grep:
        s = re.sub(r"^(?:[\w./-]+:)?\s*\d+:\s*|^[\w./-]*[./][\w./-]+-\d+-\s*", "", s)
    s = re.sub(r"^(?:[\w./-]+:)?\s*\d+[\t:|]\s?|^[\w./-]*[./][\w./-]+-\d+-\s?", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _is_substantive(norm_s: str) -> bool:
    return len(norm_s) >= 20 and not _BARE_DELIM_RE.match(norm_s)


def _pair_hash(norm_a: str, norm_b: str) -> str:
    return hashlib.blake2b(f"{norm_a}\n{norm_b}".encode("utf-8"), digest_size=8).hexdigest()


def _seen_file(conv_id: str) -> Path:
    return _SEEN_DIR / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', conv_id)}.json"


def _empty_store() -> dict[str, Any]:
    return {
        "files": {},
        "pairs": [],
        "folded": {},
        "hidden": [],
        "last_collapsed": [],
        "names": [],
        "meta": {"last_step_idx": 0, "last_cache_read": 0},
    }


def _load_seen_store(conv_id: str) -> dict[str, Any]:
    if not conv_id:
        return _empty_store()
    f = _seen_file(conv_id)
    if not f.is_file():
        return _empty_store()
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _empty_store()
        if "files" in data or "pairs" in data:
            return {
                "files": data.get("files") if isinstance(data.get("files"), dict) else {},
                "pairs": data.get("pairs") if isinstance(data.get("pairs"), list) else [],
                "folded": data.get("folded") if isinstance(data.get("folded"), dict) else {},
                "hidden": data.get("hidden") if isinstance(data.get("hidden"), list) else [],
                "last_collapsed": data.get("last_collapsed") if isinstance(data.get("last_collapsed"), list) else [],
                "names": data.get("names") if isinstance(data.get("names"), list) else [],
                "meta": data.get("meta") if isinstance(data.get("meta"), dict) else {"last_step_idx": 0, "last_cache_read": 0},
            }
        st = _empty_store()
        st["files"] = data
        return st
    except Exception:
        return _empty_store()


def _save_seen_store(conv_id: str, store: dict[str, Any]) -> None:
    if not conv_id:
        return
    try:
        _SEEN_DIR.mkdir(parents=True, exist_ok=True)
        f = _seen_file(conv_id)
        files = store.get("files") or {}
        if len(files) > 64:
            keys = list(files.keys())[-64:]
            files = {k: files[k] for k in keys}
        folded = store.get("folded") or {}
        if len(folded) > 64:
            keys = list(folded.keys())[-64:]
            folded = {k: folded[k] for k in keys}
        payload = {
            "files": files,
            "pairs": (store.get("pairs") or [])[-_MAX_SEEN_PAIRS:],
            "folded": folded,
            "hidden": (store.get("hidden") or [])[-_MAX_HIDDEN_LINES:],
            "last_collapsed": (store.get("last_collapsed") or [])[-500:],
            "names": (store.get("names") or [])[-_MAX_CONV_NAMES:],
            "meta": store.get("meta") or {"last_step_idx": 0, "last_cache_read": 0},
        }
        tmp = f.with_name(f"{f.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, f)
    except OSError:
        pass


def _sync_compaction_and_meta(
    conv_id: str,
    step_idx: int | None,
    cache_read_tokens: int,
    last_edit_step: int,
) -> dict[str, Any]:
    """Detect Antigravity context compaction (cache_read drop >40% or step rollback) and post-edit state resets."""
    store = _load_seen_store(conv_id)
    if not conv_id:
        return store
    meta = store.get("meta") or {}
    prev_step = int(meta.get("last_step_idx") or 0)
    prev_cache = int(meta.get("last_cache_read") or 0)
    prev_edit = int(meta.get("last_edit_step") or 0)
    compacted = False
    if step_idx is not None and prev_step > 0 and step_idx < prev_step:
        compacted = True
    if cache_read_tokens > 0 and prev_cache >= 40_000 and cache_read_tokens < int(prev_cache * 0.60):
        compacted = True
    if compacted:
        store = _empty_store()
    edited_since = last_edit_step > max(prev_edit, prev_step)
    if edited_since:
        store["last_collapsed"] = []
    new_step = max(prev_step, step_idx or 0) if not compacted else (step_idx or 0)
    new_cache = cache_read_tokens if cache_read_tokens > 0 else (0 if compacted else prev_cache)
    new_edit = max(prev_edit, last_edit_step) if not compacted else last_edit_step
    store["meta"] = {"last_step_idx": new_step, "last_cache_read": new_cache, "last_edit_step": new_edit}
    if compacted or edited_since or new_step != prev_step or new_cache != prev_cache or new_edit != prev_edit:
        _save_seen_store(conv_id, store)
    return store


def _overlaps_set(candidate: set[str], previous: set[str], share: float) -> bool:
    required = max(_REASK_MIN_LINES, int(-(-len(candidate) * share // 1)))
    if min(len(candidate), len(previous)) < required:
        return False
    matches = 0
    for k in candidate:
        if k in previous:
            matches += 1
            if matches >= required:
                return True
    return False


def _is_reask_by_content(store: dict[str, Any], lines: list[str], total_chars: int, *, strip_grep: bool = False) -> bool:
    if total_chars > _EXEMPT_MAX_CHARS:
        return False
    hid = set(store.get("hidden") or [])
    if len(hid) >= _REASK_MIN_LINES:
        cand = {k for ln in lines if len(k := _norm_line(ln, strip_grep=strip_grep)) >= _AGAIN_CHARS}
        if _overlaps_set(cand, hid, 0.20):
            return True
    last_col = set(store.get("last_collapsed") or [])
    if len(last_col) >= _REASK_MIN_LINES:
        cand = {k for ln in lines if len(k := _norm_line(ln, strip_grep=strip_grep)) >= _WITNESS_CHARS}
        if _overlaps_set(cand, last_col, 0.50):
            return True
    return False


def _check_and_consume_fold_recovery(
    conv_id: str,
    file_path: str,
    file_sig: list[int],
    first_line: int,
    last_line: int,
) -> bool:
    if not conv_id:
        return False
    store = _load_seen_store(conv_id)
    entry = (store.get("folded") or {}).get(file_path)
    if not isinstance(entry, dict):
        return False
    if entry.get("sig") != file_sig:
        return False
    spans = entry.get("spans") or []
    hit = False
    remaining: list[list[int]] = []
    for sp in spans:
        if not isinstance(sp, list) or len(sp) != 2:
            continue
        a, b = int(sp[0]), int(sp[1])
        if max(first_line, a) <= min(last_line, b):
            hit = True
            if a < first_line:
                remaining.append([a, first_line - 1])
            if b > last_line:
                remaining.append([last_line + 1, b])
        else:
            remaining.append([a, b])
    if not hit:
        return False
    try:
        _SEEN_DIR.mkdir(parents=True, exist_ok=True)
        lock_path = _seen_file(conv_id).with_suffix(".lock")
        with open(lock_path, "w", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                cur = _load_seen_store(conv_id)
                if remaining:
                    cur["folded"][file_path] = {"sig": file_sig, "spans": remaining}
                else:
                    cur["folded"].pop(file_path, None)
                _save_seen_store(conv_id, cur)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    return True


def _extract_contiguous_pair_hashes(
    lines: list[str],
    kept_line_numbers: list[int],
    first_line: int,
    *,
    strip_grep: bool = False,
) -> list[str]:
    if len(lines) < 2 or len(kept_line_numbers) < 2:
        return []
    kept_idx = {ln - first_line for ln in kept_line_numbers if first_line <= ln < first_line + len(lines)}
    if len(kept_idx) < 2:
        return []
    norms = [_norm_line(ln, strip_grep=strip_grep) for ln in lines]
    hashes: list[str] = []
    for i in range(len(lines) - 1):
        if i in kept_idx and (i + 1) in kept_idx:
            if norms[i] or norms[i + 1]:
                hashes.append(_pair_hash(norms[i], norms[i + 1]))
    return hashes


def _record_seen_state(
    conv_id: str,
    lines: list[str],
    kept_line_numbers: list[int],
    first_line: int,
    *,
    file_path: str | None = None,
    file_sig: list[int] | None = None,
    strip_grep: bool = False,
    folded_spans: list[list[int]] | None = None,
    hidden_norms: list[str] | None = None,
    collapsed_norms: list[str] | None = None,
    clear_shown_hidden: bool = False,
    conv_names: list[str] | None = None,
) -> None:
    if not conv_id:
        return
    new_pairs = (
        _extract_contiguous_pair_hashes(lines, kept_line_numbers, first_line, strip_grep=strip_grep)
        if kept_line_numbers
        else []
    )
    try:
        _SEEN_DIR.mkdir(parents=True, exist_ok=True)
        lock_path = _seen_file(conv_id).with_suffix(".lock")
        with open(lock_path, "w", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                store = _load_seen_store(conv_id)
                if file_path and file_sig is not None and kept_line_numbers:
                    files = store["files"]
                    entry = files.get(file_path)
                    if isinstance(entry, dict) and entry.get("sig") == file_sig:
                        merged = sorted(set(entry.get("seen") or []) | set(kept_line_numbers))
                    else:
                        merged = sorted(set(kept_line_numbers))
                    files[file_path] = {"sig": file_sig, "seen": merged[-4000:]}
                if new_pairs:
                    existing = store["pairs"]
                    seen_set = set(existing)
                    for h in new_pairs:
                        if h not in seen_set:
                            existing.append(h)
                            seen_set.add(h)
                if file_path and file_sig is not None and folded_spans:
                    prev_f = store["folded"].get(file_path)
                    if isinstance(prev_f, dict) and prev_f.get("sig") == file_sig:
                        merged_sp = list(prev_f.get("spans") or []) + [list(sp) for sp in folded_spans]
                    else:
                        merged_sp = [list(sp) for sp in folded_spans]
                    store["folded"][file_path] = {"sig": file_sig, "spans": merged_sp}
                if clear_shown_hidden and store["hidden"]:
                    shown_norms = {
                        k for ln in lines if len(k := _norm_line(ln, strip_grep=strip_grep)) >= _AGAIN_CHARS
                    }
                    if shown_norms:
                        store["hidden"] = [k for k in store["hidden"] if k not in shown_norms]
                if hidden_norms:
                    ex_h = store["hidden"]
                    h_set = set(ex_h)
                    for k in hidden_norms:
                        if len(k) >= _AGAIN_CHARS and k not in h_set:
                            ex_h.append(k)
                            h_set.add(k)
                if collapsed_norms is not None:
                    store["last_collapsed"] = [k for k in collapsed_norms if len(k) >= _WITNESS_CHARS][:500]
                elif clear_shown_hidden:
                    store["last_collapsed"] = []
                if conv_names:
                    ex_n = store["names"]
                    n_set = set(ex_n)
                    for nm in conv_names:
                        if nm not in n_set:
                            ex_n.append(nm)
                            n_set.add(nm)
                _save_seen_store(conv_id, store)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def _find_seen_lines(
    conv_id: str,
    lines: list[str],
    first_line: int,
    *,
    file_path: str | None = None,
    file_sig: list[int] | None = None,
    strip_grep: bool = False,
) -> list[int]:
    """Combine exact file-line matches (when file unchanged) with edit-resilient cross-tool pairKey matches."""
    if not conv_id or not lines:
        return []
    store = _load_seen_store(conv_id)
    matched: set[int] = set()

    if file_path and file_sig is not None:
        entry = (store.get("files") or {}).get(file_path)
        if isinstance(entry, dict) and entry.get("sig") == file_sig:
            matched.update(int(x) for x in (entry.get("seen") or []))

    pair_list = store.get("pairs") or []
    if pair_list and len(lines) >= _MIN_PAIR_DEDUP_RUN:
        seen_pairs = set(pair_list)
        norms = [_norm_line(ln, strip_grep=strip_grep) for ln in lines]
        n = len(lines)
        i = 0
        while i < n - 1:
            if not (norms[i] or norms[i + 1]) or _pair_hash(norms[i], norms[i + 1]) not in seen_pairs:
                i += 1
                continue
            j = i + 1
            while j < n - 1 and (norms[j] or norms[j + 1]) and _pair_hash(norms[j], norms[j + 1]) in seen_pairs:
                j += 1
            run_len = j - i + 1
            if run_len >= _MIN_PAIR_DEDUP_RUN and any(_is_substantive(norms[k]) for k in range(i, j + 1)):
                for k in range(i, j + 1):
                    matched.add(first_line + k)
            i = j + 1

    return sorted(matched)


def _call_shape(body: dict[str, Any], timeout: float = HTTP_TIMEOUT_S) -> dict[str, Any] | None:
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    data = raw
    if len(raw) >= 16384:
        data = gzip.compress(raw, compresslevel=1)
        headers["Content-Encoding"] = "gzip"
    req = urllib.request.Request(SPOTLIGHT_URL, data=data, headers=headers, method="POST")
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _clip_for_gpu(text: str, max_chars: int = _MAX_CMD_GPU_CHARS) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    half = max_chars // 2 - 100
    head = text[:half]
    tail = text[-half:]
    return f"{head}\n… [middle {len(text) - 2 * half:,} chars omitted before Spotlight ranking]\n{tail}", True


def handle_read_file(
    payload: dict[str, Any],
    args: dict[str, Any],
    *,
    shape_fn=_call_shape,
) -> dict[str, str]:
    if payload.get("error"):
        return {}
    if any(
        args.get(k) is not None
        for k in (
            "ByteOffset", "offset", "limit",
            "DocumentOptions", "ImageOptions", "SpreadsheetOptions", "AudioOptions", "VideoOptions",
        )
    ):
        return {}

    raw_path = None
    for key in _PATH_ARG_KEYS:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            raw_path = val.strip()
            break
    if not raw_path:
        return {}

    cwd = str(payload.get("cwd") or "")
    try:
        p = Path(raw_path).expanduser()
        if not p.is_absolute() and cwd:
            p = Path(cwd) / p
        resolved = p.resolve()
    except OSError:
        return {}

    is_spill = bool(_SPILL_PATH_RE.search(str(resolved)))
    if not is_spill and (_is_under_exempt(resolved) or resolved.suffix.lower() in _BINARY_MEDIA_EXTS):
        return {}
    try:
        st = resolved.stat()
    except OSError:
        return {}
    if not resolved.is_file() or st.st_size == 0 or st.st_size > _MAX_FILE_BYTES:
        return {}

    try:
        raw_bytes = resolved.read_bytes()
    except OSError:
        return {}
    if b"\x00" in raw_bytes[:4096]:
        return {}

    full_text = raw_bytes.decode("utf-8", errors="replace")
    if is_spill:
        # Spill/step output page-backs are NEVER shaped or omitted — only collapse raw `\r` progress noise losslessly.
        if "\r" not in full_text:
            return {}
        nl_lines = full_text.split("\n")
        if nl_lines and nl_lines[-1] == "":
            nl_lines = nl_lines[:-1]
        total_nl = len(nl_lines)
        if total_nl == 0:
            return {}
        start_s = _to_int(args.get("StartLine"))
        end_s = _to_int(args.get("EndLine"))
        fl_s = max(1, start_s) if start_s is not None else 1
        ll_s = min(total_nl, end_s) if end_s is not None else min(total_nl, fl_s + 799)
        if fl_s > ll_s:
            return {}
        raw_slice = "\n".join(nl_lines[fl_s - 1 : ll_s])
        collapsed_slice, cr_saved = _collapse_carriage_returns(raw_slice)
        if cr_saved < 1500:
            return {}
        numbered = "\n".join(f"{fl_s + i}: {ln}" for i, ln in enumerate(collapsed_slice.split("\n")))
        return {
            "overwriteResult": (
                f"Showing lines {fl_s}-{ll_s} of {total_nl} (lossless \\r progress collapsed, -{cr_saved:,} chars)\n"
                f"{numbered}"
            )
        }
    all_lines = full_text.splitlines()
    total_file_lines = len(all_lines)
    if total_file_lines == 0:
        return {}

    start = _to_int(args.get("StartLine"))
    end = _to_int(args.get("EndLine"))
    conv_id = str(payload.get("conversationId") or "")
    step_idx = _to_int(payload.get("stepIdx"))
    sig = [int(st.st_mtime_ns), int(st.st_size)]

    is_ranged = start is not None or end is not None
    first_line = max(1, start) if start is not None else 1
    last_line = min(total_file_lines, end) if end is not None else total_file_lines
    if first_line > last_line:
        return {}

    slice_lines = all_lines[first_line - 1 : last_line]
    slice_text = "\n".join(slice_lines)
    n_slice = len(slice_lines)
    n_chars = len(slice_text)

    short_target = "/".join(Path(raw_path).parts[-2:]) if len(Path(raw_path).parts) >= 2 else raw_path
    ctx = _extract_call_context(payload, extra_hint=f"Inspect {short_target}", target_raw=raw_path)
    store = _sync_compaction_and_meta(conv_id, step_idx, ctx["cache_read_tokens"], ctx["last_edit_step"])

    def _record_verbatim() -> None:
        _record_seen_state(
            conv_id, slice_lines, list(range(first_line, last_line + 1)), first_line,
            file_path=str(resolved), file_sig=sig, clear_shown_hidden=True, conv_names=ctx["names"],
        )

    # 1. Fold recovery & re-ask exemption (<=12K chars) -> 100% verbatim untouched!
    if n_chars <= _EXEMPT_MAX_CHARS:
        if _check_and_consume_fold_recovery(conv_id, str(resolved), sig, first_line, last_line):
            _record_verbatim()
            return {}
        if _is_reask_by_content(store, slice_lines, n_chars, strip_grep=False):
            _record_verbatim()
            return {}
        if _is_diff_text(slice_lines):
            _record_verbatim()
            return {}

    # 2. Explicit targeted ranged read -> verbatim untouched!
    if is_ranged:
        is_seen_file = bool(conv_id and str(resolved) in (store.get("files") or {}))
        max_lines = _EXPAND_MAX_LINES if is_seen_file else _NARROW_MAX_LINES
        max_chars = _EXPAND_MAX_CHARS if is_seen_file else _NARROW_MAX_CHARS
        if n_slice <= max_lines and n_chars <= max_chars:
            _record_verbatim()
            return {}

    # 3. Category-calibrated triggers (`source_whole` -> outline, `doc_whole` -> markdown fold)
    is_source = bool(_SOURCE_EXT_RE.search(resolved.name))
    is_doc = bool(_DOC_EXT_RE.search(resolved.name))
    shape_kind = "other"
    if not is_ranged:
        if is_source:
            if (n_slice <= _SOURCE_WHOLE_MIN_LINES or n_chars <= _SOURCE_WHOLE_MIN_CHARS) and n_chars <= _WHOLE_ABS_CAP_CHARS:
                _record_verbatim()
                return {}
            shape_kind = "source_whole"
            budget = max(3200, min(6000, int(n_chars * 0.35)))
        elif is_doc:
            if (n_slice <= _DOC_WHOLE_MIN_LINES or n_chars <= _DOC_WHOLE_MIN_CHARS) and n_chars <= _WHOLE_ABS_CAP_CHARS:
                _record_verbatim()
                return {}
            shape_kind = "doc_whole"
            budget = 5000
        else:
            if (n_slice <= _OTHER_WHOLE_MIN_LINES or n_chars <= _OTHER_WHOLE_MIN_CHARS) and n_chars <= _WHOLE_ABS_CAP_CHARS:
                _record_verbatim()
                return {}
            shape_kind = "other"
            budget = max(3000, min(5400, int(n_chars * 0.35)))
    else:
        if n_slice <= _NARROW_MAX_LINES or n_chars <= _WIDE_MIN_CHARS:
            _record_verbatim()
            return {}
        shape_kind = "source_ranged" if is_source else "other"
        budget = max(2800, min(4800, int(n_chars * 0.40)))

    clipped_text, was_clipped = _clip_for_gpu(slice_text, _MAX_READ_GPU_CHARS)
    if was_clipped:
        slice_lines = slice_lines[:2500]
        last_line = first_line + len(slice_lines) - 1
        clipped_text = "\n".join(slice_lines)
        n_slice = len(slice_lines)
        n_chars = len(clipped_text)

    seen_prev = (
        []
        if shape_kind in ("source_whole", "doc_whole")
        else _find_seen_lines(conv_id, slice_lines, first_line, file_path=str(resolved), file_sig=sig)
    )
    all_names = list(dict.fromkeys([*(store.get("names") or []), *ctx["names"]]))[-250:]

    res = shape_fn(
        {
            "text": clipped_text,
            "task": ctx["task"],
            "said": ctx["said"],
            "commands": ctx["commands"],
            "intent": ctx["intent"],
            "conversation_names": all_names,
            "source": f"read {raw_path}",
            "shape_kind": shape_kind,
            "is_read": True,
            "budget_chars": budget,
            "thinking": "low",
            "save_spill": False,
            "number_lines": True,
            "first_line": first_line,
            "seen_lines": seen_prev,
            "allow_prefix_cache": True,
        }
    )
    if not isinstance(res, dict) or not res.get("shaped_text"):
        return {}

    steps = res.get("steps") if isinstance(res.get("steps"), list) else []
    if steps == ["none"]:
        _record_verbatim()
        return {}

    saved_ratio = float(res.get("saved_ratio") or 0.0)
    in_c = int(res.get("in_chars") or n_chars)
    out_c = int(res.get("out_chars") or len(res["shaped_text"]))
    is_outline_or_doc = "outline" in steps or "docs" in steps
    min_ratio = 0.18 if is_outline_or_doc else _READ_MIN_SAVED_RATIO
    if saved_ratio < min_ratio or (in_c - out_c) < _READ_MIN_SAVED_CHARS:
        _record_verbatim()
        return {}

    kept_nums = [int(x) for x in (res.get("kept_line_numbers") or [])]
    _record_seen_state(
        conv_id, slice_lines, kept_nums, first_line,
        file_path=str(resolved),
        file_sig=sig,
        folded_spans=res.get("folded_spans") if isinstance(res.get("folded_spans"), list) else None,
        hidden_norms=res.get("hidden_norms") if isinstance(res.get("hidden_norms"), list) else None,
        collapsed_norms=res.get("collapsed_norms") if isinstance(res.get("collapsed_norms"), list) else [],
        conv_names=ctx["names"],
    )

    shaped_body = str(res["shaped_text"])
    step_label = "outline" if "outline" in steps else ("doc-fold" if "docs" in steps else "shaped")
    dedup_note = ", `↺ [A-B]` = already shown" if "↺ [" in shaped_body else ""
    header = (
        f"[Spotlight-{step_label} read_file: {raw_path} (lines {first_line}-{last_line}/{total_file_lines}, "
        f"kept {res.get('kept_lines')}/{res.get('total_lines')}, -{saved_ratio * 100:.0f}%, "
        f"{float(res.get('latency_ms') or 0):.0f}ms)]\n"
        f"# `… [lines A-B]` / `… [A-B]` = folded/omitted{dedup_note}. Batch any needed `[A-B]` range reads in parallel.\n"
    )
    return {"overwriteResult": header + shaped_body}


def _extract_result_text(res_field: Any) -> str:
    if isinstance(res_field, str):
        return res_field
    if isinstance(res_field, dict):
        for list_key in ("content", "contents"):
            blocks = res_field.get(list_key)
            if isinstance(blocks, list) and blocks:
                parts: list[str] = []
                for blk in blocks:
                    if not isinstance(blk, dict):
                        return ""
                    btype = str(blk.get("type") or "").lower()
                    if btype in ("image", "audio", "video", "resource_link") or blk.get("blob") or blk.get("data"):
                        return ""
                    txt = blk.get("text")
                    if isinstance(txt, str) and txt:
                        parts.append(txt)
                if parts:
                    return "\n".join(parts)
        for k in ("output", "content", "text", "stdout", "result"):
            v = res_field.get(k)
            if isinstance(v, str) and v:
                return v
    return ""


def _step_output_path(payload: dict[str, Any]) -> Path | None:
    art = str(payload.get("artifactDirectoryPath") or "")
    step_idx = payload.get("stepIdx")
    if art and step_idx is not None:
        return Path(art) / ".system_generated" / "steps" / str(step_idx) / "output.txt"
    return None


def _mcp_query_hint(args: dict[str, Any]) -> str:
    hints: list[str] = []
    if args.get("Uri"):
        hints.append(str(args["Uri"]))
    inner = args.get("Arguments")
    if isinstance(inner, dict):
        for k in ("query", "topic", "q", "path", "url", "title", "intent", "libraryName"):
            v = inner.get(k)
            if isinstance(v, str) and v.strip():
                hints.append(v.strip()[:200])
    return " ".join(hints)[:240]


def handle_mcp_result(
    payload: dict[str, Any],
    tool_name: str,
    args: dict[str, Any],
    *,
    shape_fn=_call_shape,
) -> dict[str, str]:
    if payload.get("error"):
        return {}

    server = str(args.get("ServerName") or "").strip()
    if server.lower() == "spotlight":
        return {}

    if tool_name == "call_mcp_tool":
        sub_tool = str(args.get("ToolName") or "").strip()
        label = f"mcp {server}.{sub_tool}" if (server and sub_tool) else (server or tool_name)
    else:
        uri = str(args.get("Uri") or "").strip()
        label = f"mcp-resource {server}:{uri}" if (server and uri) else (uri or tool_name)

    step_out = _step_output_path(payload)
    spill_ref: str | None = None
    if step_out is not None and step_out.is_file():
        try:
            raw_text = step_out.read_text(encoding="utf-8", errors="replace")
            spill_ref = str(step_out)
        except OSError:
            return {}
    else:
        raw_text = _extract_result_text(payload.get("result"))
        if not raw_text:
            return {}

    conv_id = str(payload.get("conversationId") or "")
    step_idx = _to_int(payload.get("stepIdx"))
    body_lines = raw_text.splitlines()
    hint = _mcp_query_hint(args)
    ctx = _extract_call_context(payload, extra_hint=hint)
    store = _sync_compaction_and_meta(conv_id, step_idx, ctx["cache_read_tokens"], ctx["last_edit_step"])

    if _is_reask_by_content(store, body_lines, len(raw_text)):
        if 5 <= len(body_lines) <= 400:
            _record_seen_state(conv_id, body_lines, list(range(1, len(body_lines) + 1)), 1, clear_shown_hidden=True)
        return {}

    if len(raw_text) <= _MCP_MIN_CHARS or len(body_lines) <= _MCP_MIN_LINES:
        if 5 <= len(body_lines) <= 400:
            _record_seen_state(conv_id, body_lines, list(range(1, len(body_lines) + 1)), 1, clear_shown_hidden=True)
        return {}

    clipped_body, was_clipped = _clip_for_gpu(raw_text, _MAX_CMD_GPU_CHARS)
    clipped_lines = clipped_body.splitlines()
    seen_prev = _find_seen_lines(conv_id, clipped_lines, 1)
    budget = max(3200, min(5600, int(len(clipped_body) * 0.35)))

    res = shape_fn(
        {
            "text": clipped_body,
            "task": ctx["task"],
            "said": ctx["said"],
            "commands": ctx["commands"],
            "intent": ctx["intent"] or hint or label,
            "conversation_names": ctx["names"],
            "source": label[:300],
            "shape_kind": "other",
            "is_read": False,
            "budget_chars": budget,
            "thinking": "low",
            "save_spill": (spill_ref is None),
            "number_lines": (not was_clipped),
            "first_line": 1,
            "seen_lines": seen_prev,
            "allow_prefix_cache": False,
        }
    )
    if not isinstance(res, dict) or not res.get("shaped_text"):
        return {}

    saved_ratio = float(res.get("saved_ratio") or 0.0)
    in_c = int(res.get("in_chars") or len(clipped_body))
    out_c = int(res.get("out_chars") or len(res["shaped_text"]))
    if saved_ratio < _CMD_MIN_SAVED_RATIO or (in_c - out_c) < _CMD_MIN_SAVED_CHARS:
        if len(clipped_lines) <= 400:
            _record_seen_state(conv_id, clipped_lines, list(range(1, len(clipped_lines) + 1)), 1, clear_shown_hidden=True)
        return {}

    kept_nums = [int(x) for x in (res.get("kept_line_numbers") or [])]
    _record_seen_state(
        conv_id, clipped_lines, kept_nums, 1,
        hidden_norms=res.get("hidden_norms") if isinstance(res.get("hidden_norms"), list) else None,
        collapsed_norms=res.get("collapsed_norms") if isinstance(res.get("collapsed_norms"), list) else [],
    )

    final_spill = spill_ref or res.get("spill_path")
    footer = (
        f"\n# [Spotlight-shaped {label}: kept {res.get('kept_lines')}/{len(body_lines)} lines "
        f"(-{saved_ratio * 100:.0f}%, {float(res.get('latency_ms') or 0):.0f}ms)"
        + (f" | full output: {final_spill} | read a specific `… [A-B]` range only if needed]" if final_spill else "]")
    )
    return {"overwriteResult": f"{res['shaped_text']}{footer}"}


def _strip_quoted(s: str) -> str:
    out: list[str] = []
    q: str | None = None
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if q:
            if ch == q and (q == "'" or (i > 0 and s[i - 1] != "\\")):
                q = None
            out.append(" ")
            i += 1
        elif ch in ("'", '"'):
            q = ch
            out.append(" ")
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_shell_segments(cmd: str) -> list[str] | None:
    if not cmd or "<<" in cmd:
        return None
    segs: list[str] = []
    buf: list[str] = []
    q: str | None = None
    i, n = 0, len(cmd)
    while i < n:
        ch = cmd[i]
        if q:
            buf.append(ch)
            if ch == q and (q == "'" or (i > 0 and cmd[i - 1] != "\\")):
                q = None
            i += 1
        elif ch in ("'", '"'):
            q = ch
            buf.append(ch)
            i += 1
        elif ch in (";", "\n") or (ch == "&" and i + 1 < n and cmd[i + 1] == "&"):
            segs.append("".join(buf).strip())
            buf = []
            i += 2 if ch == "&" else 1
        else:
            buf.append(ch)
            i += 1
    if q is not None:
        return None
    if buf:
        segs.append("".join(buf).strip())
    return segs


def _strip_harmless_redirects(seg: str) -> str:
    return re.sub(r"\s+(?:2>&1|1>&2|</dev/null)\b", "", seg).strip()


def _is_narrow_shell_slice(cmd: str) -> bool:
    if not cmd or _SEARCH_CMD_RE.search(cmd):
        return False
    segs = _split_shell_segments(cmd)
    if segs is None:
        return False
    slice_count = 0
    for raw_seg in segs:
        seg = _strip_harmless_redirects(raw_seg)
        if not seg or _SHELL_TRIVIAL_SEG_RE.match(seg):
            continue
        unq = _strip_quoted(seg)
        if ">" in unq or re.search(r"\bsed\s+(?:[^|]*\s)?-[a-zA-Z]*i\b", unq):
            return False
        pipe_cnt = unq.count("|")
        if pipe_cnt > 1:
            return False
        if pipe_cnt == 1:
            if not _SHELL_SLICE_PIPE_RE.match(seg):
                return False
            slice_count += 1
        else:
            if not _SHELL_SLICE_SINGLE_RE.match(seg):
                return False
            slice_count += 1
    return slice_count > 0


def _is_whole_shell_file_read(cmd: str) -> bool:
    if not cmd or _SEARCH_CMD_RE.search(cmd):
        return False
    segs = _split_shell_segments(cmd)
    if segs is None:
        return False
    file_reads = 0
    for raw_seg in segs:
        seg = _strip_harmless_redirects(raw_seg)
        if not seg or _SHELL_TRIVIAL_SEG_RE.match(seg):
            continue
        unq = _strip_quoted(seg)
        if ">" in unq or "|" in unq:
            return False
        if not _SHELL_WHOLE_FILE_RE.match(seg):
            return False
        file_reads += 1
    return file_reads > 0


def _extract_whole_shell_file_target(cmd: str, cwd: str) -> Path | None:
    if not cmd or _SEARCH_CMD_RE.search(cmd):
        return None
    segs = _split_shell_segments(cmd)
    if segs is None:
        return None
    cur_dir = Path(cwd) if cwd else Path.cwd()
    targets: list[Path] = []
    for raw_seg in segs:
        seg = _strip_harmless_redirects(raw_seg)
        if not seg:
            continue
        m_cd = re.match(r"^cd\s+([^\s|;&>]+)$", seg)
        if m_cd:
            cur_dir = (cur_dir / m_cd.group(1).strip("'\"")).resolve()
            continue
        if _SHELL_TRIVIAL_SEG_RE.match(seg):
            continue
        unq = _strip_quoted(seg)
        if ">" in unq or "|" in unq or not _SHELL_WHOLE_FILE_RE.match(seg):
            return None
        parts = [p for p in seg.split()[1:] if p and not p.startswith("-")]
        for p in parts:
            targets.append((cur_dir / p.strip("'\"")).resolve())
    return targets[0] if len(targets) == 1 else None


def _is_page_back_cmd(cmd: str) -> bool:
    if not cmd or not _SPILL_PATH_RE.search(cmd):
        return False
    return _is_narrow_shell_slice(cmd) or _is_whole_shell_file_read(cmd)


def handle_run_command(
    payload: dict[str, Any],
    args: dict[str, Any],
    *,
    shape_fn=_call_shape,
) -> dict[str, str]:
    cmd = str(args.get("CommandLine") or args.get("command") or "").strip()
    if not cmd or _SPOTLIGHT_CMD_RE.search(cmd) or args.get("IsDaemon"):
        return {}
    is_page_back = _is_page_back_cmd(cmd)

    art = str(payload.get("artifactDirectoryPath") or "")
    step_idx = _to_int(payload.get("stepIdx"))
    step_out = (
        Path(art) / ".system_generated" / "steps" / str(step_idx) / "output.txt"
        if art and step_idx is not None
        else None
    )

    spill_ref: str | None = None
    if step_out is not None and step_out.is_file():
        try:
            raw_text = step_out.read_text(encoding="utf-8", errors="replace")
            spill_ref = str(step_out)
        except OSError:
            return {}
    else:
        raw_text = _extract_result_text(payload.get("result"))
        if not raw_text:
            return {}

    if raw_text.startswith("Tool is running as a background task"):
        return {}

    exit_prefix = ""
    body = raw_text
    body_first_line = 1
    m = _EXIT_HEADER_RE.match(raw_text)
    if m:
        exit_prefix = f"Command exited with code {m.group(1)}.\n"
        body = raw_text[m.end() :]
        if spill_ref is not None:
            body_first_line = raw_text[: m.end()].count("\n") + 1
    elif payload.get("error"):
        exit_prefix = f"Command error: {payload['error']}\n"

    body, cr_saved = _collapse_carriage_returns(body)
    if is_page_back:
        return {"overwriteResult": f"{exit_prefix}{body}"} if cr_saved >= 1500 else {}
    body_lines = body.splitlines()

    is_search = bool(_SEARCH_CMD_RE.search(cmd))
    is_whole_shell = (not is_search) and _is_whole_shell_file_read(cmd)
    is_slice_shell = (not is_search) and _is_narrow_shell_slice(cmd)
    is_test = (not is_search) and (not is_whole_shell) and (not is_slice_shell) and bool(_TEST_CMD_RE.search(cmd))
    is_program = (not is_test) and bool(_PROGRAM_CMD_RE.search(cmd))

    conv_id = str(payload.get("conversationId") or "")
    tool_summary = str(args.get("toolSummary") or "")
    ctx = _extract_call_context(payload, extra_hint=tool_summary, target_raw=f"{tool_summary} {cmd}")
    store = _sync_compaction_and_meta(conv_id, step_idx, ctx["cache_read_tokens"], ctx["last_edit_step"])

    def _record_cmd_verbatim() -> None:
        if 5 <= len(body_lines) <= 400:
            _record_seen_state(
                conv_id, body_lines, list(range(1, len(body_lines) + 1)), 1,
                strip_grep=is_search, clear_shown_hidden=True, conv_names=ctx["names"],
            )

    def _maybe_cr_overwrite() -> dict[str, str]:
        if cr_saved >= 1500:
            return {"overwriteResult": f"{exit_prefix}{body}"}
        return {}

    # 1. Unified diff <= 12K -> 100% verbatim untouched!
    if len(body) <= _EXEMPT_MAX_CHARS and _is_diff_text(body_lines):
        _record_cmd_verbatim()
        return _maybe_cr_overwrite()

    # 2. Content re-ask (<= 12K) -> 100% verbatim untouched!
    if not is_test and _is_reask_by_content(store, body_lines, len(body), strip_grep=is_search):
        _record_cmd_verbatim()
        return _maybe_cr_overwrite()

    # 3. Narrow shell slices <= 300L/14K -> verbatim untouched!
    if is_slice_shell and len(body_lines) <= _SHELL_SLICE_MAX_LINES and len(body) <= _SHELL_SLICE_MAX_CHARS:
        _record_cmd_verbatim()
        return _maybe_cr_overwrite()

    def _try_short_seen_collapse() -> dict[str, str] | None:
        if is_test or len(body_lines) < 4:
            return None
        short_seen = _find_seen_lines(conv_id, body_lines, 1, strip_grep=is_search)
        has_wrote = ("<<" in cmd) or (len(cmd) >= 200)
        if len(short_seen) < 3 and not has_wrote:
            return None
        s_res = shape_fn(
            {
                "text": body,
                "source": cmd[:200],
                "shape_kind": "short_seen",
                "is_read": False,
                "seen_lines": short_seen,
                "wrote_text": cmd if has_wrote else "",
                "save_spill": False,
                "number_lines": False,
                "first_line": 1,
            }
        )
        if not isinstance(s_res, dict) or not s_res.get("shaped_text"):
            return None
        s_steps = s_res.get("steps") if isinstance(s_res.get("steps"), list) else []
        if "seen" not in s_steps:
            return None
        in_c = int(s_res.get("in_chars") or len(body))
        out_c = int(s_res.get("out_chars") or len(s_res["shaped_text"]))
        if (in_c - out_c) < _CMD_MIN_SAVED_CHARS:
            return None
        _record_seen_state(
            conv_id, body_lines, [], 1, strip_grep=is_search,
            collapsed_norms=s_res.get("collapsed_norms") if isinstance(s_res.get("collapsed_norms"), list) else [],
        )
        return {"overwriteResult": f"{exit_prefix}{s_res['shaped_text']}"}

    # 4. Category routing
    bash_whole_path: Path | None = None
    bash_whole_sig: list[int] | None = None
    shape_kind = "other"
    is_read_like = False
    budget = 3_000

    if is_whole_shell:
        bash_whole_path = _extract_whole_shell_file_target(cmd, str(payload.get("cwd") or ""))
        is_src = bool(bash_whole_path and _SOURCE_EXT_RE.search(bash_whole_path.name))
        is_doc = bool(bash_whole_path and _DOC_EXT_RE.search(bash_whole_path.name))
        if bash_whole_path and bash_whole_path.is_file():
            try:
                fst = bash_whole_path.stat()
                bash_whole_sig = [int(fst.st_mtime_ns), int(fst.st_size)]
                if len(body) <= _EXEMPT_MAX_CHARS and _check_and_consume_fold_recovery(
                    conv_id, str(bash_whole_path), bash_whole_sig, 1, len(body_lines)
                ):
                    _record_cmd_verbatim()
                    return _maybe_cr_overwrite()
            except OSError:
                bash_whole_path = None
        min_l = _SOURCE_WHOLE_MIN_LINES if is_src else (_DOC_WHOLE_MIN_LINES if is_doc else _OTHER_WHOLE_MIN_LINES)
        min_c = _SOURCE_WHOLE_MIN_CHARS if is_src else (_DOC_WHOLE_MIN_CHARS if is_doc else _OTHER_WHOLE_MIN_CHARS)
        if (len(body_lines) <= min_l or len(body) <= min_c) and len(body) <= _WHOLE_ABS_CAP_CHARS:
            _record_cmd_verbatim()
            return _maybe_cr_overwrite()
        shape_kind = "source_whole" if is_src else ("doc_whole" if is_doc else "other")
        # Single-file `cat`/`nl` uses direct `is_read`; multi-file `cat a.dart b.dart` delegates to server `outline_and_fold_bash`
        is_read_like = bash_whole_path is not None
        budget = 5000 if is_doc else max(3000, min(5600, int(len(body) * 0.35)))
    elif is_test:
        if len(body_lines) < 40 and len(body) <= 7_800:
            _record_cmd_verbatim()
            return _maybe_cr_overwrite()
        shape_kind = "test_run"
        budget = 6_000
    elif is_search:
        if (len(body) <= _CMD_SEARCH_MIN_CHARS or len(body_lines) <= _CMD_SEARCH_MIN_LINES) and len(body) <= _EXEMPT_MAX_CHARS:
            sc = _try_short_seen_collapse()
            if sc is not None:
                return sc
            _record_cmd_verbatim()
            return _maybe_cr_overwrite()
        shape_kind = "search"
        budget = 2_000
    elif is_program:
        if (len(body) <= _CMD_PROGRAM_MIN_CHARS or len(body_lines) <= _CMD_PROGRAM_MIN_LINES) and len(body) <= _WHOLE_ABS_CAP_CHARS:
            sc = _try_short_seen_collapse()
            if sc is not None:
                return sc
            _record_cmd_verbatim()
            return _maybe_cr_overwrite()
        shape_kind = "program"
        budget = 3_000
    else:
        if (len(body) <= _CMD_OTHER_MIN_CHARS or len(body_lines) <= _CMD_OTHER_MIN_LINES) and len(body) <= _EXEMPT_MAX_CHARS:
            sc = _try_short_seen_collapse()
            if sc is not None:
                return sc
            _record_cmd_verbatim()
            return _maybe_cr_overwrite()
        shape_kind = "other"
        budget = 3_000

    clipped_body, was_clipped = _clip_for_gpu(body, _MAX_CMD_GPU_CHARS)
    clipped_lines = clipped_body.splitlines()
    eff_first_line = body_first_line if (spill_ref is not None and not was_clipped) else 1
    seen_prev = (
        []
        if (is_test or shape_kind in ("source_whole", "doc_whole"))
        else _find_seen_lines(conv_id, clipped_lines, eff_first_line, strip_grep=is_search)
    )
    all_names = list(dict.fromkeys([*(store.get("names") or []), *ctx["names"]]))[-250:]

    clean_src = _SHELL_PRELUDE_RE.sub("", cmd).strip() or cmd
    folded_map_payload = {
        fp: ent["spans"]
        for fp, ent in (store.get("folded") or {}).items()
        if isinstance(ent, dict) and isinstance(ent.get("spans"), list) and ent["spans"]
    }
    res = shape_fn(
        {
            "text": clipped_body,
            "task": ctx["task"],
            "said": ctx["said"],
            "commands": ctx["commands"],
            "intent": ctx["intent"] or tool_summary or clean_src[:240],
            "conversation_names": all_names,
            "source": clean_src[:300],
            "shape_kind": shape_kind,
            "is_read": is_read_like,
            "bash_command": cmd,
            "cwd": str(payload.get("cwd") or ""),
            "wrote_text": cmd,
            "folded_by_path": folded_map_payload,
            "budget_chars": budget,
            "thinking": "low",
            "save_spill": (spill_ref is None),
            "number_lines": (not is_test and (is_read_like or (spill_ref is not None and not was_clipped))),
            "first_line": eff_first_line,
            "seen_lines": seen_prev,
            "allow_prefix_cache": is_read_like,
        }
    )
    if not isinstance(res, dict) or not res.get("shaped_text"):
        return _maybe_cr_overwrite()

    steps = res.get("steps") if isinstance(res.get("steps"), list) else []
    if steps == ["none"]:
        _record_cmd_verbatim()
        return _maybe_cr_overwrite()

    saved_ratio = float(res.get("saved_ratio") or 0.0)
    in_c = int(res.get("in_chars") or len(clipped_body))
    out_c = int(res.get("out_chars") or len(res["shaped_text"]))
    min_c = _READ_MIN_SAVED_CHARS if is_read_like else _CMD_MIN_SAVED_CHARS
    min_r = _READ_MIN_SAVED_RATIO if is_read_like else _CMD_MIN_SAVED_RATIO
    if saved_ratio < min_r or (in_c - out_c) < min_c:
        _record_cmd_verbatim()
        return _maybe_cr_overwrite()

    kept_nums = [int(x) for x in (res.get("kept_line_numbers") or [])]
    _record_seen_state(
        conv_id, clipped_lines, kept_nums, eff_first_line,
        file_path=str(bash_whole_path) if (bash_whole_path and bash_whole_sig) else None,
        file_sig=bash_whole_sig,
        strip_grep=is_search,
        folded_spans=res.get("folded_spans") if isinstance(res.get("folded_spans"), list) else None,
        hidden_norms=res.get("hidden_norms") if isinstance(res.get("hidden_norms"), list) else None,
        collapsed_norms=res.get("collapsed_norms") if isinstance(res.get("collapsed_norms"), list) else [],
        conv_names=ctx["names"],
    )
    if isinstance(res.get("folded_by_path"), dict):
        for fp, f_spans in res["folded_by_path"].items():
            if not isinstance(f_spans, list) or not f_spans:
                continue
            try:
                fst = Path(fp).stat()
                _record_seen_state(
                    conv_id, [], [], 1,
                    file_path=str(fp), file_sig=[int(fst.st_mtime_ns), int(fst.st_size)],
                    folded_spans=f_spans,
                )
            except OSError:
                continue

    final_spill = spill_ref or res.get("spill_path")
    step_tag = "+".join(steps) if steps else "shaped"
    footer = (
        f"\n# [Spotlight-{step_tag} run_command: kept {res.get('kept_lines')}/{len(body_lines)} lines "
        f"(-{saved_ratio * 100:.0f}%, {float(res.get('latency_ms') or 0):.0f}ms)"
        + (f" | full output: {final_spill} | read a specific `… [A-B]` range only if needed]" if final_spill else "]")
    )
    return {"overwriteResult": f"{exit_prefix}{res['shaped_text']}{footer}"}


def _self_test() -> int:
    failures = 0
    fake_called: list[dict[str, Any]] = []

    def fake_shape(body: dict[str, Any]) -> dict[str, Any]:
        fake_called.append(body)
        lines = body["text"].splitlines()
        fl = int(body.get("first_line") or 1)
        sk = body.get("shape_kind") or "other"
        step = "outline" if sk == "source_whole" else ("docs" if sk == "doc_whole" else ("tests" if sk == "test_run" else "window"))
        out = f"{fl}|{lines[0]}\n… [lines {fl+1}-{fl+len(lines)-2}]\n{fl+len(lines)-1}|{lines[-1]}"
        hidden = [_norm_line(ln) for ln in lines[1:-1] if len(_norm_line(ln)) >= _AGAIN_CHARS][:100]
        collapsed = [_norm_line(ln) for ln in lines[1:-1] if len(_norm_line(ln)) >= _WITNESS_CHARS][:100]
        return {
            "shaped_text": out,
            "in_chars": len(body["text"]),
            "out_chars": len(out),
            "saved_ratio": 1.0 - len(out) / max(len(body["text"]), 1),
            "kept_lines": 2,
            "total_lines": len(lines),
            "kept_line_numbers": [fl, fl + len(lines) - 1],
            "folded_spans": [[fl + 1, fl + len(lines) - 2]] if step in ("outline", "docs") else [],
            "hidden_norms": hidden,
            "collapsed_norms": collapsed,
            "steps": [step],
            "spill_path": "/tmp/fake.log",
            "latency_ms": 42.0,
        }

    with tempfile.TemporaryDirectory(prefix="sp_shaper_test_") as td:
        big = Path(td) / "big.dart"
        big.write_text("\n".join(f"final line_{i} = 'payload_{i:04d}_abcdefghijklmno';" for i in range(260)) + "\n")
        small = Path(td) / "small.dart"
        small.write_text("\n".join(f"final x_{i} = 'medium_payload_{i:04d}';" for i in range(180)) + "\n")
        doc = Path(td) / "spec.md"
        doc.write_text("\n".join(f"## Heading {i}\n" + f"Detailed architectural specification paragraph {i} padding padding padding." for i in range(80)) + "\n")
        cid = "test-conv-omp-1"

        # 1. Whole source >200L & >5.5K -> routes as `source_whole` (outline!)
        fake_called.clear()
        r = handle_read_file({"conversationId": cid, "lastUserInput": "find line_99"}, {"Path": str(big)}, shape_fn=fake_shape)
        if "overwriteResult" not in r or "Spotlight-outline read_file" not in r["overwriteResult"] or fake_called[-1]["shape_kind"] != "source_whole":
            failures += 1; print("FAIL 1: whole source >200L should route as source_whole outline", r)

        # 2. Fold recovery: re-reading a range overlapping folded_spans (<=12K) -> 100% verbatim untouched (0 calls!)
        fake_called.clear()
        r = handle_read_file({"conversationId": cid}, {"Path": str(big), "StartLine": 50, "EndLine": 150}, shape_fn=fake_shape)
        if r != {} or fake_called:
            failures += 1; print("FAIL 2: fold recovery should return verbatim untouched", r, len(fake_called))

        # 3. Whole Markdown doc >100L & >6K -> routes as `doc_whole`
        fake_called.clear()
        r = handle_read_file({"conversationId": cid, "lastUserInput": "check Heading 40"}, {"Path": str(doc)}, shape_fn=fake_shape)
        if "overwriteResult" not in r or "Spotlight-doc-fold read_file" not in r["overwriteResult"] or fake_called[-1]["shape_kind"] != "doc_whole":
            failures += 1; print("FAIL 3: whole doc >100L should route as doc_whole", r)

        # 4. Small source (180L <= 200L) -> untouched {}
        fake_called.clear()
        r = handle_read_file({"conversationId": cid}, {"Path": str(small)}, shape_fn=fake_shape)
        if r != {} or fake_called:
            failures += 1; print("FAIL 4: <=200L source file should stay verbatim", r)

        # 5. Exempt paths (`GEMINI.md`, spills) -> untouched {}
        r = handle_read_file({"conversationId": cid}, {"Path": str(Path.home() / ".gemini" / "GEMINI.md")}, shape_fn=fake_shape)
        if r != {}:
            failures += 1; print("FAIL 5: exempt path should stay untouched", r)

        # 6. Re-ask hidden lines via bash (<=12K) -> 100% verbatim untouched!
        cid_reask = "test-conv-omp-reask"
        big_out = "\n".join(f"log_event_unique_record_number_{i:04d}_with_detailed_payload_here" for i in range(150))
        fake_called.clear()
        r1 = handle_run_command({"conversationId": cid_reask, "result": big_out}, {"CommandLine": "myapp --dump"}, shape_fn=fake_shape)
        if "overwriteResult" not in r1:
            failures += 1; print("FAIL 6a: initial dump should shape", r1)
        reask_sub = "\n".join(f"log_event_unique_record_number_{i:04d}_with_detailed_payload_here" for i in range(30, 110))
        fake_called.clear()
        r2 = handle_run_command({"conversationId": cid_reask, "result": reask_sub}, {"CommandLine": "myapp --part"}, shape_fn=fake_shape)
        if r2 != {} or fake_called:
            failures += 1; print("FAIL 6b: re-ask overlapping hidden lines (<=12K) should stay verbatim", r2, len(fake_called))

        # 7. Unified diff <=12K -> 100% verbatim untouched!
        diff_body = "diff --git a/lib/foo.dart b/lib/foo.dart\n--- a/lib/foo.dart\n+++ b/lib/foo.dart\n@@ -1,80 +1,80 @@\n" + "\n".join(
            f"+final changed_line_{i} = 'diff_payload_{i:04d}_abcdef';" for i in range(120)
        )
        fake_called.clear()
        r_diff = handle_run_command({"conversationId": cid, "result": diff_body}, {"CommandLine": "git diff"}, shape_fn=fake_shape)
        if r_diff != {} or fake_called:
            failures += 1; print("FAIL 7: git diff <=12K should stay verbatim", r_diff, len(fake_called))

        # 8. Test run (>=40 lines) routes as `test_run`; `\r` compact spam collapses without GPU!
        step_dir = Path(td) / ".system_generated" / "steps" / "7"
        step_dir.mkdir(parents=True)
        (step_dir / "output.txt").write_text(
            "Command exited with code 1.\n\nCommand output:\n"
            + "\n".join(f"test_case_{i}: ok padding padding padding padding" for i in range(120))
        )
        fake_called.clear()
        r_test = handle_run_command(
            {"artifactDirectoryPath": td, "stepIdx": 7, "error": "exit status 1"},
            {"CommandLine": "flutter test"},
            shape_fn=fake_shape,
        )
        if "overwriteResult" not in r_test or fake_called[-1]["shape_kind"] != "test_run":
            failures += 1; print("FAIL 8a: flutter test should route as test_run", r_test)
        cr_spam = "\r".join(f"00:{i:02d} +{i}: running test case {i} padding padding" for i in range(600)) + "\r00:10 +600: All tests passed!\n"
        fake_called.clear()
        r_cr = handle_run_command(
            {"conversationId": cid, "result": f"Command exited with code 0.\n\nCommand output:\n{cr_spam}"},
            {"CommandLine": "flutter test -r compact"},
            shape_fn=fake_shape,
        )
        if "overwriteResult" not in r_cr or "All tests passed!" not in r_cr["overwriteResult"] or fake_called:
            failures += 1; print("FAIL 8b: \\r progress spam should collapse cleanly without GPU", r_cr, len(fake_called))

        # 9. Agent program (`python3`) has 2x threshold (>7.8K/80L); 5.5K stays verbatim!
        prog_med = "\n".join(f"row_{i}: calculated_value={i * 17} padding_for_medium_program_output" for i in range(90))
        fake_called.clear()
        r_prog = handle_run_command({"conversationId": cid, "result": prog_med}, {"CommandLine": "python3 -c 'print(1)'"}, shape_fn=fake_shape)
        if r_prog != {} or fake_called:
            failures += 1; print("FAIL 9: 5.5K python3 output should stay verbatim under 2x 7.8K threshold", r_prog)

        # 10. Spill page-back via bash `sed -n` -> 100% verbatim; `grep` on spill path still shapes!
        fake_called.clear()
        spill_fake = str(Path.home() / ".local" / "share" / "fovea" / "spills" / "spotlight-abc123.log")
        r_pb = handle_run_command(
            {"conversationId": cid, "result": big_out},
            {"CommandLine": f"sed -n '1,150p' {spill_fake}"},
            shape_fn=fake_shape,
        )
        if r_pb != {} or fake_called:
            failures += 1; print("FAIL 10a: spill page-back via sed -n should stay verbatim", r_pb)
        fake_called.clear()
        r_sp = handle_run_command(
            {"conversationId": cid, "result": big_out},
            {"CommandLine": f"grep -n unique {spill_fake}"},
            shape_fn=fake_shape,
        )
        if "overwriteResult" not in r_sp:
            failures += 1; print("FAIL 10b: grep over spill path should still shape", r_sp)

        # 11. Compaction detection resets stale seen store (no 0/N black hole after cache_read drop >40%!)
        cid_cmp = "test-conv-omp-compact"
        tp_cmp = Path(td) / "tp_compact.jsonl"
        tp_cmp.write_text(json.dumps({"type": "PLANNER_RESPONSE", "cache_read_tokens": 300_000, "content": "hi"}) + "\n")
        _sync_compaction_and_meta(cid_cmp, 100, 300_000, 0)
        _record_seen_state(cid_cmp, ["a" * 30] * 10, list(range(1, 11)), 1, file_path="/tmp/x.dart", file_sig=[1, 2])
        if "/tmp/x.dart" not in _load_seen_store(cid_cmp)["files"]:
            failures += 1; print("FAIL 11a: seen store should record before compaction")
        st_after = _sync_compaction_and_meta(cid_cmp, 101, 120_000, 0)
        if st_after["files"] or st_after["pairs"]:
            failures += 1; print("FAIL 11b: >40% cache_read drop should reset stale seen state", st_after)

        # 12. Focused thinking + parallel-batch sibling-poisoning guard + multi-issue task compaction
        multi_task = "修复 7 个问题：\n" + "\n".join(f"{i}. 第 {i} 项超长说明 padding_detail_{i}_abcdefg_hijklmnop" for i in range(1, 8))
        ct = _compact_task_for_query(multi_task, 440)
        if "1." not in ct or "4." not in ct or "7." not in ct:
            failures += 1; print("FAIL 12a: multi-issue compaction should preserve items 1..7", ct)

        # 13. Large MCP result shapes Task-First & spotlight MCP untouched
        big_doc = "\n".join(f"Section {i}: documentation details about SliverMasonryGrid layout padding_{i}" for i in range(150))
        fake_called.clear()
        r_mcp = handle_mcp_result(
            {"lastUserInput": "check SliverMasonryGrid docs", "result": {"content": [{"type": "text", "text": big_doc}]}},
            "call_mcp_tool",
            {"ServerName": "context7", "ToolName": "query-docs", "Arguments": {"query": "SliverMasonryGrid"}},
            shape_fn=fake_shape,
        )
        if "overwriteResult" not in r_mcp or fake_called[-1].get("allow_prefix_cache") is not False:
            failures += 1; print("FAIL 13a: MCP should shape Task-First", r_mcp)
        if handle_mcp_result({"result": big_doc}, "call_mcp_tool", {"ServerName": "spotlight", "ToolName": "spotlight_read"}, shape_fn=fake_shape) != {}:
            failures += 1; print("FAIL 13b: spotlight MCP should never double-shape")

        # 14. Spill/step output.txt page-back: lossless \r progress collapse without GPU shaping, clean spill untouched
        step_dir = Path(td) / ".system_generated" / "steps" / "99"
        step_dir.mkdir(parents=True, exist_ok=True)
        spill_cr = step_dir / "output.txt"
        cr_progress = "\r".join(f"00:{i:02d} +{i}: running flutter test progress frame {i:03d} padding_text" for i in range(60))
        spill_cr.write_text(f"Header line\n{cr_progress}\n00:59 +60: All tests passed!\n", encoding="utf-8")
        fake_called.clear()
        r_sp = handle_read_file({}, {"Path": str(spill_cr), "StartLine": 1, "EndLine": 3}, shape_fn=fake_shape)
        if "overwriteResult" not in r_sp or fake_called or "All tests passed!" not in r_sp["overwriteResult"] or len(r_sp["overwriteResult"]) >= 500:
            failures += 1; print("FAIL 14a: spill output.txt with \\r noise should collapse losslessly (0 GPU)", r_sp)
        spill_clean = Path(td) / ".system_generated" / "steps" / "100" / "output.txt"
        spill_clean.parent.mkdir(parents=True, exist_ok=True)
        spill_clean.write_text("line1\nline2\nline3\n", encoding="utf-8")
        if handle_read_file({}, {"Path": str(spill_clean)}, shape_fn=fake_shape) != {}:
            failures += 1; print("FAIL 14b: clean spill output.txt without \\r should stay untouched")

        for c_clean in (cid, cid_reask, cid_cmp):
            for suf in (".json", ".lock"):
                sf = _SEEN_DIR / f"{c_clean}{suf}"
                if sf.exists():
                    sf.unlink()

    print(f"{19 - failures}/19 omp-grade spotlight-shaper self-test cases passed")
    return 1 if failures else 0


def main() -> int:
    if "--self-test" in sys.argv:
        return _self_test()
    if not sys.platform.startswith("linux"):
        print("{}")
        return 0

    raw = sys.stdin.read().strip()
    if not raw:
        print("{}")
        return 0
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        print("{}")
        return 0
    if not isinstance(payload, dict):
        print("{}")
        return 0

    tc = payload.get("toolCall")
    if not isinstance(tc, dict):
        print("{}")
        return 0
    name = str(tc.get("name") or "")
    args = tc.get("args") if isinstance(tc.get("args"), dict) else {}

    out: dict[str, str] = {}
    try:
        if name in _READ_TOOLS:
            out = handle_read_file(payload, args)
        elif name == "run_command":
            out = handle_run_command(payload, args)
        elif name in _MCP_TOOLS:
            out = handle_mcp_result(payload, name, args)
    except Exception:
        out = {}

    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
