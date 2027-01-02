#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clean, minimal Antigravity PostToolUse transparent Fovea shaper.

Modeled directly on `oh-my-pi/packages/coding-agent/src/spotlight/{context,shape/state,shape/shape,shape/command}.ts`:
  - Focused per-call `CallContext`: strips `<ADDITIONAL_METADATA>`/`<SYSTEM_MESSAGE>` blocks,
    snaps thinking tails to word boundaries, separates current-call `query_names` from session
    `conversation_names`, and prioritizes immediate call intent over stale turn-1 task text.
  - Race-free `ShapeState`: wraps every read-check-modify-write cycle inside a single `fcntl.flock`;
    never wipes state on out-of-order parallel tool calls (compaction detected solely by >40%
    `cache_read_tokens` drop); tracks file folds (`sig=[mtime_ns, size]`), hidden re-asks, and edits.
  - Exact `omp` command classification & exemptions: spill page-backs verbatim, ranged reads <=12K
    verbatim, fold recoveries & re-asks <=12K verbatim, unified diffs <=12K verbatim, instruction
    Markdown files exempt, `is_search` requires every non-`cd` segment to be a search command
    (so `pytest | grep FAIL` stays `test_run`), and net savings gate accounts for headers/footers.
  - 100% fail-open: Linux only; daemon errors or low savings return `{}` untouched. Set
    `FOVEA_HOOK_DEBUG=1` to append diagnostic traces to `/tmp/fovea-hook-debug.log`.
"""
from __future__ import annotations

import contextlib
import fcntl
import gzip
import hashlib
import json
import os
import re
import shlex
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterator

FOVEA_URL = os.getenv("FOVEA_URL", "http://127.0.0.1:8787").rstrip("/") + "/v1/shape"
HTTP_TIMEOUT_S = 15.0
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_DEBUG = os.getenv("FOVEA_HOOK_DEBUG") == "1"
_DEBUG_LOG = Path("/tmp/fovea-hook-debug.log")

_SEEN_DIR = Path("/tmp/fovea-hook-seen")
_MAX_FILE_BYTES = 8 * 1024 * 1024
_MAX_READ_PAYLOAD_CHARS = 240_000
_MAX_CMD_PAYLOAD_CHARS = 120_000
_MAX_SEEN_PAIRS = 12_000
_MAX_HIDDEN_LINES = 4_000
_MAX_CONV_NAMES = 300
_MIN_PAIR_DEDUP_RUN = 4

# omp-aligned thresholds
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

_NARROW_READ_MAX_CHARS = 12_000
_NARROW_READ_MAX_LINES = 320
_CMD_SEARCH_MIN_CHARS = 2_600
_CMD_SEARCH_MIN_LINES = 40
_CMD_PROGRAM_MIN_CHARS = 7_800
_CMD_PROGRAM_MIN_LINES = 40
_CMD_OTHER_MIN_CHARS = 3_900
_CMD_OTHER_MIN_LINES = 40
_SHELL_SLICE_MAX_CHARS = 12_000
_SHELL_SLICE_MAX_LINES = 300
_MCP_MIN_CHARS = 3_900
_MCP_MIN_LINES = 40

_READ_MIN_SAVED_CHARS = 1_000
_READ_MIN_SAVED_RATIO = 0.20
_CMD_MIN_SAVED_CHARS = 400
_CMD_MIN_SAVED_RATIO = 0.20

_READ_TOOLS = frozenset({"read_file", "view_file"})
_MCP_TOOLS = frozenset({"call_mcp_tool", "read_resource"})
_EDIT_TOOLS = frozenset({"edit_file", "write_file", "replace_file_content", "multi_replace_file_content", "write_to_file"})
_PATH_ARG_KEYS = ("Path", "TargetFile", "AbsolutePath", "file_path", "path")
_EXEMPT_PREFIXES: tuple[Path, ...] = (
    (Path.home() / ".gemini").resolve(),
    (Path.home() / ".claude").resolve(),
    (Path.home() / ".codex").resolve(),
    (Path.home() / ".config" / "agent-rules").resolve(),
    (Path.home() / ".local" / "share" / "fovea" / "spills").resolve(),
)
_EXEMPT_BASENAMES = frozenset(
    {
        "AGENTS.md", "CLAUDE.md", "GEMINI.md", "SKILL.md", "CONTRIBUTING.md",
        "hooks.json", "config.json", "mcp_config.json",
    }
)
_BINARY_MEDIA_EXTS = frozenset(
    {
        ".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".heif", ".ico", ".bmp",
        ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".odt", ".odp",
        ".xls", ".xlsx", ".ods",
        ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac",
        ".mp4", ".webm", ".mkv", ".mov",
        ".zip", ".tar", ".gz", ".zst", ".7z", ".apk", ".jar", ".ttf", ".otf", ".woff2",
        ".so", ".dll", ".exe", ".bin", ".o", ".a", ".safetensors", ".sqlite", ".db",
    }
)

_SOURCE_EXT_RE = re.compile(
    r"\.(?:dart|pyi?|js|jsx|ts|tsx|mts|cts|mjs|cjs|rs|go|java|kts?|c|cc|cpp|h|hpp|"
    r"cu|cuh|m|mm|cs|rb|php|scala|swift|lua|luau|vue|svelte|qml|css|sh|bash|zsh|fish|cmake|zig)$",
    re.IGNORECASE,
)
_DOC_EXT_RE = re.compile(r"\.(?:md|mdx|rst)$", re.IGNORECASE)
_BARE_DELIM_RE = re.compile(r"^[{}()\[\];,.*|:=+\-`\"'\\/#\s]*$")
_FOVEA_CMD_RE = re.compile(r"(?:^|[|;&]\s*)(?:[^\s|;&]*\/)?fovea(?:\s|$)")
_SPILL_PATH_RE = re.compile(
    r"(?:\.local/share/fovea/spills/fovea-[a-zA-Z0-9_-]+\.log|\.system_generated/steps/\d+/output\.txt)"
)
_SEARCH_SEG_RE = re.compile(r"^(?:\w+=\S*\s+)*(?:rg|e?grep|fgrep|ag|fd|find|git\s+(?:grep|ls-files))\b")
_TEST_SEG_RE = re.compile(
    r"^(?:[A-Za-z_]\w*=\S+\s+|systemd-run\s+(?:--\S+(?:=\S+)?|-p\s+\S+|\s)+|"
    r"(?:bash|sh)\s+(?:-[A-Za-z]+\s+)?|npx\s+|bunx\s+|pnpm(?:\s+exec)?\s+|yarn\s+|"
    r"uv\s+run(?:\s+--?[\w-]+(?:[=\s][\w.@/-]+)?)*\s+|poetry\s+run\s+|python3?\s+-m\s+)*"
    r"(?:(?:\S*/)?(?:flutter\s+(?:test|analyze)|dart\s+(?:test|analyze)|"
    r"(?:bench_verify|verify|run_tests)\.sh|pytest|py\.test|vitest|jest|mocha|tox|nox|"
    r"eslint|ruff|mypy|tsc|biome|playwright\s+test|cargo\s+(?:test|clippy|check)|go\s+test|"
    r"golangci-lint|(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:test|lint|typecheck)|"
    r"make\s+(?:test|lint|check)|gradle\w*\s+.*test))\b",
    re.IGNORECASE,
)
_PRINT_SEG_RE = re.compile(r"^(?:cat|nl|sed\s+-n|head|tail|grep|rg|git\s+(?:diff|show)|python3?\s+-\s*<<|python3?\s+-c)\b")
_PROGRAM_CMD_RE = re.compile(r"<<-?\s*['\"]?\w+|(?:^|[;&|\n]\s*)(?:python3?|node|perl|Rscript|ruby|julia)\b")
_SPILL_DIR = Path.home() / ".local" / "share" / "fovea" / "spills"
_SEARCH_FILTER_PIPE_RE = re.compile(
    r"^(?:head|tail|sort|uniq|wc|cut|sed|awk|tr|rg|e?grep|fgrep|nl|cat|tee|column)\b"
)
_CR_IMPORTANT_FRAME_RE = re.compile(
    r"\[E\]|[A-Za-z_]*Error\b|\b(?:FAIL(?:ED|URE|S)?|ERRORS?|Exception|assert(?:ion)?|panicked|Timeout|timed out|Some tests failed)\b",
    re.IGNORECASE,
)
_SHELL_PRELUDE_RE = re.compile(r"^(?:(?:[A-Za-z_]\w*=\S+\s+)*(?:cd\s+[^&;|\n]+?\s*(?:&&|;)\s*))*")
_SHELL_SLICE_SINGLE_RE = re.compile(
    r"^(?:sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*\s+|--quiet\s+|--silent\s+)"
    r"|head\s+(?:-n\s*\+?\d+|-\d+)\s+"
    r"|tail\s+(?:-n\s*\+?\d+|-\d+)\s+"
    r"|awk\s+(?:-[a-zA-Z]+\s+\S+\s+)*['\"][^'\"]*\bNR\b)"
)
_SHELL_SLICE_PIPE_RE = re.compile(
    r"^(?:nl(?:\s+-[a-zA-Z0-9]+)*|cat(?:\s+-[a-zA-Z]*n[a-zA-Z]*)?|sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*|--quiet|--silent))\s+[^|;&]+\|\s*"
    r"(?:sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*|--quiet|--silent)|head\s+(?:-n\s*\+?\d+|-\d+)|tail\s+(?:-n\s*\+?\d+|-\d+)|nl(?:\s+-[a-zA-Z0-9]+)*|awk\s+(?:-[a-zA-Z]+\s+\S+\s+)*['\"][^'\"]*\bNR\b)"
)
_SHELL_WHOLE_FILE_RE = re.compile(
    r"^(?:cat|nl|bat)\b"
)
_SHELL_TRIVIAL_SEG_RE = re.compile(r"^(?:cd\s+[^|;&>]+|echo(?:\s+[^|;&>]+)?|printf\s+[^|;&>]+|true|false|:)$")
_EXIT_HEADER_RE = re.compile(
    r"^(?:Duration:\s*[^\n]+\n)?Command exited with code (\d+)\.\n+(?:Command output:\n)?",
    re.DOTALL,
)
_BLOCK_META_RE = re.compile(r"<(ADDITIONAL_METADATA|SYSTEM_MESSAGE)>[\s\S]*?</\1>")
_TAG_WRAP_RE = re.compile(r"</?(?:USER_REQUEST|ADDITIONAL_METADATA|SYSTEM_MESSAGE)>")
_TARGET_FILE_RE = re.compile(
    r"([A-Za-z0-9_.-]+\.(?:dart|py|ts|tsx|js|jsx|go|rs|java|kt|c|cc|cpp|h|hpp|md|mdx|yaml|yml|json|toml|sh))"
)
_GENERIC_PATH_TOKENS = frozenset(
    {
        "test", "tests", "page", "dart", "core", "spec", "app", "lib", "src", "file",
        "impl", "util", "utils", "main", "index", "mod", "init", "helper", "helpers",
        "feature", "features", "widget", "widgets", "common", "shared", "types", "model",
    }
)
_STOP_IDENTS = frozenset(
    {
        "const", "final", "class", "async", "await", "return", "import", "export", "static",
        "override", "void", "bool", "true", "false", "null", "this", "super", "switch", "while",
        "catch", "throw", "finally", "function", "interface", "typedef", "struct", "trait",
        "public", "private", "protected", "abstract", "extends", "implements", "package", "module",
        "default", "continue", "break", "yield", "typeof", "instanceof", "undefined", "none", "self",
        "find", "check", "read", "inspect", "show", "lines", "line", "file", "files", "code", "output",
    }
)


def _dbg(msg: str) -> None:
    if not _DEBUG:
        return
    try:
        with _DEBUG_LOG.open("a", encoding="utf-8") as fh:
            fh.write(f"{msg}\n")
    except OSError:
        pass


def _to_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _split_lines_strict(text: str) -> list[str]:
    """Split strictly on `\\n` (never `\\u2028`/`\\x0b`), trimming one final newline."""
    if not text:
        return []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    return lines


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


def _clean_text(s: str, limit: int, *, keep_tail: bool = False) -> str:
    if not s:
        return ""
    s = _BLOCK_META_RE.sub(" ", s)
    s = _TAG_WRAP_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) <= limit:
        return s
    if keep_tail:
        tail = s[-limit:]
        sp = tail.find(" ")
        if 0 < sp < min(48, len(tail) // 3):
            tail = tail[sp + 1 :]
        return tail.strip()
    head = s[:limit]
    sp = head.rfind(" ")
    if sp > int(limit * 0.75):
        head = head[:sp]
    return head.strip()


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


def _extract_identifiers(text: str, limit: int = 120) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for ident in re.findall(r"[A-Za-z_$][\w$]*", text):
        if len(ident) < 4 or ident.lower() in _STOP_IDENTS or ident in seen:
            continue
        seen.add(ident)
        out.append(ident)
        if len(out) >= limit:
            break
    return out


def _extract_code_query_names(text: str, limit: int = 32) -> list[str]:
    """Extract strictly code-like identifiers (snake_case, camelCase, $, backticked/qualified) — never prose words."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        if len(tok) < 4 or tok.lower() in _STOP_IDENTS or tok in seen:
            return
        seen.add(tok)
        out.append(tok)

    # 1. Explicitly backticked or immediate call-syntax identifiers (`foo`, foo(), never `word (note)`)
    for m in re.finditer(r"`([A-Za-z_$][\w$]{3,})`|\b([A-Za-z_$][\w$]{3,})\(", text):
        _add(m.group(1) or m.group(2))
        if len(out) >= limit:
            return out
    # 2. Code-shaped tokens: contains `_`/`$`, camelCase (`aB`), or PascalCase (`AbCd`)
    for ident in re.findall(r"[A-Za-z_$][\w$]{3,}", text):
        is_code_shaped = (
            ("_" in ident)
            or ("$" in ident)
            or bool(re.search(r"[a-z][A-Z]", ident))
            or bool(re.match(r"^[A-Z][a-z]+[A-Z]", ident))
        )
        if is_code_shaped:
            _add(ident)
            if len(out) >= limit:
                return out
    return out


def _write_local_spill(text: str, source_label: str) -> str | None:
    try:
        _SPILL_DIR.mkdir(parents=True, exist_ok=True)
        h = hashlib.blake2b(f"{time.time_ns()}:{source_label}:{len(text)}".encode("utf-8"), digest_size=5).hexdigest()
        path = _SPILL_DIR / f"fovea-{h}.log"
        tmp = _SPILL_DIR / f".fovea-{h}.{os.getpid()}.tmp"
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        return str(path)
    except OSError as exc:
        _dbg(f"local spill write error: {exc}")
        return None


def _extract_target_tokens(raw: str) -> list[str]:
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
        for part in re.split(r"[_.-]+", stem):
            _add(part)
    toks.sort(key=len, reverse=True)
    return toks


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


def _collapse_carriage_returns(text: str) -> tuple[str, int]:
    """Collapse terminal `\\r` progress overwrites while preserving strict 1:1 line count."""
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
        retained = [fr for fr in frames[:-1] if _CR_IMPORTANT_FRAME_RE.search(fr) and fr != final]
        out.append(" | ".join([*retained[-2:], final]) if retained else final)
    collapsed = "\n".join(out)
    return collapsed, max(0, len(text) - len(collapsed))


def _is_diff_text(lines: list[str]) -> bool:
    return any(ln.startswith("@@ -") for ln in lines) and any(
        ln.startswith(("diff --git ", "+++ ", "--- a/")) for ln in lines
    )


def _norm_line(line: str, *, strip_grep: bool = False) -> str:
    s = line.strip()
    if strip_grep:
        s = re.sub(r"^(?:[^\s:]+:)?\d+[:|-]\s*", "", s)
    else:
        s = re.sub(r"^\d+[:|]\s*", "", s)
    return re.sub(r"\s+", " ", s)


def _pair_hash(a: str, b: str) -> str:
    return hashlib.blake2b(f"{a}\x00{b}".encode("utf-8", errors="ignore"), digest_size=8).hexdigest()


def _clip_lines_to_chars(lines: list[str], max_chars: int) -> tuple[list[str], str, bool]:
    full = "\n".join(lines)
    if len(full) <= max_chars:
        return lines, full, False
    out: list[str] = []
    used = 0
    for ln in lines:
        add = len(ln) + (1 if out else 0)
        if used + add > max_chars and out:
            break
        out.append(ln)
        used += add
    return out, "\n".join(out), True


# ── Focused CallContext (omp/context.ts adapted for Antigravity transcripts) ──────────────────

def _mcp_query_hint(args: dict[str, Any]) -> str:
    hints: list[str] = []
    if args.get("Uri"):
        hints.append(str(args["Uri"]))
    inner = args.get("Arguments")
    if isinstance(inner, dict):
        for k in ("query", "topic", "q", "path", "url", "title", "intent", "libraryName"):
            v = inner.get(k)
            if isinstance(v, str) and v.strip():
                hints.append(v.strip()[:160])
    return " ".join(hints)[:240]


def _extract_call_context(
    payload: dict[str, Any],
    extra_hint: str = "",
    *,
    target_raw: str = "",
) -> dict[str, Any]:
    task = ""
    payload_user = _clean_text(str(payload.get("lastUserInput") or ""), 400)
    latest_user = payload_user
    said = ""
    thinking = ""
    focus = ""
    batch_targets: list[list[str]] = []
    latest_cache_read = 0
    last_edit_step = 0

    tp = str(payload.get("transcriptPath") or "")
    p_tp: Path | None = None
    if tp:
        cand = Path(tp)
        if cand.name == "transcript.jsonl" and cand.with_name("transcript_full.jsonl").is_file():
            cand = cand.with_name("transcript_full.jsonl")
        if cand.is_file():
            p_tp = cand

    if p_tp is not None:
        try:
            with p_tp.open("r", encoding="utf-8", errors="ignore") as f:
                head_lines = [ln for _, ln in zip(range(10), f)]
            size = p_tp.stat().st_size
            parsed_tail: list[dict[str, Any]] = []
            for tail_cap in (196_608, 1_048_576):
                with p_tp.open("rb") as f:
                    if size > tail_cap:
                        f.seek(size - tail_cap)
                        f.readline()
                    raw_tail = f.read().decode("utf-8", errors="ignore").split("\n")[-60:]
                parsed_tail = []
                for ln in raw_tail:
                    if not ln.strip():
                        continue
                    try:
                        o = json.loads(ln)
                        if isinstance(o, dict):
                            parsed_tail.append(o)
                    except Exception:
                        continue
                if parsed_tail or size <= tail_cap:
                    break

            for ln in head_lines:
                try:
                    o = json.loads(ln)
                except Exception:
                    continue
                if o.get("type") == "USER_INPUT":
                    c = _clean_text(str(o.get("content") or ""), 800)
                    if c:
                        task = c
                        break

            for o in parsed_tail:
                ot = o.get("type")
                if ot == "USER_INPUT" and not payload_user:
                    c = _clean_text(str(o.get("content") or ""), 400)
                    if c:
                        latest_user = c
                elif ot == "PLANNER_RESPONSE":
                    cr = _to_int(o.get("cache_read_tokens"))
                    if cr and cr > 0:
                        latest_cache_read = cr
                    c = _clean_text(str(o.get("content") or ""), 320, keep_tail=True)
                    th = _clean_text(str(o.get("thinking") or ""), 4_000, keep_tail=True)
                    said = c
                    thinking = th if th else ("" if c else thinking)
                    o_step = _to_int(o.get("step_index")) or 0
                    cur_batch: list[list[str]] = []
                    for tc in o.get("tool_calls") or []:
                        nm = tc.get("name")
                        a = tc.get("args") or {}
                        if nm in _EDIT_TOOLS and o_step > last_edit_step:
                            last_edit_step = o_step
                        elif nm == "update_focus" and a.get("focus"):
                            focus = _clean_text(_unquote_arg(a["focus"]), 160)
                        elif nm == "run_command" and a.get("CommandLine"):
                            cur_batch.append(_extract_target_tokens(_unquote_arg(a["CommandLine"])))
                        elif nm in _READ_TOOLS:
                            rp = next((_unquote_arg(a[k]) for k in _PATH_ARG_KEYS if a.get(k)), "")
                            cur_batch.append(_extract_target_tokens(rp))
                        elif nm in _MCP_TOOLS:
                            cur_batch.append(_extract_target_tokens(_mcp_query_hint(a)))
                    if cur_batch:
                        batch_targets = cur_batch
        except OSError as exc:
            _dbg(f"transcript read error: {exc}")

    if not task:
        task = latest_user

    target_tokens = _extract_target_tokens(target_raw or extra_hint)
    focused_think = ""
    if thinking:
        matched = _find_match_window(thinking, target_tokens, 260)
        if matched:
            focused_think = matched
        else:
            low_th = thinking.lower()
            tset = set(target_tokens)
            sibling_hit = len(batch_targets) > 1 and bool(tset) and any(
                any(tok not in tset and tok in low_th for tok in sib) for sib in batch_targets
            )
            if not sibling_hit:
                focused_think = _clean_text(thinking, 220, keep_tail=True)

    # Focused intent: call-specific hint + target thinking + current user goal (no 600-char turn-1 soup)
    user_goal = latest_user or task
    parts = [p for p in (_clean_text(extra_hint, 160), focused_think, focus, _clean_text(user_goal, 220)) if p]
    deduped: list[str] = []
    for p in parts:
        if not any(p in prev or prev in p for prev in deduped):
            deduped.append(p)
    intent = _clean_text(" | ".join(deduped), 360)

    q_names = _extract_code_query_names(f"{focused_think}\n{user_goal[:300]}", limit=32)
    c_names = _extract_identifiers(f"{extra_hint}\n{focused_think}\n{said}\n{user_goal}", limit=120)
    return {
        "task": _clean_text(task, 600),
        "said": _clean_text(focused_think or said, 360, keep_tail=True),
        "intent": intent,
        "query_names": q_names,
        "names": c_names,
        "cache_read_tokens": latest_cache_read,
        "last_edit_step": last_edit_step,
    }


# ── Race-Free File-Locked ShapeState (omp/shape/state.ts) ────────────────────────────────────

def _empty_store() -> dict[str, Any]:
    return {
        "meta": {"last_cache_read": 0, "last_edit_step": 0},
        "files": {},
        "pairs": [],
        "folded": {},
        "hidden": [],
        "last_collapsed": [],
        "names": [],
    }


def _seen_file(conv_id: str) -> Path:
    h = hashlib.sha256(conv_id.encode("utf-8")).hexdigest()[:16]
    return _SEEN_DIR / f"{h}.json"


def _read_store_unlocked(conv_id: str) -> dict[str, Any]:
    f = _seen_file(conv_id)
    if not f.is_file():
        return _empty_store()
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            base = _empty_store()
            for k in base:
                if k in data and isinstance(data[k], type(base[k])):
                    base[k] = data[k]
            return base
    except Exception as exc:
        _dbg(f"store load error: {exc}")
    return _empty_store()


def _write_store_unlocked(conv_id: str, store: dict[str, Any]) -> None:
    f = _seen_file(conv_id)
    payload = {
        "meta": store.get("meta") or {"last_cache_read": 0, "last_edit_step": 0},
        "files": dict(list((store.get("files") or {}).items())[-80:]),
        "pairs": (store.get("pairs") or [])[-_MAX_SEEN_PAIRS:],
        "folded": dict(list((store.get("folded") or {}).items())[-80:]),
        "hidden": (store.get("hidden") or [])[-_MAX_HIDDEN_LINES:],
        "last_collapsed": (store.get("last_collapsed") or [])[-500:],
        "names": (store.get("names") or [])[-_MAX_CONV_NAMES:],
    }
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, f)


@contextlib.contextmanager
def _locked_store(conv_id: str) -> Iterator[dict[str, Any]]:
    """Atomic read-modify-write under exclusive `fcntl.flock` (zero TOCTOU / parallel clobber)."""
    if not conv_id:
        yield _empty_store()
        return
    try:
        _SEEN_DIR.mkdir(parents=True, exist_ok=True)
        lock_path = _seen_file(conv_id).with_suffix(".lock")
        with lock_path.open("w", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                store = _read_store_unlocked(conv_id)
                before = json.dumps(store, sort_keys=True)
                yield store
                if json.dumps(store, sort_keys=True) != before:
                    _write_store_unlocked(conv_id, store)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    except OSError as exc:
        _dbg(f"store lock error: {exc}")
        yield _empty_store()


def _sync_meta_in_place(store: dict[str, Any], cache_read_tokens: int, last_edit_step: int) -> None:
    meta = store["meta"]
    prev_cache = int(meta.get("last_cache_read") or 0)
    prev_edit = int(meta.get("last_edit_step") or 0)
    # Detect context compaction strictly via >40% cache_read drop (never via parallel step_idx ordering)
    if cache_read_tokens > 0 and prev_cache >= 40_000 and cache_read_tokens < int(prev_cache * 0.60):
        fresh = _empty_store()
        store.clear()
        store.update(fresh)
        meta = store["meta"]
        prev_cache, prev_edit = 0, 0
    if last_edit_step > prev_edit:
        store["last_collapsed"] = []
    meta["last_cache_read"] = cache_read_tokens if cache_read_tokens > 0 else prev_cache
    meta["last_edit_step"] = max(prev_edit, last_edit_step)


def _overlaps(cand: set[str], prev: set[str], share: float) -> bool:
    req = max(_REASK_MIN_LINES, int(-(-len(cand) * share // 1)))
    if min(len(cand), len(prev)) < req:
        return False
    hits = 0
    for k in cand:
        if k in prev:
            hits += 1
            if hits >= req:
                return True
    return False


def _is_reask(store: dict[str, Any], lines: list[str], total_chars: int, *, strip_grep: bool = False) -> bool:
    if total_chars > _EXEMPT_MAX_CHARS:
        return False
    hid = set(store.get("hidden") or [])
    if len(hid) >= _REASK_MIN_LINES:
        cand = {k for ln in lines if len(k := _norm_line(ln, strip_grep=strip_grep)) >= _AGAIN_CHARS}
        if _overlaps(cand, hid, 0.20):
            return True
    last_col = set(store.get("last_collapsed") or [])
    if len(last_col) >= _REASK_MIN_LINES:
        cand = {k for ln in lines if len(k := _norm_line(ln, strip_grep=strip_grep)) >= _WITNESS_CHARS}
        if _overlaps(cand, last_col, 0.50):
            return True
    return False


def _consume_fold_recovery(store: dict[str, Any], file_path: str, file_sig: list[int], first_line: int, last_line: int) -> bool:
    entry = (store.get("folded") or {}).get(file_path)
    if not isinstance(entry, dict) or entry.get("sig") != file_sig:
        return False
    hit = False
    rem: list[list[int]] = []
    for sp in entry.get("spans") or []:
        if not isinstance(sp, list) or len(sp) != 2:
            continue
        a, b = int(sp[0]), int(sp[1])
        if max(first_line, a) <= min(last_line, b):
            hit = True
            if a < first_line:
                rem.append([a, first_line - 1])
            if b > last_line:
                rem.append([last_line + 1, b])
        else:
            rem.append([a, b])
    if not hit:
        return False
    if rem:
        store["folded"][file_path] = {"sig": file_sig, "spans": rem}
    else:
        store["folded"].pop(file_path, None)
    return True


def _find_seen_lines_from_store(
    store: dict[str, Any],
    lines: list[str],
    first_line: int,
    *,
    file_path: str | None = None,
    file_sig: list[int] | None = None,
    strip_grep: bool = False,
) -> list[int]:
    if not lines:
        return []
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
            if (j - i + 1) >= _MIN_PAIR_DEDUP_RUN and any(
                len(norms[k]) >= _WITNESS_CHARS and not _BARE_DELIM_RE.match(norms[k]) for k in range(i, j + 1)
            ):
                for k in range(i, j + 1):
                    matched.add(first_line + k)
            i = j + 1
    return sorted(matched)


def _record_state_in_place(
    store: dict[str, Any],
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
    if file_path and file_sig is not None and kept_line_numbers:
        ent = store["files"].get(file_path)
        prev = set(ent.get("seen") or []) if (isinstance(ent, dict) and ent.get("sig") == file_sig) else set()
        store["files"][file_path] = {"sig": file_sig, "seen": sorted(prev | set(kept_line_numbers))[-4000:]}
    if len(lines) >= 2 and len(kept_line_numbers) >= 2:
        kept_idx = {ln - first_line for ln in kept_line_numbers if first_line <= ln < first_line + len(lines)}
        if len(kept_idx) >= 2:
            norms = [_norm_line(ln, strip_grep=strip_grep) for ln in lines]
            ex = store["pairs"]
            ex_set = set(ex)
            for i in range(len(lines) - 1):
                if i in kept_idx and (i + 1) in kept_idx and (norms[i] or norms[i + 1]):
                    h = _pair_hash(norms[i], norms[i + 1])
                    if h not in ex_set:
                        ex.append(h)
                        ex_set.add(h)
    if file_path and file_sig is not None and folded_spans:
        prev_f = store["folded"].get(file_path)
        base = list(prev_f.get("spans") or []) if (isinstance(prev_f, dict) and prev_f.get("sig") == file_sig) else []
        store["folded"][file_path] = {"sig": file_sig, "spans": base + [list(sp) for sp in folded_spans]}
    if clear_shown_hidden and store["hidden"]:
        shown = {k for ln in lines if len(k := _norm_line(ln, strip_grep=strip_grep)) >= _AGAIN_CHARS}
        if shown:
            store["hidden"] = [k for k in store["hidden"] if k not in shown]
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


# ── Shell Command Classification (exact omp/shape/command.ts) ────────────────────────────────

def _strip_quoted(s: str) -> str:
    out: list[str] = []
    q: str | None = None
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if q:
            if ch == "\\" and q == '"' and i + 1 < n:
                out.extend((" ", " "))
                i += 2
                continue
            if ch == q:
                q = None
            out.append(" ")
            i += 1
        elif ch in ("'", '"'):
            q = ch
            out.append(" ")
            i += 1
        elif ch == "\\" and i + 1 < n:
            out.extend((" ", " "))
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _has_unquoted_heredoc(cmd: str) -> bool:
    return "<<" in _strip_quoted(cmd)


def _split_shell_segments(cmd: str) -> list[str] | None:
    if not cmd or _has_unquoted_heredoc(cmd):
        return None
    segs: list[str] = []
    buf: list[str] = []
    q: str | None = None
    i, n = 0, len(cmd)
    while i < n:
        ch = cmd[i]
        if q:
            buf.append(ch)
            if ch == "\\" and q == '"' and i + 1 < n:
                buf.append(cmd[i + 1])
                i += 2
                continue
            if ch == q:
                q = None
            i += 1
        elif ch in ("'", '"'):
            q = ch
            buf.append(ch)
            i += 1
        elif ch == "\\":
            buf.append(ch)
            if i + 1 < n:
                buf.append(cmd[i + 1])
                i += 2
            else:
                i += 1
        elif ch in (";", "\n") or (ch in ("&", "|") and i + 1 < n and cmd[i + 1] == ch):
            segs.append("".join(buf).strip())
            buf = []
            i += 2 if ch in ("&", "|") else 1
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


def _is_search_cmd(cmd: str) -> bool:
    segs = _split_shell_segments(cmd)
    if not segs:
        return False
    active = [_strip_harmless_redirects(s) for s in segs]
    active = [s for s in active if s and not _SHELL_TRIVIAL_SEG_RE.match(s)]
    if not active:
        return False
    for s in active:
        unq = _strip_quoted(s)
        if re.search(r"(?:^|\s)-(?:exec|execdir|ok|okdir)\b", unq):
            return False
        stages = [st.strip() for st in unq.split("|") if st.strip()]
        if not stages or not _SEARCH_SEG_RE.match(stages[0]):
            return False
        # Downstream pipe stages must be pure filters/formatters (never `xargs pytest` or `python3 analyze.py`)
        if any(not _SEARCH_FILTER_PIPE_RE.match(st) for st in stages[1:]):
            return False
    return True


def _is_test_cmd(cmd: str) -> bool:
    segs = _split_shell_segments(cmd)
    if segs is None:
        return False
    active = [_strip_harmless_redirects(s) for s in segs]
    active = [s for s in active if s and not _SHELL_TRIVIAL_SEG_RE.match(s)]
    if not any(_TEST_SEG_RE.match(s) for s in active):
        return False
    return not any(
        _PRINT_SEG_RE.match(s) and not re.search(r"\.(?:log|txt|out)\b", s) and not re.match(r"^(?:head|tail)\s+-n?\s*\d+\s*$", s)
        for s in active
    )


_SLICE_STAGE_RE = re.compile(
    r"^(?:sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*|--quiet|--silent)"
    r"|head\s+(?:-n\s*\+?\d+|-\d+)"
    r"|tail\s+(?:-n\s*\+?\d+|-\d+)"
    r"|nl(?:\s+-[a-zA-Z0-9]+)*"
    r"|awk\s+(?:-[a-zA-Z]+\s+\S+\s+)*['\"][^'\"]*\bNR\b)"
)
_SLICE_SRC_RE = re.compile(
    r"^(?:nl(?:\s+-[a-zA-Z0-9]+)*|cat(?:\s+-[a-zA-Z]*n[a-zA-Z]*)?|sed\s+(?:-[a-zA-Z]*n[a-zA-Z]*|--quiet|--silent)"
    r"|head\s+(?:-n\s*\+?\d+|-\d+)|tail\s+(?:-n\s*\+?\d+|-\d+))\s+\S"
)


def _split_pipes_unquoted(seg: str) -> list[str]:
    stages: list[str] = []
    buf: list[str] = []
    q: str | None = None
    i, n = 0, len(seg)
    while i < n:
        ch = seg[i]
        if q:
            buf.append(ch)
            if ch == "\\" and q == '"' and i + 1 < n:
                buf.append(seg[i + 1])
                i += 2
                continue
            if ch == q:
                q = None
            i += 1
        elif ch in ("'", '"'):
            q = ch
            buf.append(ch)
            i += 1
        elif ch == "\\" and i + 1 < n:
            buf.extend((ch, seg[i + 1]))
            i += 2
        elif ch == "|":
            stages.append("".join(buf).strip())
            buf = []
            i += 1
        else:
            buf.append(ch)
            i += 1
    if buf:
        stages.append("".join(buf).strip())
    return stages


def _is_narrow_shell_slice(cmd: str) -> bool:
    segs = _split_shell_segments(cmd)
    if not segs:
        return False
    count = 0
    for raw in segs:
        seg = _strip_harmless_redirects(raw)
        if not seg or _SHELL_TRIVIAL_SEG_RE.match(seg):
            continue
        unq = _strip_quoted(seg)
        if ">" in unq or re.search(r"\bsed\s+(?:[^|]*\s)?-[a-zA-Z]*i\b", unq):
            return False
        stages = _split_pipes_unquoted(seg)
        pipes = len(stages) - 1
        if pipes > 2:
            return False
        if pipes == 0:
            if not _SHELL_SLICE_SINGLE_RE.match(seg):
                return False
        elif pipes == 1:
            if not (_SHELL_SLICE_PIPE_RE.match(seg) or (_SLICE_SRC_RE.match(stages[0]) and _SLICE_STAGE_RE.match(stages[1]))):
                return False
        else:
            if not (_SLICE_SRC_RE.match(stages[0]) and all(_SLICE_STAGE_RE.match(st) for st in stages[1:])):
                return False
        count += 1
    return count > 0


def _extract_whole_shell_file(cmd: str, cwd: str) -> tuple[bool, Path | None]:
    segs = _split_shell_segments(cmd)
    if not segs:
        return False, None
    cur_dir = Path(cwd).expanduser() if cwd else Path.cwd()
    targets: list[Path] = []
    reads = 0
    has_glob = False
    for raw in segs:
        seg = _strip_harmless_redirects(raw)
        if not seg:
            continue
        try:
            tokens = shlex.split(seg, comments=True)
        except ValueError:
            return False, None
        if not tokens:
            continue
        if tokens[0] == "cd" and len(tokens) == 2:
            d = Path(tokens[1]).expanduser()
            cur_dir = (d if d.is_absolute() else (cur_dir / d)).resolve()
            continue
        # Only non-printing trivial segments (`true`/`false`/`:`) may precede a whole-file read; never `echo`/`printf`!
        if tokens[0] in ("true", "false", ":") and len(tokens) == 1:
            continue
        unq = _strip_quoted(seg)
        if ">" in unq or "|" in unq or tokens[0] not in ("cat", "nl", "bat"):
            return False, None
        prog = tokens[0]
        # Reject pre-numbered (`nl`, `cat -n/-b`) or blank-squeezing (`cat -s`) output so coordinates & outline stay exact
        if prog == "nl":
            return False, None
        opts_with_arg = (
            {"-l", "--language", "--theme", "--style", "--tabs", "--wrap", "-r", "--line-range", "-H", "--highlight-line"}
            if prog == "bat"
            else set()
        )
        file_args: list[str] = []
        idx = 1
        while idx < len(tokens):
            tok = tokens[idx]
            if tok == "--":
                file_args.extend(tokens[idx + 1 :])
                break
            if prog == "bat" and (
                tok.startswith("-r") or tok in ("--line-range", "-d", "--diff") or tok.startswith("--line-range=")
            ):
                return False, None
            if prog == "cat":
                if tok in ("--number", "--number-nonblank", "--squeeze-blank"):
                    return False, None
                if tok.startswith("-") and not tok.startswith("--") and any(c in "nbs" for c in tok[1:]):
                    return False, None
            if tok in opts_with_arg:
                idx += 2
                continue
            if tok.startswith("-"):
                idx += 1
                continue
            file_args.append(tok)
            idx += 1
        if not file_args:
            return False, None
        reads += 1
        for fa in file_args:
            if any(ch in fa for ch in ("*", "?", "[")):
                has_glob = True
            fp = Path(fa).expanduser()
            targets.append((fp if fp.is_absolute() else (cur_dir / fp)).resolve())
    return reads > 0, (None if has_glob else (targets[0] if len(targets) == 1 else None))


# ── HTTP Client & Tool Handlers ──────────────────────────────────────────────────────────────

def _call_shape(body: dict[str, Any], timeout: float = HTTP_TIMEOUT_S) -> dict[str, Any] | None:
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    data = gzip.compress(raw, compresslevel=1) if len(raw) >= 16384 else raw
    if data is not raw:
        headers["Content-Encoding"] = "gzip"
    req = urllib.request.Request(FOVEA_URL, data=data, headers=headers, method="POST")
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")) if resp.status == 200 else None
    except Exception as exc:
        _dbg(f"POST /v1/shape failed: {exc}")
        return None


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
    return (Path(art) / ".system_generated" / "steps" / str(step_idx) / "output.txt") if (art and step_idx is not None) else None


def handle_read_file(payload: dict[str, Any], args: dict[str, Any], *, shape_fn=_call_shape) -> dict[str, str]:
    if payload.get("error"):
        return {}
    if any(
        args.get(k) is not None
        for k in ("ByteOffset", "offset", "limit", "DocumentOptions", "ImageOptions", "SpreadsheetOptions", "AudioOptions", "VideoOptions")
    ):
        return {}

    raw_path = next((str(args[k]).strip() for k in _PATH_ARG_KEYS if isinstance(args.get(k), str) and str(args[k]).strip()), "")
    if not raw_path:
        return {}

    cwd = str(payload.get("cwd") or "")
    try:
        p = Path(raw_path).expanduser()
        resolved = ((Path(cwd) / p) if (not p.is_absolute() and cwd) else p).resolve()
        st = resolved.stat()
    except OSError:
        return {}

    is_spill = bool(_SPILL_PATH_RE.search(str(resolved)))
    if not is_spill and (_is_under_exempt(resolved) or resolved.suffix.lower() in _BINARY_MEDIA_EXTS):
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
        if "\r" not in full_text:
            return {}
        nl_lines = _split_lines_strict(full_text)
        if not nl_lines:
            return {}
        s0, e0 = _to_int(args.get("StartLine")), _to_int(args.get("EndLine"))
        fl_s = max(1, s0) if s0 is not None else 1
        ll_s = min(len(nl_lines), e0) if e0 is not None else min(len(nl_lines), fl_s + 799)
        if fl_s > ll_s:
            return {}
        collapsed, cr_saved = _collapse_carriage_returns("\n".join(nl_lines[fl_s - 1 : ll_s]))
        if cr_saved < 1500:
            return {}
        numbered = "\n".join(f"{fl_s + i}: {ln}" for i, ln in enumerate(collapsed.split("\n")))
        return {"overwriteResult": f"Showing lines {fl_s}-{ll_s} of {len(nl_lines)} (lossless \\r progress collapsed, -{cr_saved:,} chars)\n{numbered}"}

    all_lines = _split_lines_strict(full_text)
    total_lines = len(all_lines)
    if total_lines == 0:
        return {}

    start, end = _to_int(args.get("StartLine")), _to_int(args.get("EndLine"))
    is_ranged = start is not None or end is not None
    first_line = max(1, start) if start is not None else 1
    last_line = min(total_lines, end) if end is not None else total_lines
    if first_line > last_line:
        return {}

    slice_lines = all_lines[first_line - 1 : last_line]
    slice_text = "\n".join(slice_lines)
    n_slice, n_chars = len(slice_lines), len(slice_text)
    conv_id = str(payload.get("conversationId") or "")
    sig = [int(st.st_mtime_ns), int(st.st_size)]

    short_target = "/".join(Path(raw_path).parts[-2:]) if len(Path(raw_path).parts) >= 2 else raw_path
    ctx = _extract_call_context(payload, extra_hint=f"Inspect {short_target}", target_raw=raw_path)

    # Atomic state check (compaction, fold recovery, re-ask, seen lookup)
    with _locked_store(conv_id) as store:
        _sync_meta_in_place(store, ctx["cache_read_tokens"], ctx["last_edit_step"])

        def _commit_verbatim() -> None:
            _record_state_in_place(
                store, slice_lines, list(range(first_line, last_line + 1)), first_line,
                file_path=str(resolved), file_sig=sig, clear_shown_hidden=True, conv_names=ctx["names"],
            )

        if n_chars <= _EXEMPT_MAX_CHARS:
            if _consume_fold_recovery(store, str(resolved), sig, first_line, last_line) or _is_reask(store, slice_lines, n_chars) or _is_diff_text(slice_lines):
                _commit_verbatim()
                return {}
        if is_ranged and n_chars <= _NARROW_READ_MAX_CHARS and n_slice <= _NARROW_READ_MAX_LINES:
            _commit_verbatim()
            return {}

        is_source = bool(_SOURCE_EXT_RE.search(resolved.name))
        is_doc = bool(_DOC_EXT_RE.search(resolved.name))
        if not is_ranged:
            if is_source:
                if (n_slice <= _SOURCE_WHOLE_MIN_LINES or n_chars <= _SOURCE_WHOLE_MIN_CHARS) and n_chars <= _WHOLE_ABS_CAP_CHARS:
                    _commit_verbatim()
                    return {}
                shape_kind, budget = "source_whole", max(3200, min(6000, int(n_chars * 0.35)))
            elif is_doc:
                if (n_slice <= _DOC_WHOLE_MIN_LINES or n_chars <= _DOC_WHOLE_MIN_CHARS) and n_chars <= _WHOLE_ABS_CAP_CHARS:
                    _commit_verbatim()
                    return {}
                shape_kind, budget = "doc_whole", 5000
            else:
                if (n_slice <= _OTHER_WHOLE_MIN_LINES or n_chars <= _OTHER_WHOLE_MIN_CHARS) and n_chars <= _WHOLE_ABS_CAP_CHARS:
                    _commit_verbatim()
                    return {}
                shape_kind, budget = "other", max(3000, min(5400, int(n_chars * 0.35)))
        else:
            shape_kind = "source_ranged" if is_source else "other"
            budget = max(2800, min(4800, int(n_chars * 0.40)))

        send_lines, send_text, was_clipped = _clip_lines_to_chars(slice_lines, _MAX_READ_PAYLOAD_CHARS)
        eff_last_line = first_line + len(send_lines) - 1
        seen_prev = (
            []
            if shape_kind in ("source_whole", "doc_whole")
            else _find_seen_lines_from_store(store, send_lines, first_line, file_path=str(resolved), file_sig=sig)
        )
        all_names = list(dict.fromkeys([*(store.get("names") or []), *ctx["names"]]))[-250:]

    res = shape_fn(
        {
            "text": send_text,
            "task": ctx["task"],
            "said": ctx["said"],
            "intent": ctx["intent"],
            "query_names": ctx["query_names"],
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
        }
    )
    if not isinstance(res, dict) or not res.get("shaped_text"):
        return {}
    steps = res.get("steps") if isinstance(res.get("steps"), list) else []
    shaped_body = str(res["shaped_text"])
    step_label = "outline" if "outline" in steps else ("doc-fold" if "docs" in steps else "shaped")
    dedup_note = ", `↺ [A-B]` = already shown" if "↺ [" in shaped_body else ""
    clip_note = f" [clipped at line {eff_last_line}]" if was_clipped else ""
    in_c = len(send_text)
    saved_ratio_est = max(0.0, 1.0 - (len(shaped_body) / max(in_c, 1)))
    header = (
        f"[Fovea-{step_label} read_file: {raw_path} (lines {first_line}-{eff_last_line}/{total_lines}{clip_note}, "
        f"kept {res.get('kept_lines')}/{res.get('total_lines')}, -{saved_ratio_est * 100:.0f}%, "
        f"{float(res.get('latency_ms') or 0):.0f}ms)]\n"
        f"# `… [lines A-B]` / `… [A-B]` = folded/omitted{dedup_note}. Batch any needed `[A-B]` range reads in parallel.\n"
    )
    final_out = header + shaped_body
    net_saved = in_c - len(final_out)
    net_ratio = net_saved / max(in_c, 1)
    min_ratio = 0.18 if ("outline" in steps or "docs" in steps) else _READ_MIN_SAVED_RATIO

    with _locked_store(conv_id) as store:
        if steps == ["none"] or net_saved < _READ_MIN_SAVED_CHARS or net_ratio < min_ratio:
            _record_state_in_place(
                store, send_lines, list(range(first_line, eff_last_line + 1)), first_line,
                file_path=str(resolved), file_sig=sig, clear_shown_hidden=True, conv_names=ctx["names"],
            )
            return {}
        kept_nums = [int(x) for x in (res.get("kept_line_numbers") or [])]
        _record_state_in_place(
            store, send_lines, kept_nums, first_line,
            file_path=str(resolved), file_sig=sig,
            folded_spans=res.get("folded_spans") if isinstance(res.get("folded_spans"), list) else None,
            hidden_norms=res.get("hidden_norms") if isinstance(res.get("hidden_norms"), list) else None,
            collapsed_norms=res.get("collapsed_norms") if isinstance(res.get("collapsed_norms"), list) else [],
            conv_names=ctx["names"],
        )
    return {"overwriteResult": final_out}


def handle_mcp_result(payload: dict[str, Any], tool_name: str, args: dict[str, Any], *, shape_fn=_call_shape) -> dict[str, str]:
    if payload.get("error"):
        return {}
    server = str(args.get("ServerName") or "").strip()
    if server.lower() == "fovea":
        return {}
    if tool_name == "call_mcp_tool":
        sub = str(args.get("ToolName") or "").strip()
        label = f"mcp {server}.{sub}" if (server and sub) else (server or tool_name)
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

    body_lines = _split_lines_strict(raw_text)
    conv_id = str(payload.get("conversationId") or "")
    hint = _mcp_query_hint(args)
    ctx = _extract_call_context(payload, extra_hint=hint, target_raw=f"{label} {hint}")

    with _locked_store(conv_id) as store:
        _sync_meta_in_place(store, ctx["cache_read_tokens"], ctx["last_edit_step"])
        if _is_reask(store, body_lines, len(raw_text)) or len(raw_text) <= _MCP_MIN_CHARS or len(body_lines) <= _MCP_MIN_LINES:
            if 5 <= len(body_lines) <= 400:
                _record_state_in_place(store, body_lines, list(range(1, len(body_lines) + 1)), 1, clear_shown_hidden=True, conv_names=ctx["names"])
            return {}
        send_lines, send_text, was_clipped = _clip_lines_to_chars(body_lines, _MAX_CMD_PAYLOAD_CHARS)
        seen_prev = _find_seen_lines_from_store(store, send_lines, 1)

    created_local_spill: str | None = None
    if was_clipped and spill_ref is None:
        created_local_spill = _write_local_spill(raw_text, label)
        spill_ref = created_local_spill

    def _cleanup_local_spill(extra: str | None = None) -> None:
        spill_root = _SPILL_DIR.resolve()
        for sp in (created_local_spill, extra):
            if not sp:
                continue
            try:
                p_sp = Path(sp).resolve()
                p_sp.relative_to(spill_root)
                p_sp.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass

    budget = max(3200, min(5600, int(len(send_text) * 0.35)))
    try:
        res = shape_fn(
            {
                "text": send_text,
                "task": ctx["task"],
                "said": ctx["said"],
                "intent": ctx["intent"] or hint or label,
                "query_names": ctx["query_names"],
                "conversation_names": ctx["names"],
                "source": label[:300],
                "shape_kind": "other",
                "is_read": False,
                "budget_chars": budget,
                "thinking": "low",
                "save_spill": (spill_ref is None),
                "number_lines": True,
                "first_line": 1,
                "seen_lines": seen_prev,
            }
        )
        if not isinstance(res, dict) or not res.get("shaped_text"):
            _cleanup_local_spill(res.get("spill_path") if isinstance(res, dict) else None)
            return {}
        steps = res.get("steps") if isinstance(res.get("steps"), list) else []
        shaped_body = str(res["shaped_text"])
        server_spill = str(res.get("spill_path") or "") if isinstance(res.get("spill_path"), str) else None
        final_spill = spill_ref or server_spill
        in_c = len(send_text)
        saved_est = max(0.0, 1.0 - (len(shaped_body) / max(in_c, 1)))
        clip_note = f" [clipped at line {len(send_lines)}]" if was_clipped else ""
        footer = (
            f"\n# [Fovea-shaped {label}: kept {res.get('kept_lines')}/{len(body_lines)} lines{clip_note} "
            f"(-{saved_est * 100:.0f}%, {float(res.get('latency_ms') or 0):.0f}ms)"
            + (f" | full output: {final_spill} | read a specific `… [A-B]` range only if needed]" if final_spill else "]")
        )
        final_out = shaped_body + footer
        net_saved = in_c - len(final_out)
        with _locked_store(conv_id) as store:
            if steps == ["none"] or net_saved < _CMD_MIN_SAVED_CHARS or (net_saved / max(in_c, 1)) < _CMD_MIN_SAVED_RATIO:
                _cleanup_local_spill(server_spill)
                if len(send_lines) <= 400:
                    _record_state_in_place(store, send_lines, list(range(1, len(send_lines) + 1)), 1, clear_shown_hidden=True)
                return {}
            kept_nums = [int(x) for x in (res.get("kept_line_numbers") or [])]
            _record_state_in_place(
                store, send_lines, kept_nums, 1,
                hidden_norms=res.get("hidden_norms") if isinstance(res.get("hidden_norms"), list) else None,
                collapsed_norms=res.get("collapsed_norms") if isinstance(res.get("collapsed_norms"), list) else [],
            )
        return {"overwriteResult": final_out}
    except Exception as exc:
        _dbg(f"handle_mcp_result post-spill error: {exc}")
        _cleanup_local_spill()
        return {}


def handle_run_command(payload: dict[str, Any], args: dict[str, Any], *, shape_fn=_call_shape) -> dict[str, str]:
    cmd = str(args.get("CommandLine") or args.get("command") or "").strip()
    if not cmd or _FOVEA_CMD_RE.search(cmd) or args.get("IsDaemon"):
        return {}
    is_page_back = bool(_SPILL_PATH_RE.search(cmd)) and (_is_narrow_shell_slice(cmd) or _extract_whole_shell_file(cmd, str(payload.get("cwd") or ""))[0])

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
    body_lines = _split_lines_strict(body)

    def _maybe_cr() -> dict[str, str]:
        return {"overwriteResult": f"{exit_prefix}{body}"} if cr_saved >= 1500 else {}

    is_search = _is_search_cmd(cmd)
    is_whole_shell, whole_path = (False, None) if is_search else _extract_whole_shell_file(cmd, str(payload.get("cwd") or ""))
    is_slice_shell = (not is_search) and (not is_whole_shell) and _is_narrow_shell_slice(cmd)
    is_test = (not is_search) and (not is_whole_shell) and (not is_slice_shell) and _is_test_cmd(cmd)
    is_program = (not is_test) and bool(_PROGRAM_CMD_RE.search(cmd))
    wrote_text = cmd if _has_unquoted_heredoc(cmd) else ""

    conv_id = str(payload.get("conversationId") or "")
    tool_summary = str(args.get("toolSummary") or "")
    ctx = _extract_call_context(payload, extra_hint=tool_summary, target_raw=f"{tool_summary} {cmd}")

    shape_kind = "other"
    is_read_like = False
    budget = 3_000
    whole_sig: list[int] | None = None
    try_short_seen = False

    with _locked_store(conv_id) as store:
        _sync_meta_in_place(store, ctx["cache_read_tokens"], ctx["last_edit_step"])

        def _commit_cmd_verbatim() -> None:
            if 5 <= len(body_lines) <= 400:
                _record_state_in_place(
                    store, body_lines, list(range(1, len(body_lines) + 1)), 1,
                    strip_grep=is_search, clear_shown_hidden=True, conv_names=ctx["names"],
                )

        if len(body) <= _EXEMPT_MAX_CHARS and _is_diff_text(body_lines):
            _commit_cmd_verbatim()
            return _maybe_cr()
        if (not is_test) and _is_reask(store, body_lines, len(body), strip_grep=is_search):
            _commit_cmd_verbatim()
            return _maybe_cr()
        if is_slice_shell and len(body_lines) <= _SHELL_SLICE_MAX_LINES and len(body) <= _SHELL_SLICE_MAX_CHARS:
            _commit_cmd_verbatim()
            return _maybe_cr()

        if is_whole_shell:
            is_src = bool(whole_path and _SOURCE_EXT_RE.search(whole_path.name))
            is_doc = bool(whole_path and _DOC_EXT_RE.search(whole_path.name))
            if whole_path and whole_path.is_file():
                try:
                    fst = whole_path.stat()
                    whole_sig = [int(fst.st_mtime_ns), int(fst.st_size)]
                    if len(body) <= _EXEMPT_MAX_CHARS and _consume_fold_recovery(store, str(whole_path), whole_sig, 1, len(body_lines)):
                        _commit_cmd_verbatim()
                        return _maybe_cr()
                except OSError:
                    whole_path = None
            min_l = _SOURCE_WHOLE_MIN_LINES if is_src else (_DOC_WHOLE_MIN_LINES if is_doc else _OTHER_WHOLE_MIN_LINES)
            min_c = _SOURCE_WHOLE_MIN_CHARS if is_src else (_DOC_WHOLE_MIN_CHARS if is_doc else _OTHER_WHOLE_MIN_CHARS)
            if (len(body_lines) <= min_l or len(body) <= min_c) and len(body) <= _WHOLE_ABS_CAP_CHARS:
                _commit_cmd_verbatim()
                return _maybe_cr()
            shape_kind = "source_whole" if is_src else ("doc_whole" if is_doc else "other")
            is_read_like = whole_path is not None
            budget = 5000 if is_doc else max(3000, min(5600, int(len(body) * 0.35)))
        elif is_test:
            if len(body_lines) < 40 and len(body) <= 7_800:
                _commit_cmd_verbatim()
                return _maybe_cr()
            shape_kind, budget = "test_run", 6_000
        elif is_search:
            if (len(body) <= _CMD_SEARCH_MIN_CHARS or len(body_lines) <= _CMD_SEARCH_MIN_LINES) and len(body) <= _EXEMPT_MAX_CHARS:
                try_short_seen = True
            else:
                shape_kind, budget = "search", 2_000
        elif is_program:
            if (len(body) <= _CMD_PROGRAM_MIN_CHARS or len(body_lines) <= _CMD_PROGRAM_MIN_LINES) and len(body) <= _WHOLE_ABS_CAP_CHARS:
                try_short_seen = True
            else:
                shape_kind, budget = "program", 3_000
        else:
            if (len(body) <= _CMD_OTHER_MIN_CHARS or len(body_lines) <= _CMD_OTHER_MIN_LINES) and len(body) <= _EXEMPT_MAX_CHARS:
                try_short_seen = True
            else:
                shape_kind, budget = "other", 3_000

        if try_short_seen:
            short_seen = _find_seen_lines_from_store(store, body_lines, 1, strip_grep=is_search) if len(body_lines) >= 4 else []
            if len(short_seen) < 3 and not wrote_text:
                _commit_cmd_verbatim()
                return _maybe_cr()
            # Perform short_seen outside lock below
            send_lines, send_text, was_clipped = body_lines, body, False
            seen_prev = short_seen
            all_names = []
        else:
            send_lines, send_text, was_clipped = _clip_lines_to_chars(body_lines, _MAX_CMD_PAYLOAD_CHARS)
            eff_first = body_first_line if (step_out is not None and step_out.is_file()) else 1
            seen_prev = (
                []
                if (is_test or shape_kind in ("source_whole", "doc_whole"))
                else _find_seen_lines_from_store(store, send_lines, eff_first, strip_grep=is_search)
            )
            all_names = list(dict.fromkeys([*(store.get("names") or []), *ctx["names"]]))[-250:]

    if try_short_seen:
        s_res = shape_fn(
            {
                "text": send_text,
                "source": cmd[:200],
                "shape_kind": "short_seen",
                "is_read": False,
                "seen_lines": seen_prev,
                "wrote_text": wrote_text,
                "save_spill": False,
                "number_lines": False,
                "first_line": 1,
            }
        )
        if isinstance(s_res, dict) and s_res.get("shaped_text") and "seen" in (s_res.get("steps") or []):
            out_s = str(s_res["shaped_text"])
            if (len(send_text) - len(out_s)) >= _CMD_MIN_SAVED_CHARS:
                with _locked_store(conv_id) as store:
                    _record_state_in_place(
                        store, body_lines, [], 1, strip_grep=is_search,
                        collapsed_norms=s_res.get("collapsed_norms") if isinstance(s_res.get("collapsed_norms"), list) else [],
                    )
                return {"overwriteResult": f"{exit_prefix}{out_s}"}
        with _locked_store(conv_id) as store:
            if 5 <= len(body_lines) <= 400:
                _record_state_in_place(store, body_lines, list(range(1, len(body_lines) + 1)), 1, strip_grep=is_search, clear_shown_hidden=True, conv_names=ctx["names"])
        return _maybe_cr()

    created_local_spill: str | None = None
    has_step_out = step_out is not None and step_out.is_file()
    if was_clipped and spill_ref is None:
        created_local_spill = _write_local_spill(body, (_SHELL_PRELUDE_RE.sub("", cmd).strip() or cmd)[:120])
        spill_ref = created_local_spill

    def _cleanup_cmd_spill(extra: str | None = None) -> None:
        spill_root = _SPILL_DIR.resolve()
        for sp in (created_local_spill, extra):
            if not sp:
                continue
            try:
                p_sp = Path(sp).resolve()
                p_sp.relative_to(spill_root)
                p_sp.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass

    eff_first_line = body_first_line if has_step_out else 1
    clean_src = _SHELL_PRELUDE_RE.sub("", cmd).strip() or cmd
    try:
        res = shape_fn(
            {
                "text": send_text,
                "task": ctx["task"],
                "said": ctx["said"],
                "intent": ctx["intent"] or tool_summary or clean_src[:240],
                "query_names": ctx["query_names"],
                "conversation_names": all_names,
                "source": clean_src[:300],
                "shape_kind": shape_kind,
                "is_read": is_read_like,
                "wrote_text": wrote_text,
                "budget_chars": budget,
                "thinking": "low",
                "save_spill": (spill_ref is None),
                "number_lines": True,
                "first_line": eff_first_line,
                "seen_lines": seen_prev,
            }
        )
        if not isinstance(res, dict) or not res.get("shaped_text"):
            _cleanup_cmd_spill(res.get("spill_path") if isinstance(res, dict) else None)
            return _maybe_cr()

        steps = res.get("steps") if isinstance(res.get("steps"), list) else []
        shaped_body = str(res["shaped_text"])
        server_spill = str(res.get("spill_path") or "") if isinstance(res.get("spill_path"), str) else None
        final_spill = spill_ref or server_spill
        step_tag = "+".join(steps) if steps else "shaped"
        in_c = len(send_text)
        saved_est = max(0.0, 1.0 - (len(shaped_body) / max(in_c, 1)))
        clip_note = f" [clipped at line {eff_first_line + len(send_lines) - 1}]" if was_clipped else ""
        footer = (
            f"\n# [Fovea-{step_tag} run_command: kept {res.get('kept_lines')}/{len(body_lines)} lines{clip_note} "
            f"(-{saved_est * 100:.0f}%, {float(res.get('latency_ms') or 0):.0f}ms)"
            + (f" | full output: {final_spill} | read a specific `… [A-B]` range only if needed]" if final_spill else "]")
        )
        final_out = f"{exit_prefix}{shaped_body}{footer}"
        net_saved = in_c - (len(shaped_body) + len(footer))
        with _locked_store(conv_id) as store:
            if steps == ["none"] or net_saved < _CMD_MIN_SAVED_CHARS or (net_saved / max(in_c, 1)) < _CMD_MIN_SAVED_RATIO:
                _cleanup_cmd_spill(server_spill)
                if 5 <= len(body_lines) <= 400:
                    _record_state_in_place(store, body_lines, list(range(1, len(body_lines) + 1)), 1, strip_grep=is_search, clear_shown_hidden=True, conv_names=ctx["names"])
                return _maybe_cr()
            kept_nums = [int(x) for x in (res.get("kept_line_numbers") or [])]
            raw_folds = res.get("folded_spans") if isinstance(res.get("folded_spans"), list) else None
            # Translate step_out coordinates back to 1-based file coordinates when recording `whole_path`
            shift = (eff_first_line - 1) if whole_path else 0
            rec_kept = [x - shift for x in kept_nums if x > shift] if shift else kept_nums
            rec_first = 1 if shift else eff_first_line
            rec_folds = (
                [[max(1, int(sp[0]) - shift), max(1, int(sp[1]) - shift)] for sp in raw_folds if isinstance(sp, list) and len(sp) == 2 and int(sp[1]) > shift]
                if (raw_folds and shift)
                else raw_folds
            )
            _record_state_in_place(
                store, send_lines, rec_kept, rec_first,
                file_path=(str(whole_path) if whole_path else None),
                file_sig=whole_sig,
                strip_grep=is_search,
                folded_spans=rec_folds,
                hidden_norms=res.get("hidden_norms") if isinstance(res.get("hidden_norms"), list) else None,
                collapsed_norms=res.get("collapsed_norms") if isinstance(res.get("collapsed_norms"), list) else [],
                conv_names=ctx["names"],
            )
        return {"overwriteResult": final_out}
    except Exception as exc:
        _dbg(f"handle_run_command post-spill error: {exc}")
        _cleanup_cmd_spill()
        return _maybe_cr()


def _self_test() -> int:
    failures = 0
    calls: list[dict[str, Any]] = []

    def fake_shape(body: dict[str, Any]) -> dict[str, Any]:
        calls.append(body)
        lns = _split_lines_strict(body["text"])
        fl = int(body.get("first_line") or 1)
        sk = body.get("shape_kind") or "other"
        step = {"source_whole": "outline", "doc_whole": "docs", "test_run": "tests", "short_seen": "seen"}.get(sk, "window")
        out = f"{fl}|{lns[0]}\n… [{fl + 1}-{fl + len(lns) - 2}]\n{fl + len(lns) - 1}|{lns[-1]}"
        return {
            "shaped_text": out,
            "in_chars": len(body["text"]),
            "out_chars": len(out),
            "saved_ratio": round(1.0 - len(out) / max(len(body["text"]), 1), 4),
            "kept_lines": 2,
            "total_lines": len(lns),
            "kept_line_numbers": [fl, fl + len(lns) - 1],
            "folded_spans": [[fl + 1, fl + len(lns) - 2]] if sk == "source_whole" else [],
            "hidden_norms": [_norm_line(x) for x in lns[1:-1] if len(_norm_line(x)) >= _AGAIN_CHARS][:100],
            "collapsed_norms": [_norm_line(x) for x in lns[1:-1] if len(_norm_line(x)) >= _WITNESS_CHARS][:100],
            "steps": [step],
            "latency_ms": 1.0,
        }

    with tempfile.TemporaryDirectory(prefix="fovea_hook_test_") as td:
        cid = f"selftest-{os.getpid()}"
        try:
            big = Path(td) / "big.py"
            big.write_text("\n".join(f"def helper_{i}(): return 'payload_{i:04d}_abcdefghij'" for i in range(240)) + "\n")
            doc = Path(td) / "spec.md"
            doc.write_text("\n".join(f"## Section {i}\nDetailed architectural paragraph {i} padding padding padding." for i in range(90)) + "\n")

            # 1. source_whole sends query_names separately and records folded_spans
            r1 = handle_read_file({"conversationId": cid, "lastUserInput": "<ADDITIONAL_METADATA>ts=1</ADDITIONAL_METADATA>find helper_99"}, {"Path": str(big)}, shape_fn=fake_shape)
            if "overwriteResult" not in r1 or calls[-1]["shape_kind"] != "source_whole" or "helper_99" not in calls[-1]["query_names"] or "ts=1" in calls[-1]["intent"]:
                failures += 1; print("FAIL 1: source_whole + metadata strip + query_names")

            # 2. Fold recovery <=12K returns verbatim
            calls.clear()
            r2 = handle_read_file({"conversationId": cid}, {"Path": str(big), "StartLine": 50, "EndLine": 120}, shape_fn=fake_shape)
            if r2 != {} or calls:
                failures += 1; print("FAIL 2: fold recovery should be verbatim")

            # 3. Markdown doc >80L & >6K routes as doc_whole
            calls.clear()
            r3 = handle_read_file({"conversationId": cid, "lastUserInput": "check Section 40"}, {"Path": str(doc)}, shape_fn=fake_shape)
            if "overwriteResult" not in r3 or calls[-1]["shape_kind"] != "doc_whole":
                failures += 1; print("FAIL 3: doc_whole routing")

            # 4. `pytest | grep FAIL` stays test_run (NOT misclassified as search!)
            calls.clear()
            t_out = "\n".join(f"test_case_{i} PASSED padding padding padding" for i in range(180)) + "\nFAILED test_auth.py::test_token\n"
            r4 = handle_run_command({"conversationId": cid, "result": t_out}, {"CommandLine": "pytest tests/ | grep -E 'FAIL|PASSED'"}, shape_fn=fake_shape)
            if "overwriteResult" not in r4 or calls[-1]["shape_kind"] != "test_run":
                failures += 1; print("FAIL 4: pytest | grep must stay test_run", calls[-1].get("shape_kind") if calls else None)

            # 5. Diff <=12K stays verbatim
            calls.clear()
            diff_txt = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,40 +1,40 @@\n" + "\n".join(f"+x_{i} = 'payload_{i:04d}'" for i in range(100))
            r5 = handle_run_command({"conversationId": cid, "result": diff_txt}, {"CommandLine": "git diff"}, shape_fn=fake_shape)
            if r5 != {} or calls:
                failures += 1; print("FAIL 5: diff <=12K must stay verbatim")

            # 6. Pure search command >2.6K routes as search
            calls.clear()
            rg_out = "\n".join(f"src/mod_{i}.py:{i}: match_line_content_padding_{i:04d}" for i in range(120))
            r6 = handle_run_command({"conversationId": cid, "result": rg_out}, {"CommandLine": "rg match_line src/"}, shape_fn=fake_shape)
            if "overwriteResult" not in r6 or calls[-1]["shape_kind"] != "search":
                failures += 1; print("FAIL 6: pure rg must route as search")
        finally:
            for suf in (".json", ".lock"):
                sf = _seen_file(cid).with_suffix(suf)
                if sf.exists():
                    sf.unlink()

    print(f"{6 - failures}/6 fovea-shaper self-tests passed")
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
    except Exception as exc:
        _dbg(f"unhandled hook error ({name}): {exc}")
        out = {}

    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
