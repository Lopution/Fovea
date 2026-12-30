"""oh-my-pi (`omp`) grade shaping engine backed by Fovea-3B calibrated probabilities.

Provides shared, language-agnostic shaping stages used by `POST /v1/shape` for BOTH Pi 1.10
and Antigravity hooks (zero duplicated shaping logic across adapters):
  1. `collapse_carriage_returns` — collapses `\\r` terminal progress bars while preserving
     any embedded failure banners (`[E]`, `FAIL`, `ERROR`, `Exception`).
  2. `shape_test_run` — deterministic CPU-only test/lint shaper (0 ms GPU) keeping all
     failure blocks, assertions, diffs, stack frames, summaries, and tail lines.
  3. `outline_source` — indentation-based declaration skeleton for whole source files
     (Dart/Rust/Python/TS/JS/Go/Java/Kotlin/C/C++/Swift/etc.), opening conversation-named
     bodies + Fovea top peaks & high-scoring blocks, emitting `… [lines A-B]` markers and
     exact 1-based `folded_spans` for adapter fold-recovery tracking.
  4. `fold_markdown_doc` — keeps every `#..######` heading (outside fenced blocks) and folds
     low-scoring section bodies to `… [lines A-B]` with exact `folded_spans`.
  5. `shape_window_calibrated` — calibrated Fovea probability windowing with `omp` safety
     invariants: `intentLines` rare-word (+30) boost, `uniformShape` repetitive-log summary,
     `seenKeeps` (command output's last line never `↺`-collapsed), `diffHeaders`,
     `keepHeadings`, `keepCommitHeaders` + `commitNote`, `fillSmallGaps`, `cap_line` (400->280),
     and exact `hidden_norms` (>=24 chars) / `collapsed_norms` (>=12 chars) for adapter
     re-ask & immediate-retry detection.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# ── Constants (aligned with oh-my-pi/packages/coding-agent/src/spotlight/shape/) ─────────────

FRAME_MARKER_CHARS = 40
MAX_LINE_CHARS = 400
LINE_KEEP_CHARS = 280
LINE_MARKER_CHARS = 36

WITNESS_CHARS = 12
AGAIN_CHARS = 24
SEEN_RUN = 4
SHORT_SEEN_RUN = 3
SEEN_MARGIN = 80
INTENT_LINES = 6

DUMP_PASS_LINES = 40
DUMP_PASS_CHARS = 6_000
DUMP_SOURCE_JSON_CHARS = 30_000

OUTLINE_MIN_LINES = 180
OUTLINE_TARGET_SHARE = 0.20
OUTLINE_KEEP_SHARE = 0.22
OUTLINE_MIN_FOLD = 6
OUTLINE_KEEP_CUT = 0.50
OUTLINE_HOT_REACH = 10
OUTLINE_OPEN_ALWAYS = 200
OUTLINE_MIN_HIDDEN = 0.20
OUTLINE_WHOLE_MAX = 9_000

DOC_MIN_LINES = 80
DOC_MIN_BODY = 4
DOC_KEEP_CUT = 0.50

TEST_MIN_LINES = 40
TEST_MIN_HIDDEN = 0.30
TEST_BEFORE = 2
TEST_AFTER = 6
TEST_TAIL = 8

UNIFORM_LINES = 50
UNIFORM_SHARE = 0.95
UNIFORM_SHAPES = 3
UNIFORM_SHAPE_SHARE = 0.05

EXEMPT_DIFF_MAX = 12_000

# ── Regexes ──────────────────────────────────────────────────────────────────────────────────

SOURCE_EXT_RE = re.compile(
    r"\.(?:dart|pyi?|js|jsx|ts|tsx|mts|cts|mjs|cjs|rs|go|java|kts?|c|cc|cpp|h|hpp|"
    r"cu|cuh|m|mm|cs|rb|php|scala|swift|lua|luau|vue|svelte|qml|css|sh|bash|zsh|fish|cmake|zig)$",
    re.IGNORECASE,
)
DOC_EXT_RE = re.compile(r"\.(?:md|mdx|rst)$", re.IGNORECASE)

MARKER_RE = re.compile(
    r"^\s*(?:↺ (?::|\[\d)|\.\.\.|… \[|…\[|\[(?:display only|exit code|outline|cut|uniform)|\(\d+ rows\))"
)
BARE_DELIM_RE = re.compile(r"^\s*[{}()\[\];,.*|:=+\-`\"'\\/#\s]*$")
LINE_PREFIX_RE = re.compile(r"^(?:(?:[\w./-]+:)?\s*\d+[\t:|]\s?|[\w./-]*[./][\w./-]+-\d+-\s?)")

STOP_WORDS = frozenset(
    (
        "find check read inspect whether where what which with from that this into have does "
        "show lines line file files code output the and for are see used uses use need needs "
        "most least recent latest first last many much each every about some other only when "
        "been will would could should there their them they than then also just like more less "
        "decide decides contain contains name names cover covers mention mentions touch touches "
        "happen happens cause causes make makes work works mean means added adding exact exactly "
        "introduced introduce count counts number"
    ).split()
)

LANG_KEYWORDS = frozenset(
    (
        "const final class async await return import export static override void bool true false "
        "null this super switch while catch throw finally function interface typedef struct trait "
        "public private protected abstract extends implements package module default continue "
        "break yield typeof instanceof undefined none self elif except raise lambda pass with "
        "from assert global nonlocal match where mixin extension enum impl func def let var type"
    ).split()
)

BLOCK_NAME_RE = re.compile(
    r"(?:async\s+def|def|class|mixin|extension|function\*?|fn|func|interface|struct|trait|impl|enum|type|typedef|const|let|var)\s+([A-Za-z_$][\w$]*)"
    r"|(?:get|set)\s+([A-Za-z_$][\w$]*)\s*(?:\(|\{|=>)"
    r"|([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\("
    r"|([A-Za-z_$][\w$]*)\s*[:=]\s*(?:async\s*)?(?:\(|function)"
)
CONTAINER_DECL_RE = re.compile(
    r"^\s*(?:(?:abstract|base|final|sealed|open|data|inner|pub(?:\([^)]*\))?|export|default|public|private|protected)\s+)*"
    r"(?:class|mixin|extension|struct|trait|impl|interface|module|namespace)\b"
)
DECL_KEYWORD_RE = re.compile(
    r"\b(?:def|fn|func|function|class|mixin|extension|struct|interface|trait|impl|enum)\b|=>"
)
CONTROL_FLOW_HEAD_RE = re.compile(
    r"^(?:\}\s*)?(?:if|for|while|switch|catch|with|match|else|elif|except|return|throw|raise|"
    r"yield|case|default|let|const|var|final|assert|await|new|super|this)\b"
)
MULTI_SIG_CLOSE_RE = re.compile(r"^\s*(?:[)\]]|\{\s*$)")

TEST_SOURCE_RE = re.compile(
    r"(?:^|[;&|\n]\s*)(?:[A-Za-z_]\w*=\S+\s+|systemd-run\s+(?:--\S+(?:=\S+)?|\s*-p\s+\S+)+\s+|"
    r"(?:bash|sh)\s+(?:-[A-Za-z]+\s+)?|npx\s+|bunx\s+|uv\s+run\s+|poetry\s+run\s+|python3?\s+-m\s+)*"
    r"(?:(?:\S*/)?(?:flutter\s+(?:test|analyze)|dart\s+(?:test|analyze)|"
    r"(?:\S*/)?(?:bench_verify|verify|run_tests)\.sh|pytest|py\.test|vitest|jest|mocha|tox|nox|"
    r"eslint|ruff|mypy|tsc|biome|playwright\s+test|cargo\s+(?:test|clippy|check)|go\s+test|"
    r"golangci-lint|(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:test|lint|typecheck)|"
    r"make\s+(?:test|lint|check)|gradle\w*\s+.*test))\b",
    re.IGNORECASE,
)

TEST_FAIL_LINE_RE = re.compile(
    r"\b(?:FAIL(?:ED|URE|S)?|ERRORS?|Error|Errno|Exception|Traceback|AssertionError|"
    r"assert(?:ion)?|Expected|Actual|Which|Received|expected|received|panicked|Timeout|timed out)\b"
    r"|\[E\]|[×✗✕●]|^E\s|^>\s|^\s+at\s|^\s*(?:error|warning)\s+[•·-]"
    r"|\berror\[E\d+\]|\berror\s+TS\d+:"
    r"|\.(?:dart|py|ts|tsx|js|jsx|rs|go|java|kt|c|cc|cpp):\d+"
    r"|package:\S+\.dart\s+\d+:\d+|The following .* was thrown|Test failed\."
)
TEST_SUMMARY_LINE_RE = re.compile(
    r"\b(?:All tests passed|Some tests failed|Failing tests:|test result:|No issues found)\b"
    r"|\b\d+\s+(?:passed|failed|skipped|errors?|xfailed|warnings?|tests?|issues?)\b"
    r"|^\s*\d+\s+(?:pass|fail|skip|todo)$|Test Files|^\s*Tests\s+\d|Duration"
    r"|^=+.*=+$|exit code|^Command exited with code|^=== (?:RUN|FAIL|PASS)|^--- (?:FAIL|PASS):"
    r"|^\[(?:PASS|FAIL|OK|ERR)\]|^(?:PASS|FAIL)\b|^ok\s+\S+",
    re.IGNORECASE,
)
TEST_KEEP_LINE_RE = re.compile(r"^(?:diff --git|@@|\+\+\+|---)|:\d+:\d+:|^\[exit code|^Command exited with code")
TEST_PASS_NOISE_RE = re.compile(r"^\s*[✓√✔]|\bPASS(?:ED)?\b|Warning\b")
TEST_FAIL_SECTION_START_RE = re.compile(r"^=+ (?:FAILURES|ERRORS) =+$|⎯+ Failed Tests|^\s*FAIL\s")
TEST_FAIL_SECTION_END_RE = re.compile(
    r"^=+ (?:short test summary|warnings summary|\d+ (?:passed|failed))|^\s*Test Files\s|^\s*Tests\s+\d"
)

CR_IMPORTANT_FRAME_RE = re.compile(
    r"\[E\]|\b(?:FAIL(?:ED|URE)?|ERROR|Exception|AssertionError|panicked|Some tests failed)\b"
)

MD_HEADING_RE = re.compile(r"^(#{1,6})\s+\S")
TABLE_RULE_RE = re.compile(r"^\|(?:\s*:?---+:?\s*\|)+$")
LABEL_RE = re.compile(r"^={2,}>? ?[^\s=>]")
BARE_BRACE_RE = re.compile(r"^\s*(?:\d+(?:#\w+)?[|:])?\s*[{}()\[\];,]+\s*$")
DIVIDER_LINE_RE = re.compile(r"^\s*(?:[-=_*#~`+|:]{3,}|[{}()\[\];,.\s]*)$")
NP_SCALAR_RE = re.compile(r"np\.(?:float|int|uint)\d*\(([-+\d.eE]+|nan|inf)\)")
GREP_MATCH_LINE_RE = re.compile(r"^\s*\d+[:\-]")
GREP_HEADER_PATH_RE = re.compile(r"^(?!/\s)(?!\d+[:\-])(?:[\w./@~\\-]+/[\w./@~\\-]+|[\w.-]+\.[A-Za-z0-9]{1,8})$")
COMMIT_RE = re.compile(r"^commit [0-9a-f]{7,40}\b")
STAT_TOTAL_RE = re.compile(r"^\s*\d+ files? changed,")


# ── Output Dataclass ─────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SourcePeak:
    line: int
    head: int
    head_end: int
    score: float


@dataclass(frozen=True)
class OmpShapeOutput:
    shaped_text: str
    in_chars: int
    out_chars: int
    kept_lines: int
    total_lines: int
    kept_line_numbers: tuple[int, ...] = ()
    folded_spans: tuple[tuple[int, int], ...] = ()
    hidden_norms: tuple[str, ...] = ()
    collapsed_norms: tuple[str, ...] = ()
    steps: tuple[str, ...] = ("none",)
    spill_path: str | None = None
    used_model: bool = False
    line_spans: tuple[tuple[int, int], ...] = ()
    raw_view_lines: tuple[str, ...] = ()
    named_line_numbers: tuple[int, ...] = ()
    source_peaks: tuple[SourcePeak, ...] = ()


# ── Shared Helpers ───────────────────────────────────────────────────────────────────────────

_WORD_RE = re.compile(r"[a-z_][a-z0-9_]{3,}")
_COMPOUND_SPAN_RE = re.compile(r"[a-z0-9_.:/-]{4,}")
_COMPOUND_SEP_RE = re.compile(r"[:./-]")
_IDENT_RE = re.compile(r"[A-Za-z_$][\w$]{3,}")


def norm_line(line: str) -> str:
    """Normalize a line for seen/re-ask comparison (strip line-number/grep prefixes & collapse spaces)."""
    st = line.strip()
    if len(st) > 256:
        # Guard prefix regex against quadratic backtracking on giant minified/base64 lines
        st = LINE_PREFIX_RE.sub("", st[:200]) + st[200:]
    else:
        st = LINE_PREFIX_RE.sub("", st)
    return re.sub(r"\s+", " ", st).strip()


def extract_words(text: str) -> set[str]:
    """Lowercase content words (>=4 chars, non-stop) + compound tokens (gen:rpc, foo.dart, shard-3).

    Strictly O(L) linear time with zero nested-quantifier backtracking even on 1MB minified blobs.
    """
    out: set[str] = set()
    low = text.lower()
    for w in _WORD_RE.findall(low):
        if len(w) <= 128 and w not in STOP_WORDS:
            out.add(w)
    for span in _COMPOUND_SPAN_RE.findall(low):
        if len(span) > 128 or not _COMPOUND_SEP_RE.search(span):
            continue
        tok = span.strip(":./-")
        if len(tok) >= 4 and _COMPOUND_SEP_RE.search(tok):
            out.add(tok)
    return out


def extract_identifiers(text: str) -> set[str]:
    """Exact-case identifiers (>=4 chars) for conversation-named body opening."""
    out: set[str] = set()
    for ident in _IDENT_RE.findall(text):
        if len(ident) <= 128:
            low = ident.lower()
            if low not in STOP_WORDS and low not in LANG_KEYWORDS:
                out.add(ident)
    return out


def indent_width(line: str) -> int:
    n = 0
    for ch in line:
        if ch == " ":
            n += 1
        elif ch == "\t":
            n += 4
        else:
            break
    return n


def indent_of_first(lines: Sequence[str], lo: int, hi: int) -> str:
    for i in range(max(0, lo), min(len(lines), hi)):
        if lines[i].strip():
            m = re.match(r"^\s*", lines[i])
            return m.group(0) if m else ""
    return ""


def collapse_carriage_returns(text: str) -> tuple[str, int]:
    """Collapse `\\r` progress lines to their final frame while preserving any failure frames."""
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
            if CR_IMPORTANT_FRAME_RE.search(fr) and fr != final:
                out.append(fr)
        out.append(final)
    collapsed = "\n".join(out)
    return collapsed, max(0, len(text) - len(collapsed))


def is_diff(lines: Sequence[str]) -> bool:
    has_hunk = any(ln.startswith("@@ -") for ln in lines)
    if not has_hunk:
        return False
    return any(ln.startswith(("diff --git ", "+++ ", "--- a/")) for ln in lines)


def is_grid(lines: Sequence[str]) -> bool:
    """True for ASCII grids/matrices/diagrams where subsetting lines destroys meaning."""
    rows = [ln for ln in lines if ln.strip()]
    if len(rows) < 10:
        return False
    counts: dict[int, int] = {}
    for ln in rows:
        l = len(ln)
        counts[l] = counts.get(l, 0) + 1
    mode = 0
    best = 0
    for l, cnt in counts.items():
        near = cnt + counts.get(l - 1, 0) + counts.get(l + 1, 0)
        if near > best:
            best = near
            mode = l
    if best < len(rows) * 0.6 or mode < 8:
        return False
    chars: set[str] = set()
    for ln in rows:
        if abs(len(ln) - mode) <= 1:
            for ch in ln:
                if ch != " ":
                    chars.add(ch)
                    if len(chars) > 16:
                        return False
    return len(chars) <= 16


def is_test_source(source: str) -> bool:
    return bool(TEST_SOURCE_RE.search(source or ""))


def line_shape(line: str) -> str:
    return re.sub(r"\d+", "N", line)


def cap_line(
    line: str,
    line_no: int,
    *,
    is_git_header: bool = False,
    neighbor_line: str | None = None,
) -> str:
    """Cap line >400 chars to 280 chars; for Git headers keep filename & rename diff directory (omp shape.ts:164-193)."""
    if len(line) <= MAX_LINE_CHARS:
        return line
    gap = len(line) - LINE_KEEP_CHARS

    def _mk(n: int) -> str:
        return f" …[+{n:,} chars: line {line_no}]" if n > 0 else ""

    if not is_git_header:
        return line[:LINE_KEEP_CHARS] + _mk(gap)

    tail = max(len(line) - 256, line.rfind("/"))
    head = max(0, tail - gap)
    mv = re.match(r"^(?:\d+\|)?(?:rename|copy) (from|to) ", line)
    if mv and neighbor_line:
        last = len(line) - 1
        while last >= head:
            other_idx = last - len(line) + len(neighbor_line)
            if other_idx < 0 or line[last] != neighbor_line[other_idx]:
                break
            last -= 1
        prefix = len(mv.group(0)) - 1
        room = head - prefix - LINE_MARKER_CHARS
        if head <= last < tail and room > 0:
            slash_before = line.rfind("/", 0, last + 1)
            start = min(max(slash_before, last - room + 1), tail - room)
            start = max(prefix, start)
            end = start + room
            return line[:prefix] + _mk(start - prefix) + line[start:end] + _mk(tail - end) + line[tail:]
    if head > 0 and tail > head:
        return line[:head] + _mk(gap) + line[tail:]
    return line[:LINE_KEEP_CHARS] + _mk(gap)


def _write_spill(raw_text: str, spill_dir: Path | None, source_label: str) -> str | None:
    if spill_dir is None:
        return None
    spill_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(f"{time.time_ns()}:{source_label}:{len(raw_text)}".encode("utf-8")).hexdigest()[:10]
    target = spill_dir / f"spotlight-{digest}.log"
    target.write_text(raw_text, encoding="utf-8")
    return str(target)


def _collect_hidden_norms(lines: Sequence[str], indices: Sequence[int], *, cap: int = 500) -> tuple[tuple[str, ...], tuple[str, ...]]:
    hid: list[str] = []
    hid_seen: set[str] = set()
    col: list[str] = []
    col_seen: set[str] = set()
    for idx in indices:
        ln = lines[idx]
        if MARKER_RE.match(ln):
            continue
        k = norm_line(ln)
        if len(k) >= WITNESS_CHARS and k not in col_seen and len(col) < cap:
            col_seen.add(k)
            col.append(k)
        if len(k) >= AGAIN_CHARS and k not in hid_seen and len(hid) < cap:
            hid_seen.add(k)
            hid.append(k)
    return tuple(hid), tuple(col)


def _span_shares(probs: np.ndarray, spans: Sequence[tuple[int, int]]) -> list[float]:
    bests: list[float] = []
    n = len(probs)
    for lo, hi in spans:
        lo_c = max(0, lo)
        hi_c = min(n - 1, hi)
        if hi_c < lo_c:
            bests.append(0.0)
        else:
            bests.append(float(np.max(probs[lo_c : hi_c + 1])))
    if not bests:
        return []
    top = max(bests)
    if top <= 0.0:
        return [0.0 for _ in bests]
    # Floor-adjusted share handles BOTH sharp confident hits (top ~ 0.9, floor ~ 0.03)
    # and flat low-confidence exploratory reads (top ~ 0.04, floor ~ 0.02) without collapsing to all-1.0!
    sorted_b = sorted(bests)
    floor = sorted_b[len(sorted_b) // 5] if len(sorted_b) >= 4 else min(bests)
    spread = top - floor
    if spread <= 1e-6:
        return [1.0 if b >= top - 1e-9 else 0.0 for b in bests]
    return [max(0.0, (b - floor) / spread) for b in bests]


# ── Step 0: Lossless Data Dump Compaction (omp dumps.ts + compact.ts via stdlib) ────────────

def _is_scalar(v: Any) -> bool:
    return v is None or isinstance(v, (bool, int, float, str))


def _csv_cell(v: Any) -> str:
    if not isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if v == "" or re.search(r"[|\n\r\t]|^\s|\s$", v) or re.match(r"^(?:null|true|false|-?\d[\d.eE+-]*)$", v):
        return json.dumps(v, ensure_ascii=False)
    return v


def _inline_str(v: str) -> str:
    return re.sub(r"\s*\n\s*", " ", v) if "\n" in v else v


def _render_compact_json(v: Any, indent: str = "") -> list[str]:
    if _is_scalar(v):
        return [f"{indent}{_inline_str(v) if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}"]
    if isinstance(v, list):
        if not v:
            return [f"{indent}[]"]
        if all(_is_scalar(x) for x in v):
            s = json.dumps(v, ensure_ascii=False)
            if len(s) <= 120:
                return [f"{indent}{s}"]
        if len(v) >= 2 and all(isinstance(x, dict) for x in v):
            keys: list[str] = []
            seen_k: set[str] = set()
            for obj in v:
                for k in obj.keys():
                    if k not in seen_k:
                        seen_k.add(k)
                        keys.append(str(k))
            if keys and all(all(_is_scalar(obj.get(k)) for k in obj.keys()) for obj in v):
                rows = [f"{indent}({len(v)} rows) {'|'.join(keys)}"]
                for obj in v:
                    rows.append(f"{indent}{'|'.join(_csv_cell(obj.get(k)) for k in keys)}")
                return rows
        out: list[str] = []
        for idx, item in enumerate(v):
            if _is_scalar(item):
                out.append(f"{indent}- {_inline_str(item) if isinstance(item, str) else json.dumps(item, ensure_ascii=False)}")
            else:
                out.append(f"{indent}[{idx}]:")
                out.extend(_render_compact_json(item, indent + "  "))
        return out
    if isinstance(v, dict):
        if not v:
            return [f"{indent}{{}}"]
        out = []
        for k, x in v.items():
            if _is_scalar(x):
                out.append(f"{indent}{k}: {_inline_str(x) if isinstance(x, str) else json.dumps(x, ensure_ascii=False)}")
            elif isinstance(x, list) and all(_is_scalar(el) for el in x) and len(json.dumps(x, ensure_ascii=False)) <= 100:
                out.append(f"{indent}{k}: {json.dumps(x, ensure_ascii=False)}")
            else:
                out.append(f"{indent}{k}:")
                out.extend(_render_compact_json(x, indent + "  "))
        return out
    return [f"{indent}{v}"]


def _compact_csv_lines(lines: list[str]) -> list[str] | None:
    """Strip unnecessary CSV quotes in >=8-row contiguous CSV/TSV blocks (omp compact.ts)."""
    for delim in ("\t", ","):
        if sum(1 for ln in lines[:40] if delim in ln and '"' in ln) < 8:
            continue
        out = list(lines)
        changed = False
        for i, ln in enumerate(lines):
            if delim not in ln or '"' not in ln:
                continue
            try:
                parsed = next(csv.reader(io.StringIO(ln), delimiter=delim))
            except Exception:
                continue
            if len(parsed) < 2:
                continue
            if all(delim not in f and "\n" not in f and '"' not in f for f in parsed):
                joined = delim.join(parsed)
                if len(joined) < len(ln):
                    out[i] = joined
                    changed = True
        if changed:
            return out
    return None


def _try_parse_struct(src: str, *, allow_python: bool) -> Any:
    try:
        v = json.loads(src)
        return v if isinstance(v, (dict, list)) else None
    except Exception:
        pass
    if not allow_python:
        return None
    if len(src) > 120_000:
        return None
    try:
        v = ast.literal_eval(src)
        if isinstance(v, tuple):
            v = list(v)
        return v if isinstance(v, (dict, list)) else None
    except Exception:
        return None


def _find_balanced_end(text: str, start: int) -> int:
    """Find matching closing `}`/`]` for `text[start]` respecting string quotes and escapes."""
    n = len(text)
    depth = 0
    in_str: str | None = None
    i = start
    while i < n:
        ch = text[i]
        if in_str is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ('"', "'"):
                in_str = ch
            elif ch in ("{", "["):
                depth += 1
            elif ch in ("}", "]"):
                depth -= 1
                if depth == 0:
                    return i + 1
                if depth < 0:
                    return -1
        i += 1
    return -1


def _salvage_truncated_json(text: str) -> str:
    """Close an indented pretty-JSON block truncated mid-output so its prefix can still compact (omp compact.ts:274)."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        out.append(ln)
        if not (ln and not ln[0].isspace() and ln.rstrip().endswith(("{", "[")) and i + 1 < n and lines[i + 1][:1].isspace()):
            i += 1
            continue
        j = i + 1
        while j < n and (not lines[j].strip() or lines[j][0].isspace()):
            j += 1
        if j < n and lines[j].strip() in ("}", "]"):
            i += 1
            continue
        # Only salvage if we reached EOF or a non-indented non-closing line with >=8 indented body lines
        if j - i >= 8:
            block = "\n".join(lines[i:j]).rstrip().rstrip(",")
            stack: list[str] = []
            in_q = False
            esc = False
            for ch in block:
                if in_q:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_q = False
                else:
                    if ch == '"':
                        in_q = True
                    elif ch == "{":
                        stack.append("}")
                    elif ch == "[":
                        stack.append("]")
                    elif ch in ("}", "]") and stack and stack[-1] == ch:
                        stack.pop()
            if stack:
                # Trim incomplete last key/value line and close open brackets cleanly
                trimmed = lines[i : j - 1]
                while trimmed and trimmed[-1].rstrip().endswith((":", ",")):
                    last_t = trimmed[-1].rstrip()
                    if last_t.endswith(","):
                        trimmed[-1] = last_t[:-1]
                        break
                    trimmed.pop()
                cand = "\n".join(trimmed)
                st2: list[str] = []
                in_q2 = False
                esc2 = False
                for ch in cand:
                    if in_q2:
                        if esc2:
                            esc2 = False
                        elif ch == "\\":
                            esc2 = True
                        elif ch == '"':
                            in_q2 = False
                    else:
                        if ch == '"':
                            in_q2 = True
                        elif ch == "{":
                            st2.append("}")
                        elif ch == "[":
                            st2.append("]")
                        elif ch in ("}", "]") and st2 and st2[-1] == ch:
                            st2.pop()
                if st2 and not in_q2:
                    closed = cand.rstrip().rstrip(",") + "".join(reversed(st2))
                    if _try_parse_struct(closed, allow_python=False) is not None:
                        out.pop()
                        out.extend(closed.split("\n"))
                        i = j
                        continue
        i += 1
    return "\n".join(out)


def _densify_embedded(text: str, *, strict: bool) -> tuple[str, int]:
    """Compact whole-document AND embedded multi-line/inline JSON or Python repr blocks (omp compact.ts:199-273)."""
    lines = text.split("\n")
    starts: list[int] = []
    off = 0
    for ln in lines:
        starts.append(off)
        off += len(ln) + 1
    out: list[str] = []
    blocks = 0
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        m_open = re.search(r"[\[{]", ln)
        if m_open:
            pos = starts[i] + m_open.start()
            end = _find_balanced_end(text, pos)
            if end > pos and (end - pos) >= 240:
                src = text[pos:end]
                val = _try_parse_struct(src, allow_python=(not strict))
                if val is not None:
                    rendered = _render_compact_json(val)
                    joined = "\n".join(rendered)
                    if len(joined) <= int(len(src) * 0.85) and (len(src) - len(joined)) >= 120:
                        prefix = ln[: m_open.start()].rstrip()
                        if prefix:
                            out.append(prefix)
                        out.extend(rendered)
                        blocks += 1
                        # Advance `i` past `end`
                        while i < n and starts[i] + len(lines[i]) < end:
                            i += 1
                        tail = text[end : starts[i] + len(lines[i])] if i < n else ""
                        if tail.strip():
                            out.append(tail.strip())
                        i += 1
                        continue
        out.append(ln)
        i += 1
    return ("\n".join(out), blocks)


def _longest_run(lines: Sequence[str], ok_fn, min_run: int) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    start = -1
    for i in range(len(lines) + 1):
        if i < len(lines) and ok_fn(lines[i]):
            if start < 0:
                start = i
        elif start >= 0:
            if (i - start) >= min_run and (best is None or (i - start) > (best[1] - best[0])):
                best = (start, i)
            start = -1
    return best


def _compact_aligned_columns(lines: list[str]) -> list[str] | None:
    """Compact fixed-width space-aligned tables (`ps aux`, `df -h`, `ls -la`, `docker ps`) to `|` cells (omp compact.ts:357)."""
    run = _longest_run(lines, lambda l: bool(l.strip()) and len(re.findall(r" {2,}", l.strip())) >= 2, 8)
    if run is None:
        return None
    s, e = run
    block = lines[s:e]
    width = max(len(l.rstrip()) for l in block)
    if width < 20 or width > 400:
        return None
    # Columns that are space across every row in the block
    blank = [all(c >= len(l) or l[c] == " " for l in block) for c in range(width)]
    seps: list[tuple[int, int]] = []
    c = 0
    while c < width:
        if not blank[c]:
            c += 1
            continue
        c0 = c
        while c < width and blank[c]:
            c += 1
        if c0 > 0 and c < width and (c - c0) >= 2:
            seps.append((c0, c))
    if len(seps) < 2:
        # Fallback: replace >=2 spaces inside block only if saves >=15%
        comp = [re.sub(r" {2,}", "|", l.strip()) for l in block]
    else:
        cuts = [0] + [b for _, b in seps] + [width]
        comp = []
        for l in block:
            padded = l.ljust(width)
            cells = [padded[cuts[k] : cuts[k + 1]].strip() for k in range(len(cuts) - 1)]
            comp.append("|".join(cells))
    orig_len = sum(len(l) for l in block)
    comp_len = sum(len(l) for l in comp)
    if orig_len - comp_len < 250 or comp_len > int(orig_len * 0.88):
        return None
    out = list(lines)
    out[s:e] = comp
    return out


def _compact_numarray(lines: list[str]) -> list[str] | None:
    """Compact >=5-row NumPy/tensor numeric matrix bodies (omp compact.ts:457)."""
    num_re = re.compile(r"^[\s\[\]\d.+\-eE,]+$")
    run = _longest_run(lines, lambda l: bool(l.strip()) and bool(re.search(r"\d", l)) and bool(num_re.match(l)), 5)
    if run is None:
        return None
    s, e = run
    block = lines[s:e]
    comp = [re.sub(r" {2,}", " ", l.strip()) for l in block]
    if sum(len(l) for l in block) - sum(len(l) for l in comp) < 150:
        return None
    out = list(lines)
    out[s:e] = comp
    return out


def compact_data_dump(
    raw_text: str,
    *,
    is_source: bool = False,
    verbatim_ref: str | None = None,
) -> tuple[str, str] | None:
    """Losslessly compact large JSON/Python-repr/CSV/aligned-table/numarray dumps (omp dumps.ts + compact.ts).

    Returns `(compacted_text, step_tag)` or `None` when not a compressible data dump.
    """
    raw = raw_text.rstrip("\n")
    lines = raw.split("\n")
    if len(lines) <= DUMP_PASS_LINES and len(raw) <= DUMP_PASS_CHARS:
        return None
    # 1. Strict JSON pass (for source files, only triggers past 30K compacted JSON per omp dumps.ts:14)
    if is_source:
        dense_text, blocks = _densify_embedded(raw, strict=True)
        if blocks > 0 and len(dense_text) > DUMP_SOURCE_JSON_CHARS and len(raw) - len(dense_text) >= 400:
            hdr = f"[display only: compacted JSON; verbatim: {verbatim_ref}]" if verbatim_ref else "[display only: compacted JSON]"
            return f"{hdr}\n{dense_text}", "dump"
        return None

    # 2. Non-source lossless pipeline: salvage truncated JSON -> densify JSON & Python repr -> np.scalar -> CSV -> aligned table -> numarray
    salvaged = _salvage_truncated_json(raw)
    dense_text, blocks = _densify_embedded(salvaged, strict=False)
    candidate = NP_SCALAR_RE.sub(r"\1", dense_text)
    u_lines = candidate.split("\n")
    csv_comp = _compact_csv_lines(u_lines)
    if csv_comp is not None:
        u_lines = csv_comp
    else:
        aligned_comp = _compact_aligned_columns(u_lines)
        if aligned_comp is not None:
            u_lines = aligned_comp
    num_comp = _compact_numarray(u_lines)
    if num_comp is not None:
        u_lines = num_comp
    final_cand = "\n".join(u_lines)
    if final_cand != raw and (len(raw) - len(final_cand)) >= 400:
        label = "compacted JSON" if (blocks > 0 and final_cand == dense_text) else "compacted/trimmed"
        hdr = f"[display only: {label}; verbatim: {verbatim_ref}]" if verbatim_ref else f"[display only: {label}]"
        return f"{hdr}\n{final_cand}", "dump"
    return None


# ── Step 0a: Same-Call `CallCuts.wrote` Echo Dedup (omp state.ts:174-212) ────────────────────

def find_wrote_seen_lines(
    lines: Sequence[str],
    wrote_text: str,
    *,
    first_line: int = 1,
    min_run: int = SEEN_RUN,
) -> set[int]:
    """Return 1-based line numbers in `lines` matching contiguous runs (>=min_run) of text this call itself wrote."""
    if not wrote_text or len(lines) < min_run:
        return set()
    w_raw = wrote_text.replace("\\n", "\n")
    w_lines_raw = [
        ln[1:] if (ln.startswith("+") and not ln.startswith("+++")) else ln
        for ln in w_raw.split("\n")
    ]
    seen_l: set[str] = set()
    seen_p: set[str] = set()
    prev: str | None = None
    for ln in w_lines_raw:
        k = norm_line(ln)
        if len(k) >= WITNESS_CHARS:
            seen_l.add(k)
        if prev is not None:
            seen_p.add(f"{prev}\n{k}")
        prev = k
    if not seen_l:
        return set()
    keys = [norm_line(ln) for ln in lines]
    matched: set[int] = set()
    i = 0
    n = len(lines)
    while i < n:
        if MARKER_RE.match(lines[i]) or keys[i] not in seen_l:
            i += 1
            continue
        last = i
        cnt = 1
        j = i + 1
        while j < n and not MARKER_RE.match(lines[j]):
            if f"{keys[j - 1]}\n{keys[j]}" not in seen_p:
                break
            if keys[j] in seen_l:
                cnt += 1
                last = j
            j += 1
        if cnt >= min_run:
            for k_idx in range(i, last + 1):
                matched.add(first_line + k_idx)
        i = last + 1
    return matched


# ── Step 0b: Short-Result Seen-Only Collapse (omp shape.ts:584, 0 ms GPU) ───────────────────

def _bridge_seen_runs(lines: Sequence[str], seen_skip: list[bool], seen_keep: Sequence[bool]) -> None:
    """Bridge isolated blank/brace lines between adjacent `↺` runs (omp window.ts:46-52)."""
    n = len(lines)
    for i in range(1, n - 1):
        if seen_skip[i] or seen_keep[i] or MARKER_RE.match(lines[i]):
            continue
        if seen_skip[i - 1] and seen_skip[i + 1]:
            k = norm_line(lines[i])
            if BARE_BRACE_RE.match(lines[i]) or (len(k) < WITNESS_CHARS and (not k or k.endswith("{"))):
                seen_skip[i] = True


def shape_seen_only(
    lines: Sequence[str],
    seen_lines: set[int],
    *,
    is_read: bool = False,
    first_line: int = 1,
    number_lines: bool = False,
    min_run: int = SHORT_SEEN_RUN,
) -> OmpShapeOutput | None:
    """Collapse paying already-seen runs on short non-read outputs with zero GPU latency."""
    n = len(lines)
    if n == 0 or not seen_lines:
        return None
    raw_text = "\n".join(lines)
    seen_keep = [False] * n
    if not is_read:
        for i in range(n - 1, -1, -1):
            if lines[i].strip() and not MARKER_RE.match(lines[i]):
                seen_keep[i] = True
                break
    seen_skip = [False] * n
    raw_seen = [(first_line + i) in seen_lines and (not seen_keep[i]) and (not MARKER_RE.match(lines[i])) for i in range(n)]
    i = 0
    while i < n:
        if not raw_seen[i]:
            i += 1
            continue
        j = i + 1
        while j < n and raw_seen[j]:
            j += 1
        if j - i >= min_run:
            run_chars = sum(len(lines[k]) + 1 for k in range(i, j))
            if run_chars >= 20 + SEEN_MARGIN:
                for k in range(i, j):
                    seen_skip[k] = True
        i = j
    _bridge_seen_runs(lines, seen_skip, seen_keep)
    _diff_headers(lines, seen_skip)
    _labels_of(lines, seen_skip)
    if not any(seen_skip):
        return None
    out_lines: list[str] = []
    kept_nums: list[int] = []
    collapsed_idx: list[int] = []
    i = 0
    while i < n:
        if not seen_skip[i]:
            ln_no = first_line + i
            out_lines.append(f"{ln_no}|{lines[i]}" if number_lines else lines[i])
            kept_nums.append(ln_no)
            i += 1
        else:
            j = i + 1
            while j < n and seen_skip[j]:
                j += 1
            out_lines.append(f"↺ [{first_line + i}-{first_line + j - 1}]")
            collapsed_idx.extend(range(i, j))
            i = j
    shaped_text = "\n".join(out_lines)
    if len(raw_text) - len(shaped_text) < 400:
        return None
    _, col_norms = _collect_hidden_norms(lines, collapsed_idx)
    return OmpShapeOutput(
        shaped_text=shaped_text,
        in_chars=len(raw_text),
        out_chars=len(shaped_text),
        kept_lines=len(kept_nums),
        total_lines=n,
        kept_line_numbers=tuple(kept_nums),
        collapsed_norms=col_norms,
        steps=("seen",),
        used_model=False,
    )


# ── Step 1: Deterministic Test/Lint Output Shaper (omp test-runs.ts, ZERO GPU) ──────────────

def shape_test_run(
    lines: Sequence[str],
    *,
    first_line: int = 1,
    number_lines: bool = False,
    spill_dir: Path | None = None,
    source_label: str = "test",
) -> OmpShapeOutput | None:
    """Cut a test/lint log (>=40 lines) to failures + context + summary + tail with zero GPU calls."""
    n = len(lines)
    if n < TEST_MIN_LINES:
        return None
    raw_text = "\n".join(lines)
    keep = [False] * n
    in_fail = False
    for i, ln in enumerate(lines):
        if TEST_FAIL_SECTION_START_RE.search(ln):
            in_fail = True
        if TEST_FAIL_SECTION_END_RE.search(ln):
            in_fail = False
        if "short test summary" in ln:
            k = i
            while k < n and not (k > i and re.match(r"^=+ \d+", lines[k - 1])):
                keep[k] = True
                k += 1
        if in_fail or TEST_KEEP_LINE_RE.search(ln) or TEST_SUMMARY_LINE_RE.search(ln):
            keep[i] = True
        if TEST_FAIL_LINE_RE.search(ln) and not TEST_PASS_NOISE_RE.search(ln):
            for k in range(max(0, i - TEST_BEFORE), min(n, i + TEST_AFTER + 1)):
                keep[k] = True
    for i in range(max(0, n - TEST_TAIL), n):
        keep[i] = True

    hidden_count = 0
    i = 0
    while i < n:
        if keep[i]:
            i += 1
            continue
        j = i
        while j < n and not keep[j]:
            j += 1
        if j - i > 2:
            hidden_count += j - i
        i = j

    if hidden_count < TEST_MIN_HIDDEN * n:
        return None

    spill_path = _write_spill(raw_text, spill_dir, source_label)
    out_lines: list[str] = []
    kept_nums: list[int] = []
    hidden_idx: list[int] = []
    i = 0
    while i < n:
        if keep[i]:
            ln_no = first_line + i
            body = cap_line(lines[i], ln_no)
            out_lines.append(f"{ln_no}|{body}" if number_lines else body)
            kept_nums.append(ln_no)
            i += 1
            continue
        j = i
        while j < n and not keep[j]:
            j += 1
        if j - i <= 2:
            for k in range(i, j):
                ln_no = first_line + k
                body = cap_line(lines[k], ln_no)
                out_lines.append(f"{ln_no}|{body}" if number_lines else body)
                kept_nums.append(ln_no)
        else:
            a, b = first_line + i, first_line + j - 1
            out_lines.append(f"… [{j - i} lines: {a}-{b}]")
            hidden_idx.extend(range(i, j))
        i = j

    if spill_path:
        out_lines.append(f"[cut: {spill_path}]")

    shaped_text = "\n".join(out_lines)
    if len(shaped_text) >= len(raw_text) - 120:
        return None
    hid_norms, col_norms = _collect_hidden_norms(lines, hidden_idx)
    return OmpShapeOutput(
        shaped_text=shaped_text,
        in_chars=len(raw_text),
        out_chars=len(shaped_text),
        kept_lines=len(kept_nums),
        total_lines=n,
        kept_line_numbers=tuple(kept_nums),
        folded_spans=(),
        hidden_norms=hid_norms,
        collapsed_norms=col_norms,
        steps=("tests",),
        spill_path=spill_path,
        used_model=False,
    )


# ── Step 2: Structural Code Outlining (omp outline.ts + Fovea calibrated probs) ─────────────

@dataclass
class _Signature:
    frm: int
    to: int
    end: int
    parent: _Signature | None = None


@dataclass
class _FoldBlock:
    head: int
    frm: int
    to: int
    children: list[_FoldBlock]
    name: str
    is_container: bool = False

    @property
    def size(self) -> int:
        return self.to - self.frm + 1


def _signature_start(lines: Sequence[str], ind: Sequence[int], head: int) -> int:
    if not MULTI_SIG_CLOSE_RE.match(lines[head]) or BLOCK_NAME_RE.search(lines[head]):
        return head
    for k in range(head - 1, max(-1, head - 21), -1):
        if not lines[k].strip() or ind[k] > ind[head]:
            continue
        if ind[k] < ind[head]:
            break
        if BLOCK_NAME_RE.search(lines[k]):
            return k
        if not re.match(r"^\s*[)\]]", lines[k]):
            break
    return head


def _block_name_from_line(line: str) -> str:
    m = BLOCK_NAME_RE.search(line)
    if not m:
        return ""
    for g in m.groups():
        if g:
            return g
    return ""


def _fold_blocks(lines: Sequence[str]) -> tuple[list[_FoldBlock], list[_Signature]]:
    n = len(lines)
    blank = [ln.strip() == "" for ln in lines]
    ind = [indent_width(ln) for ln in lines]
    signatures: list[_Signature] = []

    def build(lo: int, hi: int, parent_ind: int, parent: _Signature | None) -> list[_FoldBlock]:
        out: list[_FoldBlock] = []
        i = lo
        while i <= hi:
            if blank[i] or ind[i] <= parent_ind - 1:
                i += 1
                continue
            j = i + 1
            while j <= hi and blank[j]:
                j += 1
            if j > hi or ind[j] <= ind[i]:
                i += 1
                continue
            end = j
            for k in range(j, hi + 1):
                if blank[k]:
                    continue
                if ind[k] > ind[i]:
                    end = k
                else:
                    break

            body_from = i + 1
            first_trim = lines[j].strip()
            dm = re.match(r'^[rRuUbB]{0,2}("""|\'\'\')', first_trim)
            if dm:
                quote = dm.group(1)
                close = j
                if first_trim.find(quote) == first_trim.rfind(quote):
                    close = j + 1
                    while close < end and quote not in lines[close]:
                        close += 1
                body_from = (close + 1) if (close - j + 1 <= 3) else (j + 1)

            start = _signature_start(lines, ind, i)
            name = _block_name_from_line(lines[start])
            header = lines[start].lstrip()
            is_decl = bool(
                DECL_KEYWORD_RE.search(header)
                or ("(" in header and not CONTROL_FLOW_HEAD_RE.match(header))
            )
            owner = parent
            if name and is_decl:
                owner = _Signature(frm=start, to=i, end=end, parent=parent)
                signatures.append(owner)

            children = build(body_from, end, ind[i] + 1, owner)
            if end - body_from + 1 >= OUTLINE_MIN_FOLD:
                is_cont = bool(CONTAINER_DECL_RE.match(lines[start]))
                out.append(_FoldBlock(head=i, frm=body_from, to=end, children=children, name=name, is_container=is_cont))
            else:
                out.extend(children)
            i = end + 1
        return out

    roots = build(0, n - 1, 0, None)
    return roots, signatures


def _enclosing_signature(signatures: Sequence[_Signature], line: int) -> _Signature | None:
    lo, hi = 0, len(signatures)
    while lo < hi:
        mid = (lo + hi) // 2
        if signatures[mid].to <= line:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(signatures) and signatures[lo].frm <= line:
        return signatures[lo]
    if lo == 0:
        return None
    found: _Signature | None = signatures[lo - 1]
    while found is not None and line > found.end:
        found = found.parent
    return found


def _hot_run(lines: Sequence[str], probs: np.ndarray, blk: _FoldBlock) -> tuple[int, int] | None:
    if blk.to < blk.frm:
        return None
    sub = probs[blk.frm : blk.to + 1]
    if len(sub) == 0:
        return None
    hot = blk.frm + int(np.argmax(sub))
    lo = hot
    while lo > max(blk.frm, hot - OUTLINE_HOT_REACH) and lines[lo - 1].strip() != "":
        lo -= 1
    hi = hot
    while hi < min(blk.to, hot + OUTLINE_HOT_REACH) and lines[hi + 1].strip() != "":
        hi += 1
    return (lo, hi)


def outline_source(
    lines: Sequence[str],
    probs: np.ndarray,
    *,
    conversation_names: set[str] | None = None,
    first_line: int = 1,
    number_lines: bool = False,
    min_window: int = OUTLINE_MIN_LINES,
    keep_share: float = OUTLINE_KEEP_SHARE,
    keep_cut: float = OUTLINE_KEEP_CUT,
) -> OmpShapeOutput | None:
    """Outline a whole source file: keep full declaration skeleton, open named + Fovea-ranked bodies."""
    n = len(lines)
    if n < min_window:
        return None
    roots, signatures = _fold_blocks(lines)
    if not roots:
        return None

    folded: list[_FoldBlock] = list(roots)
    visible = n - sum(b.size - 1 for b in roots)
    target = OUTLINE_TARGET_SHARE * n

    # Step 1: Always unfold top-level type/impl containers that have >=2 children so member signatures show.
    next_folded: list[_FoldBlock] = []
    for b in folded:
        if b.is_container and len(b.children) >= 2 and b.size >= 30:
            visible += (b.size - 1) - sum(c.size - 1 for c in b.children)
            next_folded.extend(b.children)
        else:
            next_folded.append(b)
    folded = next_folded

    # Step 2: Unfold largest containers while outline stays compact (omp outline.ts:205-218)
    while True:
        cands = sorted([b for b in folded if b.children], key=lambda x: -x.size)
        opened = False
        for b in cands:
            after = visible + (b.size - 1) - sum(c.size - 1 for c in b.children)
            limit = (2.0 * target) if (visible < target) else target
            if after > limit and b.size <= OUTLINE_OPEN_ALWAYS:
                continue
            folded.remove(b)
            folded.extend(b.children)
            visible = after
            opened = True
            break
        if not opened:
            break

    leaves = folded
    names = conversation_names or set()
    shares = _span_shares(probs, [(b.head, b.to) for b in leaves])
    blk_score: dict[int, float] = {}
    named_ids: set[int] = set()
    for idx_b, b in enumerate(leaves):
        if len(b.name) >= 4 and b.name in names:
            blk_score[id(b)] = 2.0
            named_ids.add(id(b))
        else:
            blk_score[id(b)] = shares[idx_b]

    budget = max(24, int(keep_share * n))
    named_budget = max(budget, min(int(0.35 * n), 180))
    why = ["s"] * n
    for b in leaves:
        for i in range(b.frm, b.to + 1):
            why[i] = "f"
    kept_extra = 0

    def reveal(lo: int, hi: int, reason: str) -> None:
        nonlocal kept_extra
        for i in range(max(0, lo), min(n, hi + 1)):
            if why[i] == "f":
                why[i] = reason
                kept_extra += 1

    ranked = sorted(leaves, key=lambda b: (-blk_score[id(b)], b.frm))

    # 1. Open conversation-named bodies first (never drop explicitly discussed functions!)
    for b in ranked:
        if id(b) not in named_ids:
            break
        if kept_extra + b.size <= named_budget:
            reveal(b.frm, b.to, "n")
        else:
            # Giant named function (> named_budget): show head + hot_run around its Fovea peak!
            reveal(b.frm, min(b.to, b.frm + 8), "n")
            hr = _hot_run(lines, probs, b)
            if hr is not None:
                reveal(hr[0], hr[1], "n")

    # 2. Pick top Fovea peaks + enclosing signature (NMS +/-3 lines, up to 5 peaks)
    top_prob = float(np.max(probs)) if n > 0 else 0.0
    peak_thresh = max(0.25, top_prob * 0.72) if top_prob > 0.05 else 0.0
    peak_centers: set[int] = set()
    rescued_body = False
    if top_prob > 0.02:
        order = np.argsort(-probs)
        picked_peaks: list[int] = []
        for raw_i in order:
            i = int(raw_i)
            if float(probs[i]) < peak_thresh and len(picked_peaks) >= 2:
                break
            if not lines[i].strip() or BARE_DELIM_RE.match(lines[i]):
                continue
            if any(abs(i - p) <= 3 for p in picked_peaks):
                continue
            sig = _enclosing_signature(signatures, i)
            s_lo = sig.frm if sig else i
            s_hi = sig.to if sig else i
            lo = max(0, i - 2)
            hi = min(n - 1, i + 2)
            cost = sum(1 for k in range(s_lo, s_hi + 1) if why[k] == "f")
            cost += sum(1 for k in range(lo, hi + 1) if (k < s_lo or k > s_hi) and why[k] == "f")
            if kept_extra + cost > budget:
                continue
            if why[i] == "f":
                rescued_body = True
            if sig:
                reveal(s_lo, s_hi, "s")
            reveal(lo, hi, "c")
            if why[i] == "c":
                why[i] = "a"
            picked_peaks.append(i)
            peak_centers.add(i)
            if len(picked_peaks) >= 5:
                break
    raw_source_peaks: list[SourcePeak] = []
    for p_idx in peak_centers:
        sig = _enclosing_signature(signatures, p_idx)
        raw_source_peaks.append(
            SourcePeak(
                line=p_idx,
                head=sig.frm if sig else p_idx,
                head_end=sig.to if sig else p_idx,
                score=float(probs[p_idx]),
            )
        )

    # 3. Open top Fovea-ranked unnamed blocks (>= keep_cut share of best block)
    for b in ranked:
        if blk_score[id(b)] < keep_cut:
            break
        if id(b) in named_ids:
            continue
        cost = sum(1 for i in range(b.frm, b.to + 1) if why[i] == "f")
        if kept_extra + cost > budget:
            continue
        reveal(b.frm, b.to, "a")

    # 4. If best unnamed block is larger than budget (e.g. giant build()), show hot_run around peak
    best_unnamed = next((b for b in ranked if id(b) not in named_ids), None)
    if best_unnamed is not None and best_unnamed.size > budget and blk_score[id(best_unnamed)] >= keep_cut:
        hr = _hot_run(lines, probs, best_unnamed)
        if hr is not None:
            hr_cost = sum(1 for i in range(hr[0], hr[1] + 1) if why[i] == "f")
            if kept_extra + hr_cost <= budget + 24:
                reveal(hr[0], hr[1], "a")

    # Collect contiguous fold spans (1-line folds stay visible)
    spans: list[tuple[int, int]] = []
    hidden_count = 0
    i = 0
    while i < n:
        if why[i] != "f":
            i += 1
            continue
        j = i + 1
        while j < n and why[j] == "f":
            j += 1
        if j - i < 2:
            for k in range(i, j):
                why[k] = "c"
        else:
            spans.append((i, j - 1))
            hidden_count += j - i
        i = j

    if hidden_count < OUTLINE_MIN_HIDDEN * n:
        return None

    raw_text = "\n".join(lines)
    out_lines: list[str] = []
    raw_view: list[str] = []
    view_spans: list[tuple[int, int]] = []
    kept_nums: list[int] = []
    folded_1based: list[tuple[int, int]] = []
    hidden_idx: list[int] = []
    cur = 0
    for f_lo, f_hi in spans:
        while cur < f_lo:
            ln_no = first_line + cur
            body = cap_line(lines[cur], ln_no)
            out_lines.append(f"{ln_no}|{body}" if number_lines else body)
            raw_view.append(lines[cur])
            view_spans.append((ln_no, ln_no))
            kept_nums.append(ln_no)
            cur += 1
        pad = indent_of_first(lines, f_lo, f_hi + 1)
        a, b = first_line + f_lo, first_line + f_hi
        marker = f"{pad}… [lines {a}-{b}]"
        out_lines.append(marker)
        raw_view.append(marker)
        view_spans.append((a, b))
        folded_1based.append((a, b))
        hidden_idx.extend(range(f_lo, f_hi + 1))
        cur = f_hi + 1
    while cur < n:
        ln_no = first_line + cur
        body = cap_line(lines[cur], ln_no)
        out_lines.append(f"{ln_no}|{body}" if number_lines else body)
        raw_view.append(lines[cur])
        view_spans.append((ln_no, ln_no))
        kept_nums.append(ln_no)
        cur += 1

    shaped_text = "\n".join(out_lines)
    hid_norms, col_norms = _collect_hidden_norms(lines, hidden_idx)
    named_nums = tuple(first_line + idx for idx in range(n) if why[idx] == "n")
    # Map SourcePeaks from original 0-based file lines into `raw_view` row indices (omp outline.ts:342-348)
    orig_to_row: dict[int, int] = {}
    for r_idx, sp in enumerate(view_spans):
        if sp[0] == sp[1] and not MARKER_RE.match(raw_view[r_idx]):
            orig_to_row[sp[0] - first_line] = r_idx
    mapped_peaks: list[SourcePeak] = []
    for spk in sorted(raw_source_peaks, key=lambda p: -p.score):
        rl = orig_to_row.get(spk.line)
        rh = orig_to_row.get(spk.head)
        rhe = orig_to_row.get(spk.head_end)
        if rl is not None and rh is not None and rhe is not None and (rhe - rh) == (spk.head_end - spk.head):
            mapped_peaks.append(SourcePeak(line=rl, head=rh, head_end=rhe, score=spk.score))
    return OmpShapeOutput(
        shaped_text=shaped_text,
        in_chars=len(raw_text),
        out_chars=len(shaped_text),
        kept_lines=len(kept_nums),
        total_lines=n,
        kept_line_numbers=tuple(kept_nums),
        folded_spans=tuple(folded_1based),
        hidden_norms=hid_norms,
        collapsed_norms=col_norms,
        steps=("outline",),
        spill_path=None,
        used_model=True,
        line_spans=tuple(view_spans),
        raw_view_lines=tuple(raw_view),
        named_line_numbers=named_nums,
        source_peaks=tuple(mapped_peaks),
    )


# ── Step 2b: Multi-Window Bash Outlining & Doc Folding (omp outlineBash + foldBashDocs) ────

_BASH_WHOLE_READ_SEG_RE = re.compile(r"^(?:cat|nl|bat|more|less)(?:\s+-[A-Za-z0-9]+)*\s+[^|<>]+$")
_GREP_CTX_CMD_RE = re.compile(r"\b(?:grep|rg)\b[^|\n]*(?:\s-[A-Za-z]*[ABC]\s*\d+|\s--context(?:=|\s)\d+)")


@dataclass(frozen=True)
class _BashReadTarget:
    arg: str
    numbered: bool
    cds: tuple[str, ...]
    ranges: tuple[tuple[int, int], ...] | None = None


@dataclass(frozen=True)
class _BashWindow:
    kind: str  # "source" | "doc"
    abs_path: str
    first_line: int
    content: tuple[str, ...]
    shown: tuple[str, ...]
    at: int
    length: int
    start_row: int


def _split_bash_segments(cmd: str) -> list[str]:
    out: list[str] = []
    q = ""
    start = 0
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if q:
            if ch == q:
                q = ""
            elif ch == "\\" and q == '"':
                i += 1
        elif ch in ("'", '"'):
            q = ch
        elif ch == "\\":
            i += 1
        elif ch in (";", "\n") or (ch in ("&", "|") and i + 1 < n and cmd[i + 1] == ch):
            out.append(cmd[start:i].strip())
            if ch in ("&", "|"):
                i += 1
            start = i + 1
        i += 1
    out.append(cmd[start:].strip())
    return [s for s in out if s]


def _parse_sed_ranges(spec: str) -> tuple[tuple[int, int], ...] | None:
    out: list[tuple[int, int]] = []
    for part in spec.strip("'\"").split(";"):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(\d+)(?:,(\d+))?p$", part)
        if not m:
            return None
        out.append((int(m.group(1)), int(m.group(2) or m.group(1))))
    return tuple(out) if out else None


def parse_bash_read_targets(command: str) -> list[_BashReadTarget]:
    """Parse file-printing segments from bash command (omp command.ts:158-203)."""
    cds: list[str] = []
    targets: list[_BashReadTarget] = []
    for raw_seg in _split_bash_segments(command):
        seg = re.sub(r"\s+(?:2>&1|1>&2|</dev/null)\b", "", raw_seg).strip()
        m_cd = re.match(r"^cd\s+(\S+)\s*$", seg)
        if m_cd:
            cds.append(m_cd.group(1).strip("'\""))
            continue
        at = tuple(cds)
        m = re.match(r"^sed\s+-n\s+(\S+)\s+(\S+)$", seg)
        if m:
            rng = _parse_sed_ranges(m.group(1))
            if rng:
                targets.append(_BashReadTarget(arg=m.group(2).strip("'\""), numbered=False, cds=at, ranges=rng))
            continue
        m = re.match(r"^head\s+(?:-n\s*)?-?(\d+)\s+(\S+)$", seg)
        if m:
            targets.append(_BashReadTarget(arg=m.group(2).strip("'\""), numbered=False, cds=at, ranges=((1, int(m.group(1))),)))
            continue
        m = re.match(r"^(?:nl\s+-ba|cat\s+-n)\s+(\S+)\s*\|\s*sed\s+-n\s+(\S+)$", seg)
        if m:
            rng = _parse_sed_ranges(m.group(2))
            if rng:
                targets.append(_BashReadTarget(arg=m.group(1).strip("'\""), numbered=True, cds=at, ranges=rng))
            continue
        m = re.match(r"^cat\s+(\S+)\s*\|\s*head\s+(?:-n\s*)?-?(\d+)$", seg)
        if m:
            targets.append(_BashReadTarget(arg=m.group(1).strip("'\""), numbered=False, cds=at, ranges=((1, int(m.group(2))),)))
            continue
        m = re.match(r"^cat\s+(\S+)\s*\|\s*sed\s+-n\s+(\S+)$", seg)
        if m:
            rng = _parse_sed_ranges(m.group(2))
            if rng:
                targets.append(_BashReadTarget(arg=m.group(1).strip("'\""), numbered=False, cds=at, ranges=rng))
            continue
        if not _BASH_WHOLE_READ_SEG_RE.match(seg):
            continue
        parts = seg.split()
        if parts[0] == "nl" and not re.search(r"-ba\b|-b\s+a\b", seg):
            continue
        numbered = parts[0] == "nl" or any(re.match(r"^-[A-Za-z]*n", w) for w in parts[1:])
        for w in parts[1:]:
            if not w.startswith("-"):
                targets.append(_BashReadTarget(arg=w.strip("'\""), numbered=numbered, cds=at, ranges=None))
    return targets


def _resolve_bash_target(target: _BashReadTarget, cwd: str) -> list[str]:
    base_dir = Path(cwd) if cwd else Path.cwd()
    for cd in target.cds:
        base_dir = (base_dir / os.path.expanduser(cd)).resolve()
    arg = os.path.expanduser(target.arg)
    paths: list[Path] = []
    if any(ch in arg for ch in ("*", "?", "[")):
        try:
            p_arg = Path(arg)
            if p_arg.is_absolute():
                root = Path(p_arg.anchor)
                pat = str(p_arg.relative_to(root))
                paths = sorted(p for p in root.glob(pat) if p.is_file())
            else:
                paths = sorted(p for p in base_dir.glob(arg) if p.is_file())
        except Exception:
            return []
    else:
        p = (base_dir / arg) if not Path(arg).is_absolute() else Path(arg)
        paths = [p]
    out: list[str] = []
    for p in paths[:24]:
        try:
            rp = p.resolve()
            if rp.is_file() and rp.stat().st_size <= 2 * 1024 * 1024:
                out.append(str(rp))
        except OSError:
            continue
    return out


def find_bash_windows(command: str, output: str, cwd: str) -> list[_BashWindow]:
    """Locate source & doc windows printed by bash (`cat`/`nl`/`sed`/`head` + `grep/rg -A/-B/-C`; omp outline.ts:482)."""
    windows: list[_BashWindow] = []
    cursor = 0
    row = 0
    for t in parse_bash_read_targets(command):
        if not (any(c in t.arg for c in "*?[") or SOURCE_EXT_RE.search(t.arg) or DOC_EXT_RE.search(t.arg)):
            continue
        for abs_p in _resolve_bash_target(t, cwd):
            is_src = bool(SOURCE_EXT_RE.search(abs_p))
            is_doc = bool(DOC_EXT_RE.search(abs_p)) and (t.ranges is None)
            if not is_src and not is_doc:
                continue
            try:
                f_lines = Path(abs_p).read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            if not f_lines:
                continue
            ranges = t.ranges if t.ranges is not None else ((1, len(f_lines)),)
            for a, b in ranges:
                lo = max(1, a)
                hi = min(len(f_lines), b)
                if hi < lo:
                    continue
                content = f_lines[lo - 1 : hi]
                shown = [f"{lo + idx:6d}\t{ln}" for idx, ln in enumerate(content)] if t.numbered else content
                block = "\n".join(shown)
                at = output.find(block, cursor)
                while 0 <= at < len(output):
                    end_at = at + len(block)
                    if (at == 0 or output[at - 1] == "\n") and (end_at == len(output) or output[end_at] == "\n"):
                        break
                    nl = output.find("\n", at)
                    at = -1 if nl < 0 else output.find(block, nl + 1)
                if at < 0:
                    continue
                row += output.count("\n", cursor, at)
                windows.append(
                    _BashWindow(
                        kind="source" if is_src else "doc",
                        abs_path=abs_p,
                        first_line=lo,
                        content=tuple(content),
                        shown=tuple(shown),
                        at=at,
                        length=len(block),
                        start_row=row,
                    )
                )
                cursor = at + len(block) + 1
                row += len(shown)

    # Also detect `grep`/`rg` context runs (`-A/-B/-C`/`--context`) over source files (omp outline.ts:515-556)
    if _GREP_CTX_CMD_RE.search(command):
        m_single = re.search(r"\b(?:grep|rg)\b[^|;&\n]*\s([\w./-]+\.\w+)\s*(?:$|[;|&\n])", command)
        single = m_single.group(1) if m_single else ""
        o_lines = output.split("\n")
        starts: list[int] = []
        off = 0
        for ln in o_lines:
            starts.append(off)
            off += len(ln) + 1

        def _parse_g(ln: str):
            m = re.match(r"^([\w./@+-]+\.\w+)[:-](\d+)[:-](.*)$", ln)
            if m:
                return (m.group(1), int(m.group(2)), m.group(3))
            if single:
                m2 = re.match(r"^(\d+)[:-](.*)$", ln)
                if m2:
                    return (single, int(m2.group(1)), m2.group(2))
            return None

        i = 0
        while i < len(o_lines):
            p0 = _parse_g(o_lines[i])
            if not p0:
                i += 1
                continue
            f_name, first_no, _ = p0
            j = i + 1
            nxt = first_no + 1
            while j < len(o_lines):
                p2 = _parse_g(o_lines[j])
                if not p2 or p2[0] != f_name or p2[1] != nxt:
                    break
                nxt += 1
                j += 1
            if SOURCE_EXT_RE.search(f_name) and (j - i) >= OUTLINE_MIN_LINES:
                shown_run = o_lines[i:j]
                content_run = [(_parse_g(l)[2] if _parse_g(l) else "") for l in shown_run]  # type: ignore[index]
                resolved_list = _resolve_bash_target(_BashReadTarget(arg=f_name, numbered=False, cds=()), cwd)
                abs_p = resolved_list[0] if resolved_list else f_name
                windows.append(
                    _BashWindow(
                        kind="source",
                        abs_path=abs_p,
                        first_line=first_no,
                        content=tuple(content_run),
                        shown=tuple(shown_run),
                        at=starts[i],
                        length=len("\n".join(shown_run)),
                        start_row=i,
                    )
                )
            i = j

    windows.sort(key=lambda w: w.at)
    return windows


def outline_and_fold_bash(
    command: str,
    output: str,
    cwd: str,
    probs: np.ndarray,
    *,
    conversation_names: set[str] | None = None,
    intent_words: set[str] | None = None,
    folded_prev_by_path: dict[str, list[list[int]]] | None = None,
) -> tuple[str | None, list[str], dict[str, list[list[int]]], list[SourcePeak], bool]:
    """Outline source windows & fold doc windows printed inside bash output in place (omp outlineBash + foldBashDocs).

    Returns `(new_text_or_none, steps, new_folded_by_path, rebased_source_peaks, hit_recovery)`.
    """
    windows = find_bash_windows(command, output, cwd)
    if not windows:
        return (None, [], {}, [], False)

    pos = 0
    next_row = 0
    pieces: list[str] = []
    steps: list[str] = []
    new_folds: dict[str, list[list[int]]] = {}
    all_peaks: list[SourcePeak] = []
    changed = False
    recovery = False

    def _overlaps_prev(abs_p: str, fl: int, cnt: int) -> bool:
        if not folded_prev_by_path:
            return False
        spans = folded_prev_by_path.get(abs_p)
        if not spans:
            return False
        ll = fl + cnt - 1
        return any(max(fl, int(sp[0])) <= min(ll, int(sp[1])) for sp in spans if len(sp) == 2)

    for w in windows:
        if w.at < pos:
            continue
        if _overlaps_prev(w.abs_path, w.first_line, len(w.content)):
            recovery = True
            continue
        w_probs = probs[w.start_row : w.start_row + len(w.content)]
        if len(w_probs) < len(w.content):
            pad = np.zeros(len(w.content), dtype=np.float64)
            pad[: len(w_probs)] = w_probs
            w_probs = pad
        res_w: OmpShapeOutput | None = None
        if w.kind == "source":
            res_w = outline_source(
                w.content,
                w_probs,
                conversation_names=conversation_names,
                first_line=w.first_line,
                number_lines=False,
            )
            if res_w is not None and w.shown != w.content:
                # Preserve caller's original `nl`/`cat -n`/`grep -n` prefixes on kept rows
                orig_by_no = {w.first_line + k: w.shown[k] for k in range(len(w.shown))}
                rebuilt: list[str] = []
                for rv, sp in zip(res_w.raw_view_lines, res_w.line_spans):
                    if sp[0] == sp[1] and not MARKER_RE.match(rv) and sp[0] in orig_by_no:
                        rebuilt.append(cap_line(orig_by_no[sp[0]], sp[0]))
                    else:
                        rebuilt.append(rv)
                res_w = OmpShapeOutput(
                    shaped_text="\n".join(rebuilt),
                    in_chars=res_w.in_chars,
                    out_chars=len("\n".join(rebuilt)),
                    kept_lines=res_w.kept_lines,
                    total_lines=res_w.total_lines,
                    kept_line_numbers=res_w.kept_line_numbers,
                    folded_spans=res_w.folded_spans,
                    hidden_norms=res_w.hidden_norms,
                    collapsed_norms=res_w.collapsed_norms,
                    steps=res_w.steps,
                    line_spans=res_w.line_spans,
                    raw_view_lines=tuple(rebuilt),
                    named_line_numbers=res_w.named_line_numbers,
                    source_peaks=res_w.source_peaks,
                )
        elif w.kind == "doc":
            res_w = fold_markdown_doc(
                w.content,
                w_probs,
                conversation_names=conversation_names,
                intent_words=intent_words,
                first_line=w.first_line,
                number_lines=False,
            )
        if res_w is None:
            continue
        prefix = output[pos : w.at]
        next_row += prefix.count("\n")
        for spk in res_w.source_peaks:
            all_peaks.append(
                SourcePeak(
                    line=next_row + spk.line,
                    head=next_row + spk.head,
                    head_end=next_row + spk.head_end,
                    score=spk.score,
                )
            )
        if res_w.folded_spans:
            new_folds.setdefault(w.abs_path, []).extend([list(sp) for sp in res_w.folded_spans])
        step_tag = "outline" if w.kind == "source" else "docs"
        if step_tag not in steps:
            steps.append(step_tag)
        pieces.append(prefix)
        pieces.append(res_w.shaped_text)
        next_row += res_w.shaped_text.count("\n")
        pos = w.at + w.length
        changed = True

    if not changed:
        return (None, [], {}, [], recovery)
    pieces.append(output[pos:])
    all_peaks.sort(key=lambda p: -p.score)
    return ("".join(pieces), steps, new_folds, all_peaks, recovery)


# ── Step 3: Markdown Section Folding (omp docs.ts + Fovea calibrated probs) ─────────────────

def fold_markdown_doc(
    lines: Sequence[str],
    probs: np.ndarray,
    *,
    conversation_names: set[str] | None = None,
    intent_words: set[str] | None = None,
    first_line: int = 1,
    number_lines: bool = False,
    min_lines: int = DOC_MIN_LINES,
    keep_cut: float = DOC_KEEP_CUT,
) -> OmpShapeOutput | None:
    """Keep all `#..######` headings; fold low-scoring section bodies to `… [lines A-B]`."""
    n = len(lines)
    raw_text = "\n".join(lines)
    if n < min_lines and len(raw_text) < 6_000:
        return None
    heads: list[int] = []
    in_fence = False
    for i, ln in enumerate(lines):
        if re.match(r"^\s*```", ln):
            in_fence = not in_fence
        if not in_fence and MD_HEADING_RE.match(ln):
            heads.append(i)
    sections: list[tuple[int, int, int]] = []
    for k, h in enumerate(heads):
        frm = h + 1
        to = (heads[k + 1] if k + 1 < len(heads) else n) - 1
        # Allow folding dense sections (>=3 lines OR >=400 chars) so long-line Markdown specs fold cleanly!
        sec_chars = sum(len(lines[x]) for x in range(frm, to + 1)) if to >= frm else 0
        if (to - frm + 1 >= DOC_MIN_BODY) or (to - frm + 1 >= 2 and sec_chars >= 400):
            sections.append((h, frm, to))
    if len(sections) < 2:
        return None

    shares = _span_shares(probs, [(h, to) for h, _, to in sections])
    key_words = (intent_words or set()) | {nm.lower() for nm in (conversation_names or set())}
    folds: list[tuple[int, int]] = []
    for k, (h, frm, to) in enumerate(sections):
        head_words = extract_words(lines[h])
        keep = (shares[k] >= keep_cut) or bool(head_words & key_words)
        if not keep:
            folds.append((frm, to))
    if not folds:
        return None

    raw_text = "\n".join(lines)
    out_lines: list[str] = []
    raw_view: list[str] = []
    view_spans: list[tuple[int, int]] = []
    kept_nums: list[int] = []
    folded_1based: list[tuple[int, int]] = []
    hidden_idx: list[int] = []
    cur = 0
    for f_lo, f_hi in folds:
        while cur < f_lo:
            ln_no = first_line + cur
            body = cap_line(lines[cur], ln_no)
            out_lines.append(f"{ln_no}|{body}" if number_lines else body)
            raw_view.append(lines[cur])
            view_spans.append((ln_no, ln_no))
            kept_nums.append(ln_no)
            cur += 1
        a, b = first_line + f_lo, first_line + f_hi
        marker = f"… [lines {a}-{b}]"
        out_lines.append(marker)
        raw_view.append(marker)
        view_spans.append((a, b))
        folded_1based.append((a, b))
        hidden_idx.extend(range(f_lo, f_hi + 1))
        cur = f_hi + 1
    while cur < n:
        ln_no = first_line + cur
        body = cap_line(lines[cur], ln_no)
        out_lines.append(f"{ln_no}|{body}" if number_lines else body)
        raw_view.append(lines[cur])
        view_spans.append((ln_no, ln_no))
        kept_nums.append(ln_no)
        cur += 1

    shaped_text = "\n".join(out_lines)
    hid_norms, col_norms = _collect_hidden_norms(lines, hidden_idx)
    return OmpShapeOutput(
        shaped_text=shaped_text,
        in_chars=len(raw_text),
        out_chars=len(shaped_text),
        kept_lines=len(kept_nums),
        total_lines=n,
        kept_line_numbers=tuple(kept_nums),
        folded_spans=tuple(folded_1based),
        hidden_norms=hid_norms,
        collapsed_norms=col_norms,
        steps=("docs",),
        spill_path=None,
        used_model=True,
        line_spans=tuple(view_spans),
        raw_view_lines=tuple(raw_view),
    )


# ── Step 4: Calibrated Window Shaper with full `omp` Safety Invariants ──────────────────────

def _table_of(lines: Sequence[str]) -> list[int]:
    """Per line, the column-names row of its Markdown pipe table, or -1 (omp window.ts:176-194)."""
    n = len(lines)
    table = [-1] * n
    names = -1
    for i, ln in enumerate(lines):
        row = ln.strip()
        if not row.startswith("|"):
            names = -1
        elif i > 0 and TABLE_RULE_RE.match(row) and lines[i - 1].lstrip().startswith("|"):
            names = i - 1
        elif names >= 0:
            if table[names + 1] != names:
                title = names - 1
                while title >= 0 and not lines[title].strip():
                    title -= 1
                start = title if (title >= 0 and MD_HEADING_RE.match(lines[title])) else names
                for k in range(start, names + 2):
                    table[k] = names
            table[i] = names
    return table


def _table_structure(table: Sequence[int], i: int) -> bool:
    names = table[i]
    return names >= 0 and i <= names + 1


def _labels_of(lines: Sequence[str], seen_skip: list[bool]) -> list[int] | None:
    """Per line, the bash section label (`== a.ts`, `==> a.log <==`) above it (omp window.ts:274-283)."""
    label = -1
    labels: list[int] = []
    for i, ln in enumerate(lines):
        if LABEL_RE.match(ln):
            label = i
        if label < 0 or not ln.strip():
            labels.append(-1)
            continue
        if not seen_skip[i]:
            seen_skip[label] = False
        labels.append(label)
    return labels if label >= 0 else None


def _neighborhood(lines: Sequence[str], i: int, reach: int) -> tuple[int, int]:
    """Brace-aware context window looking past lone `{`/`}`/`};`/`)` (omp window.ts:124-131)."""
    if reach <= 0:
        return (i, i)
    lo = max(0, i - reach)
    hi = min(len(lines) - 1, i + reach)
    while lo > 0 and BARE_BRACE_RE.match(lines[lo]):
        lo -= 1
    while hi + 1 < len(lines) and BARE_BRACE_RE.match(lines[hi]):
        hi += 1
    return (lo, hi)


def _passage_unit(
    lo: int,
    hi: int,
    table: Sequence[int],
    diff_hdrs: Sequence[tuple[int, int] | None],
    labels: Sequence[int] | None,
) -> list[int]:
    """Lines needed to show `lo..hi` cleanly: label + diff header + table header + `lo..hi` (omp window.ts:289-308)."""
    unit: list[int] = []
    if labels is not None:
        lbl = -1
        for j in range(lo, hi + 1):
            if labels[j] >= 0:
                lbl = labels[j]
                break
        if 0 <= lbl < lo:
            unit.append(lbl)
    first_d = diff_hdrs[lo]
    if first_d is not None:
        for j in range(first_d[0], min(lo, first_d[1] + 1)):
            if j not in unit:
                unit.append(j)
    last_d = diff_hdrs[hi]
    if last_d is not None and last_d[1] > hi:
        hi = last_d[1]
    for j in range(lo, hi + 1):
        names = table[j]
        if names < 0 or j <= names + 1:
            continue
        top = names
        while top > 0 and table[top - 1] == names:
            top -= 1
        for s in range(top, min(lo, names + 2)):
            if s not in unit:
                unit.append(s)
        break
    for j in range(lo, hi + 1):
        unit.append(j)
    return sorted(set(unit))


def _marginal_cost(widths: Sequence[int], kept: Sequence[bool], seen_skip: Sequence[bool], unit: Sequence[int]) -> int:
    """Exact footprint delta for adding hidden lines in `unit` (+40 island, 0 extend, -40 bridge; omp window.ts:147-164)."""
    n = len(kept)
    cost = 0
    prev = -2
    for j in unit:
        if kept[j] or seen_skip[j]:
            continue
        left = (j == 0) or (prev == j - 1) or kept[j - 1]
        right = (j == n - 1) or kept[j + 1]
        if left == right:
            delta_marker = -FRAME_MARKER_CHARS if left else FRAME_MARKER_CHARS
        else:
            delta_marker = 0
        cost += widths[j] + 1 + delta_marker
        prev = j
    return cost


def _footprint(widths: Sequence[int], kept: Sequence[bool]) -> int:
    """Total visible text chars + one FRAME_MARKER_CHARS per contiguous hidden run (omp window.ts:134)."""
    chars = 0
    for i, k in enumerate(kept):
        if k:
            chars += widths[i] + 1
        elif i == 0 or kept[i - 1]:
            chars += FRAME_MARKER_CHARS
    return chars


def _peak_lines(lines: Sequence[str], seen_skip: Sequence[bool], probs: np.ndarray) -> list[int]:
    """Top unseen high-heat content lines (top decile / calibrated peaks, capped at 12; omp window.ts:607)."""
    n = len(lines)
    scorable = [
        i
        for i in range(n)
        if (not seen_skip[i]) and lines[i].strip() and (not MARKER_RE.match(lines[i])) and (not BARE_DELIM_RE.match(lines[i]))
    ]
    if not scorable:
        return []
    scorable.sort(key=lambda i: float(probs[i]))
    peaks: list[int] = []
    m = len(scorable)
    end = m
    while end > 0 and len(peaks) < 12:
        a = end - 1
        while a > 0 and float(probs[scorable[a - 1]]) == float(probs[scorable[end - 1]]):
            a -= 1
        rank = 1.0 if m == 1 else (a + end - 1) / (2.0 * (m - 1))
        if round(9 * rank) != 9:
            break
        for j in range(a, end):
            peaks.append(scorable[j])
            if len(peaks) >= 12:
                break
        end = a
    return peaks


def _cover_hot_passages(
    kept: list[bool],
    why_tag: list[str],
    lines: Sequence[str],
    widths: Sequence[int],
    seen_skip: Sequence[bool],
    peaks: Sequence[int],
    table: Sequence[int],
    diff_hdrs: Sequence[tuple[int, int] | None],
    labels: Sequence[int] | None,
    budget: int,
    preview_chars: int,
) -> bool:
    """All-or-nothing expansion up to min(2*budget, preview_chars//6) to cover wide missed peaks (omp window.ts:631)."""
    min_peak_width = 4 * FRAME_MARKER_CHARS
    if not any((not kept[i]) and (not seen_skip[i]) and widths[i] >= min_peak_width for i in peaks):
        return False
    ceiling = min(2 * budget, preview_chars // 6)
    used = _footprint(widths, kept)
    if ceiling <= used:
        return False
    added: list[tuple[int, str]] = []
    for i in peaks:
        lo, hi = _neighborhood(lines, i, 1)
        unit = _passage_unit(lo, hi, table, diff_hdrs, labels)
        if not any((not kept[j]) and (not seen_skip[j]) for j in unit):
            continue
        cost = _marginal_cost(widths, kept, seen_skip, unit)
        if used + cost > ceiling:
            for j, prev_t in added:
                kept[j] = False
                why_tag[j] = prev_t
            return False
        for j in unit:
            if not kept[j] and not seen_skip[j]:
                added.append((j, why_tag[j]))
                kept[j] = True
                why_tag[j] = "a" if j == i else ("s" if _table_structure(table, j) else "c")
        used += cost
    return bool(added)


def _exchange_passages(
    kept: list[bool],
    why_tag: list[str],
    lines: Sequence[str],
    widths: Sequence[int],
    seen_skip: Sequence[bool],
    priority: Sequence[float],
    peaks: Sequence[int],
    named_mask: Sequence[bool],
    table: Sequence[int],
    diff_hdrs: Sequence[tuple[int, int] | None],
    labels: Sequence[int] | None,
    budget: int,
) -> None:
    """Trade out ordinary low-rank lines to fit missed hot peak passages without growing budget (omp window.ts:506)."""
    n = len(lines)
    prior_kept = list(kept)
    prior_why = list(why_tag)
    new_kept = [False] * n
    new_why = ["r" if seen_skip[i] else "b" for i in range(n)]

    def _restore(unit: Sequence[int]) -> None:
        for j in unit:
            if prior_kept[j] and not seen_skip[j]:
                new_kept[j] = True
                new_why[j] = prior_why[j]

    retained: list[int] = []
    for i in range(n):
        if not prior_kept[i] or _table_structure(table, i):
            continue
        retained.append(i)
        if named_mask[i]:
            lo, hi = _neighborhood(lines, i, 1 if prior_why[i] == "a" else 0)
            _restore(_passage_unit(lo, hi, table, diff_hdrs, labels))
        elif prior_why[i] == "s":
            _restore(_passage_unit(i, i, table, diff_hdrs, labels))

    bids: list[tuple[int, int, list[int]]] = []
    for ln_i in peaks:
        lo, hi = _neighborhood(lines, ln_i, 1)
        unit = _passage_unit(lo, hi, table, diff_hdrs, labels)
        if prior_kept[ln_i]:
            _restore(unit)
        missing = sum(widths[j] + 1 for j in unit if not prior_kept[j] and not seen_skip[j])
        if missing > 0:
            bids.append((0 if not bids else missing, ln_i, unit))
    if not bids:
        return

    limit = min(_footprint(widths, prior_kept), budget)
    used = _footprint(widths, new_kept)
    if used >= limit:
        return

    new_chars = 0
    for _, ln_i, unit in sorted(bids, key=lambda x: x[0]):
        fresh = sum(widths[j] + 1 for j in unit if (not new_kept[j]) and (not prior_kept[j]) and (not seen_skip[j]))
        if fresh <= 0 or (new_chars + fresh) > (limit // 2):
            continue
        cost = _marginal_cost(widths, new_kept, seen_skip, unit)
        if used + cost > limit:
            continue
        new_chars += fresh
        used += cost
        for j in unit:
            if not new_kept[j] and not seen_skip[j]:
                new_kept[j] = True
                new_why[j] = prior_why[j] if prior_kept[j] else ("a" if j == ln_i else ("s" if _table_structure(table, j) else "c"))

    if new_chars <= 0:
        return

    retained.sort(key=lambda i: (-(1 if prior_why[i] == "a" else 0), -priority[i], i))
    for i in retained:
        if new_kept[i]:
            continue
        if prior_why[i] == "c" and not (i > 0 and new_kept[i - 1]) and not (i + 1 < n and new_kept[i + 1]):
            continue
        lo, hi = _neighborhood(lines, i, 1 if prior_why[i] == "a" else 0)
        unit = [j for j in _passage_unit(lo, hi, table, diff_hdrs, labels) if prior_kept[j]]
        cost = _marginal_cost(widths, new_kept, seen_skip, unit)
        if used + cost > limit:
            unit = [j for j in _passage_unit(i, i, table, diff_hdrs, labels) if prior_kept[j]]
            cost = _marginal_cost(widths, new_kept, seen_skip, unit)
            if used + cost > limit:
                continue
        _restore(unit)
        used += cost

    kept[:] = new_kept
    why_tag[:] = new_why


def _source_passages(
    kept: list[bool],
    why_tag: list[str],
    lines: Sequence[str],
    widths: Sequence[int],
    seen_skip: Sequence[bool],
    priority: Sequence[float],
    source_peaks: Sequence[SourcePeak],
    labels: Sequence[int] | None,
    budget: int,
) -> None:
    """Guarantee every original-file SourcePeak stays paired with its enclosing signature in outline+window (omp window.ts:396)."""
    n = len(lines)
    valid_peaks = [p for p in source_peaks if 0 <= p.line < n and 0 <= p.head <= p.head_end < n and not seen_skip[p.line]]
    if not valid_peaks:
        return

    def _complete(p: SourcePeak) -> bool:
        lo, hi = max(0, p.line - 1), min(n - 1, p.line + 1)
        if any((not kept[j]) and (not seen_skip[j]) for j in range(lo, hi + 1)):
            return False
        if any(not kept[j] for j in range(p.head, p.head_end + 1)):
            return False
        return True

    if all(_complete(p) for p in valid_peaks):
        return

    prior_kept = list(kept)
    prior_why = list(why_tag)
    new_kept = [False] * n
    new_why = ["r" if seen_skip[i] else "b" for i in range(n)]
    owner = {p.line: p for p in valid_peaks}
    used = FRAME_MARKER_CHARS

    visible_chars = sum(widths[i] + 1 for i in range(n) if prior_kept[i])
    gaps = sum(1 for i in range(n) if (not prior_kept[i]) and (i == 0 or prior_kept[i - 1]))
    limit = max(budget, visible_chars + gaps * (FRAME_MARKER_CHARS // 2))

    def _offer(lo: int, hi: int, center: int, only_prior: bool) -> bool:
        nonlocal used
        pend: dict[int, str] = {}
        if center in owner:
            for j in range(max(0, center - 1), min(n, center + 2)):
                if not new_kept[j] and not seen_skip[j]:
                    pend[j] = "c"
        for j in range(max(0, lo), min(n, hi + 1)):
            if seen_skip[j] or (only_prior and not prior_kept[j]):
                continue
            if not new_kept[j]:
                pend[j] = prior_why[j] if only_prior else ("a" if j == center else "c")
        for idx_k in list(pend.keys()):
            p_own = owner.get(idx_k)
            if p_own:
                for s_i in range(p_own.head, p_own.head_end + 1):
                    if not new_kept[s_i] and not seen_skip[s_i] and s_i not in pend:
                        pend[s_i] = "s"
            if labels is not None:
                lbl = labels[idx_k]
                if lbl >= 0 and not new_kept[lbl] and not seen_skip[lbl] and lbl not in pend:
                    pend[lbl] = "s"
        if not pend:
            return True
        cost = _marginal_cost(widths, new_kept, seen_skip, sorted(pend.keys()))
        if used + cost > limit:
            return False
        for j, tag in pend.items():
            new_kept[j] = True
            new_why[j] = tag
        used += cost
        return True

    retained: list[int] = []
    for i in range(n):
        if prior_kept[i]:
            retained.append(i)
            if prior_why[i] == "s" or priority[i] >= 20.0:
                _offer(i, i, i, only_prior=True)
    for p in valid_peaks:
        _offer(max(0, p.line - 1), min(n - 1, p.line + 1), p.line, only_prior=False)
    retained.sort(key=lambda i: (-(1 if prior_why[i] == "a" else 0), -priority[i], i))
    for i in retained:
        if new_kept[i]:
            continue
        if (MARKER_RE.match(lines[i]) or prior_why[i] == "c") and not (i > 0 and new_kept[i - 1]) and not (i + 1 < n and new_kept[i + 1]):
            continue
        lo, hi = _neighborhood(lines, i, 1 if prior_why[i] == "a" else 0)
        if not _offer(lo, hi, i, only_prior=True):
            _offer(i, i, i, only_prior=True)

    kept[:] = new_kept
    why_tag[:] = new_why


def _fold_dividers(lines: Sequence[str], kept: list[bool]) -> None:
    """Fold kept islands containing ONLY blank lines / dividers / bare punctuation (omp window.ts:586-604)."""
    n = len(lines)
    i = 0
    while i < n:
        if not kept[i]:
            i += 1
            continue
        j = i
        empty = True
        while j < n and kept[j]:
            if lines[j].strip() and not DIVIDER_LINE_RE.match(lines[j]):
                empty = False
            j += 1
        if empty:
            for k in range(i, j):
                kept[k] = False
        i = j


def _intent_boost_mask(lines: Sequence[str], intent: str, table: Sequence[int] | None = None) -> tuple[list[bool], list[bool]]:
    """Return `(rare_asked, common_edge_asked)` masks matching `omp` `intentLines` (excluding table headers)."""
    n = len(lines)
    rare = [False] * n
    edge = [False] * n
    asked = extract_words(intent)
    if not asked:
        return rare, edge
    hits: dict[str, list[int]] = {}
    for i, ln in enumerate(lines):
        if MARKER_RE.match(ln) or (table is not None and _table_structure(table, i)):
            continue
        for w in extract_words(ln):
            if w in asked:
                hits.setdefault(w, []).append(i)
    for idxs in hits.values():
        if len(idxs) <= INTENT_LINES:
            for i in idxs:
                rare[i] = True
        else:
            edge[idxs[0]] = True
            edge[idxs[-1]] = True
    return rare, edge


def _uniform_shape(lines: Sequence[str], seen_skip: Sequence[bool]) -> dict[str, object] | None:
    n = len(lines)
    counted = [
        (not seen_skip[i]) and bool(lines[i].strip()) and (not MARKER_RE.match(lines[i]))
        for i in range(n)
    ]
    counts: dict[str, int] = {}
    open_cnt = 0
    for i in range(n):
        if not counted[i]:
            continue
        open_cnt += 1
        sh = line_shape(lines[i])
        counts[sh] = counts.get(sh, 0) + 1
    if open_cnt < UNIFORM_LINES:
        return None
    shapes: list[str] = []
    covered = 0
    for sh, cnt in sorted(counts.items(), key=lambda kv: -kv[1]):
        if covered >= open_cnt * UNIFORM_SHARE or len(shapes) == UNIFORM_SHAPES or cnt < open_cnt * UNIFORM_SHAPE_SHARE:
            break
        shapes.append(sh)
        covered += cnt
    if covered < open_cnt * UNIFORM_SHARE:
        return None
    kept_set = set(shapes)
    shaped = [counted[i] and (line_shape(lines[i]) in kept_set) for i in range(n)]
    frm = shaped.index(True)
    to = n - 1 - shaped[::-1].index(True)
    differs = [counted[i] and (not shaped[i]) and (frm < i < to) for i in range(n)]
    edges = [counted[i] and (i < frm or i > to) for i in range(n)]
    return {"shapes": shapes, "differs": differs, "edges": edges}


_DIFF_META_RE = re.compile(
    r"^(?:index [\da-f]+\.\.[\da-f]+(?: [0-7]{6})?|(?:dis)?similarity index \d{1,3}%|"
    r"(?:new file|deleted file|old|new) mode [0-7]{6}|(?:rename|copy) (?:from|to) .+)$"
)
_DIFF_HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_GIT_BIN_ROW_RE = re.compile(r"^[A-Za-z](?:[!-~]{5}){1,13}$")


def _diff_headers(lines: Sequence[str], seen_skip: list[bool]) -> list[tuple[int, int] | None]:
    """Attach each diff line to its file header with exact hunk/binary-patch bounds (omp window.ts:214-265)."""
    n = len(lines)
    headers: list[tuple[int, int] | None] = [None] * n
    cur: tuple[int, int] | None = None
    all_seen = False
    remaining = 0
    binary_blocks = 0
    for i, ln in enumerate(lines):
        if ln.startswith("diff --git "):
            end = i
            while end - i < 6 and end + 1 < n and _DIFF_META_RE.match(lines[end + 1]):
                end += 1
            if end + 2 < n and lines[end + 1].startswith("--- ") and lines[end + 2].startswith("+++ "):
                end += 2
            if end + 1 < n and (lines[end + 1].startswith("Binary files ") or lines[end + 1] == "GIT binary patch"):
                end += 1
            cur = (i, end)
            all_seen = True
            remaining = 0
            binary_blocks = 0
        elif cur is not None and i > cur[1]:
            if lines[cur[1]] == "GIT binary patch":
                if i == cur[1] + 1 or lines[i - 1] == "":
                    if binary_blocks < 2 and re.match(r"^(?:literal|delta) \d+$", ln):
                        binary_blocks += 1
                    else:
                        cur = None
                elif ln and not _GIT_BIN_ROW_RE.match(ln):
                    cur = None
            elif ln.startswith("@@ "):
                hm = _DIFF_HUNK_RE.match(ln)
                if hm:
                    remaining = int(hm.group(1) or 1) + int(hm.group(2) or 1)
                else:
                    cur = None
            elif remaining > 0 and ln[:1] in ("+", "-"):
                remaining -= 1
            elif remaining > 0 and (ln[:1] == " " or ln == ""):
                remaining -= 2
            elif not ln.startswith("\\ "):
                cur = None
        if cur is None:
            continue
        headers[i] = cur
        if all_seen and not seen_skip[i]:
            for k in range(cur[0], cur[1] + 1):
                seen_skip[k] = False
            all_seen = False
    return headers


def _commit_note(lines: Sequence[str], frm: int, to: int) -> str:
    commits: list[tuple[str, str | None]] = []
    for i in range(frm, to):
        ln = lines[i]
        if not COMMIT_RE.match(ln):
            continue
        k = i + 1
        while k < to and (not lines[k].strip() or re.match(r"^[A-Z][A-Za-z]*:", lines[k])):
            k += 1
        subj = lines[k].strip() if (k < to and not COMMIT_RE.match(lines[k])) else None
        commits.append((ln[7:14], subj))
    if not commits:
        return ""
    if len(commits) <= 4:
        named = [
            f'{h} "{(s[:50] + "…") if len(s) > 50 else s}"' if s else h
            for h, s in commits
        ]
    else:
        named = [h for h, _ in commits[:12]]
        if len(commits) > 12:
            named.append("…")
    lbl = "1 commit" if len(commits) == 1 else f"{len(commits)} commits"
    return f" ({lbl}: {', '.join(named)})"


def _carry_structure(
    lines: Sequence[str],
    kept: list[bool],
    seen_skip: Sequence[bool],
    widths: Sequence[int],
    diff_hdrs: Sequence[tuple[int, int] | None],
    *,
    is_read: bool,
    max_extra_chars: int,
) -> None:
    """Carry enclosing Markdown headings, diff headers, grep file headers, commit headers & code decls."""
    n = len(lines)
    extra = 0
    to_add: set[int] = set()

    def want(idx: int) -> bool:
        nonlocal extra
        if idx < 0 or idx >= n or kept[idx] or seen_skip[idx] or idx in to_add:
            return False
        cost = widths[idx] + 1
        if extra + cost > max_extra_chars:
            return False
        to_add.add(idx)
        extra += cost
        return True

    kept_idx = [i for i in range(n) if kept[i]]
    has_diff = any(h is not None for h in diff_hdrs)
    has_md = sum(1 for ln in lines[:120] if MD_HEADING_RE.match(ln)) >= 2
    has_commits = (not is_read) and any(COMMIT_RE.match(ln) for ln in lines[:120])

    if has_diff:
        for i in kept_idx:
            hdr = diff_hdrs[i]
            if hdr is not None:
                for k in range(hdr[0], hdr[1] + 1):
                    want(k)
            for j in range(i - 1, max(-1, i - 120), -1):
                if lines[j].startswith("@@ "):
                    want(j)
                    break
                if lines[j].startswith("diff --git "):
                    break

    if has_md:
        for i in kept_idx:
            need = 7
            found = 0
            for j in range(i - 1, -1, -1):
                m = MD_HEADING_RE.match(lines[j])
                if m:
                    lvl = len(m.group(1))
                    if lvl < need:
                        want(j)
                        need = lvl
                        found += 1
                        if found >= 2 or lvl == 1:
                            break

    if has_commits:
        for i in kept_idx:
            for j in range(i - 1, max(-1, i - 40), -1):
                if COMMIT_RE.match(lines[j]):
                    want(j)
                    # Also carry commit subject
                    k = j + 1
                    while k < n and (not lines[k].strip() or re.match(r"^[A-Z][A-Za-z]*:", lines[k])):
                        k += 1
                    if k < n and not COMMIT_RE.match(lines[k]):
                        want(k)
                    break

    # Grep headers & enclosing code declarations
    for i in kept_idx:
        if GREP_MATCH_LINE_RE.match(lines[i]):
            for j in range(i - 1, max(-1, i - 80), -1):
                s = lines[j].strip()
                if not s or s == "--":
                    continue
                if not GREP_MATCH_LINE_RE.match(lines[j]) and GREP_HEADER_PATH_RE.match(s):
                    want(j)
                    break
        elif is_read:
            cur_ind = indent_width(lines[i])
            if cur_ind > 0:
                anc = 0
                for j in range(i - 1, max(-1, i - 140), -1):
                    s = lines[j].strip()
                    if not s:
                        continue
                    ind = indent_width(lines[j])
                    if ind < cur_ind and not CONTROL_FLOW_HEAD_RE.match(s) and BLOCK_NAME_RE.search(s):
                        want(j)
                        cur_ind = ind
                        anc += 1
                        if anc >= 2 or ind == 0:
                            break

    for idx in to_add:
        kept[idx] = True


def shape_window_calibrated(
    lines: Sequence[str],
    probs: np.ndarray,
    *,
    budget_chars: int = 3000,
    intent: str = "",
    head: int = 3,
    tail: int = 4,
    ctx: int = 1,
    is_read: bool = False,
    spill_dir: Path | None = None,
    source_label: str = "output",
    number_lines: bool = False,
    first_line: int = 1,
    seen_lines: set[int] | None = None,
    prior_steps: tuple[str, ...] = (),
    line_spans: Sequence[tuple[int, int]] | None = None,
    existing_spill_path: str | None = None,
    named_lines: set[int] | None = None,
    source_peaks: Sequence[SourcePeak] | None = None,
    preview_chars: int | None = None,
) -> OmpShapeOutput:
    """Calibrated Fovea window shaper with full `omp` safety guarantees."""
    n = len(lines)
    raw_text = "\n".join(lines)
    in_chars = len(raw_text)
    spans = list(line_spans) if (line_spans is not None and len(line_spans) == n) else [
        (first_line + i, first_line + i) for i in range(n)
    ]

    def _fmt_kept(idx: int, body: str) -> str:
        if not number_lines:
            return body
        a, b = spans[idx]
        if a != b or MARKER_RE.match(lines[idx]):
            return body
        return f"{a}|{body}"

    if n == 0 or in_chars <= budget_chars:
        rendered = "\n".join(_fmt_kept(i, lines[i]) for i in range(n))
        return OmpShapeOutput(
            shaped_text=rendered,
            in_chars=in_chars,
            out_chars=len(rendered),
            kept_lines=sum(1 for i in range(n) if spans[i][0] == spans[i][1] and not MARKER_RE.match(lines[i])),
            total_lines=n,
            kept_line_numbers=tuple(spans[i][0] for i in range(n) if spans[i][0] == spans[i][1] and not MARKER_RE.match(lines[i])),
            steps=prior_steps or ("none",),
            spill_path=existing_spill_path,
            used_model=True,
        )

    max_ln = max((b for _, b in spans), default=first_line + n - 1)
    prefix_w = (len(str(max_ln)) + 1) if number_lines else 0
    widths = [
        (min(len(ln), LINE_KEEP_CHARS + LINE_MARKER_CHARS) if len(ln) > MAX_LINE_CHARS else len(ln)) + prefix_w
        for ln in lines
    ]

    # 1. `seenKeeps` (omp shape.ts:493): command output's last non-blank line NEVER collapses as seen!
    seen_keep = [False] * n
    if not is_read:
        for i in range(n - 1, -1, -1):
            if lines[i].strip() and not MARKER_RE.match(lines[i]):
                seen_keep[i] = True
                break

    # 2. Paying seen runs (>= SEEN_RUN lines AND >= marker + SEEN_MARGIN chars)
    seen_skip = [False] * n
    if seen_lines:
        raw_seen = [
            (spans[i][0] == spans[i][1])
            and (spans[i][0] in seen_lines)
            and (not seen_keep[i])
            and (not MARKER_RE.match(lines[i]))
            for i in range(n)
        ]
        i = 0
        while i < n:
            if not raw_seen[i]:
                i += 1
                continue
            j = i + 1
            while j < n and raw_seen[j]:
                j += 1
            if j - i >= SEEN_RUN:
                run_chars = sum(widths[k] + 1 for k in range(i, j))
                if run_chars >= 20 + SEEN_MARGIN:
                    for k in range(i, j):
                        seen_skip[k] = True
            i = j

    # 3. `seen` lone-brace bridge + `diffHeaders` + bash `labelsOf` + pipe `tableOf`
    _bridge_seen_runs(lines, seen_skip, seen_keep)
    diff_hdrs = _diff_headers(lines, seen_skip)
    labels = None if is_read else _labels_of(lines, seen_skip)
    table = _table_of(lines)

    # Guard against post-compaction 100%-seen black hole on explicit reads
    if is_read and all(seen_skip[i] or not lines[i].strip() for i in range(n)):
        seen_skip = [False] * n

    # 4. `uniformShape` (repetitive log compression, non-read only)
    uniform = None if is_read else _uniform_shape(lines, seen_skip)
    u_differs: list[bool] = uniform["differs"] if uniform else [False] * n  # type: ignore[assignment]
    u_edges: list[bool] = uniform["edges"] if uniform else [False] * n  # type: ignore[assignment]

    # 5. `intentLines` rare-word boost (+30 rare, +15 common edge), named body (+20),
    #    structural headers (+10 on outline/doc secondary windowing); never boost orphan fold markers or table headers!
    rare_asked, edge_asked = _intent_boost_mask(lines, intent, table=table)
    is_post_fold = any(s in ("outline", "docs") for s in prior_steps)
    named_set = named_lines or set()

    scorable_idx = [
        i
        for i in range(n)
        if (not seen_skip[i])
        and lines[i].strip()
        and (not BARE_DELIM_RE.match(lines[i]))
        and (not _table_structure(table, i))
        and (not (is_post_fold and MARKER_RE.match(lines[i])))
    ]
    priority = [-1.0] * n
    for i in scorable_idx:
        eff_len = max(len(lines[i].strip()), 20)
        base_p = float(probs[i]) / ((eff_len + 1) ** 0.05)
        is_named_body = spans[i][0] == spans[i][1] and (spans[i][0] in named_set)
        is_struct_hdr = is_post_fold and (
            MD_HEADING_RE.match(lines[i])
            or (
                not CONTROL_FLOW_HEAD_RE.match(lines[i].lstrip())
                and (DECL_KEYWORD_RE.search(lines[i]) or (indent_width(lines[i]) <= 2 and BLOCK_NAME_RE.search(lines[i])))
            )
        )
        if rare_asked[i] or u_differs[i] or seen_keep[i]:
            priority[i] = 30.0 + base_p
        elif is_named_body:
            priority[i] = 20.0 + base_p
        elif edge_asked[i]:
            priority[i] = 15.0 + base_p
        elif is_struct_hdr or u_edges[i] or (not is_post_fold and MARKER_RE.match(lines[i]) and len(lines[i]) < 200):
            priority[i] = 10.0 + base_p
        else:
            priority[i] = base_p

    kept = [False] * n
    why_tag = ["r" if seen_skip[i] else "b" for i in range(n)]
    used = 0

    def take(idx: int, tag: str = "s") -> None:
        nonlocal used
        if not kept[idx] and not seen_skip[idx]:
            kept[idx] = True
            why_tag[idx] = tag
            used += widths[idx] + 1

    for i in range(min(head, n)):
        take(i, "s")
    for i in range(max(0, n - tail), n):
        take(i, "s")
    for i in range(n):
        if seen_keep[i]:
            take(i, "s")

    # In uniform output, only pick forced/differing/edge lines (no routine spam lines)
    if uniform:
        candidates = [i for i in scorable_idx if not kept[i] and (rare_asked[i] or u_differs[i] or u_edges[i] or MARKER_RE.match(lines[i]))]
        eff_ctx = 0
    else:
        candidates = [i for i in scorable_idx if not kept[i]]
        eff_ctx = ctx
    candidates.sort(key=lambda i: (-priority[i], i))

    for i in candidates:
        if kept[i]:
            continue
        lo, hi = _neighborhood(lines, i, eff_ctx)
        unit = _passage_unit(lo, hi, table, diff_hdrs, labels)
        cost = _marginal_cost(widths, kept, seen_skip, unit)
        if used + cost > budget_chars:
            unit = _passage_unit(i, i, table, diff_hdrs, labels)
            cost = _marginal_cost(widths, kept, seen_skip, unit)
            if used + cost > budget_chars:
                continue
        for j in unit:
            if not kept[j] and not seen_skip[j]:
                kept[j] = True
                why_tag[j] = "a" if j == i else ("s" if _table_structure(table, j) else "c")
        used += cost
        if used >= budget_chars:
            break

    # Three-stage peak protection (omp window.ts:376-386):
    # 1. coverHotPassages (all-or-nothing expansion for wide missed peaks)
    # 2. exchangePassages (trade ordinary lines for missed peaks without growing budget)
    # 3. sourcePassages (keep original-file SourcePeak paired with enclosing signature)
    if not uniform:
        peaks = _peak_lines(lines, seen_skip, probs)
        named_mask = [
            rare_asked[i] or (spans[i][0] == spans[i][1] and spans[i][0] in named_set)
            for i in range(n)
        ]
        if peaks:
            covered = (
                (not is_post_fold)
                and (preview_chars is not None)
                and _cover_hot_passages(kept, why_tag, lines, widths, seen_skip, peaks, table, diff_hdrs, labels, budget_chars, preview_chars)
            )
            if not covered:
                _exchange_passages(kept, why_tag, lines, widths, seen_skip, priority, peaks, named_mask, table, diff_hdrs, labels, budget_chars)
        if source_peaks:
            _source_passages(kept, why_tag, lines, widths, seen_skip, priority, source_peaks, labels, budget_chars)

    _carry_structure(
        lines,
        kept,
        seen_skip,
        widths,
        diff_hdrs,
        is_read=is_read,
        max_extra_chars=max(500, int(budget_chars * 0.25)),
    )

    # Drop orphan fold markers whose enclosing header line right above was NOT kept
    if is_post_fold:
        for i in range(n):
            if kept[i] and MARKER_RE.match(lines[i]) and (i == 0 or not kept[i - 1]):
                kept[i] = False

    # Fill tiny 1-2 line hidden gaps cheaper than a gap marker (never resurrect seen_skip runs or fold markers!)
    i = 1
    while i < n - 1:
        if kept[i] or seen_skip[i] or not kept[i - 1] or (is_post_fold and MARKER_RE.match(lines[i])):
            i += 1
            continue
        j = i
        while j < n and j - i < 2 and (not kept[j]) and (not seen_skip[j]) and not (is_post_fold and MARKER_RE.match(lines[j])):
            j += 1
        if j < n and kept[j]:
            gap_chars = sum(widths[k] + 1 for k in range(i, j))
            if gap_chars <= FRAME_MARKER_CHARS:
                for k in range(i, j):
                    kept[k] = True
        i = j

    # Fold kept runs containing ONLY blank lines / dividers (omp window.ts:586-604)
    if not uniform and not is_post_fold:
        _fold_dividers(lines, kept)

    out_lines: list[str] = []
    hidden_any = False
    seen_any = False
    hidden_idx: list[int] = []
    collapsed_idx: list[int] = []
    i = 0
    while i < n:
        if kept[i]:
            ln_no = spans[i][0]
            hdr = diff_hdrs[i]
            is_gh = hdr is not None and i <= hdr[1]
            neighbor: str | None = None
            if is_gh:
                if lines[i].startswith(("rename from ", "copy from ")) and i + 1 < n:
                    neighbor = lines[i + 1]
                elif lines[i].startswith(("rename to ", "copy to ")) and i > 0:
                    neighbor = lines[i - 1]
            body = cap_line(lines[i], ln_no, is_git_header=is_gh, neighbor_line=neighbor)
            out_lines.append(_fmt_kept(i, body))
            i += 1
        elif seen_skip[i]:
            j = i + 1
            while j < n and seen_skip[j]:
                j += 1
            hidden_any = True
            seen_any = True
            note = _commit_note(lines, i, j)
            out_lines.append(f"↺ [{spans[i][0]}-{spans[j - 1][1]}]{note}")
            collapsed_idx.extend(range(i, j))
            i = j
        else:
            j = i + 1
            while j < n and not kept[j] and not seen_skip[j]:
                j += 1
            hidden_any = True
            note = _commit_note(lines, i, j)
            out_lines.append(f"… [{spans[i][0]}-{spans[j - 1][1]}]{note}")
            hidden_idx.extend(range(i, j))
            collapsed_idx.extend(range(i, j))
            i = j

    # Uniform summary footer (omp shape.ts:776-808)
    if uniform:
        shapes_list: list[str] = uniform["shapes"]  # type: ignore[assignment]
        hidden_of = {s: 0 for s in shapes_list}
        differ_at = [k for k in range(n) if u_differs[k]]
        differ_hidden = 0
        for k in range(n):
            if kept[k] or seen_skip[k] or not lines[k].strip() or MARKER_RE.match(lines[k]):
                continue
            sh = line_shape(lines[k])
            if sh in hidden_of:
                hidden_of[sh] += 1
            elif u_differs[k]:
                differ_hidden += 1
        listed = [
            f'{cnt:,} match "{(s[:200] + "…") if len(s) > 200 else s}"'
            for s, cnt in hidden_of.items()
            if cnt > 0
        ]
        if listed:
            d_cnt = len(differ_at)
            if d_cnt == 0:
                differs_str = "none differ"
            else:
                which = ""
                if d_cnt <= 3:
                    nums = ", ".join(str(first_line + k) for k in differ_at)
                    which = f" ({'line' if d_cnt == 1 else 'lines'} {nums})"
                tail_s = (
                    f"{differ_hidden:,} of them hidden"
                    if differ_hidden
                    else ("shown" if d_cnt == 1 else "all shown")
                )
                differs_str = f"{d_cnt:,} {'line differs' if d_cnt == 1 else 'lines differ'}{which}, {tail_s}"
            out_lines.append(f"[uniform: hidden lines: {', '.join(listed)} (N: any number); {differs_str}]")

    spill_path: str | None = existing_spill_path
    if hidden_any and spill_path is None and spill_dir is not None:
        spill_path = _write_spill(raw_text, spill_dir, source_label)
    if hidden_any and spill_path is not None:
        out_lines.append(f"[cut: {spill_path}]")

    shaped_text = "\n".join(out_lines)
    kept_nums = tuple(spans[idx][0] for idx in range(n) if kept[idx] and spans[idx][0] == spans[idx][1] and not MARKER_RE.match(lines[idx]))
    if len(shaped_text) >= in_chars - 120:
        rendered = "\n".join(_fmt_kept(idx, lines[idx]) for idx in range(n))
        return OmpShapeOutput(
            shaped_text=rendered,
            in_chars=in_chars,
            out_chars=len(rendered),
            kept_lines=sum(1 for idx in range(n) if spans[idx][0] == spans[idx][1] and not MARKER_RE.match(lines[idx])),
            total_lines=n,
            kept_line_numbers=tuple(spans[idx][0] for idx in range(n) if spans[idx][0] == spans[idx][1] and not MARKER_RE.match(lines[idx])),
            steps=prior_steps or ("none",),
            spill_path=existing_spill_path,
            used_model=True,
        )

    hid_norms, _ = _collect_hidden_norms(lines, hidden_idx)
    _, col_norms = _collect_hidden_norms(lines, collapsed_idx)
    steps_list = list(prior_steps)
    steps_list.append("window")
    if seen_any:
        steps_list.append("seen")
    return OmpShapeOutput(
        shaped_text=shaped_text,
        in_chars=in_chars,
        out_chars=len(shaped_text),
        kept_lines=len(kept_nums),
        total_lines=n,
        kept_line_numbers=kept_nums,
        folded_spans=(),
        hidden_norms=hid_norms,
        collapsed_norms=col_norms,
        steps=tuple(steps_list),
        spill_path=spill_path,
        used_model=True,
    )
