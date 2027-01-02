"""Shared line utilities, seen-run detection, line capping, and structural detectors.

Clean Python port of `oh-my-pi/packages/coding-agent/src/spotlight/shape/{lines,window}.ts`.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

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

OUTLINE_WHOLE_MAX = 9_000
EXEMPT_DIFF_MAX = 12_000

MARKER_RE = re.compile(
    r"^\s*(?:↺ (?::\d|\[\d)|… \[(?:lines )?\d|…\[\+\d"
    r"|\[(?:display only:|exit code \d|outline:|cut: |uniform: )"
    r"|\(\d+ rows\)\s+\S)"
)
BARE_DELIM_RE = re.compile(r"^\s*(?:\d+(?:#\w+)?[|:])?\s*[{}()\[\];,]+\s*$")
SEPARATOR_RE = re.compile(r"^(?:```[\w-]*|[{}()\[\];,.*|:=+\-•…`\s]*)$")
DECORATION_RE = re.compile(r"^(?:\.{3}|…|- •|---)?$")

CR_IMPORTANT_FRAME_RE = re.compile(
    r"\[E\]|[A-Za-z_]*Error\b|\b(?:FAIL(?:ED|URE|S)?|ERRORS?|Exception|assert(?:ion)?|panicked|Timeout|timed out|Some tests failed)\b",
    re.IGNORECASE,
)
_LINE_PREFIX_RE = re.compile(r"^(?:[\w./-]+:)?\s*\d+[\t:|]\s?")
_RENAME_MOVE_RE = re.compile(r"^(?:\d+\|)?(?:rename|copy) (from|to) ")
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_./:-]{3,}|\b\d{3,}\b")
_IDENT_RE = re.compile(r"\b[A-Za-z_$][A-Za-z0-9_$]{3,}\b")

STOP_WORDS = frozenset(
    (
        "find check read inspect whether where what which with from that this into have does "
        "show lines line file files code output the and for are see used uses use need needs "
        "most least recent latest first last many much each every about some other only when "
        "then than them they their there here were been being will would should could might "
        "also just very more less over under after before between through during without within "
        "true false null none self this that function class method return import export const "
        "introduced introduce count counts number"
    ).split()
)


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


def norm_line(line: str) -> str:
    s = _LINE_PREFIX_RE.sub("", line.strip())
    return re.sub(r"\s+", " ", s).strip()


def extract_words(text: str) -> set[str]:
    if not text:
        return set()
    out: set[str] = set()
    for m in _WORD_RE.finditer(text[:8000]):
        w = m.group(0).lower().strip(".:/-")
        if (w.isdigit() and len(w) >= 3) or (len(w) >= 4 and w not in STOP_WORDS):
            out.add(w)
    return out


def extract_identifiers(text: str) -> set[str]:
    if not text:
        return set()
    out: set[str] = set()
    for m in _IDENT_RE.finditer(text[:8000]):
        tok = m.group(0)
        if tok.lower() not in STOP_WORDS:
            out.add(tok)
    return out


def collapse_carriage_returns(text: str) -> tuple[str, int]:
    """Collapse terminal `\\r` progress overwrites while strictly preserving 1:1 line count."""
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
        retained = [fr for fr in frames[:-1] if CR_IMPORTANT_FRAME_RE.search(fr) and fr != final]
        if retained:
            # Join retained failure frames onto the SAME line so line numbers never drift
            out.append(" | ".join([*retained[-2:], final]))
        else:
            out.append(final)
    collapsed = "\n".join(out)
    return collapsed, max(0, len(text) - len(collapsed))


def cap_line(lines: Sequence[str], i: int, line_no: int, *, git_header: bool = False) -> str:
    """Truncate a single overlong line (>400 chars) to 280 chars + exact line marker (omp capLine)."""
    line = lines[i]
    if len(line) <= MAX_LINE_CHARS:
        return line
    gap = len(line) - LINE_KEEP_CHARS
    marker = lambda n: f" …[+{n:,} chars: line {line_no}]" if n > 0 else ""
    if not git_header:
        return line[:LINE_KEEP_CHARS] + marker(gap)

    tail = max(len(line) - 256, line.rfind("/"))
    head = max(0, tail - gap)
    mv = _RENAME_MOVE_RE.match(line)
    if mv is not None:
        other_idx = i + (1 if mv.group(1) == "from" else -1)
        if 0 <= other_idx < len(lines):
            other = lines[other_idx]
            last = len(line) - 1
            while last >= head and (last - len(line)) >= -len(other) and line[last] == other[last - len(line)]:
                last -= 1
            prefix = mv.end() - 1
            room = head - prefix - LINE_MARKER_CHARS
            if head <= last < tail and room > 0:
                start = min(max(line.rfind("/", 0, last + 1), last - room + 1), tail - room)
                end = start + room
                return (
                    line[:prefix]
                    + marker(start - prefix)
                    + line[start:end]
                    + marker(tail - end)
                    + line[tail:]
                )
    return line[:head] + marker(gap) + line[tail:]


def is_diff(lines: Sequence[str]) -> bool:
    has_hunk = any(ln.startswith("@@ -") for ln in lines)
    return has_hunk and any(ln.startswith(("diff --git ", "+++ ", "--- a/")) for ln in lines)


def is_grid(lines: Sequence[str]) -> bool:
    """True for ASCII grids/diagrams where subsetting lines destroys meaning (omp isGrid)."""
    rows = [ln for ln in lines if ln.strip()]
    if len(rows) < 10:
        return False
    counts: dict[int, int] = {}
    for ln in rows:
        counts[len(ln)] = counts.get(len(ln), 0) + 1
    mode_len, best = 0, 0
    for length, c in counts.items():
        near = c + counts.get(length - 1, 0) + counts.get(length + 1, 0)
        if near > best:
            best, mode_len = near, length
    if best < len(rows) * 0.60 or mode_len < 8:
        return False
    chars: set[str] = set()
    for ln in rows:
        if abs(len(ln) - mode_len) <= 1:
            for ch in ln:
                if ch != " ":
                    chars.add(ch)
                    if len(chars) > 16:
                        return False
    return True


def collect_hidden_and_collapsed(
    lines: Sequence[str],
    shown: Sequence[bool],
    seen_skip: Sequence[bool],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    hid: list[str] = []
    col: list[str] = []
    h_set: set[str] = set()
    c_set: set[str] = set()
    for i, ln in enumerate(lines):
        if shown[i] or MARKER_RE.match(ln):
            continue
        k = norm_line(ln)
        if len(col) < 500 and len(k) >= WITNESS_CHARS and k not in c_set:
            c_set.add(k)
            col.append(k)
        if len(hid) < 500 and (not seen_skip[i]) and len(k) >= AGAIN_CHARS and k not in h_set:
            h_set.add(k)
            hid.append(k)
        if len(col) >= 500 and len(hid) >= 500:
            break
    return tuple(hid), tuple(col)


def write_spill(text: str, spill_dir: Path | None, source_label: str = "output") -> str | None:
    if spill_dir is None:
        return None
    try:
        spill_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.blake2b(f"{time.time_ns()}:{source_label}:{len(text)}".encode("utf-8"), digest_size=5).hexdigest()
        path = spill_dir / f"fovea-{h}.log"
        tmp = spill_dir / f".fovea-{h}.{os.getpid()}.tmp"
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        return str(path)
    except OSError:
        return None
