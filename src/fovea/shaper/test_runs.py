"""Deterministic CPU-only test & lint output shaper.

Clean port of `oh-my-pi/packages/coding-agent/src/spotlight/shape/test-runs.ts`
with P0 fix: strong failure markers (`AssertionError`, `FAIL`, `ERROR`, `Exception`, `panicked`)
are NEVER suppressed even if the line also contains `PASS` or `Warning`.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

from fovea.shaper.lines import OmpShapeOutput, collect_hidden_and_collapsed, write_spill

TEST_MIN_LINES = 40
TEST_MIN_HIDDEN = 0.30
TEST_BEFORE = 2
TEST_AFTER = 6
TEST_TAIL = 8

_FAIL_SECTION_START_RE = re.compile(r"^=+ (?:FAILURES|ERRORS) =+$|⎯+ Failed Tests|^\s*FAIL\s")
_FAIL_SECTION_END_RE = re.compile(
    r"^=+ (?:short test summary|warnings summary|\d+ (?:passed|failed))|^\s*Test Files\s|^\s*Tests\s+\d+\s+(?:passed|failed|skipped|todo)\b",
    re.IGNORECASE,
)
_FAIL_LINE_RE = re.compile(
    r"[A-Za-z_]*Error\b|\b(?:FAIL(?:ED|URE|S)?|ERRORS?|Errno|Exception|Traceback|assert(?:ion)?|Expected|Received|expected|received|panicked|Timeout|timed out)\b"
    r"|\[E\]|[×✗✕●]|^E\s|^>\s|^\s+at\s|\berror\[E\d+\]|\berror\s+TS\d+:"
    r"|\.(?:dart|py|ts|tsx|js|jsx|rs|go|java|kt|c|cc|cpp):\d+"
    r"|package:\S+\.dart\s+\d+:\d+|The following .* was thrown|Test failed\."
)
_HARD_FAIL_RE = re.compile(
    r"[A-Za-z_]*Error\b|\b(?:FAIL(?:ED|URE|S)?|ERRORS?|Errno|Exception|Traceback|assert(?:ion)?|Expected|Received|panicked|Timeout|timed out)\b"
    r"|\[E\]|[×✗✕●]|^\s+at\s|\berror\[E\d+\]|\berror\s+TS\d+:"
    r"|\.(?:dart|py|ts|tsx|js|jsx|rs|go|java|kt|c|cc|cpp):\d+",
    re.IGNORECASE,
)
_PASS_NOISE_RE = re.compile(r"^\s*[✓√✔]|\bPASS(?:ED)?\b|\bWarning\b")
_SUMMARY_LINE_RE = re.compile(
    r"\b\d+\s+(?:passed|failed|skipped|errors?|xfailed|warnings?|tests?)\b"
    r"|^\s*\d+\s+(?:pass|fail|skip|todo)$|Test Files|^\s*Tests\s+\d|Duration|^=+.*=+$"
    r"|exit code|^\[(?:PASS|FAIL|OK|ERR)\]|^(?:PASS|FAIL)\b|^ok\s+\S+",
    re.IGNORECASE,
)
_KEEP_LINE_RE = re.compile(r"^(?:diff --git|@@|\+\+\+|---)|:\d+:\d+:|^\[exit code|^Command exited with code")


def shape_test_run(
    lines: Sequence[str],
    *,
    first_line: int = 1,
    number_lines: bool = False,
    spill_dir: Path | None = None,
    source_label: str = "test_run",
) -> OmpShapeOutput | None:
    """Fold passing test/lint noise while keeping every failure block, summary, diff, and tail."""
    n = len(lines)
    if n < TEST_MIN_LINES:
        return None
    keep = [False] * n
    in_fail = False
    for i, ln in enumerate(lines):
        if _FAIL_SECTION_START_RE.search(ln):
            in_fail = True
        if _FAIL_SECTION_END_RE.search(ln):
            in_fail = False
        if "short test summary" in ln.lower():
            for k in range(i, n):
                if k > i and re.match(r"^=+ \d+", lines[k - 1]):
                    break
                keep[k] = True
        if in_fail or _KEEP_LINE_RE.search(ln) or _SUMMARY_LINE_RE.search(ln):
            keep[i] = True
        if _FAIL_LINE_RE.search(ln) and (
            _HARD_FAIL_RE.search(ln) is not None or _PASS_NOISE_RE.search(ln) is None
        ):
            for k in range(max(0, i - TEST_BEFORE), min(n, i + TEST_AFTER + 1)):
                keep[k] = True

    for i in range(max(0, n - TEST_TAIL), n):
        keep[i] = True

    hidden = 0
    i = 0
    while i < n:
        if keep[i]:
            i += 1
            continue
        j = i
        while j < n and not keep[j]:
            j += 1
        if j - i > 2:
            hidden += j - i
        i = j
    if hidden < TEST_MIN_HIDDEN * n:
        return None

    raw_text = "\n".join(lines)
    spill_path = write_spill(raw_text, spill_dir, source_label)
    out: list[str] = []
    raw_view: list[str] = []
    line_spans: list[tuple[int, int]] = []
    folded_spans: list[tuple[int, int]] = []
    kept_nums: list[int] = []
    shown = [False] * n

    def _fmt(idx: int) -> str:
        return f"{first_line + idx}|{lines[idx]}" if number_lines else lines[idx]

    i = 0
    while i < n:
        if keep[i]:
            out.append(_fmt(i))
            raw_view.append(lines[i])
            line_spans.append((first_line + i, first_line + i))
            kept_nums.append(first_line + i)
            shown[i] = True
            i += 1
            continue
        j = i
        while j < n and not keep[j]:
            j += 1
        if j - i <= 2:
            for k in range(i, j):
                out.append(_fmt(k))
                raw_view.append(lines[k])
                line_spans.append((first_line + k, first_line + k))
                kept_nums.append(first_line + k)
                shown[k] = True
        else:
            a, b = first_line + i, first_line + j - 1
            marker = f"… [{j - i} lines: {a}-{b}]"
            out.append(marker)
            raw_view.append(marker)
            line_spans.append((a, b))
            folded_spans.append((a, b))
        i = j

    if spill_path:
        out.append(f"[cut: {spill_path}]")

    shaped = "\n".join(out)
    hid_n, col_n = collect_hidden_and_collapsed(lines, shown, [False] * n)
    return OmpShapeOutput(
        shaped_text=shaped,
        in_chars=len(raw_text),
        out_chars=len(shaped),
        kept_lines=len(kept_nums),
        total_lines=n,
        kept_line_numbers=tuple(kept_nums),
        folded_spans=tuple(folded_spans),
        hidden_norms=hid_n,
        collapsed_norms=col_n,
        steps=("tests",),
        spill_path=spill_path,
        used_model=False,
        line_spans=tuple(line_spans),
        raw_view_lines=tuple(raw_view),
    )
