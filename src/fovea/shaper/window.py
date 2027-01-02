"""Neural-first calibrated window shaper.

Clean Python port of `oh-my-pi/packages/coding-agent/src/spotlight/shape/window.ts`
with every verified neural-override and ranking-inversion bug removed:
  - Uses calibrated neural `probs[i]` directly (with raw-logit tie-breaking for saturated `p~1.0`),
    eliminating the `tanh(logit/12)/(len^0.05)` bug that let short low-logit lines beat high-logit lines.
  - Zero lexical `+30/+15` keyword overrides when `calibrated=True` (reserved strictly for BM25 fallback).
  - Preserves exact omp structural invariants: `diffHeaders`, `tableOf`, `labelsOf`, `keepHeadings`
    (Markdown/grep only, never `# Python comment`), `keepCommitHeaders`, `fillSmallGaps`, `foldDividers`,
    `cap_line`, `seen_lines` collapse, and `source_peaks` pairing.
  - Zero silent 2x budget blowups (`_cover_hot_passages` deleted) and zero `uniform` neural suppression
    (high-probability lines are never dropped even if they match a repetitive numeric template).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import numpy as np

from fovea.shaper.lines import (
    AGAIN_CHARS,
    BARE_DELIM_RE,
    DECORATION_RE,
    FRAME_MARKER_CHARS,
    INTENT_LINES,
    LINE_KEEP_CHARS,
    LINE_MARKER_CHARS,
    MARKER_RE,
    MAX_LINE_CHARS,
    SEEN_MARGIN,
    SEEN_RUN,
    SHORT_SEEN_RUN,
    WITNESS_CHARS,
    OmpShapeOutput,
    SourcePeak,
    cap_line,
    collect_hidden_and_collapsed,
    extract_words,
    indent_width,
    norm_line,
    write_spill,
)

_DIFF_META_RE = re.compile(
    r"^(?:index [\da-f]+\.\.[\da-f]+(?: [0-7]{6})?|(?:dis)?similarity index \d{1,3}%"
    r"|(?:new file|deleted file|old|new) mode [0-7]{6}|(?:rename|copy) (?:from|to) .+)$"
)
_HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_LABEL_RE = re.compile(r"^={2,}>? ?[^\s=>]")
_TABLE_RULE_RE = re.compile(r"^\|(?:\s*:?---+:?\s*\|)+$")
_MD_HEADING_RE = re.compile(r"^(#{1,6}) \S")
_COMMIT_RE = re.compile(r"^commit [0-9a-f]{7,40}\b")
_COMMIT_HDR_RE = re.compile(r"^(?:Merge|Author|AuthorDate|Commit|CommitDate|Date):")
_STAT_TOTAL_RE = re.compile(r"^ \d+ files? changed\b")
_DECL_STRUCT_RE = re.compile(r"\b(?:def|fn|func|function|class|struct|interface|trait|enum)\b")

_UNIFORM_LINES = 50
_UNIFORM_SHARE = 0.95
_UNIFORM_SHAPES = 3
_UNIFORM_SHAPE_SHARE = 0.05
_UNIFORM_NEURAL_OVERRIDE_PROB = 0.40


def _bridge_seen_runs(lines: Sequence[str], seen_skip: list[bool], seen_keep: Sequence[bool]) -> None:
    n = len(lines)
    for i in range(1, n - 1):
        if seen_skip[i] or seen_keep[i] or MARKER_RE.match(lines[i]):
            continue
        if seen_skip[i - 1] and seen_skip[i + 1]:
            k = norm_line(lines[i])
            if BARE_DELIM_RE.match(lines[i]) or (len(k) < WITNESS_CHARS and (not k or k.endswith("{"))):
                seen_skip[i] = True


def _table_of(lines: Sequence[str]) -> list[int]:
    n = len(lines)
    table = [-1] * n
    names = -1
    for i, ln in enumerate(lines):
        row = ln.strip()
        if not row.startswith("|"):
            names = -1
        elif i > 0 and _TABLE_RULE_RE.match(row) and lines[i - 1].lstrip().startswith("|"):
            names = i - 1
        elif names >= 0:
            if table[names + 1] != names:
                title = names - 1
                while title >= 0 and not lines[title].strip():
                    title -= 1
                lo = title if (title >= 0 and _MD_HEADING_RE.match(lines[title])) else names
                for k in range(lo, names + 2):
                    table[k] = names
            table[i] = names
    return table


def _table_structure(table: Sequence[int], i: int) -> bool:
    names = table[i]
    return names >= 0 and i <= names + 1


def _diff_headers(lines: Sequence[str], seen_skip: list[bool]) -> list[tuple[int, int] | None] | None:
    first = next((i for i, ln in enumerate(lines) if ln.startswith("diff --git ")), -1)
    if first < 0:
        return None
    n = len(lines)
    headers: list[tuple[int, int] | None] = [None] * n
    cur: tuple[int, int] | None = None
    all_seen = False
    remaining = 0
    for i in range(first, n):
        ln = lines[i]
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
        elif cur is not None and i > cur[1]:
            if ln.startswith("@@ "):
                m = _HUNK_RE.match(ln)
                if m:
                    remaining = int(m.group(1) or 1) + int(m.group(2) or 1)
                else:
                    cur = None
            elif remaining > 0 and (ln.startswith("+") or ln.startswith("-")):
                remaining -= 1
            elif remaining > 0 and (ln.startswith(" ") or ln == ""):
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


def _labels_of(lines: Sequence[str], seen_skip: list[bool]) -> list[int] | None:
    label = -1
    labels: list[int] = []
    for i, ln in enumerate(lines):
        if _LABEL_RE.match(ln):
            label = i
        if label < 0 or not ln.strip():
            labels.append(-1)
            continue
        if not seen_skip[i]:
            seen_skip[label] = False
        labels.append(label)
    return None if label < 0 else labels


def _line_shape(line: str) -> str:
    return re.sub(r"\d+", "N", line)


def _uniform_shape(
    lines: Sequence[str],
    seen_skip: Sequence[bool],
    probs: np.ndarray,
    *,
    calibrated: bool,
) -> dict[str, object] | None:
    counted = [(not seen_skip[i]) and bool(ln.strip()) and (not MARKER_RE.match(ln)) for i, ln in enumerate(lines)]
    open_cnt = sum(1 for c in counted if c)
    if open_cnt < _UNIFORM_LINES:
        return None
    counts: dict[str, int] = {}
    for i, ln in enumerate(lines):
        if counted[i]:
            sh = _line_shape(ln)
            counts[sh] = counts.get(sh, 0) + 1
    shapes: list[str] = []
    covered = 0
    for sh, cnt in sorted(counts.items(), key=lambda kv: -kv[1]):
        if covered >= open_cnt * _UNIFORM_SHARE or len(shapes) >= _UNIFORM_SHAPES or cnt < open_cnt * _UNIFORM_SHAPE_SHARE:
            break
        shapes.append(sh)
        covered += cnt
    if covered < open_cnt * _UNIFORM_SHARE:
        return None
    kept_set = set(shapes)
    is_rep = [counted[i] and (_line_shape(lines[i]) in kept_set) for i in range(len(lines))]
    lo = is_rep.index(True)
    hi = len(is_rep) - 1 - is_rep[::-1].index(True)
    # Never suppress neural or strong local score anomalies (e.g. `status=500` inside `status=200` logs)
    clean_p = np.clip(np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    open_probs = [float(clean_p[i]) for i in range(len(lines)) if counted[i] and i < len(clean_p)]
    med_p = float(np.median(open_probs)) if open_probs else 0.0
    score_hit: list[bool] = []
    for i in range(len(lines)):
        p = float(clean_p[i]) if (counted[i] and i < len(clean_p)) else 0.0
        if calibrated:
            hit = p >= _UNIFORM_NEURAL_OVERRIDE_PROB or (p >= 0.25 and p >= med_p + 0.18)
        else:
            hit = p >= max(0.50, med_p + 0.30)
        score_hit.append(hit)
    differs = [
        (counted[i] and (not is_rep[i]) and lo < i < hi) or score_hit[i]
        for i in range(len(lines))
    ]
    edges = [counted[i] and (i < lo or i > hi) for i in range(len(lines))]
    return {"shapes": shapes, "differs": differs, "edges": edges}


def _intent_boost_mask(lines: Sequence[str], intent: str, table: Sequence[int]) -> tuple[list[bool], list[bool]]:
    """Lexical fallback boost used ONLY when `calibrated=False` (e.g. BM25)."""
    n = len(lines)
    rare = [False] * n
    edge = [False] * n
    words = extract_words(intent)
    if not words:
        return rare, edge
    low_lines = [ln.lower() for ln in lines]
    for w in words:
        hits = [i for i, ln in enumerate(low_lines) if w in ln and not _table_structure(table, i)]
        if not hits:
            continue
        if len(hits) <= INTENT_LINES:
            for i in hits:
                rare[i] = True
        else:
            edge[hits[0]] = True
            edge[hits[-1]] = True
    return rare, edge


def _neighborhood(lines: Sequence[str], i: int, reach: int) -> tuple[int, int]:
    if reach <= 0:
        return i, i
    n = len(lines)
    lo = max(0, i - reach)
    hi = min(n - 1, i + reach)
    while lo > 0 and BARE_DELIM_RE.match(lines[lo]):
        lo -= 1
    while hi + 1 < n and BARE_DELIM_RE.match(lines[hi]):
        hi += 1
    return lo, hi


def _passage_unit(
    lo: int,
    hi: int,
    table: Sequence[int],
    diff_hdrs: Sequence[tuple[int, int] | None] | None,
    labels: Sequence[int] | None,
) -> list[int]:
    unit: list[int] = []
    if labels is not None:
        lbl = -1
        for j in range(lo, hi + 1):
            if labels[j] >= 0:
                lbl = labels[j]
                break
        if 0 <= lbl < lo:
            unit.append(lbl)
    if diff_hdrs is not None:
        first_h = diff_hdrs[lo]
        if first_h is not None:
            for j in range(first_h[0], min(lo, first_h[1] + 1)):
                if j not in unit:
                    unit.append(j)
        last_h = diff_hdrs[hi]
        if last_h is not None and last_h[1] > hi:
            hi = last_h[1]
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
        if j not in unit:
            unit.append(j)
    return unit


def _keep_headings(lines: Sequence[str], kept: list[bool], seen_skip: Sequence[bool], *, is_markdown: bool) -> None:
    if not is_markdown:
        return
    open_hdrs: list[tuple[int, int]] = []
    for i, ln in enumerate(lines):
        m = _MD_HEADING_RE.match(ln)
        if m:
            lvl = len(m.group(1))
            while open_hdrs and open_hdrs[-1][1] >= lvl:
                open_hdrs.pop()
        if kept[i] and ln.strip():
            for h_idx, _ in open_hdrs:
                if not seen_skip[h_idx]:
                    kept[h_idx] = True
        if m:
            open_hdrs.append((i, len(m.group(1))))


def _keep_commit_headers(lines: Sequence[str], kept: list[bool], seen_skip: list[bool], labels: Sequence[int] | None) -> None:
    header = -1
    pulled = -1
    n = len(lines)
    for i, ln in enumerate(lines):
        is_end = bool(_COMMIT_RE.match(ln)) or (labels is not None and labels[i] == i)
        if is_end:
            header = i if _COMMIT_RE.match(ln) else -1
            continue
        if header < 0 or header == pulled or not ln.strip() or not kept[i]:
            continue
        h = header
        while h < n and (h == header or _COMMIT_HDR_RE.match(lines[h])):
            seen_skip[h] = False
            kept[h] = True
            h += 1
        while h < n and not lines[h].strip():
            h += 1
        if labels is not None and h < n and labels[h] == h:
            continue
        if h < n and not _COMMIT_RE.match(lines[h]):
            seen_skip[h] = False
            kept[h] = True
        for end in range(h + 1, n):
            if bool(_COMMIT_RE.match(lines[end])) or (labels is not None and labels[end] == end):
                break
            if _STAT_TOTAL_RE.match(lines[end]):
                seen_skip[end] = False
                kept[end] = True
                break
        pulled = header


def _fold_dividers(lines: Sequence[str], kept: list[bool], why_tag: list[str]) -> None:
    n = len(lines)
    i = 0
    while i < n:
        if not kept[i]:
            i += 1
            continue
        j = i
        only_deco = True
        while j < n and kept[j]:
            if why_tag[j] == "s" or not DECORATION_RE.match(lines[j].strip()):
                only_deco = False
            j += 1
        if only_deco:
            for k in range(i, j):
                kept[k] = False
                why_tag[k] = "b"
        i = j


def _wrote_seen_mask(lines: Sequence[str], wrote_text: str, min_run: int) -> list[bool]:
    """Identify runs of lines matching consecutive normalized pairs from `wrote_text` (omp `CallCuts.wrote`)."""
    n = len(lines)
    mask = [False] * n
    if not wrote_text or n < min_run:
        return mask
    w_lines = wrote_text.replace("\\n", "\n").split("\n")
    w_norms = [norm_line(ln) for ln in w_lines]
    w_pairs = {(w_norms[i], w_norms[i + 1]) for i in range(len(w_norms) - 1) if w_norms[i] or w_norms[i + 1]}
    if not w_pairs:
        return mask
    norms = [norm_line(ln) for ln in lines]
    i = 0
    while i < n - 1:
        if not (norms[i] or norms[i + 1]) or (norms[i], norms[i + 1]) not in w_pairs:
            i += 1
            continue
        j = i + 1
        while j < n - 1 and (norms[j] or norms[j + 1]) and (norms[j], norms[j + 1]) in w_pairs:
            j += 1
        if (j - i + 1) >= min_run and any(len(norms[k]) >= WITNESS_CHARS for k in range(i, j + 1)):
            for k in range(i, j + 1):
                mask[k] = True
        i = j + 1
    return mask


def collapse_short_seen(
    lines: Sequence[str],
    *,
    seen_lines: set[int] | None = None,
    wrote_text: str = "",
    first_line: int = 1,
    number_lines: bool = False,
    is_read: bool = False,
    min_run: int = SHORT_SEEN_RUN,
) -> OmpShapeOutput:
    """0-ms CPU seen-only collapse for short outputs (`omp/shape/shape.ts` `short` mode)."""
    n = len(lines)
    raw_text = "\n".join(lines)
    in_chars = len(raw_text)
    if n == 0:
        return OmpShapeOutput("", 0, 0, 0, 0, steps=("none",), used_model=False)

    seen_keep = [False] * n
    if not is_read:
        for i in range(n - 1, -1, -1):
            if lines[i].strip() and not MARKER_RE.match(lines[i]):
                seen_keep[i] = True
                break

    seen_set = seen_lines or set()
    wrote_mask = _wrote_seen_mask(lines, wrote_text, min_run=min_run) if wrote_text else [False] * n
    raw_seen = [
        (not seen_keep[i])
        and (not MARKER_RE.match(lines[i]))
        and (((first_line + i) in seen_set) or wrote_mask[i])
        for i in range(n)
    ]
    seen_skip = [False] * n
    i = 0
    while i < n:
        if not raw_seen[i]:
            i += 1
            continue
        j = i
        while j < n and raw_seen[j]:
            j += 1
        if j - i >= min_run and sum(len(lines[k]) + 1 for k in range(i, j)) >= 20 + SEEN_MARGIN:
            for k in range(i, j):
                seen_skip[k] = True
        i = j
    _bridge_seen_runs(lines, seen_skip, seen_keep)
    if is_read and all(seen_skip[i] or not lines[i].strip() for i in range(n)):
        seen_skip = [False] * n
    if not any(seen_skip):
        rendered = "\n".join(f"{first_line + idx}|{ln}" for idx, ln in enumerate(lines)) if number_lines else raw_text
        return OmpShapeOutput(
            shaped_text=rendered,
            in_chars=in_chars,
            out_chars=len(rendered),
            kept_lines=n,
            total_lines=n,
            kept_line_numbers=tuple(range(first_line, first_line + n)),
            steps=("none",),
            used_model=False,
        )

    kept = [not s for s in seen_skip]
    out_lines: list[str] = []
    kept_nums: list[int] = []
    i = 0
    while i < n:
        if kept[i]:
            ln_no = first_line + i
            out_lines.append(f"{ln_no}|{lines[i]}" if number_lines else lines[i])
            kept_nums.append(ln_no)
            i += 1
            continue
        j = i
        while j < n and not kept[j]:
            j += 1
        a1, b1 = first_line + i, first_line + j - 1
        out_lines.append(f"↺ [{a1}-{b1}]" if a1 != b1 else f"↺ [{a1}]")
        i = j

    shaped = "\n".join(out_lines)
    hid_n, col_n = collect_hidden_and_collapsed(lines, kept, seen_skip)
    return OmpShapeOutput(
        shaped_text=shaped,
        in_chars=in_chars,
        out_chars=len(shaped),
        kept_lines=len(kept_nums),
        total_lines=n,
        kept_line_numbers=tuple(kept_nums),
        hidden_norms=hid_n,
        collapsed_norms=col_n,
        steps=("seen",),
        used_model=False,
    )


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
    is_markdown: bool = False,
    spill_dir: Path | None = None,
    source_label: str = "output",
    number_lines: bool = False,
    first_line: int = 1,
    seen_lines: set[int] | None = None,
    wrote_text: str = "",
    prior_steps: tuple[str, ...] = (),
    line_spans: Sequence[tuple[int, int]] | None = None,
    named_lines: set[int] | None = None,
    source_peaks: Sequence[SourcePeak] | None = None,
    existing_spill_path: str | None = None,
    calibrated: bool = True,
    rank_scores: np.ndarray | None = None,
) -> OmpShapeOutput:
    """Select the highest-value lines within `budget_chars` in original order with omp safety guards."""
    n = len(lines)
    probs = np.clip(np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    if rank_scores is not None:
        rank_scores = np.nan_to_num(np.asarray(rank_scores, dtype=np.float64), nan=-10.0, posinf=30.0, neginf=-30.0)
    raw_text = "\n".join(lines)
    in_chars = len(raw_text)
    spans = (
        list(line_spans)
        if (line_spans is not None and len(line_spans) == n)
        else [(first_line + i, first_line + i) for i in range(n)]
    )

    def _fmt_kept(idx: int, body: str) -> str:
        if not number_lines:
            return body
        a, b = spans[idx]
        if a != b or MARKER_RE.match(lines[idx]):
            return body
        return f"{a}|{body}"

    if n == 0:
        return OmpShapeOutput(
            shaped_text="",
            in_chars=0,
            out_chars=0,
            kept_lines=0,
            total_lines=0,
            steps=prior_steps or ("none",),
            spill_path=existing_spill_path,
            used_model=True,
        )

    widths = [LINE_KEEP_CHARS + LINE_MARKER_CHARS if len(ln) > MAX_LINE_CHARS else len(ln) for ln in lines]

    # 1. Seen-line collapse (runs >= SEEN_RUN saving >= SEEN_MARGIN; last non-blank command line never seen-collapsed)
    seen_keep = [False] * n
    if not is_read:
        for i in range(n - 1, -1, -1):
            if lines[i].strip() and not MARKER_RE.match(lines[i]):
                seen_keep[i] = True
                break

    seen_set = seen_lines or set()
    wrote_mask = _wrote_seen_mask(lines, wrote_text, min_run=SEEN_RUN) if (wrote_text and not is_read) else [False] * n
    raw_seen = [
        (not seen_keep[i])
        and (not MARKER_RE.match(lines[i]))
        and (spans[i][0] == spans[i][1])
        and ((spans[i][0] in seen_set) or wrote_mask[i])
        for i in range(n)
    ]
    seen_skip = [False] * n
    i = 0
    while i < n:
        if not raw_seen[i]:
            i += 1
            continue
        j = i
        while j < n and raw_seen[j]:
            j += 1
        if j - i >= SEEN_RUN and sum(widths[k] + 1 for k in range(i, j)) >= 20 + SEEN_MARGIN:
            for k in range(i, j):
                seen_skip[k] = True
        i = j
    _bridge_seen_runs(lines, seen_skip, seen_keep)
    if is_read and all(seen_skip[i] or not lines[i].strip() for i in range(n)):
        seen_skip = [False] * n

    diff_hdrs = _diff_headers(lines, seen_skip)
    labels = None if is_read else _labels_of(lines, seen_skip)
    table = _table_of(lines)

    shown_est = sum(widths[i] + 1 for i in range(n) if not seen_skip[i])
    if shown_est <= budget_chars and not any(seen_skip) and not any(len(ln) > MAX_LINE_CHARS for ln in lines):
        out_fast = [_fmt_kept(i, lines[i]) for i in range(n)]
        if existing_spill_path and any(s in ("tests", "dump") for s in prior_steps) and not (
            out_fast and out_fast[0].startswith("[display only:") and existing_spill_path in out_fast[0]
        ):
            out_fast.append(f"[cut: {existing_spill_path}]")
        rendered = "\n".join(out_fast)
        kept_nums_fast = tuple(spans[i][0] for i in range(n) if spans[i][0] == spans[i][1])
        return OmpShapeOutput(
            shaped_text=rendered,
            in_chars=in_chars,
            out_chars=len(rendered),
            kept_lines=len(kept_nums_fast),
            total_lines=n,
            kept_line_numbers=kept_nums_fast,
            steps=prior_steps or ("none",),
            spill_path=existing_spill_path,
            used_model=True,
        )

    # When already under budget, keep every non-seen line verbatim (only collapsing seen runs & capping >400-char lines)
    if shown_est <= budget_chars:
        kept = [not s for s in seen_skip]
        uniform = None
        u_differs = [False] * n
    else:
        is_post_fold = any(s in ("outline", "docs") for s in prior_steps)
        uniform = (
            None
            if (is_read or source_peaks or ("tests" in prior_steps))
            else _uniform_shape(lines, seen_skip, probs, calibrated=calibrated)
        )
        u_differs = uniform["differs"] if uniform else [False] * n  # type: ignore[assignment]
        u_edges: list[bool] = uniform["edges"] if uniform else [False] * n  # type: ignore[assignment]

        # 2. Pure neural-first priority (zero +30/+15 lexical overrides when calibrated=True; zero tanh(logit/12) inversion!)
        rare_asked, edge_asked = ([False] * n, [False] * n) if calibrated else _intent_boost_mask(lines, intent, table)
        named_set = named_lines or set()
        use_rank = rank_scores is not None and len(rank_scores) == n

        scorable_idx = [
            i
            for i in range(n)
            if (not seen_skip[i])
            and lines[i].strip()
            and (not BARE_DELIM_RE.match(lines[i]))
            and (not _table_structure(table, i))
            and (not (is_post_fold and MARKER_RE.match(lines[i])))
        ]

        # Build strict monotone neural score: calibrated probability in [0, 1] + tiny logit tie-break when saturated
        priority: list[tuple[float, float]] = [(-1.0, -1e9)] * n
        for i in scorable_idx:
            p_val = float(probs[i]) if i < len(probs) else 0.0
            l_val = float(rank_scores[i]) if use_rank else p_val
            is_named_body = spans[i][0] == spans[i][1] and (spans[i][0] in named_set)
            is_struct_hdr = is_post_fold and (
                bool(_MD_HEADING_RE.match(lines[i]))
                or (bool(_DECL_STRUCT_RE.search(lines[i])) and indent_width(lines[i]) <= 4)
            )
            if calibrated:
                if u_differs[i] or seen_keep[i]:
                    tier = 30.0
                elif is_named_body:
                    tier = 20.0
                elif is_struct_hdr or u_edges[i] or (not is_post_fold and MARKER_RE.match(lines[i]) and len(lines[i]) < 200):
                    tier = 10.0
                else:
                    tier = 0.0
            else:
                if rare_asked[i] or u_differs[i] or seen_keep[i]:
                    tier = 30.0
                elif is_named_body:
                    tier = 20.0
                elif edge_asked[i]:
                    tier = 15.0
                elif is_struct_hdr or u_edges[i] or (not is_post_fold and MARKER_RE.match(lines[i]) and len(lines[i]) < 200):
                    tier = 10.0
                else:
                    tier = 0.0
            priority[i] = (tier + p_val, l_val)

        kept = [False] * n
        why_tag = ["r" if seen_skip[i] else "b" for i in range(n)]
        used = 0

        def _take(idx: int, tag: str) -> None:
            nonlocal used
            if not kept[idx] and not seen_skip[idx]:
                kept[idx] = True
                why_tag[idx] = tag
                used += widths[idx] + 1

        def _hidden_cost(unit: Sequence[int]) -> int:
            return sum(widths[j] + 1 for j in unit if not kept[j] and not seen_skip[j])

        open_idx = [i for i in range(n) if not seen_skip[i]]
        frame_budget = int(budget_chars * 0.45) if (labels or diff_hdrs) else int(budget_chars * 0.35)
        for i in [*reversed(open_idx[-tail:] if tail > 0 else []), *(open_idx[:head] if head > 0 else [])]:
            unit = _passage_unit(i, i, table, diff_hdrs, labels)
            if used + _hidden_cost(unit) <= max(frame_budget, 200):
                for j in unit:
                    _take(j, "s")
        for i in range(n):
            if seen_keep[i]:
                _take(i, "s")

        # Reserve source_peaks paired with enclosing declaration signature when windowing an outline
        if source_peaks:
            for pk in sorted(source_peaks, key=lambda p: -p.score):
                if not (0 <= pk.line < n) or seen_skip[pk.line]:
                    continue
                lo_p, hi_p = max(0, pk.line - 1), min(n - 1, pk.line + 1)
                unit = sorted(set(range(max(0, pk.head), min(n, pk.head_end + 1))) | set(range(lo_p, hi_p + 1)))
                if used + _hidden_cost(unit) <= budget_chars:
                    for j in unit:
                        _take(j, "a" if j == pk.line else ("s" if pk.head <= j <= pk.head_end else "c"))

        if uniform:
            candidates = [
                i for i in scorable_idx if not kept[i] and (rare_asked[i] or u_differs[i] or u_edges[i] or MARKER_RE.match(lines[i]))
            ]
            eff_ctx = 0
        else:
            candidates = [i for i in scorable_idx if not kept[i]]
            eff_ctx = ctx

        candidates.sort(key=lambda i: (-priority[i][0], -priority[i][1], i))

        for i in candidates:
            if kept[i]:
                continue
            lo, hi = _neighborhood(lines, i, eff_ctx)
            unit = _passage_unit(lo, hi, table, diff_hdrs, labels)
            cost = _hidden_cost(unit)
            if used + cost > budget_chars:
                unit = _passage_unit(i, i, table, diff_hdrs, labels)
                cost = _hidden_cost(unit)
                if used + cost > budget_chars:
                    continue
            for j in unit:
                _take(j, "a" if j == i else ("s" if _table_structure(table, j) else "c"))
            if used >= budget_chars:
                break

        # Post-selection structural preservation (strictly bounded, never bloats output)
        eff_markdown = is_markdown or any(s == "docs" for s in prior_steps)
        _keep_headings(lines, kept, seen_skip, is_markdown=eff_markdown)
        if not is_read:
            _keep_commit_headers(lines, kept, seen_skip, labels)

        if is_post_fold:
            for i in range(n):
                if kept[i] and MARKER_RE.match(lines[i]) and (i == 0 or not kept[i - 1]):
                    kept[i] = False

        # Fill 1-2 line hidden gaps cheaper than a marker (never resurrect seen_skip runs or fold markers)
        i = 1
        while i < n - 1:
            if kept[i] or seen_skip[i] or not kept[i - 1] or (is_post_fold and MARKER_RE.match(lines[i])):
                i += 1
                continue
            j = i
            while j < n and j - i < 2 and (not kept[j]) and (not seen_skip[j]) and not (is_post_fold and MARKER_RE.match(lines[j])):
                j += 1
            if j < n and kept[j] and sum(widths[k] + 1 for k in range(i, j)) <= FRAME_MARKER_CHARS:
                for k in range(i, j):
                    kept[k] = True
                    why_tag[k] = "c"
            i = j

        if not uniform and not is_post_fold:
            _fold_dividers(lines, kept, why_tag)

    # Render output lines + exact markers
    out_lines: list[str] = []
    kept_nums: list[int] = []
    folded_spans: list[tuple[int, int]] = []
    hidden_cnt = 0
    omitted_seen = 0
    i = 0
    while i < n:
        if kept[i]:
            ln_no = spans[i][0]
            git_hdr = diff_hdrs is not None and diff_hdrs[i] is not None and i <= diff_hdrs[i][1]
            body = cap_line(lines, i, ln_no, git_header=git_hdr) if len(lines[i]) > MAX_LINE_CHARS else lines[i]
            out_lines.append(_fmt_kept(i, body))
            if spans[i][0] == spans[i][1]:
                kept_nums.append(spans[i][0])
            i += 1
            continue
        j = i
        while j < n and not kept[j]:
            j += 1
        a1, b1 = spans[i][0], spans[j - 1][1]
        if all(seen_skip[k] for k in range(i, j)):
            out_lines.append(f"↺ [{a1}-{b1}]" if a1 != b1 else f"↺ [{a1}]")
            omitted_seen += j - i
        else:
            out_lines.append(f"… [{a1}-{b1}]" if a1 != b1 else f"… [{a1}]")
            folded_spans.append((a1, b1))
            hidden_cnt += j - i
        i = j

    if uniform:
        shapes_list: list[str] = uniform["shapes"]  # type: ignore[assignment]
        hidden_by = {s: 0 for s in shapes_list}
        for idx_u in range(n):
            if (not kept[idx_u]) and (not seen_skip[idx_u]) and lines[idx_u].strip() and not MARKER_RE.match(lines[idx_u]):
                sh = _line_shape(lines[idx_u])
                if sh in hidden_by:
                    hidden_by[sh] += 1
        listed = [f'{cnt:,} match "{sh[:160]}"' for sh, cnt in hidden_by.items() if cnt > 0]
        if listed:
            n_diff = sum(1 for d in u_differs if d)
            n_diff_hid = sum(1 for idx_u, d in enumerate(u_differs) if d and not kept[idx_u])
            diff_note = (
                "none differ"
                if n_diff == 0
                else f"{n_diff} differ ({'all shown' if n_diff_hid == 0 else f'{n_diff_hid} hidden'})"
            )
            out_lines.append(f"[uniform: {', '.join(listed)} (N: number); {diff_note}]")

    has_prior_folds = any(s in ("tests", "dump") for s in prior_steps)
    spill_path = existing_spill_path
    if spill_path is None and (hidden_cnt > 0 or omitted_seen > 0):
        spill_path = write_spill(raw_text, spill_dir, source_label)
    if spill_path and (hidden_cnt > 0 or omitted_seen > 0 or has_prior_folds) and not (
        out_lines and out_lines[0].startswith("[display only:") and spill_path in out_lines[0]
    ):
        out_lines.append(f"[cut: {spill_path}]")

    steps_out = list(prior_steps)
    if hidden_cnt > 0 and "window" not in steps_out:
        steps_out.append("window")
    if omitted_seen > 0 and "seen" not in steps_out:
        steps_out.append("seen")
    if not steps_out:
        steps_out.append("none")

    shaped = "\n".join(out_lines)
    hid_n, col_n = collect_hidden_and_collapsed(lines, kept, seen_skip)
    return OmpShapeOutput(
        shaped_text=shaped,
        in_chars=in_chars,
        out_chars=len(shaped),
        kept_lines=len(kept_nums),
        total_lines=n,
        kept_line_numbers=tuple(kept_nums),
        folded_spans=tuple(folded_spans),
        hidden_norms=hid_n,
        collapsed_norms=col_n,
        steps=tuple(steps_out),
        spill_path=spill_path,
        used_model=True,
    )
