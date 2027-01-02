"""Neural-first whole-file code outlining and Markdown section folding.

Clean port of `oh-my-pi/packages/coding-agent/src/spotlight/shape/{outline,docs}.ts`
with three neural-first fixes:
  1. `outline_source` distinguishes current-call `query_names` (unconditional `2.0` open) from
     session-history `conversation_names` (gentle `+0.10` tie-breaker only, never starving neural blocks).
  2. `_span_shares` enforces an absolute confidence floor (`top_prob >= 0.15`) so flat irrelevant files
     do not stretch `0.03` noise to `1.0` and force-open blocks.
  3. `fold_markdown_doc` follows exact `omp/shape/docs.ts:51`: when neural scores exist, purely neural
     `span_shares >= KEEP_CUT` decides which sections open; heading-word matching is ONLY the unscored fallback.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from fovea.shaper.lines import (
    BARE_DELIM_RE,
    OmpShapeOutput,
    SourcePeak,
    collect_hidden_and_collapsed,
    extract_words,
    indent_width,
)

OUTLINE_MIN_LINES = 180
OUTLINE_TARGET_SHARE = 0.20
OUTLINE_KEEP_SHARE = 0.20
OUTLINE_MIN_FOLD = 6
OUTLINE_KEEP_CUT = 0.50
OUTLINE_OPEN_ALWAYS = 200
OUTLINE_MIN_HIDDEN = 0.20
OUTLINE_HOT_REACH = 10
OUTLINE_MIN_PROB_FLOOR = 0.15

DOC_MIN_LINES = 80
DOC_MIN_BODY = 4
DOC_KEEP_CUT = 0.50

_BLOCK_NAME_RE = re.compile(
    r"(?:async\s+def|def|class|fn|func|function\*?|struct|interface|trait|enum|type|const|let|var)\s+([A-Za-z_$][\w$]*)"
    r"|([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\("
    r"|([A-Za-z_$][\w$]*)\s*[:=]\s*(?:async\s*)?(?:\(|function)"
)
_DECL_KW_RE = re.compile(r"\b(?:def|fn|func|function|class|struct|interface|trait|enum)\b")
_CTRL_HEAD_RE = re.compile(
    r"^(?:\}\s*)?(?:if|for|while|switch|catch|with|match|else|elif|except|return|throw|raise|yield|case)\b"
)
_CLOSING_SIG_RE = re.compile(r"^\s*(?:[)\]]|\{\s*$)")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+\S")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


@dataclass
class _Signature:
    frm: int
    to: int
    end: int
    parent: "_Signature | None" = None


@dataclass
class _FoldBlock:
    head: int
    frm: int
    to: int
    name: str
    children: list["_FoldBlock"] = field(default_factory=list)

    @property
    def size(self) -> int:
        return self.to - self.frm + 1

    @property
    def is_container(self) -> bool:
        return bool(self.children)


def _signature_start(lines: Sequence[str], ind: Sequence[int], head: int) -> int:
    if not _CLOSING_SIG_RE.match(lines[head]) or _BLOCK_NAME_RE.search(lines[head]):
        return head
    for k in range(head - 1, max(-1, head - 21), -1):
        if not lines[k].strip() or ind[k] > ind[head]:
            continue
        if ind[k] < ind[head]:
            break
        if _BLOCK_NAME_RE.search(lines[k]):
            return k
        if not re.match(r"^\s*[)\]]", lines[k]):
            break
    return head


def _fold_blocks(lines: Sequence[str]) -> tuple[list[_FoldBlock], list[_Signature]]:
    n = len(lines)
    blank = [not ln.strip() for ln in lines]
    ind = [indent_width(ln) for ln in lines]
    signatures: list[_Signature] = []

    def _build(lo: int, hi: int, parent_ind: int, parent: _Signature | None) -> list[_FoldBlock]:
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
            first = lines[j].strip()
            dm = re.match(r'^[rRuUbB]{0,2}("""|\'\'\')', first)
            if dm:
                quote = dm.group(1)
                close = j
                if first.find(quote) == first.rfind(quote):
                    close = j + 1
                    while close < end and quote not in lines[close]:
                        close += 1
                body_from = (close + 1) if (close - j + 1 <= 3) else (j + 1)
            start = _signature_start(lines, ind, i)
            header = lines[start].lstrip()
            is_ctrl = bool(_CTRL_HEAD_RE.match(header))
            nm_m = None if is_ctrl else _BLOCK_NAME_RE.search(lines[start])
            name = next((g for g in (nm_m.groups() if nm_m else ()) if g), "")
            is_decl = (not is_ctrl) and (bool(_DECL_KW_RE.search(header)) or "(" in header or "=>" in header)
            owner = parent
            if name and is_decl:
                owner = _Signature(frm=start, to=i, end=end, parent=parent)
                signatures.append(owner)
            children = _build(body_from, end, ind[i] + 1, owner)
            if end - body_from + 1 >= OUTLINE_MIN_FOLD:
                out.append(_FoldBlock(head=i, frm=body_from, to=end, name=name, children=children))
            else:
                out.extend(children)
            i = end + 1
        return out

    return _build(0, n - 1, 0, None), signatures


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
    found = signatures[lo - 1] if lo > 0 else None
    while found is not None and line > found.end:
        found = found.parent
    return found


def _span_shares(probs: np.ndarray, spans: Sequence[tuple[int, int]], *, min_floor: float = OUTLINE_MIN_PROB_FLOOR) -> list[float]:
    clean = np.clip(np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    n = len(clean)
    bests: list[float] = []
    for lo, hi in spans:
        a = max(0, lo)
        b = min(n - 1, hi)
        bests.append(float(np.max(clean[a : b + 1])) if a <= b else 0.0)
    top = max(bests) if bests else 0.0
    if not (top >= min_floor):
        return [0.0 for _ in bests]
    return [m / top for m in bests]


def _hot_run(lines: Sequence[str], probs: np.ndarray, blk: _FoldBlock) -> tuple[int, int] | None:
    if blk.to < blk.frm or len(probs) == 0:
        return None
    sub = np.clip(np.nan_to_num(np.asarray(probs[blk.frm : blk.to + 1], dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    if sub.size == 0 or not (float(np.max(sub)) >= OUTLINE_MIN_PROB_FLOOR):
        return None
    hot = blk.frm + int(np.argmax(sub))
    lo = hot
    while lo > max(blk.frm, hot - OUTLINE_HOT_REACH) and lines[lo - 1].strip():
        lo -= 1
    hi = hot
    while hi < min(blk.to, hot + OUTLINE_HOT_REACH) and lines[hi + 1].strip():
        hi += 1
    return lo, hi


def outline_source(
    lines: Sequence[str],
    probs: np.ndarray,
    *,
    conversation_names: set[str] | None = None,
    query_names: set[str] | None = None,
    first_line: int = 1,
    number_lines: bool = False,
    min_window: int = OUTLINE_MIN_LINES,
    keep_share: float = OUTLINE_KEEP_SHARE,
    keep_cut: float = OUTLINE_KEEP_CUT,
) -> OmpShapeOutput | None:
    """Keep declaration skeleton, open current-query named bodies + neural-ranked bodies & peaks."""
    n = len(lines)
    if n < min_window:
        return None
    roots, signatures = _fold_blocks(lines)
    if not roots:
        return None

    folded: list[_FoldBlock] = list(roots)
    visible = n - sum(b.size - 1 for b in roots)
    target = OUTLINE_TARGET_SHARE * n

    next_folded: list[_FoldBlock] = []
    for b in folded:
        if b.is_container and len(b.children) >= 2 and b.size >= 30:
            visible += (b.size - 1) - sum(c.size - 1 for c in b.children)
            next_folded.extend(b.children)
        else:
            next_folded.append(b)
    folded = next_folded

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
    clean_probs = np.clip(np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    q_names = query_names or set()
    h_names = conversation_names or set()
    shares = _span_shares(clean_probs, [(b.head, b.to) for b in leaves])
    blk_score: dict[int, float] = {}
    named_ids: set[int] = set()
    for idx_b, b in enumerate(leaves):
        s_val = shares[idx_b]
        if len(b.name) >= 4 and b.name in q_names:
            blk_score[id(b)] = 2.0 + s_val
            named_ids.add(id(b))
        elif len(b.name) >= 4 and b.name in h_names and s_val > 0.0:
            # Gentle tie-breaker for session history; never overrides neural top blocks
            blk_score[id(b)] = min(1.05, s_val + 0.10)
        else:
            blk_score[id(b)] = s_val

    budget = max(24, int(keep_share * n))
    named_budget = max(budget, min(int(0.30 * n), 140))
    why = ["s"] * n
    for b in leaves:
        for i in range(b.frm, b.to + 1):
            why[i] = "f"
    kept_extra = 0

    def _reveal(lo: int, hi: int, reason: str) -> None:
        nonlocal kept_extra
        for i in range(max(0, lo), min(n, hi + 1)):
            if why[i] == "f":
                why[i] = reason
                kept_extra += 1

    ranked = sorted(leaves, key=lambda b: (-blk_score[id(b)], b.frm))

    # 1. Open bodies explicitly named in the CURRENT query
    for b in ranked:
        if id(b) not in named_ids:
            break
        if kept_extra + b.size <= named_budget:
            _reveal(b.frm, b.to, "n")
        else:
            _reveal(b.frm, min(b.to, b.frm + 8), "n")
            hr = _hot_run(lines, clean_probs, b)
            if hr is not None:
                _reveal(hr[0], hr[1], "n")

    # 2. Rescue top neural peaks with enclosing signature (strictly gated by OUTLINE_MIN_PROB_FLOOR)
    top_prob = float(np.max(clean_probs)) if n > 0 else 0.0
    peak_centers: list[int] = []
    if top_prob >= OUTLINE_MIN_PROB_FLOOR:
        peak_thresh = max(OUTLINE_MIN_PROB_FLOOR, top_prob * 0.72)
        for raw_i in np.argsort(-clean_probs):
            i = int(raw_i)
            if float(clean_probs[i]) < peak_thresh and len(peak_centers) >= 2:
                break
            if float(clean_probs[i]) < OUTLINE_MIN_PROB_FLOOR:
                break
            if not lines[i].strip() or BARE_DELIM_RE.match(lines[i]):
                continue
            if any(abs(i - p) <= 3 for p in peak_centers):
                continue
            sig = _enclosing_signature(signatures, i)
            s_lo, s_hi = (sig.frm, sig.to) if sig else (i, i)
            lo, hi = max(0, i - 2), min(n - 1, i + 2)
            cost = sum(1 for k in range(s_lo, s_hi + 1) if why[k] == "f")
            cost += sum(1 for k in range(lo, hi + 1) if (k < s_lo or k > s_hi) and why[k] == "f")
            if kept_extra + cost > budget:
                continue
            if sig:
                _reveal(s_lo, s_hi, "s")
            _reveal(lo, hi, "c")
            if why[i] == "c":
                why[i] = "a"
            peak_centers.append(i)
            if len(peak_centers) >= 5:
                break

    raw_peaks: list[SourcePeak] = []
    for p_idx in peak_centers:
        sig = _enclosing_signature(signatures, p_idx)
        raw_peaks.append(
            SourcePeak(
                line=p_idx,
                head=sig.frm if sig else p_idx,
                head_end=sig.to if sig else p_idx,
                score=float(clean_probs[p_idx]),
            )
        )

    # 3. Open top neural-ranked unnamed bodies (>= keep_cut share of best block)
    for b in ranked:
        if id(b) in named_ids:
            continue
        if blk_score[id(b)] < keep_cut:
            break
        cost = sum(1 for i in range(b.frm, b.to + 1) if why[i] == "f")
        if kept_extra + cost > budget:
            continue
        _reveal(b.frm, b.to, "a")

    # 4. If best unnamed body exceeded budget, show its hot_run around neural peak
    best_unnamed = next((b for b in ranked if id(b) not in named_ids), None)
    if best_unnamed is not None and best_unnamed.size > budget and blk_score[id(best_unnamed)] >= keep_cut:
        hr = _hot_run(lines, clean_probs, best_unnamed)
        if hr is not None:
            hr_cost = sum(1 for i in range(hr[0], hr[1] + 1) if why[i] == "f")
            if kept_extra + hr_cost <= budget + 24:
                _reveal(hr[0], hr[1], "a")

    # Collect fold spans (>=2 contiguous hidden lines)
    folds: list[tuple[int, int]] = []
    hidden_count = 0
    i = 0
    while i < n:
        if why[i] != "f":
            i += 1
            continue
        j = i
        while j < n and why[j] == "f":
            j += 1
        if j - i < 2:
            why[i] = "c"
        else:
            folds.append((i, j - 1))
            hidden_count += j - i
        i = j

    if not folds or hidden_count < OUTLINE_MIN_HIDDEN * n:
        return None

    return _render_folded_view(
        lines,
        why,
        folds,
        first_line=first_line,
        number_lines=number_lines,
        step="outline",
        raw_peaks=raw_peaks,
    )


def fold_markdown_doc(
    lines: Sequence[str],
    probs: np.ndarray | None,
    *,
    conversation_names: set[str] | None = None,
    intent_words: set[str] | None = None,
    first_line: int = 1,
    number_lines: bool = False,
    min_lines: int = DOC_MIN_LINES,
    keep_cut: float = DOC_KEEP_CUT,
) -> OmpShapeOutput | None:
    """Keep all Markdown headings and fold low-ranked sections (omp docs.ts semantics)."""
    n = len(lines)
    if n < min_lines:
        return None

    heads: list[int] = []
    fence_char = ""
    fence_len = 0
    for i, ln in enumerate(lines):
        fm = _FENCE_RE.match(ln)
        if fm:
            tok = fm.group(1)
            if not fence_char:
                fence_char, fence_len = tok[0], len(tok)
            elif tok[0] == fence_char and len(tok) >= fence_len and not ln[fm.end() :].strip():
                fence_char, fence_len = "", 0
            continue
        if not fence_char and _MD_HEADING_RE.match(ln):
            heads.append(i)

    sections: list[tuple[int, int, int]] = []
    for k, h in enumerate(heads):
        frm = h + 1
        to = (heads[k + 1] if k + 1 < len(heads) else n) - 1
        if to - frm + 1 >= DOC_MIN_BODY:
            sections.append((h, frm, to))
    if len(sections) < 2:
        return None

    has_scores = probs is not None and len(probs) == n
    if has_scores:
        assert probs is not None
        clean_p = np.clip(np.nan_to_num(np.asarray(probs, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        if not (float(np.max(clean_p)) >= OUTLINE_MIN_PROB_FLOOR):
            return None
        shares = _span_shares(clean_p, [(h, to) for h, _, to in sections], min_floor=OUTLINE_MIN_PROB_FLOOR)
        keep_sec = [sh >= keep_cut for sh in shares]
    else:
        fallback_words = (intent_words or set()) | {w.lower() for w in (conversation_names or set()) if len(w) >= 4}
        keep_sec = [bool(extract_words(lines[h]) & fallback_words) for h, _, _ in sections]

    folds = [(frm, to) for (_, frm, to), k_flag in zip(sections, keep_sec) if not k_flag]
    if not folds:
        return None

    why = ["s"] * n
    for (_, frm, to), k_flag in zip(sections, keep_sec):
        tag = ("a" if has_scores else "n") if k_flag else "f"
        for i in range(frm, to + 1):
            why[i] = tag

    return _render_folded_view(
        lines,
        why,
        folds,
        first_line=first_line,
        number_lines=number_lines,
        step="docs",
        raw_peaks=[],
    )


def _render_folded_view(
    lines: Sequence[str],
    why: Sequence[str],
    folds: Sequence[tuple[int, int]],
    *,
    first_line: int,
    number_lines: bool,
    step: str,
    raw_peaks: Sequence[SourcePeak],
) -> OmpShapeOutput:
    n = len(lines)
    raw_text = "\n".join(lines)
    out_lines: list[str] = []
    raw_view: list[str] = []
    line_spans: list[tuple[int, int]] = []
    kept_nums: list[int] = []
    named_nums: list[int] = []
    folded_1b: list[tuple[int, int]] = []
    orig_to_view: dict[int, int] = {}

    fold_map = {a: b for a, b in folds}
    shown = [why[i] != "f" for i in range(n)]

    i = 0
    while i < n:
        if i in fold_map:
            b = fold_map[i]
            a1, b1 = first_line + i, first_line + b
            folded_1b.append((a1, b1))
            marker = f"… [lines {a1}-{b1}]"
            out_lines.append(marker)
            raw_view.append(marker)
            line_spans.append((a1, b1))
            i = b + 1
            continue
        ln_no = first_line + i
        orig_to_view[i] = len(raw_view)
        out_lines.append(f"{ln_no}|{lines[i]}" if number_lines else lines[i])
        raw_view.append(lines[i])
        line_spans.append((ln_no, ln_no))
        kept_nums.append(ln_no)
        if why[i] == "n":
            named_nums.append(ln_no)
        i += 1

    rebased_peaks: list[SourcePeak] = []
    for pk in raw_peaks:
        if pk.line in orig_to_view:
            v_line = orig_to_view[pk.line]
            v_head = orig_to_view.get(pk.head, v_line)
            v_head_end = orig_to_view.get(pk.head_end, v_head)
            rebased_peaks.append(SourcePeak(line=v_line, head=v_head, head_end=v_head_end, score=pk.score))

    shaped = "\n".join(out_lines)
    hid_n, col_n = collect_hidden_and_collapsed(lines, shown, [False] * n)
    return OmpShapeOutput(
        shaped_text=shaped,
        in_chars=len(raw_text),
        out_chars=len(shaped),
        kept_lines=len(kept_nums),
        total_lines=n,
        kept_line_numbers=tuple(kept_nums),
        folded_spans=tuple(folded_1b),
        hidden_norms=hid_n,
        collapsed_norms=col_n,
        steps=(step,),
        used_model=True,
        line_spans=tuple(line_spans),
        raw_view_lines=tuple(raw_view),
        named_line_numbers=tuple(named_nums),
        source_peaks=tuple(rebased_peaks),
    )
