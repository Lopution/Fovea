"""Canonical Sandwich prompt formatting & exact line-token span mapping.

Layout (single causal pass, 100% natural BPE tokenization with zero artificial line-number bloat):
    Task: <query>
    Source: <source>
    Output:
    <line_0>
    <line_1>
    ...
    <line_{N-1}>

    Question: <query>
    The most important line in this output is: `

Why this exact Sandwich layout?
  1. Top `Task:` conditions every line-end hidden state `h_line[i]` on the query under causal attention.
  2. Natural contiguous `\\n`-joined lines keep code tokenization intact and save ~30% tokens vs numbered prefixes.
  3. Ending on the exact copy-completion cursor ``The most important line in this output is: ` `` preserves
     Nanbeige4.3-3B's 0.950+ zero-shot retrieval head alignment at `last1` while giving `h_dec` full-file visibility
     for `doc_abstain`, `risk_gate`, and global-to-line conditioning.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

_STRUCT_LN_NUM_RE = re.compile(r"^\s*\d+(?:\t|: ?|\| ?)")
_STRUCT_HEADER_PREFIXES = (
    "def ", "async def ", "class ", "fn ", "pub fn ", "pub struct ", "pub enum ",
    "func ", "function ", "impl ", "struct ", "interface ", "type ", "enum ",
    "diff --git ", "@@ ", "--- ", "+++ ", "### ", "## ", "# ", "=== ",
    "traceback ", "error:", "failed ", "fail ", "exception",
)


def extract_line_struct_features(lines: list[str]) -> list[list[float]]:
    """Compute 6 deterministic 0-ms structural features per line (no external parser needed).

    Features per line:
      0. indent_norm:      leading code indentation / 16.0 (clamped [0, 1])
      1. is_blank:         1.0 if code body is empty/whitespace else 0.0
      2. is_struct_header: 1.0 if function/class/diff/section/error header else 0.0
      3. len_norm:         min(len(stripped_code), 160) / 160.0
      4. dist_prev_break:  min(lines since prev blank or header, 20) / 20.0
      5. dist_next_break:  min(lines until next blank or header, 20) / 20.0
    """
    n = len(lines)
    if n == 0:
        return []
    indents: list[float] = [0.0] * n
    blanks: list[bool] = [False] * n
    headers: list[bool] = [False] * n
    lens: list[float] = [0.0] * n
    for i, raw in enumerate(lines):
        code = _STRUCT_LN_NUM_RE.sub("", raw, count=1) if (raw and (raw[0].isdigit() or raw[0] == " ")) else raw
        st = code.strip()
        if not st:
            blanks[i] = True
            continue
        lead_ws = code[: len(code) - len(code.lstrip(" \t"))]
        ind_cols = lead_ws.count(" ") + 4 * lead_ws.count("\t")
        indents[i] = min(ind_cols, 16) / 16.0
        lens[i] = min(len(st), 160) / 160.0
        low = st.lower()
        if low.startswith(_STRUCT_HEADER_PREFIXES) or (st.endswith(":") and len(st) <= 96 and st[0].isupper()):
            headers[i] = True

    prev_d = [0.0] * n
    last_brk = -1
    for i in range(n):
        if blanks[i] or headers[i]:
            prev_d[i] = 0.0
            last_brk = i
        else:
            prev_d[i] = min(i - last_brk if last_brk >= 0 else i + 1, 20) / 20.0

    next_d = [0.0] * n
    next_brk = -1
    for i in range(n - 1, -1, -1):
        if blanks[i] or headers[i]:
            next_d[i] = 0.0
            next_brk = i
        else:
            next_d[i] = min(next_brk - i if next_brk >= 0 else (n - i), 20) / 20.0

    return [
        [indents[i], 1.0 if blanks[i] else 0.0, 1.0 if headers[i] else 0.0, lens[i], prev_d[i], next_d[i]]
        for i in range(n)
    ]


@dataclass(frozen=True)
class PromptWindow:
    line_start: int  # inclusive 0-based line index in original document
    line_end: int  # exclusive 0-based line index in original document
    input_ids: list[int]
    doc_start: int  # token index where Output lines start
    doc_end: int  # token index where Output lines end (exclusive)
    probe_start: int  # token index where footer begins
    qm_start_in_probe: int  # relative token offset of "Question:" inside probe
    dec_pos: int  # token index of final completion-trigger token (`)
    line_end_pos: list[int]  # absolute token index of last token covering each line in window
    line_rel_toks: list[list[int]]  # relative token indices (from doc_start) per line in window
    line_struct_feats: list[list[float]] | None = None  # optional [N_win, 6] deterministic structural features
    query_start: int = 0  # exact inclusive token start of <query> inside top header (0 if none)
    query_end: int = 0  # exact exclusive token end of <query> inside top header (0 if none)
    window_idx: int = 0  # 0-based window index inside document
    total_windows: int = 1  # total sliding windows for this document
    doc_n_lines: int = 0  # total line count of the full (expanded) document


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))


def expand_long_lines(
    lines: list[str],
    *,
    max_line_chars: int = 1200,
    max_chunks_per_line: int = 16,
) -> tuple[list[str], list[int] | None]:
    """Split oversized single lines into virtual chunks while tracking exact original line indices.

    - `max_chunks_per_line <= 0`: quality/full-scan mode — sequentially cover 100% of every long line with zero blind spots.
    - `max_chunks_per_line > 0`: bounded fast mode — cover up to `max_line_chars * max_chunks_per_line` chars (strided when exceeded).
    Returns `(lines, None)` with zero allocation on the common fast path where every line fits.
    """
    if not lines or all(len(ln) <= max_line_chars for ln in lines):
        return lines, None
    expanded: list[str] = []
    line_map: list[int] = []
    cap_chars = (max_line_chars * max_chunks_per_line) if max_chunks_per_line > 0 else 0
    for orig_idx, ln in enumerate(lines):
        n = len(ln)
        if n <= max_line_chars:
            expanded.append(ln)
            line_map.append(orig_idx)
            continue
        if cap_chars <= 0 or n <= cap_chars:
            for off in range(0, n, max_line_chars):
                expanded.append(ln[off : off + max_line_chars])
                line_map.append(orig_idx)
        else:
            # Mega-line (> cap_chars) in bounded fast mode: sample evenly across full line including head and tail
            step = max(1, (n - max_line_chars) // max(1, max_chunks_per_line - 1))
            offsets = [min(n - max_line_chars, k * step) for k in range(max_chunks_per_line - 1)]
            offsets.append(n - max_line_chars)
            for off in offsets:
                expanded.append(ln[off : off + max_line_chars])
                line_map.append(orig_idx)
    return expanded, line_map


def unscanned_long_line_spans(
    lines: list[str],
    *,
    max_line_chars: int = 1200,
    max_chunks_per_line: int = 16,
) -> dict[int, list[tuple[int, int]]]:
    """Return 0-based `orig_line_idx -> [(start_char, end_char), ...]` intervals skipped under bounded sampling."""
    if max_chunks_per_line <= 0:
        return {}
    cap_chars = max_line_chars * max_chunks_per_line
    gaps_by_line: dict[int, list[tuple[int, int]]] = {}
    for orig_idx, ln in enumerate(lines):
        n = len(ln)
        if n <= cap_chars:
            continue
        step = max(1, (n - max_line_chars) // max(1, max_chunks_per_line - 1))
        offsets = [min(n - max_line_chars, k * step) for k in range(max_chunks_per_line - 1)]
        offsets.append(n - max_line_chars)
        spans = sorted((off, min(n, off + max_line_chars)) for off in offsets)
        gaps: list[tuple[int, int]] = []
        cur = 0
        for s, e in spans:
            if s > cur:
                gaps.append((cur, s))
            cur = max(cur, e)
        if cur < n:
            gaps.append((cur, n))
        if gaps:
            gaps_by_line[orig_idx] = gaps
    return gaps_by_line


def _tokenize_block_with_offsets(
    tokenizer: Any,
    prefix_text: str,
    lines: list[str],
    *,
    max_line_chars: int = 1200,
    query_char_span: tuple[int, int] | None = None,
) -> tuple[list[int], int, int, list[int], list[list[int]], int, int]:
    """Tokenize `prefix_text + "\\n".join(lines)` once using exact char-offset mapping when available."""
    clipped = [ln[:max_line_chars] for ln in lines]
    doc_text = "\n".join(clipped)
    # Append trailing newline when the final line is empty so it owns its own newline token instead of borrowing line[-2].
    if clipped and clipped[-1] == "":
        doc_text += "\n"
    full_text = prefix_text + doc_text
    doc_char_start = len(prefix_text)

    # Exact char spans [s, e) of each line inside full_text
    spans: list[tuple[int, int]] = []
    cur = doc_char_start
    for idx, ln in enumerate(clipped):
        end = cur + len(ln)
        # Include trailing newline if line is empty so every line owns at least 1 char span
        span_end = end if len(ln) > 0 else min(len(full_text), end + 1)
        spans.append((cur, max(cur + 1, span_end)))
        cur = end + (1 if idx + 1 < len(clipped) else 0)

    bos_id = getattr(tokenizer, "bos_token_id", None)
    use_offsets = hasattr(tokenizer, "__call__")
    if use_offsets:
        try:
            enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
            tok_ids = list(enc["input_ids"])
            offsets = list(enc["offset_mapping"])
            bos_shift = 0
            if bos_id is not None:
                tok_ids = [int(bos_id)] + tok_ids
                offsets = [(0, 0)] + offsets
                bos_shift = 1

            doc_start = len(tok_ids)
            for ti in range(bos_shift, len(offsets)):
                if offsets[ti][1] > doc_char_start:
                    doc_start = ti
                    break
            doc_end = len(tok_ids)

            line_rel_toks: list[list[int]] = [[] for _ in range(len(lines))]
            li = 0
            n_lines = len(lines)
            for ti in range(doc_start, doc_end):
                s, e = offsets[ti]
                if e <= s:
                    continue
                while li < n_lines and spans[li][1] <= s:
                    li += 1
                j = li
                while j < n_lines and spans[j][0] < e:
                    if min(e, spans[j][1]) > max(s, spans[j][0]):
                        line_rel_toks[j].append(ti - doc_start)
                    j += 1

            line_end_pos: list[int] = []
            last_valid = max(doc_start, doc_end - 1)
            prev = doc_start
            for rels in line_rel_toks:
                if rels:
                    pos = doc_start + rels[-1]
                    prev = pos
                    line_end_pos.append(pos)
                else:
                    line_end_pos.append(min(prev, last_valid))
            q_start, q_end = 0, 0
            if query_char_span is not None and query_char_span[1] > query_char_span[0]:
                q_cs, q_ce = query_char_span
                q_toks = [
                    ti
                    for ti in range(bos_shift, doc_start)
                    if offsets[ti][1] > q_cs and offsets[ti][0] < q_ce
                ]
                if q_toks:
                    q_start, q_end = q_toks[0], q_toks[-1] + 1
            return tok_ids, doc_start, doc_end, line_end_pos, line_rel_toks, q_start, q_end
        except TypeError:
            pass

    # Fallback for minimal/dummy tokenizers without offset_mapping
    bos_shift = 1 if bos_id is not None else 0
    tok_ids = [int(bos_id)] if bos_id is not None else []
    tok_ids.extend(_encode_no_special(tokenizer, prefix_text))
    doc_start = len(tok_ids)
    q_start, q_end = 0, 0
    if query_char_span is not None and query_char_span[1] > query_char_span[0]:
        q_cs, q_ce = query_char_span
        q_start = bos_shift + len(_encode_no_special(tokenizer, prefix_text[:q_cs]))
        q_end = bos_shift + len(_encode_no_special(tokenizer, prefix_text[:q_ce]))
        if q_end <= q_start and q_end > bos_shift:
            q_start = max(bos_shift, q_end - 1)
    line_rel_toks = []
    line_end_pos = []
    rel = 0
    for idx, ln in enumerate(clipped):
        seg = ln + ("\n" if idx + 1 < len(clipped) else "")
        ltoks = _encode_no_special(tokenizer, seg)
        if not ltoks:
            ltoks = _encode_no_special(tokenizer, "\n")
        tok_ids.extend(ltoks)
        line_rel_toks.append(list(range(rel, rel + len(ltoks))))
        rel += len(ltoks)
        line_end_pos.append(doc_start + rel - 1)
    doc_end = len(tok_ids)
    return tok_ids, doc_start, doc_end, line_end_pos, line_rel_toks, q_start, q_end


def _head_tail_clip(text: str, max_chars: int) -> str:
    """Preserve head (55%) + tail (45%) when clipping long queries so tracebacks and symbols survive."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if max_chars <= 24:
        return text[:max_chars]
    sep = " ... "
    avail = max_chars - len(sep)
    head_n = int(avail * 0.55)
    tail_n = max(1, avail - head_n)
    return text[:head_n].rstrip() + sep + text[-tail_n:].lstrip()


def build_sandwich_windows(
    query: str,
    lines: list[str],
    tokenizer: Any,
    *,
    source: str = "",
    history: str = "",
    max_tokens: int = 8192,
    window_overlap_lines: int = 16,
    max_line_chars: int = 1200,
    max_query_chars: int = 2400,
    max_history_chars: int = 1200,
    include_top_query: bool = True,
) -> list[PromptWindow]:
    """Tokenize document lines into one or more full-line Sandwich windows with exact query token bounds."""
    if not lines:
        return []

    q_clean = _head_tail_clip(" ".join(query.strip().split()), max_query_chars)
    h_clean = _head_tail_clip(" ".join(history.strip().split()), max_history_chars) if history else ""
    src_clean = source.strip()[:200] if source else "document"
    bos_shift = 1 if getattr(tokenizer, "bos_token_id", None) is not None else 0

    pre_probe = "\n\n"
    pre_probe_ids = _encode_no_special(tokenizer, pre_probe)
    qm_start_in_probe = len(pre_probe_ids)

    # Dynamic query budget guard: keep combined top+bottom query framing within <=25% of max_tokens
    max_overhead_toks = max(128, max_tokens // 4)
    while True:
        hist_prefix = f"History: {h_clean}\n" if h_clean else ""
        if include_top_query:
            q_prefix = f"{hist_prefix}Task: "
            header = f"{q_prefix}{q_clean}\nSource: {src_clean}\nOutput:\n"
        else:
            q_prefix = ""
            header = f"{hist_prefix}Source: {src_clean}\nOutput:\n"
        q_foot = _head_tail_clip(q_clean, 600)
        probe_body = f"Question: {q_foot}\nThe most important line in this output is: `"
        probe_body_ids = _encode_no_special(tokenizer, probe_body)
        suffix_ids = pre_probe_ids + probe_body_ids
        header_toks = len(_encode_no_special(tokenizer, header))
        if header_toks + len(suffix_ids) <= max_overhead_toks or (len(q_clean) <= 120 and not h_clean):
            break
        if h_clean and len(h_clean) > 200:
            h_clean = _head_tail_clip(h_clean, max(0, int(len(h_clean) * 0.6)))
        elif h_clean:
            h_clean = ""
        else:
            q_clean = _head_tail_clip(q_clean, max(120, int(len(q_clean) * 0.72)))

    # Exact char span [q_cs, q_ce) of `<q_clean>` inside `header` (mapped via `offset_mapping`, immune to BPE space merges!)
    query_char_span: tuple[int, int] | None = (
        (len(q_prefix), len(q_prefix) + len(q_clean)) if (include_top_query and q_clean) else None
    )

    # Fast path: try full document in one pass first
    tok_ids, doc_start, doc_end, line_end_pos, line_rel_toks, q_start, q_end = _tokenize_block_with_offsets(
        tokenizer, header, lines, max_line_chars=max_line_chars, query_char_span=query_char_span
    )
    full_struct = extract_line_struct_features(lines)
    n_doc = len(lines)
    if len(tok_ids) + len(suffix_ids) <= max_tokens:
        full_ids = tok_ids + suffix_ids
        return [
            PromptWindow(
                line_start=0,
                line_end=n_doc,
                input_ids=full_ids,
                doc_start=doc_start,
                doc_end=doc_end,
                probe_start=doc_end,
                qm_start_in_probe=qm_start_in_probe,
                dec_pos=len(full_ids) - 1,
                line_end_pos=line_end_pos,
                line_rel_toks=line_rel_toks,
                line_struct_feats=full_struct,
                query_start=min(q_start, doc_start),
                query_end=min(q_end, doc_start),
                window_idx=0,
                total_windows=1,
                doc_n_lines=n_doc,
            )
        ]

    # Multi-window path for very long files (> max_tokens): split by exact token budget using per-line token counts
    header_tok_len = doc_start
    budget = max(256, max_tokens - header_tok_len - len(suffix_ids))
    # Approximate exact per-line token counts from the single-pass offset map
    est_lens = [max(1, len(r)) for r in line_rel_toks]

    raw_windows: list[tuple[int, int, list[int], int, int, list[int], list[list[int]], int, int]] = []
    n = n_doc
    cur = 0
    while cur < n:
        acc = 0
        end = cur
        while end < n and (acc + est_lens[end] <= budget or end == cur):
            acc += est_lens[end]
            end += 1

        # Tokenize the exact slice and shrink by a few lines if BPE boundary added extra tokens
        while True:
            w_ids, w_ds, w_de, w_epos, w_rtoks, w_qs, w_qe = _tokenize_block_with_offsets(
                tokenizer, header, lines[cur:end], max_line_chars=max_line_chars, query_char_span=query_char_span
            )
            if len(w_ids) + len(suffix_ids) <= max_tokens or end - cur <= 1:
                if len(w_ids) + len(suffix_ids) > max_tokens:
                    keep = max(1, max_tokens - len(suffix_ids))
                    w_ids = w_ids[:keep]
                    w_de = len(w_ids)
                    w_epos = [min(p, w_de - 1) for p in w_epos]
                    w_rtoks = [[t for t in r if w_ds + t < w_de] for r in w_rtoks]
                break
            excess = (len(w_ids) + len(suffix_ids)) - max_tokens
            drop = max(1, excess // 12)
            end = max(cur + 1, end - drop)

        full_ids = w_ids + suffix_ids
        raw_windows.append((cur, end, full_ids, w_ds, w_de, w_epos, w_rtoks, w_qs, w_qe))
        if end >= n:
            break
        # Never let fixed line overlap eat >20% of a long-line window (prevents 10x+ window explosion!)
        win_lines = end - cur
        eff_overlap = min(window_overlap_lines, max(1, win_lines // 5)) if win_lines > 1 else 0
        step = max(1, win_lines - eff_overlap)
        cur += step

    total_w = len(raw_windows)
    return [
        PromptWindow(
            line_start=c0,
            line_end=c1,
            input_ids=f_ids,
            doc_start=w_ds,
            doc_end=w_de,
            probe_start=w_de,
            qm_start_in_probe=qm_start_in_probe,
            dec_pos=len(f_ids) - 1,
            line_end_pos=w_epos,
            line_rel_toks=w_rtoks,
            line_struct_feats=full_struct[c0:c1],
            query_start=min(w_qs, w_ds),
            query_end=min(w_qe, w_ds),
            window_idx=wi,
            total_windows=total_w,
            doc_n_lines=n_doc,
        )
        for wi, (c0, c1, f_ids, w_ds, w_de, w_epos, w_rtoks, w_qs, w_qe) in enumerate(raw_windows)
    ]
