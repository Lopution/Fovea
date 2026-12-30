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
from typing import Any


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
) -> tuple[list[int], int, int, list[int], list[list[int]]]:
    """Tokenize `prefix_text + "\\n".join(lines)` once using exact char-offset mapping when available."""
    clipped = [ln[:max_line_chars] for ln in lines]
    doc_text = "\n".join(clipped)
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
            return tok_ids, doc_start, doc_end, line_end_pos, line_rel_toks
        except TypeError:
            pass

    # Fallback for minimal/dummy tokenizers without offset_mapping
    tok_ids = [int(bos_id)] if bos_id is not None else []
    tok_ids.extend(_encode_no_special(tokenizer, prefix_text))
    doc_start = len(tok_ids)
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
    return tok_ids, doc_start, doc_end, line_end_pos, line_rel_toks


def build_sandwich_windows(
    query: str,
    lines: list[str],
    tokenizer: Any,
    *,
    source: str = "",
    max_tokens: int = 8192,
    window_overlap_lines: int = 16,
    max_line_chars: int = 1200,
    max_query_chars: int = 1200,
    include_top_query: bool = True,
) -> list[PromptWindow]:
    """Tokenize document lines into one or more full-line Sandwich windows."""
    if not lines:
        return []

    q_clean = " ".join(query.strip().split())[:max_query_chars]
    src_clean = source.strip()[:200] if source else "document"

    pre_probe = "\n\n"
    pre_probe_ids = _encode_no_special(tokenizer, pre_probe)
    qm_start_in_probe = len(pre_probe_ids)

    # Dynamic query budget guard: keep combined top+bottom query framing within <=25% of max_tokens
    max_overhead_toks = max(128, max_tokens // 4)
    while True:
        if include_top_query:
            header = f"Task: {q_clean}\nSource: {src_clean}\nOutput:\n"
        else:
            header = f"Source: {src_clean}\nOutput:\n"
        probe_body = f"Question: {q_clean}\nThe most important line in this output is: `"
        probe_body_ids = _encode_no_special(tokenizer, probe_body)
        suffix_ids = pre_probe_ids + probe_body_ids
        header_toks = len(_encode_no_special(tokenizer, header))
        if header_toks + len(suffix_ids) <= max_overhead_toks or len(q_clean) <= 120:
            break
        q_clean = q_clean[: max(120, int(len(q_clean) * 0.72))]

    # Fast path: try full document in one pass first
    tok_ids, doc_start, doc_end, line_end_pos, line_rel_toks = _tokenize_block_with_offsets(
        tokenizer, header, lines, max_line_chars=max_line_chars
    )
    if len(tok_ids) + len(suffix_ids) <= max_tokens:
        full_ids = tok_ids + suffix_ids
        return [
            PromptWindow(
                line_start=0,
                line_end=len(lines),
                input_ids=full_ids,
                doc_start=doc_start,
                doc_end=doc_end,
                probe_start=doc_end,
                qm_start_in_probe=qm_start_in_probe,
                dec_pos=len(full_ids) - 1,
                line_end_pos=line_end_pos,
                line_rel_toks=line_rel_toks,
            )
        ]

    # Multi-window path for very long files (> max_tokens): split by exact token budget using per-line token counts
    header_tok_len = doc_start
    budget = max(256, max_tokens - header_tok_len - len(suffix_ids))
    # Approximate exact per-line token counts from the single-pass offset map
    est_lens = [max(1, len(r)) for r in line_rel_toks]

    windows: list[PromptWindow] = []
    n = len(lines)
    cur = 0
    while cur < n:
        acc = 0
        end = cur
        while end < n and (acc + est_lens[end] <= budget or end == cur):
            acc += est_lens[end]
            end += 1

        # Tokenize the exact slice and shrink by a few lines if BPE boundary added extra tokens
        while True:
            w_ids, w_ds, w_de, w_epos, w_rtoks = _tokenize_block_with_offsets(
                tokenizer, header, lines[cur:end], max_line_chars=max_line_chars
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
        windows.append(
            PromptWindow(
                line_start=cur,
                line_end=end,
                input_ids=full_ids,
                doc_start=w_ds,
                doc_end=w_de,
                probe_start=w_de,
                qm_start_in_probe=qm_start_in_probe,
                dec_pos=len(full_ids) - 1,
                line_end_pos=w_epos,
                line_rel_toks=w_rtoks,
            )
        )
        if end >= n:
            break
        # Never let fixed line overlap eat >20% of a long-line window (prevents 10x+ window explosion!)
        win_lines = end - cur
        eff_overlap = min(window_overlap_lines, max(1, win_lines // 5)) if win_lines > 1 else 0
        step = max(1, win_lines - eff_overlap)
        cur += step

    return windows
