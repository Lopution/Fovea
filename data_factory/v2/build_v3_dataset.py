#!/usr/bin/env python3
"""Build & 15-Gate Audit the Fovea-v3-CodeFirst Dataset (100% Modern Commercial, Dual 2026 Coding Sources).

Composition (Option A+2, ~12K train, ~58-60% Coding Agent + ~40-42% 2025-2026 General Long-Context Moat):
  1. `nvidia/Open-SWE-Traces` (2026-04..12, CC-BY-4.0, multi-language `swe-rebench-v2` + 4 harnesses)
  2. `nebius/Longtail-SWE-trajectories` (2026-10..11, CC-BY-4.0, 13+ long-tail languages)
  3. `THUDM/LongCite-45k` (2025, MIT/Apache-2.0, EN+ZH multi-window with strictly equal EN/ZH `is_closed=0`
     AND body-language stratified same-split `zh_xneg`)
  4. `KRLabsOrg/verbatim-spans` modern commercial slices ONLY (`acl`, `emanual`, `techqa`, `delucionqa`, `expertqa`,
     plus `q_len`-matched `hagrid` matching `WikiContradict`; zero `squeez`, zero legacy `msmarco`/`hotpotqa`/`pubmedqa`/`covidqa`)
  5. `Anonymous-Team-HC-RAG/Multi-doc-2025` (2026-05, MIT, SEC 10-K verified cache)
  6. `google-research-datasets/rag_conflicts` (2025, Apache-2.0, pos + same-dist `xneg`) +
     `ibm-research/Wikipedia_contradict_benchmark` (2025, MIT, `hagrid` distractors, zero `hotpotqa`, deduped `c1==c2`) +
     `jazzypajamas/mytown-local-gov-meetings` (2025-2026, Apache-2.0, same-split `xneg`)

Zero non-commercial (`CC-BY-NC-SA` `contract-nli`, `other` `legalbench-rag`), zero blind LLM pseudo-labels,
zero synthetic fabrication, and all red-team P0/P1 invariants enforced by construction.

Usage:
  PYTHONPATH=src:. /root/.local/share/fovea/.venv/bin/python \
      data_factory/v2/build_v3_dataset.py --out-dir /root/fovea/data/v3_codefirst --force-rebuild
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rensa

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.schema import FoveaSample, load_jsonl, save_jsonl
from data_factory.v2 import normalize_lines
from data_factory.v2.audit_dataset import audit_dataset
from data_factory.v2.build_v21_dataset import _strict_global_dedup
from data_factory.v2.builders_2026 import _iter_parquet_rows, stable_hash_id
from data_factory.v2.builders_l0 import char_spans_to_lines, make_l0_sample, wrap_lines_and_remap
from data_factory.v2.builders_v21 import (
    _drop_blank_lines_and_remap,
    _local_vspan_parquet,
    _para_key,
    _q_terms,
    build_v21_conflicts_and_meetings,
    build_v21_longcite_cached,
)
from data_factory.v2.builders_v3 import (
    apply_post_dedup_concise_queries,
    build_v3_coding_code_and_cli,
)
from data_factory.v2.quarantine import (
    QuarantineRegistry,
    _RMINHASH_SEED,
    _norm_tokens,
    build_default_quarantine,
    canonical_entity_key,
    deduplicate_samples_rensa,
)

# `hagrid` is rebuilt cleanly via `_build_qlen_matched_hagrid` to match `WikiContradict` q_len & position!
_MODERN_VSPAN_KEEP_NO_HAGRID: frozenset[str] = frozenset(
    {
        "KRLabsOrg/verbatim-spans:acl",
        "KRLabsOrg/verbatim-spans:ragbench/emanual",
        "KRLabsOrg/verbatim-spans:ragbench/techqa",
        "KRLabsOrg/verbatim-spans:ragbench/delucionqa",
        "KRLabsOrg/verbatim-spans:ragbench/expertqa",
    }
)

_EXPECTED_DOMAINS_V3: list[str] = [
    "code_swe",
    "cli_bash",
    "long_doc",
    "academic_rag",
    "wiki_doc",
    "web_multi",
    "tech_docs",
    "finance_sec",
    "gov_meeting",
]

_UNICODE_LINE_SEP_RE = re.compile(r"[\u0085\u2028\u2029\r]")
_ANSI_ESC_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_BOILERPLATE_PREFIX_RE = re.compile(
    r"(?:licensed under the apache|permission is hereby granted|copyright\s+(?:\(c\)|©|\d{4})|spdx-license-identifier)",
    re.IGNORECASE,
)


def _clean_text_str(val: str) -> str:
    s = _ANSI_ESC_RE.sub("", val)
    s = _UNICODE_LINE_SEP_RE.sub(" ", s)
    s = _CTRL_CHAR_RE.sub("", s)
    return s


def _sanitize_obj_recursive(obj: Any) -> tuple[Any, bool]:
    if isinstance(obj, str):
        cleaned = _clean_text_str(obj)
        return cleaned, cleaned != obj
    if isinstance(obj, list):
        changed = False
        out = []
        for x in obj:
            nx, ch = _sanitize_obj_recursive(x)
            out.append(nx)
            changed = changed or ch
        return out, changed
    if isinstance(obj, tuple):
        changed = False
        out_t = []
        for x in obj:
            nx, ch = _sanitize_obj_recursive(x)
            out_t.append(nx)
            changed = changed or ch
        return tuple(out_t), changed
    if isinstance(obj, dict):
        changed = False
        out_d = {}
        for k, v in obj.items():
            nv, ch = _sanitize_obj_recursive(v)
            out_d[k] = nv
            changed = changed or ch
        return out_d, changed
    return obj, False


def _sanitize_unicode_line_seps(items: list[FoveaSample]) -> int:
    """Recursively sanitize NEL/LS/PS/CR, ANSI escapes, and stray C0 control chars across query, lines, and meta (P1-5)."""
    fixed = 0
    for s in items:
        changed = False
        if s.query:
            nq = _clean_text_str(s.query)
            if nq != s.query:
                s.query = nq
                changed = True
        new_lines = []
        for ln in s.lines:
            nl = _clean_text_str(ln)
            if nl != ln:
                changed = True
            new_lines.append(nl)
        if changed:
            s.lines = new_lines
        if s.meta is not None:
            new_meta, m_ch = _sanitize_obj_recursive(s.meta)
            if m_ch:
                s.meta = new_meta
                changed = True
        if changed:
            fixed += 1
    return fixed


def _discover_cached_parquets(repo_cache_dir: Path, *, prefer_substr: str = "") -> list[Path]:
    """Return deduplicated cached parquet snapshot paths, prioritizing `prefer_substr` (e.g. `swe-rebench-v2`)."""
    snaps = repo_cache_dir / "snapshots"
    if not snaps.is_dir():
        raise FileNotFoundError(f"HF cache snapshots dir not found: {snaps}")
    by_rel: dict[str, Path] = {}
    for p in sorted(snaps.rglob("*.parquet")):
        parts = p.relative_to(snaps).parts
        rel = "/".join(parts[1:]) if len(parts) > 1 else p.name
        if rel not in by_rel or p.stat().st_size > by_rel[rel].stat().st_size:
            by_rel[rel] = p
    paths = list(by_rel.values())
    if prefer_substr:
        paths.sort(key=lambda p: (0 if prefer_substr in str(p) else 1, -p.stat().st_size, str(p)))
    else:
        paths.sort(key=lambda p: (-p.stat().st_size, str(p)))
    return paths


def _filter_and_requarantine(
    items: list[FoveaSample],
    quarantine: QuarantineRegistry,
    *,
    allowed_datasets: frozenset[str] | None = None,
) -> tuple[list[FoveaSample], int, int]:
    """Filter reused cached sources by modern whitelist and re-verify every sample against current quarantine."""
    kept: list[FoveaSample] = []
    dropped_legacy = 0
    dropped_quarantine = 0
    for s in items:
        meta = s.meta or {}
        ds = str(meta.get("source_dataset") or "")
        if allowed_datasets is not None and ds not in allowed_datasets:
            dropped_legacy += 1
            continue
        ok, _ = quarantine.check_sample(
            full_text="\n".join(s.lines),
            query=s.query,
            repo=str(meta.get("repo") or ""),
            doc_id=str(meta.get("doc_id") or s.sample_id),
            source_dataset=ds,
            domain=s.domain,
            source=s.source,
        )
        if not ok:
            dropped_quarantine += 1
            continue
        kept.append(s)
    return kept, dropped_legacy, dropped_quarantine


def _build_qlen_matched_hagrid(
    quarantine: QuarantineRegistry,
    *,
    target_pos: int = 215,
    target_neg: int = 55,
    seed: int = 42,
) -> list[FoveaSample]:
    """Build `wiki_doc` (`cf=0`) from `hagrid` prioritizing longer questions (`>=45c`) & matching `WikiContradict` layout.

    Eliminates the `q_len` shortcut (`0.898` -> `~0.55`) and `line0` bias (`28.8%` -> `~5%`) inside `wiki_doc` (Red-Team P0-3/P1-4).
    """
    rng = random.Random(seed + 71)
    pq_path = _local_vspan_parquet()
    by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    bg_pool: list[str] = []
    seen_bg: set[str] = set()

    for row in _iter_parquet_rows(pq_path, columns=None, batch_size=4096):
        if str(row.get("source_dataset") or "").lower() != "ragbench":
            continue
        pid = str(row.get("paper_id") or "")
        if "/hagrid/" not in pid.lower():
            continue
        ch = str(row.get("chunk") or "").strip()
        if len(ch) < 120:
            continue
        pk = _para_key(ch)
        if 260 <= len(ch) <= 1600 and pk not in seen_bg and len(bg_pool) < 5000:
            seen_bg.add(pk)
            bg_pool.append(ch)
        q = str(row.get("question") or "").strip()
        if len(q) >= 18:
            by_q[q].append(row)

    rng.shuffle(bg_pool)

    def _extract_spans(row: dict[str, Any], ch_txt: str) -> list[tuple[int, int]]:
        sp = row.get("spans") or {}
        res: list[tuple[int, int]] = []
        for a, b in zip(sp.get("start") or [], sp.get("end") or []):
            ai, bi = int(a), int(b)
            if 0 <= ai < bi <= len(ch_txt):
                res.append((ai, bi))
        return res

    pos_cands: list[tuple[int, str, list[dict[str, Any]]]] = []
    neg_cands: list[tuple[int, str, list[dict[str, Any]]]] = []
    for q, rows in by_q.items():
        pr = [r for r in rows if bool(r.get("answerable")) and _extract_spans(r, str(r.get("chunk") or "").strip())]
        nr = [r for r in rows if not bool(r.get("answerable"))]
        if pr:
            pos_cands.append((len(q), q, pr))
        elif nr:
            neg_cands.append((len(q), q, nr))

    # Prioritize questions >= 46 chars (matching WikiContradict p25=49, p50=66) with light jitter for natural variance!
    def _qlen_priority(item: tuple[int, str, Any]) -> tuple[int, float]:
        ql = item[0]
        # Prefer 48..110 chars first, then 42..47, then shorter
        tier = 0 if 48 <= ql <= 120 else (1 if 42 <= ql < 48 else 2)
        return (tier, -(ql + rng.uniform(-6.0, 6.0)))

    pos_cands.sort(key=_qlen_priority)
    neg_cands.sort(key=_qlen_priority)

    bg_cur = 0
    used_p8: set[str] = set()
    out: list[FoveaSample] = []
    n_pos = 0
    n_neg = 0

    def _draw_bg(budget_c: int, seen_paras: set[str], q_nouns: set[str]) -> list[str]:
        nonlocal bg_cur
        res: list[str] = []
        acc = 0
        tries = 0
        while acc < budget_c and tries < 260 and bg_pool:
            cand = bg_pool[bg_cur % len(bg_pool)]
            bg_cur += 1
            tries += 1
            pk = _para_key(cand)
            cl = cand.lower()
            if pk in seen_paras or (q_nouns and any(w in cl for w in q_nouns)):
                continue
            if acc + len(cand) + 2 > budget_c + 1200 and res:
                break
            seen_paras.add(pk)
            res.append(cand)
            acc += len(cand) + 2
        return res

    # Build positive `hagrid` samples (60% long 44K-80K, 40% mid 5K-18K, flat interior placement!)
    for _ql, q, pr in pos_cands:
        if n_pos >= target_pos:
            break
        q_nouns = _q_terms(q)
        seen_paras: set[str] = set()
        gold_blocks: list[tuple[str, list[tuple[int, int]]]] = []
        for r in pr[:2]:
            ch = re.sub(r"^#{1,4}\s+", "", str(r.get("chunk") or "").strip(), flags=re.MULTILINE).strip()
            sps = _extract_spans(r, str(r.get("chunk") or "").strip())
            if not ch or not sps:
                continue
            pk = _para_key(ch)
            if pk in seen_paras:
                continue
            seen_paras.add(pk)
            # Re-verify span bounds after heading strip
            valid_sps = [(a, min(b, len(ch))) for a, b in sps if 0 <= a < min(b, len(ch))]
            if valid_sps:
                gold_blocks.append((ch, valid_sps))
        if not gold_blocks:
            continue

        is_long = rng.random() < 0.60
        target_chars = rng.randint(44000, 80000) if is_long else rng.randint(5000, 18000)
        wrap_w = rng.choice((80, 85, 90, 95))

        gold_lines: list[str] = []
        gold_core_rel: set[int] = set()
        for ch, sps in gold_blocks:
            gl, gc = char_spans_to_lines(ch, sps, hard_wrap_width=wrap_w, max_line_chars=950)
            gl, gc = _drop_blank_lines_and_remap(gl, gc)
            off = len(gold_lines)
            gold_lines.extend(gl)
            gold_core_rel.update(off + i for i in gc)
        if not gold_lines or not gold_core_rel:
            continue

        gold_chars = sum(len(x) + 1 for x in gold_lines)
        rem_bg = max(1200, target_chars - gold_chars)
        # Uniform random insertion position in [0.05..0.90] so Q1..Q5 stay flat & line-0 stays low!
        frac_before = rng.uniform(0.05, 0.90)
        bg_before = _draw_bg(int(rem_bg * frac_before), seen_paras, q_nouns)
        bg_after = _draw_bg(int(rem_bg * (1.0 - frac_before)), seen_paras, q_nouns)

        before_lines: list[str] = []
        for b in bg_before:
            bl, _ = wrap_lines_and_remap(normalize_lines(b), set(), hard_wrap_width=wrap_w, max_line_chars=950)
            before_lines.extend([x for x in bl if x.strip()])
        after_lines: list[str] = []
        for b in bg_after:
            al, _ = wrap_lines_and_remap(normalize_lines(b), set(), hard_wrap_width=wrap_w, max_line_chars=950)
            after_lines.extend([x for x in al if x.strip()])

        w_lines = before_lines + gold_lines + after_lines
        w_gold = {len(before_lines) + i for i in gold_core_rel}
        if len(w_lines) < 16 or not w_gold or len(w_gold) / float(len(w_lines)) > 0.50:
            continue
        b8 = hashlib.md5("\n".join(w_lines)[:8000].strip().encode("utf-8", errors="ignore")).hexdigest()
        if b8 in used_p8:
            continue
        did = f"hagrid3_{stable_hash_id(q)}"
        ok_q, _ = quarantine.check_sample(
            full_text="\n".join(w_lines),
            query=q,
            doc_id=did,
            source_dataset="KRLabsOrg/verbatim-spans:ragbench/hagrid",
            domain="wiki_doc",
        )
        if not ok_q:
            continue
        samp = make_l0_sample(
            sample_id=f"hagrid3_pos_{stable_hash_id(q)}",
            domain="wiki_doc",
            source="document",
            query=q,
            lines=w_lines,
            core_lines=w_gold,
            doc_type="prose",
            lang="en",
            doc_id=did,
            source_dataset="KRLabsOrg/verbatim-spans:ragbench/hagrid",
            cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 0},
            apply_landmarks=False,
            has_line_labels=True,
            extra_meta={
                "doc_chars": sum(len(x) + 1 for x in w_lines),
                "subkind": "hagrid_matched_long" if is_long else "hagrid_matched_short",
            },
        )
        if samp is not None:
            out.append(samp)
            used_p8.add(b8)
            n_pos += 1

    # Build negative `hagrid` samples STRICTLY from >=48c questions (matching pos=59c & WikiContradict=66c!)
    # Red-Team Round-2 P0-1 FIX: Never let neg fall into short-question tail (`wiki_doc exists=0` was 0.840)!
    used_pos_qs = {s.query.strip().lower() for s in out}
    # 1. Start with answerable=False rows having len(q) >= 48
    neg_q_sources: list[tuple[str, list[dict[str, Any]]]] = [
        (q, nr) for ql, q, nr in neg_cands if ql >= 48 and q.strip().lower() not in used_pos_qs
    ]
    # 2. Top up with unused >=48c hagrid questions paired cleanly with disjoint zero-overlap background bodies!
    unused_long_qs = [
        (q, []) for ql, q, _pr in pos_cands if ql >= 48 and q.strip().lower() not in used_pos_qs
    ]
    rng.shuffle(unused_long_qs)
    neg_q_sources.extend(unused_long_qs)
    # 3. Fallback: >=44c if still needed
    neg_q_sources.extend(
        [(q, nr) for ql, q, nr in neg_cands if 44 <= ql < 48 and q.strip().lower() not in used_pos_qs]
    )

    for q, nr in neg_q_sources:
        if n_neg >= target_neg:
            break
        q_nouns = _q_terms(q)
        seen_paras = set()
        seed_chunks: list[str] = []
        for r in nr[:2]:
            ch = str(r.get("chunk") or "").strip()
            if ch and _para_key(ch) not in seen_paras and not (q_nouns and any(w in ch.lower() for w in q_nouns)):
                seen_paras.add(_para_key(ch))
                seed_chunks.append(ch)
        is_long = rng.random() < 0.60
        target_chars = rng.randint(44000, 80000) if is_long else rng.randint(5000, 18000)
        wrap_w = rng.choice((80, 85, 90, 95))
        rem_c = max(1200, target_chars - sum(len(x) for x in seed_chunks))
        all_chunks = seed_chunks + _draw_bg(rem_c, seen_paras, q_nouns)
        rng.shuffle(all_chunks)
        w_lines = []
        for b in all_chunks:
            bl, _ = wrap_lines_and_remap(normalize_lines(b), set(), hard_wrap_width=wrap_w, max_line_chars=950)
            w_lines.extend([x for x in bl if x.strip()])
        if len(w_lines) < 16:
            continue
        b8 = hashlib.md5("\n".join(w_lines)[:8000].strip().encode("utf-8", errors="ignore")).hexdigest()
        if b8 in used_p8:
            continue
        did = f"hagrid3_neg_{stable_hash_id(q)}"
        ok_q, _ = quarantine.check_sample(
            full_text="\n".join(w_lines),
            query=q,
            doc_id=did,
            source_dataset="KRLabsOrg/verbatim-spans:ragbench/hagrid",
            domain="wiki_doc",
        )
        if not ok_q:
            continue
        samp = make_l0_sample(
            sample_id=did,
            domain="wiki_doc",
            source="document",
            query=q,
            lines=w_lines,
            core_lines=set(),
            doc_type="prose",
            lang="en",
            doc_id=did,
            source_dataset="KRLabsOrg/verbatim-spans:ragbench/hagrid",
            cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
            apply_landmarks=False,
            has_line_labels=True,
            extra_meta={
                "doc_chars": sum(len(x) + 1 for x in w_lines),
                "subkind": "hagrid_matched_neg",
            },
        )
        if samp is not None:
            out.append(samp)
            used_p8.add(b8)
            used_pos_qs.add(q.strip().lower())
            n_neg += 1

    qls = sorted(len(s.query) for s in out)
    p50 = qls[len(qls) // 2] if qls else 0
    print(f"[S3B Hagrid q_len-matched] built={len(out)} (pos={n_pos}, neg={n_neg}, qlen_p50={p50})", flush=True)
    return out


def _rebalance_entity_splits_v3(
    all_samples: list[FoveaSample],
    *,
    seed: int = 42,
) -> tuple[dict[str, list[FoveaSample]], list[int], int]:
    """Assign splits at connected-entity + body[:8000] + ALL-domain query + cross-split Rensa component level.

    Guarantees:
      - Zero G-14 tears (unions repo, query_repo, body[:8000], AND both `s.query` and `full_query_orig` across ALL 9 domains).
      - Zero cross-split Rensa near-duplicates (`J >= 0.72` pairs merged into the same split!).
      - Clean whole-component `val_select` coverage across all 9 domains & cognitive labels.
      - Clean whole-component `val_calib` tail floors for G-09 (`>=40K >= 34%`, `neg >= 17.5%`, `uncl >= 12%`, `cf1 >= 15`).
    """
    rng = random.Random(seed)
    n = len(all_samples)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    ent_first: dict[str, int] = {}
    p8k_first: dict[str, int] = {}
    p500_first: dict[str, int] = {}
    all_q_first: dict[str, int] = {}

    for i, s in enumerate(all_samples):
        m = s.meta or {}
        ds_s = str(m.get("source_dataset") or "")
        did_s = str(m.get("doc_id") or s.sample_id)
        ek = canonical_entity_key(
            repo=str(m.get("repo") or ""),
            doc_id=did_s,
            sample_id=s.sample_id,
            source_dataset=ds_s,
        )
        if ek in ent_first:
            _union(ent_first[ek], i)
        else:
            ent_first[ek] = i

        # Red-Team Round-2 P0-2 FIX: Decompose composite SEC 10-K doc_ids (`sec10k_GOOGL_NFLX`) into single tickers!
        if s.domain == "finance_sec" and did_s.lower().startswith("sec10k_"):
            for tok in did_s[7:].split("_"):
                if tok and tok.isalpha() and 1 <= len(tok) <= 6:
                    tk = f"sec10k_ticker:{tok.lower()}"
                    if tk in ent_first:
                        _union(ent_first[tk], i)
                    else:
                        ent_first[tk] = i

        q_repo = str(m.get("query_repo") or "").strip()
        if q_repo:
            q_ek = canonical_entity_key(
                repo=q_repo,
                doc_id="",
                sample_id=s.sample_id,
                source_dataset=ds_s,
            )
            if q_ek in ent_first:
                _union(ent_first[q_ek], i)
            else:
                ent_first[q_ek] = i

        # Red-Team P0-4 / Round-2 P0-2 FIX: Union BOTH `s.query` AND `full_query_orig` across ALL 9 domains,
        # with lower threshold `>= 6` for CJK queries so 13-15 char Chinese queries NEVER tear!
        for raw_q in (s.query, m.get("full_query_orig")):
            if not raw_q:
                continue
            qn = re.sub(r"\s+", " ", str(raw_q).strip().lower())
            min_ql = 6 if _CJK_RE.search(qn) else 16
            if len(qn) >= min_ql:
                if qn in all_q_first:
                    _union(all_q_first[qn], i)
                else:
                    all_q_first[qn] = i

        full_body = "\n".join(s.lines or ())
        body8 = full_body[:8000].strip()
        if len(body8) >= 300:
            h8 = hashlib.md5(body8.encode("utf-8", errors="ignore")).hexdigest()
            if h8 in p8k_first:
                _union(p8k_first[h8], i)
            else:
                p8k_first[h8] = i
        body500 = full_body[:500].strip()
        if len(body500) >= 300 and not _BOILERPLATE_PREFIX_RE.search(body500):
            h5 = hashlib.md5(body500.encode("utf-8", errors="ignore")).hexdigest()
            if h5 in p500_first:
                _union(p500_first[h5], i)
            else:
                p500_first[h5] = i

    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(_find(i), []).append(i)

    top_comp_sizes = sorted((len(v) for v in comps.values()), reverse=True)[:10]

    # Initial split per connected component (majority of existing deterministic meta["split"])
    comp_split: dict[int, str] = {}
    for root, idxs in comps.items():
        cnt = Counter(str((all_samples[i].meta or {}).get("split") or "train") for i in idxs)
        comp_split[root] = cnt.most_common(1)[0][0]

    def _cog(s: FoveaSample) -> dict[str, int]:
        c = (s.meta or {}).get("cognitive") or {}
        return {
            "exists": int(c.get("exists", 0 if s.is_negative else 1)),
            "is_closed": int(c.get("is_closed", 1)),
            "cf": int(c.get("conflict_or_override", 0)),
        }

    def _is_long40(s: FoveaSample) -> bool:
        return sum(len(ln) + 1 for ln in s.lines) >= 40000

    def _count_split(target_sp: str) -> Counter[tuple[str, str]]:
        c: Counter[tuple[str, str]] = Counter()
        for r, sp in comp_split.items():
            if sp != target_sp:
                continue
            for i in comps[r]:
                s = all_samples[i]
                cg = _cog(s)
                c[("__all__", "tot")] += 1
                c[(s.domain, "tot")] += 1
                if cg["exists"] == 0:
                    c[("__all__", "ex0")] += 1
                    c[(s.domain, "ex0")] += 1
                if cg["exists"] == 1 and cg["is_closed"] == 0:
                    c[("__all__", "uncl")] += 1
                    c[(s.domain, "uncl")] += 1
                if cg["cf"] == 1:
                    c[("__all__", "cf1")] += 1
                    c[(s.domain, "cf1")] += 1
                if _is_long40(s):
                    c[("__all__", "long40")] += 1
                    c[(s.domain, "long40")] += 1
        return c

    train_roots = [r for r, sp in comp_split.items() if sp == "train"]
    rng.shuffle(train_roots)

    # 1. Promote clean small train components -> val_select for robust 9-domain selection floors
    vs_floors = [
        ("cli_bash", "ex0", 24),
        ("code_swe", "ex0", 30),
        ("finance_sec", "tot", 16),
        ("finance_sec", "ex0", 4),
        ("web_multi", "cf1", 12),
        ("wiki_doc", "cf1", 12),
        ("gov_meeting", "uncl", 12),
        ("tech_docs", "tot", 14),
    ]
    for dom_t, kind_t, floor_n in vs_floors:
        vs_c = _count_split("val_select")
        if vs_c[(dom_t, kind_t)] >= floor_n:
            continue
        scored = []
        for r in train_roots:
            if comp_split[r] != "train":
                continue
            idxs = comps[r]
            if len(idxs) > 25:
                continue
            gain = 0
            for i in idxs:
                s = all_samples[i]
                if s.domain != dom_t:
                    continue
                cg = _cog(s)
                if kind_t == "tot":
                    gain += 1
                elif kind_t == "ex0" and cg["exists"] == 0:
                    gain += 1
                elif kind_t == "uncl" and cg["exists"] == 1 and cg["is_closed"] == 0:
                    gain += 1
                elif kind_t == "cf1" and cg["cf"] == 1:
                    gain += 1
            if gain > 0:
                scored.append((gain / float(len(idxs)), gain, -len(idxs), r))
        scored.sort(reverse=True)
        for _, gain, _, r in scored:
            if vs_c[(dom_t, kind_t)] >= floor_n:
                break
            comp_split[r] = "val_select"
            vs_c[(dom_t, kind_t)] += gain

    # 2. P0-2 FIX: Whole-component `val_calib` tail floor rebalancing (guarantees G-09 with margin!)
    for kind_t, target_frac, is_abs in [
        ("long40", 0.34, False),
        ("ex0", 0.175, False),
        ("uncl", 0.12, False),
        ("cf1", 15.0, True),
    ]:
        vc_c = _count_split("val_calib")
        tot_vc = max(vc_c[("__all__", "tot")], 1)
        cur_val = float(vc_c[("__all__", kind_t)]) if is_abs else (vc_c[("__all__", kind_t)] / float(tot_vc))
        if cur_val >= target_frac:
            continue
        scored = []
        for r in train_roots:
            if comp_split[r] != "train":
                continue
            idxs = comps[r]
            if len(idxs) > 20:
                continue
            n_cf_in_c = sum(1 for i in idxs if _cog(all_samples[i])["cf"] == 1)
            if kind_t != "cf1" and n_cf_in_c > 0:
                continue
            gain = 0
            for i in idxs:
                s = all_samples[i]
                cg = _cog(s)
                if kind_t == "long40" and _is_long40(s):
                    gain += 1
                elif kind_t == "ex0" and cg["exists"] == 0:
                    gain += 1
                elif kind_t == "uncl" and cg["exists"] == 1 and cg["is_closed"] == 0:
                    gain += 1
                elif kind_t == "cf1" and cg["cf"] == 1:
                    gain += 1
            if gain > 0:
                scored.append((gain / float(len(idxs)), gain, -len(idxs), r))
        scored.sort(reverse=True)
        for _, gain, _, r in scored:
            vc_c = _count_split("val_calib")
            tot_vc = max(vc_c[("__all__", "tot")], 1)
            cur_val = float(vc_c[("__all__", kind_t)]) if is_abs else (vc_c[("__all__", kind_t)] / float(tot_vc))
            if cur_val >= target_frac:
                break
            comp_split[r] = "val_calib"

    # 3. Red-Team Round-2 P0-2 FIX: EXACT vectorized cross-split R-MinHash near-duplicate guard (`J >= 0.72`)!
    # Comparing ~1,350 val digests directly against ~12,500 train digests takes <0.5s with ZERO LSH false negatives!
    num_perm = 128
    sample_digs: dict[int, np.ndarray] = {}
    for i, s in enumerate(all_samples):
        toks = _norm_tokens("\n".join(s.lines or ())[:40000])
        if len(toks) < 20:
            continue
        mh = rensa.RMinHash(num_perm=num_perm, seed=_RMINHASH_SEED)
        mh.update(toks)
        sample_digs[i] = np.asarray(mh.digest(), dtype=np.uint32)

    val_roots_to_train: set[int] = set()
    # Two-pass exact check: first val_select & val_calib vs train, then val_calib vs remaining val_select
    for target_sp, ref_sps in (("val_select", ("train",)), ("val_calib", ("train", "val_select"))):
        ref_list = [sample_digs[i] for r, sp in comp_split.items() if sp in ref_sps for i in comps[r] if i in sample_digs]
        if not ref_list:
            continue
        ref_mat = np.stack(ref_list, axis=0)  # [N_ref, 128]
        for r in [r0 for r0, sp0 in comp_split.items() if sp0 == target_sp]:
            hit_other = False
            for i in comps[r]:
                d = sample_digs.get(i)
                if d is None:
                    continue
                max_j = float(np.max(np.mean(ref_mat == d[None, :], axis=1)))
                if max_j >= 0.72:
                    hit_other = True
                    break
            if hit_other:
                val_roots_to_train.add(r)
                comp_split[r] = "train"

    splits: dict[str, list[FoveaSample]] = {"train": [], "val_select": [], "val_calib": []}
    for r, idxs in comps.items():
        sp = comp_split[r]
        for i in idxs:
            s = all_samples[i]
            if s.meta is not None:
                s.meta["split"] = sp
            splits[sp].append(s)
    return splits, top_comp_sizes, len(val_roots_to_train)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fovea-v3-CodeFirst Dataset Builder & 15-Gate Auditor")
    ap.add_argument("--out-dir", type=Path, default=Path("/root/fovea/data/v3_codefirst"))
    ap.add_argument("--quarantine", type=Path, default=Path("/root/fovea/data/v2_2026/quarantine.json"))
    ap.add_argument("--v22-sources-dir", type=Path, default=Path("/root/fovea/data/v2_2_full/sources"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--concise-frac", type=float, default=0.35)
    ap.add_argument("--force-rebuild", action="store_true")
    ap.add_argument("--rebuild-sources", nargs="*", default=[])
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    src_ckpt_dir = args.out_dir / "sources"
    src_ckpt_dir.mkdir(parents=True, exist_ok=True)
    rebuild_set = set(args.rebuild_sources or ())

    if args.quarantine.is_file():
        print(f"Loading frozen QuarantineRegistry from {args.quarantine}", flush=True)
        qreg = QuarantineRegistry.load(args.quarantine)
        # Red-Team Round-2 P2-1: Sync updated built-in renamed repos back to disk JSON so external tools match!
        disk_n = len(json.loads(args.quarantine.read_text(encoding="utf-8")).get("blocked_repos", ()))
        if len(qreg.blocked_repos) > disk_n:
            qreg.save(args.quarantine)
            print(f"Synced QuarantineRegistry to disk ({disk_n} -> {len(qreg.blocked_repos)} blocked_repos)", flush=True)
    else:
        print("Building default QuarantineRegistry...", flush=True)
        qreg = build_default_quarantine(include_longbench_v2=True)
        qreg.save(args.quarantine)

    def _run_or_load(tag: str, fn) -> list[FoveaSample]:
        p = src_ckpt_dir / f"{tag}.jsonl"
        if p.is_file() and (not args.force_rebuild) and (tag not in rebuild_set):
            items = load_jsonl(p)
            print(f"[CACHE] Loaded {tag}: {len(items)} samples from {p}", flush=True)
            return items
        ts = time.perf_counter()
        items = fn()
        save_jsonl(items, p)
        print(f"[BUILT] {tag}: {len(items)} samples in {time.perf_counter() - ts:.1f}s -> {p}", flush=True)
        return items

    all_samples: list[FoveaSample] = []

    # --- S1A+S1B: nvidia/Open-SWE-Traces (2026 CC-BY-4.0, multi-language swe-rebench-v2 first) ---
    p_oswe_code = src_ckpt_dir / "s1_oswe_code.jsonl"
    p_oswe_cli = src_ckpt_dir / "s1_oswe_cli.jsonl"
    if (
        p_oswe_code.is_file()
        and p_oswe_cli.is_file()
        and (not args.force_rebuild)
        and ("s1_oswe" not in rebuild_set)
    ):
        oswe_code = load_jsonl(p_oswe_code)
        oswe_cli = load_jsonl(p_oswe_cli)
        print(f"[CACHE] Loaded s1_oswe: code={len(oswe_code)} cli={len(oswe_cli)}", flush=True)
    else:
        oswe_pqs = _discover_cached_parquets(
            Path("/root/.cache/huggingface/hub/datasets--nvidia--Open-SWE-Traces"),
            prefer_substr="swe-rebench-v2",
        )
        print(f"[S1 Open-SWE-Traces] discovered {len(oswe_pqs)} cached parquet shards", flush=True)
        ts = time.perf_counter()
        oswe_code, oswe_cli = build_v3_coding_code_and_cli(
            qreg,
            source_kind="open_swe",
            parquet_paths=oswe_pqs,
            target_read_pos=2800,
            target_read_neg=900,
            target_read_unclosed=800,
            target_read_long_ge16k=850,
            max_python_frac_code=0.45,
            target_git_diff_pos=220,
            target_git_diff_neg=80,
            target_git_log_pos=160,
            target_git_log_neg=55,
            target_bash_pos=580,
            target_bash_neg=180,
            target_grep_pos=380,
            target_grep_neg=120,
            target_ls_pos=180,
            target_ls_neg=65,
            target_cli_unclosed=260,
            max_per_repo_code=20,
            max_per_repo_cli=24,
            xneg_max_repo_deg=2,
            seed=args.seed,
        )
        save_jsonl(oswe_code, p_oswe_code)
        save_jsonl(oswe_cli, p_oswe_cli)
        print(
            f"[BUILT] s1_oswe: code={len(oswe_code)} cli={len(oswe_cli)} in {time.perf_counter() - ts:.1f}s",
            flush=True,
        )
    all_samples.extend(oswe_code)
    all_samples.extend(oswe_cli)

    # --- S1C: nebius/Longtail-SWE-trajectories (2026 CC-BY-4.0, 13+ long-tail languages) ---
    p_lt_code = src_ckpt_dir / "s1c_longtail_code.jsonl"
    p_lt_cli = src_ckpt_dir / "s1c_longtail_cli.jsonl"
    if (
        p_lt_code.is_file()
        and p_lt_cli.is_file()
        and (not args.force_rebuild)
        and ("s1c_longtail" not in rebuild_set)
    ):
        lt_code = load_jsonl(p_lt_code)
        lt_cli = load_jsonl(p_lt_cli)
        print(f"[CACHE] Loaded s1c_longtail: code={len(lt_code)} cli={len(lt_cli)}", flush=True)
    else:
        lt_pqs = _discover_cached_parquets(
            Path("/root/.cache/huggingface/hub/datasets--nebius--Longtail-SWE-trajectories"),
        )
        print(f"[S1C Longtail-SWE] discovered {len(lt_pqs)} cached parquet shards", flush=True)
        ts = time.perf_counter()
        lt_code, lt_cli = build_v3_coding_code_and_cli(
            qreg,
            source_kind="longtail_swe",
            parquet_paths=lt_pqs,
            target_read_pos=520,
            target_read_neg=170,
            target_read_unclosed=140,
            target_read_long_ge16k=220,
            max_python_frac_code=0.25,
            target_git_diff_pos=55,
            target_git_diff_neg=25,
            target_git_log_pos=40,
            target_git_log_neg=15,
            target_bash_pos=100,
            target_bash_neg=35,
            target_grep_pos=85,
            target_grep_neg=30,
            target_ls_pos=40,
            target_ls_neg=15,
            target_cli_unclosed=45,
            max_per_repo_code=20,
            max_per_repo_cli=24,
            xneg_max_repo_deg=2,
            seed=args.seed + 37,
        )
        save_jsonl(lt_code, p_lt_code)
        save_jsonl(lt_cli, p_lt_cli)
        print(
            f"[BUILT] s1c_longtail: code={len(lt_code)} cli={len(lt_cli)} in {time.perf_counter() - ts:.1f}s",
            flush=True,
        )
    all_samples.extend(lt_code)
    all_samples.extend(lt_cli)

    # --- S2: THUDM/LongCite-45k (EN/ZH strictly equal 10.2% `is_closed=0` + body-lang stratified same-split `zh_xneg`!) ---
    all_samples.extend(
        _run_or_load(
            "s2_longcite",
            lambda: build_v21_longcite_cached(
                qreg,
                target_en_loc=1250,
                target_en_uncl=142,
                target_zh_loc=625,
                target_zh_uncl=71,
                target_en_xneg=350,
                target_zh_xneg=175,
                stratify_zh_body_xneg=True,
                seed=args.seed,
            ),
        )
    )

    # --- S3A: Modern Commercial verbatim-spans (`acl`, `emanual`, `techqa`, `delucionqa`, balanced `expertqa`) ---
    def _build_s3_modern() -> list[FoveaSample]:
        raw_s3 = load_jsonl(args.v22_sources_dir / "s3a_long_multidoc.jsonl") + load_jsonl(
            args.v22_sources_dir / "s3b_short_qa.jsonl"
        )
        kept, n_leg, n_q = _filter_and_requarantine(raw_s3, qreg, allowed_datasets=_MODERN_VSPAN_KEEP_NO_HAGRID)
        # Red-Team P0-3 FIX: Match `expertqa` neg rate (~23%, ~30 neg) to `rag_conflicts` neg rate (~22.5%)
        # so `web_multi` has ZERO source-vs-neg confounding!
        rng_eq = random.Random(args.seed + 19)
        eq_negs = [s for s in kept if (s.meta or {}).get("source_dataset") == "KRLabsOrg/verbatim-spans:ragbench/expertqa" and s.is_negative]
        non_eq_negs = [s for s in kept if not ((s.meta or {}).get("source_dataset") == "KRLabsOrg/verbatim-spans:ragbench/expertqa" and s.is_negative)]
        rng_eq.shuffle(eq_negs)
        kept_balanced = non_eq_negs + eq_negs[:32]
        print(
            f"[S3 Modern vSpans] raw={len(raw_s3)} -> kept={len(kept_balanced)} "
            f"(dropped legacy/hagrid={n_leg}, quarantine={n_q}, eq_neg {len(eq_negs)}->32)",
            flush=True,
        )
        return kept_balanced

    all_samples.extend(_run_or_load("s3_modern_vspans", _build_s3_modern))

    # --- S3B: `q_len`-matched `hagrid` (`wiki_doc`, `cf=0`) matching `WikiContradict` q_len & position (P0-3/P1-4 FIX!) ---
    all_samples.extend(
        _run_or_load(
            "s3_hagrid_matched",
            lambda: _build_qlen_matched_hagrid(qreg, target_pos=215, target_neg=55, seed=args.seed),
        )
    )

    # --- S4: Multi-doc-2025 SEC 10-K (2026-05, MIT, verified cache re-checked through current quarantine) ---
    def _build_s4_sec() -> list[FoveaSample]:
        raw_s4 = load_jsonl(args.v22_sources_dir / "s4_finance_sec.jsonl")
        kept, _, n_q = _filter_and_requarantine(raw_s4, qreg)
        print(f"[S4 Finance SEC] raw={len(raw_s4)} -> kept={len(kept)} (dropped quarantine={n_q})", flush=True)
        return kept

    all_samples.extend(_run_or_load("s4_finance_sec", _build_s4_sec))

    # --- S6: 2025-2026 Real Conflicts (`rag_conflicts` + same-dist `xneg`, `WikiContradict` deduped w/ `hagrid` bg) + Meetings ---
    all_samples.extend(
        _run_or_load(
            "s6_conflicts_meetings",
            lambda: build_v21_conflicts_and_meetings(
                qreg,
                target_rag_cf1=297,
                target_rag_cf0=161,
                target_rag_xneg=130,
                target_wiki_cf1=225,
                target_mytown_loc=250,
                target_mytown_glob=150,
                target_mytown_neg=106,
                wiki_title_cap=3,
                wiki_bg_subset="hagrid",
                seed=args.seed,
            ),
        )
    )

    # 0. Sanitize stray Unicode line separators (\u0085/\u2028/\u2029) across ALL sources (P2-1)
    n_uni_fixed = _sanitize_unicode_line_seps(all_samples)
    if n_uni_fixed:
        print(f"Sanitized Unicode line separators in {n_uni_fixed} samples", flush=True)

    # === P0-3 CRITICAL PIPELINE ORDER: DEDUP ON FULL 1,600-CHAR QUERIES FIRST! ===
    # 1. Exact dedup by `sample_id` and `(norm_query, norm_body[:500])`
    before_exact = len(all_samples)
    all_samples, n_exact_dups = _strict_global_dedup(all_samples)
    print(f"Strict exact dedup: {before_exact} -> {len(all_samples)} (dropped {n_exact_dups})", flush=True)

    # 2. Global fast Rust `rensa` near-duplicate removal across all sources (on FULL query!)
    before_dedup = len(all_samples)
    all_samples, n_rensa_dups = deduplicate_samples_rensa(all_samples, jaccard_threshold=0.75)
    print(f"Rensa dedup: {before_dedup} -> {len(all_samples)} (dropped {n_rensa_dups} near-dups)", flush=True)

    # 3. P0-3: Symmetric post-dedup concise-intent query shortening (35% of coding issues, by `query_inst_id`)
    concise_stats = apply_post_dedup_concise_queries(
        all_samples,
        concise_frac=args.concise_frac,
        seed=args.seed,
    )
    print(f"Post-dedup concise query stats: {concise_stats}", flush=True)

    # 4. Connected-component entity + ALL-domain query + cross-split Rensa + val_select/val_calib split assignment!
    splits, top_comp_sizes, n_xsplit_rensa_moved = _rebalance_entity_splits_v3(all_samples, seed=args.seed)
    print(
        f"Top-10 connected component sizes: {top_comp_sizes} | cross-split Rensa merged to train: {n_xsplit_rensa_moved}",
        flush=True,
    )

    for sp_name, items in splits.items():
        random.Random(args.seed).shuffle(items)
        save_jsonl(items, args.out_dir / f"{sp_name}.jsonl")
        print(f"Saved {sp_name}.jsonl: {len(items)} samples", flush=True)

    # 5. Full 15-gate pre-training red-light audit (`min_conflict_domains=2`, 9 modern commercial domains!)
    rep = audit_dataset(
        splits["train"],
        val_select=splits["val_select"],
        val_calib=splits["val_calib"],
        quarantine=qreg,
        pilot_mode=False,
        expected_domains=_EXPECTED_DOMAINS_V3,
        min_per_expected_domain=100,
        min_conflict_domains=2,
    )

    tr = splits["train"]
    dom_cnt = Counter(s.domain for s in tr)
    coding_n = dom_cnt["code_swe"] + dom_cnt["cli_bash"] + dom_cnt["tech_docs"]
    lang_code_cnt = Counter(
        str(getattr(s, "lang", "") or (s.meta or {}).get("lang") or "unknown")
        for s in tr
        if s.domain == "code_swe"
    )
    long_doc_lang_cnt = Counter(
        str(getattr(s, "lang", "") or (s.meta or {}).get("lang") or "unknown")
        for s in tr
        if s.domain == "long_doc"
    )
    cli_fam_cnt = Counter(str((s.meta or {}).get("cli_family") or "unknown") for s in tr if s.domain == "cli_bash")
    src_cnt = Counter(str((s.meta or {}).get("source_dataset") or "") for s in tr)

    rep["build_summary"] = {
        "version": "v3_codefirst_r2",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "unicode_line_seps_sanitized": n_uni_fixed,
        "before_exact_dedup": before_exact,
        "exact_dups_dropped": n_exact_dups,
        "before_rensa_dedup": before_dedup,
        "rensa_dups_dropped": n_rensa_dups,
        "concise_query_stats": concise_stats,
        "top_10_component_sizes": top_comp_sizes,
        "cross_split_rensa_merged_to_train": n_xsplit_rensa_moved,
        "n_train": len(tr),
        "n_val_select": len(splits["val_select"]),
        "n_val_calib": len(splits["val_calib"]),
        "coding_agent_train_count": coding_n,
        "coding_agent_train_frac": round(coding_n / float(max(len(tr), 1)), 4),
        "domain_counts_train": dict(dom_cnt),
        "code_swe_lang_counts_train": dict(lang_code_cnt.most_common(30)),
        "long_doc_lang_counts_train": dict(long_doc_lang_cnt),
        "cli_family_counts_train": dict(cli_fam_cnt),
        "source_counts_train": dict(src_cnt),
    }
    (args.out_dir / "audit_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
    sys.exit(0 if rep["all_pass"] else 2)


if __name__ == "__main__":
    main()
