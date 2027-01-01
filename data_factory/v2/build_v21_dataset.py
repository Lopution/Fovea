#!/usr/bin/env python3
"""Build & 15-Gate Audit the v2.1 Red-Team-Hardened Zero-Leakage, Zero-LLM Commercial Fovea Dataset.

Usage:
  PYTHONPATH=src:. /root/.local/share/local-spotlight/.venv/bin/python \
      data_factory/v2/build_v21_dataset.py --out-dir /root/fovea/data/v2_1_full --force-rebuild
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.schema import SpotlightSample, load_jsonl, save_jsonl
from data_factory.v2.audit_dataset import audit_dataset
from data_factory.v2.builders_v21 import (
    build_v21_conflicts_and_meetings,
    build_v21_legal_doc,
    build_v21_longcite_cached,
    build_v21_multidoc_2025,
    build_v21_open_swe_code_and_cli,
    build_v21_verbatim_spans_long_and_short,
)
from data_factory.v2.quarantine import (
    QuarantineRegistry,
    build_default_quarantine,
    canonical_entity_key,
    deduplicate_samples_rensa,
)


def _rebalance_entity_splits(
    all_samples: list[SpotlightSample],
    *,
    seed: int = 42,
) -> dict[str, list[SpotlightSample]]:
    """Assign splits strictly at connected-entity + body[:8000] component level (0 G-14 tears guaranteed!)
    while ensuring robust `val_select` coverage (`cli_bash ex0 >= 16`, `legal_doc ex0 >= 10`, all domains represented)."""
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
    cc_q_first: dict[str, int] = {}
    for i, s in enumerate(all_samples):
        m = s.meta or {}
        ds_s = str(m.get("source_dataset") or "")
        ek = canonical_entity_key(
            repo=str(m.get("repo") or ""),
            doc_id=str(m.get("doc_id") or s.sample_id),
            sample_id=s.sample_id,
            source_dataset=ds_s,
        )
        if ek in ent_first:
            _union(ent_first[ek], i)
        else:
            ent_first[ek] = i
        # P0-3 FIX: Also union cross-repo negative `query_repo` so Repo A & Repo B NEVER split across train/val!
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
        # P0-3 FIX: Guarantee exact normalized-query disjointness across splits for `code_swe` & `cli_bash`!
        if s.domain in ("code_swe", "cli_bash"):
            qn = re.sub(r"\s+", " ", (s.query or "").strip().lower())
            if len(qn) >= 20:
                if qn in cc_q_first:
                    _union(cc_q_first[qn], i)
                else:
                    cc_q_first[qn] = i
        body8 = "\n".join(s.lines or ())[:8000].strip()
        if len(body8) >= 300:
            h8 = hashlib.md5(body8.encode("utf-8", errors="ignore")).hexdigest()
            if h8 in p8k_first:
                _union(p8k_first[h8], i)
            else:
                p8k_first[h8] = i

    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(_find(i), []).append(i)

    # Initial split per connected component (majority of existing deterministic meta["split"], preserving G-09/G-14!)
    comp_split: dict[int, str] = {}
    for root, idxs in comps.items():
        cnt = Counter(str((all_samples[i].meta or {}).get("split") or "train") for i in idxs)
        comp_split[root] = cnt.most_common(1)[0][0]

    def _cog(s: SpotlightSample) -> dict[str, int]:
        c = (s.meta or {}).get("cognitive") or {}
        return {
            "exists": int(c.get("exists", 0 if s.is_negative else 1)),
            "is_closed": int(c.get("is_closed", 1)),
            "cf": int(c.get("conflict_or_override", 0)),
        }

    def _count_vs() -> Counter[tuple[str, str]]:
        c: Counter[tuple[str, str]] = Counter()
        for r, sp in comp_split.items():
            if sp != "val_select":
                continue
            for i in comps[r]:
                s = all_samples[i]
                cg = _cog(s)
                c[(s.domain, "tot")] += 1
                if cg["exists"] == 0:
                    c[(s.domain, "ex0")] += 1
                if cg["exists"] == 1 and cg["is_closed"] == 0:
                    c[(s.domain, "uncl")] += 1
                if cg["cf"] == 1:
                    c[(s.domain, "cf1")] += 1
        return c

    # Promote clean whole train components -> val_select to guarantee red-team P1-4 floors without tearing entities!
    vs_floors = [
        ("cli_bash", "ex0", 18),
        ("legal_doc", "ex0", 12),
        ("finance_sec", "tot", 12),
        ("finance_sec", "ex0", 4),
        ("web_multi", "cf1", 12),
        ("wiki_doc", "cf1", 12),
        ("legal_doc", "cf1", 10),
        ("gov_meeting", "uncl", 12),
    ]
    train_roots = [r for r, sp in comp_split.items() if sp == "train"]
    rng.shuffle(train_roots)

    for dom_t, kind_t, floor_n in vs_floors:
        vs_c = _count_vs()
        if vs_c[(dom_t, kind_t)] >= floor_n:
            continue
        # Pick smallest clean train components containing the needed (dom_t, kind_t) so train stays large!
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

    splits: dict[str, list[SpotlightSample]] = {"train": [], "val_select": [], "val_calib": []}
    for r, idxs in comps.items():
        sp = comp_split[r]
        for i in idxs:
            s = all_samples[i]
            if s.meta is not None:
                s.meta["split"] = sp
            splits[sp].append(s)
    return splits


def _strict_global_dedup(samples: list[SpotlightSample]) -> tuple[list[SpotlightSample], int]:
    """Guarantee ZERO duplicate `sample_id` AND ZERO duplicate `(norm_query, norm_body[:500])` (P0-4)."""
    seen_ids: set[str] = set()
    seen_qb: set[str] = set()
    kept: list[SpotlightSample] = []
    dropped = 0
    for s in samples:
        sid = str(s.sample_id or "").strip()
        qn = re.sub(r"\s+", " ", (s.query or "").strip().lower())
        b500 = re.sub(r"\s+", " ", "\n".join(s.lines or ())[:500].strip().lower())
        qb_key = hashlib.md5(f"{qn}||{b500}".encode("utf-8", errors="ignore")).hexdigest()
        if sid in seen_ids or qb_key in seen_qb:
            dropped += 1
            continue
        seen_ids.add(sid)
        seen_qb.add(qb_key)
        kept.append(s)
    return kept, dropped


def main() -> None:
    ap = argparse.ArgumentParser(description="Fovea v2.1 Zero-Leakage Zero-LLM Dataset Builder & 15-Gate Auditor")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--quarantine", type=Path, default=Path("/root/fovea/data/v2_2026/quarantine.json"))
    ap.add_argument("--force-rebuild", action="store_true", help="Ignore per-source JSONL checkpoints under <out-dir>/sources/")
    ap.add_argument("--rebuild-sources", nargs="*", default=None, help="Specific source checkpoint tags to rebuild")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    src_ckpt_dir = args.out_dir / "sources"
    src_ckpt_dir.mkdir(parents=True, exist_ok=True)
    rebuild_set = set(args.rebuild_sources or ())

    if args.quarantine.is_file():
        print(f"Loading frozen quarantine registry: {args.quarantine}", flush=True)
        qreg = QuarantineRegistry.load(args.quarantine)
    else:
        print("Building default quarantine registry (Verified-12 + ContextBench-66 + Squeez 618 + heldout_31 + LongBench-v2)...", flush=True)
        qreg = build_default_quarantine(include_longbench_v2=True)
        qreg.save(args.quarantine)

    def _run_or_load(tag: str, fn) -> list[SpotlightSample]:
        p = src_ckpt_dir / f"{tag}.jsonl"
        if p.is_file() and (not args.force_rebuild) and (tag not in rebuild_set):
            items = load_jsonl(p)
            print(f"[ckpt reuse] {tag}: loaded {len(items)} samples from {p}", flush=True)
            return items
        ts = time.perf_counter()
        items = fn()
        save_jsonl(items, p)
        print(f"[ckpt saved] {tag}: {len(items)} samples in {time.perf_counter() - ts:.1f}s -> {p}", flush=True)
        return items

    all_samples: list[SpotlightSample] = []

    # S1A + S1B: Open-SWE-Traces (`code_swe` + `cli_bash`)
    p_s1a = src_ckpt_dir / "s1a_code_swe.jsonl"
    p_s1b = src_ckpt_dir / "s1b_cli_bash.jsonl"
    if (
        p_s1a.is_file()
        and p_s1b.is_file()
        and (not args.force_rebuild)
        and ("s1a_code_swe" not in rebuild_set)
        and ("s1b_cli_bash" not in rebuild_set)
    ):
        s1a_items = load_jsonl(p_s1a)
        s1b_items = load_jsonl(p_s1b)
        print(f"[ckpt reuse] s1a_code_swe={len(s1a_items)}, s1b_cli_bash={len(s1b_items)}", flush=True)
    else:
        ts = time.perf_counter()
        s1a_items, s1b_items = build_v21_open_swe_code_and_cli(
            qreg,
            target_read_pos=1850,
            target_read_neg=600,
            target_read_unclosed=510,
            target_grep_pos=220,
            target_grep_neg=75,
            target_ls_pos=140,
            target_ls_neg=65,
            target_git_pos=110,
            target_git_neg=40,
            target_bash_pos=180,
            target_bash_neg=55,
            target_cli_unclosed=105,
            max_per_repo=30,
            max_per_repo_cli=35,
            seed=args.seed,
        )
        save_jsonl(s1a_items, p_s1a)
        save_jsonl(s1b_items, p_s1b)
        print(
            f"[ckpt saved] s1a_code_swe={len(s1a_items)}, s1b_cli_bash={len(s1b_items)} "
            f"in {time.perf_counter() - ts:.1f}s",
            flush=True,
        )
    all_samples.extend(s1a_items)
    all_samples.extend(s1b_items)

    # S2: LongCite-45k verified cleaned cache (100% multi-window retained + balanced EN/ZH ~12.2% `is_closed=0`!)
    all_samples.extend(
        _run_or_load(
            "s2_longcite",
            lambda: build_v21_longcite_cached(
                qreg,
                target_en_loc=1020,
                target_zh_loc=720,
                target_en_uncl=142,
                target_zh_uncl=100,
                target_en_xneg=320,
                target_zh_xneg=180,
                seed=args.seed,
            ),
        )
    )

    # S3A + S3B: verbatim-spans (`acl` + `ragbench` ONLY, NEVER `squeez`; ZERO `s3a_long_uncl`!)
    p_s3a = src_ckpt_dir / "s3a_long_multidoc.jsonl"
    p_s3b = src_ckpt_dir / "s3b_short_qa.jsonl"
    if (
        p_s3a.is_file()
        and p_s3b.is_file()
        and (not args.force_rebuild)
        and ("s3a_long_multidoc" not in rebuild_set)
        and ("s3b_short_qa" not in rebuild_set)
    ):
        s3a_items = load_jsonl(p_s3a)
        s3b_items = load_jsonl(p_s3b)
        print(f"[ckpt reuse] s3a_long_multidoc={len(s3a_items)}, s3b_short_qa={len(s3b_items)}", flush=True)
    else:
        ts = time.perf_counter()
        s3a_items, s3b_items = build_v21_verbatim_spans_long_and_short(
            qreg,
            target_long_mw_pos=1150,
            target_long_neg=380,
            target_short_pos=560,
            target_short_neg=350,
            seed=args.seed,
        )
        save_jsonl(s3a_items, p_s3a)
        save_jsonl(s3b_items, p_s3b)
        print(
            f"[ckpt saved] s3a_long_multidoc={len(s3a_items)}, s3b_short_qa={len(s3b_items)} "
            f"in {time.perf_counter() - ts:.1f}s",
            flush=True,
        )
    all_samples.extend(s3a_items)
    all_samples.extend(s3b_items)

    # S4: Multi-doc-2025 SEC 10-K (`train+val` ONLY, per-filing clean anchored windows, matched lengths)
    all_samples.extend(
        _run_or_load(
            "s4_finance_sec",
            lambda: build_v21_multidoc_2025(
                qreg,
                target_loc=230,
                target_unclosed=160,
                target_conflict=0,
                target_neg=85,
                seed=args.seed,
            ),
        )
    )

    # S5: LegalBench-RAG (`cuad` + `maud` pos & cross-contract neg) + ContractNLI (`train` ONLY, 13-gram clean, <=25/hyp!)
    all_samples.extend(
        _run_or_load(
            "s5_legal_doc",
            lambda: build_v21_legal_doc(
                qreg,
                target_cuad_pos=55,
                target_maud_pos=45,
                target_cm_neg=155,
                target_cnli_con=165,
                target_cnli_ent=165,
                target_cnli_neu=145,
                seed=args.seed,
            ),
        )
    )

    # S6: Real Web/Wiki Conflicts (same-8K-window + gold_lines!) + Cleaned Meetings (spoiler-free, ALL `source="document"`)
    all_samples.extend(
        _run_or_load(
            "s6_conflicts_meetings",
            lambda: build_v21_conflicts_and_meetings(
                qreg,
                target_rag_cf1=285,
                target_rag_cf0=160,
                target_wiki_cf1=210,
                target_mytown_loc=280,
                target_mytown_glob=165,
                target_mytown_neg=120,
                seed=args.seed,
            ),
        )
    )

    # 1. Exact dedup by `sample_id` and `(norm_query, norm_body[:500])` (P0-4: guarantees 0 duplicate sample_ids!)
    before_exact = len(all_samples)
    all_samples, n_exact_dups = _strict_global_dedup(all_samples)
    print(f"Strict exact dedup: {before_exact} -> {len(all_samples)} (dropped {n_exact_dups})", flush=True)

    # 2. Global fast Rust `rensa` near-duplicate removal across all sources
    before_dedup = len(all_samples)
    all_samples, n_dups = deduplicate_samples_rensa(all_samples, jaccard_threshold=0.75)
    print(f"Rensa dedup: {before_dedup} -> {len(all_samples)} (dropped {n_dups} near-dups)", flush=True)

    # Disjoint split by connected canonical entity + body[:8000] component (0 G-14 tears + P1-4 val_select floors!)
    splits = _rebalance_entity_splits(all_samples, seed=args.seed)

    for sp_name, items in splits.items():
        random.Random(args.seed).shuffle(items)
        save_jsonl(items, args.out_dir / f"{sp_name}.jsonl")
        print(f"Saved {sp_name}.jsonl: {len(items)} samples", flush=True)

    expected_doms = [
        "code_swe",
        "cli_bash",
        "long_doc",
        "academic_rag",
        "tech_docs",
        "finance_sec",
        "legal_doc",
        "gov_meeting",
        "web_multi",
        "wiki_doc",
    ]
    rep = audit_dataset(
        splits["train"],
        val_select=splits["val_select"],
        val_calib=splits["val_calib"],
        quarantine=qreg,
        pilot_mode=False,
        expected_domains=expected_doms,
        min_per_expected_domain=100,
    )
    rep["build_summary"] = {
        "version": "v2.2_cli_hardened",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "before_exact_dedup": before_exact,
        "exact_dups_dropped": n_exact_dups,
        "before_rensa_dedup": before_dedup,
        "after_dedup": len(all_samples),
        "n_dups_dropped": n_dups,
        "domain_counts_train": dict(Counter(s.domain for s in splits["train"])),
        "domain_counts_val_select": dict(Counter(s.domain for s in splits["val_select"])),
        "domain_counts_val_calib": dict(Counter(s.domain for s in splits["val_calib"])),
        "source_counts_train": dict(Counter(str((s.meta or {}).get("source_dataset") or "") for s in splits["train"])),
    }
    (args.out_dir / "audit_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
    sys.exit(0 if rep["all_pass"] else 2)


if __name__ == "__main__":
    main()
