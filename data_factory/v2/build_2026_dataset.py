#!/usr/bin/env python3
"""Build & 15-Gate Audit the 2026 Zero-LLM Six-Source Pure-Natural Fovea Dataset.

Usage:
  # 1. Fast pilot smoke build (~50/source) for manual Gate-6 inspection:
  PYTHONPATH=src:. python data_factory/v2/build_2026_dataset.py --out-dir data/v2_2026_pilot --pilot

  # 2. Full 21.5K pure-deterministic 0-LLM build + 15-gate red-light audit:
  PYTHONPATH=src:. python data_factory/v2/build_2026_dataset.py --out-dir data/v2_2026_full
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.schema import SpotlightSample, load_jsonl, save_jsonl
from data_factory.v2.audit_dataset import audit_dataset
from data_factory.v2.builders_2026 import (
    augment_longcite_crossdoc_negatives,
    build_2026_longcite,
    build_2026_meetings_and_science,
    build_2026_multidoc_2025,
    build_2026_open_swe_traces,
    build_2026_real_conflicts,
    build_2026_verbatim_spans,
    sanitize_embedded_newlines,
)
from data_factory.v2.quarantine import (
    QuarantineRegistry,
    build_default_quarantine,
    canonical_entity_key,
    deduplicate_samples_rensa,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fovea 2026 Zero-LLM 6-Source Dataset Builder & 15-Gate Auditor")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--quarantine", type=Path, default=Path("/root/fovea/data/v2_2026/quarantine.json"))
    ap.add_argument("--pilot", action="store_true", help="Build ~600-sample pilot across all 6 sources for manual QA")
    ap.add_argument("--force-rebuild", action="store_true", help="Ignore per-source JSONL checkpoints under <out-dir>/sources/")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    src_ckpt_dir = args.out_dir / "sources"
    src_ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.quarantine.is_file():
        print(f"Loading frozen quarantine registry: {args.quarantine}", flush=True)
        qreg = QuarantineRegistry.load(args.quarantine)
    else:
        print("Building default quarantine registry (Verified-12 + ContextBench-66 + Squeez + heldout_31 + LongBench-v2)...", flush=True)
        qreg = build_default_quarantine(include_longbench_v2=True)
        qreg.save(args.quarantine)

    def _run_or_load(tag: str, fn) -> list[SpotlightSample]:
        p = src_ckpt_dir / f"{tag}.jsonl"
        if p.is_file() and not args.force_rebuild:
            items = load_jsonl(p)
            print(f"[ckpt reuse] {tag}: loaded {len(items)} samples from {p}", flush=True)
            return items
        ts = time.perf_counter()
        items = fn()
        save_jsonl(items, p)
        print(f"[ckpt saved] {tag}: {len(items)} samples in {time.perf_counter() - ts:.1f}s -> {p}", flush=True)
        return items

    all_samples: list[SpotlightSample] = []
    if args.pilot:
        all_samples.extend(
            _run_or_load(
                "s1_oswe",
                lambda: build_2026_open_swe_traces(
                    qreg,
                    target_read_pos=120,
                    target_read_neg=50,
                    target_read_unclosed=15,
                    target_bash_pos=30,
                    target_bash_neg=15,
                    max_per_repo=4,
                    pilot_mode=True,
                    seed=args.seed,
                ),
            )
        )
        all_samples.extend(
            _run_or_load(
                "s2_longcite",
                lambda: build_2026_longcite(
                    qreg, target_en_loc=80, target_en_unclosed=20, target_zh_loc=20, target_zh_unclosed=10, seed=args.seed
                ),
            )
        )
        all_samples.extend(
            _run_or_load(
                "s3_vspans",
                lambda: build_2026_verbatim_spans(
                    qreg, target_acl_pos=30, target_acl_neg=35, target_rag_pos=55, target_rag_neg=35, target_wiki_ctrl=55, seed=args.seed
                ),
            )
        )
        all_samples.extend(
            _run_or_load(
                "s4_md25",
                lambda: build_2026_multidoc_2025(qreg, target_loc=40, target_unclosed=25, target_conflict=18, seed=args.seed),
            )
        )
        all_samples.extend(
            _run_or_load(
                "s5_meetings_sci",
                lambda: build_2026_meetings_and_science(
                    qreg, target_mytown_global=30, target_mytown_local=25, target_sci_global=30, seed=args.seed
                ),
            )
        )
        all_samples.extend(
            _run_or_load(
                "s6_conflicts",
                lambda: build_2026_real_conflicts(qreg, max_rag_conflicts=45, max_wiki_contradict=22),
            )
        )
    else:
        all_samples.extend(
            _run_or_load(
                "s1_oswe",
                lambda: build_2026_open_swe_traces(
                    qreg,
                    target_read_pos=3000,
                    target_read_neg=850,
                    target_read_unclosed=350,
                    target_bash_pos=450,
                    target_bash_neg=550,
                    max_per_repo=24,
                    use_cached_shards_only=True,
                    seed=args.seed,
                ),
            )
        )
        lc_samples_raw = _run_or_load(
            "s2_longcite",
            lambda: build_2026_longcite(
                qreg, target_en_loc=2600, target_en_unclosed=450, target_zh_loc=750, target_zh_unclosed=200, max_rows=14000, seed=args.seed
            ),
        )
        # Ensure ZERO embedded `\n` in cached LongCite checkpoints (Neon P0-3 permanent guard!)
        if any(any("\n" in ln or "\r" in ln for ln in s.lines) for s in lc_samples_raw):
            lc_samples_raw = sanitize_embedded_newlines(lc_samples_raw)
            save_jsonl(lc_samples_raw, src_ckpt_dir / "s2_longcite.jsonl")
            print(f"[ckpt sanitized] s2_longcite: {len(lc_samples_raw)} newline-free samples", flush=True)
        # Keep all 3,692 clean LongCite EN+ZH docs (strong >=40K tail for G-09!)
        lc_samples = list(lc_samples_raw)
        all_samples.extend(lc_samples)
        all_samples.extend(
            _run_or_load(
                "s2b_longcite_xneg",
                lambda: augment_longcite_crossdoc_negatives(lc_samples, qreg, target_en_neg=680, target_zh_neg=220, seed=args.seed),
            )
        )
        all_samples.extend(
            _run_or_load(
                "s3_vspans",
                lambda: build_2026_verbatim_spans(
                    qreg,
                    target_acl_pos=580,
                    target_acl_neg=240,
                    target_rag_pos=550,
                    target_rag_neg=420,
                    target_wiki_ctrl=550,
                    target_yn_ctrl=2400,
                    seed=args.seed,
                ),
            )
        )
        all_samples.extend(
            _run_or_load(
                "s4_md25",
                lambda: build_2026_multidoc_2025(qreg, target_loc=800, target_unclosed=600, target_conflict=170, seed=args.seed),
            )
        )
        all_samples.extend(
            _run_or_load(
                "s5_meetings_sci",
                lambda: build_2026_meetings_and_science(
                    qreg, target_mytown_global=500, target_mytown_local=300, target_sci_global=420, seed=args.seed
                ),
            )
        )
        all_samples.extend(
            _run_or_load(
                "s6_conflicts",
                lambda: build_2026_real_conflicts(qreg, max_rag_conflicts=458, max_wiki_contradict=253),
            )
        )

    # Global fast Rust `rensa` near-duplicate removal across all 6 sources
    before_dedup = len(all_samples)
    all_samples, n_dups = deduplicate_samples_rensa(all_samples, jaccard_threshold=0.75)
    print(f"Rensa dedup: {before_dedup} -> {len(all_samples)} (dropped {n_dups} near-dups)", flush=True)

    # Disjoint split by canonical entity key (guaranteed 0 cross-split entity tears!)
    splits: dict[str, list[SpotlightSample]] = {"train": [], "val_select": [], "val_calib": []}
    for s in all_samples:
        sp = str((s.meta or {}).get("split") or "train")
        splits.setdefault(sp, splits["train"]).append(s)

    # Also ensure every split is deterministically shuffled before saving (good practice alongside shuffled CV!)
    import random as _rand

    for sp_name, items in splits.items():
        _rand.Random(args.seed).shuffle(items)
        save_jsonl(items, args.out_dir / f"{sp_name}.jsonl")

    expected_doms = ["code_swe", "cli_bash", "long_doc", "academic_rag", "finance_sec", "gov_meeting", "web_multi", "wiki_doc"]
    rep = audit_dataset(
        splits["train"],
        val_select=splits["val_select"],
        val_calib=splits["val_calib"],
        quarantine=qreg,
        pilot_mode=args.pilot,
        expected_domains=expected_doms,
        min_per_expected_domain=(5 if args.pilot else 100),
    )
    rep["build_summary"] = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "before_dedup": before_dedup,
        "after_dedup": len(all_samples),
        "n_dups_dropped": n_dups,
        "domain_counts_train": dict(Counter(s.domain for s in splits["train"])),
        "source_counts_train": dict(Counter(str((s.meta or {}).get("source_dataset") or "") for s in splits["train"])),
    }
    (args.out_dir / "audit_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
    sys.exit(0 if rep["all_pass"] else 2)


if __name__ == "__main__":
    main()
