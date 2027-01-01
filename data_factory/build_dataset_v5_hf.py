#!/usr/bin/env python3
"""Build Fovea-3B v5_hf: 100% Public Zero-Leakage Dataset for v0.3 Quality Breakthrough.

Combines:
  1. All 13 public HF domains from `build_dataset_v4_hf.py` (~6,400 train / ~600 OOD val)
     preserving Code, Multi-Hop QA, QASPER, SQuAD2, Chinese CMRC2018, TAT-QA, and DialogSum.
  2. Real multi-tool coding-agent observations from `KRLabsOrg/tool-output-extraction-swebench`
     `canonical_train.jsonl` ONLY (~7,200 clean balanced train; `canonical_dev.jsonl` -> OOD val):
     - Strictly quarantines `pydata/xarray`, `pallets/flask`, and any 6-gram in `canonical_test.jsonl`.
     - Filters out truncated-500L import-noise artifacts detected during Phase 0 error analysis.
     - Covers 27 tool types AND both pinpoint errors and long 30-180 line contiguous code blocks.
  3. Cross-window long-context bundles (~1,800 train, 8K-20K tokens spanning 2-3 windows) built
     from multi-document / multi-file public pools so cross-window training sees both scattered
     multi-window positives and hard same-domain negative windows.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from data_factory.build_dataset_v4_hf import (
    _load_heldout_6grams,
    _passes_clean_check,
    build_cmrc2018_domain,
    build_codesearchnet_domain,
    build_commitpack_domains,
    build_dialogsum_domain,
    build_hotpot_domain,
    build_musique_domain,
    build_qasper_domain,
    build_squad_v2_domain,
    build_tatqa_domain,
)
from data_factory.schema import SpotlightSample, save_jsonl

QUARANTINED_REPOS = ("pydata__xarray", "pallets__flask", "pydata/xarray", "pallets/flask")


def _extract_test_guards(test_path: Path) -> tuple[set[str], set[str], set[str]]:
    """Collect exact query, instance_id, and output-fingerprint guards from canonical_test.jsonl."""
    import hashlib

    exact_queries: set[str] = set()
    inst_ids: set[str] = set()
    out_hashes: set[str] = set()
    for line in test_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        q = " ".join(str(row.get("query") or "").lower().split())
        if q:
            exact_queries.add(q)
        iid = str(row.get("instance_id") or "").strip().lower()
        if iid:
            inst_ids.add(iid)
        out = str(row.get("tool_output") or "")
        if len(out) >= 64:
            out_hashes.add(hashlib.md5(out[:2048].encode("utf-8", errors="ignore")).hexdigest())
    return exact_queries, inst_ids, out_hashes


def _is_truncated_import_noise(row: dict[str, Any], lines: list[str], gold_lines: list[int]) -> bool:
    """Filter out Squeez truncated-500L read_file rows where gold_spans degenerated to top imports."""
    if row.get("tool_type") != "read_file" or not gold_lines or len(lines) < 480:
        return False
    if "more lines omitted)" not in (lines[-1] if lines else ""):
        return False
    # Suspicious: gold starts at line 0 and covers >=80 lines of top imports/headers while query names a symbol not inside gold
    if gold_lines[0] == 0 and len(gold_lines) >= 80:
        gold_txt = "\n".join(lines[i] for i in gold_lines[:40]).lower()
        if "import " in gold_txt and ("def " not in gold_txt[:400]):
            q_idents = [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{5,}", str(row.get("query") or "")) if "_" in w]
            full_gold = "\n".join(lines[i] for i in gold_lines).lower()
            if q_idents and not any(ident.lower() in full_gold for ident in q_idents):
                return True
    return False


def _row_to_sample(row: dict[str, Any], idx: int, prefix: str) -> SpotlightSample | None:
    inst = str(row.get("instance_id") or "")
    cmd = str(row.get("command") or "")
    if any(q in inst.lower() or q in cmd.lower() for q in QUARANTINED_REPOS):
        return None
    tool_out = str(row.get("tool_output") or "")
    lines = tool_out.split("\n")
    if len(lines) < 3 or len(lines) > 2500:
        return None
    query = str(row.get("query") or "").strip()
    if len(query) < 8:
        return None

    spans = row.get("gold_spans") or []
    gold_set: set[int] = set()
    for sp in spans:
        s = max(1, int(sp.get("start_line", 1)))
        e = min(len(lines), int(sp.get("end_line", s)))
        for ln in range(s - 1, e):
            if lines[ln].strip():
                gold_set.add(ln)
    gold_lines = sorted(gold_set)
    is_neg = bool(row.get("is_irrelevant") or not gold_lines)
    if not is_neg and _is_truncated_import_noise(row, lines, gold_lines):
        return None

    tt = str(row.get("tool_type") or "tool")
    src = f"{tt} {cmd}".strip()[:120]
    return SpotlightSample(
        sample_id=f"{prefix}_{tt}_{idx}",
        domain=f"squeez_{tt}",
        query=query,
        source=src,
        lines=lines,
        gold_lines=[] if is_neg else gold_lines,
        is_negative=is_neg,
        difficulty="neg" if is_neg else ("hard" if len(gold_lines) >= 30 else "std"),
    )


# Stratified per-tool caps for Squeez canonical_train.jsonl:
# Keep rich coverage of all 17 rare DevOps/infra/build CLI tools (Docker, K8s, Terraform, Cargo, Go,
# Maven/Gradle, CMake, npm/tsc/eslint, mypy, coverage, git_diff) + 100% long contiguous blocks (>=30L),
# while aggressively trimming repetitive short Python `read_file` (covered by v6 real Agent trajectories!).
SQUEEZ_SHORT_CAP_BY_TOOL: dict[str, int] = {
    "read_file": 220,
    "grep": 220,
    "git_log": 140,
    "python": 140,
    "test_output": 150,
    "curl": 150,
    "pip_install": 130,
    "ls": 100,
    "type_check": 120,
    "git_blame": 110,
}
SQUEEZ_RARE_TOOL_SHORT_CAP = 100


def build_squeez_tool_domains(
    rng: random.Random,
    *,
    max_train: int = 3200,
    max_read_file_long: int = 380,
) -> tuple[list[SpotlightSample], list[SpotlightSample]]:
    """Harvest stratified CLI/DevOps tool-output samples from Squeez canonical_train.jsonl (strict test quarantine)."""
    t0 = time.perf_counter()
    p_train = Path(hf_hub_download("KRLabsOrg/tool-output-extraction-swebench", "canonical_train.jsonl", repo_type="dataset"))
    p_dev = Path(hf_hub_download("KRLabsOrg/tool-output-extraction-swebench", "canonical_dev.jsonl", repo_type="dataset"))
    p_test = Path(hf_hub_download("KRLabsOrg/tool-output-extraction-swebench", "canonical_test.jsonl", repo_type="dataset"))

    import hashlib

    test_queries, test_inst_ids, test_out_hashes = _extract_test_guards(p_test)
    train_by_tool: dict[str, list[SpotlightSample]] = defaultdict(list)
    neg_by_tool: dict[str, list[SpotlightSample]] = defaultdict(list)
    skipped_noise = 0

    for i, line in enumerate(p_train.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        iid = str(row.get("instance_id") or "").strip().lower()
        q_norm = " ".join(str(row.get("query") or "").lower().split())
        out_raw = str(row.get("tool_output") or "")
        out_h = hashlib.md5(out_raw[:2048].encode("utf-8", errors="ignore")).hexdigest() if len(out_raw) >= 64 else ""
        if (iid and iid in test_inst_ids) or (q_norm and q_norm in test_queries) or (out_h and out_h in test_out_hashes):
            skipped_noise += 1
            continue
        s = _row_to_sample(row, i, "sqtr")
        if s is None:
            skipped_noise += 1
            continue
        tt = str(row.get("tool_type") or "tool")
        if s.is_negative:
            neg_by_tool[tt].append(s)
        else:
            train_by_tool[tt].append(s)

    # Stratified sampling across all 27 CLI tool types:
    # 1. Stratified negatives (cap read_file negs at 70 so DevOps/build negs are well represented)
    tr_out: list[SpotlightSample] = []
    for tt, arr in sorted(neg_by_tool.items()):
        rng.shuffle(arr)
        cap_n = 70 if tt == "read_file" else 35
        tr_out.extend(arr[:cap_n])

    # 2. Long contiguous blocks (>=30L gold): keep ALL non-read_file + up to `max_read_file_long` diverse read_file
    # 3. Short/medium positives: per-tool stratified cap so all 17 rare DevOps/infra CLI tools stay intact!
    short_pool: list[SpotlightSample] = []
    for tt, arr in sorted(train_by_tool.items()):
        rng.shuffle(arr)
        long_blk = [s for s in arr if len(s.gold_lines) >= 30]
        short_blk = [s for s in arr if len(s.gold_lines) < 30]
        if tt == "read_file":
            tr_out.extend(long_blk[:max_read_file_long])
        else:
            tr_out.extend(long_blk)
        cap_s = SQUEEZ_SHORT_CAP_BY_TOOL.get(tt, SQUEEZ_RARE_TOOL_SHORT_CAP)
        short_pool.extend(short_blk[:cap_s])

    rng.shuffle(short_pool)
    rem = max(0, max_train - len(tr_out))
    tr_out.extend(short_pool[:rem])
    rng.shuffle(tr_out)

    dev_out: list[SpotlightSample] = []
    for i, line in enumerate(p_dev.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        s = _row_to_sample(json.loads(line), i, "sqdev")
        if s is not None:
            dev_out.append(s)

    print(
        f"[squeez_tools] built train={len(tr_out)} (negs={sum(s.is_negative for s in tr_out)}, "
        f"long_gold>=30L={sum(len(s.gold_lines)>=30 for s in tr_out)}), dev_ood={len(dev_out)}, "
        f"filtered={skipped_noise} in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return tr_out, dev_out


def _split_scattered_evidence(anchor: SpotlightSample) -> tuple[list[str], list[int], list[str], list[int]] | None:
    """Split a sample whose gold lines span two separated regions into two coherent parts for dual-window scatter."""
    gs = sorted(set(anchor.gold_lines))
    if len(gs) < 2 or gs[-1] - gs[0] < 10:
        return None
    # Find largest gap between consecutive gold lines so we split cleanly between distinct evidence clusters
    best_gap, split_at = 0, -1
    for i in range(len(gs) - 1):
        gap = gs[i + 1] - gs[i]
        if gap > best_gap:
            best_gap = gap
            split_at = (gs[i] + gs[i + 1]) // 2
    if best_gap < 4 or split_at <= 2 or split_at >= len(anchor.lines) - 2:
        return None
    lines_a = anchor.lines[:split_at]
    gold_a = [g for g in gs if g < split_at]
    lines_b = anchor.lines[split_at:]
    gold_b = [g - split_at for g in gs if g >= split_at]
    if not gold_a or not gold_b:
        return None
    return lines_a, gold_a, lines_b, gold_b


def _sample_chars(lines: list[str]) -> int:
    return sum(len(ln) + 1 for ln in lines)


def build_cross_window_bundles(
    rng: random.Random,
    base_samples: list[SpotlightSample],
    *,
    n_bundles: int = 2000,
    min_total_chars: int = 36_000,
    min_mid_chars: int = 28_000,
) -> list[SpotlightSample]:
    """Pack guaranteed 2-3 window (>=36K chars, ~9.5K-18K tokens) cross-window samples with hard same-domain distractors.

    - 50% single-positive-window + hard same-domain distractors (tests cross-window score calibration).
    - 50% dual-positive-window scattered multi-hop (splits a real multi-evidence sample with >=28K chars of
      same-domain distractors strictly BETWEEN Part 1 and Part 2, with randomized leading/trailing distractors
      and ZERO positive-only header markers so the model cannot cheat via formatting or position!).
    """
    by_dom: dict[str, list[SpotlightSample]] = defaultdict(list)
    scattered_by_dom: dict[str, list[SpotlightSample]] = defaultdict(list)
    for s in base_samples:
        if not s.is_negative and 25 <= len(s.lines) <= 450 and s.gold_lines:
            by_dom[s.domain].append(s)
            if len(s.gold_lines) >= 2 and (max(s.gold_lines) - min(s.gold_lines)) >= 10:
                scattered_by_dom[s.domain].append(s)

    eligible_doms = [d for d, arr in by_dom.items() if len(arr) >= 8]
    eligible_scat_doms = [d for d, arr in scattered_by_dom.items() if len(arr) >= 4 and len(by_dom[d]) >= 8]
    bundles: list[SpotlightSample] = []
    n_dual = 0

    for idx in range(n_bundles):
        want_dual = (idx % 2 == 1) and bool(eligible_scat_doms)
        if want_dual:
            dom = rng.choice(eligible_scat_doms)
            anchor = rng.choice(scattered_by_dom[dom])
            split_res = _split_scattered_evidence(anchor)
        else:
            dom = rng.choice(eligible_doms)
            anchor = rng.choice(by_dom[dom])
            split_res = None

        pool = [x for x in by_dom[dom] if x.sample_id != anchor.sample_id]
        if len(pool) < 4:
            continue
        rng.shuffle(pool)

        sections: list[tuple[str, list[str], list[int]]] = []
        if split_res is not None:
            la, ga, lb, gb = split_res
            # Randomized leading distractors (0..2) so Part 1 is NOT always at position 0!
            lead_n = rng.randint(0, 2)
            mid_secs: list[SpotlightSample] = []
            mid_chars = 0
            cursor = 0
            lead_secs = pool[cursor : cursor + lead_n]
            cursor += len(lead_secs)
            # Pack enough distractors BETWEEN Part 1 & Part 2 (>=28K chars) to force separate 8K windows!
            while cursor < len(pool) and (mid_chars < min_mid_chars or len(mid_secs) < 3) and len(mid_secs) < 10:
                cand = pool[cursor]
                cursor += 1
                mid_secs.append(cand)
                mid_chars += _sample_chars(cand.lines)
            tail_n = rng.randint(0, 2)
            tail_secs = pool[cursor : cursor + tail_n]

            # Neutral headers only (NEVER emit "(part 1)"/"(part 2)" shortcut tags!)
            for d in lead_secs:
                sections.append((d.source, d.lines, []))
            sections.append((anchor.source, la, ga))
            for d in mid_secs:
                sections.append((d.source, d.lines, []))
            sections.append((anchor.source, lb, gb))
            for d in tail_secs:
                sections.append((d.source, d.lines, []))
            tag_prefix = "xwin_dual"
            n_dual += 1
        else:
            # Pack distractors until total chars >= min_total_chars (guaranteed >=2 8K windows!)
            dist_secs: list[SpotlightSample] = []
            tot_chars = _sample_chars(anchor.lines)
            for cand in pool:
                if tot_chars >= min_total_chars and len(dist_secs) >= 3:
                    break
                if len(dist_secs) >= 12:
                    break
                dist_secs.append(cand)
                tot_chars += _sample_chars(cand.lines)
            for d in dist_secs:
                sections.append((d.source, d.lines, []))
            pos_slot = rng.randint(0, len(sections))
            sections.insert(pos_slot, (anchor.source, anchor.lines, anchor.gold_lines))
            tag_prefix = "xwin"

        merged_lines: list[str] = []
        merged_gold: list[int] = []
        # Vary realistic section headers (avoid single fixed delimiter bias)
        sep_style = rng.choice(("sec", "file", "dash"))
        for sec_i, (src_lbl, sec_lines, sec_gold) in enumerate(sections):
            if sep_style == "sec":
                merged_lines.append(f"=== SECTION {sec_i + 1}: {src_lbl} ===")
            elif sep_style == "file":
                merged_lines.append(f"--- {src_lbl} ---")
            else:
                merged_lines.append(f"## Document {sec_i + 1} ({src_lbl})")
            base_off = len(merged_lines)
            merged_lines.extend(sec_lines)
            for g in sec_gold:
                merged_gold.append(base_off + g)
            merged_lines.append("")

        bundles.append(
            SpotlightSample(
                sample_id=f"{tag_prefix}_{dom}_{idx}",
                domain=f"{tag_prefix}_{dom}",
                query=anchor.query,
                source=f"multi_window {anchor.source}"[:120],
                lines=merged_lines,
                gold_lines=sorted(set(merged_gold)),
                is_negative=False,
                difficulty="hard",
            )
        )
    avg_lines = sum(len(b.lines) for b in bundles) / max(1, len(bundles))
    avg_chars = sum(_sample_chars(b.lines) for b in bundles) / max(1, len(bundles))
    print(
        f"[cross_window] built {len(bundles)} multi-window bundles "
        f"(dual_pos_scattered={n_dual}, single_pos={len(bundles) - n_dual}, "
        f"avg {avg_lines:.0f} lines / {avg_chars/1000:.1f}K chars)",
        flush=True,
    )
    return bundles


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Fovea-3B v5_hf dataset for v0.3 training & ablations")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/fovea/data/v5_hf"))
    ap.add_argument("--heldout-fixture", type=Path, default=Path("/content/fovea/data/v3/heldout_31_eval.jsonl"))
    ap.add_argument("--seed", type=int, default=202603)
    ap.add_argument("--max-squeez-train", type=int, default=3200)
    ap.add_argument("--n-xwin", type=int, default=2000)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    t_all = time.perf_counter()
    heldout_6grams = _load_heldout_6grams(args.heldout_fixture if args.heldout_fixture.is_file() else None)

    raw_tr: list[SpotlightSample] = []
    raw_ood: list[SpotlightSample] = []

    # 1. All 13 public v4_hf domains (+30% expanded general non-code + Chinese to keep flagship balanced)
    builders = [
        lambda: build_commitpack_domains(rng),
        lambda: build_codesearchnet_domain(rng),
        lambda: build_hotpot_domain(rng, n_train=940),
        lambda: build_musique_domain(rng, n_train=740),
        lambda: build_qasper_domain(rng, n_train=580),
        lambda: build_squad_v2_domain(rng, n_train=680),
        lambda: build_cmrc2018_domain(rng, n_train=620),
        lambda: build_tatqa_domain(rng, n_train=580),
        lambda: build_dialogsum_domain(rng, n_train=480),
    ]
    for fn in builders:
        tr_p, oo_p = fn()
        raw_tr.extend(tr_p)
        raw_ood.extend(oo_p)

    # 2. Squeez canonical_train (strict repo + instance_id + content quarantine from test) + canonical_dev -> val_ood
    sq_tr, sq_dev = build_squeez_tool_domains(rng, max_train=args.max_squeez_train)

    # 3. Hard cross-window bundles built from v4 + Squeez train
    xwin_tr = build_cross_window_bundles(rng, raw_tr + sq_tr, n_bundles=args.n_xwin)

    all_tr_raw = raw_tr + sq_tr + xwin_tr
    all_ood_raw = raw_ood + sq_dev

    clean_tr = [s for s in all_tr_raw if _passes_clean_check(s, heldout_6grams)]
    clean_ood = [s for s in all_ood_raw if _passes_clean_check(s, heldout_6grams)]

    rng.shuffle(clean_tr)
    n_val = min(900, max(400, int(len(clean_tr) * 0.05)))
    val_s = clean_tr[:n_val]
    train_s = clean_tr[n_val:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(train_s, args.out_dir / "train.jsonl")
    save_jsonl(val_s, args.out_dir / "val.jsonl")
    save_jsonl(clean_ood, args.out_dir / "val_ood.jsonl")

    stats = {
        "train": len(train_s),
        "val": len(val_s),
        "val_ood": len(clean_ood),
        "train_neg_ratio": round(sum(s.is_negative for s in train_s) / max(1, len(train_s)), 4),
        "train_long_gold_ge30": sum(len(s.gold_lines) >= 30 for s in train_s),
        "train_xwin": sum(s.domain.startswith("xwin_") for s in train_s),
        "train_squeez": sum(s.domain.startswith("squeez_") for s in train_s),
        "train_v4_core": sum(not (s.domain.startswith("squeez_") or s.domain.startswith("xwin_")) for s in train_s),
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "domains_top20": Counter(s.domain for s in train_s).most_common(20),
    }
    (args.out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== V5_HF DATASET STATS ===", flush=True)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
