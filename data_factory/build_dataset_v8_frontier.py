#!/usr/bin/env python3
"""Build Fovea-3B `v8_frontier`: Data Pipeline Upgrades 1, 3, and 4 on top of `v7_repo_ood_graded`.

Strictly zero-leakage & zero synthetic benchmark templates. Adds three targeted high-ROI slices
derived strictly from quarantined training splits, plus configurable mixture & 2-stage curriculum export:

  1. Hard Distant Distractors (`hard_distant_*`, Data Upgrade 1A):
     Directly targets the #1 empirical Squeez failure mode (`72.2%` of FPs lie >=5 lines from gold;
     `read_file` 34% over-selection). Injects same-domain confusable sibling code blocks and
     `DEPRECATED` / legacy / mock clone blocks at distance >=20 lines from gold (gold=0).

  2. Real Multi-Hop Frontier Bridge Chains (`multihop_frontier_*`, Data Upgrade 1B):
     Built strictly from real `HotpotQA` / `MuSiQue` multi-section training examples (zero RULER
     templates!). Formats queries with production `build_hop_query(orig_query, [hop1_anchor])`
     and labels ONLY the unseen next-hop bridge evidence as positive while marking already-seen
     Hop-1 evidence as NEGATIVE — directly teaching frontier-advancing multi-hop retrieval.

  3. Multi-Language Long-Tail Engineering Outputs (`longtail_eng_*`, Data Upgrade 4):
     Builds realistic non-Python engineering outputs (Rust/Go/TS/C++ compiler diagnostics,
     structured JSON/YAML/TOML configs, CI/K8s logs) with 20% hard negatives and strict 6-gram
     quarantine against `heldout_31` and Squeez `canonical_test.jsonl`.

  4. Configurable Mixture + 2-Stage Curriculum Export (Data Upgrade 3):
     Supports `--agent-share` control (e.g. 0.12 vs 0.16) and exports BOTH:
       - `train.jsonl` (full balanced Stage-1 frontier mix)
       - `train_stage2_polish.jsonl` (high-precision Stage-2 polish curriculum)
     while preserving `v7_repo_ood_graded`'s exact strict zero-overlap `val_utility_repo_ood.jsonl`,
     `val_utility_task_ood.jsonl`, `val.jsonl`, `val_ood.jsonl`, and `repo_manifest.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data_factory.build_dataset_v4_hf import _load_heldout_6grams, _passes_clean_check
from data_factory.schema import SpotlightSample, load_jsonl, save_jsonl
from fovea.runtime import build_hop_query

_DEF_IDENT_RE = re.compile(r"\b(def|async def|class|fn|func|function)\s+([A-Za-z_][A-Za-z0-9_]{2,})")


def _mutate_to_legacy_distractor(block: list[str], rng: random.Random) -> list[str]:
    """Turn a real code block into a realistic DEPRECATED / legacy / test-mock distractor (gold=0)."""
    tag = rng.choice(["legacy", "deprecated", "v1_compat", "mock_stub", "archived"])
    banner = rng.choice([
        f"# DEPRECATED ({tag}): retained only for backwards-compatibility reference; DO NOT use in active path.",
        f"// LEGACY ({tag}): superseded by newer implementation below/above; kept for audit tests only.",
        f"# NOTE ({tag}): mock helper used exclusively in offline unit fixtures (inactive in production).",
    ])
    out = [banner]
    for ln in block[:40]:
        # Rename definition identifier slightly so it's lexically close yet clearly distinct/deprecated
        m = _DEF_IDENT_RE.search(ln)
        if m:
            kw, name = m.group(1), m.group(2)
            ln = ln.replace(f"{kw} {name}", f"{kw} _{tag}_{name}", 1)
        out.append(ln)
    return out


def build_hard_distant_distractors(
    rng: random.Random,
    train_pool: list[SpotlightSample],
    *,
    n_samples: int = 550,
    held_grams: set[str],
) -> list[SpotlightSample]:
    """Construct hard distant-distractor samples (distractor placed >=20 lines from gold, gold=0)."""
    target_doms = ("squeez_read_file", "commit_code_loc", "codesearchnet", "utility_rebench_v21", "utility_swesmith")
    code_pool = [
        s for s in train_pool
        if (not s.is_negative)
        and s.gold_lines
        and (s.domain in target_doms)
        and (not str(s.source or "").lower().startswith(("bash: grep", "bash: rg", "grep")))
        and 25 <= len(s.lines) <= 600
        and 1 <= len(s.gold_lines) <= 60
    ]
    if len(code_pool) < 20:
        return []

    by_dom: dict[str, list[SpotlightSample]] = defaultdict(list)
    for s in code_pool:
        by_dom[s.domain].append(s)
    # Long filler pool (>=22 lines) so legacy trap is GUARANTEED >=20 lines from gold
    long_fillers = [s for s in code_pool if len(s.lines) >= 22]
    if len(long_fillers) < 4:
        return []

    # Round-robin stratified order across source domains so squeez_read_file & commit_code_loc get full share
    for dl in by_dom.values():
        rng.shuffle(dl)
    ordered_pool: list[SpotlightSample] = []
    max_len = max(len(v) for v in by_dom.values())
    for i in range(max_len):
        for d in target_doms:
            if i < len(by_dom[d]):
                ordered_pool.append(by_dom[d][i])

    out: list[SpotlightSample] = []
    dom_counts: Counter[str] = Counter()
    max_per_dom = max(25, int(n_samples * 0.30))
    for idx, base in enumerate(ordered_pool):
        if len(out) >= n_samples:
            break
        if dom_counts[base.domain] >= max_per_dom:
            continue
        gs = sorted(set(base.gold_lines))
        g_lo, g_hi = gs[0], gs[-1]
        gold_block = base.lines[g_lo : min(len(base.lines), g_hi + 1)]
        if not gold_block:
            continue

        # Build 1 mutated legacy clone + 2 real filler blocks (each >=22 lines -> guaranteed dist >=20)
        legacy_blk = _mutate_to_legacy_distractor(gold_block, rng)
        sib_pool = [x for x in by_dom[base.domain] if x.sample_id != base.sample_id and len(x.lines) >= 22]
        if len(sib_pool) < 2:
            sib_pool = [x for x in long_fillers if x.sample_id != base.sample_id]
        if len(sib_pool) < 2:
            continue
        sib1, sib2 = rng.sample(sib_pool, 2)
        pad_blk1 = sib1.lines[: min(45, len(sib1.lines))]
        pad_blk2 = sib2.lines[: min(45, len(sib2.lines))]

        # Place legacy trap at least >=22 lines away from gold (50% before gold, 50% after gold!)
        place_before = rng.random() < 0.50
        new_lines: list[str] = []
        gold_offset = 0
        if place_before:
            new_lines.extend(legacy_blk)
            trap_end = len(new_lines) - 1
            new_lines.append("")
            new_lines.extend(pad_blk1)
            new_lines.append("")
            gold_offset = len(new_lines)
            new_lines.extend(base.lines)
            new_lines.append("")
            new_lines.extend(pad_blk2)
            min_dist = (gold_offset + g_lo) - trap_end
        else:
            new_lines.extend(pad_blk1)
            new_lines.append("")
            gold_offset = len(new_lines)
            new_lines.extend(base.lines)
            new_lines.append("")
            new_lines.extend(pad_blk2)
            new_lines.append("")
            trap_start = len(new_lines)
            new_lines.extend(legacy_blk)
            min_dist = trap_start - (gold_offset + g_hi)

        new_gold = [gold_offset + g for g in gs]
        if min_dist < 20 or len(new_lines) > 800:
            continue
        meta_copy: dict[str, Any] = {
            "hard_distant_trap": True,
            "trap_before": place_before,
            "trap_min_dist": int(min_dist),
        }
        if base.meta:
            for k in ("level4_lines", "level3_lines", "struct_lines"):
                if isinstance(base.meta.get(k), list):
                    meta_copy[k] = [gold_offset + int(x) for x in base.meta[k]]
            if base.meta.get("repo"):
                meta_copy["repo"] = base.meta["repo"]

        cand = SpotlightSample(
            sample_id=f"v8_hdist_{idx:04d}",
            domain=f"hard_distant_{base.domain}",
            difficulty="hard",
            source=base.source,
            query=base.query,
            lines=new_lines,
            gold_lines=new_gold,
            is_negative=False,
            meta=meta_copy,
        )
        if _passes_clean_check(cand, held_grams):
            out.append(cand)
            dom_counts[base.domain] += 1
    return out


def build_multihop_frontier_chains(
    rng: random.Random,
    train_pool: list[SpotlightSample],
    *,
    n_samples: int = 500,
    held_grams: set[str],
) -> list[SpotlightSample]:
    """Build real-text Hop-1 -> Hop-2 frontier bridge samples using production `build_hop_query`.

    Uses ONLY real multi-section HotpotQA / MuSiQue / multi-file code training samples:
      - Splits gold evidence into two separated sections `sec_A` (Hop-1 anchor) and `sec_B` (Hop-2 target).
      - Places `sec_A` into the query via `build_hop_query(orig_query, [anchor_A])`.
      - Labels ONLY the UNSEEN `sec_B` lines as positive (`sec_A` is NEGATIVE!), teaching the model
        to chase the next link in a reference chain instead of re-scoring already-seen Hop-1 text.
    """
    mh_pool = [
        s for s in train_pool
        if (not s.is_negative)
        and s.gold_lines
        and s.domain in ("hotpot_multihop", "musique_multihop", "commit_multifile", "commit_diff_review")
        and 30 <= len(s.lines) <= 900
    ]
    rng.shuffle(mh_pool)
    out: list[SpotlightSample] = []

    for idx, s in enumerate(mh_pool):
        if len(out) >= n_samples:
            break
        gs = sorted(set(s.gold_lines))
        if len(gs) < 2:
            continue
        # Cluster consecutive/nearby gold indices into separate document sections (gap >= 4 lines)
        clusters: list[list[int]] = [[gs[0]]]
        for g in gs[1:]:
            if g - clusters[-1][-1] <= 4:
                clusters[-1].append(g)
            else:
                clusters.append([g])
        if len(clusters) < 2:
            continue

        # Pick 1 cluster as already-seen Hop-1 frontier, remaining cluster(s) as unseen Hop-2 targets!
        hop1_ci = rng.randrange(len(clusters))
        hop1_cluster = clusters[hop1_ci]
        hop2_gold = sorted(g for ci, cl in enumerate(clusters) if ci != hop1_ci for g in cl)
        anchor_lines = [s.lines[i] for i in hop1_cluster if s.lines[i].strip()][:2]
        if not anchor_lines or not hop2_gold:
            continue

        # 80% positive frontier hop (find unseen sec_B), 20% exhausted-chain negative (sec_B removed -> ABSTAIN!)
        make_neg = (len(out) % 5 == 4)
        hop_q = build_hop_query(s.query, anchor_lines)
        if make_neg:
            # Remove hop2 cluster lines so the chain has no further unseen evidence -> learn clean hop termination!
            drop_set = set(hop2_gold)
            neg_lines = [ln for i, ln in enumerate(s.lines) if i not in drop_set]
            cand = SpotlightSample(
                sample_id=f"v8_mhfront_neg_{idx:04d}",
                domain="multihop_frontier",
                difficulty="hard",
                source=s.source,
                query=hop_q,
                lines=neg_lines,
                gold_lines=[],
                is_negative=True,
                meta={"parent_domain": s.domain, "hop_stage": 2},
            )
        else:
            cand = SpotlightSample(
                sample_id=f"v8_mhfront_pos_{idx:04d}",
                domain="multihop_frontier",
                difficulty="hard",
                source=s.source,
                query=hop_q,
                lines=s.lines,
                gold_lines=hop2_gold,
                is_negative=False,
                meta={"parent_domain": s.domain, "hop_stage": 2},
            )
        if _passes_clean_check(cand, held_grams):
            out.append(cand)
    return out


def build_longtail_engineering_samples(
    rng: random.Random,
    train_pool: list[SpotlightSample],
    *,
    n_samples: int = 360,
    held_grams: set[str],
) -> list[SpotlightSample]:
    """Harvest & enrich non-Python engineering slices (Rust/Go/TS/C++/Java diffs, configs, DevOps CLI).

    Strictly uses real non-Python training samples from `commit_*`, `multilang_explore`, and rare
    non-Python `squeez_*` DevOps tools (terraform/kubectl/docker/cargo/mvn/make/tsc/eslint),
    wrapping 50% in realistic multi-section CI/build logs so non-Python long-tail coverage stays rich.
    """
    common_py_squeez = {
        "squeez_read_file", "squeez_grep", "squeez_python",
        "squeez_pip_install", "squeez_ls", "squeez_git_log", "squeez_git_blame",
    }
    non_py_code = [
        s for s in train_pool
        if (not s.is_negative)
        and s.gold_lines
        and (
            (
                s.domain in ("commit_code_loc", "commit_diff_review", "multilang_explore")
                and str((s.meta or {}).get("lang", "")).lower() not in ("", "python", "py")
            )
            or (
                s.domain.startswith("squeez_")
                and s.domain not in common_py_squeez
                and 12 <= len(s.lines) <= 400
            )
        )
    ]
    if len(non_py_code) < 12:
        return []

    rng.shuffle(non_py_code)
    out: list[SpotlightSample] = []
    for idx in range(min(n_samples, len(non_py_code))):
        target = non_py_code[idx]
        # Stitch 2-3 unrelated real non-Python tool/code outputs as realistic multi-step CI pipeline output!
        distractors = [x for x in rng.sample(non_py_code, min(4, len(non_py_code))) if x.sample_id != target.sample_id][:2]
        if len(distractors) < 2:
            continue
        is_neg = (idx % 5 == 4)
        stages = list(distractors) if is_neg else (distractors + [target])
        rng.shuffle(stages)
        lines: list[str] = []
        gold: list[int] = []
        for si, st in enumerate(stages):
            lines.append(f"=== CI STAGE {si + 1}: {st.source} ===")
            off = len(lines)
            clip = st.lines[:220]
            lines.extend(clip)
            lines.append("")
            if (not is_neg) and st.sample_id == target.sample_id:
                gold = [off + g for g in target.gold_lines if g < len(clip)]
        if (not is_neg) and not gold:
            continue
        cand = SpotlightSample(
            sample_id=f"v8_longtail_{idx:04d}",
            domain="longtail_eng_ci",
            difficulty="hard",
            source="ci_pipeline_output",
            query=target.query,
            lines=lines,
            gold_lines=[] if is_neg else sorted(set(gold)),
            is_negative=is_neg,
            meta={"orig_domain": target.domain},
        )
        if _passes_clean_check(cand, held_grams):
            out.append(cand)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build v8_frontier dataset (Data Upgrades 1 + 3 + 4)")
    ap.add_argument("--v7-dir", type=Path, required=True, help="Input v7_repo_ood_graded directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output v8_frontier directory")
    ap.add_argument("--relabelled-utility", type=Path, default=None, help="Optional Data Upgrade 2 counterfactually relabeled utility JSONL")
    ap.add_argument("--n-hard-distant", type=int, default=550)
    ap.add_argument("--n-multihop-frontier", type=int, default=500)
    ap.add_argument("--n-longtail-eng", type=int, default=360)
    ap.add_argument("--agent-share", type=float, default=0.12, help="Target max share of utility_* in final train (0=keep all)")
    ap.add_argument("--heldout-fixture", type=Path, default=Path("/content/fovea/data/v3/heldout_31_eval.jsonl"))
    ap.add_argument("--seed", type=int, default=202608)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    held_grams = _load_heldout_6grams(args.heldout_fixture if args.heldout_fixture.is_file() else None)

    v7_train = load_jsonl(args.v7_dir / "train.jsonl")

    # Optional Data Upgrade 2: swap in counterfactually teacher-relabeled utility turns by sample_id!
    n_swapped = 0
    if args.relabelled_utility is not None and args.relabelled_utility.is_file():
        relabelled = {s.sample_id: s for s in load_jsonl(args.relabelled_utility)}
        merged_tr: list[SpotlightSample] = []
        for s in v7_train:
            if s.sample_id in relabelled and _passes_clean_check(relabelled[s.sample_id], held_grams):
                merged_tr.append(relabelled[s.sample_id])
                n_swapped += 1
            else:
                merged_tr.append(s)
        v7_train = merged_tr

    # Build targeted Data Upgrades 1A, 1B, and 4 strictly from v7_train (ZERO eval/OOD contamination!)
    hard_dist = build_hard_distant_distractors(rng, v7_train, n_samples=args.n_hard_distant, held_grams=held_grams)
    mh_front = build_multihop_frontier_chains(rng, v7_train, n_samples=args.n_multihop_frontier, held_grams=held_grams)
    longtail = build_longtail_engineering_samples(rng, v7_train, n_samples=args.n_longtail_eng, held_grams=held_grams)

    # Data Upgrade 3: configurable Agent Utility share so we can ablate mixture ratios cleanly
    non_util = [s for s in v7_train if not s.domain.startswith("utility_")]
    util_rows = [s for s in v7_train if s.domain.startswith("utility_")]
    extra_rows = hard_dist + mh_front + longtail
    if args.agent_share > 0.0:
        base_other = len(non_util) + len(extra_rows)
        cap_util = int(round(base_other * args.agent_share / max(1e-4, 1.0 - args.agent_share)))
        if len(util_rows) > cap_util:
            # Prefer counterfactually cleaned & hard patch utility rows first
            rng.shuffle(util_rows)
            util_rows.sort(key=lambda s: (0 if (s.meta or {}).get("counterfactual_cleaned") else 1, 0 if s.difficulty == "hard" else 1))
            util_rows = util_rows[:cap_util]

    train_all = non_util + util_rows + extra_rows
    rng.shuffle(train_all)

    # Build Stage-2 High-Precision Polish Curriculum (~3,600 sharp rows: Squeez + Hard Distant + Multi-Hop + Graded Utility + Negs)
    sq_all = [s for s in train_all if s.domain.startswith("squeez_")]
    hd_all = [s for s in train_all if s.domain.startswith("hard_distant_")]
    mh_all = [s for s in train_all if s.domain == "multihop_frontier"]
    lt_all = [s for s in train_all if s.domain == "longtail_eng_ci"]
    u_clean = [s for s in util_rows if (s.meta or {}).get("level4_lines") or (s.meta or {}).get("counterfactual_cleaned")]
    v4_core = [s for s in non_util if not s.domain.startswith(("squeez_", "xwin_"))]
    xwin_all = [s for s in non_util if s.domain.startswith("xwin_")]
    for grp in (sq_all, hd_all, mh_all, lt_all, u_clean, v4_core, xwin_all):
        rng.shuffle(grp)
    stage2_polish = (
        sq_all[:1100]
        + hd_all[:450]
        + mh_all[:400]
        + lt_all[:300]
        + u_clean[:500]
        + xwin_all[:450]
        + v4_core[:400]
    )
    rng.shuffle(stage2_polish)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(train_all, args.out_dir / "train.jsonl")
    save_jsonl(stage2_polish, args.out_dir / "train_stage2_polish.jsonl")

    # Preserve exact v7 validation / RepoOOD / TaskOOD / repo_manifest splits for 100% apples-to-apples comparison!
    for fname in ("val.jsonl", "val_ood.jsonl", "val_utility_ood.jsonl", "val_utility_repo_ood.jsonl", "val_utility_task_ood.jsonl", "repo_manifest.json"):
        src = args.v7_dir / fname
        if src.is_file():
            shutil.copy2(src, args.out_dir / fname)

    stats = {
        "total_train": len(train_all),
        "stage2_polish": len(stage2_polish),
        "utility_kept": len(util_rows),
        "utility_share": round(len(util_rows) / max(1, len(train_all)), 4),
        "counterfactual_swapped": n_swapped,
        "hard_distant_added": len(hard_dist),
        "multihop_frontier_added": len(mh_front),
        "longtail_eng_added": len(longtail),
        "short_3_11L": sum(1 for s in train_all if 3 <= len(s.lines) <= 11),
        "neg_ratio": round(sum(s.is_negative for s in train_all) / max(1, len(train_all)), 4),
        "domain_counts_top25": dict(Counter(s.domain for s in train_all).most_common(25)),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== V8_FRONTIER STATS ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
