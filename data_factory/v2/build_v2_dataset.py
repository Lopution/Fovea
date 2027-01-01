#!/usr/bin/env python3
"""Build Fovea v2 100% Pure-Natural Zero-Synthesis Dataset (Pilot or Full) & Run 11-Gate Audit.

Zero fabricated text, zero synthetic query templates, zero heuristic token-matching labels,
zero random cross-document negative splicing, and zero SWE-bench/Squeez leakage!

Usage (zero-cost pure-natural L0 pilot):
    python data_factory/v2/build_v2_dataset.py --out-dir data/v2_pilot --pilot

With L1 multi-source trajectory annotation (primary annotator + cross-family blind verifier):
    python data_factory/v2/build_v2_dataset.py --out-dir data/v2_pilot --pilot --enable-l1 \\
      --annotator-url ... --annotator-model ... --verifier-url ... --verifier-model ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.schema import SpotlightSample, save_jsonl
from data_factory.v2.audit_dataset import audit_dataset
from data_factory.v2.builders_l0 import (
    build_l0_code_patch_ast,
    build_l0_contract_nli_native,
    build_l0_legalbench_rag,
    build_l0_qasper,
    build_l0_qmsum,
)
from data_factory.v2.builders_l1_l2 import (
    OpenAICompatBlindVerifier,
    PiHeadlessBlindVerifier,
    annotate_and_verify_l1_batch,
    load_l1_deepresearch_candidates,
    load_l1_isetrace_candidates,
)
from data_factory.v2.quarantine import QuarantineRegistry


def _load_default_quarantine() -> QuarantineRegistry:
    qreg = QuarantineRegistry()
    h31 = REPO_ROOT / "data" / "v3" / "heldout_31_eval.jsonl"
    if h31.is_file():
        for ln in h31.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                qreg.register_red_text("\n".join(r.get("lines") or []), doc_id=str(r.get("case_id") or ""))
    sq_cache = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--KRLabsOrg--tool-output-extraction-swebench"
    for p in sq_cache.rglob("canonical_test.jsonl"):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                qreg.register_red_text(str(r.get("tool_output") or ""), repo=str(r.get("repo") or ""))
        break
    return qreg


def _stratified_split_by_entity(
    all_samples: list[SpotlightSample],
    *,
    val_select_frac: float = 0.08,
    val_calib_frac: float = 0.14,
    seed: int = 42,
) -> tuple[list[SpotlightSample], list[SpotlightSample], list[SpotlightSample]]:
    """Split cleanly by coarse entity (`repo` or `doc_id`) so no document/repo EVER straddles splits."""
    rng = random.Random(seed)
    entity_groups: dict[str, list[SpotlightSample]] = {}
    for s in all_samples:
        ek = str((s.meta or {}).get("repo") or (s.meta or {}).get("doc_id") or s.sample_id).lower()
        entity_groups.setdefault(ek, []).append(s)

    dom_entities: dict[str, list[str]] = {}
    for ek, items in entity_groups.items():
        dom_entities.setdefault(items[0].domain, []).append(ek)

    train, val_select, val_calib = [], [], []
    for dom, eks in sorted(dom_entities.items()):
        rng.shuffle(eks)
        n_e = len(eks)
        n_vc = max(1, int(round(n_e * val_calib_frac))) if n_e >= 6 else 0
        n_vs = max(1, int(round(n_e * val_select_frac))) if n_e >= 8 else 0
        for ek in eks[:n_vc]:
            val_calib.extend(entity_groups[ek])
        for ek in eks[n_vc : n_vc + n_vs]:
            val_select.extend(entity_groups[ek])
        for ek in eks[n_vc + n_vs :]:
            train.extend(entity_groups[ek])

    rng.shuffle(train)
    rng.shuffle(val_select)
    rng.shuffle(val_calib)
    return train, val_select, val_calib


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Fovea v2 100% pure-natural dataset and run 11-gate red-light audit")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pilot", action="store_true", help="50-sample/domain pure-natural zero-cost pilot build")
    ap.add_argument("--per-domain", type=int, default=None, help="Override per-domain target count")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--enable-l1", action="store_true", help="Also annotate L1 trajectories via LLM + blind verifier")
    ap.add_argument("--l1-backend", choices=("pi", "openai"), default="pi")
    ap.add_argument("--l1-workers", type=int, default=6)
    ap.add_argument("--annotator-url", type=str, default=os.getenv("FOVEA_ANNOTATOR_URL", ""))
    ap.add_argument("--annotator-key", type=str, default=os.getenv("FOVEA_ANNOTATOR_KEY", ""))
    ap.add_argument("--annotator-model", type=str, default=os.getenv("FOVEA_ANNOTATOR_MODEL", "opencode-go/deepseek-v4.1-flash"))
    ap.add_argument("--verifier-url", type=str, default=os.getenv("FOVEA_VERIFIER_URL", ""))
    ap.add_argument("--verifier-key", type=str, default=os.getenv("FOVEA_VERIFIER_KEY", ""))
    ap.add_argument("--verifier-model", type=str, default=os.getenv("FOVEA_VERIFIER_MODEL", "opencode-go/deepseek-v4.1-flash"))
    args = ap.parse_args()

    n_dom = args.per_domain or (60 if args.pilot else 1000)
    qreg = _load_default_quarantine()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    qreg.save(args.out_dir / "quarantine_registry.json")
    print(f"[Quarantine] Loaded {len(qreg.blocked_repos)} blocked repos, {len(qreg.red_13grams)} red 13-grams", flush=True)

    all_samples: list[SpotlightSample] = []
    expected_domains = [
        "l0_academic_qasper",
        "l0_legal_contracts",
        "l0_contract_nli_native",
        "l0_meeting_qmsum",
        "l0_meeting_qmsum_global",
        "l0_code_patch_ast",
    ]

    print("[L0-1] Building QASPER academic papers (native evidence + native unanswerable)...", flush=True)
    l0_qa = build_l0_qasper(qreg, max_samples=n_dom, seed=args.seed)
    print(f"  -> {len(l0_qa)} samples", flush=True)
    all_samples.extend(l0_qa)

    print("[L0-2] Building LegalBench-RAG contracts (CUAD/MAUD/PrivacyQA exact char spans)...", flush=True)
    l0_lg = build_l0_legalbench_rag(qreg, max_samples=n_dom, seed=args.seed + 1)
    print(f"  -> {len(l0_lg)} samples", flush=True)
    all_samples.extend(l0_lg)

    print("[L0-3] Building Stanford ContractNLI native 3-way (Entailment / Contradiction / NotMentioned)...", flush=True)
    l0_cn = build_l0_contract_nli_native(qreg, max_samples=max(n_dom, int(n_dom * 1.4)), seed=args.seed + 2)
    print(f"  -> {len(l0_cn)} samples", flush=True)
    all_samples.extend(l0_cn)

    print("[L0-4] Building QMSum real long meetings (localized spans + native global is_closed=0)...", flush=True)
    l0_qm = build_l0_qmsum(qreg, max_samples=max(n_dom, int(n_dom * 1.2)), seed=args.seed + 3)
    print(f"  -> {len(l0_qm)} samples", flush=True)
    all_samples.extend(l0_qm)

    print("[L0-5] Building unfiltered CommitPack 5-lang long code patches (80-1800L + tree-sitter AST)...", flush=True)
    l0_cd = build_l0_code_patch_ast(qreg, max_samples=n_dom, seed=args.seed + 4)
    print(f"  -> {len(l0_cd)} samples", flush=True)
    all_samples.extend(l0_cd)

    l1_stats: dict[str, Any] = {}
    if args.enable_l1:
        if args.l1_backend == "pi":
            verifier: Any = PiHeadlessBlindVerifier(model=args.verifier_model)
        else:
            if not (args.annotator_url and args.annotator_key and args.annotator_model and args.verifier_url and args.verifier_key and args.verifier_model):
                raise SystemExit("--l1-backend openai requires annotator and verifier URL/key/model!")
            verifier = OpenAICompatBlindVerifier(base_url=args.verifier_url, api_key=args.verifier_key, model=args.verifier_model)
        print(f"[L1] Extracting candidates from ISETrace + DeepResearch-traj (target {n_dom}/source)...", flush=True)
        cands_ise = load_l1_isetrace_candidates(qreg, max_candidates=n_dom)
        cands_dr = load_l1_deepresearch_candidates(qreg, max_candidates=n_dom)
        print(f"  -> extracted ISETrace={len(cands_ise)}, DeepResearch={len(cands_dr)}; starting 6-Gate annotation ({args.annotator_model})...", flush=True)
        l1_verified, l1_stats = annotate_and_verify_l1_batch(
            cands_ise + cands_dr,
            annotator_backend=args.l1_backend,
            annotator_base_url=args.annotator_url,
            annotator_api_key=args.annotator_key,
            annotator_model=args.annotator_model,
            blind_verifier=verifier,
            quarantine=qreg,
            max_workers=args.l1_workers,
            checkpoint_path=args.out_dir / "l1_verified_checkpoint.jsonl",
            dead_letter_path=args.out_dir / "l1_dead_letter.jsonl",
            seed=args.seed + 8,
        )
        print(f"[L1 6-Gate Verified] {l1_stats}", flush=True)
        all_samples.extend(l1_verified)
        expected_domains.extend(["l1_os_isetrace", "l1_deepresearch"])

    if args.pilot:
        train, val_select, val_calib = _stratified_split_by_entity(all_samples, seed=args.seed)
    else:
        train = [s for s in all_samples if (s.meta or {}).get("split") == "train"]
        val_select = [s for s in all_samples if (s.meta or {}).get("split") == "val_select"]
        val_calib = [s for s in all_samples if (s.meta or {}).get("split") == "val_calib"]

    save_jsonl(train, args.out_dir / "train.jsonl")
    save_jsonl(val_select, args.out_dir / "val_select.jsonl")
    save_jsonl(val_calib, args.out_dir / "val_calib.jsonl")

    report = audit_dataset(
        train,
        val_select=val_select,
        val_calib=val_calib,
        quarantine=qreg,
        expected_domains=expected_domains,
        min_per_expected_domain=10 if args.pilot else 100,
        pilot_mode=args.pilot,
    )
    report["domain_counts_train"] = dict(Counter(s.domain for s in train))
    report["domain_counts_val_calib"] = dict(Counter(s.domain for s in val_calib))
    if l1_stats:
        report["l1_verification_stats"] = l1_stats
    (args.out_dir / "audit_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if not report["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
