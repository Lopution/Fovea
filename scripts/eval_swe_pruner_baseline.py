#!/usr/bin/env python3
"""Fair head-to-head baseline evaluation of official SWE-Pruner (0.6B) on Fovea benchmarks.

Uses the unmodified official `swe_pruner` package (`ayanami-kitasan/code-pruner`, MIT)
and the exact same metric implementations as `scripts/eval_squeez_618.py` and
`scripts/eval_lora_ablation.py` so numbers are directly comparable:
  - Official KRLabsOrg/squeez 618 test set:
      * Line ROC-AUC, Document Relevance / Abstain AUROC, P50/P95 latency
      * Fixed Token-Budget Recall (@10%/20%/30%/50%) & Full Evidence Retention
      * Official Span P/R/F1, Exact, Fuzzy F1, NegEmpty, Compression at:
          1) SWE-Pruner native default (threshold=0.50, no doc gating)
          2) Fair threshold sweep (th in 0.20..0.85, with & without doc-score gating)
  - Optional RepoOOD (`val_utility_repo_ood.jsonl`): ALL AUC + CLEAN_L4 AUC / R@15 / R@25
  - Optional heldout_31 (`heldout_31_eval.jsonl`): Line ROC-AUC
  - Optional 8.5K-16K natural `val_ood` docs: Line ROC-AUC / R@15 / R@25 / latency

Install prerequisite on GPU box:
    pip install swe-pruner
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fovea.metrics import roc_auc_score
from scripts.eval_squeez_618 import eval_predictions, extract_gold_indices_and_lines


def _load_swe_pruner(model_id: str, device: str, swe_pruner_src: Path | None):
    if swe_pruner_src is not None and swe_pruner_src.is_dir():
        sys.path.insert(0, str(swe_pruner_src))
    from swe_pruner.prune_wrapper import (
        SwePrunerForCodePruning,
        aggregate_token_scores_to_lines,
        estimate_token_count,
        format_instruction,
        merge_token_scores_from_chunks,
        split_code_into_chunks,
    )

    # Compatibility shim for transformers 5.x (`all_tied_weights_keys` replacing `_tied_weights_keys` on custom PreTrainedModel subclasses)
    if not hasattr(SwePrunerForCodePruning, "all_tied_weights_keys"):
        SwePrunerForCodePruning.all_tied_weights_keys = {}
    model = SwePrunerForCodePruning.from_pretrained(model_id)
    model = model.to(device)
    model._device = torch.device(device)
    model.eval()
    return model, {
        "aggregate_token_scores_to_lines": aggregate_token_scores_to_lines,
        "estimate_token_count": estimate_token_count,
        "format_instruction": format_instruction,
        "merge_token_scores_from_chunks": merge_token_scores_from_chunks,
        "split_code_into_chunks": split_code_into_chunks,
    }


def score_document_swe_pruner(
    model: Any,
    helpers: dict[str, Any],
    query: str,
    lines: list[str],
    *,
    max_length: int = 8192,
    overlap_tokens: int = 50,
) -> tuple[np.ndarray, float, float]:
    """Run official SWE-Pruner inference and return dense per-line probs [0..1], doc_score, elapsed_ms."""
    text = "\n".join(lines)
    n_lines = len(lines)
    if n_lines == 0:
        return np.zeros(0, dtype=np.float32), 0.0, 0.0

    tok = model.tokenizer
    t0 = time.perf_counter()
    formatted_query = helpers["format_instruction"](getattr(model, "instruction", None), query)
    query_tokens = helpers["estimate_token_count"](formatted_query, tok)
    code_tokens = helpers["estimate_token_count"](text, tok)

    # Match SwePrunerForCodePruning.prune() chunking budget verbatim
    overhead = 128
    code_max_tokens = max_length - query_tokens - overhead
    if code_max_tokens < 100:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return np.ones(n_lines, dtype=np.float32), 0.5, elapsed_ms

    if code_tokens > code_max_tokens:
        chunks = helpers["split_code_into_chunks"](
            text, tok, chunk_max_tokens=code_max_tokens, overlap_tokens=overlap_tokens
        )
        chunk_scores = []
        chunk_results = []
        for chunk_text, start_char, end_char in chunks:
            c_score, c_tok_scores, c_offsets = model._process_single_chunk(
                query,
                chunk_text,
                tok,
                max_length=max_length,
                instruction=getattr(model, "instruction", None),
            )
            chunk_scores.append(float(c_score))
            chunk_results.append((c_tok_scores, c_offsets, start_char, end_char))
        doc_score = max(chunk_scores) if chunk_scores else 0.0
        tok_scores, tok_offsets = helpers["merge_token_scores_from_chunks"](text, chunk_results)
    else:
        doc_score, tok_scores, tok_offsets = model._process_single_chunk(
            query,
            text,
            tok,
            max_length=max_length,
            instruction=getattr(model, "instruction", None),
        )
        doc_score = float(doc_score)

    line_score_map = helpers["aggregate_token_scores_to_lines"](text, tok_scores, tok_offsets)
    probs = np.zeros(n_lines, dtype=np.float32)
    for ln_1based, sc in line_score_map.items():
        idx = int(ln_1based) - 1
        if 0 <= idx < n_lines:
            probs[idx] = float(sc)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return probs, doc_score, elapsed_ms


def _fixed_budget_curve(
    records: list[dict[str, Any]],
    budgets: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50),
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for b in budgets:
        recs, fulls = [], []
        for rec in records:
            g_idx = rec["gold_idx"]
            if not g_idx:
                continue
            probs = rec["probs"]
            lens = rec["line_toks"]
            tot = max(1, int(sum(lens)))
            cap = max(1, int(round(tot * b)))
            order = np.argsort(-probs)
            kept: set[int] = set()
            used = 0
            for idx in order:
                i = int(idx)
                if used + lens[i] > cap and kept:
                    continue
                kept.add(i)
                used += lens[i]
                if used >= cap:
                    break
            hit = sum(1 for g in g_idx if g in kept)
            recs.append(hit / len(g_idx))
            fulls.append(1.0 if hit == len(g_idx) else 0.0)
        key = f"{int(round(b * 100))}%"
        out[key] = {
            "tok_recall": round(float(np.mean(recs)), 4) if recs else 0.0,
            "full_retention": round(float(np.mean(fulls)), 4) if fulls else 0.0,
        }
    return out


def eval_squeez(model: Any, helpers: dict[str, Any], test_file: Path, max_samples: int = 0) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in test_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_samples > 0:
        rows = rows[:max_samples]

    aucs, lat_ms, doc_scores, neg_labels = [], [], [], []
    cached: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        lines = row["tool_output"].split("\n")
        probs, doc_sc, ms = score_document_swe_pruner(model, helpers, str(row.get("query") or ""), lines)
        lat_ms.append(ms)
        doc_scores.append(doc_sc)
        g_idx, ref_l = extract_gold_indices_and_lines(row["tool_output"], row.get("gold_spans") or [])
        is_neg = 1.0 if not ref_l else 0.0
        neg_labels.append(is_neg)
        if ref_l:
            gm = np.zeros(len(lines), dtype=np.float32)
            for gi in g_idx:
                if lines[gi].strip():
                    gm[gi] = 1.0
            a = roc_auc_score(gm, probs)
            if not np.isnan(a):
                aucs.append(a)
        line_toks = [max(1, len(ln.split())) for ln in lines]
        cached.append({"lines": lines, "probs": probs, "doc_score": doc_sc, "gold_idx": sorted(g_idx), "line_toks": line_toks})
        if (idx + 1) % 100 == 0 or idx + 1 == len(rows):
            print(f"  [SWE-Pruner Squeez] {idx + 1}/{len(rows)} mean_auc={np.mean(aucs):.4f} p50={np.median(lat_ms):.1f}ms", flush=True)

    # Abstain AUROC uses 1 - doc_score (higher = more likely irrelevant)
    abs_auroc = float(roc_auc_score(np.asarray(neg_labels, dtype=np.float32), 1.0 - np.asarray(doc_scores, dtype=np.float32)))
    budget_curve = _fixed_budget_curve(cached)

    sweep: list[dict[str, Any]] = []
    for th in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85):
        preds = [[c["lines"][i] for i in range(len(c["lines"])) if c["probs"][i] >= th] for c in cached]
        ev = eval_predictions(rows, preds, name=f"SWE-Pruner p>={th:.2f} (no doc-gate)")
        sweep.append({k: v for k, v in ev.items() if k != "by_tool"})

    for doc_th in (0.30, 0.50, 0.70):
        for th in (0.30, 0.40, 0.50, 0.60, 0.70):
            preds = [
                [] if c["doc_score"] < doc_th else [c["lines"][i] for i in range(len(c["lines"])) if c["probs"][i] >= th]
                for c in cached
            ]
            ev = eval_predictions(rows, preds, name=f"SWE-Pruner p>={th:.2f} doc>={doc_th:.2f}")
            sweep.append({k: v for k, v in ev.items() if k != "by_tool"})

    default_row = next(r for r in sweep if r["name"] == "SWE-Pruner p>=0.50 (no doc-gate)")
    best_row = max(sweep, key=lambda r: float(r["span_f1"]))
    return {
        "n_samples": len(rows),
        "line_roc_auc": round(float(np.mean(aucs)), 4),
        "abstain_auroc": round(abs_auroc, 4) if not np.isnan(abs_auroc) else None,
        "latency_ms": {
            "p50": round(float(np.median(lat_ms)), 1),
            "p95": round(float(np.percentile(lat_ms, 95)), 1),
        },
        "fixed_budget_curve": budget_curve,
        "native_default_p50": default_row,
        "best_swept": best_row,
        "sweep": sweep,
    }


def eval_jsonl_auc(model: Any, helpers: dict[str, Any], path: Path, *, check_l4: bool = False) -> dict[str, Any]:
    raw_rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_a, r15s, r25s, l4_a, l4_r15, l4_r25, lat_ms = [], [], [], [], [], [], []
    for d in raw_rows:
        lines = d.get("lines") or []
        gold_lines = d.get("gold_lines") or []
        is_neg = bool(d.get("is_negative") or not gold_lines)
        if is_neg or not lines:
            continue
        query = d.get("query") or f"{d.get('task', '')} {d.get('question', '')}".strip()
        meta = d.get("meta") or {}
        probs, _, ms = score_document_swe_pruner(model, helpers, query, lines)
        lat_ms.append(ms)
        n = len(lines)
        ga = np.zeros(n, dtype=np.float32)
        for i in gold_lines:
            if 0 <= int(i) < n:
                ga[int(i)] = 1.0
        if ga.sum() == 0:
            continue
        a = roc_auc_score(ga, probs)
        if not np.isnan(a):
            all_a.append(a)
            order = np.argsort(-probs)
            r15s.append(float(ga[order[:max(1, int(round(n * 0.15)))]].sum() / ga.sum()))
            r25s.append(float(ga[order[:max(1, int(round(n * 0.25)))]].sum() / ga.sum()))
        if check_l4:
            l4 = [int(i) for i in (meta.get("level4_lines") or []) if 0 <= int(i) < n]
            if l4:
                g4 = np.zeros(n, dtype=np.float32)
                for i in l4:
                    g4[i] = 1.0
                a4 = roc_auc_score(g4, probs)
                if not np.isnan(a4):
                    l4_a.append(a4)
                    order = np.argsort(-probs)
                    l4_r15.append(float(g4[order[:max(1, int(round(n * 0.15)))]].sum() / g4.sum()))
                    l4_r25.append(float(g4[order[:max(1, int(round(n * 0.25)))]].sum() / g4.sum()))
    res: dict[str, Any] = {
        "n_pos": len(all_a),
        "all_auc": round(float(np.mean(all_a)), 4) if all_a else 0.0,
        "all_r15": round(float(np.mean(r15s)), 4) if r15s else 0.0,
        "all_r25": round(float(np.mean(r25s)), 4) if r25s else 0.0,
        "p50_ms": round(float(np.median(lat_ms)), 1) if lat_ms else 0.0,
    }
    if check_l4 and l4_a:
        res["clean_l4_auc"] = round(float(np.mean(l4_a)), 4)
        res["clean_l4_r15"] = round(float(np.mean(l4_r15)), 4)
        res["clean_l4_r25"] = round(float(np.mean(l4_r25)), 4)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Head-to-head official SWE-Pruner (0.6B) baseline evaluation")
    ap.add_argument("--model-id", default="ayanami-kitasan/code-pruner")
    ap.add_argument("--swe-pruner-src", type=Path, default=None, help="Optional path to swe-pruner/src if not pip-installed")
    ap.add_argument("--squeez-test", type=Path, required=True)
    ap.add_argument("--repo-ood", type=Path, default=None)
    ap.add_argument("--heldout-31", type=Path, default=None)
    ap.add_argument("--max-squeez", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    print(f"Loading official SWE-Pruner from {args.model_id} on {args.device}...", flush=True)
    model, helpers = _load_swe_pruner(args.model_id, args.device, args.swe_pruner_src)
    report: dict[str, Any] = {"model_id": args.model_id, "device": args.device}

    print("\n=== [1] Official Squeez 618 ===", flush=True)
    report["squeez_618"] = eval_squeez(model, helpers, args.squeez_test, max_samples=args.max_squeez)
    sq = report["squeez_618"]
    print(
        f"Squeez 618: AUC={sq['line_roc_auc']:.4f} AbsAUROC={sq['abstain_auroc']} "
        f"P50={sq['latency_ms']['p50']}ms | Default(p>=0.50) F1={sq['native_default_p50']['span_f1']:.4f} "
        f"(NegE={sq['native_default_p50']['neg_empty_recall']:.3f}) | "
        f"BestSwept({sq['best_swept']['name']}) F1={sq['best_swept']['span_f1']:.4f} "
        f"(P={sq['best_swept']['span_p']:.4f} R={sq['best_swept']['span_r']:.4f} NegE={sq['best_swept']['neg_empty_recall']:.3f})",
        flush=True,
    )

    if args.repo_ood and args.repo_ood.is_file():
        print("\n=== [2] RepoOOD (ALL + CLEAN_L4) ===", flush=True)
        report["repo_ood"] = eval_jsonl_auc(model, helpers, args.repo_ood, check_l4=True)
        print("RepoOOD:", json.dumps(report["repo_ood"]), flush=True)

    if args.heldout_31 and args.heldout_31.is_file():
        print("\n=== [3] heldout_31 ===", flush=True)
        report["heldout_31"] = eval_jsonl_auc(model, helpers, args.heldout_31, check_l4=False)
        print("heldout_31:", json.dumps(report["heldout_31"]), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved SWE-Pruner baseline report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
