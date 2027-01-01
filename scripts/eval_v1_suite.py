#!/usr/bin/env python3
"""Unified pure-neural evaluation suite for `fovea_bundle_v1` models (Lite-1B & 3B, HF or NF4).

Runs all official benchmarks strictly on pure neural outputs (zero omp_shaper mixing):
  1. Official `Squeez 618`: AUC, TokR@10/20/30/50%, Abs AUROC, p50(log_odds>=0) F1, CRF-MAP spans F1, RelPeak F1, Split-CRC SafeFold
  2. `RepoOOD` (ALL + CLEAN_L4): AUC, R@15, R@25, p50_F1, Split-CRC SafeFold
  3. `TaskOOD`: AUC, R@15, R@25, Abs AUROC
  4. Zero-leakage `heldout_31`: OVERALL + per-category (incl. HARD) + NEG + Abs AUROC
  5. `RULER 16K` single-pass (`max_tokens=16384`, `max_hops=1`): NIAH_MV, NIAH_MK3, VT_4hop + peak VRAM & latency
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

from data_factory.schema import load_jsonl
from fovea.metrics import abstain_auroc, recall_at_frac, roc_auc_score
from fovea.nf4_engine import load_fovea_engine
from scripts.eval_ruler_stress import build_ruler_suite
from scripts.eval_squeez_618 import eval_fixed_budget_curves, eval_predictions, extract_gold_indices_and_lines


def _tok_w(lines: list[str]) -> np.ndarray:
    return np.asarray([max(1.0, len(ln) / 4.0) for ln in lines], dtype=np.float64)


def _tok_recall_at_budget(scores: np.ndarray, gold: set[int], tw: np.ndarray, frac: float) -> float:
    if not gold:
        return 1.0
    budget = max(1.0, float(tw.sum()) * frac)
    kept = np.zeros(len(scores), dtype=np.bool_)
    acc = 0.0
    for idx in np.argsort(-scores):
        if acc + tw[idx] > budget and acc > 0.0:
            continue
        kept[idx] = True
        acc += float(tw[idx])
        if acc >= budget:
            break
    g_arr = np.asarray(sorted(gold), dtype=np.int64)
    return float(tw[g_arr][kept[g_arr]].sum()) / max(float(tw[g_arr].sum()), 1e-9)


def _eval_squeez_618(eng: Any, squeez_path: Path, max_tokens: int) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in squeez_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    logits_all: list[np.ndarray] = []
    line_tok_lens: list[list[int]] = []
    aucs, neg_flags, abs_scores, lat_ms = [], [], [], []
    p50_preds, crf_preds, rp_preds = [], [], []
    sf_flags, sf_recs = [], []

    for r in rows:
        lines = r["tool_output"].split("\n")
        line_tok_lens.append([max(1, len(ln) // 4) for ln in lines])
        res = eng.score_document(r["query"], lines, source=r.get("tool_type", "tool"), max_tokens=max_tokens, max_hops=1)
        lg = res.line_logits.astype(np.float64)
        logits_all.append(lg)
        lat_ms.append(float(res.ms))

        gold_idxs, _ = extract_gold_indices_and_lines(r["tool_output"], r.get("gold_spans") or [])
        g = {int(i) for i in gold_idxs if 0 <= int(i) < len(lines) and lines[int(i)].strip()}
        is_neg = not bool(g)
        neg_flags.append(is_neg)
        abs_scores.append(float(res.abstain_prob))
        if not is_neg:
            y = np.zeros(len(lines), dtype=np.float32)
            for i in g:
                y[i] = 1.0
            aucs.append(roc_auc_score(y, lg))
            if res.line_probs is not None and res.conformal_threshold is not None:
                tw = _tok_w(lines)
                c_req = float(tw[res.line_probs >= res.conformal_threshold].sum())
                is_sf = c_req <= float(tw.sum()) * 0.25
                sf_flags.append(is_sf)
                if is_sf:
                    sf_recs.append(_tok_recall_at_budget(lg, g, tw, 0.25))

        if res.abstain_prob >= 0.50:
            p50_preds.append([])
            crf_preds.append([])
            rp_preds.append([])
            continue
        p50_preds.append([lines[i] for i in range(len(lines)) if lg[i] >= 0.0])
        if res.spans:
            crf_set = {i for a, b in res.spans for i in range(max(0, a), min(len(lines), b + 1))}
            crf_preds.append([lines[i] for i in sorted(crf_set)])
        else:
            crf_preds.append([lines[i] for i in range(len(lines)) if lg[i] >= 0.0])
        tau_rp = max(-1.0, float(np.max(lg)) - 2.0) if lg.size else 0.0
        rp_preds.append([lines[i] for i in range(len(lines)) if lg[i] >= tau_rp])

    curves = eval_fixed_budget_curves(rows, logits_all, line_tok_lens, name="v1_pure_neural")
    m_p50 = eval_predictions(rows, p50_preds, name="v1_p50_logodds>=0")
    m_crf = eval_predictions(rows, crf_preds, name="v1_crf_viterbi_map")
    m_rp = eval_predictions(rows, rp_preds, name="v1_relpeak")
    return {
        "n": len(rows),
        "auc": round(float(np.mean(aucs)), 4),
        "abs_auroc": round(float(abstain_auroc(neg_flags, abs_scores)), 4),
        "p50_ms": round(float(np.median(lat_ms)), 1),
        "tok_rec": curves.get("token_budget_recall", curves),
        "p50_zero": {k: m_p50[k] for k in ("span_p", "span_r", "span_f1", "exact", "fuzzy_f1", "neg_empty_recall", "pos_full_retention", "compression")},
        "crf_map": {k: m_crf[k] for k in ("span_p", "span_r", "span_f1", "exact", "fuzzy_f1", "neg_empty_recall", "pos_full_retention", "compression")},
        "relpeak": {k: m_rp[k] for k in ("span_p", "span_r", "span_f1", "exact", "fuzzy_f1", "neg_empty_recall", "pos_full_retention", "compression")},
        "crc_b25_safe_fold": round(float(np.mean(sf_flags)), 4) if sf_flags else 0.0,
        "crc_b25_cond_tok_r": round(float(np.mean(sf_recs)), 4) if sf_recs else 1.0,
    }


def _eval_jsonl_split(eng: Any, path: Path, max_tokens: int, *, check_l4: bool = False) -> dict[str, Any]:
    samples = load_jsonl(path)
    aucs, r15s, r25s, f1s, l4_aucs, l4_r15s, l4_r25s = [], [], [], [], [], [], []
    neg_flags, abs_scores, sf_flags, sf_recs = [], [], [], []
    for s in samples:
        if not s.lines:
            continue
        res = eng.score_document(s.query, s.lines, source=s.source, max_tokens=max_tokens, max_hops=1)
        lg = res.line_logits
        g = {int(i) for i in s.gold_lines if 0 <= int(i) < len(s.lines) and s.lines[int(i)].strip()}
        is_neg = bool(s.is_negative or not g)
        neg_flags.append(is_neg)
        abs_scores.append(float(res.abstain_prob))
        pred = set() if res.abstain_prob >= 0.50 else set(np.where(lg >= 0.0)[0].tolist())
        if not is_neg:
            y = np.zeros(len(s.lines), dtype=np.float32)
            for i in g:
                y[i] = 1.0
            aucs.append(roc_auc_score(y, lg))
            r15s.append(recall_at_frac(lg, g, 0.15))
            r25s.append(recall_at_frac(lg, g, 0.25))
            tp = len(g & pred)
            p_v = tp / len(pred) if pred else 0.0
            r_v = tp / len(g)
            f1s.append((2 * p_v * r_v / (p_v + r_v)) if (p_v + r_v) else 0.0)
            if res.line_probs is not None and res.conformal_threshold is not None:
                tw = _tok_w(s.lines)
                c_req = float(tw[res.line_probs >= res.conformal_threshold].sum())
                is_sf = c_req <= float(tw.sum()) * 0.25
                sf_flags.append(is_sf)
                if is_sf:
                    sf_recs.append(_tok_recall_at_budget(lg, g, tw, 0.25))
            if check_l4:
                raw_l4 = (s.meta or {}).get("level4_lines") or []
                l4 = {int(i) for i in raw_l4 if 0 <= int(i) < len(s.lines) and s.lines[int(i)].strip()}
                if l4:
                    y4 = np.zeros(len(s.lines), dtype=np.float32)
                    for i in l4:
                        y4[i] = 1.0
                    l4_aucs.append(roc_auc_score(y4, lg))
                    l4_r15s.append(recall_at_frac(lg, l4, 0.15))
                    l4_r25s.append(recall_at_frac(lg, l4, 0.25))
        else:
            f1s.append(1.0 if not pred else 0.0)
    out: dict[str, Any] = {
        "n": len(samples),
        "auc": round(float(np.mean(aucs)), 4) if aucs else 0.0,
        "r15": round(float(np.mean(r15s)), 4) if r15s else 0.0,
        "r25": round(float(np.mean(r25s)), 4) if r25s else 0.0,
        "p50_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
        "abs_auroc": round(float(abstain_auroc(neg_flags, abs_scores)), 4),
        "crc_b25_safe_fold": round(float(np.mean(sf_flags)), 4) if sf_flags else 0.0,
        "crc_b25_cond_tok_r": round(float(np.mean(sf_recs)), 4) if sf_recs else 1.0,
    }
    if check_l4 and l4_aucs:
        out["clean_l4"] = {
            "n": len(l4_aucs),
            "auc": round(float(np.mean(l4_aucs)), 4),
            "r15": round(float(np.mean(l4_r15s)), 4),
            "r25": round(float(np.mean(l4_r25s)), 4),
        }
    return out


def _eval_heldout_31(eng: Any, path: Path, max_tokens: int) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_cat: dict[str, list[tuple[float, float, float]]] = {}
    neg_flags, abs_scores, neg_rows = [], [], []
    for r in rows:
        lines = r["lines"]
        q1 = str(r.get("query") or f"{r.get('task', '')} {r.get('question', '')}").strip()
        res = eng.score_document(q1, lines, source=r.get("source", ""), max_tokens=max_tokens, max_hops=1)
        lg = res.line_logits.copy()
        cat = str(r.get("category") or "std")
        gold = {int(i) for i in (r.get("gold_lines") or []) if 0 <= int(i) < len(lines)}
        if cat == "compact" and r.get("second_probe"):
            res2 = eng.score_document(str(r["second_probe"]), lines, source=r.get("source", ""), max_tokens=max_tokens, max_hops=1)
            lg = np.maximum(lg, 0.72 * res2.line_logits)
            gold |= {int(i) for i in (r.get("second_gold_lines") or []) if 0 <= int(i) < len(lines)}
        is_neg = bool(r.get("is_negative") or not gold)
        neg_flags.append(is_neg)
        abs_scores.append(float(res.abstain_prob))
        if is_neg:
            neg_rows.append({"id": r.get("case_id") or r.get("id"), "abstain_prob": round(float(res.abstain_prob), 3), "max_logit": round(float(np.max(lg)), 3)})
        else:
            y = np.zeros(len(lines), dtype=np.float32)
            for i in gold:
                y[i] = 1.0
            by_cat.setdefault(cat, []).append((roc_auc_score(y, lg), recall_at_frac(lg, gold, 0.15), recall_at_frac(lg, gold, 0.25)))
    all_v = [t for arr in by_cat.values() for t in arr]
    summ = {
        cat: {"n": len(arr), "auc": round(float(np.mean([x[0] for x in arr])), 4), "r15": round(float(np.mean([x[1] for x in arr])), 4), "r25": round(float(np.mean([x[2] for x in arr])), 4)}
        for cat, arr in sorted(by_cat.items())
    }
    summ["OVERALL"] = {"n": len(all_v), "auc": round(float(np.mean([x[0] for x in all_v])), 4), "r15": round(float(np.mean([x[1] for x in all_v])), 4), "r25": round(float(np.mean([x[2] for x in all_v])), 4)}
    return {"abstain_auroc": round(float(abstain_auroc(neg_flags, abs_scores)), 4), "summary": summ, "neg_rows": neg_rows}


def _eval_ruler_16k(eng: Any) -> dict[str, Any]:
    suite = build_ruler_suite(seed=42, lengths=(16384,), n_per_cell=6)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    fam_ex: dict[str, list[float]] = {}
    fam_rec: dict[str, list[float]] = {}
    fam_ms: dict[str, list[float]] = {}
    for c in suite:
        lines = c["lines"]
        gold = set(c["gold_lines"])
        res = eng.score_document(c["query"], lines, source="ruler.txt", max_tokens=16384, max_hops=1, global_rerank=False)
        tw = _tok_w(lines)
        kept: set[int] = set()
        acc = 0.0
        for idx in np.argsort(-res.line_logits):
            if acc + tw[idx] > 4096.0 and kept:
                continue
            kept.add(int(idx))
            acc += float(tw[idx])
            if acc >= 4096.0:
                break
        fam = c["family"]
        fam_ex.setdefault(fam, []).append(1.0 if gold.issubset(kept) else 0.0)
        fam_rec.setdefault(fam, []).append(len(gold & kept) / max(len(gold), 1))
        fam_ms.setdefault(fam, []).append(float(res.ms))
    peak_mb = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else 0.0
    return {
        "peak_vram_mb": peak_mb,
        "families": {
            f: {"4k_exact": round(float(np.mean(fam_ex[f])), 4), "4k_recall": round(float(np.mean(fam_rec[f])), 4), "mean_ms": round(float(np.mean(fam_ms[f])), 1)}
            for f in sorted(fam_ex)
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified pure-neural evaluation suite for fovea_bundle_v1")
    ap.add_argument("--model", required=True, help="Path to fovea_bundle_v1 dir (HF or NF4)")
    ap.add_argument("--squeez-test", type=Path, default=None)
    ap.add_argument("--repo-ood", type=Path, default=None)
    ap.add_argument("--task-ood", type=Path, default=None)
    ap.add_argument("--heldout-31", type=Path, default=None)
    ap.add_argument("--run-ruler-16k", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    eng = load_fovea_engine(args.model, device=args.device)
    rep: dict[str, Any] = {
        "model": str(args.model),
        "model_id": getattr(eng, "model_id", Path(args.model).name),
        "kernel": eng.compute_kernel,
        "static_vram_mb": round(float(eng.static_vram_mb), 1),
        "crc_lambda": getattr(eng, "crc_lambda", None),
    }
    if args.squeez_test and args.squeez_test.is_file():
        rep["squeez_618"] = _eval_squeez_618(eng, args.squeez_test, args.max_tokens)
        print("SQUEEZ 618:", json.dumps(rep["squeez_618"]), flush=True)
    if args.repo_ood and args.repo_ood.is_file():
        rep["repo_ood"] = _eval_jsonl_split(eng, args.repo_ood, args.max_tokens, check_l4=True)
        print("REPO_OOD:", json.dumps(rep["repo_ood"]), flush=True)
    if args.task_ood and args.task_ood.is_file():
        rep["task_ood"] = _eval_jsonl_split(eng, args.task_ood, args.max_tokens, check_l4=False)
        print("TASK_OOD:", json.dumps(rep["task_ood"]), flush=True)
    if args.heldout_31 and args.heldout_31.is_file():
        rep["heldout_31"] = _eval_heldout_31(eng, args.heldout_31, args.max_tokens)
        print("HELDOUT_31:", json.dumps(rep["heldout_31"]["summary"]), flush=True)
    if args.run_ruler_16k:
        rep["ruler_16k"] = _eval_ruler_16k(eng)
        print("RULER_16K:", json.dumps(rep["ruler_16k"]), flush=True)

    rep["elapsed_s"] = round(time.perf_counter() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved unified v1 eval report -> {args.out} ({rep['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
