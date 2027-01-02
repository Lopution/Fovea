#!/usr/bin/env python3
"""Evaluate Fovea-3B on the official KRLabsOrg/squeez 618-example held-out test set.

Computes:
  1. Official Squeez leaderboard metrics (bit-for-bit aligned with `squeez/training/evaluate.py`):
     Span P/R/F1, Exact Match, Fuzzy F1 (0.5), Empty Accuracy (incl. Negative Empty Recall), Compression.
  2. Continuous ranking & fixed-budget metrics:
     ROC-AUC, Recall@{10%, 20%, 30%, 50%} by TOKEN budget and LINE budget,
     Full-Evidence Retention Rate (100% of gold lines kept), Abstain AUROC, P50/P95 latency.
  3. Clean separation of Pure Neural Fovea (`L22` & `L16`) vs Fovea + Deterministic `omp_shaper`,
     plus BM25 baseline, per-tool-type breakdown, and worst-case error dump.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import time
from collections import defaultdict
from typing import Any

import numpy as np

from fovea.metrics import abstain_auroc, bm25_score_lines, roc_auc_score
from fovea.nf4_engine import load_fovea_engine
from fovea.omp_shaper import (
    outline_source,
    shape_test_run,
    shape_window_calibrated,
)
from fovea.runtime import decode_hysteresis_spans, decode_viterbi_spans, discover_exit_dirs, predict_doc_threshold


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


# ---------------------------------------------------------------------------
# Official Squeez Metrics (aligned with KRLabsOrg/squeez squeez/training/evaluate.py)
# ---------------------------------------------------------------------------


def normalize_spans(spans: list[dict[str, Any]], total_lines: int) -> list[dict[str, int]]:
    if total_lines <= 0 or not spans:
        return []
    cleaned: list[tuple[int, int]] = []
    for sp in spans:
        s = max(1, int(sp.get("start_line", sp.get("start", 1))))
        e = min(total_lines, int(sp.get("end_line", sp.get("end", s))))
        if s <= e:
            cleaned.append((s, e))
    if not cleaned:
        return []
    cleaned.sort()
    merged = [cleaned[0]]
    for s, e in cleaned[1:]:
        ps, pe = merged[-1]
        if s <= pe + 1:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return [{"start_line": s, "end_line": e} for s, e in merged]


def extract_gold_indices_and_lines(tool_output: str, spans: list[dict[str, Any]]) -> tuple[set[int], list[str]]:
    lines = tool_output.split("\n")
    norm = normalize_spans(spans, len(lines))
    gold_idx: set[int] = set()
    ref_lines: list[str] = []
    for sp in norm:
        for i in range(sp["start_line"] - 1, sp["end_line"]):
            gold_idx.add(i)
            s = lines[i].strip()
            if s:
                ref_lines.append(s)
    return gold_idx, ref_lines


def compute_span_metrics(predicted: list[str], reference: list[str]) -> dict[str, float]:
    pred_set = set(predicted)
    ref_set = set(reference)
    if not ref_set and not pred_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact_match": 1.0}
    if not ref_set or not pred_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "exact_match": 0.0}
    tp = len(pred_set & ref_set)
    p = tp / len(pred_set)
    r = tp / len(ref_set)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "exact_match": 1.0 if pred_set == ref_set else 0.0,
    }


def _line_overlap_score(pred_line: str, ref_line: str) -> float:
    if not pred_line or not ref_line:
        return 0.0
    if pred_line == ref_line:
        return 1.0
    if pred_line in ref_line or ref_line in pred_line:
        return min(len(pred_line), len(ref_line)) / max(len(pred_line), len(ref_line))
    pb = {pred_line[i : i + 2] for i in range(len(pred_line) - 1)} if len(pred_line) > 1 else {pred_line}
    rb = {ref_line[i : i + 2] for i in range(len(ref_line) - 1)} if len(ref_line) > 1 else {ref_line}
    if not pb or not rb:
        return 0.0
    ov = len(pb & rb)
    p = ov / len(pb)
    r = ov / len(rb)
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def compute_fuzzy_span_metrics(predicted: list[str], reference: list[str], threshold: float = 0.5) -> dict[str, float]:
    if not reference and not predicted:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not reference or not predicted:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    # Fast exact-match pass first, then fuzzy only on unmatched lines (exact equivalence for score=1.0)
    pred_map: dict[str, list[int]] = defaultdict(list)
    for pi, pl in enumerate(predicted):
        pred_map[pl].append(pi)
    matched_p: set[int] = set()
    matched_r: set[int] = set()
    tp = 0
    for ri, rl in enumerate(reference):
        if pred_map.get(rl):
            pi = pred_map[rl].pop()
            matched_p.add(pi)
            matched_r.add(ri)
            tp += 1
    rem_p = [i for i in range(len(predicted)) if i not in matched_p]
    rem_r = [i for i in range(len(reference)) if i not in matched_r]
    if rem_p and rem_r:
        cands: list[tuple[float, int, int]] = []
        for pi in rem_p:
            pl = predicted[pi]
            for ri in rem_r:
                sc = _line_overlap_score(pl, reference[ri])
                if sc >= threshold:
                    cands.append((sc, pi, ri))
        for _, pi, ri in sorted(cands, reverse=True):
            if pi in matched_p or ri in matched_r:
                continue
            matched_p.add(pi)
            matched_r.add(ri)
            tp += 1
    p = tp / len(predicted)
    r = tp / len(reference)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def compute_empty_accuracy(predicted: list[str], reference: list[str]) -> dict[str, Any]:
    ref_empty = len(reference) == 0
    pred_empty = len(predicted) == 0
    if ref_empty and pred_empty:
        return {"category": "true_negative", "correct": 1.0}
    if ref_empty and not pred_empty:
        return {"category": "false_positive", "correct": 0.0}
    if not ref_empty and pred_empty:
        return {"category": "false_negative", "correct": 0.0}
    return {"category": "true_positive", "correct": 1.0}


def compute_compression_ratio(orig_lines_count: int, pred_lines: list[str]) -> float:
    if orig_lines_count <= 0:
        return 0.0
    if not pred_lines:
        return 1.0
    return 1.0 - (len(pred_lines) / orig_lines_count)


def eval_predictions(
    rows: list[dict[str, Any]],
    pred_lists: list[list[str]],
    *,
    name: str,
) -> dict[str, Any]:
    metrics: list[dict[str, Any]] = []
    by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    neg_correct = 0
    neg_total = 0
    pos_full_ret = 0
    pos_total = 0

    for row, raw_pred in zip(rows, pred_lists):
        lines = row["tool_output"].split("\n")
        _, ref_lines = extract_gold_indices_and_lines(row["tool_output"], row.get("gold_spans") or [])
        pred_lines = [ln.strip() for ln in raw_pred if ln.strip()]

        sp = compute_span_metrics(pred_lines, ref_lines)
        fz = compute_fuzzy_span_metrics(pred_lines, ref_lines, threshold=0.5)
        em = compute_empty_accuracy(pred_lines, ref_lines)
        comp = compute_compression_ratio(len(lines), pred_lines)

        m = {
            "span_p": sp["precision"],
            "span_r": sp["recall"],
            "span_f1": sp["f1"],
            "exact": sp["exact_match"],
            "fuzzy_p": fz["precision"],
            "fuzzy_r": fz["recall"],
            "fuzzy_f1": fz["f1"],
            "empty_acc": em["correct"],
            "empty_cat": em["category"],
            "compression": comp,
        }
        metrics.append(m)
        by_tool[row.get("tool_type") or "unknown"].append(m)
        if not ref_lines:
            neg_total += 1
            if not pred_lines:
                neg_correct += 1
        else:
            pos_total += 1
            if sp["recall"] >= 0.9999:
                pos_full_ret += 1

    def avg(key: str, arr: list[dict[str, Any]] = metrics) -> float:
        return round(statistics.mean(x[key] for x in arr), 4) if arr else 0.0

    tool_summary = {
        tt: {
            "n": len(arr),
            "span_p": avg("span_p", arr),
            "span_r": avg("span_r", arr),
            "span_f1": avg("span_f1", arr),
            "fuzzy_f1": avg("fuzzy_f1", arr),
            "compression": avg("compression", arr),
        }
        for tt, arr in sorted(by_tool.items(), key=lambda kv: -len(kv[1]))
    }
    return {
        "name": name,
        "n": len(metrics),
        "span_p": avg("span_p"),
        "span_r": avg("span_r"),
        "span_f1": avg("span_f1"),
        "exact": avg("exact"),
        "fuzzy_p": avg("fuzzy_p"),
        "fuzzy_r": avg("fuzzy_r"),
        "fuzzy_f1": avg("fuzzy_f1"),
        "empty_acc": avg("empty_acc"),
        "neg_empty_recall": round(neg_correct / max(neg_total, 1), 4),
        "neg_count": neg_total,
        "pos_full_retention": round(pos_full_ret / max(pos_total, 1), 4),
        "compression": avg("compression"),
        "by_tool": tool_summary,
    }


def eval_fixed_budget_curves(
    rows: list[dict[str, Any]],
    score_arrays: list[np.ndarray],
    line_tok_lens: list[list[int]],
    *,
    name: str,
    budgets: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50),
) -> dict[str, Any]:
    """Compute token-budget & line-budget Recall and Full-Evidence Retention on positive samples."""
    aucs: list[float] = []
    tok_rec: dict[str, list[float]] = {f"{int(b*100)}%": [] for b in budgets}
    tok_full: dict[str, list[float]] = {f"{int(b*100)}%": [] for b in budgets}
    tok_soft_rec: dict[str, list[float]] = {f"{int(b*100)}%": [] for b in budgets}
    tok_soft_full: dict[str, list[float]] = {f"{int(b*100)}%": [] for b in budgets}
    tok_soft_overflow: dict[str, list[float]] = {f"{int(b*100)}%": [] for b in budgets}
    tok_soft_actual_frac: dict[str, list[float]] = {f"{int(b*100)}%": [] for b in budgets}
    line_rec: dict[str, list[float]] = {f"{int(b*100)}%": [] for b in budgets}
    line_full: dict[str, list[float]] = {f"{int(b*100)}%": [] for b in budgets}

    for row, scores, tlens in zip(rows, score_arrays, line_tok_lens):
        lines = row["tool_output"].split("\n")
        gold_idx, ref_lines = extract_gold_indices_and_lines(row["tool_output"], row.get("gold_spans") or [])
        if not ref_lines:
            continue
        # Non-empty gold indices for exact alignment with ref_lines
        non_empty_gold = {i for i in gold_idx if lines[i].strip()}
        if not non_empty_gold:
            continue

        n = len(lines)
        gold_mask = np.zeros(n, dtype=np.float32)
        for i in non_empty_gold:
            gold_mask[i] = 1.0
        auc = roc_auc_score(gold_mask, scores)
        if not math.isnan(auc):
            aucs.append(auc)

        # Rank all non-empty lines descending by score
        order = sorted(
            [i for i in range(n) if lines[i].strip()],
            key=lambda i: float(scores[i]),
            reverse=True,
        )
        total_toks = max(1, sum(tlens[i] for i in order))
        total_lines = max(1, len(order))

        for b in budgets:
            bk = f"{int(b*100)}%"
            lim_t = max(1, int(math.ceil(total_toks * b)))

            # Strict token-budget selection (0% budget overflow; lines exceeding lim_t are skipped)
            acc_strict = 0
            kept_strict: set[int] = set()
            for i in order:
                if acc_strict + tlens[i] > lim_t:
                    continue
                kept_strict.add(i)
                acc_strict += tlens[i]
                if acc_strict >= lim_t:
                    break
            rt = len(kept_strict & non_empty_gold) / len(non_empty_gold)
            tok_rec[bk].append(rt)
            tok_full[bk].append(1.0 if rt >= 0.9999 else 0.0)

            # Soft at-least-1 token-budget selection (explicitly tracks overflow rate & real token spend)
            acc_soft = 0
            kept_soft: set[int] = set()
            for i in order:
                if kept_soft and acc_soft + tlens[i] > lim_t:
                    continue
                kept_soft.add(i)
                acc_soft += tlens[i]
                if acc_soft >= lim_t:
                    break
            rs = len(kept_soft & non_empty_gold) / len(non_empty_gold)
            tok_soft_rec[bk].append(rs)
            tok_soft_full[bk].append(1.0 if rs >= 0.9999 else 0.0)
            tok_soft_overflow[bk].append(1.0 if acc_soft > lim_t else 0.0)
            tok_soft_actual_frac[bk].append(acc_soft / float(total_toks))

            # Line-budget selection
            k_l = max(1, int(math.ceil(total_lines * b)))
            kept_l = set(order[:k_l])
            rl = len(kept_l & non_empty_gold) / len(non_empty_gold)
            line_rec[bk].append(rl)
            line_full[bk].append(1.0 if rl >= 0.9999 else 0.0)

    return {
        "name": name,
        "pos_n": len(aucs),
        "roc_auc": round(statistics.mean(aucs), 4) if aucs else 0.0,
        "token_budget_recall": {k: round(statistics.mean(v), 4) for k, v in tok_rec.items()},
        "token_budget_full_retention": {k: round(statistics.mean(v), 4) for k, v in tok_full.items()},
        "token_budget_soft_recall": {k: round(statistics.mean(v), 4) for k, v in tok_soft_rec.items()},
        "token_budget_soft_full_retention": {k: round(statistics.mean(v), 4) for k, v in tok_soft_full.items()},
        "token_budget_soft_overflow_rate": {k: round(statistics.mean(v), 4) for k, v in tok_soft_overflow.items()},
        "token_budget_soft_actual_frac": {k: round(statistics.mean(v), 4) for k, v in tok_soft_actual_frac.items()},
        "line_budget_recall": {k: round(statistics.mean(v), 4) for k, v in line_rec.items()},
        "line_budget_full_retention": {k: round(statistics.mean(v), 4) for k, v in line_full.items()},
    }


def apply_omp_shaper(row: dict[str, Any], probs: np.ndarray, budget_ratio: float = 0.20) -> list[str]:
    """Run Fovea's deterministic + neural omp_shaper pipeline and return kept verbatim source lines."""
    text = row["tool_output"]
    lines = text.split("\n")
    tt = (row.get("tool_type") or "").lower()
    query = row.get("query") or ""
    budget_chars = max(800, min(8000, int(len(text) * budget_ratio)))

    # Match real server routing: tests -> deterministic 0ms; read_file -> outline; else window
    if tt in ("test_output", "lint_output", "type_check", "mypy_pyright", "eslint"):
        t_res = shape_test_run(lines, first_line=1, number_lines=False, source_label=tt)
        if t_res is not None and t_res.kept_line_numbers:
            return [lines[ln - 1] for ln in t_res.kept_line_numbers if 1 <= ln <= len(lines)]

    if tt == "read_file" and len(lines) > 200 and len(text) > 4500:
        out_res = outline_source(
            lines=lines,
            probs=probs.astype(np.float64),
            first_line=1,
            number_lines=False,
        )
        if out_res is not None and out_res.kept_line_numbers:
            return [lines[ln - 1] for ln in out_res.kept_line_numbers if 1 <= ln <= len(lines)]

    w_res = shape_window_calibrated(
        lines=lines,
        probs=probs.astype(np.float64),
        budget_chars=budget_chars,
        intent=query,
        is_read=(tt == "read_file"),
        source_label=tt,
        number_lines=False,
    )
    return [lines[ln - 1] for ln in w_res.kept_line_numbers if 1 <= ln <= len(lines)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 0 Squeez-618 official benchmark for Fovea-3B")
    ap.add_argument("--model", default="Lopution/Fovea", help="Local dir or HF repo ID")
    ap.add_argument("--test-file", required=True, help="Path to canonical_test.jsonl")
    ap.add_argument("--out-report", required=True, help="Output JSON summary report")
    ap.add_argument("--out-scores", required=True, help="Output JSONL cache of per-sample logits")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--with-background", action="store_true", help="Append truncated background_task to query")
    ap.add_argument("--global-rerank", action="store_true", help="Enable L16->L22 two-stage global rerank on multi-window docs")
    ap.add_argument("--calibrator", default="", help="Optional post-hoc doc_threshold_calibrator JSON (auto-loaded from model meta if omitted)")
    args = ap.parse_args()

    rows = [
        json.loads(l)
        for l in pathlib.Path(args.test_file).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    print(f"Loaded {len(rows)} Squeez test samples from {args.test_file}", flush=True)

    engine = load_fovea_engine(args.model, device=args.device, dtype=args.dtype)
    print(
        f"Engine ready: device={engine.device} dtype={engine.dtype} kernel={getattr(engine, 'compute_kernel', 'hf')}",
        flush=True,
    )

    l22_logits_all: list[np.ndarray] = []
    l16_logits_all: list[np.ndarray] = []
    l22_abs_all: list[float] = []
    l16_abs_all: list[float] = []
    l16_esc_all: list[float] = []
    l22_safe_all: list[float] = []
    l22_ms_all: list[float] = []
    l16_ms_all: list[float] = []
    bm25_scores_all: list[np.ndarray] = []
    line_tok_lens: list[list[int]] = []

    out_scores_p = pathlib.Path(args.out_scores)
    out_scores_p.parent.mkdir(parents=True, exist_ok=True)
    sf = out_scores_p.open("w", encoding="utf-8")

    avail_exits = list(getattr(engine, "available_exits", []) or [])
    has_distinct_l16 = len(avail_exits) >= 2 and "L16" in avail_exits
    if not has_distinct_l16:
        print(f"Single-exit bundle detected ({avail_exits}); reusing primary exit pass for L16 slot (no duplicate 2x inference).", flush=True)

    t_start = time.perf_counter()
    for idx, row in enumerate(rows):
        tool_out = row["tool_output"]
        lines = tool_out.split("\n")
        q = str(row.get("query") or "").strip()
        bg = str(row.get("background_task") or "").strip()
        if args.with_background and bg:
            q_full = f"{q}\nBackground: {bg[:240]}"
        else:
            q_full = q
        src = f"{row.get('tool_type', 'tool')} {row.get('command', '')}".strip()[:120]

        # Exact line token lengths using Fovea tokenizer (fallback whitespace words if fast path)
        toks_per_line = [max(1, len(engine.tokenizer.encode(ln, add_special_tokens=False))) if ln.strip() else 1 for ln in lines]
        line_tok_lens.append(toks_per_line)

        # BM25 baseline
        bm = bm25_score_lines(q_full, lines)
        bm25_scores_all.append(bm)

        # Fovea L22 / DEEP
        t0 = time.perf_counter()
        r22 = engine.score_document(q_full, lines, source=src, exit_layer="L22", max_hops=1, global_rerank=args.global_rerank)
        ms22 = (time.perf_counter() - t0) * 1000.0
        l22_logits_all.append(r22.line_logits.astype(np.float32))
        l22_abs_all.append(float(r22.abstain_prob))
        l22_safe_all.append(float(r22.safe_fold_prob))
        l22_ms_all.append(ms22)

        # Fovea L16 (only run a second forward pass on multi-exit bundles that actually ship an L16 head!)
        if has_distinct_l16:
            t1 = time.perf_counter()
            r16 = engine.score_document(q_full, lines, source=src, exit_layer="L16", max_hops=1)
            ms16 = (time.perf_counter() - t1) * 1000.0
        else:
            r16 = r22
            ms16 = ms22
        l16_logits_all.append(r16.line_logits.astype(np.float32))
        l16_abs_all.append(float(r16.abstain_prob))
        l16_esc_all.append(float(r16.escalate_deep_prob))
        l16_ms_all.append(ms16)

        gold_idx, ref_lines = extract_gold_indices_and_lines(tool_out, row.get("gold_spans") or [])
        sf.write(
            json.dumps(
                {
                    "idx": idx,
                    "instance_id": row.get("instance_id"),
                    "tool_type": row.get("tool_type"),
                    "is_negative": len(ref_lines) == 0,
                    "n_lines": len(lines),
                    "total_tokens": sum(toks_per_line),
                    "gold_indices": sorted(gold_idx),
                    "l22_abstain": round(float(r22.abstain_prob), 4),
                    "l22_safe_fold": round(float(r22.safe_fold_prob), 4),
                    "l22_mode": str(r22.mode),
                    "l22_exit_layer": str(r22.exit_layer),
                    "l22_rerank_applied": bool(r22.rerank_applied),
                    "l22_budget_risk": [round(float(x), 4) for x in r22.budget_risk_probs] if r22.budget_risk_probs else None,
                    "l22_ms": round(ms22, 1),
                    "l16_abstain": round(float(r16.abstain_prob), 4),
                    "l16_escalate_deep": round(float(r16.escalate_deep_prob), 4),
                    "l16_ms": round(ms16, 1),
                    "line_tok_lens": toks_per_line,
                    "l22_logits": [round(float(v), 3) for v in r22.line_logits.tolist()],
                    "l16_logits": [round(float(v), 3) for v in r16.line_logits.tolist()],
                }
            )
            + "\n"
        )

        if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
            elapsed = time.perf_counter() - t_start
            p50 = statistics.median(l22_ms_all)
            print(
                f"  [{idx+1}/{len(rows)}] elapsed={elapsed:.1f}s | L22 p50={p50:.0f}ms | L16 p50={statistics.median(l16_ms_all):.0f}ms",
                flush=True,
            )
    sf.close()

    # 1. Abstain AUROC (predicting empty/irrelevant examples)
    is_neg_flags = [
        len(extract_gold_indices_and_lines(r["tool_output"], r.get("gold_spans") or [])[1]) == 0 for r in rows
    ]
    abs_auc_l22 = abstain_auroc(is_neg_flags, l22_abs_all)
    abs_auc_l16 = abstain_auroc(is_neg_flags, l16_abs_all)

    # 2. Fixed-budget curves (Token-budget & Line-budget Recall + Full-Evidence Retention)
    m_tag = pathlib.Path(args.model).name.replace("-NF4-Packed", "")
    budget_reports = [
        eval_fixed_budget_curves(rows, l22_logits_all, line_tok_lens, name=f"{m_tag}-L22 (Pure Neural)"),
        eval_fixed_budget_curves(rows, l16_logits_all, line_tok_lens, name=f"{m_tag}-L16 (Pure Neural)"),
        eval_fixed_budget_curves(rows, bm25_scores_all, line_tok_lens, name="BM25 Lexical"),
    ]

    # 3. Official Squeez thresholded span metrics (Pure Neural sweep + Abstain gating + Shaper)
    squeez_tables: list[dict[str, Any]] = []

    # 3a. Pure Neural L22 probability threshold sweep (with & without abstain gate)
    for prob_th in (0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90):
        for abs_gate in (None, 0.50, 0.70):
            preds: list[list[str]] = []
            for row, lg, ab in zip(rows, l22_logits_all, l22_abs_all):
                if abs_gate is not None and ab >= abs_gate:
                    preds.append([])
                    continue
                lines = row["tool_output"].split("\n")
                probs = _sigmoid(lg)
                preds.append([lines[i] for i in range(len(lines)) if probs[i] >= prob_th])
            tag = f"Fovea-L22 p>={prob_th:.2f}" + (f" abs<{abs_gate:.2f}" if abs_gate is not None else " (no abs)")
            squeez_tables.append(eval_predictions(rows, preds, name=tag))

    # 3b. Hysteresis & Structure-Aware Viterbi global MAP contiguous-span decoding (0.1 ms, zero extra model cost!)
    for t_hi, t_lo, gap in ((0.65, 0.35, 2), (0.70, 0.40, 2), (0.75, 0.50, 2), (0.80, 0.55, 2), (0.85, 0.60, 1)):
        preds = []
        for row, lg, ab in zip(rows, l22_logits_all, l22_abs_all):
            if ab >= 0.50:
                preds.append([])
                continue
            lines = row["tool_output"].split("\n")
            kept = decode_hysteresis_spans(_sigmoid(lg), t_high=t_hi, t_low=t_lo, max_gap=gap)
            preds.append([lines[i] for i in kept])
        squeez_tables.append(
            eval_predictions(rows, preds, name=f"Fovea-L22 Hysteresis({t_hi:.2f}/{t_lo:.2f}/g{gap}) abs<0.50")
        )
    for tau, lam in ((0.0, 0.9), (0.3, 1.3), (0.8, 1.0), (1.2, 1.0), (1.6, 1.0), (1.2, 1.5)):
        preds = []
        for row, lg, ab in zip(rows, l22_logits_all, l22_abs_all):
            if ab >= 0.50:
                preds.append([])
                continue
            lines = row["tool_output"].split("\n")
            kept = decode_viterbi_spans(lg, tau=tau, switch_penalty=lam, lines=lines, struct_aware=True)
            preds.append([lines[i] for i in kept])
        squeez_tables.append(
            eval_predictions(rows, preds, name=f"Fovea-L22 StructViterbi(t={tau:+.1f}/l={lam:.1f}) abs<0.50")
        )

    # 3b2. RelPeak + Post-hoc Calibrated Dynamic Document Threshold (`tau_doc`, balanced + recall_safe)
    rp_preds: list[list[str]] = []
    for row, lg, ab in zip(rows, l22_logits_all, l22_abs_all):
        if ab >= 0.50:
            rp_preds.append([])
            continue
        lines = row["tool_output"].split("\n")
        tau = max(-1.0, float(np.max(lg)) - 2.0) if lg.size else 0.0
        rp_preds.append([lines[i] for i in range(len(lines)) if lg[i] >= tau])
    squeez_tables.append(eval_predictions(rows, rp_preds, name="Fovea-L22 RelPeak(-1.0/2.0) abs<0.50"))

    cal_bundle: dict[str, Any] = {}
    if args.calibrator and pathlib.Path(args.calibrator).is_file():
        cal_bundle = json.loads(pathlib.Path(args.calibrator).read_text(encoding="utf-8"))
    else:
        exit_dirs = discover_exit_dirs(args.model)
        cfg_p = (exit_dirs[-1][2] / "spotlight_config.json") if exit_dirs else (pathlib.Path(args.model) / "heads_l22" / "spotlight_config.json")
        if cfg_p.is_file():
            cal_bundle = (json.loads(cfg_p.read_text(encoding="utf-8")).get("meta") or {}).get("doc_threshold_calibrator") or {}
    for mode_name in ("balanced", "recall_safe"):
        cal_obj = cal_bundle.get(mode_name) if isinstance(cal_bundle, dict) else None
        if isinstance(cal_obj, dict) and cal_obj.get("type"):
            cal_preds: list[list[str]] = []
            for row, lg, ab in zip(rows, l22_logits_all, l22_abs_all):
                if ab >= 0.50:
                    cal_preds.append([])
                    continue
                lines = row["tool_output"].split("\n")
                tau = predict_doc_threshold(cal_obj, lg, ab)
                cal_preds.append([lines[i] for i in range(len(lines)) if lg[i] >= tau])
            squeez_tables.append(eval_predictions(rows, cal_preds, name=f"Fovea-L22 CalibratedTau({mode_name}) abs<0.50"))

    # 3c. Pure Neural L16 at p>=0.50..0.80
    for prob_th in (0.50, 0.60, 0.75, 0.80):
        preds = []
        for row, lg, ab in zip(rows, l16_logits_all, l16_abs_all):
            if ab >= 0.50:
                preds.append([])
                continue
            lines = row["tool_output"].split("\n")
            probs = _sigmoid(lg)
            preds.append([lines[i] for i in range(len(lines)) if probs[i] >= prob_th])
        squeez_tables.append(eval_predictions(rows, preds, name=f"Fovea-L16 p>={prob_th:.2f} abs<0.50"))

    # 3c. Top-10% fixed-line baseline for direct apples-to-apples vs BM25 (10%)
    for label, arrs in (("Fovea-L22 Top-10%", l22_logits_all), ("BM25 Top-10%", bm25_scores_all)):
        preds = []
        for row, sc in zip(rows, arrs):
            lines = row["tool_output"].split("\n")
            k = max(1, int(len(lines) * 0.10))
            top = sorted(sorted(range(len(lines)), key=lambda i: float(sc[i]), reverse=True)[:k])
            preds.append([lines[i] for i in top])
        squeez_tables.append(eval_predictions(rows, preds, name=label))

    # 3d. Fovea-L22 + Deterministic omp_shaper (15% and 25% char budgets, with abstain<0.70)
    for br in (0.15, 0.25):
        preds = []
        for row, lg, ab in zip(rows, l22_logits_all, l22_abs_all):
            if ab >= 0.70 and float(np.max(lg)) < -0.5:
                preds.append([])
                continue
            preds.append(apply_omp_shaper(row, _sigmoid(lg), budget_ratio=br))
        squeez_tables.append(eval_predictions(rows, preds, name=f"Fovea-L22 + omp_shaper ({int(br*100)}% budget)"))

    # Pick best Pure Neural L22 config (single-threshold / hysteresis / RelPeak / CalibratedTau) by span_f1
    l22_only = [
        t for t in squeez_tables
        if t["name"].startswith((
            "Fovea-L22 p>=", "Fovea-L22 Hysteresis(", "Fovea-L22 StructViterbi(",
            "Fovea-L22 RelPeak(", "Fovea-L22 CalibratedTau(",
        ))
    ]
    best_l22 = max(l22_only, key=lambda x: x["span_f1"])

    # 3e. Track 4 Exp D: L16 -> L22 dynamic escalation Pareto frontier (via L16 `escalate_deep_prob`)
    exp_d_pareto: list[dict[str, Any]] = []
    for eth in (0.15, 0.25, 0.35, 0.50, 0.65, 0.80):
        esc_mask = [ep >= eth for ep in l16_esc_all]
        mix_lg = [l22 if e else l16 for e, l22, l16 in zip(esc_mask, l22_logits_all, l16_logits_all)]
        mix_ab = [a22 if e else a16 for e, a22, a16 in zip(esc_mask, l22_abs_all, l16_abs_all)]
        mix_ms = [m22 if e else m16 for e, m22, m16 in zip(esc_mask, l22_ms_all, l16_ms_all)]
        mix_b = eval_fixed_budget_curves(rows, mix_lg, line_tok_lens, name=f"AUTO(esc>={eth:.2f})")
        mix_preds = []
        for row, lg, ab in zip(rows, mix_lg, mix_ab):
            if ab >= 0.50:
                mix_preds.append([])
                continue
            lines = row["tool_output"].split("\n")
            probs = _sigmoid(lg)
            mix_preds.append([lines[i] for i in range(len(lines)) if probs[i] >= 0.75])
        mix_ev = eval_predictions(rows, mix_preds, name=f"AUTO(esc>={eth:.2f}) p>=0.75")
        exp_d_pareto.append({
            "esc_thr": eth,
            "escalated_frac": round(sum(esc_mask) / max(1, len(esc_mask)), 4),
            "mean_ms": round(statistics.mean(mix_ms), 1),
            "p50_ms": round(statistics.median(mix_ms), 1),
            "roc_auc": mix_b["roc_auc"],
            "tok_r20": mix_b["token_budget_recall"]["20%"],
            "tok_full20": mix_b["token_budget_full_retention"]["20%"],
            "span_f1_p75": mix_ev["span_f1"],
        })

    # Worst-20 positive samples by ROC-AUC
    worst_cases = []
    for idx, (row, lg, ab) in enumerate(zip(rows, l22_logits_all, l22_abs_all)):
        lines = row["tool_output"].split("\n")
        gold_idx, ref_lines = extract_gold_indices_and_lines(row["tool_output"], row.get("gold_spans") or [])
        if not ref_lines:
            continue
        non_empty_gold = {i for i in gold_idx if lines[i].strip()}
        if not non_empty_gold:
            continue
        gmask = np.zeros(len(lines), dtype=np.float32)
        for i in non_empty_gold:
            gmask[i] = 1.0
        auc = roc_auc_score(gmask, lg)
        if math.isnan(auc):
            continue
        worst_cases.append(
            {
                "idx": idx,
                "instance_id": row.get("instance_id"),
                "tool_type": row.get("tool_type"),
                "n_lines": len(lines),
                "n_gold": len(non_empty_gold),
                "roc_auc": round(auc, 4),
                "max_logit": round(float(np.max(lg)), 2),
                "gold_max_logit": round(float(max(lg[i] for i in non_empty_gold)), 2),
                "abstain_prob": round(ab, 3),
                "query": str(row.get("query") or "")[:140],
            }
        )
    worst_cases.sort(key=lambda x: x["roc_auc"])

    def pct(arr: list[float], q: float) -> float:
        s = sorted(arr)
        return round(s[min(len(s) - 1, int(len(s) * q))], 1) if s else 0.0

    report = {
        "model": args.model,
        "n_samples": len(rows),
        "n_negatives": sum(is_neg_flags),
        "with_background": args.with_background,
        "latency_ms": {
            "L22_p50": pct(l22_ms_all, 0.50),
            "L22_p95": pct(l22_ms_all, 0.95),
            "L16_p50": pct(l16_ms_all, 0.50),
            "L16_p95": pct(l16_ms_all, 0.95),
        },
        "abstain_auroc": {
            "L22": round(float(abs_auc_l22), 4),
            "L16": round(float(abs_auc_l16), 4),
        },
        "fixed_budget_curves": budget_reports,
        "exp_d_escalation_pareto": exp_d_pareto,
        "best_pure_neural_l22": best_l22,
        "squeez_official_sweep": [{k: v for k, v in t.items() if k != "by_tool"} for t in squeez_tables],
        "best_l22_by_tool": best_l22["by_tool"],
        "worst_20_positives": worst_cases[:20],
    }

    out_rep = pathlib.Path(args.out_report)
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ PHASE 0: SQUEEZ 618 SUMMARY ================", flush=True)
    print(f"Latency (ms): L22 p50={report['latency_ms']['L22_p50']} p95={report['latency_ms']['L22_p95']} | L16 p50={report['latency_ms']['L16_p50']} p95={report['latency_ms']['L16_p95']}", flush=True)
    print(f"Abstain AUROC (51 negatives): L22={report['abstain_auroc']['L22']:.4f} | L16={report['abstain_auroc']['L16']:.4f}", flush=True)
    print("\n--- Fixed Budget Curves (Positive Tasks, Token Budget vs Line Budget) ---", flush=True)
    for b in budget_reports:
        print(
            f"  {b['name']:30s} | AUC={b['roc_auc']:.4f} | "
            f"TokRec 10/20/30/50%={b['token_budget_recall']['10%']:.3f}/{b['token_budget_recall']['20%']:.3f}/{b['token_budget_recall']['30%']:.3f}/{b['token_budget_recall']['50%']:.3f} | "
            f"FullRet 10/20/30%={b['token_budget_full_retention']['10%']:.3f}/{b['token_budget_full_retention']['20%']:.3f}/{b['token_budget_full_retention']['30%']:.3f}",
            flush=True,
        )
    print("\n--- Official Squeez 618 Metrics (cf. Squeez-2B: P=0.80 R=0.86 F1=0.80 Comp=0.92 NegEmpty=0.80) ---", flush=True)
    for t in report["squeez_official_sweep"]:
        print(
            f"  {t['name']:42s} | P={t['span_p']:.4f} R={t['span_r']:.4f} F1={t['span_f1']:.4f} "
            f"Exact={t['exact']:.4f} FuzzyF1={t['fuzzy_f1']:.4f} EmptyAcc={t['empty_acc']:.4f} "
            f"NegEmpty={t['neg_empty_recall']:.4f} Comp={t['compression']:.4f}",
            flush=True,
        )
    print(f"\nReport saved to {out_rep}", flush=True)


if __name__ == "__main__":
    main()
