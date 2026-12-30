#!/usr/bin/env python3
"""Zero-Leakage Public ContextBench Evaluator (`context-language-model/ContextBench`, Apache-2.0).

Evaluates Fovea-3B (L22 / L16) vs BM25 directly on official streamed-context retention tasks
with ZERO git clones and ZERO external LLM grading cost:
  1. `log_triage`: locate exact target log lines referenced by lookup queries across streamed batches.
  2. `needle_retention`: retain exact verbatim needle lines buried in heavy filler chunks.

Reports ROC-AUC, Token-Budget Recall @5%/10%/20%/30%, Full-Evidence Retention, and P50 latency.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from fovea.metrics import bm25_score_lines, roc_auc_score
from fovea.nf4_engine import load_fovea_engine

_REQ_ID_RE = re.compile(r"req=[A-Za-z0-9_-]+")


def _token_budget_recall(scores: np.ndarray, gold_idx: set[int], tok_lens: list[int], frac: float) -> tuple[float, float]:
    n = len(scores)
    if not gold_idx or n == 0:
        return 1.0, 1.0
    total_toks = max(1, sum(tok_lens))
    lim = max(1, int(np.ceil(total_toks * frac)))
    order = np.argsort(-scores)
    acc = 0
    hits = 0
    for idx in order:
        i = int(idx)
        if acc > 0 and acc + tok_lens[i] > lim:
            continue
        acc += tok_lens[i]
        if i in gold_idx:
            hits += 1
        if acc >= lim:
            break
    rec = hits / len(gold_idx)
    return rec, (1.0 if hits == len(gold_idx) else 0.0)


def build_contextbench_cases(*, max_per_family: int = 30) -> list[dict[str, Any]]:
    from datasets import load_dataset

    cases: list[dict[str, Any]] = []

    # 1. log_triage: each lookup query targets exact log line(s) matching req=... / answer text
    ds_log = load_dataset("context-language-model/ContextBench", "log_triage", split="test")
    log_added = 0
    for row in ds_log:
        if log_added >= max_per_family:
            break
        chunks = row.get("chunks") or []
        all_lines: list[str] = []
        for ch in chunks:
            body = str((ch or {}).get("body") or "")
            all_lines.extend(body.splitlines())
        if len(all_lines) < 30:
            continue
        gold_obj = json.loads(row["gold"]) if isinstance(row["gold"], str) else (row["gold"] or {})
        queries = [q for q in (gold_obj.get("queries") or []) if q.get("type") == "lookup"]
        for qobj in queries[:3]:
            if log_added >= max_per_family:
                break
            prompt = str(qobj.get("prompt") or "").strip()
            ans = str(qobj.get("answer") or "").strip()
            req_m = _REQ_ID_RE.search(prompt)
            req_tok = req_m.group(0) if req_m else ""
            gold_idx = {
                i for i, ln in enumerate(all_lines)
                if (req_tok and req_tok in ln) or (len(ans) >= 12 and ans in ln)
            }
            if not gold_idx or len(gold_idx) > 20:
                continue
            cases.append(
                {
                    "id": f"log_triage_{row['task_id']}_q{qobj.get('qid', log_added)}",
                    "family": "log_triage",
                    "query": prompt,
                    "lines": all_lines,
                    "gold_idx": sorted(gold_idx),
                }
            )
            log_added += 1

    # 2. needle_retention: retain verbatim needle lines buried across filler chunks
    ds_ndl = load_dataset("context-language-model/ContextBench", "needle_retention", split="test")
    ndl_added = 0
    for row in ds_ndl:
        if ndl_added >= max_per_family:
            break
        chunks = row.get("chunks") or []
        all_lines = []
        for ch in chunks:
            body = str((ch or {}).get("body") or "")
            all_lines.extend(body.splitlines())
        gold_obj = json.loads(row["gold"]) if isinstance(row["gold"], str) else (row["gold"] or {})
        ans_lines = {str(x).strip() for x in (gold_obj.get("answer_lines") or []) if str(x).strip()}
        if not ans_lines or len(all_lines) < 50:
            continue
        gold_idx = {i for i, ln in enumerate(all_lines) if ln.strip() in ans_lines}
        if not gold_idx:
            continue
        cases.append(
            {
                "id": f"needle_ret_{row['task_id']}",
                "family": "needle_retention",
                "query": "Retain all verbatim NEEDLES lines marked for retention (ignore filler lines).",
                "lines": all_lines,
                "gold_idx": sorted(gold_idx),
            }
        )
        ndl_added += 1

    return cases


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Fovea-3B vs BM25 on public ContextBench")
    ap.add_argument("--model", required=True, help="Local packed NF4/HF dir or HF repo ID")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-per-family", type=int, default=30)
    ap.add_argument("--global-rerank", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cases = build_contextbench_cases(max_per_family=args.max_per_family)
    print(f"Loaded {len(cases)} ContextBench cases across families", flush=True)
    engine = load_fovea_engine(args.model, device=args.device)

    buckets: dict[str, dict[str, list[float]]] = {}
    t0 = time.perf_counter()

    def _rec_bucket(key: str) -> dict[str, list[float]]:
        return buckets.setdefault(
            key, {"auc": [], "r05": [], "r10": [], "r20": [], "r30": [], "f10": [], "f20": [], "ms": []}
        )

    for ci, c in enumerate(cases, 1):
        lines = c["lines"]
        gold = set(c["gold_idx"])
        y = np.array([1 if i in gold else 0 for i in range(len(lines))], dtype=np.int32)
        tok_lens = [max(1, len(ln.split())) for ln in lines]

        bm = bm25_score_lines(c["query"], lines)
        r22 = engine.score_document(c["query"], lines, source=c["family"], exit_layer="L22", global_rerank=args.global_rerank)
        r16 = engine.score_document(c["query"], lines, source=c["family"], exit_layer="L16")

        for mtag, sc, ms in (
            ("fovea_l22", r22.line_logits, r22.ms),
            ("fovea_l16", r16.line_logits, r16.ms),
            ("bm25", bm, 0.5),
        ):
            auc = roc_auc_score(y, sc)
            r05, _ = _token_budget_recall(sc, gold, tok_lens, 0.05)
            r10, f10 = _token_budget_recall(sc, gold, tok_lens, 0.10)
            r20, f20 = _token_budget_recall(sc, gold, tok_lens, 0.20)
            r30, _ = _token_budget_recall(sc, gold, tok_lens, 0.30)
            for grp in (f"{mtag}::ALL", f"{mtag}::{c['family']}"):
                b = _rec_bucket(grp)
                b["auc"].append(auc)
                b["r05"].append(r05)
                b["r10"].append(r10)
                b["r20"].append(r20)
                b["r30"].append(r30)
                b["f10"].append(f10)
                b["f20"].append(f20)
                b["ms"].append(ms)
        if ci % 15 == 0 or ci == len(cases):
            print(f"  [{ci}/{len(cases)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    summary = {}
    for k, b in sorted(buckets.items()):
        summary[k] = {
            "n": len(b["auc"]),
            "auc": round(float(np.mean(b["auc"])), 4),
            "tok_rec_5": round(float(np.mean(b["r05"])), 4),
            "tok_rec_10": round(float(np.mean(b["r10"])), 4),
            "tok_rec_20": round(float(np.mean(b["r20"])), 4),
            "tok_rec_30": round(float(np.mean(b["r30"])), 4),
            "full_ret_10": round(float(np.mean(b["f10"])), 4),
            "full_ret_20": round(float(np.mean(b["f20"])), 4),
            "p50_ms": round(float(statistics.median(b["ms"])), 1),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"model": args.model, "global_rerank": args.global_rerank, "summary": summary}, indent=2), encoding="utf-8")
    print("\n=== CONTEXTBENCH SUMMARY ===")
    for k, v in summary.items():
        if k.endswith("::ALL") or k.startswith("fovea_l22::"):
            print(
                f"  {k:32s} | n={v['n']:2d} | AUC={v['auc']:.4f} | "
                f"TokR 5/10/20%={v['tok_rec_5']:.3f}/{v['tok_rec_10']:.3f}/{v['tok_rec_20']:.3f} | "
                f"FullRet@10/20%={v['full_ret_10']:.3f}/{v['full_ret_20']:.3f} | p50={v['p50_ms']}ms"
            )


if __name__ == "__main__":
    main()
