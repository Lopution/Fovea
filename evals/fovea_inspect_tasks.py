"""Unified 2026 third-party blind evaluation harness for Fovea powered by UK AISI `inspect_ai`.

Provides 4 immutable official third-party `@task` definitions:
  1. `squeez_618`            : Official KRLabsOrg/squeez 618-example held-out test set (pure line scoring)
  2. `ruler_16k`             : RULER NIAH_MV / NIAH_MK3 / VT_4hop 16K–64K single-pass stress benchmark
  3. `contextbench_verified` : Official Contextbench/ContextBench span & file retrieval benchmark
  4. `longbench_v2`          : Official zai-org/LongBench-v2 2-stage Fovea->LLM (strictly BARE question!)

Examples:
  # Offline pure-neural or BM25 line scoring (no external LLM calls):
  PYTHONPATH=src:. inspect eval evals/fovea_inspect_tasks.py@squeez_618 --model mockllm/model -T model_dir=bm25
  PYTHONPATH=src:. inspect eval evals/fovea_inspect_tasks.py@squeez_618 --model mockllm/model -T model_dir=/path/to/bundle
  PYTHONPATH=src:. inspect eval evals/fovea_inspect_tasks.py@ruler_16k  --model mockllm/model -T model_dir=/path/to/bundle
  # 2-stage LongBench-v2 with downstream LLM:
  PYTHONPATH=src:. inspect eval evals/fovea_inspect_tasks.py@longbench_v2 --model openai/gpt-4o-mini -T model_dir=/path/to/bundle
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Metric, SampleScore, Score, Scorer, Target, mean, metric, scorer
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fovea.metrics import abstain_auroc, bm25_score_lines, roc_auc_score
from fovea.nf4_engine import load_fovea_engine
from scripts.eval_longbench_v2 import compile_by_scores
from scripts.eval_ruler_stress import build_ruler_suite
from scripts.eval_squeez_618 import compute_span_metrics, extract_gold_indices_and_lines


@lru_cache(maxsize=4)
def _get_engine(model_dir: str, device: str = "auto", dtype: str = "auto") -> Any:
    if model_dir.lower() in ("bm25", "raw", "none"):
        return None
    return load_fovea_engine(model_dir, device=device, dtype=dtype)


def _score_lines(
    model_dir: str,
    query: str,
    lines: list[str],
    *,
    source: str = "tool",
    history: str = "",
    max_tokens: int = 8192,
    keep_frac: float = 0.20,
    device: str = "auto",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mode_tag = model_dir.lower()
    if mode_tag == "raw":
        return {
            "logits": np.ones(len(lines), dtype=np.float32),
            "abstain_prob": 0.0,
            "mode": "FOCUS_MAP",
            "cognitive_probs": None,
            "ms": 0.0,
        }
    if mode_tag == "bm25":
        sc = bm25_score_lines(query, lines).astype(np.float32)
        ab_p = 1.0 if (sc.size == 0 or float(np.max(sc)) <= 0.0) else 0.0
        return {
            "logits": sc,
            "abstain_prob": ab_p,
            "mode": "ABSTAIN" if ab_p >= 0.5 else "SAFE_FOLD",
            "cognitive_probs": None,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    eng = _get_engine(model_dir, device=device)
    res = eng.score_document(query, lines, source=source, history=history, max_tokens=max_tokens, keep_frac=keep_frac, max_hops=1)
    return {
        "logits": res.line_logits.astype(np.float32),
        "abstain_prob": float(res.abstain_prob),
        "mode": str(res.mode),
        "cognitive_probs": res.cognitive_probs,
        "ms": round(float(res.ms), 2),
    }


def _tok_recall_at_budget(scores: np.ndarray, gold: set[int], lines: list[str], frac: float) -> float:
    if not gold:
        return 1.0
    tw = np.asarray([max(1.0, len(ln) / 4.0) for ln in lines], dtype=np.float64)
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


def _locate_squeez_test(squeez_path: str = "") -> Path:
    if squeez_path:
        p = Path(squeez_path)
        if p.is_file():
            return p
    for cand in sorted(
        Path("/root/.cache/huggingface/hub/datasets--KRLabsOrg--tool-output-extraction-swebench/snapshots").glob(
            "*/canonical_test.jsonl"
        )
    ):
        return cand
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id="KRLabsOrg/tool-output-extraction-swebench",
            filename="canonical_test.jsonl",
            repo_type="dataset",
        )
    )


# ---------------------------------------------------------------------------
# Task 1: Official KRLabsOrg/squeez 618-example blind benchmark
# ---------------------------------------------------------------------------


@solver
def _squeez_line_solver(model_dir: str, max_tokens: int, device: str) -> Solver:
    async def solve(state: TaskState, _generate: Generate) -> TaskState:
        meta = state.metadata
        lines = meta["tool_output"].split("\n")
        out = _score_lines(
            model_dir,
            meta["query"],
            lines,
            source=meta.get("tool_type", "tool"),
            max_tokens=max_tokens,
            device=device,
        )
        state.metadata["score_out"] = {
            "logits": out["logits"].tolist(),
            "abstain_prob": out["abstain_prob"],
            "mode": out["mode"],
            "ms": out["ms"],
            "cognitive_probs": out["cognitive_probs"],
        }
        return state

    return solve


@metric
def _mean_finite() -> Metric:
    """Mean over finite numeric values only (so pos-only AUC/TokR and neg-only empty recall never mix)."""
    def compute(scores: list[SampleScore]) -> float:
        vals = [float(s.score.as_float()) for s in scores if s.score.value is not None and math.isfinite(float(s.score.as_float()))]
        return float(np.mean(vals)) if vals else 0.0
    return compute


@metric
def _squeez_abstain_auroc() -> Metric:
    """Exact corpus-level Abstain AUROC across all positive & negative Squeez samples."""
    def compute(scores: list[SampleScore]) -> float:
        flags, probs = [], []
        for s in scores:
            md = s.score.metadata or {}
            if "is_neg" in md and "abstain_prob" in md:
                flags.append(bool(md["is_neg"]))
                probs.append(float(md["abstain_prob"]))
        if not flags or not any(flags) or all(flags):
            return 0.5
        return float(abstain_auroc(flags, probs))
    return compute


@scorer(
    metrics={
        "roc_auc": [_mean_finite()],
        "span_f1": [mean()],
        "tok_r20": [_mean_finite()],
        "neg_empty": [_mean_finite()],
        "abs_auroc": [_squeez_abstain_auroc()],
        "latency_ms": [mean()],
    }
)
def _squeez_scorer() -> Scorer:
    async def score(state: TaskState, _target: Target) -> Score:
        meta = state.metadata
        so = meta["score_out"]
        lines = meta["tool_output"].split("\n")
        lg = np.asarray(so["logits"], dtype=np.float64)
        ab_p = float(so["abstain_prob"])
        gold_idx, ref_lines = extract_gold_indices_and_lines(meta["tool_output"], meta.get("gold_spans") or [])
        g = {int(i) for i in gold_idx if 0 <= int(i) < len(lines) and lines[int(i)].strip()}
        is_neg = not bool(g)

        if ab_p >= 0.50 or so["mode"] == "ABSTAIN":
            pred_lines: list[str] = []
        else:
            thr = 1e-6 if float(np.min(lg)) >= 0.0 else 0.0
            pred_lines = [lines[i].strip() for i in range(len(lines)) if lg[i] >= thr and lines[i].strip()]

        sm = compute_span_metrics(pred_lines, ref_lines)
        if not is_neg:
            y = np.zeros(len(lines), dtype=np.int32)
            for i in g:
                y[i] = 1
            auc = float(roc_auc_score(y, lg)) if 0 < y.sum() < len(y) else float("nan")
            tr20 = _tok_recall_at_budget(lg, g, lines, 0.20)
            neg_emp = float("nan")
        else:
            auc = float("nan")
            tr20 = float("nan")
            neg_emp = 1.0 if not pred_lines else 0.0

        return Score(
            value={
                "roc_auc": round(auc, 5) if math.isfinite(auc) else float("nan"),
                "span_f1": round(float(sm["f1"]), 5),
                "tok_r20": round(float(tr20), 5) if math.isfinite(tr20) else float("nan"),
                "neg_empty": round(float(neg_emp), 5) if math.isfinite(neg_emp) else float("nan"),
                "abs_auroc": ab_p,
                "latency_ms": float(so["ms"]),
            },
            metadata={"is_neg": is_neg, "abstain_prob": ab_p, "mode": so["mode"]},
        )

    return score


@task
def squeez_618(
    model_dir: str = "bm25",
    max_tokens: int = 8192,
    device: str = "auto",
    squeez_path: str = "",
    limit: int = 0,
) -> Task:
    path = _locate_squeez_test(squeez_path)
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit > 0:
        rows = rows[:limit]
    samples = [
        Sample(
            id=f"{r.get('instance_id') or r.get('id') or 'sq'}__{i:04d}",
            input=str(r["query"]),
            metadata={
                "query": str(r["query"]),
                "tool_output": str(r["tool_output"]),
                "tool_type": str(r.get("tool_type") or "tool"),
                "gold_spans": r.get("gold_spans") or [],
            },
        )
        for i, r in enumerate(rows)
    ]
    return Task(
        dataset=MemoryDataset(samples, name="squeez_618"),
        solver=_squeez_line_solver(model_dir=model_dir, max_tokens=max_tokens, device=device),
        scorer=_squeez_scorer(),
    )


# ---------------------------------------------------------------------------
# Task 2: RULER 16K–64K Single-Pass Stress Benchmark (NIAH_MV / NIAH_MK3 / VT_4hop)
# ---------------------------------------------------------------------------


@solver
def _ruler_line_solver(model_dir: str, max_tokens: int, device: str) -> Solver:
    async def solve(state: TaskState, _generate: Generate) -> TaskState:
        meta = state.metadata
        doc_chars = sum(len(ln) + 1 for ln in meta["lines"])
        out = _score_lines(
            model_dir,
            meta["query"],
            meta["lines"],
            source="ruler.txt",
            max_tokens=max_tokens,
            keep_frac=min(0.95, 16_000.0 / max(doc_chars, 1)),
            device=device,
        )
        state.metadata["score_out"] = {
            "logits": out["logits"].tolist(),
            "mode": out["mode"],
            "ms": out["ms"],
        }
        return state

    return solve


@scorer(metrics={"exact_4k": [mean()], "recall_4k": [mean()], "auto_exact": [mean()], "auto_fold": [mean()], "latency_ms": [mean()]})
def _ruler_scorer() -> Scorer:
    async def score(state: TaskState, _target: Target) -> Score:
        meta = state.metadata
        so = meta["score_out"]
        lines: list[str] = meta["lines"]
        lg = np.asarray(so["logits"], dtype=np.float64)
        gold_idx: set[int] = set(meta["gold_indices"])
        pruned = compile_by_scores(lines, lg, budget_chars=16_000, ctx_pad=1)
        kept_cnt = sum(1 for gi in gold_idx if lines[gi] in pruned)
        rec = kept_cnt / max(len(gold_idx), 1)
        exact = 1.0 if kept_cnt == len(gold_idx) else 0.0
        is_sf = so["mode"] == "SAFE_FOLD"
        auto_ex = exact if is_sf else 1.0
        return Score(
            value={
                "exact_4k": exact,
                "recall_4k": round(rec, 5),
                "auto_exact": auto_ex,
                "auto_fold": 1.0 if is_sf else 0.0,
                "latency_ms": float(so["ms"]),
            },
            metadata={"family": meta["family"]},
        )

    return score


@task
def ruler_16k(
    model_dir: str = "bm25",
    context_tokens: int = 16384,
    n_per_family: int = 10,
    device: str = "auto",
    seed: int = 2026,
) -> Task:
    cases = build_ruler_suite(seed=seed, lengths=(context_tokens,), n_per_cell=n_per_family)
    samples = [
        Sample(
            id=str(c["id"]),
            input=str(c["query"]),
            metadata={
                "family": str(c["family"]),
                "query": str(c["query"]),
                "lines": list(c["lines"]),
                "gold_indices": sorted(int(x) for x in c["gold_lines"]),
            },
        )
        for c in cases
    ]
    return Task(
        dataset=MemoryDataset(samples, name=f"ruler_{context_tokens}"),
        solver=_ruler_line_solver(model_dir=model_dir, max_tokens=max(16384, context_tokens), device=device),
        scorer=_ruler_scorer(),
    )


# ---------------------------------------------------------------------------
# Task 3: Official Contextbench/ContextBench (Verified / Pro / Poly / Multi)
# ---------------------------------------------------------------------------


@solver
def _contextbench_solver(model_dir: str, max_tokens: int, device: str, top_files: int, cache_dir: str) -> Solver:
    from scripts.eval_contextbench_official import _ensure_repo_checkout, _list_repo_code_files, _rank_files_bm25

    async def solve(state: TaskState, _generate: Generate) -> TaskState:
        meta = state.metadata
        repo_dir = _ensure_repo_checkout(meta["repo_url"], meta["base_commit"], Path(cache_dir))
        if repo_dir is None:
            state.metadata["pred_files"] = []
            state.metadata["pred_lines_by_file"] = {}
            return state
        files = _list_repo_code_files(repo_dir)
        ranked = _rank_files_bm25(meta["problem_statement"], files, top_files)
        pred_files = [rel for rel, _ in ranked]
        pred_lines_by_file: dict[str, list[int]] = {}
        for rel, txt in ranked:
            lines = txt.splitlines()
            if not lines:
                continue
            out = _score_lines(model_dir, meta["problem_statement"], lines, source=rel, max_tokens=max_tokens, device=device)
            lg = out["logits"]
            k = max(10, int(round(len(lines) * 0.20)))
            top_idx = sorted(int(i) + 1 for i in np.argsort(-lg)[:k])
            pred_lines_by_file[rel] = top_idx
        state.metadata["pred_files"] = pred_files
        state.metadata["pred_lines_by_file"] = pred_lines_by_file
        return state

    return solve


@scorer(metrics={"file_recall": [mean()], "line_recall": [mean()]})
def _contextbench_scorer() -> Scorer:
    async def score(state: TaskState, _target: Target) -> Score:
        meta = state.metadata
        gold_ctx = meta.get("gold_context") or []
        if isinstance(gold_ctx, str):
            try:
                gold_ctx = json.loads(gold_ctx)
            except Exception:
                gold_ctx = []
        gold_map: dict[str, list[dict[str, Any]]] = {}
        if isinstance(gold_ctx, dict):
            gold_map = gold_ctx
        elif isinstance(gold_ctx, list):
            for sp in gold_ctx:
                if isinstance(sp, dict) and sp.get("file"):
                    gold_map.setdefault(str(sp["file"]), []).append(sp)
        gold_files = set(gold_map.keys())
        pred_files = set(state.metadata.get("pred_files") or [])
        file_rec = (len(gold_files & pred_files) / len(gold_files)) if gold_files else 1.0

        pred_lines = state.metadata.get("pred_lines_by_file") or {}
        gold_tot, gold_hit = 0, 0
        for fp, spans in gold_map.items():
            p_set = set(pred_lines.get(fp) or [])
            for sp in spans or []:
                s_l = int(sp.get("start_line", sp.get("start", 1)))
                e_l = int(sp.get("end_line", sp.get("end", s_l)))
                for ln_i in range(s_l, e_l + 1):
                    gold_tot += 1
                    if ln_i in p_set:
                        gold_hit += 1
        line_rec = (gold_hit / gold_tot) if gold_tot > 0 else 1.0
        return Score(value={"file_recall": round(file_rec, 5), "line_recall": round(line_rec, 5)})

    return score


@task
def contextbench_verified(
    model_dir: str = "bm25",
    split_filter: str = "Verified",
    top_files: int = 8,
    max_tokens: int = 8192,
    device: str = "auto",
    cache_dir: str = "/tmp/contextbench_repos",
    limit: int = 25,
) -> Task:
    from datasets import load_dataset

    ds = load_dataset("Contextbench/ContextBench", split="train")
    samples: list[Sample] = []
    for row in ds:
        if split_filter and str(row.get("source") or "") != split_filter:
            continue
        samples.append(
            Sample(
                id=str(row.get("instance_id") or len(samples)),
                input=str(row.get("problem_statement") or ""),
                metadata={
                    "repo_url": str(row.get("repo_url") or row.get("repo") or ""),
                    "base_commit": str(row.get("base_commit") or ""),
                    "problem_statement": str(row.get("problem_statement") or ""),
                    "gold_context": row.get("gold_context"),
                },
            )
        )
        if limit > 0 and len(samples) >= limit:
            break
    return Task(
        dataset=MemoryDataset(samples, name=f"contextbench_{split_filter.lower()}"),
        solver=_contextbench_solver(
            model_dir=model_dir, max_tokens=max_tokens, device=device, top_files=top_files, cache_dir=cache_dir
        ),
        scorer=_contextbench_scorer(),
    )


# ---------------------------------------------------------------------------
# Task 4: Official zai-org/LongBench-v2 (2-Stage, STRICTLY BARE QUESTION!)
# ---------------------------------------------------------------------------


@solver
def _longbench_prune_and_answer(model_dir: str, budget_chars: int, max_tokens: int, device: str, auto_mode: bool) -> Solver:
    gen = generate()

    async def solve(state: TaskState, generate_fn: Generate) -> TaskState:
        meta = state.metadata
        ctx = str(meta["context"])
        lines = ctx.splitlines()
        if len(lines) < 30:
            lines = [ctx[i : i + 300] for i in range(0, len(ctx), 300)]

        # M-M3: STRICTLY BARE question (NEVER concatenate MCQ choices A/B/C/D into pruner!)
        # Pure blind neural routing: never inspect `meta["domain"]` to bypass SafeFold.
        bare_q = str(meta["question"]).strip()
        out = _score_lines(
            model_dir,
            bare_q,
            lines,
            source="document",
            max_tokens=max_tokens,
            keep_frac=min(0.95, float(budget_chars) / max(len(ctx), 1)),
            device=device,
        )
        safe_fold = out["mode"] == "SAFE_FOLD"
        if model_dir.lower() == "raw" or (auto_mode and not safe_fold):
            used_ctx = ctx
        else:
            used_ctx = compile_by_scores(lines, out["logits"], budget_chars=budget_chars, ctx_pad=2)

        state.metadata["compression_ratio"] = round(1.0 - (len(used_ctx) / max(len(ctx), 1)), 4)
        state.metadata["safe_fold"] = bool(safe_fold)
        state.metadata["prune_ms"] = float(out["ms"])
        state.user_prompt.text = (
            f"Context:\n{used_ctx}\n\n"
            f"Question: {bare_q}\n"
            f"(A) {meta['choice_A']}\n(B) {meta['choice_B']}\n(C) {meta['choice_C']}\n(D) {meta['choice_D']}\n"
            "Answer with only the single option letter (A, B, C, or D)."
        )
        return await gen(state, generate_fn)

    return solve


@scorer(metrics={"accuracy": [mean()], "compression": [mean()], "safe_fold_rate": [mean()]})
def _longbench_mcq_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        raw = (state.output.completion or "").strip().upper()
        m = re.search(r"\b([ABCD])\b", raw)
        pred = m.group(1) if m else ""
        acc = 1.0 if pred == target.text.strip().upper() else 0.0
        return Score(
            value={
                "accuracy": acc,
                "compression": float(state.metadata.get("compression_ratio", 0.0)),
                "safe_fold_rate": 1.0 if state.metadata.get("safe_fold") else 0.0,
            }
        )

    return score


@task
def longbench_v2(
    model_dir: str = "bm25",
    budget_chars: int = 64000,
    max_tokens: int = 8192,
    auto_mode: bool = True,
    device: str = "auto",
    limit: int = 50,
) -> Task:
    from datasets import load_dataset

    try:
        ds = load_dataset("zai-org/LongBench-v2", split="train")
    except Exception:
        ds = load_dataset("THUDM/LongBench-v2", split="train")
    samples: list[Sample] = []
    for i, it in enumerate(ds):
        samples.append(
            Sample(
                id=str(it.get("_id") or f"lb2_{i}"),
                input=str(it["question"]),
                target=str(it["answer"]).strip().upper(),
                metadata={
                    "domain": str(it.get("domain") or ""),
                    "question": str(it["question"]),
                    "context": str(it["context"]),
                    "choice_A": str(it["choice_A"]),
                    "choice_B": str(it["choice_B"]),
                    "choice_C": str(it["choice_C"]),
                    "choice_D": str(it["choice_D"]),
                },
            )
        )
        if limit > 0 and len(samples) >= limit:
            break
    return Task(
        dataset=MemoryDataset(samples, name="longbench_v2"),
        solver=_longbench_prune_and_answer(
            model_dir=model_dir, budget_chars=budget_chars, max_tokens=max_tokens, device=device, auto_mode=auto_mode
        ),
        scorer=_longbench_mcq_scorer(),
    )
