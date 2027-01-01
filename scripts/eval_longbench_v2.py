"""Public `THUDM/LongBench-v2` Stratified Evaluation (`n=40`, 40K–310K chars, 0-shot MCQ).

Stratified 5-domain subset (`n=40`):
  - Code Repository Understanding: 8
  - Long Structured Data Understanding: 5
  - Single-Document QA: 10
  - Multi-Document QA: 10
  - Long Dialogue History Understanding: 7

Stage 1 (`--compile`, runs on GPU e.g. Colab G4):
  Scores every document ONCE with `Fovea-3B` (L22 / L16) and `BM25`, saving compiled
  `4K` (`16K chars`), `16K` (`64K chars`), and `AUTO` (lossless `FOCUS_MAP` fallback when
  Expectile policy is cautious) contexts into a portable JSONL (`longbench_v2_compiled.jsonl`).

Stage 2 (`--grade`, runs locally or anywhere with OpenAI-compatible API / OpenCode Go):
  Sends `RAW`, `BM25 8K/16K`, and `Fovea 4K/16K/AUTO` to a single fixed downstream LLM under
  the official LongBench-v2 0-shot MCQ prompt and computes accuracy + compression ratio table!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from fovea.metrics import bm25_score_lines

TARGET_QUOTAS = {
    "Code Repository Understanding": 8,
    "Long Structured Data Understanding": 5,
    "Single-Document QA": 10,
    "Multi-Document QA": 10,
    "Long-dialogue History Understanding": 7,
}

TARGET_QUOTAS_120 = {
    "Code Repository Understanding": 8,
    "Long Structured Data Understanding": 5,
    "Long In-context Learning": 18,
    "Long-dialogue History Understanding": 20,
    "Multi-Document QA": 35,
    "Single-Document QA": 34,
}

MCQ_TEMPLATE = """\
Please read the following text and answer the question below.

<text>
{context}
</text>

What is the correct answer to this question: {question}
Choices:
(A) {choice_a}
(B) {choice_b}
(C) {choice_c}
(D) {choice_d}

Format your response strictly as follows: "The correct answer is (insert answer here)" where the answer is one of A, B, C, or D."""


def select_stratified_40(
    min_chars: int = 40_000,
    max_chars: int = 310_000,
    *,
    scale: int = 1,
    preset: str = "40",
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    try:
        ds = load_dataset("zai-org/LongBench-v2", split="train")
    except Exception:
        ds = load_dataset("THUDM/LongBench-v2", split="train")
    quotas = TARGET_QUOTAS_120 if str(preset) == "120" else TARGET_QUOTAS
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ds:
        dom = str(row.get("domain") or "")
        if dom not in quotas:
            continue
        ctx = str(row.get("context") or "")
        if min_chars <= len(ctx) <= max_chars:
            by_dom[dom].append(dict(row))

    selected: list[dict[str, Any]] = []
    for dom, base_quota in quotas.items():
        quota = base_quota if str(preset) == "120" else max(1, int(base_quota * max(1, scale)))
        pool = sorted(by_dom[dom], key=lambda r: (len(r["context"]), str(r.get("_id", ""))))
        if len(pool) <= quota:
            picked = pool
        else:
            # Deterministic evenly spaced stratification across document lengths
            idxs = [int(round(i * (len(pool) - 1) / (quota - 1))) for i in range(quota)]
            picked = [pool[i] for i in idxs]
        selected.extend(picked)
    return selected


def compile_by_scores(lines: list[str], scores: np.ndarray, budget_chars: int, ctx_pad: int = 1) -> str:
    """Keep highest-scoring lines (with +/- ctx_pad continuity) up to `budget_chars`, in original order."""
    n = len(lines)
    raw = "\n".join(lines)
    if len(raw) <= budget_chars:
        return raw
    order = np.argsort(-scores)
    kept = [False] * n
    used = 0
    for idx in order:
        i = int(idx)
        if kept[i]:
            continue
        span = [j for j in range(max(0, i - ctx_pad), min(n, i + ctx_pad + 1)) if not kept[j]]
        cost = sum(len(lines[j]) + 1 for j in span)
        if used + cost > budget_chars:
            span = [i]
            cost = len(lines[i]) + 1
            if used + cost > budget_chars:
                if used > budget_chars * 0.9:
                    break
                continue
        for j in span:
            kept[j] = True
            used += len(lines[j]) + 1
        if used >= budget_chars:
            break

    out: list[str] = []
    i = 0
    while i < n:
        if kept[i]:
            out.append(lines[i])
            i += 1
        else:
            j = i + 1
            while j < n and not kept[j]:
                j += 1
            out.append(f"... [omitted lines {i + 1}-{j}] ...")
            i = j
    return "\n".join(out)


def run_compile(
    export_dir: Path,
    out_jsonl: Path,
    exit_layer: str = "L22",
    window_tokens: int = 12288,
    *,
    scale: int = 1,
    preset: str = "40",
    global_rerank: bool = False,
) -> None:
    import torch
    from transformers import AutoTokenizer, LlamaModel
    from fovea.bundle import is_fovea_bundle_v1
    from fovea.nf4_engine import load_fovea_engine
    from fovea.prompt import build_sandwich_windows
    from fovea.runtime import discover_exit_dirs, forward_llama_with_heads, load_heads_checkpoint, resolve_exit_name
    from scripts.eval_ruler_stress import _eval_expectile_policy

    items = select_stratified_40(scale=scale, preset=preset)
    print(f"Selected {len(items)} stratified LongBench-v2 samples (40K–310K chars, preset={preset}, scale={scale})", flush=True)

    use_packed = (export_dir / "model_nf4_packed.safetensors").is_file() or is_fovea_bundle_v1(export_dir)
    engine = None
    model = None
    tok = None
    heads = None
    policy: dict[str, Any] = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eps = 1e-5
    use_packed = use_packed or (export_dir / "fovea_manifest.json").is_file()
    if use_packed:
        engine = load_fovea_engine(export_dir) if exit_layer == "auto" else load_fovea_engine(export_dir, exit_layer=exit_layer)
        exit_layer = getattr(engine, "exit_layer", getattr(engine, "default_exit", exit_layer))
        policy = getattr(engine, "policy_by_exit", {}).get(exit_layer, getattr(engine, "policy", {}))
    else:
        tok = AutoTokenizer.from_pretrained(export_dir, use_fast=True)
        model = LlamaModel.from_pretrained(export_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        eps = float(getattr(model.config, "rms_norm_eps", 1e-5))
        exit_dirs = discover_exit_dirs(export_dir)
        assert exit_dirs, f"No heads_l* exit dirs found under {export_dir}"
        by_tag = {tag: p for _, tag, p in exit_dirs}
        req_tag = resolve_exit_name(exit_layer, [tag for _, tag, _ in exit_dirs])
        head_dir = by_tag[req_tag]
        heads = load_heads_checkpoint(head_dir, device=device)
        cfg_j = json.loads((head_dir / "spotlight_config.json").read_text(encoding="utf-8"))
        policy = (cfg_j.get("meta") or {}).get("policy", {})

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with out_jsonl.open("w", encoding="utf-8") as f, torch.no_grad():
        for idx, it in enumerate(items, 1):
            ctx = str(it["context"])
            lines = ctx.splitlines()
            if len(lines) < 30:
                # Split giant single-line prose/JSON docs into ~300-char sentence chunks
                lines = [ctx[i : i + 300] for i in range(0, len(ctx), 300)]
            # M-M3: Fair blind query — NEVER leak MCQ answer choices into Fovea/BM25 context pruning!
            q = str(it["question"]).strip()

            # BM25 scores
            bm_sc = bm25_score_lines(q, lines)

            # Fovea scores across non-truncated sliding windows (strictly blind: neutral source, no domain bypass)
            if engine is not None:
                target_kf = min(0.95, 64_000.0 / float(max(len(ctx), 1)))
                res = engine.score_document(
                    q,
                    lines,
                    source="document",
                    max_tokens=window_tokens,
                    keep_frac=target_kf,
                    exit_layer=exit_layer,
                    global_rerank=global_rerank,
                )
                merged = res.line_logits
                doc_abs = float(res.abstain_prob)
                doc_safe = float(res.safe_fold_prob)
                n_wins = max(1, int(round(res.input_tokens / max(window_tokens, 1))))
            else:
                wins = build_sandwich_windows(q, lines, tok, source="document", max_tokens=window_tokens)
                n_wins = len(wins)
                merged = np.full(len(lines), -1e9, dtype=np.float32)
                abs_ps, safe_ps = [], []
                for w in wins:
                    ho = forward_llama_with_heads(model, heads, w, device, eps)
                    merged[w.line_start : w.line_end] = np.maximum(
                        merged[w.line_start : w.line_end], ho.line_logits.cpu().numpy()
                    )
                    abs_ps.append(float(ho.abstain_prob.item()))
                    safe_ps.append(float(ho.safe_fold_prob.item()))
                doc_abs = min(abs_ps) if abs_ps else 0.0
                doc_safe = min(safe_ps) if safe_ps else 0.0
            if engine is not None and getattr(engine, "_is_v1_bundle", False):
                safe_fold = res.mode == "SAFE_FOLD"
            elif engine is not None and res.conformal_threshold is not None and res.line_probs is not None:
                c_req = sum(len(lines[i]) + 1 for i in range(len(lines)) if float(res.line_probs[i]) >= float(res.conformal_threshold))
                safe_fold = c_req <= 64_000
            else:
                safe_fold = _eval_expectile_policy(policy, merged, doc_abs, doc_safe)

            fovea_4k = compile_by_scores(lines, merged, budget_chars=16_000, ctx_pad=1)
            fovea_16k = compile_by_scores(lines, merged, budget_chars=64_000, ctx_pad=2)
            fovea_auto = fovea_16k if safe_fold else ctx
            bm25_8k = compile_by_scores(lines, bm_sc, budget_chars=32_000, ctx_pad=1)
            bm25_16k = compile_by_scores(lines, bm_sc, budget_chars=64_000, ctx_pad=2)

            row = {
                "_id": it.get("_id"),
                "domain": it["domain"],
                "question": it["question"],
                "choice_A": it["choice_A"],
                "choice_B": it["choice_B"],
                "choice_C": it["choice_C"],
                "choice_D": it["choice_D"],
                "answer": str(it["answer"]).strip().upper(),
                "raw_chars": len(ctx),
                "windows": n_wins,
                "abstain_prob": round(doc_abs, 3),
                "safe_fold_prob": round(doc_safe, 3),
                "auto_folded": safe_fold,
                "contexts": {
                    "RAW": ctx,
                    "FOVEA_AUTO": fovea_auto,
                    "FOVEA_16K": fovea_16k,
                    "FOVEA_4K": fovea_4k,
                    "BM25_16K": bm25_16k,
                    "BM25_8K": bm25_8k,
                },
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"  [{idx:2d}/{len(items)}] {it['domain'][:18]:18s} raw={len(ctx):6d} wins={n_wins:2d} "
                f"4K={len(fovea_4k):5d} ({len(ctx)/max(len(fovea_4k),1):4.1f}x) safe={doc_safe:.2f} auto_fold={safe_fold} "
                f"elapsed={time.perf_counter()-t0:.0f}s",
                flush=True,
            )


def _extract_choice(text: str) -> str:
    m = re.search(r"The correct answer is\s*\(?([A-D])\)?", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.findall(r"\b([A-D])\b", text[-80:])
    return m2[-1].upper() if m2 else "?"


def _call_llm(base_url: str, api_key: str, model: str, prompt: str) -> str:
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 128,
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    return str(data["choices"][0]["message"]["content"] or "")


def _call_pi(model: str, prompt: str) -> str:
    import subprocess
    for attempt in range(2):
        try:
            proc = subprocess.run(
                [
                    "pi", "-p", "--mode", "json",
                    "--model", model,
                    "--thinking", "low",
                    "--no-tools", "--no-extensions", "--no-skills",
                    "--no-prompt-templates", "--no-context-files", "--no-mcp",
                ],
                input=prompt,
                capture_output=True,
                text=True,
                timeout=180,
            )
            last = ""
            for ln in proc.stdout.splitlines():
                try:
                    o = json.loads(ln)
                except Exception:
                    continue
                if o.get("type") == "turn_end":
                    for c in ((o.get("message") or {}).get("content") or []):
                        if isinstance(c, dict) and c.get("type") == "text" and c.get("text"):
                            last = c["text"]
            if last:
                return last
        except subprocess.TimeoutExpired:
            if attempt == 1:
                return ""
    return ""


def run_grade(
    compiled_jsonl: Path,
    report_out: Path,
    *,
    backend: str,
    base_url: str,
    api_key: str,
    model: str,
    methods: list[str],
    workers: int = 6,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    with compiled_jsonl.open("r", encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    results: dict[str, list[dict[str, Any]]] = {}
    cache_path = report_out.with_suffix(".cache.json")
    ctx_cache: dict[str, str] = {}
    if cache_path.is_file():
        try:
            ctx_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            ctx_cache = {}
    cache_lock = threading.Lock()
    n_api_calls = 0
    n_cache_hits = 0

    for m in methods:
        t0 = time.perf_counter()

        def _grade_one(r: dict[str, Any]) -> dict[str, Any]:
            nonlocal n_api_calls, n_cache_hits
            ctx = r["contexts"][m]
            ckey = f"{r['_id']}:{hashlib.md5(ctx.encode('utf-8')).hexdigest()}"
            with cache_lock:
                cached_pred = ctx_cache.get(ckey)
            if cached_pred is not None and cached_pred != "?":
                with cache_lock:
                    n_cache_hits += 1
                pred = cached_pred
            else:
                prompt = MCQ_TEMPLATE.format(
                    context=ctx,
                    question=r["question"],
                    choice_a=r["choice_A"],
                    choice_b=r["choice_B"],
                    choice_c=r["choice_C"],
                    choice_d=r["choice_D"],
                )
                ans_txt = _call_pi(model, prompt) if backend == "pi" else _call_llm(base_url, api_key, model, prompt)
                pred = _extract_choice(ans_txt)
                with cache_lock:
                    if pred != "?":
                        ctx_cache[ckey] = pred
                    n_api_calls += 1
            return {
                "_id": r["_id"],
                "domain": r["domain"],
                "gold": r["answer"],
                "pred": pred,
                "ok": pred == r["answer"],
                "raw_chars": r["raw_chars"],
                "comp_chars": len(ctx),
                "ratio": round(r["raw_chars"] / max(len(ctx), 1), 2),
            }

        with ThreadPoolExecutor(max_workers=workers) as ex:
            lst = list(ex.map(_grade_one, rows))
        results[m] = lst
        cache_path.write_text(json.dumps(ctx_cache, ensure_ascii=False), encoding="utf-8")
        ok_cnt = sum(1 for x in lst if x["ok"])
        miss_cnt = sum(1 for x in lst if x["pred"] == "?")
        raw_sum = sum(x["raw_chars"] for x in lst)
        comp_sum = sum(x["comp_chars"] for x in lst)
        print(
            f"METHOD {m:14s}: {ok_cnt:3d}/{len(rows)} ({ok_cnt/len(rows)*100:5.1f}%) | "
            f"compression={raw_sum/max(comp_sum,1):.2f}x | parse_miss={miss_cnt} | "
            f"api_calls={n_api_calls} cache_hits={n_cache_hits} | elapsed={time.perf_counter()-t0:.0f}s",
            flush=True,
        )

    summary = {}
    for m, lst in results.items():
        by_d = defaultdict(list)
        for x in lst:
            by_d[x["domain"]].append(1.0 if x["ok"] else 0.0)
        non_dlg = [1.0 if x["ok"] else 0.0 for x in lst if "dialogue" not in x["domain"].lower()]
        summary[m] = {
            "overall": round(float(np.mean([1.0 if x["ok"] else 0.0 for x in lst])), 4),
            "non_dialogue": round(float(np.mean(non_dlg)), 4),
            "by_domain": {d: round(float(np.mean(v)), 4) for d, v in by_d.items()},
            "mean_compression": round(float(np.mean([x["ratio"] for x in lst])), 2),
            "total_compression": round(sum(x["raw_chars"] for x in lst) / max(sum(x["comp_chars"] for x in lst), 1), 2),
        }
    report_out.write_text(json.dumps({"model": model, "summary": summary, "details": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--export-dir", type=Path, default=None)
    ap.add_argument("--exit-layer", default="auto")
    ap.add_argument("--window-tokens", type=int, default=12288)
    ap.add_argument("--scale", type=int, default=1, help="Multiplier on stratified quotas (1=n40, 3=n120)")
    ap.add_argument("--preset", default="40", choices=["40", "120"], help="40=legacy 5-domain n=40; 120=all-6-domain stratified n=120")
    ap.add_argument("--global-rerank", action="store_true", help="Enable L16->L22 two-stage global rerank for packed NF4")
    ap.add_argument("--compiled-jsonl", type=Path, default=Path("artifacts/longbench_v2_compiled.jsonl"))
    ap.add_argument("--report-out", type=Path, default=Path("artifacts/longbench_v2_report.json"))
    ap.add_argument("--backend", default="pi", choices=["pi", "openai"])
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--llm-model", default=os.environ.get("OPENAI_MODEL", "opencode-go/deepseek-v4.1-flash"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--methods", nargs="+", default=["RAW", "FOVEA_AUTO", "FOVEA_16K", "FOVEA_4K", "BM25_16K", "BM25_8K"])
    args = ap.parse_args()

    if args.compile:
        assert args.export_dir is not None
        run_compile(
            args.export_dir,
            args.compiled_jsonl,
            exit_layer=args.exit_layer,
            window_tokens=args.window_tokens,
            scale=args.scale,
            preset=args.preset,
            global_rerank=args.global_rerank,
        )
    if args.grade:
        if args.backend == "openai":
            assert args.api_key, "Set --api-key or OPENAI_API_KEY"
        run_grade(
            args.compiled_jsonl,
            args.report_out,
            backend=args.backend,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.llm_model,
            methods=args.methods,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
