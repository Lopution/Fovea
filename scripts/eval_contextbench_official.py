#!/usr/bin/env python3
"""Official EuniAI/ContextBench (`contextbench_verified`) Runner for Fovea-3B + L8 Hybrid Retriever.

Produces strictly formatted unified trajectory JSONL (`instance_id`, `traj_data.pred_files`,
`traj_data.pred_spans`, `traj_data.pred_steps`) accepted directly by the official evaluator:
    python -m contextbench.evaluate --gold <parquet> --pred <pred.jsonl> --out <results.jsonl>

Supports side-by-side comparison on identical checked-out repositories:
  - `--stage1 bm25`  : Pure lexical BM25 whole-repo file retrieval + Fovea-L22 line/span compiler
  - `--stage1 l8`    : Frozen-backbone Fovea-L8 Hybrid (Dense + Neural-IDF) file retrieval + Fovea-L22
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer, LlamaModel

from fovea.metrics import bm25_score_lines
from fovea.nf4_engine import load_fovea_engine
from fovea.retriever import HybridRepoIndex, load_retriever_checkpoint
from fovea.runtime import discover_exit_dirs, predict_doc_threshold
from scripts.train_l8_retriever import forward_frozen_l8

_CODE_EXTS = {
    ".py", ".rs", ".go", ".ts", ".tsx", ".js", ".jsx", ".java", ".kt",
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".rb", ".php", ".cs", ".swift", ".scala",
}
_SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build",
    "target", ".mypy_cache", ".pytest_cache", "vendor", ".tox",
}


def _list_repo_code_files(repo_dir: Path, *, max_files: int = 1200, max_bytes: int = 200_000) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for root, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
        for fn in sorted(files):
            p = Path(root) / fn
            if p.suffix.lower() not in _CODE_EXTS:
                continue
            try:
                if p.stat().st_size > max_bytes or p.stat().st_size == 0:
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = p.relative_to(repo_dir).as_posix()
            out.append((rel, txt))
            if len(out) >= max_files:
                return out
    return out


def _ensure_repo_checkout(repo_url: str, commit: str, cache_dir: Path) -> Path | None:
    slug = repo_url.rstrip("/").split("/")[-2:]
    repo_dir = cache_dir / "__".join(slug).replace(".git", "")
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not (repo_dir / ".git").is_dir():
        url = repo_url if repo_url.startswith(("http://", "https://", "git@")) else f"https://github.com/{repo_url}.git"
        r = subprocess.run(["git", "clone", "--quiet", url, str(repo_dir)], capture_output=True, text=True)
        if r.returncode != 0:
            return None
    r2 = subprocess.run(["git", "-C", str(repo_dir), "checkout", "--quiet", "--force", commit], capture_output=True, text=True)
    if r2.returncode != 0:
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "--quiet", "--all"], capture_output=True, text=True)
        r3 = subprocess.run(["git", "-C", str(repo_dir), "checkout", "--quiet", "--force", commit], capture_output=True, text=True)
        if r3.returncode != 0:
            return None
    return repo_dir


def _indices_to_spans(indices: list[int], total_lines: int, *, pad: int = 2, merge_gap: int = 3) -> list[dict[str, Any]]:
    if not indices:
        return []
    expanded: set[int] = set()
    for i in indices:
        for j in range(max(0, i - pad), min(total_lines, i + pad + 1)):
            expanded.add(j)
    s = sorted(expanded)
    runs: list[list[int]] = [[s[0], s[0]]]
    for x in s[1:]:
        if x <= runs[-1][1] + merge_gap:
            runs[-1][1] = x
        else:
            runs.append([x, x])
    # ContextBench spans are 1-based inclusive
    return [{"type": "line", "start": a + 1, "end": b + 1} for a, b in runs]


def _rank_files_bm25(query: str, files: list[tuple[str, str]], top_k: int) -> list[tuple[str, str]]:
    summaries = [f"{rel}\n" + "\n".join(txt.splitlines()[:120]) for rel, txt in files]
    scores = bm25_score_lines(query, summaries)
    order = np.argsort(-scores)[:top_k]
    return [files[int(i)] for i in order]


@torch.no_grad()
def _rank_files_l8(
    query: str,
    files: list[tuple[str, str]],
    *,
    l8_backbone: LlamaModel,
    l8_head: Any,
    tok: Any,
    device: str,
    top_k: int,
    max_d_toks: int = 512,
    batch_size: int = 32,
) -> list[tuple[str, str]]:
    # Fast lexical pre-filter if repo has >256 files so L8 stays <2s/repo
    cand_files = _rank_files_bm25(query, files, min(len(files), 160)) if len(files) > 160 else files
    enc_q = tok([query[:600]], padding=True, truncation=True, max_length=160, return_tensors="pt")
    q_ids, q_m = enc_q["input_ids"].to(device), enc_q["attention_mask"].to(device)
    hq = forward_frozen_l8(l8_backbone, q_ids, q_m, layer_idx=l8_head.cfg.layer_idx)
    qd, qs = l8_head.encode(hq, q_m, is_query=True)
    q_bag = l8_head.sparse_bag_from_tokens(q_ids[0], qs[0], top_k=l8_head.cfg.top_sparse_terms)

    idx = HybridRepoIndex(sparse_alpha=float(l8_head.sparse_alpha.item()))
    by_rel = {rel: txt for rel, txt in cand_files}
    for off in range(0, len(cand_files), batch_size):
        chunk = cand_files[off : off + batch_size]
        texts = [f"FILE: {rel}\n" + "\n".join(txt.splitlines()[:160]) for rel, txt in chunk]
        enc_d = tok(texts, padding=True, truncation=True, max_length=max_d_toks, return_tensors="pt")
        d_ids, d_m = enc_d["input_ids"].to(device), enc_d["attention_mask"].to(device)
        hd = forward_frozen_l8(l8_backbone, d_ids, d_m, layer_idx=l8_head.cfg.layer_idx)
        dd, ds = l8_head.encode(hd, d_m, is_query=False)
        bags = [
            l8_head.sparse_bag_from_tokens(d_ids[i], ds[i], top_k=l8_head.cfg.top_sparse_terms)
            for i in range(len(chunk))
        ]
        idx.add_batch([rel for rel, _ in chunk], dd.cpu().numpy(), bags)

    hits = idx.search(qd[0].cpu().numpy(), q_bag, top_k=top_k)
    return [(rel, by_rel[rel]) for rel, _ in hits]


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate official EuniAI/ContextBench unified pred.jsonl via Fovea")
    ap.add_argument("--gold-parquet", type=Path, required=True, help="Contextbench/ContextBench parquet file")
    ap.add_argument("--model", required=True, help="Fovea-3B model dir (NF4 packed or merged HF)")
    ap.add_argument("--hf-backbone", default="", help="Merged HF dir for frozen L8 encoder (defaults to --model)")
    ap.add_argument("--stage1", choices=["bm25", "l8"], default="l8")
    ap.add_argument("--top-files", type=int, default=8)
    ap.add_argument("--max-instances", type=int, default=100)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/contextbench_repos"))
    ap.add_argument("--out-pred", type=Path, required=True)
    ap.add_argument("--calibrator-mode", choices=["balanced", "recall_safe", "fixed"], default="recall_safe")
    args = ap.parse_args()

    import pandas as pd

    df = pd.read_parquet(args.gold_parquet)
    if args.max_instances > 0:
        df = df.head(args.max_instances)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = load_fovea_engine(args.model, device=device)

    # Load optional post-hoc calibrator embedded in deepest exit spotlight_config.json
    cal_obj = None
    exit_dirs = discover_exit_dirs(args.model)
    cfg_p = (exit_dirs[-1][2] / "spotlight_config.json") if exit_dirs else (Path(args.model) / "heads_l22" / "spotlight_config.json")
    if cfg_p.is_file() and args.calibrator_mode != "fixed":
        meta = json.loads(cfg_p.read_text(encoding="utf-8")).get("meta") or {}
        cal_obj = (meta.get("doc_threshold_calibrator") or {}).get(args.calibrator_mode)

    l8_backbone = None
    l8_head = None
    l8_tok = None
    if args.stage1 == "l8":
        ret_dir = Path(args.model) / "heads_l8_retriever"
        assert ret_dir.is_dir(), f"Missing L8 retriever head at {ret_dir}"
        l8_head = load_retriever_checkpoint(ret_dir, device=device)
        bb_path = args.hf_backbone or args.model
        l8_tok = AutoTokenizer.from_pretrained(bb_path)
        if l8_tok.pad_token_id is None:
            l8_tok.pad_token_id = l8_tok.eos_token_id or 0
        l8_backbone = LlamaModel.from_pretrained(bb_path, dtype=torch.bfloat16, attn_implementation="sdpa")
        l8_backbone.layers = l8_backbone.layers[: l8_head.cfg.layer_idx]
        l8_backbone.to(device).eval()

    args.out_pred.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n_done = 0
    with args.out_pred.open("w", encoding="utf-8") as fout:
        for idx, row in df.iterrows():
            inst_id = str(row.get("original_inst_id") or row.get("instance_id") or idx)
            repo_url = str(row.get("repo_url") or row.get("repo") or "")
            commit = str(row.get("commit") or row.get("base_commit") or "")
            query = str(row.get("problem_statement") or row.get("query") or "")

            repo_dir = _ensure_repo_checkout(repo_url, commit, args.cache_dir)
            if repo_dir is None:
                continue
            files = _list_repo_code_files(repo_dir)
            if not files:
                continue

            if args.stage1 == "l8":
                top_f = _rank_files_l8(
                    query, files, l8_backbone=l8_backbone, l8_head=l8_head, tok=l8_tok, device=device, top_k=args.top_files,
                )
            else:
                top_f = _rank_files_bm25(query, files, args.top_files)

            pred_files: list[str] = []
            pred_spans: dict[str, list[dict[str, Any]]] = {}
            for rel, txt in top_f:
                lines = txt.splitlines()
                if not lines:
                    continue
                res = engine.score_document(query, lines, source=f"read {rel}", exit_layer="L22", max_hops=1)
                if res.abstain_prob >= 0.65:
                    continue
                lg = res.line_logits
                if cal_obj is not None:
                    tau = predict_doc_threshold(cal_obj, lg, res.abstain_prob)
                else:
                    tau = max(-0.5, float(np.max(lg)) - 2.2)
                kept = [i for i in range(len(lines)) if float(lg[i]) >= tau]
                if not kept:
                    continue
                pred_files.append(rel)
                pred_spans[rel] = _indices_to_spans(kept, len(lines), pad=2, merge_gap=3)

            if not pred_files and top_f:
                rel0, txt0 = top_f[0]
                pred_files = [rel0]
                pred_spans = {rel0: [{"type": "line", "start": 1, "end": min(40, len(txt0.splitlines()))}]}

            rec = {
                "instance_id": inst_id,
                "repo_url": repo_url,
                "commit": commit,
                "traj_data": {
                    "pred_steps": [{"files": pred_files, "spans": pred_spans, "symbols": {}}],
                    "pred_files": pred_files,
                    "pred_spans": pred_spans,
                },
                "model_patch": "",
            }
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n_done += 1
            if n_done % 10 == 0 or n_done == len(df):
                print(f"  [ContextBench {args.stage1}] {n_done}/{len(df)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    print(f"DONE! Wrote {n_done} unified ContextBench predictions to {args.out_pred}", flush=True)


if __name__ == "__main__":
    main()
