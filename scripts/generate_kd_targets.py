#!/usr/bin/env python3
"""Generate soft-logit knowledge distillation targets from a converged Fovea-3B teacher.

Streams `train.jsonl` through `Fovea-3B` (HF or Packed NF4) and writes compact rounded
teacher targets (`line_logits`, `abstain_prob`, `budget_risk_probs`) keyed by `sample_id`
for `scripts/train_lora.py --kd-targets` (e.g. distilling Fovea-3B -> Fovea-Lite-1B MiniCPM5-1B).
Supports crash-safe `--resume` (skips already-cached `sample_id`s).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.schema import load_jsonl
from fovea.nf4_engine import load_fovea_engine


def main() -> None:
    ap = argparse.ArgumentParser(description="Cache Fovea-3B teacher soft logits for Fovea-Lite KD")
    ap.add_argument("--teacher-model", required=True, help="Converged Fovea-3B model dir (NF4-Packed or HF)")
    ap.add_argument("--input-jsonl", type=Path, required=True, help="Training SpotlightSample JSONL (e.g. v7_final/train.jsonl)")
    ap.add_argument("--out-jsonl", type=Path, required=True, help="Output teacher soft-target JSONL")
    ap.add_argument("--exit-layer", default="DEEP", help="Teacher exit layer (default: DEEP -> L22)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="Append and skip sample_ids already in --out-jsonl")
    args = ap.parse_args()

    done_ids: set[str] = set()
    if args.resume and args.out_jsonl.is_file():
        for ln in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                done_ids.add(str(json.loads(ln)["sample_id"]))
            except Exception:
                continue
        print(f"Resuming KD cache: {len(done_ids)} samples already scored in {args.out_jsonl}", flush=True)

    samples = load_jsonl(args.input_jsonl)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    todo = [s for s in samples if s.sample_id not in done_ids]
    print(f"Scoring {len(todo)}/{len(samples)} samples with teacher={args.teacher_model} (exit={args.exit_layer})...", flush=True)

    eng = load_fovea_engine(args.teacher_model, exit_layer=args.exit_layer, device=args.device, dtype=args.dtype)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (args.resume and args.out_jsonl.is_file()) else "w"
    t0 = time.perf_counter()

    with args.out_jsonl.open(mode, encoding="utf-8") as fh:
        for idx, s in enumerate(todo, 1):
            if not s.lines:
                continue
            res = eng.score_document(
                s.query,
                s.lines,
                source=s.source,
                max_tokens=args.max_tokens,
                exit_layer=args.exit_layer,
                max_hops=1,
            )
            logits = np.asarray(res.line_logits, dtype=np.float32)
            rec = {
                "sample_id": s.sample_id,
                "n_lines": len(s.lines),
                "line_logits": [round(float(v), 3) for v in logits.tolist()],
                "abstain_prob": round(float(res.abstain_prob), 4),
                "budget_risk_probs": (
                    [round(float(v), 4) for v in res.budget_risk_probs] if res.budget_risk_probs else None
                ),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 200 == 0 or idx == len(todo):
                fh.flush()
                elapsed = time.perf_counter() - t0
                rate = idx / max(elapsed, 1e-6)
                eta_m = (len(todo) - idx) / max(rate, 1e-6) / 60.0
                print(f"  [KD] {idx}/{len(todo)} ({rate:.1f} docs/s, ETA {eta_m:.1f}m)", flush=True)

    print(f"DONE! Saved KD targets -> {args.out_jsonl} in {(time.perf_counter() - t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
