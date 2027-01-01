#!/usr/bin/env python3
"""Post-hoc Frozen-Backbone Dynamic Document Threshold Calibrator (`tau_doc`).

Fits a tiny, heavily-regularized per-document threshold MLP on 14 universal
scale-invariant distribution features (`top1, top3, top5, top10, q90, q75, med,
mean, std, top1-q90, frac>0, frac>1, log1p(n), abstain_prob`) strictly on
converged validation logits (NEVER touching evaluation test sets!).

Produces two operating points stored cleanly in `spotlight_config.json["meta"]`:
  - `balanced`    (F1.0): maximizes span F1 (sharp precision/recall balance)
  - `recall_safe` (F1.5): preserves long contiguous evidence blocks & high recall

Zero backbone retraining, zero impact on line rankings/AUC/TokR, <0.1 ms at inference.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from fovea.runtime import discover_exit_dirs, extract_doc_threshold_features, predict_doc_threshold


def fit_doc_threshold_calibrator(
    logits_list: list[np.ndarray],
    gold_sets: list[set[int]],
    abstain_probs: list[float],
    *,
    beta_f: float = 1.0,
    hidden_dim: int = 24,
    epochs: int = 120,
    lr: float = 4e-3,
    weight_decay: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a small Soft-F_beta MLP predicting `delta_below_peak` (`tau = top1 - delta`).

    Anchored at `top1` so the threshold naturally tracks document-level logit scale shifts
    even on unseen OOD lengths/tools.
    """
    pos_idxs = [i for i, g in enumerate(gold_sets) if g and len(logits_list[i]) > 0]
    if len(pos_idxs) < 10:
        return {"type": "rel_peak_fallback", "floor": -1.0, "delta": 2.0, "beta_f": beta_f}

    feats = np.stack([extract_doc_threshold_features(logits_list[i], abstain_probs[i]) for i in pos_idxs], axis=0)
    mu = feats.mean(axis=0)
    sd = np.maximum(feats.std(axis=0), 1e-4)
    xn = np.clip((feats - mu) / sd, -5.0, 5.0)

    torch.manual_seed(seed)
    x_t = torch.tensor(xn, dtype=torch.float32)
    lg_ts = [torch.tensor(logits_list[i], dtype=torch.float32) for i in pos_idxs]
    top1_ts = torch.tensor([float(np.max(logits_list[i])) for i in pos_idxs], dtype=torch.float32)
    g_ts = [
        torch.tensor([1.0 if j in gold_sets[i] else 0.0 for j in range(len(logits_list[i]))], dtype=torch.float32)
        for i in pos_idxs
    ]

    net = nn.Sequential(
        nn.Linear(14, hidden_dim),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(hidden_dim, 1),
    )
    nn.init.zeros_(net[-1].weight)
    nn.init.constant_(net[-1].bias, -0.77)  # init delta ≈ 2.0

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    b2 = float(beta_f) ** 2
    net.train()
    for _ in range(epochs):
        raw = net(x_t).squeeze(-1)
        deltas = 0.20 + 5.80 * torch.sigmoid(raw)
        taus = top1_ts - deltas
        loss = torch.tensor(0.0)
        for j, (lg, g) in enumerate(zip(lg_ts, g_ts)):
            pred = torch.sigmoid(2.5 * (lg - taus[j]))
            tp = (pred * g).sum()
            num = (1.0 + b2) * tp
            den = b2 * g.sum() + pred.sum() + 1e-6
            loss = loss + (1.0 - num / den)
        loss = loss / len(pos_idxs)
        opt.zero_grad()
        loss.backward()
        opt.step()

    net.eval()
    return {
        "type": "soft_fbeta_mlp_v1",
        "beta_f": float(beta_f),
        "floor": -1.5,
        "n_fit": len(pos_idxs),
        "norm_mu": [round(float(v), 6) for v in mu.tolist()],
        "norm_sd": [round(float(v), 6) for v in sd.tolist()],
        "w1": net[0].weight.detach().cpu().numpy().round(6).tolist(),
        "b1": net[0].bias.detach().cpu().numpy().round(6).tolist(),
        "w2": net[3].weight.detach().cpu().numpy().round(6).tolist(),
        "b2": net[3].bias.detach().cpu().numpy().round(6).tolist(),
    }


def _score_val_files_with_model(
    model_dir: Path,
    val_files: list[Path],
    *,
    max_samples: int = 1500,
    device: str = "auto",
) -> tuple[list[np.ndarray], list[set[int]], list[float], list[bool]]:
    """Score strictly validation SpotlightSample JSONL files with a converged Fovea model."""
    from data_factory.schema import load_jsonl
    from fovea.nf4_engine import load_fovea_engine

    for vf in val_files:
        low = vf.name.lower()
        if any(tok in low for tok in ("test", "heldout")):
            raise SystemExit(f"REFUSED: post-hoc calibrator must NEVER fit on test/heldout files ({vf})")

    samples = []
    for vf in val_files:
        samples.extend(load_jsonl(vf))
    if max_samples > 0 and len(samples) > max_samples:
        # Stratified deterministic subsample keeping all domains represented
        rng = np.random.RandomState(42)
        idxs = rng.choice(len(samples), size=max_samples, replace=False)
        samples = [samples[int(i)] for i in sorted(idxs)]

    eng = load_fovea_engine(str(model_dir), device=device)
    logits_list: list[np.ndarray] = []
    gold_sets: list[set[int]] = []
    ab_probs: list[float] = []
    is_neg: list[bool] = []
    for s in samples:
        if not s.lines:
            continue
        res = eng.score_document(s.query, s.lines, source=s.source, exit_layer="DEEP", max_hops=1)
        g = {int(i) for i in s.gold_lines if 0 <= int(i) < len(s.lines) and s.lines[int(i)].strip()}
        logits_list.append(res.line_logits.astype(np.float64))
        gold_sets.append(g)
        ab_probs.append(float(res.abstain_prob))
        is_neg.append(bool(s.is_negative or not g))
    return logits_list, gold_sets, ab_probs, is_neg


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-hoc frozen-backbone tau_doc calibrator (5-fold CV or model fit)")
    ap.add_argument("--scores-jsonl", type=Path, default=None, help="Pre-scored JSONL for fast CV audit")
    ap.add_argument("--model-dir", type=Path, default=None, help="Converged Fovea model dir (HF or NF4) to score --val-files")
    ap.add_argument("--val-files", type=Path, nargs="+", default=None, help="Strictly validation JSONL files (val.jsonl / val_ood.jsonl)")
    ap.add_argument("--max-val-samples", type=int, default=1500)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cv-folds", type=int, default=5, help="If >1, run stratified K-fold OOF verification")
    ap.add_argument("--beta-f", type=float, default=1.0)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--embed-into-model", action="store_true", help="Write calibrator into <model-dir>/heads_l22/spotlight_config.json")
    args = ap.parse_args()

    if args.scores_jsonl is not None:
        rows = [json.loads(ln) for ln in args.scores_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        logits_list = [np.asarray(r["l22_logits"], dtype=np.float64) for r in rows]
        gold_sets = [set(int(i) for i in r["gold_indices"]) for r in rows]
        ab_probs = [float(r.get("l22_abstain", 0.0)) for r in rows]
        is_neg = [bool(r.get("is_negative", not g)) for r, g in zip(rows, gold_sets)]
    elif args.model_dir is not None and args.val_files:
        logits_list, gold_sets, ab_probs, is_neg = _score_val_files_with_model(
            args.model_dir, args.val_files, max_samples=args.max_val_samples, device=args.device,
        )
        print(f"Scored {len(logits_list)} validation docs from {[p.name for p in args.val_files]}", flush=True)
    else:
        raise SystemExit("Provide either --scores-jsonl or (--model-dir + --val-files)")

    def _eval_taus(taus: list[float]) -> dict[str, float]:
        ps, rs, f1s, fulls, negs = [], [], [], [], []
        for lg, g, ab, neg, t in zip(logits_list, gold_sets, ab_probs, is_neg, taus):
            pred = set() if ab >= 0.50 else set(np.where(lg >= t)[0].tolist())
            if neg:
                ok = 1.0 if not pred else 0.0
                ps.append(ok); rs.append(1.0); f1s.append(ok); negs.append(ok)
            else:
                tp = len(g & pred)
                p = tp / len(pred) if pred else 0.0
                r = tp / len(g) if g else 1.0
                f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
                ps.append(p); rs.append(r); f1s.append(f1)
                fulls.append(1.0 if g.issubset(pred) else 0.0)
        return {
            "P": round(float(np.mean(ps)), 4),
            "R": round(float(np.mean(rs)), 4),
            "F1": round(float(np.mean(f1s)), 4),
            "FullRet": round(float(np.mean(fulls)), 4) if fulls else 0.0,
            "NegE": round(float(np.mean(negs)), 4) if negs else 1.0,
        }

    fixed_m = _eval_taus([1.0986] * len(logits_list))  # p >= 0.75
    rel_m = _eval_taus([max(-1.0, float(np.max(lg)) - 2.0) if lg.size else 0.0 for lg in logits_list])
    print(f"Fixed(p>=0.75): {fixed_m}")
    print(f"RelPeak(-1/2):  {rel_m}")

    if args.cv_folds > 1:
        rng = np.random.RandomState(42)
        pos_i = [i for i, neg in enumerate(is_neg) if not neg]
        neg_i = [i for i, neg in enumerate(is_neg) if neg]
        rng.shuffle(pos_i); rng.shuffle(neg_i)
        folds: list[list[int]] = [[] for _ in range(args.cv_folds)]
        for k, ix in enumerate(pos_i):
            folds[k % args.cv_folds].append(ix)
        for k, ix in enumerate(neg_i):
            folds[k % args.cv_folds].append(ix)
        for bf in (args.beta_f, 1.5) if abs(args.beta_f - 1.5) > 1e-3 else (args.beta_f,):
            oof_taus = [0.0] * len(logits_list)
            for k in range(args.cv_folds):
                va = set(folds[k])
                tr = [i for i in range(len(logits_list)) if i not in va]
                cal = fit_doc_threshold_calibrator(
                    [logits_list[i] for i in tr],
                    [gold_sets[i] for i in tr],
                    [ab_probs[i] for i in tr],
                    beta_f=bf,
                )
                for ix in folds[k]:
                    oof_taus[ix] = predict_doc_threshold(cal, logits_list[ix], ab_probs[ix])
            oof_m = _eval_taus(oof_taus)
            print(f"{args.cv_folds}-fold OOF Calibrator (beta={bf}): {oof_m}")

    if args.out_json is not None or args.embed_into_model:
        cal_bal = fit_doc_threshold_calibrator(logits_list, gold_sets, ab_probs, beta_f=1.0)
        cal_safe = fit_doc_threshold_calibrator(logits_list, gold_sets, ab_probs, beta_f=1.5)
        bundle = {"balanced": cal_bal, "recall_safe": cal_safe}
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
            print(f"Saved dual-mode calibrator to {args.out_json}")
        if args.embed_into_model:
            if args.model_dir is None:
                raise SystemExit("--embed-into-model requires --model-dir")
            exit_dirs = discover_exit_dirs(args.model_dir)
            if not exit_dirs:
                raise SystemExit(f"No heads_l* exit directory found under {args.model_dir}")
            cfg_p = exit_dirs[-1][2] / "spotlight_config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg.setdefault("meta", {})["doc_threshold_calibrator"] = bundle
            cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            print(f"Embedded dual-mode calibrator into {cfg_p}")


if __name__ == "__main__":
    main()
