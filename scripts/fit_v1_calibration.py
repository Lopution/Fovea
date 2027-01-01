#!/usr/bin/env python3
"""Post-training frozen `val_calib` calibration for `fovea_bundle_v1` models.

Strictly runs ONCE after training & model selection finish (NEVER on `train` or `val_select`):
  1. Fits class-balanced per-window `exists_temp` (`T >= 1.0`) on raw window `exists_logit`s.
  2. Extracts 19-d scalar telemetry + asymmetric regret targets `[reg_NO_MATCH, reg_SAFE_FOLD]`
     anchored at lossless `FOCUS_MAP = 0.0` across realistic budgets (`keep_frac in (0.15, 0.25, 0.35)`).
  3. Fits pure-FP32 pessimistic Expectile router (`tau = 0.88`) and writes `fovea_policy.safetensors`,
     updates `fovea_manifest.json`, and regenerates `SHA256SUMS`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.schema import FoveaSample, load_jsonl
from fovea.bundle import MANIFEST_FILENAME, read_manifest_v1, write_bundle_sha256sums
from fovea.nf4_engine import load_fovea_engine
from fovea.prompt import build_sandwich_windows, expand_long_lines
from fovea.v1 import (
    ExpectileSafetyPolicy,
    FoveaV1Output,
    bounded_xwin_penalty_np,
    extract_policy_telemetry,
    extract_universal_layout_feats,
    fit_exists_platt,
    fit_exists_temperature,
    fit_expectile_policy,
)


def _sample_flags(s: FoveaSample) -> tuple[bool, bool, bool, bool]:
    """Return `(is_true_neg, is_uncompressible, is_conflict, has_line_labels)`."""
    meta = s.meta or {}
    cog = meta.get("cognitive") or {}
    ic = cog.get("is_closed")
    cf = cog.get("conflict_or_override")
    has_ll = bool(meta.get("has_line_labels", True))
    g = {int(k) for k in s.gold_lines if 0 <= int(k) < len(s.lines) and s.lines[int(k)].strip()}
    is_uncomp = (not s.is_negative) and (ic is not None) and (float(ic) < 0.5)
    is_conf = (not s.is_negative) and (cf is not None) and (float(cf) >= 0.5)
    is_doc_only = (not s.is_negative) and (not has_ll)
    is_neg = bool(s.is_negative or ((not is_uncomp) and (not is_doc_only) and not g))
    return is_neg, is_uncomp, is_conf, has_ll


def _line_recall_at_keep_frac(scores: np.ndarray, gold: set[int], n: int, keep_frac: float, context_pad: int = 2) -> float:
    if not gold:
        return 1.0
    k = max(1, int(round(n * keep_frac)))
    top = np.argsort(-scores)[:k].tolist()
    kept = {j for i in top for j in range(max(0, i - context_pad), min(n, i + context_pad + 1))}
    return float(len(gold & kept)) / float(len(gold))


def calibrate_v1_bundle(
    bundle_dir: Path,
    val_calib_path: Path,
    *,
    device: str = "auto",
    dtype: str = "auto",
    max_tokens: int | None = None,
    tau: float = 0.82,
    budgets: tuple[float, ...] = (0.15, 0.25, 0.35, 0.50, 0.65),
    steps: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    samples = load_jsonl(val_calib_path)
    if not samples:
        raise ValueError(f"Empty calibration file: {val_calib_path}")

    eng = load_fovea_engine(bundle_dir, device=device, dtype=dtype)
    if not getattr(eng, "_is_v1_bundle", False):
        raise ValueError(f"Not a fovea_bundle_v1 directory: {bundle_dir}")
    eff_max_tokens = (
        int(max_tokens)
        if (max_tokens is not None and int(max_tokens) > 0)
        else int(getattr(eng, "max_native_tokens", 8192))
    )

    # Reset exists_temp=1.0, exists_bias=0.0 during Pass 1 so we observe unscaled raw exists logits
    head = eng.heads
    head.cfg.exists_temp = 1.0
    head.cfg.exists_bias = 0.0
    arch_ver = int(getattr(head.cfg, "arch_version", 1))
    include_bm25 = bool(getattr(head.cfg, "struct_dim", 5) >= 7)

    raw_win_logits: list[float] = []
    raw_win_pos: list[bool] = []
    doc_records: list[dict[str, Any]] = []

    with torch.inference_mode():
        for s in samples:
            if not s.lines:
                continue
            is_neg, is_uncomp, is_conf, has_ll = _sample_flags(s)
            work_lines, line_map = expand_long_lines(s.lines, max_line_chars=1200, max_chunks_per_line=16)
            orig_gold = {int(k) for k in s.gold_lines if 0 <= int(k) < len(s.lines) and s.lines[int(k)].strip()}
            exp_gold = (
                orig_gold if line_map is None else {vi for vi, oi in enumerate(line_map) if oi in orig_gold}
            )
            hist = str((s.meta or {}).get("history") or "")
            wins = build_sandwich_windows(s.query, work_lines, eng.tokenizer, source=s.source, history=hist, max_tokens=eff_max_tokens)
            if not wins:
                continue
            all_lf = extract_universal_layout_feats(work_lines, query=s.query, include_bm25=include_bm25)

            win_outs: list[tuple[int, Any, np.ndarray, float, dict[str, float]]] = []
            for wi, w in enumerate(wins):
                ho = eng._forward_window(w, layout5=all_lf[w.line_start : w.line_end])
                if not isinstance(ho, FoveaV1Output):
                    raise RuntimeError("Expected FoveaV1Output from v1 bundle engine")
                u_np = ho.line_logits.detach().cpu().numpy()
                ex_raw = float(ho.exists_logit.item())
                cog = ho.cognitive_probs_dict()
                win_outs.append((wi, w, u_np, ex_raw, cog))

                raw_win_logits.append(ex_raw)
                if is_neg:
                    raw_win_pos.append(False)
                elif is_uncomp or (not has_ll):
                    raw_win_pos.append(True)
                else:
                    raw_win_pos.append(any(w.line_start <= g < w.line_end for g in exp_gold))

            doc_records.append(
                {
                    "sample": s,
                    "work_n": len(work_lines),
                    "line_map": line_map,
                    "orig_gold": orig_gold,
                    "is_neg": is_neg,
                    "is_uncomp": is_uncomp,
                    "is_conf": is_conf,
                    "has_ll": has_ll,
                    "wins": wins,
                    "win_outs": win_outs,
                }
            )

    # 1. Fit class-balanced per-window exists calibration (2-param Platt for v2+, 1-param T for v1)
    if arch_ver >= 2:
        ex_temp, ex_bias = fit_exists_platt(raw_win_logits, raw_win_pos)
    else:
        ex_temp, ex_bias = fit_exists_temperature(raw_win_logits, raw_win_pos), 0.0
    head.cfg.exists_temp = ex_temp
    head.cfg.exists_bias = ex_bias

    # 2. Reconstruct calibrated document-level scores & 19-d telemetry with calibrated exists params
    tels: list[np.ndarray] = []
    tgts: list[list[float]] = []
    eval_rows: list[tuple[np.ndarray, dict[str, float], bool, bool, bool, bool, float]] = []

    for rec in doc_records:
        s: FoveaSample = rec["sample"]
        wins = rec["wins"]
        win_outs = rec["win_outs"]
        n_wins = len(wins)
        n_work = rec["work_n"]
        pass_logits = np.full(n_work, -1e9, dtype=np.float32)
        fb_logits = np.full(n_work, -1e9, dtype=np.float32)
        interior = np.zeros(n_work, dtype=np.bool_)

        cal_items: list[tuple[int, Any, np.ndarray, float, dict[str, float]]] = []
        for wi, w, u_np, ex_raw, cog_raw in win_outs:
            ex_cal = (ex_raw + ex_bias) / ex_temp
            ex_p = 1.0 / (1.0 + math.exp(-max(min(ex_cal, 30.0), -30.0)))
            cog_cal = {
                "exists": ex_p,
                "is_closed": cog_raw["is_closed"],
                "conflict_or_override": cog_raw["conflict_or_override"],
            }
            cal_items.append((wi, w, u_np, ex_cal, cog_cal))

        e_max_cal = max(it[3] for it in cal_items)
        sp_max = bounded_xwin_penalty_np(e_max_cal) if arch_ver >= 2 else float(np.logaddexp(0.0, -e_max_cal))
        for wi, w, u_np, ex_cal, _cog_cal in cal_items:
            pen_w = bounded_xwin_penalty_np(ex_cal) if arch_ver >= 2 else float(np.logaddexp(0.0, -ex_cal))
            delta_w = max(0.0, pen_w - sp_max) if n_wins > 1 else 0.0
            w_lg = u_np if n_wins == 1 else (u_np - delta_w).astype(np.float32)
            ov_l = max(0, wins[wi - 1].line_end - w.line_start) if wi > 0 else 0
            ov_r = max(0, w.line_end - wins[wi + 1].line_start) if (wi + 1 < n_wins) else 0
            tl, tr = ov_l // 2, ov_r // 2
            if tl + tr >= len(w_lg):
                tl, tr = 0, 0
            lo_i, hi_i = w.line_start + tl, w.line_end - tr
            pass_logits[lo_i:hi_i] = np.maximum(pass_logits[lo_i:hi_i], w_lg[tl : len(w_lg) - tr])
            interior[lo_i:hi_i] = True
            fb_logits[w.line_start : w.line_end] = np.maximum(fb_logits[w.line_start : w.line_end], w_lg)

        miss = ~interior
        if np.any(miss):
            pass_logits[miss] = fb_logits[miss]

        if rec["line_map"] is not None:
            scores = np.full(len(s.lines), -1e9, dtype=np.float32)
            np.maximum.at(scores, np.asarray(rec["line_map"], dtype=np.int64), pass_logits)
        else:
            scores = pass_logits

        win_peaks = [float(np.max(it[2])) if it[2].size > 0 else -10.0 for it in cal_items]
        win_peak_gap = (sorted(win_peaks, reverse=True)[0] - sorted(win_peaks, reverse=True)[1]) if len(win_peaks) >= 2 else 0.0
        best_idx = max(range(len(cal_items)), key=lambda ii: cal_items[ii][3])
        pos_cogs = [it[4] for it in cal_items if it[4]["exists"] >= 0.50] or [cal_items[best_idx][4]]
        doc_cog = {
            "exists": max(it[4]["exists"] for it in cal_items),
            "is_closed": min(c["is_closed"] for c in pos_cogs),
            "conflict_or_override": max(c["conflict_or_override"] for c in pos_cogs),
        }

        doc_chars = sum(len(ln) + 1 for ln in s.lines)
        for kf in budgets:
            tel = extract_policy_telemetry(
                scores,
                doc_cog,
                n_lines=len(s.lines),
                doc_chars=doc_chars,
                budget_chars=max(1, int(doc_chars * kf)),
                n_windows=n_wins,
                win_peak_gap=win_peak_gap,
            )
            if rec["is_neg"]:
                reg_nm, reg_sf = -0.45, 0.50
                rec_val = 1.0
            elif rec["is_uncomp"] or rec["is_conf"] or (not rec["has_ll"]):
                reg_nm, reg_sf = 2.0, 1.5
                rec_val = 0.0
            else:
                rec_val = _line_recall_at_keep_frac(scores, rec["orig_gold"], len(s.lines), kf)
                reg_nm = 2.0
                if arch_ver >= 2:
                    reg_sf = (-(1.0 - kf) * 0.8) if rec_val >= 0.90 else (1.5 * (1.0 - rec_val))
                else:
                    reg_sf = (-(1.0 - kf) * 0.5) if rec_val >= 0.90 else (2.5 * (1.0 - rec_val))
            tels.append(tel)
            tgts.append([reg_nm, reg_sf])
            if abs(kf - 0.25) < 1e-6:
                eval_rows.append((tel, doc_cog, rec["is_neg"], rec["is_uncomp"], rec["is_conf"], rec["has_ll"], rec_val))

    policy: ExpectileSafetyPolicy = fit_expectile_policy(
        np.stack(tels, axis=0),
        np.asarray(tgts, dtype=np.float32),
        tau=tau,
        steps=steps,
        seed=seed,
    )

    # 3. Persist policy + updated manifest + refreshed SHA256SUMS
    policy_path = bundle_dir / "fovea_policy.safetensors"
    policy.save(policy_path)
    manifest = read_manifest_v1(bundle_dir)
    manifest.setdefault("head_config", {})["exists_temp"] = ex_temp
    manifest.setdefault("head_config", {})["exists_bias"] = ex_bias
    cal = manifest.setdefault("calibration", {})
    cal["exists_temp"] = ex_temp
    cal["exists_bias"] = ex_bias
    cal["expectile_tau"] = float(tau)
    cal["val_calib_n"] = len(doc_records)
    cal["val_calib_windows"] = len(raw_win_logits)
    manifest["policy_file"] = "fovea_policy.safetensors"
    (bundle_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_bundle_sha256sums(bundle_dir)

    # 4. Summary verification on val_calib @ keep_frac=0.25
    sf_pos, sf_recs, nm_tp, nm_fp, nm_neg_tot, unsafe_sf, unsafe_tot = 0, [], 0, 0, 0, 0, 0
    loc_pos_tot = 0
    for tel, cog, is_neg, is_uncomp, is_conf, has_ll, rec_val in eval_rows:
        mode, _ = policy.route(tel, cog)
        if is_neg:
            nm_neg_tot += 1
            if mode == "NO_MATCH":
                nm_tp += 1
        elif is_uncomp or is_conf or (not has_ll):
            unsafe_tot += 1
            if mode == "SAFE_FOLD":
                unsafe_sf += 1
            if mode == "NO_MATCH":
                nm_fp += 1
        else:
            loc_pos_tot += 1
            if mode == "SAFE_FOLD":
                sf_pos += 1
                sf_recs.append(rec_val)
            elif mode == "NO_MATCH":
                nm_fp += 1

    report = {
        "bundle_dir": str(bundle_dir),
        "val_calib_docs": len(doc_records),
        "val_calib_windows": len(raw_win_logits),
        "exists_temp": ex_temp,
        "exists_bias": ex_bias,
        "expectile_tau": tau,
        "at_keep_frac_25": {
            "safe_fold_rate_on_loc_pos": round(sf_pos / max(loc_pos_tot, 1), 4),
            "safe_fold_cond_recall": round(float(np.mean(sf_recs)), 4) if sf_recs else 1.0,
            "unclosed_or_conflict_safe_fold_leak": round(unsafe_sf / max(unsafe_tot, 1), 4) if unsafe_tot else 0.0,
            "no_match_recall_on_neg": round(nm_tp / max(nm_neg_tot, 1), 4) if nm_neg_tot else 0.0,
            "no_match_false_positives": nm_fp,
        },
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit frozen val_calib exists_temp + ExpectileSafetyPolicy into a fovea_bundle_v1")
    ap.add_argument("--bundle-dir", type=Path, required=True)
    ap.add_argument("--val-calib", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-tokens", type=int, default=0, help="0 = inherit bundle max_native_tokens")
    ap.add_argument("--tau", type=float, default=0.82)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rep = calibrate_v1_bundle(
        args.bundle_dir,
        args.val_calib,
        device=args.device,
        dtype=args.dtype,
        max_tokens=(args.max_tokens if args.max_tokens > 0 else None),
        tau=args.tau,
        steps=args.steps,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
