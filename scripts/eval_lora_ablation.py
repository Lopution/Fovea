#!/usr/bin/env python3
"""Fast BF16 LoRA checkpoint evaluator on Squeez-618 + strict zero-shot v4 OOD.

Reports BOTH naive single-threshold `p>=T` AND 0-ms Hysteresis Contiguous-Span Decoding,
and automatically verifies pure-hidden fallback (`a_line=None`) when `--qk-probe` is active.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from data_factory.schema import load_jsonl
from fovea.metrics import abstain_auroc, recall_at_frac, roc_auc_score
from fovea.prompt import build_sandwich_windows, expand_long_lines
from fovea.runtime import decode_hysteresis_spans, decode_viterbi_spans, load_heads_checkpoint
from scripts.eval_squeez_618 import eval_fixed_budget_curves, eval_predictions, extract_gold_indices_and_lines
from scripts.train_lora import FoveaDualExitModel, load_nanbeige_as_native_llama


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@torch.inference_mode()
def score_doc_bf16(
    model: FoveaDualExitModel,
    tokenizer: Any,
    query: str,
    lines: list[str],
    source: str,
    device: torch.device,
    max_tokens: int = 8192,
) -> tuple[np.ndarray, float, np.ndarray, float, float | None]:
    work_lines, line_map = expand_long_lines(lines, max_line_chars=1200)
    wins = build_sandwich_windows(query, work_lines, tokenizer, source=source, max_tokens=max_tokens, max_line_chars=1200)
    nw = len(work_lines)
    lg16 = np.full(nw, -1e9, dtype=np.float32)
    lg22 = np.full(nw, -1e9, dtype=np.float32)
    abs16, abs22 = [], []
    best_peak22 = -1e9
    tau22: float | None = None
    for w in wins:
        ids = torch.tensor([w.input_ids], dtype=torch.long, device=device)
        o16, o22 = model.forward_window(
            ids, w.line_end_pos, w.dec_pos,
            line_rel_toks=w.line_rel_toks, doc_start=w.doc_start,
            line_struct_feats=getattr(w, "line_struct_feats", None),
        )
        w16 = o16.line_logits.cpu().numpy()
        w22 = o22.line_logits.cpu().numpy()
        lg16[w.line_start : w.line_end] = np.maximum(lg16[w.line_start : w.line_end], w16)
        lg22[w.line_start : w.line_end] = np.maximum(lg22[w.line_start : w.line_end], w22)
        if o22.doc_threshold is not None and w22.size > 0:
            wp = float(np.max(w22))
            if wp > best_peak22:
                best_peak22 = wp
                tau22 = float(o22.doc_threshold.item())
        abs16.append(float(o16.abstain_prob.item()))
        abs22.append(float(o22.abstain_prob.item()))
    if line_map is not None:
        lm = np.asarray(line_map, dtype=np.int64)
        o16_f = np.full(len(lines), -1e9, dtype=np.float32)
        o22_f = np.full(len(lines), -1e9, dtype=np.float32)
        np.maximum.at(o16_f, lm, lg16)
        np.maximum.at(o22_f, lm, lg22)
        lg16, lg22 = o16_f, o22_f
    return lg16, (min(abs16) if abs16 else 1.0), lg22, (min(abs22) if abs22 else 1.0), tau22


def _eval_v4_ood(model: FoveaDualExitModel, tokenizer: Any, ood_rows: list, device: torch.device) -> dict[str, float]:
    aucs22, aucs16, r15_22, r25_22, negs, abs22 = [], [], [], [], [], []
    for s in ood_rows:
        lg16, _, lg22, ab22, _ = score_doc_bf16(model, tokenizer, s.query, s.lines, s.source, device)
        negs.append(s.is_negative)
        abs22.append(ab22)
        if not s.is_negative and s.gold_lines:
            gold = set(s.gold_lines)
            y = np.array([1 if i in gold else 0 for i in range(len(s.lines))], dtype=np.int32)
            aucs22.append(roc_auc_score(y, lg22))
            aucs16.append(roc_auc_score(y, lg16))
            r15_22.append(recall_at_frac(lg22, gold, 0.15))
            r25_22.append(recall_at_frac(lg22, gold, 0.25))
    return {
        "l22_auc": round(float(np.mean(aucs22)), 4) if aucs22 else 0.0,
        "l16_auc": round(float(np.mean(aucs16)), 4) if aucs16 else 0.0,
        "l22_r15": round(float(np.mean(r15_22)), 4) if r15_22 else 0.0,
        "l22_r25": round(float(np.mean(r25_22)), 4) if r25_22 else 0.0,
        "abs_auroc": round(float(abstain_auroc(negs, abs22)), 4),
    }


def _eval_pred_set(sq_rows: list[dict], preds: list[list[str]], name: str) -> dict[str, Any]:
    long_r, long_f1 = [], []
    for r, p_lines in zip(sq_rows, preds):
        _, ref = extract_gold_indices_and_lines(r["tool_output"], r.get("gold_spans") or [])
        if len(ref) >= 30:
            pset = {x.strip() for x in p_lines if x.strip()}
            rset = set(ref)
            tp = len(pset & rset)
            rec = tp / len(rset)
            prec = tp / len(pset) if pset else 0.0
            long_r.append(rec)
            long_f1.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    m = eval_predictions(sq_rows, preds, name=name)
    m["long_ge30_r"] = round(statistics.mean(long_r), 4) if long_r else 0.0
    m["long_ge30_f1"] = round(statistics.mean(long_f1), 4) if long_f1 else 0.0
    return {k: v for k, v in m.items() if k != "by_tool"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Nanbeige/Nanbeige4.3-3B")
    ap.add_argument("--lora-dir", type=pathlib.Path, required=True)
    ap.add_argument("--squeez-test", type=pathlib.Path, default=pathlib.Path("/content/data/squeez/canonical_test.jsonl"))
    ap.add_argument("--val-ood", type=pathlib.Path, default=pathlib.Path("/content/fovea/data/v5_hf/val_ood.jsonl"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--tag", default="ablation")
    args = ap.parse_args()

    from peft import PeftModel

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    backbone = load_nanbeige_as_native_llama(args.base_model, qlora=False, attn_implementation="sdpa").to(device)
    backbone = PeftModel.from_pretrained(backbone, args.lora_dir / "lora_adapter").merge_and_unload().eval()
    h16 = load_heads_checkpoint(args.lora_dir / "heads_l16", device=device).eval()
    h22 = load_heads_checkpoint(args.lora_dir / "heads_l22", device=device).eval()
    model = FoveaDualExitModel(backbone, h16, h22, rms_norm_eps=float(getattr(backbone.config, "rms_norm_eps", 1e-5))).eval()

    # 1. Zero-shot v4 OOD evaluation (strictly non-Squeez, non-utility domains for apples-to-apples vs A0-A3!)
    all_ood = load_jsonl(args.val_ood)
    ood_rows = [
        s for s in all_ood
        if not s.domain.startswith("squeez_") and not s.domain.startswith("utility_")
    ]
    ood_m = _eval_v4_ood(model, tokenizer, ood_rows, device)

    # 1b. Unseen Coding-Agent Utility OOD (strict RepoOOD + optional TaskOOD when present)
    util_ood_rows = [s for s in all_ood if s.domain.startswith("utility_")]
    util_ood_m = _eval_v4_ood(model, tokenizer, util_ood_rows, device) if util_ood_rows else None
    repo_ood_p = args.val_ood.parent / "val_utility_repo_ood.jsonl"
    task_ood_p = args.val_ood.parent / "val_utility_task_ood.jsonl"
    repo_ood_m = _eval_v4_ood(model, tokenizer, load_jsonl(repo_ood_p), device) if repo_ood_p.is_file() else None
    task_ood_m = _eval_v4_ood(model, tokenizer, load_jsonl(task_ood_p), device) if task_ood_p.is_file() else None

    # Optional dual-mode fallback audit when Q_probe @ K^T is enabled
    ood_hidden_only: dict[str, float] | None = None
    if model._qk_capture is not None:
        saved_cap = model._qk_capture
        model._qk_capture = None
        ood_hidden_only = _eval_v4_ood(model, tokenizer, ood_rows[:200], device)
        model._qk_capture = saved_cap

    # 2. Squeez 618 held-out evaluation
    sq_rows = [json.loads(l) for l in args.squeez_test.read_text(encoding="utf-8").splitlines() if l.strip()]
    l22_all, l16_all, a22_all, tau22_all, tok_lens, is_negs = [], [], [], [], [], []
    for r in sq_rows:
        lines = r["tool_output"].split("\n")
        tok_lens.append([max(1, len(ln) // 4) for ln in lines])
        src = f"{r.get('tool_type', 'tool')} {r.get('command', '')}".strip()[:120]
        lg16, _, lg22, ab22, tau22 = score_doc_bf16(model, tokenizer, str(r.get("query") or ""), lines, src, device)
        l16_all.append(lg16)
        l22_all.append(lg22)
        a22_all.append(ab22)
        tau22_all.append(tau22)
        _, ref = extract_gold_indices_and_lines(r["tool_output"], r.get("gold_spans") or [])
        is_negs.append(len(ref) == 0)

    b22 = eval_fixed_budget_curves(sq_rows, l22_all, tok_lens, name="L22")
    b16 = eval_fixed_budget_curves(sq_rows, l16_all, tok_lens, name="L16")
    sq_abs_auc = abstain_auroc(is_negs, a22_all)

    # Sweep single-threshold AND hysteresis contiguous-span decoding
    sweep = []
    for th in (0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90):
        preds = [
            [] if ab >= 0.50 else [lines[i] for i in range(len(lines)) if _sigmoid(lg)[i] >= th]
            for r, lg, ab in zip(sq_rows, l22_all, a22_all)
            for lines in (r["tool_output"].split("\n"),)
        ]
        sweep.append(_eval_pred_set(sq_rows, preds, f"p>={th:.2f}"))

    hyst_sweep = []
    for t_hi, t_lo, gap in ((0.65, 0.35, 2), (0.75, 0.50, 2), (0.80, 0.55, 2), (0.85, 0.60, 1)):
        preds = [
            [] if ab >= 0.50 else [lines[i] for i in decode_hysteresis_spans(_sigmoid(lg), t_high=t_hi, t_low=t_lo, max_gap=gap)]
            for r, lg, ab in zip(sq_rows, l22_all, a22_all)
            for lines in (r["tool_output"].split("\n"),)
        ]
        hyst_sweep.append(_eval_pred_set(sq_rows, preds, f"Hyst({t_hi:.2f}/{t_lo:.2f}/g{gap})"))

    # Structure-Aware 2-state Viterbi global MAP span decoder + L22/L16 Matryoshka depth ensemble
    viterbi_sweep = []
    for tau, lam in ((0.0, 0.9), (0.3, 1.3), (0.8, 1.0), (1.2, 1.0), (1.6, 1.0), (1.2, 1.5)):
        preds = [
            [] if ab >= 0.50 else [lines[i] for i in decode_viterbi_spans(lg, tau=tau, switch_penalty=lam, lines=lines, struct_aware=True)]
            for r, lg, ab in zip(sq_rows, l22_all, a22_all)
            for lines in (r["tool_output"].split("\n"),)
        ]
        viterbi_sweep.append(_eval_pred_set(sq_rows, preds, f"StructVit(t={tau:+.1f}/l={lam:.1f})"))
    ens_all = [0.65 * l2 + 0.35 * l1 for l1, l2 in zip(l16_all, l22_all)]
    ens_preds = [
        [] if ab >= 0.50 else [lines[i] for i in decode_viterbi_spans(lg, tau=1.2, switch_penalty=1.0, lines=lines, struct_aware=True)]
        for r, lg, ab in zip(sq_rows, ens_all, a22_all)
        for lines in (r["tool_output"].split("\n"),)
    ]
    viterbi_sweep.append(_eval_pred_set(sq_rows, ens_preds, "Ens65/35+StructVit(t=+1.2/l=1.0)"))

    best_single = max(sweep, key=lambda x: x["span_f1"])
    best_hyst = max(hyst_sweep + viterbi_sweep, key=lambda x: x["span_f1"])

    # Zero-train Relative-to-Peak (RelPeak) & Learned Per-Doc Dynamic Threshold (tau_doc) evaluation
    dynamic_sweep = []
    for fl, dlt in ((-1.0, 2.0), (-0.5, 2.5), (0.0, 2.0)):
        preds = [
            [] if ab >= 0.50 else [lines[i] for i in range(len(lines)) if lg[i] >= max(fl, float(np.max(lg)) - dlt)]
            for r, lg, ab in zip(sq_rows, l22_all, a22_all)
            for lines in (r["tool_output"].split("\n"),)
        ]
        dynamic_sweep.append(_eval_pred_set(sq_rows, preds, f"RelPeak(f={fl:+.1f}/d={dlt:.1f})"))
    if all(t is not None for t in tau22_all):
        for off in (-0.3, 0.0, 0.3):
            preds = [
                [] if ab >= 0.50 else [lines[i] for i in range(len(lines)) if lg[i] >= (float(t) + off)]
                for r, lg, ab, t in zip(sq_rows, l22_all, a22_all, tau22_all)
                for lines in (r["tool_output"].split("\n"),)
            ]
            lbl = "LearnedTau" if off == 0.0 else f"LearnedTau({off:+.1f})"
            dynamic_sweep.append(_eval_pred_set(sq_rows, preds, lbl))
    best_dynamic = max(dynamic_sweep, key=lambda x: x["span_f1"])

    report = {
        "tag": args.tag,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "aux_layers_l22": list(h22.cfg.aux_layers),
        "attn_layers_l22": list(h22.cfg.attn_layers),
        "use_doc_threshold": bool(h22.cfg.use_doc_threshold),
        "bidir_from_layer": int(getattr(h22.cfg, "bidir_from_layer", 0) or 0),
        "struct_feat_dim": int(getattr(h22.cfg, "struct_feat_dim", 0) or 0),
        "v4_ood_n": len(ood_rows),
        "v4_ood_l22_auc": ood_m["l22_auc"],
        "v4_ood_l16_auc": ood_m["l16_auc"],
        "v4_ood_l22_r15": ood_m["l22_r15"],
        "v4_ood_l22_r25": ood_m["l22_r25"],
        "v4_ood_abs_auroc": ood_m["abs_auroc"],
        "v4_ood_hidden_only_fallback": ood_hidden_only,
        "utility_ood_n": len(util_ood_rows),
        "utility_ood": util_ood_m,
        "utility_repo_ood": repo_ood_m,
        "utility_task_ood": task_ood_m,
        "squeez_l22_auc": b22["roc_auc"],
        "squeez_l16_auc": b16["roc_auc"],
        "squeez_l22_tok_rec": b22["token_budget_recall"],
        "squeez_l22_full_ret": b22["token_budget_full_retention"],
        "squeez_abs_auroc": round(float(sq_abs_auc), 4),
        "squeez_best": best_single,
        "squeez_best_hysteresis": best_hyst,
        "squeez_best_dynamic": best_dynamic,
        "squeez_sweep": sweep,
        "squeez_hyst_sweep": hyst_sweep,
        "squeez_viterbi_sweep": viterbi_sweep,
        "squeez_dynamic_sweep": dynamic_sweep,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    repo_str = f" | RepoOOD={repo_ood_m['l22_auc']:.4f}" if repo_ood_m else ""
    print(
        f"\n[ABLATION {args.tag}] ({report['elapsed_s']}s) "
        f"| v4_OOD L22 AUC={report['v4_ood_l22_auc']:.4f} R15={report['v4_ood_l22_r15']*100:.1f}% Abs={report['v4_ood_abs_auroc']:.4f}{repo_str} "
        f"| Squeez618 AUC={report['squeez_l22_auc']:.4f} TokR10/20={b22['token_budget_recall']['10%']:.3f}/{b22['token_budget_recall']['20%']:.3f} "
        f"| Single({best_single['name']}): P={best_single['span_p']:.4f} R={best_single['span_r']:.4f} F1={best_single['span_f1']:.4f} "
        f"| Dyn({best_dynamic['name']}): P={best_dynamic['span_p']:.4f} R={best_dynamic['span_r']:.4f} F1={best_dynamic['span_f1']:.4f} Ex={best_dynamic['exact']:.4f} "
        f"NegE={best_dynamic['neg_empty_recall']:.4f} Lng30R={best_dynamic['long_ge30_r']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
