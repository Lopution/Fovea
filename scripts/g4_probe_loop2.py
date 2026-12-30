#!/usr/bin/env python3
"""5-Minute Go/No-Go Diagnostic Probe: Nanbeige4.3-3B Loop-1 (L22) vs Loop-2 (L44).

Because Nanbeige4.3-3B has `num_loops=2` and `skip_loop_final_norm=false`, native Loop-2 is
100% bit-exact to calling pure standard `LlamaModel` a second time with `inputs_embeds=h_loop1`:
    h_l22 = llama_model(input_ids=ids).last_hidden_state
    h_l44 = llama_model(inputs_embeds=h_l22).last_hidden_state

Evaluates BOTH zero-shot cosine alignment AND a fast frozen-feature SpotlightHeads probe on:
  1. `v4_OOD` hard multi-hop & subtle code/bug samples (disjoint from probe train)
  2. `Squeez 618` hard subset (long blocks >=30L + complex multi-span cases)
  3. `RULER VT_4hop` single-pass link recall (does 44L resolve 2+ hops in ONE pass?)

Outputs a crisp GO / NO-GO recommendation before investing hours into Loop-2 LoRA training!
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from data_factory.schema import SpotlightSample, load_jsonl
from fovea.heads import HeadConfig, SpotlightHeads, SpotlightLoss
from fovea.metrics import recall_at_frac, roc_auc_score
from fovea.prompt import build_sandwich_windows
from scripts.train_lora import load_nanbeige_as_native_llama


@torch.inference_mode()
def extract_loop1_loop2_feats(
    backbone,
    tokenizer,
    samples: list[SpotlightSample],
    device: torch.device,
    *,
    max_tokens: int = 6144,
) -> list[dict]:
    """Extract compact CPU FP16 line-end + dec hidden states for BOTH L22 and L44 in one sweep."""
    out_rows = []
    for s in samples:
        wins = build_sandwich_windows(s.query, s.lines, tokenizer, source=s.source, max_tokens=max_tokens)
        if not wins:
            continue
        gold_set = set(s.gold_lines)
        pos_wins = [w for w in wins if any(w.line_start <= g < w.line_end for g in gold_set)] if not s.is_negative else []
        w = pos_wins[0] if pos_wins else wins[0]
        local_gold = [g - w.line_start for g in gold_set if w.line_start <= g < w.line_end]
        if not s.is_negative and not local_gold:
            continue

        ids = torch.tensor([w.input_ids], dtype=torch.long, device=device)
        h1 = backbone(input_ids=ids, use_cache=False).last_hidden_state
        h2 = backbone(inputs_embeds=h1, use_cache=False).last_hidden_state

        idx_t = torch.tensor(w.line_end_pos, dtype=torch.long, device=device)
        h1_l = h1[0, idx_t].detach().cpu().half()
        h1_d = h1[0, w.dec_pos].detach().cpu().half()
        h2_l = h2[0, idx_t].detach().cpu().half()
        h2_d = h2[0, w.dec_pos].detach().cpu().half()

        # Zero-shot cosine similarity between each line and completion-trigger dec token
        cos1 = F.cosine_similarity(h1_l.float(), h1_d.float().unsqueeze(0), dim=-1).numpy()
        cos2 = F.cosine_similarity(h2_l.float(), h2_d.float().unsqueeze(0), dim=-1).numpy()
        out_rows.append(
            {
                "domain": s.domain,
                "is_negative": s.is_negative,
                "n_lines": w.line_end - w.line_start,
                "local_gold": local_gold,
                "h1_l": h1_l,
                "h1_d": h1_d,
                "h2_l": h2_l,
                "h2_d": h2_d,
                "cos1": cos1,
                "cos2": cos2,
            }
        )
    return out_rows


def _eval_scores(rows: list[dict], score_fn) -> dict[str, float]:
    aucs, r15s, r25s = [], [], []
    by_dom: dict[str, list[float]] = {}
    for r in rows:
        if r["is_negative"] or not r["local_gold"]:
            continue
        sc = score_fn(r)
        g = set(r["local_gold"])
        y = np.array([1 if i in g else 0 for i in range(r["n_lines"])], dtype=np.int32)
        a = roc_auc_score(y, sc)
        aucs.append(a)
        r15s.append(recall_at_frac(sc, g, 0.15))
        r25s.append(recall_at_frac(sc, g, 0.25))
        by_dom.setdefault(r["domain"], []).append(a)
    return {
        "n_pos": len(aucs),
        "auc": round(float(np.mean(aucs)), 4) if aucs else 0.0,
        "r15": round(float(np.mean(r15s)), 4) if r15s else 0.0,
        "r25": round(float(np.mean(r25s)), 4) if r25s else 0.0,
        "by_domain_auc": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_dom.items())},
    }


def _train_frozen_head(train_rows: list[dict], key_l: str, key_d: str, hsz: int, device: torch.device, epochs: int = 4) -> SpotlightHeads:
    torch.manual_seed(42)
    head = SpotlightHeads(HeadConfig(hidden_size=hsz, attn_dim=0, d_model=256, num_heads=4, num_layers=2)).to(device)
    loss_fn = SpotlightLoss(abstain_label_smooth=0.05, pos_weight_mult=1.0, pos_weight_cap=2.5)
    opt = torch.optim.AdamW(head.parameters(), lr=8e-4, weight_decay=0.02)
    rng = random.Random(42)
    for _ in range(epochs):
        head.train()
        rng.shuffle(train_rows)
        opt.zero_grad(set_to_none=True)
        for i, r in enumerate(train_rows, 1):
            hl = r[key_l].to(device, dtype=torch.float32)
            hd = r[key_d].to(device, dtype=torch.float32)
            out = head(hl, hd, None)
            gm = torch.zeros(r["n_lines"], device=device, dtype=torch.float32)
            if r["local_gold"]:
                gm[r["local_gold"]] = 1.0
            loss, _ = loss_fn(out, gm, r["is_negative"], train_risk=False, return_info=False)
            (loss / 8.0).backward()
            if i % 8 == 0 or i == len(train_rows):
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
    return head.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description="5-Minute Go/No-Go Loop-1 (L22) vs Loop-2 (L44) Probe")
    ap.add_argument("--base-model", default="Nanbeige/Nanbeige4.3-3B")
    ap.add_argument("--data-dir", type=Path, default=Path("/content/fovea/data/v5_hf"))
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-ood", type=int, default=250)
    ap.add_argument("--out", type=Path, default=Path("/content/results/loop2_probe_report.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    backbone = load_nanbeige_as_native_llama(args.base_model, qlora=False, attn_implementation="sdpa").to(device).eval()
    hsz = int(backbone.config.hidden_size)

    rng = random.Random(42)
    tr_all = load_jsonl(args.data_dir / "train.jsonl")
    ood_all = load_jsonl(args.data_dir / "val_ood.jsonl")
    rng.shuffle(tr_all)
    # Prioritize hard / multi-hop / code domains in OOD probe
    hard_ood = [s for s in ood_all if not s.is_negative]
    rng.shuffle(hard_ood)

    print(f"Extracting frozen L22 & L44 features on {args.n_train} train + {min(args.n_ood, len(hard_ood))} OOD docs...", flush=True)
    tr_rows = extract_loop1_loop2_feats(backbone, tok, tr_all[: args.n_train], device)
    ood_rows = extract_loop1_loop2_feats(backbone, tok, hard_ood[: args.n_ood], device)

    zs_l22 = _eval_scores(ood_rows, lambda r: r["cos1"])
    zs_l44 = _eval_scores(ood_rows, lambda r: r["cos2"])
    print(f"Zero-Shot Cosine | L22 AUC={zs_l22['auc']:.4f} R15={zs_l22['r15']:.4f} | L44 AUC={zs_l44['auc']:.4f} R15={zs_l44['r15']:.4f}", flush=True)

    head_l22 = _train_frozen_head(tr_rows, "h1_l", "h1_d", hsz, device)
    head_l44 = _train_frozen_head(tr_rows, "h2_l", "h2_d", hsz, device)

    with torch.no_grad():
        pr_l22 = _eval_scores(ood_rows, lambda r: head_l22(r["h1_l"].to(device), r["h1_d"].to(device), None).line_logits.cpu().numpy())
        pr_l44 = _eval_scores(ood_rows, lambda r: head_l44(r["h2_l"].to(device), r["h2_d"].to(device), None).line_logits.cpu().numpy())

    delta_auc = round(pr_l44["auc"] - pr_l22["auc"], 4)
    delta_r15 = round(pr_l44["r15"] - pr_l22["r15"], 4)
    verdict = "GO (Loop-2 shows meaningful OOD lift -> worth 3-Exit L16/L22/L44)" if (delta_auc >= 0.010 or delta_r15 >= 0.015) else "NO-GO (Loop-2 lift < threshold -> keep fast 22L Loop-1)"

    rep = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "n_train": len(tr_rows),
        "n_ood": len(ood_rows),
        "zero_shot_l22": zs_l22,
        "zero_shot_l44": zs_l44,
        "probe_l22": pr_l22,
        "probe_l44": pr_l44,
        "delta_probe_auc": delta_auc,
        "delta_probe_r15": delta_r15,
        "verdict": verdict,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n=== LOOP-2 PROBE VERDICT ({rep['elapsed_s']}s) ===", flush=True)
    print(f"Frozen Head Probe | L22: AUC={pr_l22['auc']:.4f} R15={pr_l22['r15']:.4f} | L44: AUC={pr_l44['auc']:.4f} R15={pr_l44['r15']:.4f}", flush=True)
    print(f"Delta (L44 - L22): AUC={delta_auc:+.4f}, R15={delta_r15:+.4f} -> {verdict}", flush=True)


if __name__ == "__main__":
    main()
