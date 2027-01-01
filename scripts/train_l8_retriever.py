#!/usr/bin/env python3
"""Track 4: Train Frozen-Backbone Layer-8 Hybrid Cross-Document Retrieval Side-Head (<1.6 MB FP16).

Backbone layers L1..L8 stay 100% FROZEN — zero impact on L16/L22 line-scoring weights!
Mines `(query, positive_file_chunk, same_bundle_hard_negatives)` strictly from training
multi-file / multi-section bundles (`commit_multifile`, `commit_diff_review`, `hotpot_multihop`,
`musique_multihop`, `utility_*`), pre-extracts frozen L8 representations in 1 fast BF16 pass
(or trains online with `torch.no_grad()` on L1..L8), and fits `HybridL8RetrieverHead` with
symmetric InfoNCE + same-bundle hard-negative contrastive loss + L1 sparsity regularization.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LlamaModel

from data_factory.schema import SpotlightSample, load_jsonl
from fovea.retriever import HybridL8RetrieverHead, RetrieverConfig, save_retriever_checkpoint

_FILE_HDR_RE = re.compile(r"^(?:=== FILE:\s*|diff --git a/|=== CI STAGE \d+: )")


def extract_retrieval_pairs(
    samples: list[SpotlightSample],
    *,
    rng: random.Random,
    max_pairs: int = 4000,
    max_hard_negs: int = 2,
) -> list[dict[str, Any]]:
    """Build `(query, pos_text, hard_neg_texts)` pairs strictly from multi-file/code training samples."""
    pairs: list[dict[str, Any]] = []
    shuffled = list(samples)
    rng.shuffle(shuffled)

    for s in shuffled:
        if len(pairs) >= max_pairs:
            break
        if s.is_negative or not s.gold_lines or len(s.lines) < 20:
            continue
        gs = set(s.gold_lines)

        # Case 1: Multi-file / multi-diff / multi-stage CI bundle -> split into real sections!
        hdr_idxs = [i for i, ln in enumerate(s.lines) if _FILE_HDR_RE.match(ln)]
        if len(hdr_idxs) >= 2:
            bounds = hdr_idxs + [len(s.lines)]
            pos_secs: list[str] = []
            neg_secs: list[str] = []
            for a, b in zip(bounds[:-1], bounds[1:]):
                sec_lines = s.lines[a:b]
                if len(sec_lines) < 4:
                    continue
                txt = "\n".join(sec_lines[:180])
                if any(i in gs for i in range(a, b)):
                    pos_secs.append(txt)
                else:
                    neg_secs.append(txt)
            if pos_secs and neg_secs:
                rng.shuffle(neg_secs)
                pairs.append({
                    "query": s.query[:600],
                    "pos": pos_secs[0],
                    "hard_negs": neg_secs[:max_hard_negs],
                    "domain": s.domain,
                })
                continue

        # Case 2: Single-file code/utility/QA -> positive evidence window vs distant non-gold chunk
        if s.domain in (
            "commit_code_loc", "codesearchnet", "squeez_read_file",
            "utility_rebench_v21", "utility_swesmith", "hotpot_multihop", "musique_multihop",
        ):
            g_lo, g_hi = min(gs), max(gs)
            p_lo = max(0, g_lo - 10)
            p_hi = min(len(s.lines), min(g_hi + 12, p_lo + 140))
            pos_txt = "\n".join(s.lines[p_lo:p_hi])
            hard_negs: list[str] = []
            # Distant non-gold chunk from the SAME file/document makes an ideal hard negative!
            if p_lo >= 35:
                hard_negs.append("\n".join(s.lines[max(0, p_lo - 110) : p_lo - 10]))
            if len(s.lines) - p_hi >= 35:
                hard_negs.append("\n".join(s.lines[p_hi + 10 : min(len(s.lines), p_hi + 110)]))
            pairs.append({
                "query": s.query[:600],
                "pos": pos_txt,
                "hard_negs": hard_negs[:max_hard_negs],
                "domain": s.domain,
            })

    return pairs


@torch.no_grad()
def forward_frozen_l8(
    backbone: LlamaModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    layer_idx: int = 8,
) -> torch.Tensor:
    """Run ONLY the first `layer_idx` causal layers of frozen LlamaModel (36% of L22 compute!)."""
    x = backbone.embed_tokens(input_ids)
    seq_len = input_ids.shape[1]
    pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
    pos_emb = backbone.rotary_emb(x, pos_ids)

    # Standard 4D causal+pad mask matching LlamaModel SDPA semantics (zero `0.0 * -inf = NaN`)
    neg_inf = torch.finfo(x.dtype).min
    causal = torch.triu(torch.full((seq_len, seq_len), neg_inf, device=input_ids.device, dtype=x.dtype), diagonal=1)
    pad_mask = torch.where(
        attention_mask.bool(),
        torch.zeros(1, device=input_ids.device, dtype=x.dtype),
        torch.full((1,), neg_inf, device=input_ids.device, dtype=x.dtype),
    )
    mask_4d = torch.clamp(causal.view(1, 1, seq_len, seq_len) + pad_mask.view(input_ids.shape[0], 1, 1, seq_len), min=neg_inf)

    for i in range(layer_idx):
        out = backbone.layers[i](x, attention_mask=mask_4d, position_ids=pos_ids, position_embeddings=pos_emb)
        x = out[0] if isinstance(out, tuple) else out
    return x


def _tokenize_batch(
    tok: Any,
    texts: list[str],
    max_len: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    enc = tok(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train frozen-backbone L8 Hybrid Cross-Document Retrieval Side-Head")
    ap.add_argument("--model-dir", type=Path, required=True, help="Merged BF16 Fovea-3B-v0.6 HF directory")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True, help="Output dir (e.g. <model>/heads_l8_retriever)")
    ap.add_argument("--layer-idx", type=int, default=8)
    ap.add_argument("--embed-dim", type=int, default=256)
    ap.add_argument("--max-train-pairs", type=int, default=4000)
    ap.add_argument("--max-val-pairs", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-q-toks", type=int, default=160)
    ap.add_argument("--max-d-toks", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading frozen backbone {args.model_dir} (truncating at L{args.layer_idx})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 0
    backbone = LlamaModel.from_pretrained(args.model_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
    backbone.layers = backbone.layers[: args.layer_idx]
    backbone.to(device).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    tr_pairs = extract_retrieval_pairs(load_jsonl(args.train_jsonl), rng=rng, max_pairs=args.max_train_pairs)
    va_pairs = extract_retrieval_pairs(load_jsonl(args.val_jsonl), rng=rng, max_pairs=args.max_val_pairs)
    print(f"Pairs extracted: train={len(tr_pairs)}, val={len(va_pairs)}", flush=True)

    cfg = RetrieverConfig(
        hidden_size=int(backbone.config.hidden_size),
        embed_dim=args.embed_dim,
        layer_idx=args.layer_idx,
    )
    head = HybridL8RetrieverHead(cfg).to(device)
    n_params = sum(p.numel() for p in head.parameters())
    print(f"HybridL8RetrieverHead params={n_params:,} ({n_params * 2 / 1e6:.2f} MB FP16)", flush=True)

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.02)
    total_steps = args.epochs * max(1, math.ceil(len(tr_pairs) / args.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)

    def _eval_mrr() -> dict[str, float]:
        head.eval()
        r1, r5, mrr = [], [], []
        bs = 32
        with torch.no_grad():
            for off in range(0, len(va_pairs), bs):
                chunk = va_pairs[off : off + bs]
                if len(chunk) < 4:
                    continue
                q_ids, q_m = _tokenize_batch(tok, [c["query"] for c in chunk], args.max_q_toks, device)
                d_texts = [c["pos"] for c in chunk]
                for c in chunk:
                    if c["hard_negs"]:
                        d_texts.append(c["hard_negs"][0])
                d_ids, d_m = _tokenize_batch(tok, d_texts, args.max_d_toks, device)
                hq = forward_frozen_l8(backbone, q_ids, q_m, layer_idx=args.layer_idx)
                hd = forward_frozen_l8(backbone, d_ids, d_m, layer_idx=args.layer_idx)
                qd, qs = head.encode(hq, q_m, is_query=True)
                dd, ds = head.encode(hd, d_m, is_query=False)
                sim = head.compute_hybrid_logits(qd, dd, q_ids, qs, d_ids, ds).cpu().numpy()
                for i in range(len(chunk)):
                    rank = int(np.sum(sim[i] > sim[i, i])) + 1
                    r1.append(1.0 if rank == 1 else 0.0)
                    r5.append(1.0 if rank <= 5 else 0.0)
                    mrr.append(1.0 / rank)
        return {
            "R@1": round(float(np.mean(r1)), 4) if r1 else 0.0,
            "R@5": round(float(np.mean(r5)), 4) if r5 else 0.0,
            "MRR": round(float(np.mean(mrr)), 4) if mrr else 0.0,
        }

    best_mrr = -1.0
    best_metrics: dict[str, float] = {}
    for ep in range(1, args.epochs + 1):
        head.train()
        rng.shuffle(tr_pairs)
        ep_loss = 0.0
        n_steps = 0
        for off in range(0, len(tr_pairs), args.batch_size):
            batch = tr_pairs[off : off + args.batch_size]
            if len(batch) < 4:
                continue
            q_ids, q_m = _tokenize_batch(tok, [b["query"] for b in batch], args.max_q_toks, device)
            d_texts = [b["pos"] for b in batch]
            for b in batch:
                if b["hard_negs"]:
                    d_texts.append(b["hard_negs"][0])
            d_ids, d_m = _tokenize_batch(tok, d_texts, args.max_d_toks, device)

            with torch.no_grad():
                hq = forward_frozen_l8(backbone, q_ids, q_m, layer_idx=args.layer_idx)
                hd = forward_frozen_l8(backbone, d_ids, d_m, layer_idx=args.layer_idx)

            qd, qs = head.encode(hq, q_m, is_query=True)
            dd, ds = head.encode(hd, d_m, is_query=False)
            logits = head.compute_hybrid_logits(qd, dd, q_ids, qs, d_ids, ds)  # [B, B + H]
            targets = torch.arange(len(batch), device=device)
            loss_ce = F.cross_entropy(logits, targets)
            # Symmetric dense-only CE keeps dense branch sharp even without exact lexical overlap
            loss_dense = F.cross_entropy(head.logit_scale * (qd @ dd.T), targets)
            # Mild sparsity L1 on neural-IDF salience keeps sparse bags crisp (<64 terms)
            loss_reg = 0.002 * (qs.mean() + ds.mean())
            loss = 0.70 * loss_ce + 0.30 * loss_dense + loss_reg

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_steps += 1

        val_m = _eval_mrr()
        print(
            f"[ep {ep}/{args.epochs}] train_loss={ep_loss/max(1,n_steps):.4f} "
            f"val={val_m} scale={float(head.logit_scale.item()):.1f} "
            f"sparse_alpha={float(head.sparse_alpha.item()):.3f} elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        if val_m["MRR"] > best_mrr:
            best_mrr = val_m["MRR"]
            best_metrics = val_m
            save_retriever_checkpoint(
                head,
                args.out_dir,
                extra_meta={"val_metrics": val_m, "n_train_pairs": len(tr_pairs), "params": n_params},
            )

    print(f"DONE! Best L{args.layer_idx} Hybrid Retriever saved to {args.out_dir}: {best_metrics}", flush=True)


if __name__ == "__main__":
    main()
