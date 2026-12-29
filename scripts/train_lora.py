"""Joint Matryoshka Dual-Exit (L16 + L22) LoRA/QLoRA + SpotlightHeads training for Fovea-3B.

Key design choices:
  1. Pure hidden-state heads (`attn_dim=0`) -> zero modality collapse, 100% universal across
     PyTorch / NF4 W4A8 / GGUF (llama.cpp) / MLX / ONNX with zero attention-hook plumbing.
  2. Matryoshka Dual-Exit inside ONE single 22-layer forward pass:
       - Layer 16 (`hidden_states[16]`, unit RMS norm) -> `heads_l16` (2.15B fast / ~1.1 GB INT4)
       - Layer 22 (`last_hidden_state`, final RMS norm) -> `heads_l22` (2.97B full / ~1.55 GB INT4)
  3. Mild logit L2 regularization (`1e-3`) + abstain label smoothing (`0.05`) + temperature floor
     `T >= 1.0` keep logits sharp yet cleanly calibrated (~[-5, +5], no ±12 saturation).
  4. Offline conservative expectile policy (tau=0.88, anchored at lossless `FOCUS_MAP`) fitted
     strictly on `val.jsonl` after LoRA training.
  5. Strict zero-leakage reporting on `heldout_31_eval.jsonl` (NEVER used for training or selection).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig, LlamaConfig, LlamaModel

from data_factory.schema import SpotlightSample, load_jsonl
from fovea.heads import HeadConfig, SpotlightHeads, SpotlightLoss
from fovea.metrics import abstain_auroc, compute_ece, recall_at_frac, roc_auc_score
from fovea.prompt import build_sandwich_windows
from fovea.runtime import load_heads_checkpoint, save_heads_checkpoint


def load_nanbeige_as_native_llama(
    base_model: str,
    *,
    qlora: bool = False,
    attn_implementation: str = "sdpa",
) -> LlamaModel:
    """Load Nanbeige4.3-3B Loop-1 (22L) weights directly into native `LlamaModel` with SDPA/FlashAttention.

    Avoids `modeling_nanbeige.py` eager O(N^2) attention and num_loops=2 44L overhead, strips
    `lm_head.weight` at load time, and guarantees 100% weight parity with standard LlamaModel export.
    """
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file as st_load

    cfg = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    llama_cfg = LlamaConfig(
        vocab_size=int(cfg.vocab_size),
        hidden_size=int(cfg.hidden_size),
        intermediate_size=int(cfg.intermediate_size),
        num_hidden_layers=int(cfg.num_hidden_layers),
        num_attention_heads=int(cfg.num_attention_heads),
        num_key_value_heads=int(cfg.num_key_value_heads),
        head_dim=int(getattr(cfg, "head_dim", int(cfg.hidden_size) // int(cfg.num_attention_heads))),
        hidden_act=str(cfg.hidden_act),
        max_position_embeddings=int(cfg.max_position_embeddings),
        rms_norm_eps=float(cfg.rms_norm_eps),
        rope_theta=float(cfg.rope_theta),
        attention_bias=bool(getattr(cfg, "attention_bias", False)),
        mlp_bias=False,
        tie_word_embeddings=False,
    )
    llama_cfg._attn_implementation = attn_implementation

    snap_dir = Path(snapshot_download(base_model, allow_patterns=["*.safetensors", "*.json"]))
    state: dict[str, torch.Tensor] = {}
    for sf in sorted(snap_dir.glob("*.safetensors")):
        shard = st_load(str(sf), device="cpu")
        for k, v in shard.items():
            if k.startswith("lm_head."):
                continue
            nk = k[len("model."):] if k.startswith("model.") else k
            state[nk] = v

    if qlora:
        # Save clean temp LlamaModel or load directly via LlamaModel
        tmp_dir = Path("/tmp/nanbeige_llama_loop1")
        if not (tmp_dir / "config.json").is_file():
            m_cpu = LlamaModel(llama_cfg).to(dtype=dtype)
            missing, unexpected = m_cpu.load_state_dict(state, strict=True)
            assert not missing and not unexpected, f"Weight map mismatch: {missing} / {unexpected}"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            m_cpu.save_pretrained(tmp_dir, safe_serialization=True)
            del m_cpu
        return LlamaModel.from_pretrained(
            tmp_dir,
            attn_implementation=attn_implementation,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            ),
            device_map="auto",
        )

    model = LlamaModel(llama_cfg).to(dtype=dtype)
    missing, unexpected = model.load_state_dict(state, strict=True)
    assert not missing and not unexpected, f"Weight map mismatch: {missing} / {unexpected}"
    del state
    return model


def _unit_rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


class FoveaDualExitModel(nn.Module):
    """Single-loop 22L Nanbeige4.3-3B (no lm_head) + Matryoshka L16 & L22 SpotlightHeads."""

    def __init__(
        self,
        backbone: nn.Module,
        heads_l16: SpotlightHeads,
        heads_l22: SpotlightHeads,
        *,
        rms_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.heads_l16 = heads_l16
        self.heads_l22 = heads_l22
        self.rms_norm_eps = rms_norm_eps

    def forward_window(
        self,
        input_ids: torch.Tensor,
        line_end_pos: list[int],
        dec_pos: int,
    ):
        out = self.backbone(input_ids=input_ids, use_cache=False, output_hidden_states=True)
        # hidden_states[0] = embed_tokens; hidden_states[16] = output after layer 15 (16 physical layers)
        hs16 = _unit_rms_norm(out.hidden_states[16][0], self.rms_norm_eps)
        hs22 = out.last_hidden_state[0].float()
        idx_t = torch.tensor(line_end_pos, dtype=torch.long, device=hs22.device)

        o16 = self.heads_l16(hs16[idx_t], hs16[dec_pos], None)
        o22 = self.heads_l22(hs22[idx_t], hs22[dec_pos], None)
        return o16, o22


def fit_temperature_soft_only(raw_logits: list[float], labels: list[float]) -> float:
    """NLL temperature scaling restricted to T in [1.0, 4.0] (only softens, never sharpens!)."""
    lt = torch.tensor(raw_logits, dtype=torch.float32)
    yt = torch.tensor(labels, dtype=torch.float32)
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(1.0, 4.0, 61):
        nll = float(F.binary_cross_entropy_with_logits(lt / float(t), yt).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


def fit_expectile_safe_fold_policy(
    feats_list: list[list[float]],
    recalls_at_25: list[float],
    is_negs: list[bool],
    *,
    tau: float = 0.88,
) -> dict[str, Any]:
    """Fit a tiny risk-averse expectile linear/MLP gate anchored at lossless FOCUS_MAP.

    Predicts conservative lower-bound quality score for SAFE_FOLD (tau=0.88 penalizes
    overestimating recall on risky documents ~7.3x harder than underestimating).
    """
    pos_x = [f for f, neg in zip(feats_list, is_negs) if not neg]
    pos_y = [1.0 if r >= 0.90 else -1.5 for r, neg in zip(recalls_at_25, is_negs) if not neg]
    X = np.asarray(pos_x, dtype=np.float32)
    y = np.asarray(pos_y, dtype=np.float32)
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-4)
    Xn = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)

    net = nn.Sequential(nn.Linear(Xn.shape[1], 16), nn.GELU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=0.05)
    for _ in range(300):
        pred = net(Xn).squeeze(-1)
        diff = yt - pred
        # Asymmetric expectile loss: over-prediction (diff < 0) weighted by tau=0.88!
        w = torch.where(diff < 0, torch.tensor(tau), torch.tensor(1.0 - tau))
        loss = (w * diff.pow(2)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = net(Xn).squeeze(-1).numpy()
    safe_mask = preds > 0.25
    safe_rec = float(np.mean([r for r, m in zip([r for r, neg in zip(recalls_at_25, is_negs) if not neg], safe_mask) if m])) if np.any(safe_mask) else 0.0
    return {
        "policy_type": "expectile_mlp",
        "anchor_action": "FOCUS_MAP",
        "tau": tau,
        "threshold": 0.25,
        "val_safe_fold_rate": round(float(np.mean(safe_mask)), 3),
        "val_safe_fold_mean_r25": round(safe_rec, 4),
        "norm_mu": mu.tolist(),
        "norm_sd": sd.tolist(),
        "w1": net[0].weight.detach().numpy().tolist(),
        "b1": net[0].bias.detach().numpy().tolist(),
        "w2": net[2].weight.detach().numpy().tolist(),
        "b2": net[2].bias.detach().numpy().tolist(),
    }


def _extract_policy_features(logits: np.ndarray, abstain_prob: float, safe_prob: float) -> list[float]:
    n = len(logits)
    s_sorted = np.sort(logits)[::-1]
    top1 = float(s_sorted[0])
    top5 = float(s_sorted[: min(5, n)].mean())
    med = float(np.median(logits))
    p90 = float(np.percentile(logits, 90))
    std = float(np.std(logits))
    pos_frac = float(np.mean(logits > 0.0))
    return [top1, top5, med, top1 - med, top1 - p90, std, pos_frac, abstain_prob, safe_prob, math.log1p(n)]


@torch.no_grad()
def evaluate_samples(
    model: FoveaDualExitModel,
    tokenizer: Any,
    samples: list[SpotlightSample],
    device: torch.device,
    *,
    max_tokens: int = 6144,
) -> dict[str, Any]:
    model.eval()
    stats = {
        tag: {"aucs": [], "r15s": [], "r25s": [], "is_negs": [], "abs_logits": [], "risk_logits": [], "risk_labels": [], "pol_feats": [], "pol_r25": []}
        for tag in ("L16", "L22")
    }
    for s in samples:
        wins = build_sandwich_windows(s.query, s.lines, tokenizer, source=s.source, max_tokens=max_tokens)
        n = len(s.lines)
        merged = {"L16": np.full(n, -1e9, dtype=np.float32), "L22": np.full(n, -1e9, dtype=np.float32)}
        w_abs = {"L16": [], "L22": []}
        w_risk = {"L16": [], "L22": []}
        for w in wins:
            ids = torch.tensor([w.input_ids], dtype=torch.long, device=device)
            o16, o22 = model.forward_window(ids, w.line_end_pos, w.dec_pos)
            for tag, o, h_mod in (("L16", o16, model.heads_l16), ("L22", o22, model.heads_l22)):
                merged[tag][w.line_start : w.line_end] = np.maximum(
                    merged[tag][w.line_start : w.line_end], o.line_logits.cpu().numpy()
                )
                w_abs[tag].append(float(o.abstain_logit.item()) * h_mod.cfg.abstain_temp)
                w_risk[tag].append(float(o.risk_logits[0].item()) * h_mod.cfg.risk_temp)

        gold = set(s.gold_lines)
        for tag, h_mod in (("L16", model.heads_l16), ("L22", model.heads_l22)):
            st = stats[tag]
            raw_a = min(w_abs[tag]) if w_abs[tag] else 5.0
            raw_r = min(w_risk[tag]) if w_risk[tag] else -5.0
            ap = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw_a / h_mod.cfg.abstain_temp))))
            sp = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw_r / h_mod.cfg.risk_temp))))
            st["is_negs"].append(s.is_negative)
            st["abs_logits"].append(raw_a)
            st["risk_logits"].append(raw_r)
            st["pol_feats"].append(_extract_policy_features(merged[tag], ap, sp))
            if not s.is_negative:
                y = np.array([1 if i in gold else 0 for i in range(n)], dtype=np.int32)
                st["aucs"].append(roc_auc_score(y, merged[tag]))
                st["r15s"].append(recall_at_frac(merged[tag], gold, 0.15))
                r25 = recall_at_frac(merged[tag], gold, 0.25)
                st["r25s"].append(r25)
                st["risk_labels"].append(1.0 if r25 >= 0.85 else 0.0)
                st["pol_r25"].append(r25)
            else:
                st["risk_labels"].append(0.0)
                st["pol_r25"].append(0.0)

    out: dict[str, Any] = {}
    for tag, h_mod in (("L16", model.heads_l16), ("L22", model.heads_l22)):
        st = stats[tag]
        abs_p = 1.0 / (1.0 + np.exp(-np.clip(np.array(st["abs_logits"]) / h_mod.cfg.abstain_temp, -30, 30)))
        out[tag] = {
            "auc": float(np.mean(st["aucs"])) if st["aucs"] else 0.0,
            "r15": float(np.mean(st["r15s"])) if st["r15s"] else 0.0,
            "r25": float(np.mean(st["r25s"])) if st["r25s"] else 0.0,
            "abs_auroc": abstain_auroc(st["is_negs"], abs_p.tolist()),
            "abs_ece": compute_ece(abs_p, np.array([1.0 if x else 0.0 for x in st["is_negs"]])),
            "_raw": st,
        }
    return out


@torch.no_grad()
def evaluate_heldout_fixture(
    model: FoveaDualExitModel,
    tokenizer: Any,
    fixture_path: Path,
    device: torch.device,
    *,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    """Zero-leakage post-training report on the 31-case Broad Eval JSONL fixture."""
    model.eval()
    rows = [json.loads(ln) for ln in fixture_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    res_by_tag: dict[str, Any] = {}
    for tag in ("L16", "L22"):
        by_cat: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        neg_rows: list[dict[str, Any]] = []
        per_case: list[dict[str, Any]] = []
        for r in rows:
            cat = r["category"]
            lines = r["lines"]
            n = len(lines)
            q1 = r["task"] + " " + r["question"]
            wins1 = build_sandwich_windows(q1, lines, tokenizer, source=r["source"], max_tokens=max_tokens)
            sc = np.full(n, -1e9, dtype=np.float32)
            abs_ps, safe_ps = [], []
            for w in wins1:
                ids = torch.tensor([w.input_ids], dtype=torch.long, device=device)
                o16, o22 = model.forward_window(ids, w.line_end_pos, w.dec_pos)
                o = o16 if tag == "L16" else o22
                sc[w.line_start : w.line_end] = np.maximum(sc[w.line_start : w.line_end], o.line_logits.cpu().numpy())
                abs_ps.append(float(o.abstain_prob.item()))
                safe_ps.append(float(o.safe_fold_prob.item()))

            gold = set(r["gold_lines"])
            if cat == "compact" and r.get("second_probe") and r.get("second_gold_lines"):
                wins2 = build_sandwich_windows(r["second_probe"], lines, tokenizer, source=r["source"], max_tokens=max_tokens)
                sc2 = np.full(n, -1e9, dtype=np.float32)
                for w in wins2:
                    ids = torch.tensor([w.input_ids], dtype=torch.long, device=device)
                    o16, o22 = model.forward_window(ids, w.line_end_pos, w.dec_pos)
                    o = o16 if tag == "L16" else o22
                    sc2[w.line_start : w.line_end] = np.maximum(sc2[w.line_start : w.line_end], o.line_logits.cpu().numpy())
                sc = np.maximum(sc, 0.72 * sc2)
                gold = gold | set(r["second_gold_lines"])

            ap = float(min(abs_ps)) if abs_ps else 1.0
            sp = float(min(safe_ps)) if safe_ps else 0.0
            if cat == "negative":
                neg_rows.append({"id": r["case_id"], "abstain_prob": round(ap, 3), "max_logit": round(float(np.max(sc)), 3)})
                continue
            y = np.array([1 if i in gold else 0 for i in range(n)], dtype=np.int32)
            auc = roc_auc_score(y, sc)
            r15 = recall_at_frac(sc, gold, 0.15)
            r25 = recall_at_frac(sc, gold, 0.25)
            by_cat[cat].append((auc, r15, r25))
            per_case.append({
                "id": r["case_id"],
                "cat": cat,
                "auc": round(auc, 4),
                "r15": round(r15, 4),
                "r25": round(r25, 4),
                "abstain_prob": round(ap, 3),
                "safe_fold_prob": round(sp, 3),
                "max_logit": round(float(np.max(sc)), 3),
            })

        summary: dict[str, dict[str, float]] = {}
        all_v = []
        for cat, vals in by_cat.items():
            all_v.extend(vals)
            summary[cat] = {
                "n": len(vals),
                "auc": round(float(np.mean([v[0] for v in vals])), 4),
                "r15": round(float(np.mean([v[1] for v in vals])), 4),
                "r25": round(float(np.mean([v[2] for v in vals])), 4),
            }
        summary["OVERALL"] = {
            "n": len(all_v),
            "auc": round(float(np.mean([v[0] for v in all_v])), 4),
            "r15": round(float(np.mean([v[1] for v in all_v])), 4),
            "r25": round(float(np.mean([v[2] for v in all_v])), 4),
        }
        abs_auc = abstain_auroc(
            [False] * len(per_case) + [True] * len(neg_rows),
            [x["abstain_prob"] for x in per_case] + [x["abstain_prob"] for x in neg_rows],
        )
        res_by_tag[tag] = {
            "summary": summary,
            "heldout_abstain_auroc": round(abs_auc, 4),
            "neg_rows": neg_rows,
            "per_case": per_case,
        }
    return res_by_tag


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3.3 Fovea-3B Matryoshka Dual-Exit LoRA training")
    ap.add_argument("--base-model", default="Nanbeige/Nanbeige4.3-3B")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--qlora", action="store_true", help="4-bit NF4 QLoRA (use on <=24GB GPU like L4/T4)")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing (not needed on 48GB+/96GB GPUs)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr-lora", type=float, default=8e-5)
    ap.add_argument("--lr-heads", type=float, default=4e-4)
    ap.add_argument("--logit-reg", type=float, default=1e-3, help="Mild L2 regularization on line logits to prevent ±12 saturation")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--init-from-lora", type=Path, default=None, help="Warm-start LoRA + L16/L22 heads from existing best_dual_lora dir")
    ap.add_argument("--top-query-dropout", type=float, default=0.0, help="Prob of omitting top Task header during train for Doc-First Prefix-KV compatibility")
    ap.add_argument("--val-ood", type=Path, default=None, help="File-disjoint OOD validation JSONL for Expectile Risk Gate & temp calibration")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} | bf16={torch.cuda.is_bf16_supported() if device.type == 'cuda' else False}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    print(f"Loading {args.base_model} into native LlamaModel(attn_implementation='sdpa', 22L Loop-1, no lm_head, qlora={args.qlora})...", flush=True)
    backbone = load_nanbeige_as_native_llama(args.base_model, qlora=args.qlora, attn_implementation="sdpa")
    if args.qlora:
        backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=True)
    else:
        backbone = backbone.to(device)
        if args.grad_ckpt:
            backbone.gradient_checkpointing_enable()

    hsz = int(backbone.config.hidden_size)
    if args.init_from_lora is not None:
        print(f"Warm-starting LoRA + L16/L22 heads from {args.init_from_lora} ...", flush=True)
        backbone = PeftModel.from_pretrained(backbone, args.init_from_lora / "lora_adapter", is_trainable=True)
        if args.grad_ckpt and hasattr(backbone, "enable_input_require_grads"):
            backbone.enable_input_require_grads()
        heads_l16 = load_heads_checkpoint(args.init_from_lora / "heads_l16", device=device).train()
        heads_l22 = load_heads_checkpoint(args.init_from_lora / "heads_l22", device=device).train()
        # Reset post-hoc temperatures to 1.0 during fine-tuning; refit cleanly after validation
        for hm in (heads_l16, heads_l22):
            hm.cfg.abstain_temp = 1.0
            hm.cfg.risk_temp = 1.0
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        backbone = get_peft_model(backbone, lora_cfg)
        heads_l16 = SpotlightHeads(HeadConfig(hidden_size=hsz, attn_dim=0, d_model=256, num_heads=4, num_layers=2, layer_tag="L16")).to(device)
        heads_l22 = SpotlightHeads(HeadConfig(hidden_size=hsz, attn_dim=0, d_model=256, num_heads=4, num_layers=2, layer_tag="L22")).to(device)
    backbone.print_trainable_parameters()

    model = FoveaDualExitModel(
        backbone, heads_l16, heads_l22, rms_norm_eps=float(getattr(backbone.config, "rms_norm_eps", 1e-5))
    )

    train_s = load_jsonl(args.data_dir / "train.jsonl")
    val_s = load_jsonl(args.data_dir / "val.jsonl")
    val_ood_path = args.val_ood if args.val_ood is not None else (args.data_dir / "val_ood.jsonl")
    val_ood_s = load_jsonl(val_ood_path) if val_ood_path.is_file() else []
    print(f"Dataset loaded: train={len(train_s)}, val={len(val_s)}, val_ood={len(val_ood_s)} | top_query_dropout={args.top_query_dropout}", flush=True)

    loss_fn = SpotlightLoss(abstain_label_smooth=0.05)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": args.lr_lora, "weight_decay": 0.01},
            {"params": list(model.heads_l16.parameters()) + list(model.heads_l22.parameters()), "lr": args.lr_heads, "weight_decay": 0.02},
        ]
    )
    total_steps = max(1, (len(train_s) * args.epochs) // args.grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr_lora * 0.05)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_comp = -1.0
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train_s)
        opt.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_ok = 0

        for step_i, s in enumerate(train_s, start=1):
            inc_top = rng.random() >= args.top_query_dropout
            wins = build_sandwich_windows(
                s.query, s.lines, tokenizer, source=s.source, max_tokens=args.max_tokens, include_top_query=inc_top
            )
            gold_set = set(s.gold_lines)
            if not s.is_negative and len(wins) > 1:
                pos_wins = [w for w in wins if any(w.line_start <= g < w.line_end for g in gold_set)]
                w = rng.choice(pos_wins) if pos_wins else wins[0]
            else:
                w = wins[0]

            local_gold = [g - w.line_start for g in gold_set if w.line_start <= g < w.line_end]
            is_neg_w = bool(s.is_negative or not local_gold)
            ids = torch.tensor([w.input_ids], dtype=torch.long, device=device)
            o16, o22 = model.forward_window(ids, w.line_end_pos, w.dec_pos)

            gmask = torch.zeros(w.line_end - w.line_start, device=device, dtype=torch.float32)
            if local_gold:
                gmask[local_gold] = 1.0
            train_risk = (args.init_from_lora is not None) or ep >= 2 or step_i > len(train_s) // 2
            l16, _ = loss_fn(o16, gmask, is_neg_w, train_risk=train_risk)
            l22, _ = loss_fn(o22, gmask, is_neg_w, train_risk=train_risk)
            reg = args.logit_reg * (o16.line_logits.pow(2).mean() + o22.line_logits.pow(2).mean())
            loss = 0.45 * l16 + 0.55 * l22 + reg

            (loss / args.grad_accum).backward()
            run_loss += float(loss.item())
            n_ok += 1

            if step_i % args.grad_accum == 0 or step_i == len(train_s):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            if step_i % 200 == 0 or step_i == len(train_s):
                print(
                    f"  [ep {ep}/{args.epochs}] {step_i}/{len(train_s)} loss={run_loss/max(n_ok,1):.4f} "
                    f"elapsed={time.perf_counter()-t0:.0f}s",
                    flush=True,
                )

        # Reset temps to 1.0 before validation so calibration is always fit on raw logits
        for hm in (model.heads_l16, model.heads_l22):
            hm.cfg.abstain_temp = 1.0
            hm.cfg.risk_temp = 1.0

        vm = evaluate_samples(model, tokenizer, val_s, device, max_tokens=args.max_tokens)
        c16 = 0.5 * vm["L16"]["auc"] + 0.3 * vm["L16"]["r15"] + 0.2 * vm["L16"]["abs_auroc"]
        c22 = 0.5 * vm["L22"]["auc"] + 0.3 * vm["L22"]["r15"] + 0.2 * vm["L22"]["abs_auroc"]
        val_comp = 0.45 * c16 + 0.55 * c22
        print(
            f"==> Ep {ep} VAL     | L16: auc={vm['L16']['auc']:.4f} r15={vm['L16']['r15']*100:.1f}% r25={vm['L16']['r25']*100:.1f}% abs={vm['L16']['abs_auroc']:.4f} | "
            f"L22: auc={vm['L22']['auc']:.4f} r15={vm['L22']['r15']*100:.1f}% r25={vm['L22']['r25']*100:.1f}% abs={vm['L22']['abs_auroc']:.4f}",
            flush=True,
        )

        cal_vm = vm
        comp = val_comp
        if val_ood_s:
            vm_ood = evaluate_samples(model, tokenizer, val_ood_s, device, max_tokens=args.max_tokens)
            o16 = 0.5 * vm_ood["L16"]["auc"] + 0.3 * vm_ood["L16"]["r15"] + 0.2 * vm_ood["L16"]["abs_auroc"]
            o22 = 0.5 * vm_ood["L22"]["auc"] + 0.3 * vm_ood["L22"]["r15"] + 0.2 * vm_ood["L22"]["abs_auroc"]
            ood_comp = 0.45 * o16 + 0.55 * o22
            comp = 0.30 * val_comp + 0.70 * ood_comp
            cal_vm = vm_ood
            print(
                f"==> Ep {ep} VAL_OOD | L16: auc={vm_ood['L16']['auc']:.4f} r15={vm_ood['L16']['r15']*100:.1f}% r25={vm_ood['L16']['r25']*100:.1f}% abs={vm_ood['L16']['abs_auroc']:.4f} | "
                f"L22: auc={vm_ood['L22']['auc']:.4f} r15={vm_ood['L22']['r15']*100:.1f}% r25={vm_ood['L22']['r25']*100:.1f}% abs={vm_ood['L22']['abs_auroc']:.4f}",
                flush=True,
            )

        if comp > best_comp:
            best_comp = comp
            # Fit soft-only temperatures (T >= 1.0) & conservative expectile policies strictly on OOD val (when available)
            policies = {}
            for tag, h_mod in (("L16", model.heads_l16), ("L22", model.heads_l22)):
                st = cal_vm[tag]["_raw"]
                h_mod.cfg.abstain_temp = fit_temperature_soft_only(st["abs_logits"], [1.0 if x else 0.0 for x in st["is_negs"]])
                h_mod.cfg.risk_temp = fit_temperature_soft_only(st["risk_logits"], st["risk_labels"])
                policies[tag] = fit_expectile_safe_fold_policy(st["pol_feats"], st["pol_r25"], st["is_negs"], tau=0.88)
                print(
                    f"  [Calib {tag}] abs_T={h_mod.cfg.abstain_temp} risk_T={h_mod.cfg.risk_temp} "
                    f"safe_fold_rate={policies[tag]['val_safe_fold_rate']} safe_r25={policies[tag]['val_safe_fold_mean_r25']}",
                    flush=True,
                )

            best_dir = args.out_dir / "best_dual_lora"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.backbone.save_pretrained(best_dir / "lora_adapter")
            save_heads_checkpoint(model.heads_l16, best_dir / "heads_l16", extra_meta={"epoch": ep, "policy": policies["L16"]})
            save_heads_checkpoint(model.heads_l22, best_dir / "heads_l22", extra_meta={"epoch": ep, "policy": policies["L22"]})
            tokenizer.save_pretrained(best_dir)
            print(f"  Saved best dual-exit checkpoint to {best_dir}", flush=True)

    # Post-training strict zero-leakage report on heldout_31_eval.jsonl (NEVER touched above!)
    held_p = args.data_dir / "heldout_31_eval.jsonl"
    if held_p.is_file():
        print("\n=== RUNNING ZERO-LEAKAGE 31-CASE BROAD EVAL ===", flush=True)
        held_res = evaluate_heldout_fixture(model, tokenizer, held_p, device, max_tokens=8192)
        (args.out_dir / "heldout_31_report.json").write_text(json.dumps(held_res, indent=2), encoding="utf-8")
        for tag in ("L16", "L22"):
            print(f"\n--- Fovea-3B-{tag} (abstain_auroc={held_res[tag]['heldout_abstain_auroc']}) ---")
            for cat, m in held_res[tag]["summary"].items():
                print(f"  {cat:10s}: n={m['n']:2d} auc={m['auc']:.4f} r15={m['r15']*100:5.1f}% r25={m['r25']*100:5.1f}%")
            print("  NEG:", held_res[tag]["neg_rows"])


if __name__ == "__main__":
    main()
