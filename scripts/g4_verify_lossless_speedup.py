"""Strict end-to-end mathematical equivalence & throughput gate on real Nanbeige4.3-3B + LoRA + v5_hf.

Compares legacy B=1 baseline against every lossless acceleration mode on 16 real variable-length
`v5_hf` samples (one full `grad_accum=16` optimizer step):
  - Forward L16/L22 line-logit max & mean diff
  - Scalar total loss abs & rel diff
  - Post-backward gradient cosine similarity & relative L2 diff across ALL trainable LoRA + Head params
  - Real wall-clock throughput (s / 16 samples, speedup x) & peak GPU VRAM
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
try:
    from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
except ImportError:
    LoraConfig = get_peft_model = None  # type: ignore[assignment]
from transformers import AutoTokenizer

from data_factory.schema import load_jsonl
from fovea.heads import HeadConfig, SpotlightHeads, SpotlightLoss, cross_window_margin_loss
from scripts.train_lora import (
    FoveaDualExitModel,
    _apply_selective_grad_ckpt,
    _prepare_train_item,
    load_nanbeige_as_native_llama,
    pack_micro_batches,
)


def _set_zero_dropout(mod: nn.Module) -> None:
    for m in mod.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        elif isinstance(m, nn.MultiheadAttention):
            m.dropout = 0.0


def _build_model(
    base_model: str,
    device: torch.device,
    *,
    pooling_mode: str = "multi",
    budget_risk: bool = True,
    use_liger: bool = False,
    sdpa_backend: str = "auto",
    grad_ckpt_layers: int = 0,
    seed: int = 42,
    init_state: dict[str, torch.Tensor] | None = None,
) -> FoveaDualExitModel:
    torch.manual_seed(seed)
    backbone = load_nanbeige_as_native_llama(base_model, qlora=False, attn_implementation="sdpa", use_liger=use_liger).to(device)
    if grad_ckpt_layers != 0:
        if grad_ckpt_layers > 0:
            _apply_selective_grad_ckpt(backbone, grad_ckpt_layers)
        else:
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    backbone = get_peft_model(backbone, lora_cfg)
    if grad_ckpt_layers != 0 and hasattr(backbone, "enable_input_require_grads"):
        backbone.enable_input_require_grads()
    hsz = int(backbone.config.hidden_size)
    num_bb = 4 if budget_risk else 0
    h16 = SpotlightHeads(HeadConfig(hidden_size=hsz, attn_dim=0, d_model=256, num_heads=4, num_layers=2, dropout=0.0, layer_tag="L16", pooling_mode=pooling_mode, num_budget_bins=num_bb)).to(device)
    h22 = SpotlightHeads(HeadConfig(hidden_size=hsz, attn_dim=0, d_model=256, num_heads=4, num_layers=2, dropout=0.0, layer_tag="L22", pooling_mode=pooling_mode, num_budget_bins=num_bb)).to(device)
    model = FoveaDualExitModel(
        backbone, h16, h22,
        rms_norm_eps=float(getattr(backbone.config, "rms_norm_eps", 1e-5)),
        sdpa_backend=sdpa_backend,
    )
    _set_zero_dropout(model)
    if init_state is not None:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in init_state:
                    p.copy_(init_state[name].to(device=p.device, dtype=p.dtype))
    return model


def _run_one_group(
    model: FoveaDualExitModel,
    items: list,
    loss_fn: SpotlightLoss,
    device: torch.device,
    pad_id: int,
    *,
    micro_batch_tokens: int,
    pad_align: int,
    legacy_output_hidden: bool = False,
) -> dict:
    if legacy_output_hidden:
        orig_hook = model._l16_hook
        model._l16_hook = None
    else:
        orig_hook = model._l16_hook

    model.train()
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    mbs = pack_micro_batches(items, max_batch_tokens=micro_batch_tokens, max_batch_windows=8)
    logits_l16: dict[int, torch.Tensor] = {}
    logits_l22: dict[int, torch.Tensor] = {}
    total_loss_val = 0.0
    grad_accum = len(items)

    for mb in mbs:
        mb_wins = []
        pos_slots = []
        neg_slots = []
        for it in mb:
            pos_slots.append(len(mb_wins))
            mb_wins.append(it.window)
            if it.paired_neg_w is not None and it.local_gold:
                neg_slots.append(len(mb_wins))
                mb_wins.append(it.paired_neg_w)
            else:
                neg_slots.append(None)

        outs = model.forward_windows_batch(mb_wins, device, pad_token_id=pad_id, pad_align=pad_align)
        mb_losses = []
        for it, ps, ns in zip(mb, pos_slots, neg_slots):
            o16, o22 = outs[ps]
            logits_l16[it.step_i] = o16.line_logits.detach().float().cpu()
            logits_l22[it.step_i] = o22.line_logits.detach().float().cpu()
            w = it.window
            gmask = torch.zeros(w.line_end - w.line_start, device=device, dtype=torch.float32)
            if it.local_gold:
                gmask[it.local_gold] = 1.0
            l16, _ = loss_fn(o16, gmask, it.is_neg_w, train_risk=True, line_tok_lens=it.tok_lens, return_info=False)
            l22, _ = loss_fn(o22, gmask, it.is_neg_w, train_risk=True, line_tok_lens=it.tok_lens, return_info=False)
            reg = 1e-3 * (o16.line_logits.pow(2).mean() + o22.line_logits.pow(2).mean())
            loss_i = 0.45 * l16 + 0.55 * l22 + reg
            if ns is not None and it.paired_neg_w is not None and it.local_gold:
                o16_n, o22_n = outs[ns]
                nw = it.paired_neg_w
                gmask_n = torch.zeros(nw.line_end - nw.line_start, device=device, dtype=torch.float32)
                ln16, _ = loss_fn(o16_n, gmask_n, True, train_risk=False, return_info=False)
                ln22, _ = loss_fn(o22_n, gmask_n, True, train_risk=False, return_info=False)
                gold_idx_t = torch.tensor(it.local_gold, dtype=torch.long, device=device)
                xw16 = cross_window_margin_loss(o16.line_logits[gold_idx_t], o16_n.line_logits)
                xw22 = cross_window_margin_loss(o22.line_logits[gold_idx_t], o22_n.line_logits)
                loss_i = loss_i + 0.5 * (0.45 * (ln16 * 0.5 + xw16) + 0.55 * (ln22 * 0.5 + xw22))
            mb_losses.append(loss_i)
            total_loss_val += float(loss_i.detach().item())
        (torch.stack(mb_losses).sum() / grad_accum).backward()

    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    grads = {k: p.grad.detach().float().cpu() for k, p in model.named_parameters() if p.requires_grad and p.grad is not None}
    model._l16_hook = orig_hook
    return {
        "n_micro_batches": len(mbs),
        "sec": dt,
        "peak_alloc_gb": peak_alloc_gb,
        "peak_res_gb": peak_res_gb,
        "total_loss": total_loss_val,
        "logits_l16": logits_l16,
        "logits_l22": logits_l22,
        "grads": grads,
    }


def _compare(ref: dict, cand: dict) -> dict:
    l16_diffs = [(ref["logits_l16"][k] - cand["logits_l16"][k]).abs() for k in ref["logits_l16"]]
    l22_diffs = [(ref["logits_l22"][k] - cand["logits_l22"][k]).abs() for k in ref["logits_l22"]]
    l16_max = max(float(d.max().item()) for d in l16_diffs)
    l22_max = max(float(d.max().item()) for d in l22_diffs)
    l22_mean = float(torch.cat(l22_diffs).mean().item())

    assert set(ref["grads"].keys()) == set(cand["grads"].keys()), "Trainable grad keys mismatch!"
    dot = 0.0
    n_ref = 0.0
    n_cand = 0.0
    n_diff = 0.0
    max_gdiff = 0.0
    for k in ref["grads"]:
        gr = ref["grads"][k]
        gc_t = cand["grads"][k]
        d = (gr - gc_t).abs()
        max_gdiff = max(max_gdiff, float(d.max().item()))
        dot += float((gr * gc_t).sum().item())
        n_ref += float((gr * gr).sum().item())
        n_cand += float((gc_t * gc_t).sum().item())
        n_diff += float(((gr - gc_t) ** 2).sum().item())
    cos = dot / max((n_ref ** 0.5) * (n_cand ** 0.5), 1e-12)
    rel_l2 = (n_diff ** 0.5) / max(n_ref ** 0.5, 1e-12)
    loss_rel = abs(ref["total_loss"] - cand["total_loss"]) / max(abs(ref["total_loss"]), 1e-9)
    return {
        "n_micro_batches": cand["n_micro_batches"],
        "sec": round(cand["sec"], 3),
        "speedup_x": round(ref["sec"] / max(cand["sec"], 1e-6), 2),
        "peak_alloc_gb": round(cand["peak_alloc_gb"], 2),
        "peak_res_gb": round(cand["peak_res_gb"], 2),
        "loss_abs_diff": round(abs(ref["total_loss"] - cand["total_loss"]), 6),
        "loss_rel_diff": round(loss_rel, 6),
        "l16_logit_max_diff": round(l16_max, 5),
        "l22_logit_max_diff": round(l22_max, 5),
        "l22_logit_mean_diff": round(l22_mean, 5),
        "grad_cos_sim": round(cos, 6),
        "grad_rel_l2": round(rel_l2, 6),
        "grad_max_diff": round(max_gdiff, 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Nanbeige/Nanbeige4.3-3B")
    ap.add_argument("--data-dir", type=Path, default=Path("/content/fovea/data/v5_hf"))
    ap.add_argument("--n-samples", type=int, default=32, help="32 = 2 grad_accum groups (group 1 warmup, group 2 timed+checked)")
    ap.add_argument("--cross-window", action="store_true")
    ap.add_argument("--test-liger", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("/content/results/lossless_parity_report.json"))
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)

    samples = load_jsonl(args.data_dir / "train.jsonl")
    rng = random.Random(42)
    rng.shuffle(samples)
    chosen = samples[: args.n_samples]
    items_all = [
        _prepare_train_item(i + 1, s, True, 1000 + i, tokenizer, 8192, args.cross_window)
        for i, s in enumerate(chosen)
    ]
    warm_items = items_all[:16]
    test_items = items_all[16:32]
    print(
        f"Prepared 16+16 real v5_hf samples (cross_window={args.cross_window}) | "
        f"test lens={[it.max_tok_len for it in test_items]}",
        flush=True,
    )

    loss_fn = SpotlightLoss(abstain_label_smooth=0.05, pos_weight_mult=1.0, pos_weight_cap=2.5)

    # Build reference model & snapshot exact initial trainable weights so every arm starts identically
    print("\n[1/4] Reference: Legacy B=1 (output_hidden_states=True, pad_align=1, sdpa=auto)", flush=True)
    base_ckpt_layers = -1 if args.cross_window else 0
    model = _build_model(args.base_model, device, sdpa_backend="auto", grad_ckpt_layers=base_ckpt_layers)
    init_state = {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}

    _ = _run_one_group(model, warm_items, loss_fn, device, pad_id, micro_batch_tokens=0, pad_align=1, legacy_output_hidden=True)
    ref = _run_one_group(model, test_items, loss_fn, device, pad_id, micro_batch_tokens=0, pad_align=1, legacy_output_hidden=True)
    print(f"  REF: {ref['sec']:.3f}s ({ref['n_micro_batches']} passes) | peak={ref['peak_alloc_gb']:.2f}G/{ref['peak_res_gb']:.2f}G | loss={ref['total_loss']:.5f}", flush=True)

    report = {
        "cross_window": args.cross_window,
        "test_lens": [it.max_tok_len for it in test_items],
        "ref_legacy_b1": {
            "n_micro_batches": ref["n_micro_batches"],
            "sec": round(ref["sec"], 3),
            "peak_alloc_gb": round(ref["peak_alloc_gb"], 2),
            "peak_res_gb": round(ref["peak_res_gb"], 2),
            "total_loss": round(ref["total_loss"], 6),
        },
        "arms": {},
    }

    # Test 1: Batched + Hook + 64-align + auto SDPA (same model instance, exact same weights!)
    for tag, mbt, align, sdpa in [
        ("batch12k_hook_align64_auto", 12288, 64, "auto"),
        ("batch12k_hook_align64_cudnn", 12288, 64, "cudnn"),
        ("batch12k_hook_align64_flash", 12288, 64, "flash"),
    ]:
        print(f"\n[Testing] {tag} ...", flush=True)
        model.sdpa_backend = sdpa
        _ = _run_one_group(model, warm_items, loss_fn, device, pad_id, micro_batch_tokens=mbt, pad_align=align)
        cand = _run_one_group(model, test_items, loss_fn, device, pad_id, micro_batch_tokens=mbt, pad_align=align)
        cmp = _compare(ref, cand)
        report["arms"][tag] = cmp
        print(" ", json.dumps(cmp), flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    if args.test_liger:
        print("\n[Testing] batch12k_hook_align64_cudnn_liger ...", flush=True)
        try:
            m_liger = _build_model(
                args.base_model, device, use_liger=True, sdpa_backend="cudnn",
                grad_ckpt_layers=(10 if args.cross_window else 0),
                init_state=init_state,
            )
            _ = _run_one_group(m_liger, warm_items, loss_fn, device, pad_id, micro_batch_tokens=12288, pad_align=64)
            cand = _run_one_group(m_liger, test_items, loss_fn, device, pad_id, micro_batch_tokens=12288, pad_align=64)
            cmp = _compare(ref, cand)
            report["arms"]["batch12k_hook_align64_cudnn_liger"] = cmp
            print(" ", json.dumps(cmp), flush=True)
            del m_liger
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            report["arms"]["batch12k_hook_align64_cudnn_liger"] = {"error": f"{type(e).__name__}: {e}"}
            print(f"  LIGER_ERROR: {type(e).__name__}: {e}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== FULL PARITY REPORT WRITTEN ===", args.out, flush=True)


if __name__ == "__main__":
    main()
