#!/usr/bin/env python3
"""Fovea Clean Pure-Causal Zero-CRF Trainer, GradCache Cross-Window Optimizer & PTQ W8A8/NF4 Exporter.

Key invariants (enforced programmatically at Step 0):
  - 100% pure-causal standard GQA backbone by default (`--bidir-from-layer 0`)
  - Zero 2-State CRF, zero global `pos_w` bias: `PerSampleBalancedFocal (gamma=2.0)` + 4-dim cognitive BCE
  - 100% train/inference alignment: `expand_long_lines()` enabled during training & evaluation
  - Exact 10-line GradCache `cross_window_margin`: NEVER silently dropped when `2 * win_len > micro_batch_tokens`
  - Step-0 trainability & non-zero gradient assertion across both LoRA backbone and FP32 head
  - Zero-QAT pure PTQ `int8_w8a8` (`MiniCPM5-1B ≈ 690 MB`) and `nf4_packed` (`3B`) export with strict parity gates
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, LlamaModel

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.schema import FoveaSample, load_jsonl
from fovea.bundle import (
    MANIFEST_FILENAME,
    load_policy_from_bundle,
    load_v1_head_from_bundle,
    pack_hf_model_to_bundle_bnb_int8,
    pack_hf_model_to_bundle_bnb_nf4,
    pack_hf_model_to_bundle_v1,
    pack_hf_model_to_bundle_w8a8,
    save_v1_heads_safetensors,
    write_bundle_sha256sums,
)
from fovea.metrics import abstain_auroc, recall_at_frac, roc_auc_score
from fovea.nf4_engine import load_fovea_engine
from fovea.prompt import build_sandwich_windows, expand_long_lines
from fovea.runtime import configure_bidirectional_layers
from fovea.v1 import (
    AuxLayerCapture,
    FoveaV1Head,
    FoveaV1HeadConfig,
    FoveaV1Loss,
    FoveaV1Output,
    bounded_xwin_penalty_np,
    extract_universal_layout_feats,
    fit_exists_temperature,
)
from scripts.train_lora import _apply_selective_grad_ckpt, load_nanbeige_as_native_llama


BIDIR_PACK_MAX_LEN = 1536
_LAYER_IDX_RE = re.compile(r"\blayers\.(\d+)\.")
_BIDIR_LORA_PROJS: tuple[tuple[str, str], ...] = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
)


def _can_pack_windows(
    cur_min_l: int,
    cur_max_l: int,
    cur_n_wins: int,
    add_lens: list[int],
    *,
    max_pack_wins: int,
    pack_budget: int,
    bidir_from_layer: int,
    ratio_tol: float,
    pad_slack: int,
    align_64: bool = False,
) -> bool:
    """Decide whether `add_lens` can safely join the current micro-batch.

    When `bidir_from_layer > 0`, unequal sequence lengths require `bidir_pad_mask`, which disables
    `enable_gqa=True` and FlashAttention in `transformers` SDPA (2.23x slower at 4K on MiniCPM5 16Q/2KV).
    We therefore only pack unequal-length bidir batches for short windows (`<= BIDIR_PACK_MAX_LEN`) under
    a tight tolerance, while equal-length batches and long `bsz=1` windows keep `bidir_pad_mask=None`.
    """
    nw_next = cur_n_wins + len(add_lens)
    if nw_next > max_pack_wins:
        return False
    nm = max(cur_max_l, *add_lens)
    next_min = min(cur_min_l, *add_lens)
    if bidir_from_layer > 0:
        if nm == next_min:
            return nw_next * nm <= pack_budget
        if nm > BIDIR_PACK_MAX_LEN:
            return False
        eff_nm = ((nm + 63) // 64) * 64 if align_64 else nm
        return nw_next * eff_nm <= pack_budget and nm <= int(next_min * 1.15) + 32
    eff_nm = ((nm + 63) // 64) * 64 if align_64 else nm
    return nw_next * eff_nm <= pack_budget and nm <= int(next_min * ratio_tol) + pad_slack


def _should_split_multi_window_doc(
    dw_lens: list[int],
    *,
    eff_doc_budget: int,
    bidir_from_layer: int,
) -> bool:
    """Return True when a multi-window doc (`len >= 2`) must split via GradCache / bsz=1 instead of batching.

    Prevents single multi-window docs with unequal lengths > `BIDIR_PACK_MAX_LEN` from bypassing
    `_can_pack_windows` and triggering slow 4D `bidir_pad_mask` (disabling FlashAttention & GQA).
    """
    if len(dw_lens) < 2:
        return False
    dw_max_l = max(dw_lens)
    dw_max_aligned = ((dw_max_l + 63) // 64) * 64
    if len(dw_lens) * dw_max_aligned > eff_doc_budget:
        return True
    if bidir_from_layer > 0 and min(dw_lens) != dw_max_l and dw_max_l > BIDIR_PACK_MAX_LEN:
        return True
    return False


def _assert_bidir_grad_ckpt_transformers_version(
    bidir_from_layer: int,
    uses_grad_ckpt: bool,
    version_str: str | None = None,
) -> None:
    """Fail fast if `bidir_from_layer > 0` + gradient checkpointing runs under `transformers < 5.6`.

    `transformers 4.x` wraps `GradientCheckpointingLayer.__call__`, re-running forward pre-hooks during
    backward recomputation after `finally: self._bidir_pad_mask = None`; `transformers >= 5.6` wraps
    `forward` cleanly (and `MiniCPM5-1B` itself requires `transformers >= 5.6`).
    """
    if bidir_from_layer <= 0 or not uses_grad_ckpt:
        return
    if version_str is None:
        import transformers

        version_str = str(getattr(transformers, "__version__", "0.0"))
    m = re.match(r"^\s*(\d+)\.(\d+)", version_str)
    ver = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    if ver < (5, 6):
        raise RuntimeError(
            f"bidir_from_layer={bidir_from_layer} with gradient checkpointing requires transformers >= 5.6 "
            f"(found {version_str!r}); transformers 4.x re-runs forward pre-hooks during backward recomputation."
        )


def build_lora_config(args: argparse.Namespace, num_layers: int) -> Any:
    """Build PEFT `LoraConfig`, supporting higher rank and unfrozen RMSNorms on bidir layers."""
    from peft import LoraConfig

    bidir_from = int(getattr(args, "bidir_from_layer", 0))
    bidir_r = int(getattr(args, "bidir_lora_r", 0))
    bidir_alpha = int(getattr(args, "bidir_lora_alpha", 0))
    bidir_lr_mult = float(getattr(args, "bidir_lr_mult", 1.0))
    unfreeze_norms = bool(getattr(args, "bidir_unfreeze_norms", False))

    if bidir_from < 0 or bidir_from > num_layers:
        raise ValueError(f"--bidir-from-layer {bidir_from} out of range [0, {num_layers}]")
    if bidir_lr_mult <= 0.0:
        raise ValueError(f"--bidir-lr-mult must be > 0, got {bidir_lr_mult}")
    if (bidir_r > 0 or bidir_alpha > 0 or unfreeze_norms or bidir_lr_mult != 1.0) and bidir_from <= 0:
        raise ValueError(
            "--bidir-lora-r, --bidir-lora-alpha, --bidir-lr-mult != 1.0, and --bidir-unfreeze-norms "
            "require --bidir-from-layer > 0"
        )
    if bidir_alpha > 0 and bidir_r <= 0:
        raise ValueError("--bidir-lora-alpha requires --bidir-lora-r > 0")

    rank_pattern: dict[str, int] = {}
    alpha_pattern: dict[str, int] = {}
    modules_to_save: list[str] = []
    if bidir_from > 0:
        bidir_idxs = range(bidir_from - 1, num_layers)
        if bidir_r > 0:
            eff_alpha = bidir_alpha if bidir_alpha > 0 else 2 * bidir_r
            for li in bidir_idxs:
                for sub, proj in _BIDIR_LORA_PROJS:
                    key = f"layers.{li}.{sub}.{proj}"
                    rank_pattern[key] = bidir_r
                    alpha_pattern[key] = eff_alpha
        if unfreeze_norms:
            for li in bidir_idxs:
                modules_to_save.append(f"layers.{li}.input_layernorm")
                modules_to_save.append(f"layers.{li}.post_attention_layernorm")

    return LoraConfig(
        r=int(args.lora_r),
        lora_alpha=int(args.lora_alpha),
        lora_dropout=float(args.lora_dropout),
        bias="none",
        target_modules=[p for _, p in _BIDIR_LORA_PROJS],
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
        modules_to_save=modules_to_save or None,
    )


def prepare_bidir_unfrozen_norms(
    peft_backbone: nn.Module,
    bidir_from_layer: int,
    num_layers: int,
    *,
    native_rmsnorm_cls: type[nn.Module] | None = None,
) -> list[nn.Parameter]:
    """Keep unfrozen bidir RMSNorms in FP32 master weights (prevents BF16 AdamW ULP stalling) and cast output back.

    If `--use-liger` replaced `LlamaRMSNorm` with `LigerRMSNorm`, swaps ONLY the active `modules_to_save`
    norms back to native `LlamaRMSNorm` so FP32 weights never trigger mixed-dtype Triton kernel errors.
    """
    if bidir_from_layer <= 0:
        return []
    cur: Any = peft_backbone
    layers = None
    for _ in range(6):
        if hasattr(cur, "layers"):
            layers = cur.layers
            break
        if hasattr(cur, "model"):
            cur = cur.model
        elif hasattr(cur, "base_model"):
            cur = cur.base_model
        else:
            break
    if layers is None:
        raise RuntimeError("Could not locate decoder layers on PEFT backbone for bidir norm setup")

    norm_ps: list[nn.Parameter] = []
    for li in range(bidir_from_layer - 1, num_layers):
        lay = layers[li]
        for attr in ("input_layernorm", "post_attention_layernorm"):
            wrap = getattr(lay, attr)
            if not (hasattr(wrap, "modules_to_save") and "default" in wrap.modules_to_save):
                raise RuntimeError(f"Expected PEFT modules_to_save['default'] on layers.{li}.{attr}")
            active = wrap.modules_to_save["default"]
            if native_rmsnorm_cls is not None and not isinstance(active, native_rmsnorm_cls):
                w = active.weight.detach()
                eps = float(getattr(active, "variance_epsilon", getattr(active, "eps", 1e-6)))
                fresh = native_rmsnorm_cls(int(w.shape[0]), eps=eps).to(device=w.device, dtype=torch.float32)
                with torch.no_grad():
                    fresh.weight.copy_(w.to(dtype=torch.float32))
                wrap.modules_to_save["default"] = fresh
                active = fresh
            else:
                active.to(dtype=torch.float32)
            active.weight.requires_grad_(True)
            active.register_forward_hook(lambda _mod, inp, out: out.to(inp[0].dtype))
            norm_ps.append(active.weight)
    return norm_ps


def build_optimizer_param_groups(
    model: FoveaV1TrainModel,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[nn.Parameter], list[nn.Parameter]]:
    """Split trainable backbone & head params cleanly by decay and optional bidir LR multiplier."""
    bidir_from = int(getattr(args, "bidir_from_layer", 0))
    bidir_lr_mult = float(getattr(args, "bidir_lr_mult", 1.0))
    lr_lora = float(args.lr_lora)
    lr_bidir = lr_lora * bidir_lr_mult
    wd_bb = float(args.weight_decay)

    causal_decay: list[nn.Parameter] = []
    causal_nodecay: list[nn.Parameter] = []
    bidir_decay: list[nn.Parameter] = []
    bidir_nodecay: list[nn.Parameter] = []
    backbone_ps: list[nn.Parameter] = []
    for name, p in model.backbone.named_parameters():
        if not p.requires_grad:
            continue
        backbone_ps.append(p)
        m = _LAYER_IDX_RE.search(name)
        is_bidir = bool(bidir_from > 0 and m is not None and (int(m.group(1)) + 1) >= bidir_from)
        if is_bidir:
            (bidir_decay if p.ndim >= 2 else bidir_nodecay).append(p)
        else:
            (causal_decay if p.ndim >= 2 else causal_nodecay).append(p)

    head_ps = [p for p in model.head.parameters() if p.requires_grad]
    head_decay = [p for p in head_ps if p.ndim >= 2]
    head_nodecay = [p for p in head_ps if p.ndim < 2]

    groups: list[dict[str, Any]] = []
    for ps, lr_g, wd_g in (
        (causal_decay, lr_lora, wd_bb),
        (causal_nodecay, lr_lora, 0.0),
        (bidir_decay, lr_bidir, wd_bb),
        (bidir_nodecay, lr_bidir, 0.0),
        (head_decay, float(args.lr_heads), float(args.head_weight_decay)),
        (head_nodecay, float(args.lr_heads), 0.0),
    ):
        if ps:
            groups.append({"params": ps, "lr": lr_g, "weight_decay": wd_g})
    return groups, backbone_ps, head_ps


class FoveaV1TrainModel(nn.Module):
    """Pure-causal (or optional late-bidir) single-exit LlamaModel + zero-CRF FoveaV1Head."""

    def __init__(self, backbone: nn.Module, head: FoveaV1Head, bidir_from_layer: int = 0) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.bidir_from_layer = int(bidir_from_layer)
        self._bidir_pad_mask: torch.Tensor | None = None
        self._bidir_hooks: list[Any] = []
        self._aux_capture: AuxLayerCapture | None = (
            AuxLayerCapture(backbone, head.cfg.aux_layers) if head.cfg.aux_layers else None
        )
        if self.bidir_from_layer > 0:
            for lay in configure_bidirectional_layers(backbone, self.bidir_from_layer):
                def _inject(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
                    if self._bidir_pad_mask is not None:
                        kwargs = dict(kwargs)
                        kwargs["attention_mask"] = self._bidir_pad_mask
                        return args, kwargs
                    return None

                self._bidir_hooks.append(lay.register_forward_pre_hook(_inject, with_kwargs=True))

    def forward_windows_batch(
        self,
        windows: list[Any],
        layout_list: list[np.ndarray],
        device: torch.device,
        *,
        pad_token_id: int = 0,
        pad_align: int = 64,
    ) -> list[FoveaV1Output]:
        bsz = len(windows)
        if bsz == 0:
            return []
        lens = [len(w.input_ids) for w in windows]
        max_l = max(lens)
        has_unequal = any(l < max_l for l in lens)
        # Never inject artificial padding into equal-length bidir batches (preserves bidir_pad_mask=None + Flash/GQA).
        if bsz > 1 and device.type == "cuda" and pad_align > 1 and (self.bidir_from_layer == 0 or has_unequal):
            max_l = ((max_l + pad_align - 1) // pad_align) * pad_align

        if bsz == 1:
            ids = torch.tensor([windows[0].input_ids], dtype=torch.long, device=device)
            bidir_pad_mask = None
        else:
            ids_cpu = torch.full((bsz, max_l), int(pad_token_id), dtype=torch.long)
            for b, w in enumerate(windows):
                ids_cpu[b, : lens[b]] = torch.tensor(w.input_ids, dtype=torch.long)
            ids = ids_cpu.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else ids_cpu.to(device)
            bidir_pad_mask = None
            if self.bidir_from_layer > 0 and any(l < max_l for l in lens):
                lens_t = torch.tensor(lens, dtype=torch.long, device=device)
                bidir_pad_mask = (torch.arange(max_l, device=device).unsqueeze(0) < lens_t.unsqueeze(1)).unsqueeze(1).unsqueeze(2)

        self._bidir_pad_mask = bidir_pad_mask
        use_bf16_ac = device.type == "cuda" and torch.cuda.is_bf16_supported()
        aux_batches = None
        if self._aux_capture is not None:
            self._aux_capture.begin()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_ac):
                hs_batch = self.backbone(input_ids=ids, use_cache=False, output_hidden_states=False).last_hidden_state
            if self._aux_capture is not None:
                aux_batches = self._aux_capture.end()
        finally:
            self._bidir_pad_mask = None
            if self._aux_capture is not None:
                self._aux_capture.active = False
                self._aux_capture.captured.clear()

        outs: list[FoveaV1Output] = []
        for b, (w, lf) in enumerate(zip(windows, layout_list)):
            hs_seq = hs_batch[b, : lens[b]]
            aux_seq = [ab[b, : lens[b]] for ab in aux_batches] if aux_batches else None
            lf_t = torch.from_numpy(lf).to(device) if self.head.cfg.struct_dim > 0 else None
            outs.append(
                self.head.forward_from_sequence(
                    hs_seq,
                    w.line_end_pos,
                    w.line_rel_toks,
                    w.doc_start,
                    w.dec_pos,
                    layout_feats=lf_t,
                    aux_hs_seq=aux_seq,
                    query_start=w.query_start,
                    query_end=w.query_end,
                    window_idx=w.window_idx,
                    total_windows=w.total_windows,
                    doc_n_lines=w.doc_n_lines,
                    line_start=w.line_start,
                )
            )
        return outs


def _expand_sample_aligned(
    s: FoveaSample,
    *,
    max_line_chars: int = 1200,
    max_chunks_per_line: int = 16,
) -> tuple[list[str], set[int], list[int] | None]:
    """Expand oversized lines identically to inference so train & inference see 100% identical tokens."""
    work_lines, line_map = expand_long_lines(
        s.lines, max_line_chars=max_line_chars, max_chunks_per_line=max_chunks_per_line
    )
    orig_gold = {int(g) for g in s.gold_lines if 0 <= int(g) < len(s.lines)}
    if line_map is None:
        return work_lines, orig_gold, None
    exp_gold = {vi for vi, oi in enumerate(line_map) if oi in orig_gold}
    return work_lines, exp_gold, line_map


def _extract_cognitive_targets(s: FoveaSample) -> tuple[float | None, float | None]:
    """Read optional `(is_closed, conflict_or_override)` targets from `s.meta['cognitive']`."""
    meta = s.meta or {}
    cog = meta.get("cognitive") or {}
    is_closed = float(cog["is_closed"]) if "is_closed" in cog and cog["is_closed"] is not None else None
    if "conflict_or_override" in cog and cog["conflict_or_override"] is not None:
        cf = float(cog["conflict_or_override"])
    elif ("override_risk" in cog and cog["override_risk"] is not None) or ("has_conflict" in cog and cog["has_conflict"] is not None):
        cf = float(max(float(cog.get("override_risk") or 0.0), float(cog.get("has_conflict") or 0.0)))
    else:
        cf = None
    return is_closed, cf


def _sample_has_line_labels(s: FoveaSample) -> bool:
    meta = s.meta or {}
    if "has_line_labels" in meta and meta["has_line_labels"] is not None:
        return bool(meta["has_line_labels"])
    return True


_PRETOK_TOKENIZER: Any = None
_PRETOK_MAX_TOKENS: int = 8192
_PRETOK_INCLUDE_BM25: bool = False


def _init_pretok_worker(base_model: str, max_tokens: int, include_bm25: bool = False) -> None:
    global _PRETOK_TOKENIZER, _PRETOK_MAX_TOKENS, _PRETOK_INCLUDE_BM25
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _PRETOK_TOKENIZER = AutoTokenizer.from_pretrained(base_model, use_fast=True, trust_remote_code=True)
    _PRETOK_MAX_TOKENS = int(max_tokens)
    _PRETOK_INCLUDE_BM25 = bool(include_bm25)


def _pretok_train_one(
    s: FoveaSample,
) -> tuple[list[tuple[Any, np.ndarray, np.ndarray, bool, tuple[float | None, float | None], bool]], list[int], list[int]] | None:
    if not s.lines:
        return None
    work_lines, gs, _ = _expand_sample_aligned(s)
    hist = str((s.meta or {}).get("history") or "")
    wins = build_sandwich_windows(s.query, work_lines, _PRETOK_TOKENIZER, source=s.source, history=hist, max_tokens=_PRETOK_MAX_TOKENS)
    if not wins:
        return None
    all_lf = extract_universal_layout_feats(work_lines, query=s.query, include_bm25=_PRETOK_INCLUDE_BM25)
    cog_t = _extract_cognitive_targets(s)
    has_ll = _sample_has_line_labels(s)
    is_unclosed_doc = (not s.is_negative) and (cog_t[0] is not None) and (cog_t[0] < 0.5)
    is_doc_only = (not s.is_negative) and (not has_ll)
    entries = []
    pos_idx: list[int] = []
    neg_idx: list[int] = []
    for wi, w in enumerate(wins):
        n_w = w.line_end - w.line_start
        y_w = np.zeros(n_w, dtype=np.float32)
        has_gold = False
        for g in gs:
            if w.line_start <= g < w.line_end:
                y_w[g - w.line_start] = 1.0
                has_gold = True
        is_neg_w = bool(s.is_negative or ((not is_unclosed_doc) and (not is_doc_only) and y_w.sum() < 0.5))
        # M-M4: Negative windows inside a positive multi-window doc NEVER inherit `conflict_or_override=1.0`!
        w_cog = (cog_t[0], 0.0 if cog_t[1] is not None else None) if (is_neg_w and not s.is_negative) else cog_t
        lf = all_lf[w.line_start : w.line_end].copy()
        entries.append((w, lf, y_w, is_neg_w, w_cog, has_ll))
        if has_gold:
            pos_idx.append(wi)
        else:
            neg_idx.append(wi)
    return (entries, pos_idx, neg_idx)


def _pretok_val_one(
    s: FoveaSample,
) -> tuple[FoveaSample, list[Any], list[np.ndarray], list[int] | None, set[int]] | None:
    if not s.lines:
        return None
    work_lines, exp_gold, line_map = _expand_sample_aligned(s)
    hist = str((s.meta or {}).get("history") or "")
    wins = build_sandwich_windows(s.query, work_lines, _PRETOK_TOKENIZER, source=s.source, history=hist, max_tokens=_PRETOK_MAX_TOKENS)
    if not wins:
        return None
    all_lf = extract_universal_layout_feats(work_lines, query=s.query, include_bm25=_PRETOK_INCLUDE_BM25)
    lfs = [all_lf[w.line_start : w.line_end].copy() for w in wins]
    return (s, wins, lfs, line_map, exp_gold)


def _prep_sample_windows(
    samples: list[FoveaSample],
    tokenizer: Any,
    max_tokens: int,
    *,
    include_bm25: bool = False,
) -> list[tuple[FoveaSample, list[Any], list[np.ndarray], list[int] | None, set[int]]]:
    prepped = []
    for s in samples:
        if not s.lines:
            continue
        work_lines, exp_gold, line_map = _expand_sample_aligned(s)
        hist = str((s.meta or {}).get("history") or "")
        wins = build_sandwich_windows(s.query, work_lines, tokenizer, source=s.source, history=hist, max_tokens=max_tokens)
        if not wins:
            continue
        all_lf = extract_universal_layout_feats(work_lines, query=s.query, include_bm25=include_bm25)
        lfs = [all_lf[w.line_start : w.line_end] for w in wins]
        prepped.append((s, wins, lfs, line_map, exp_gold))
    return prepped


def _pretokenize_datasets(
    train_samples: list[FoveaSample],
    val_samples: list[FoveaSample],
    base_model: str,
    max_tokens: int,
    workers: int,
    *,
    include_bm25: bool = False,
) -> tuple[list[Any], list[tuple[FoveaSample, list[Any], list[np.ndarray], list[int] | None, set[int]]]]:
    """Pre-tokenize train & val ONCE before GPU training (100% lossless, preserves per-epoch window sampling)."""
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, initializer=_init_pretok_worker, initargs=(base_model, max_tokens, include_bm25)) as pool:
        tr_raw = pool.map(_pretok_train_one, train_samples, chunksize=32)
        va_raw = pool.map(_pretok_val_one, val_samples, chunksize=16)
    tr_prepped = [x for x in tr_raw if x is not None]
    va_prepped = [x for x in va_raw if x is not None]
    n_tr_wins = sum(len(x[0]) for x in tr_prepped)
    print(
        f"Pre-tokenized {len(tr_prepped)} train docs ({n_tr_wins} windows) + {len(va_prepped)} val docs "
        f"in {time.perf_counter() - t0:.1f}s ({workers} workers)",
        flush=True,
    )
    return tr_prepped, va_prepped


def _sync_dir_backup(src: Path, backup_root: Path | None) -> None:
    if backup_root is None or not src.exists():
        return
    try:
        backup_root.mkdir(parents=True, exist_ok=True)
        dst = backup_root / src.name
        if dst.exists() and src.resolve() == dst.resolve():
            return
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
            # Atomic per-file replacement, copying manifest last so partial writes never look complete.
            files = sorted((p for p in src.rglob("*") if p.is_file()), key=lambda p: (p.name == MANIFEST_FILENAME, str(p)))
            for f in files:
                rel = f.relative_to(src)
                df = dst / rel
                df.parent.mkdir(parents=True, exist_ok=True)
                tmp = df.with_suffix(df.suffix + ".tmp")
                shutil.copy2(f, tmp)
                os.replace(tmp, df)
        else:
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
    except Exception as exc:
        print(f"[backup-warn] failed syncing {src.name} -> {backup_root}: {exc}", flush=True)


@torch.no_grad()
def evaluate_v1(
    model: FoveaV1TrainModel,
    prepped: list[tuple[FoveaSample, list[Any], list[np.ndarray], list[int] | None, set[int]]],
    device: torch.device,
    *,
    pad_token_id: int = 0,
    batch_tokens: int = 32768,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    flat_jobs: list[tuple[int, int, Any, np.ndarray]] = []
    for si, (_s, wins, lfs, _lm, _eg) in enumerate(prepped):
        for wi, (w, lf) in enumerate(zip(wins, lfs)):
            flat_jobs.append((si, wi, w, lf))
    flat_jobs.sort(key=lambda x: len(x[2].input_ids))

    per_doc_wins: list[list[tuple[int, Any, np.ndarray, float, dict[str, float]]]] = [[] for _ in prepped]
    i = 0
    n_jobs = len(flat_jobs)
    while i < n_jobs:
        batch = [flat_jobs[i]]
        min_l = len(flat_jobs[i][2].input_ids)
        max_l = min_l
        j = i + 1
        while j < n_jobs and len(batch) < 12:
            cl = len(flat_jobs[j][2].input_ids)
            if _can_pack_windows(
                min_l,
                max_l,
                len(batch),
                [cl],
                max_pack_wins=12,
                pack_budget=batch_tokens,
                bidir_from_layer=model.bidir_from_layer,
                ratio_tol=1.5,
                pad_slack=64,
                align_64=False,
            ):
                batch.append(flat_jobs[j])
                max_l = max(max_l, cl)
                min_l = min(min_l, cl)
                j += 1
            else:
                break
        outs = model.forward_windows_batch(
            [x[2] for x in batch],
            [x[3] for x in batch],
            device,
            pad_token_id=pad_token_id,
        )
        for (si, wi, w, _), o in zip(batch, outs):
            per_doc_wins[si].append((wi, w, o.line_logits.detach().cpu().numpy(), float(o.exists_logit.item()), o.cognitive_probs_dict()))
        i = j

    aucs, r15s, r25s, f1s, neg_emp = [], [], [], [], []
    sw_aucs, mw_aucs, sw_r15s, mw_r15s = [], [], [], []
    abs_scores, is_neg_flags = [], []
    closed_y, closed_p = [], []
    conflict_y, conflict_p = [], []
    details: list[dict[str, Any]] = []

    for si, (s, wins, _lfs, line_map, exp_gold) in enumerate(prepped):
        n_work = wins[-1].doc_n_lines or len(s.lines)
        pass_logits = np.full(n_work, -1e9, dtype=np.float32)
        fb_logits = np.full(n_work, -1e9, dtype=np.float32)
        interior = np.zeros(n_work, dtype=np.bool_)
        w_items = sorted(per_doc_wins[si], key=lambda x: x[0])
        n_wins = len(wins)
        win_ex_logits = [it[3] for it in w_items]
        use_bounded_xwin = int(getattr(model.head.cfg, "arch_version", 1)) >= 2
        e_max_logit = max(win_ex_logits) if win_ex_logits else -10.0
        sp_max = bounded_xwin_penalty_np(e_max_logit) if use_bounded_xwin else float(np.logaddexp(0.0, -e_max_logit))
        for wi, w, u_np, e_w_logit, _cog in w_items:
            sp_w = bounded_xwin_penalty_np(e_w_logit) if use_bounded_xwin else float(np.logaddexp(0.0, -e_w_logit))
            delta_w = max(0.0, sp_w - sp_max) if n_wins > 1 else 0.0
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

        if line_map is not None:
            orig_lg = np.full(len(s.lines), -1e9, dtype=np.float32)
            np.maximum.at(orig_lg, np.asarray(line_map, dtype=np.int64), pass_logits)
            scores = orig_lg
        else:
            scores = pass_logits

        cog_t = _extract_cognitive_targets(s)
        has_ll = _sample_has_line_labels(s)
        g = {int(k) for k in s.gold_lines if 0 <= int(k) < len(s.lines) and s.lines[int(k)].strip()}
        is_uncompressible = (not s.is_negative) and (cog_t[0] is not None) and (cog_t[0] < 0.5)
        is_doc_only = (not s.is_negative) and (not has_ll)
        # M-B3: NEVER invert uncompressible (`is_closed=0`) or doc-level-only (`has_line_labels=False`) docs into `is_neg=True`!
        is_neg = bool(s.is_negative or ((not is_uncompressible) and (not is_doc_only) and not g))

        max_ex = max(win_ex_logits) if win_ex_logits else -10.0
        ab_p = 1.0 - (1.0 / (1.0 + math.exp(-max(min(max_ex, 30.0), -30.0))))
        abs_scores.append(ab_p)
        is_neg_flags.append(is_neg)

        # Conservative doc-level cognitive aggregation matching inference engine
        best_wi = max(range(len(w_items)), key=lambda idx_i: w_items[idx_i][3]) if w_items else 0
        pos_cogs = [it[4] for it in w_items if it[4]["exists"] >= 0.50] or ([w_items[best_wi][4]] if w_items else [])
        doc_cog = {
            "exists": max((it[4]["exists"] for it in w_items), default=0.0),
            "is_closed": min((c["is_closed"] for c in pos_cogs), default=0.5),
            "conflict_or_override": max((c["conflict_or_override"] for c in pos_cogs), default=0.0),
        }
        if cog_t[0] is not None and not is_neg:
            closed_y.append(1 if cog_t[0] >= 0.5 else 0)
            closed_p.append(doc_cog["is_closed"])
        if cog_t[1] is not None and not is_neg:
            conflict_y.append(1 if cog_t[1] >= 0.5 else 0)
            conflict_p.append(doc_cog["conflict_or_override"])

        pred = set() if ab_p >= 0.50 else set(np.where(scores >= 0.0)[0].tolist())
        if is_neg:
            neg_emp.append(1.0 if not pred else 0.0)
        elif (not is_uncompressible) and has_ll and g:
            y_bin = np.zeros(len(s.lines), dtype=np.int32)
            for k in g:
                y_bin[k] = 1
            if 0 < y_bin.sum() < len(y_bin):
                a_val = roc_auc_score(y_bin, scores)
                aucs.append(a_val)
                if n_wins <= 1:
                    sw_aucs.append(a_val)
                else:
                    mw_aucs.append(a_val)
            r15_val = recall_at_frac(scores, g, 0.15)
            r15s.append(r15_val)
            if n_wins <= 1:
                sw_r15s.append(r15_val)
            else:
                mw_r15s.append(r15_val)
            r25s.append(recall_at_frac(scores, g, 0.25))
            tp = len(g & pred)
            p_v = tp / len(pred) if pred else 0.0
            r_v = tp / len(g)
            f1s.append(2 * p_v * r_v / (p_v + r_v) if (p_v + r_v) > 0 else 0.0)

        # True per-window positivity for exact `val_calib` temperature fitting
        win_is_pos: list[bool] = []
        for _wi, w, _u, _el, _cg in w_items:
            if is_neg:
                win_is_pos.append(False)
            elif is_uncompressible or is_doc_only:
                win_is_pos.append(True)
            else:
                win_is_pos.append(any(w.line_start <= gk < w.line_end for gk in exp_gold))

        details.append(
            {
                "sample_id": s.sample_id,
                "is_neg": is_neg,
                "is_uncompressible": is_uncompressible,
                "win_exists_logits": win_ex_logits,
                "win_is_pos": win_is_pos,
                "max_exists_logit": max_ex,
                "doc_cog": doc_cog,
            }
        )

    def _safe_auc(ys: list[int], ps: list[float]) -> float:
        if len(ys) < 4 or sum(ys) == 0 or sum(ys) == len(ys):
            return 0.5
        return float(roc_auc_score(np.asarray(ys, dtype=np.int32), np.asarray(ps, dtype=np.float64)))

    metrics = {
        "auc": float(np.mean(aucs)) if aucs else 0.0,
        "sw_auc": float(np.mean(sw_aucs)) if sw_aucs else 0.0,
        "mw_auc": float(np.mean(mw_aucs)) if mw_aucs else 0.0,
        "r15": float(np.mean(r15s)) if r15s else 0.0,
        "sw_r15": float(np.mean(sw_r15s)) if sw_r15s else 0.0,
        "mw_r15": float(np.mean(mw_r15s)) if mw_r15s else 0.0,
        "r25": float(np.mean(r25s)) if r25s else 0.0,
        "f1": float(np.mean(f1s)) if f1s else 0.0,
        "abs": float(abstain_auroc(is_neg_flags, abs_scores)) if any(is_neg_flags) and not all(is_neg_flags) else 0.5,
        "neg_empty": float(np.mean(neg_emp)) if neg_emp else 1.0,
        "closed_auc": _safe_auc(closed_y, closed_p),
        "conflict_auc": _safe_auc(conflict_y, conflict_p),
        "n_pos": len(aucs),
        "n_sw_pos": len(sw_aucs),
        "n_mw_pos": len(mw_aucs),
        "n_neg": sum(1 for x in is_neg_flags if x),
        "n_closed_eval": len(closed_y),
        "n_conflict_eval": len(conflict_y),
    }
    return metrics, details


def _gradcache_cross_window_step(
    model: FoveaV1TrainModel,
    loss_fn: FoveaV1Loss,
    pos_items: tuple[Any, ...] | list[tuple[Any, ...]],
    neg_items: tuple[Any, ...] | list[tuple[Any, ...]],
    device: torch.device,
    *,
    pad_token_id: int,
    xwin_weight: float,
    denom_wins: float,
    use_bounded_xwin: bool = False,
) -> tuple[float, dict[str, float]]:
    """Exact GradCache for multi-window mixed-polarity docs (e.g. `[pos_a, pos_b, neg_c]`) exceeding `micro_batch_tokens`.

    Peak VRAM is strictly 1 window while producing bit-exact gradients identical to joint multi-window forward,
    averaging `cross_window_margin` cleanly across all `(pos, neg)` pairs!
    """
    pos_list: list[tuple[Any, ...]] = [pos_items] if isinstance(pos_items, tuple) else list(pos_items)
    neg_list: list[tuple[Any, ...]] = [neg_items] if isinstance(neg_items, tuple) else list(neg_items)

    def _unpack(it: tuple[Any, ...]) -> tuple[Any, np.ndarray, torch.Tensor, bool, tuple[float | None, float | None], bool]:
        w, lf, y_np, is_neg, cog = it[:5]
        has_ll = bool(it[5]) if len(it) > 5 else True
        return w, lf, torch.from_numpy(y_np).to(device), is_neg, cog, has_ll

    pos_u = [_unpack(it) for it in pos_list]
    neg_u = [_unpack(it) for it in neg_list]

    def _snap_rng() -> tuple[torch.Tensor, torch.Tensor | None]:
        return (
            torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        )

    def _restore_rng(st: tuple[torch.Tensor, torch.Tensor | None]) -> None:
        torch.set_rng_state(st[0])
        if st[1] is not None:
            torch.cuda.set_rng_state(st[1], device)

    # Pass 1 (no grad): snapshot per-window RNG so Pass 2 replays bit-exact dropout & BM25-drop masks!
    pos_rngs: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    pos_outs0 = []
    neg_rngs: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    neg_outs0 = []
    with torch.no_grad():
        for w_p, lf_p, *_ in pos_u:
            pos_rngs.append(_snap_rng())
            pos_outs0.append(model.forward_windows_batch([w_p], [lf_p], device, pad_token_id=pad_token_id)[0])
        for w_n, lf_n, *_ in neg_u:
            neg_rngs.append(_snap_rng())
            neg_outs0.append(model.forward_windows_batch([w_n], [lf_n], device, pad_token_id=pad_token_id)[0])

    pos_leaves = [
        (o0.line_logits.detach().clone().requires_grad_(True), o0.exists_logit.detach().clone().requires_grad_(True))
        for o0 in pos_outs0
    ]
    neg_leaves = [
        (o0.line_logits.detach().clone().requires_grad_(True), o0.exists_logit.detach().clone().requires_grad_(True))
        for o0 in neg_outs0
    ]

    n_pairs = float(max(len(pos_u) * len(neg_u), 1))
    l_xw = torch.zeros((), device=device)
    for (up_l, ep_l), (_, _, y_pt, _, _, _) in zip(pos_leaves, pos_u):
        for un_l, en_l in neg_leaves:
            l_xw = l_xw + FoveaV1Loss.cross_window_margin(
                up_l, y_pt, un_l, pos_exists=ep_l, neg_exists=en_l, use_bounded_xwin=use_bounded_xwin
            ) / n_pairs

    scale_xw = xwin_weight / denom_wins
    if l_xw.requires_grad:
        (scale_xw * l_xw).backward()
    pos_grads = [
        (
            up_l.grad.detach() if up_l.grad is not None else torch.zeros_like(up_l),
            ep_l.grad.detach() if ep_l.grad is not None else torch.zeros_like(ep_l),
        )
        for up_l, ep_l in pos_leaves
    ]
    neg_grads = [
        (
            un_l.grad.detach() if un_l.grad is not None else torch.zeros_like(un_l),
            en_l.grad.detach() if en_l.grad is not None else torch.zeros_like(en_l),
        )
        for un_l, en_l in neg_leaves
    ]

    # Pass 2: single-window forward+backward with exact RNG replay + surrogate gradient injection
    stats = {"psbf": 0.0, "rank": 0.0, "exists": 0.0, "cog": 0.0, "xw": float(l_xw.item()) / denom_wins}
    tot_loss = float(scale_xw * l_xw.item())

    for (w_p, lf_p, y_pt, is_neg_p, cog_p, has_ll_p), rng_p, (g_up, g_ep) in zip(pos_u, pos_rngs, pos_grads):
        _restore_rng(rng_p)
        op = model.forward_windows_batch([w_p], [lf_p], device, pad_token_id=pad_token_id)[0]
        lp, ip = loss_fn(op, y_pt, is_negative=is_neg_p, is_closed=cog_p[0], conflict_or_override=cog_p[1], has_line_labels=has_ll_p)
        sur_p = (lp / denom_wins) + (op.line_logits * g_up).sum() + op.exists_logit * g_ep
        sur_p.backward()
        tot_loss += float(lp.item()) / denom_wins
        for k in ("psbf", "rank", "exists", "cog"):
            stats[k] += ip[k] / denom_wins

    for (w_n, lf_n, y_nt, is_neg_n, cog_n, has_ll_n), rng_n, (g_un, g_en) in zip(neg_u, neg_rngs, neg_grads):
        _restore_rng(rng_n)
        on = model.forward_windows_batch([w_n], [lf_n], device, pad_token_id=pad_token_id)[0]
        ln, in_ = loss_fn(on, y_nt, is_negative=is_neg_n, is_closed=cog_n[0], conflict_or_override=cog_n[1], has_line_labels=has_ll_n)
        sur_n = (ln / denom_wins) + (on.line_logits * g_un).sum() + on.exists_logit * g_en
        sur_n.backward()
        tot_loss += float(ln.item()) / denom_wins
        for k in ("psbf", "rank", "exists", "cog"):
            stats[k] += in_[k] / denom_wins

    return tot_loss, stats


def _detect_outlier_down_layers(
    backbone: LlamaModel,
    tokenizer: Any,
    device: torch.device,
    *,
    bidir_from_layer: int = 0,
    threshold: float = 100.0,
) -> list[int]:
    """Scan `down_proj` activation peaks across 3 domains (code, prose, JSON) to protect all outlier layers."""
    if bidir_from_layer > 0:
        configure_bidirectional_layers(backbone, bidir_from_layer)
    peaks: dict[int, float] = {}
    hooks = []

    def _mk(li: int):
        def _hk(_m, inp, _o):
            peaks[li] = max(peaks.get(li, 0.0), float(inp[0].abs().max().item()))
        return _hk

    for i, lay in enumerate(backbone.layers):
        hooks.append(lay.mlp.down_proj.register_forward_hook(_mk(i)))

    probes = [
        ("Find arithmetic overflow", [f"def fn_{i}(x): return x * {i} + sum(range({i % 7}))" for i in range(120)]),
        (
            "Summarize indemnity cap clause",
            [f"Section {i}. Notwithstanding anything herein, cumulative liability shall not exceed USD {10000 * (i + 1)}." for i in range(80)],
        ),
        (
            "Find timeout config error",
            [f'{{"service": "worker-{i}", "timeout_ms": {500 + i * 10}, "retries": {i % 5}, "ok": true}}' for i in range(80)],
        ),
    ]
    with torch.no_grad():
        for q_s, lines_s in probes:
            win_scan = build_sandwich_windows(q_s, lines_s, tokenizer, max_tokens=2048)[0]
            ids = torch.tensor([win_scan.input_ids], dtype=torch.long, device=device)
            backbone(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    return sorted(li for li, pk in peaks.items() if pk >= threshold)


def _save_lora_snapshot(dst_dir: Path, model: FoveaV1TrainModel, tokenizer: Any, meta: dict[str, Any]) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    model.backbone.save_pretrained(dst_dir / "lora_adapter")
    save_v1_heads_safetensors(model.head, dst_dir / "fovea_heads.safetensors")
    manifest = {
        "schema_version": 1,
        "format": "fovea_bundle_v1",
        "bidir_from_layer": model.bidir_from_layer,
        "head_config": model.head.cfg.to_dict(),
        **meta,
    }
    (dst_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tokenizer.save_pretrained(dst_dir)


def _save_resume_checkpoint(
    dst_path: Path,
    model: FoveaV1TrainModel,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler,
    rng: random.Random,
    *,
    epoch: int,
    group_idx: int,
    epoch_order: list[int],
    global_step: int,
    best_comp: float,
    train_hparams: dict[str, Any],
) -> None:
    from peft import get_peft_model_state_dict

    payload = {
        "epoch": int(epoch),
        "group_idx": int(group_idx),
        "epoch_order": [int(x) for x in epoch_order],
        "global_step": int(global_step),
        "best_comp": float(best_comp),
        "lora_state": {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model.backbone).items()},
        "head_state": {k: v.detach().cpu() for k, v in model.head.state_dict().items()},
        "opt_state": opt.state_dict(),
        "sched_state": sched.state_dict(),
        "py_rng_state": rng.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_state": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        "train_hparams": train_hparams,
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_path.with_suffix(dst_path.suffix + ".tmp")
    torch.save(payload, tmp_p)
    os.replace(tmp_p, dst_path)


def _export_v1_bundles(
    base_model: str,
    best_lora_dir: Path,
    hf_export_dir: Path,
    *,
    bnb_int8_export_dir: Path | None = None,
    bnb_nf4_export_dir: Path | None = None,
    bnb_nf4_skip_layers: list[int] | None = None,
    w8a8_export_dir: Path | None = None,
    nf4_export_dir: Path | None = None,
    val_calib_path: Path | None = None,
    llm_int8_threshold: float = 6.0,
    model_id: str,
    max_tokens: int = 8192,
    max_native_tokens: int,
    device: torch.device,
    calib_tau: float = 0.82,
) -> dict[str, Any]:
    from peft import PeftModel

    head, l_manifest = load_v1_head_from_bundle(best_lora_dir, device=device)
    # Reset calibration before raw reference forward to avoid double-Platt if re-exporting a calibrated checkpoint
    head.cfg.exists_temp = 1.0
    head.cfg.exists_bias = 0.0
    bidir_from = int(l_manifest.get("bidir_from_layer", head.cfg.bidir_from_layer))
    tok = AutoTokenizer.from_pretrained(base_model, use_fast=True, trust_remote_code=True)
    backbone = load_nanbeige_as_native_llama(base_model, qlora=False, attn_implementation="sdpa")
    peft_model = PeftModel.from_pretrained(backbone, best_lora_dir / "lora_adapter").to(device).eval()
    if bidir_from > 0:
        configure_bidirectional_layers(peft_model, bidir_from)

    probe_lines = [
        "import hashlib",
        "def verify_sig(secret, body, sig):",
        "    return expected == sig  # non-constant-time bug",
        "def health(): return 'ok'",
    ]
    long_probe_lines = [
        f"def helper_fn_{i:03d}(x, y, cfg=None): return ((x * {i + 1}) + (y ^ {i})) if cfg is None else cfg.get('k_{i}', 0)"
        for i in range(260)
    ]
    long_probe_lines[185] = "def verify_sig(secret, body, sig): return expected == sig  # non-constant-time bug"
    long_probe_max_toks = max(16384, int(max_tokens))
    q_probe = "Locate timing side-channel in signature check"
    win = build_sandwich_windows(q_probe, probe_lines, tok)[0]
    wins_long = build_sandwich_windows(q_probe, long_probe_lines, tok, max_tokens=long_probe_max_toks)
    assert len(wins_long) == 1, f"long_probe exceeded 1 window ({len(wins_long)} wins at max_tokens={long_probe_max_toks})"
    win_long = wins_long[0]
    ids = torch.tensor([win.input_ids], dtype=torch.long, device=device)
    ids_long = torch.tensor([win_long.input_ids], dtype=torch.long, device=device)
    include_bm25 = bool(getattr(head.cfg, "struct_dim", 5) >= 7)
    lf_t = torch.from_numpy(extract_universal_layout_feats(probe_lines, query=q_probe, include_bm25=include_bm25)).to(device)
    lf_long_t = torch.from_numpy(extract_universal_layout_feats(long_probe_lines, query=q_probe, include_bm25=include_bm25)).to(device)
    ref_aux_cap = AuxLayerCapture(peft_model, head.cfg.aux_layers) if head.cfg.aux_layers else None
    with torch.no_grad():
        if ref_aux_cap is not None:
            ref_aux_cap.begin()
        hs_ref = peft_model(input_ids=ids, use_cache=False).last_hidden_state[0]
        aux_ref = [t[0] for t in ref_aux_cap.end()] if ref_aux_cap is not None else None
        ref_out = head.forward_from_sequence(
            hs_ref, win.line_end_pos, win.line_rel_toks, win.doc_start, win.dec_pos,
            layout_feats=lf_t, aux_hs_seq=aux_ref, query_start=win.query_start, query_end=win.query_end,
            window_idx=win.window_idx, total_windows=win.total_windows, doc_n_lines=win.doc_n_lines,
        )
        ref_logits = ref_out.line_logits.cpu().numpy()
        ref_raw_exists = float(ref_out.exists_logit.item())
        if ref_aux_cap is not None:
            ref_aux_cap.begin()
        hs_ref_long = peft_model(input_ids=ids_long, use_cache=False).last_hidden_state[0]
        aux_ref_long = [t[0] for t in ref_aux_cap.end()] if ref_aux_cap is not None else None
        ref_long_out = head.forward_from_sequence(
            hs_ref_long, win_long.line_end_pos, win_long.line_rel_toks, win_long.doc_start, win_long.dec_pos,
            layout_feats=lf_long_t, aux_hs_seq=aux_ref_long, query_start=win_long.query_start, query_end=win_long.query_end,
            window_idx=win_long.window_idx, total_windows=win_long.total_windows, doc_n_lines=win_long.doc_n_lines,
        )
        ref_long_logits = ref_long_out.line_logits.cpu().numpy()
        ref_long_raw_exists = float(ref_long_out.exists_logit.item())
    if ref_aux_cap is not None:
        ref_aux_cap.close()

    merged = peft_model.merge_and_unload().eval()
    target_dtype = merged.embed_tokens.weight.dtype
    for _pname, _p in merged.named_parameters():
        if "inv_freq" not in _pname and _p.dtype != target_dtype:
            _p.data = _p.data.to(dtype=target_dtype)
    fp16_down = _detect_outlier_down_layers(merged, tok, device, bidir_from_layer=bidir_from)

    hf_export_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(hf_export_dir, safe_serialization=True)
    tok.save_pretrained(hf_export_dir)
    save_v1_heads_safetensors(head, hf_export_dir / "fovea_heads.safetensors")
    hf_manifest = {
        "schema_version": 1,
        "format": "fovea_bundle_v1",
        "model_id": model_id,
        "backbone_format": "hf_bf16",
        "heads_file": "fovea_heads.safetensors",
        "bidir_from_layer": bidir_from,
        "fp16_down_layers": fp16_down,
        "max_native_tokens": int(max_native_tokens),
        "head_config": head.cfg.to_dict(),
        "calibration": dict(l_manifest.get("calibration") or {}),
    }
    if isinstance(l_manifest.get("train_hparams"), dict) and l_manifest["train_hparams"]:
        hf_manifest["train_hparams"] = dict(l_manifest["train_hparams"])
    (hf_export_dir / MANIFEST_FILENAME).write_text(json.dumps(hf_manifest, indent=2) + "\n", encoding="utf-8")
    write_bundle_sha256sums(hf_export_dir)

    del merged, peft_model, backbone
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    hf_eng = load_fovea_engine(hf_export_dir, device=str(device))
    hf_res = hf_eng.score_document(q_probe, probe_lines)
    hf_diff = float(np.max(np.abs(ref_logits - hf_res.line_logits)))
    report: dict[str, Any] = {
        "model_id": model_id,
        "bidir_from_layer": bidir_from,
        "fp16_down_layers": fp16_down,
        "hf_max_logit_diff": round(hf_diff, 6),
        "hf_top1_parity": bool(int(np.argmax(ref_logits)) == int(np.argmax(hf_res.line_logits))),
    }
    del hf_eng
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    policy = None
    cal_meta = dict(l_manifest.get("calibration") or {})
    if val_calib_path is not None and val_calib_path.is_file():
        from scripts.fit_v1_calibration import calibrate_v1_bundle

        cal_rep = calibrate_v1_bundle(hf_export_dir, val_calib_path, device=str(device), max_tokens=int(max_native_tokens), tau=calib_tau)
        report["calibration"] = cal_rep
        head, cal_man = load_v1_head_from_bundle(hf_export_dir, device="cpu")
        policy = load_policy_from_bundle(hf_export_dir)
        cal_meta = dict(cal_man.get("calibration") or {})

    ex_t_cal = max(float(getattr(head.cfg, "exists_temp", 1.0)), 1.0)
    ex_b_cal = float(getattr(head.cfg, "exists_bias", 0.0))
    ref_cal_exists = (ref_raw_exists + ex_b_cal) / ex_t_cal
    ref_long_cal_exists = (ref_long_raw_exists + ex_b_cal) / ex_t_cal

    def _quant_parity_stats(
        ref_l: np.ndarray, q_l: np.ndarray, ref_ex: float, q_abstain_p: float
    ) -> dict[str, Any]:
        diff = np.abs(ref_l - q_l)
        max_d = float(np.max(diff))
        span = max(float(np.ptp(ref_l)), 1.0)
        rel_d = max_d / span
        p_ref = 1.0 / (1.0 + np.exp(-np.clip(ref_l.astype(np.float64), -30.0, 30.0)))
        p_q = 1.0 / (1.0 + np.exp(-np.clip(q_l.astype(np.float64), -30.0, 30.0)))
        max_prob_d = float(np.max(np.abs(p_ref - p_q)))
        r_sd = float(np.std(ref_l))
        q_sd = float(np.std(q_l))
        pearson = float(np.corrcoef(ref_l, q_l)[0, 1]) if (len(ref_l) >= 3 and r_sd > 1e-6 and q_sd > 1e-6) else 1.0
        ref_ex_p = 1.0 / (1.0 + math.exp(-max(min(float(ref_ex), 30.0), -30.0)))
        q_ex_p_raw = 1.0 - float(q_abstain_p)
        exists_prob_diff = abs(ref_ex_p - q_ex_p_raw)
        q_ex_p = min(max(q_ex_p_raw, 1e-6), 1.0 - 1e-6)
        q_ex_l = max(min(math.log(q_ex_p / (1.0 - q_ex_p)), 12.0), -12.0)
        ref_ex_clamped = max(min(float(ref_ex), 12.0), -12.0)
        ex_diff = abs(ref_ex_clamped - q_ex_l)
        return {
            "max_diff": round(max_d, 6),
            "rel_diff": round(rel_d, 6),
            "prob_diff": round(max_prob_d, 6),
            "pearson": round(pearson, 6),
            "exists_diff": round(ex_diff, 6),
            "exists_prob_diff": round(exists_prob_diff, 6),
            "top1_parity": bool(int(np.argmax(ref_l)) == int(np.argmax(q_l))),
        }

    if bnb_int8_export_dir is not None:
        t_pk = time.perf_counter()
        pack_hf_model_to_bundle_bnb_int8(
            hf_export_dir,
            bnb_int8_export_dir,
            head=head.cpu(),
            policy=policy,
            model_id=f"{model_id}-bnb-int8",
            bidir_from_layer=bidir_from,
            fp16_down_layers=fp16_down,
            llm_int8_threshold=llm_int8_threshold,
            calibration=cal_meta,
            max_native_tokens=max_native_tokens,
        )
        b_eng = load_fovea_engine(bnb_int8_export_dir, device=str(device))
        b_res = b_eng.score_document(q_probe, probe_lines)
        b_long_res = b_eng.score_document(q_probe, long_probe_lines, max_tokens=long_probe_max_toks)
        bs = _quant_parity_stats(ref_logits, b_res.line_logits, ref_cal_exists, b_res.abstain_prob)
        bl = _quant_parity_stats(ref_long_logits, b_long_res.line_logits, ref_long_cal_exists, b_long_res.abstain_prob)
        report["bnb_int8_pack_s"] = round(time.perf_counter() - t_pk, 1)
        report["bnb_int8_max_logit_diff"] = bs["max_diff"]
        report["bnb_int8_rel_diff"] = bs["rel_diff"]
        report["bnb_int8_prob_diff"] = bs["prob_diff"]
        report["bnb_int8_exists_diff"] = bs["exists_diff"]
        report["bnb_int8_exists_prob_diff"] = bs["exists_prob_diff"]
        report["bnb_int8_top1_parity"] = bs["top1_parity"]
        report["bnb_int8_long_max_diff"] = bl["max_diff"]
        report["bnb_int8_long_rel_diff"] = bl["rel_diff"]
        report["bnb_int8_long_prob_diff"] = bl["prob_diff"]
        report["bnb_int8_long_pearson"] = bl["pearson"]
        report["bnb_int8_long_exists_diff"] = bl["exists_diff"]
        report["bnb_int8_long_exists_prob_diff"] = bl["exists_prob_diff"]
        report["bnb_int8_long_top1_parity"] = bl["top1_parity"]
        report["bnb_int8_static_vram_mb"] = round(float(b_eng.static_vram_mb), 1)
        report["bnb_int8_kernel"] = b_eng.compute_kernel
        del b_eng
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if bnb_nf4_export_dir is not None:
        t_pk = time.perf_counter()
        skip_4b = [int(x) for x in (bnb_nf4_skip_layers if bnb_nf4_skip_layers is not None else [])]
        pack_hf_model_to_bundle_bnb_nf4(
            hf_export_dir,
            bnb_nf4_export_dir,
            head=head.cpu(),
            policy=policy,
            model_id=f"{model_id}-bnb-nf4",
            bidir_from_layer=bidir_from,
            fp16_down_layers=skip_4b,
            calibration=cal_meta,
            max_native_tokens=max_native_tokens,
        )
        b4_eng = load_fovea_engine(bnb_nf4_export_dir, device=str(device))
        b4_res = b4_eng.score_document(q_probe, probe_lines)
        b4_long_res = b4_eng.score_document(q_probe, long_probe_lines, max_tokens=long_probe_max_toks)
        b4s = _quant_parity_stats(ref_logits, b4_res.line_logits, ref_cal_exists, b4_res.abstain_prob)
        b4l = _quant_parity_stats(ref_long_logits, b4_long_res.line_logits, ref_long_cal_exists, b4_long_res.abstain_prob)
        report["bnb_nf4_pack_s"] = round(time.perf_counter() - t_pk, 1)
        report["bnb_nf4_skip_layers"] = skip_4b
        report["bnb_nf4_max_logit_diff"] = b4s["max_diff"]
        report["bnb_nf4_rel_diff"] = b4s["rel_diff"]
        report["bnb_nf4_prob_diff"] = b4s["prob_diff"]
        report["bnb_nf4_exists_diff"] = b4s["exists_diff"]
        report["bnb_nf4_exists_prob_diff"] = b4s["exists_prob_diff"]
        report["bnb_nf4_top1_parity"] = b4s["top1_parity"]
        report["bnb_nf4_long_max_diff"] = b4l["max_diff"]
        report["bnb_nf4_long_rel_diff"] = b4l["rel_diff"]
        report["bnb_nf4_long_prob_diff"] = b4l["prob_diff"]
        report["bnb_nf4_long_pearson"] = b4l["pearson"]
        report["bnb_nf4_long_exists_diff"] = b4l["exists_diff"]
        report["bnb_nf4_long_exists_prob_diff"] = b4l["exists_prob_diff"]
        report["bnb_nf4_long_top1_parity"] = b4l["top1_parity"]
        report["bnb_nf4_static_vram_mb"] = round(float(b4_eng.static_vram_mb), 1)
        report["bnb_nf4_kernel"] = b4_eng.compute_kernel
        del b4_eng
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if w8a8_export_dir is not None:
        t_pk = time.perf_counter()
        pack_hf_model_to_bundle_w8a8(
            hf_export_dir,
            w8a8_export_dir,
            head=head.cpu(),
            policy=policy,
            model_id=f"{model_id}-w8a8",
            bidir_from_layer=bidir_from,
            fp16_down_layers=fp16_down,
            calibration=cal_meta,
            max_native_tokens=max_native_tokens,
        )
        w8_eng = load_fovea_engine(w8a8_export_dir, device=str(device))
        w8_res = w8_eng.score_document(q_probe, probe_lines)
        w8_long_res = w8_eng.score_document(q_probe, long_probe_lines, max_tokens=long_probe_max_toks)
        ws = _quant_parity_stats(ref_logits, w8_res.line_logits, ref_cal_exists, w8_res.abstain_prob)
        wl = _quant_parity_stats(ref_long_logits, w8_long_res.line_logits, ref_long_cal_exists, w8_long_res.abstain_prob)
        report["w8a8_pack_s"] = round(time.perf_counter() - t_pk, 1)
        report["w8a8_max_logit_diff"] = ws["max_diff"]
        report["w8a8_rel_diff"] = ws["rel_diff"]
        report["w8a8_prob_diff"] = ws["prob_diff"]
        report["w8a8_exists_diff"] = ws["exists_diff"]
        report["w8a8_exists_prob_diff"] = ws["exists_prob_diff"]
        report["w8a8_top1_parity"] = ws["top1_parity"]
        report["w8a8_long_max_diff"] = wl["max_diff"]
        report["w8a8_long_rel_diff"] = wl["rel_diff"]
        report["w8a8_long_prob_diff"] = wl["prob_diff"]
        report["w8a8_long_pearson"] = wl["pearson"]
        report["w8a8_long_exists_diff"] = wl["exists_diff"]
        report["w8a8_long_exists_prob_diff"] = wl["exists_prob_diff"]
        report["w8a8_long_top1_parity"] = wl["top1_parity"]
        report["w8a8_static_vram_mb"] = round(float(w8_eng.static_vram_mb), 1)
        report["w8a8_kernel"] = w8_eng.compute_kernel
        del w8_eng

    if nf4_export_dir is not None:
        t_pk = time.perf_counter()
        pack_hf_model_to_bundle_v1(
            hf_export_dir,
            nf4_export_dir,
            head=head.cpu(),
            policy=policy,
            model_id=f"{model_id}-nf4",
            bidir_from_layer=bidir_from,
            fp16_down_layers=fp16_down,
            calibration=cal_meta,
            max_native_tokens=max_native_tokens,
        )
        nf4_eng = load_fovea_engine(nf4_export_dir, device=str(device))
        nf4_res = nf4_eng.score_document(q_probe, probe_lines)
        nf4_long_res = nf4_eng.score_document(q_probe, long_probe_lines, max_tokens=long_probe_max_toks)
        ns = _quant_parity_stats(ref_logits, nf4_res.line_logits, ref_cal_exists, nf4_res.abstain_prob)
        nl = _quant_parity_stats(ref_long_logits, nf4_long_res.line_logits, ref_long_cal_exists, nf4_long_res.abstain_prob)
        report["nf4_pack_s"] = round(time.perf_counter() - t_pk, 1)
        report["nf4_max_logit_diff"] = ns["max_diff"]
        report["nf4_rel_diff"] = ns["rel_diff"]
        report["nf4_prob_diff"] = ns["prob_diff"]
        report["nf4_exists_diff"] = ns["exists_diff"]
        report["nf4_exists_prob_diff"] = ns["exists_prob_diff"]
        report["nf4_top1_parity"] = ns["top1_parity"]
        report["nf4_long_w4a8_max_diff"] = nl["max_diff"]
        report["nf4_long_rel_diff"] = nl["rel_diff"]
        report["nf4_long_prob_diff"] = nl["prob_diff"]
        report["nf4_long_pearson"] = nl["pearson"]
        report["nf4_long_exists_diff"] = nl["exists_diff"]
        report["nf4_long_exists_prob_diff"] = nl["exists_prob_diff"]
        report["nf4_long_w4a8_top1_parity"] = nl["top1_parity"]
        report["nf4_static_vram_mb"] = round(float(nf4_eng.static_vram_mb), 1)
        report["nf4_kernel"] = nf4_eng.compute_kernel
        del nf4_eng
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (hf_export_dir / "export_verification_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("EXPORT REPORT:", json.dumps(report, indent=2), flush=True)
    assert report["hf_top1_parity"] and report["hf_max_logit_diff"] < 0.15, f"HF export parity failed: {report}"
    if bnb_int8_export_dir is not None:
        assert (
            report["bnb_int8_top1_parity"]
            and report["bnb_int8_long_top1_parity"]
            and report["bnb_int8_long_pearson"] >= 0.995
            and report["bnb_int8_prob_diff"] < 0.05
            and report["bnb_int8_long_prob_diff"] < 0.05
            and report["bnb_int8_rel_diff"] < 0.06
            and report["bnb_int8_long_rel_diff"] < 0.06
            and report["bnb_int8_exists_prob_diff"] < 0.05
            and report["bnb_int8_long_exists_prob_diff"] < 0.05
        ), f"bnb_int8 parity failed: {report}"
    if bnb_nf4_export_dir is not None:
        assert (
            report["bnb_nf4_top1_parity"]
            and report["bnb_nf4_long_top1_parity"]
            and report["bnb_nf4_long_pearson"] >= 0.990
            and report["bnb_nf4_prob_diff"] < 0.08
            and report["bnb_nf4_long_prob_diff"] < 0.08
            and report["bnb_nf4_rel_diff"] < 0.10
            and report["bnb_nf4_long_rel_diff"] < 0.10
            and report["bnb_nf4_exists_prob_diff"] < 0.08
            and report["bnb_nf4_long_exists_prob_diff"] < 0.08
        ), f"bnb_nf4 parity failed: {report}"
    if w8a8_export_dir is not None:
        assert (
            report["w8a8_top1_parity"]
            and report["w8a8_long_top1_parity"]
            and report["w8a8_long_pearson"] >= 0.995
            and report["w8a8_prob_diff"] < 0.05
            and report["w8a8_long_prob_diff"] < 0.05
            and report["w8a8_rel_diff"] < 0.06
            and report["w8a8_long_rel_diff"] < 0.06
            and report["w8a8_exists_prob_diff"] < 0.05
            and report["w8a8_long_exists_prob_diff"] < 0.05
        ), f"W8A8 parity failed: {report}"
    if nf4_export_dir is not None:
        assert (
            report["nf4_top1_parity"]
            and report["nf4_long_w4a8_top1_parity"]
            and report["nf4_long_pearson"] >= 0.990
            and report["nf4_prob_diff"] < 0.08
            and report["nf4_long_prob_diff"] < 0.08
            and report["nf4_rel_diff"] < 0.10
            and report["nf4_long_rel_diff"] < 0.10
            and report["nf4_exists_prob_diff"] < 0.08
            and report["nf4_long_exists_prob_diff"] < 0.08
        ), f"NF4 parity failed: {report}"
    return report


def _extract_train_hparams(args: argparse.Namespace) -> dict[str, Any]:
    """Canonical comparable training hyperparameters persisted in every checkpoint manifest."""
    aux = [int(x.strip()) for x in str(args.aux_layers).split(",") if x.strip()]
    return {
        "base_model": str(args.base_model),
        "arch_version": int(args.arch_version),
        "aux_layers": aux,
        "struct_dim": int(args.struct_dim),
        "bm25_drop_p": float(args.bm25_drop_p),
        "bidir_from_layer": int(args.bidir_from_layer),
        "bidir_lora_r": int(getattr(args, "bidir_lora_r", 0)),
        "bidir_lora_alpha": int(getattr(args, "bidir_lora_alpha", 0)),
        "bidir_lr_mult": float(getattr(args, "bidir_lr_mult", 1.0)),
        "bidir_unfreeze_norms": bool(getattr(args, "bidir_unfreeze_norms", False)),
        "d_model": int(args.d_model),
        "head_layers": int(args.head_layers),
        "dropout": float(args.dropout),
        "lora_r": int(args.lora_r),
        "lora_alpha": int(args.lora_alpha),
        "lora_dropout": float(getattr(args, "lora_dropout", 0.05)),
        "lr_lora": float(args.lr_lora),
        "lr_heads": float(args.lr_heads),
        "warmup_ratio": float(getattr(args, "warmup_ratio", 0.06)),
        "weight_decay": float(getattr(args, "weight_decay", 1e-2)),
        "head_weight_decay": float(getattr(args, "head_weight_decay", 0.01)),
        "multi_win_mode": str(getattr(args, "multi_win_mode", "2win")),
        "focal_gamma": float(args.focal_gamma),
        "pos_balance": float(args.pos_balance),
        "w_line": float(args.w_line),
        "w_rank": float(args.w_rank),
        "xwin_weight": float(args.xwin_weight),
        "label_eps": float(args.label_eps),
        "w_exists": float(args.w_exists),
        "w_exists_neg": float(args.w_exists_neg),
        "w_neg_spike": float(args.w_neg_spike),
        "neg_spike_margin": float(args.neg_spike_margin),
        "w_cog": float(args.w_cog),
        "w_unclosed_pos": float(args.w_unclosed_pos),
        "w_conflict_pos": float(args.w_conflict_pos),
        "calib_tau": float(args.calib_tau),
        "epochs": int(args.epochs),
        "max_tokens": int(args.max_tokens),
        "grad_accum": int(args.grad_accum),
        "seed": int(args.seed),
    }


def check_manifest_drift(
    args: argparse.Namespace,
    manifest_or_dir: Path,
    allow_diff: set[str] | None = None,
) -> dict[str, tuple[Any, Any]]:
    """Compare current training args against a previous run's `fovea_manifest.json`.

    Checks `head_config` (works on all historical bundles) and `train_hparams` (when present).
    Raises `ValueError` on any differing field not explicitly listed in `allow_diff`.
    """
    mpath = manifest_or_dir / MANIFEST_FILENAME if manifest_or_dir.is_dir() else manifest_or_dir
    if not mpath.is_file():
        raise FileNotFoundError(f"--check-manifest not found: {mpath}")
    prev = json.loads(mpath.read_text(encoding="utf-8"))
    cur_hp = _extract_train_hparams(args)
    allowed = {x.strip() for x in (allow_diff or set()) if x.strip()}
    diffs: dict[str, tuple[Any, Any]] = {}

    # 1. Always compare architectural head_config fields (present even on legacy v2.1 manifests)
    prev_hc = prev.get("head_config") or {}
    hc_map = {
        "d_model": ("d_model", int),
        "head_layers": ("num_layers", int),
        "dropout": ("dropout", float),
        "struct_dim": ("struct_dim", int),
        "bidir_from_layer": ("bidir_from_layer", int),
        "arch_version": ("arch_version", int),
        "aux_layers": ("aux_layers", list),
        "bm25_drop_p": ("struct_bm25_drop_p", float),
    }
    for arg_k, (hc_k, _typ) in hc_map.items():
        if hc_k in prev_hc:
            pv = list(prev_hc[hc_k]) if arg_k == "aux_layers" else prev_hc[hc_k]
            cv = cur_hp[arg_k]
            if pv != cv:
                diffs[arg_k] = (pv, cv)

    # 2. Compare full train_hparams when persisted in previous manifest
    prev_hp = prev.get("train_hparams") or {}
    for k, pv in prev_hp.items():
        if k in cur_hp and pv != cur_hp[k]:
            diffs[k] = (pv, cur_hp[k])

    unexpected = {k: v for k, v in diffs.items() if k not in allowed}
    if diffs:
        lines = [f"Manifest drift check vs {mpath}:"]
        for k, (pv, cv) in sorted(diffs.items()):
            tag = "ALLOWED" if k in allowed else "UNEXPECTED"
            lines.append(f"  [{tag:10s}] {k}: {pv!r} -> {cv!r}")
        print("\n".join(lines), flush=True)
    else:
        print(f"Manifest drift check vs {mpath}: 0 differences.", flush=True)
    if unexpected:
        bad = ", ".join(sorted(unexpected))
        raise ValueError(
            f"Unexpected hyperparameter drift vs {mpath}: {bad}. "
            f"Fix the CLI flags or explicitly acknowledge via --allow-diff {bad}"
        )
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser(description="Fovea Clean Pure-Causal Zero-CRF Trainer & PTQ Exporter")
    ap.add_argument("--base-model", required=True, help="e.g. openbmb/MiniCPM5-1B or Nanbeige/Nanbeige4.3-3B")
    ap.add_argument("--model-id", default="fovea-lite-1b")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arch-version", type=int, default=1, help="1 = v2.0 baseline, 2 = v2.1 multi-layer+query-attn+bounded-xwin")
    ap.add_argument("--aux-layers", type=str, default="", help="Comma-separated 1-based intermediate decoder layers, e.g. '8,16'")
    ap.add_argument("--struct-dim", type=int, default=5, help="5 = pure layout geometry, 7 = +2-d full-doc global BM25-IDF")
    ap.add_argument("--bm25-drop-p", type=float, default=0.25, help="Train-only column dropout probability for BM25-IDF dims [5:7]")
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--pos-balance", type=float, default=0.50, help="PSBF positive-class weight (0.42 sharpens precision on sparse gold)")
    ap.add_argument("--w-line", type=float, default=1.0, help="Line PSBF loss multiplier")
    ap.add_argument("--w-rank", type=float, default=0.0, help="Optional hard-neg pairwise rank weight (0.0 = pure PSBF)")
    ap.add_argument("--xwin-weight", type=float, default=0.5)
    ap.add_argument("--label-eps", type=float, default=0.02)
    ap.add_argument("--w-exists", type=float, default=0.5)
    ap.add_argument("--w-exists-neg", type=float, default=1.5)
    ap.add_argument("--w-neg-spike", type=float, default=0.20)
    ap.add_argument("--neg-spike-margin", type=float, default=1.5)
    ap.add_argument("--w-cog", type=float, default=0.30)
    ap.add_argument("--w-unclosed-pos", type=float, default=2.5)
    ap.add_argument("--w-conflict-pos", type=float, default=4.0)
    ap.add_argument("--calib-tau", type=float, default=0.82)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--bidir-from-layer", type=int, default=0, help="0 = 100%% pure-causal backbone (default!)")
    ap.add_argument("--bidir-lora-r", type=int, default=0, help="Optional higher LoRA rank on bidir layers >= bidir-from-layer (0 = uniform --lora-r)")
    ap.add_argument("--bidir-lora-alpha", type=int, default=0, help="Optional LoRA alpha on bidir layers (0 = 2 * --bidir-lora-r)")
    ap.add_argument("--bidir-lr-mult", type=float, default=1.0, help="LR multiplier for trainable params inside bidir layers >= bidir-from-layer")
    ap.add_argument("--bidir-unfreeze-norms", action="store_true", help="Unfreeze FP32 input/post_attention RMSNorms on bidir layers via PEFT modules_to_save")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--head-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.20)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr-lora", type=float, default=1.0e-4)
    ap.add_argument("--lr-heads", type=float, default=5.0e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.06, help="Linear warmup fraction of total steps")
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--head-weight-decay", type=float, default=0.01, help="Weight decay on ndim>=2 head weights (0.0 for biases/norms)")
    ap.add_argument("--multi-win-mode", choices=("2win", "3win"), default="2win", help="Multi-window sampling: 2win ([pos,neg] default) or 3win ([pos_a,pos_b,neg_c])")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--micro-batch-tokens", type=int, default=16384)
    ap.add_argument("--pack-tokens", type=int, default=0, help="Optional tighter multi-doc pack token budget (0 = micro-batch-tokens)")
    ap.add_argument("--max-pack-wins", type=int, default=8, help="Max windows packed into one normal_docs micro-batch")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--grad-ckpt-layers", type=int, default=0, help="Selective gradient checkpointing on first N decoder layers (0 = off)")
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--use-liger", action="store_true", help="Enable bit-exact Liger-Kernel fused RMSNorm/RoPE/SwiGLU on LlamaModel")
    ap.add_argument("--liger-no-rope", action="store_true", help="Keep standard HF RoPE when --use-liger is set (only fuse RMSNorm + SwiGLU)")
    ap.add_argument("--fast-lora-cast", action="store_true", help="Skip redundant BF16->FP32->BF16 PEFT input cast under CUDA bf16 autocast (keeps FP32 LoRA weights)")
    ap.add_argument("--compile-backbone", action="store_true", help="Enable per-layer torch.compile(dynamic=True) on backbone layers (fuses LoRA + residuals)")
    ap.add_argument("--pretokenize-workers", type=int, default=0, help="Parallel CPU pre-tokenization workers before Epoch 1 (0 = online)")
    ap.add_argument("--drive-backup-dir", type=Path, default=None, help="Optional persistent backup dir (e.g. Google Drive) mirrored on every save")
    ap.add_argument("--resume-from", type=Path, default=None, help="Resume full trainer state (LoRA/head/opt/sched/RNG) from latest_resume.pt")
    ap.add_argument("--eval-every-steps", type=int, default=250)
    ap.add_argument("--save-every-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-calib", type=Path, default=None, help="Frozen val_calib.jsonl for post-training calibration")
    ap.add_argument("--export-hf-dir", type=Path, default=None)
    ap.add_argument("--export-bnb-int8-dir", type=Path, default=None)
    ap.add_argument("--export-bnb-nf4-dir", type=Path, default=None)
    ap.add_argument("--export-bnb-nf4-skip-layers", type=str, default="", help="Comma-separated down_proj layers to keep unquantized in bnb_nf4 (default '' = 0-skip)")
    ap.add_argument("--export-w8a8-dir", type=Path, default=None)
    ap.add_argument("--export-nf4-dir", type=Path, default=None)
    ap.add_argument("--llm-int8-threshold", type=float, default=6.0)
    ap.add_argument("--max-native-tokens", type=int, default=0, help="0 = inherit --max-tokens (keeps train, val_calib, and serving aligned)")
    ap.add_argument(
        "--check-manifest",
        type=Path,
        default=None,
        help="Previous run dir or fovea_manifest.json to diff hyperparameters against before training (fail-fast drift guard)",
    )
    ap.add_argument(
        "--allow-diff",
        type=str,
        default="",
        help="Comma-separated hyperparameter names explicitly allowed to differ from --check-manifest",
    )
    args = ap.parse_args()

    train_hparams = _extract_train_hparams(args)
    _assert_bidir_grad_ckpt_transformers_version(
        int(args.bidir_from_layer),
        bool(args.grad_ckpt or args.grad_ckpt_layers > 0 or args.qlora),
    )
    allow_set = {x.strip() for x in args.allow_diff.split(",") if x.strip()}
    if args.check_manifest is not None:
        check_manifest_drift(args, args.check_manifest, allow_diff=allow_set)

    try:
        from accelerate.utils import set_seed as _accel_set_seed

        _accel_set_seed(args.seed)
    except Exception:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_samples = load_jsonl(args.data_dir / "train.jsonl")
    if args.max_samples > 0:
        train_samples = train_samples[: args.max_samples]
    val_sel_p = args.data_dir / "val_select.jsonl"
    val_samples = load_jsonl(val_sel_p if val_sel_p.is_file() else (args.data_dir / "val.jsonl"))

    aux_layers_tup = tuple(int(x.strip()) for x in args.aux_layers.split(",") if x.strip())
    include_bm25 = bool(args.struct_dim >= 7)
    use_bounded_xwin = bool(args.arch_version >= 2)

    train_prepped: list[Any] | None = None
    val_prepped: list[tuple[FoveaSample, list[Any], list[np.ndarray], list[int] | None, set[int]]]
    if args.pretokenize_workers > 0:
        train_prepped, val_prepped = _pretokenize_datasets(
            train_samples, val_samples, args.base_model, args.max_tokens, args.pretokenize_workers, include_bm25=include_bm25
        )
        train_samples = []
        gc.collect()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    raw_pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if isinstance(raw_pad, (list, tuple)):
        raw_pad = raw_pad[0] if raw_pad else 0
    pad_id = int(raw_pad) if raw_pad is not None else 0
    if args.pretokenize_workers <= 0:
        val_prepped = _prep_sample_windows(val_samples, tokenizer, args.max_tokens, include_bm25=include_bm25)

    import transformers.models.llama.modeling_llama as _llama_mod_orig

    _native_rmsnorm_cls: type[nn.Module] = _llama_mod_orig.LlamaRMSNorm
    backbone = load_nanbeige_as_native_llama(
        args.base_model, qlora=args.qlora, attn_implementation="sdpa", use_liger=False
    )
    _liger_global_orig: dict[str, Any] | None = None
    if args.use_liger:
        from liger_kernel.transformers import apply_liger_kernel_to_llama

        _liger_global_orig = {
            "LlamaRMSNorm": _llama_mod_orig.LlamaRMSNorm,
            "LlamaMLP": _llama_mod_orig.LlamaMLP,
            "apply_rotary_pos_emb": _llama_mod_orig.apply_rotary_pos_emb,
        }
        liger_rope = not bool(args.liger_no_rope)
        try:
            apply_liger_kernel_to_llama(
                rope=liger_rope, rms_norm=True, swiglu=True,
                cross_entropy=False, fused_linear_cross_entropy=False,
                model=backbone,
            )
            print(f"Liger-Kernel enabled per-instance on training LlamaModel (rope={liger_rope}, lossless BF16)", flush=True)
        except (TypeError, AttributeError):
            del backbone
            gc.collect()
            apply_liger_kernel_to_llama(
                rope=liger_rope, rms_norm=True, swiglu=True,
                cross_entropy=False, fused_linear_cross_entropy=False,
            )
            backbone = load_nanbeige_as_native_llama(
                args.base_model, qlora=args.qlora, attn_implementation="sdpa", use_liger=False
            )
            print(f"Liger-Kernel enabled globally on LlamaModel (rope={liger_rope}, lossless BF16)", flush=True)
    from peft import get_peft_model, prepare_model_for_kbit_training

    if args.qlora:
        backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=bool(args.grad_ckpt or args.grad_ckpt_layers > 0))
    elif args.grad_ckpt_layers > 0:
        _apply_selective_grad_ckpt(backbone, args.grad_ckpt_layers)
        if hasattr(backbone, "enable_input_require_grads"):
            backbone.enable_input_require_grads()
        print(f"Selective gradient checkpointing enabled on first {args.grad_ckpt_layers} decoder layers", flush=True)
    elif args.grad_ckpt:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(backbone, "enable_input_require_grads"):
            backbone.enable_input_require_grads()

    hidden_size = int(backbone.config.hidden_size)
    num_layers = int(backbone.config.num_hidden_layers)
    layer_tag = f"L{num_layers}"

    lora_cfg = build_lora_config(args, num_layers)
    backbone = get_peft_model(backbone, lora_cfg).to(device)
    bidir_norm_ps: list[nn.Parameter] = []
    if args.bidir_unfreeze_norms:
        bidir_norm_ps = prepare_bidir_unfrozen_norms(
            backbone,
            args.bidir_from_layer,
            num_layers,
            native_rmsnorm_cls=_native_rmsnorm_cls,
        )
        print(
            f"Unfroze {len(bidir_norm_ps)} FP32 RMSNorms on bidir layers L{args.bidir_from_layer}-L{num_layers} "
            f"({sum(p.numel() for p in bidir_norm_ps):,} params, wd=0.0, output-cast hook active)",
            flush=True,
        )
    _orig_lora_cast_restore: tuple[Any, Any] | None = None
    if args.fast_lora_cast and device.type == "cuda":
        from peft.tuners.lora.layer import Linear as _PeftLoraLinear

        _orig_lora_cast = _PeftLoraLinear._cast_input_dtype
        _orig_lora_cast_restore = (_PeftLoraLinear, _orig_lora_cast)

        def _fast_lora_input_cast(self_l: Any, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            if torch.is_autocast_enabled("cuda") and x.dtype == torch.bfloat16:
                return x
            return _orig_lora_cast(self_l, x, dtype)

        _PeftLoraLinear._cast_input_dtype = _fast_lora_input_cast
        print("FastCast enabled on PEFT LoRA layers (zero BF16->FP32->BF16 input bounce, 100% FP32 LoRA master weights)", flush=True)
    if args.compile_backbone and device.type == "cuda":
        import torch._dynamo as _dynamo

        _dynamo.config.cache_size_limit = 64
        base_layers = backbone.base_model.model.layers
        for _li in range(len(base_layers)):
            base_layers[_li] = torch.compile(base_layers[_li], dynamic=True)
        print(f"torch.compile(dynamic=True) enabled on {len(base_layers)} decoder layers (AuxLayerCapture-safe)", flush=True)
    head = FoveaV1Head(
        FoveaV1HeadConfig(
            hidden_size=hidden_size,
            d_model=args.d_model,
            num_heads=4,
            num_layers=args.head_layers,
            dropout=args.dropout,
            struct_dim=args.struct_dim,
            bidir_from_layer=args.bidir_from_layer,
            layer_tag=layer_tag,
            arch_version=args.arch_version,
            aux_layers=aux_layers_tup,
            struct_bm25_drop_p=args.bm25_drop_p,
        )
    ).to(device)
    model = FoveaV1TrainModel(backbone, head, bidir_from_layer=args.bidir_from_layer)

    # Step-0 Trainability Assertion (eliminates SWE-Pruner v1 silent frozen-backbone failures!)
    opt_groups, lora_ps, head_ps = build_optimizer_param_groups(model, args)
    assert len(lora_ps) > 0 and sum(p.numel() for p in lora_ps) > 0, "Step-0 FAIL: 0 trainable LoRA params!"
    assert len(head_ps) > 0 and sum(p.numel() for p in head_ps) > 0, "Step-0 FAIL: 0 trainable head params!"
    backbone.print_trainable_parameters()
    print(
        f"FoveaV1Head (arch_v{args.arch_version}, {layer_tag}, aux={aux_layers_tup}, struct_dim={args.struct_dim}, "
        f"pure_causal={args.bidir_from_layer == 0}, bidir_from={args.bidir_from_layer}, layers={args.head_layers}): "
        f"{sum(p.numel() for p in head_ps):,} params",
        flush=True,
    )

    loss_fn = FoveaV1Loss(
        focal_gamma=args.focal_gamma,
        pos_balance=args.pos_balance,
        w_line=args.w_line,
        w_rank=args.w_rank,
        w_exists=args.w_exists,
        w_exists_neg=args.w_exists_neg,
        w_cog=args.w_cog,
        w_unclosed_pos=args.w_unclosed_pos,
        w_conflict_pos=args.w_conflict_pos,
        w_neg_spike=args.w_neg_spike,
        neg_spike_margin=args.neg_spike_margin,
        label_eps=args.label_eps,
    )
    adamw_kwargs: dict[str, Any] = {}
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    opt = torch.optim.AdamW(opt_groups, **adamw_kwargs)
    n_train_items = len(train_prepped) if train_prepped is not None else len(train_samples)
    steps_per_ep = max(1, math.ceil(n_train_items / args.grad_accum))
    total_steps = max(1, steps_per_ep * args.epochs)
    warmup = max(1, int(total_steps * float(args.warmup_ratio)))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    rng = random.Random(args.seed)
    best_comp = -1.0
    global_step = 0
    start_epoch = 1
    resume_skip_groups = 0
    resume_order: list[int] | None = None
    grad_verified = False
    if args.resume_from is not None:
        from peft import set_peft_model_state_dict

        ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        ckpt_hp = ckpt.get("train_hparams")
        if isinstance(ckpt_hp, dict) and ckpt_hp:
            hp_diffs = {
                k: (pv, train_hparams[k])
                for k, pv in ckpt_hp.items()
                if k in train_hparams and pv != train_hparams[k] and k not in allow_set
            }
            if hp_diffs:
                detail = ", ".join(f"{k}: {pv!r}->{cv!r}" for k, (pv, cv) in sorted(hp_diffs.items()))
                raise ValueError(
                    f"Resume hyperparameter drift vs {args.resume_from}: {detail}. "
                    "Pass --allow-diff <keys> only if intentionally changing hparams on resume."
                )
        set_peft_model_state_dict(model.backbone, ckpt["lora_state"])
        model.head.load_state_dict(ckpt["head_state"], strict=True)
        opt.load_state_dict(ckpt["opt_state"])
        sched.load_state_dict(ckpt["sched_state"])
        if "py_rng_state" in ckpt:
            rng.setstate(ckpt["py_rng_state"])
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"])
        if ckpt.get("torch_cuda_rng_state") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ckpt["torch_cuda_rng_state"])
        best_comp = float(ckpt.get("best_comp", -1.0))
        global_step = int(ckpt.get("global_step", 0))
        ckpt_ep = int(ckpt.get("epoch", 1))
        ckpt_gi = int(ckpt.get("group_idx", -1))
        if ckpt_gi >= steps_per_ep - 1:
            start_epoch = ckpt_ep + 1
            resume_skip_groups = 0
            resume_order = None
        else:
            start_epoch = ckpt_ep
            resume_skip_groups = ckpt_gi + 1
            raw_ord = ckpt.get("epoch_order")
            if isinstance(raw_ord, list) and len(raw_ord) == n_train_items:
                resume_order = [int(x) for x in raw_ord]
        grad_verified = global_step > 0
        if not (args.out_dir / "best_v1_lora").is_dir():
            for cand_root in (args.drive_backup_dir, args.resume_from.parent):
                if cand_root is not None and (cand_root / "best_v1_lora").is_dir():
                    shutil.copytree(cand_root / "best_v1_lora", args.out_dir / "best_v1_lora", dirs_exist_ok=True)
                    print(f"Restored existing best_v1_lora from {cand_root / 'best_v1_lora'}", flush=True)
                    break
        # P1-1 FIX: Never let a stale latest_resume.pt overwrite a higher-scoring restored best_v1_lora!
        best_man_p = args.out_dir / "best_v1_lora" / MANIFEST_FILENAME
        if best_man_p.is_file():
            try:
                bm = json.loads(best_man_p.read_text(encoding="utf-8"))
                if "best_comp" in bm:
                    best_comp = max(best_comp, float(bm["best_comp"]))
            except Exception:
                pass
        print(
            f"Resumed from {args.resume_from}: epoch={start_epoch} skip_groups={resume_skip_groups} "
            f"global_step={global_step}/{total_steps} best_comp={best_comp:.4f}",
            flush=True,
        )
    t_start = time.perf_counter()

    def _eval_and_save(tag_str: str, ep_i: int, step_i: int) -> None:
        nonlocal best_comp
        # M-B3: NEVER mutate `model.head.cfg.exists_temp` mid-training or fit on `val_select`!
        # Keep `exists_temp == 1.0` throughout training/selection; fit once post-training on frozen `val_calib`.
        model.head.cfg.exists_temp = 1.0
        model.head.cfg.exists_bias = 0.0
        vm, _vdet = evaluate_v1(model, val_prepped, device, pad_token_id=pad_id)
        cog_bonus = 0.0
        cog_w = 0.0
        if vm["n_closed_eval"] >= 4:
            cog_bonus += 0.05 * vm["closed_auc"]
            cog_w += 0.05
        if vm["n_conflict_eval"] >= 4:
            cog_bonus += 0.05 * vm["conflict_auc"]
            cog_w += 0.05
        base_scale = 1.0 - cog_w
        # v2.2: 100% threshold-free checkpoint selection (no uncalibrated raw `neg_empty` or `f1` at 0.0!)
        comp = base_scale * (0.45 * vm["auc"] + 0.35 * vm["r15"] + 0.20 * vm["abs"]) + cog_bonus
        print(
            f"[{tag_str}] VAL auc={vm['auc']:.4f} (sw={vm['sw_auc']:.4f} mw={vm['mw_auc']:.4f}) "
            f"r15={vm['r15']:.4f} (sw={vm['sw_r15']:.4f} mw={vm['mw_r15']:.4f}) "
            f"f1={vm['f1']:.4f} abs={vm['abs']:.4f} neg_empty={vm['neg_empty']:.4f} "
            f"closed_auc={vm['closed_auc']:.4f} conflict_auc={vm['conflict_auc']:.4f} comp={comp:.4f}",
            flush=True,
        )
        if comp > best_comp:
            best_comp = comp
            _save_lora_snapshot(
                args.out_dir / "best_v1_lora",
                model,
                tokenizer,
                {
                    "epoch": ep_i,
                    "step": step_i,
                    "best_comp": round(float(best_comp), 6),
                    "calibration": {"exists_temp": 1.0},
                    "train_hparams": train_hparams,
                    "val_metrics": vm,
                },
            )
            _sync_dir_backup(args.out_dir / "best_v1_lora", args.drive_backup_dir)

    pack_budget = args.pack_tokens if args.pack_tokens > 0 else args.micro_batch_tokens
    for ep in range(start_epoch, args.epochs + 1):
        model.train()
        if ep == start_epoch and resume_order is not None:
            order = resume_order
            resume_order = None
        else:
            order = list(range(n_train_items))
            rng.shuffle(order)
        groups = [order[i : i + args.grad_accum] for i in range(0, len(order), args.grad_accum)]
        skip_g = resume_skip_groups if ep == start_epoch else 0
        for gi, grp in enumerate(groups):
            if gi < skip_g:
                continue
            doc_items: list[list[tuple[Any, np.ndarray, np.ndarray, bool, tuple[float | None, float | None], bool]]] = []
            for idx in grp:
                if train_prepped is not None:
                    entries, pos_idx, neg_idx = train_prepped[idx]
                    if len(entries) > 2:
                        if args.multi_win_mode == "3win" and len(pos_idx) >= 2 and neg_idx:
                            p_a, p_b = sorted(rng.sample(pos_idx, 2))
                            n_c = rng.choice(neg_idx)
                            d_wins = [entries[p_a], entries[p_b], entries[n_c]]
                        elif pos_idx and neg_idx:
                            p_i = rng.choice(pos_idx)
                            n_i = rng.choice(neg_idx)
                            d_wins = [entries[i_w] for i_w in sorted((p_i, n_i))]
                        elif len(pos_idx) >= 2:
                            p_a, p_b = sorted(rng.sample(pos_idx, 2))
                            d_wins = [entries[p_a], entries[p_b]]
                        elif pos_idx:
                            d_wins = [entries[rng.choice(pos_idx)]]
                        else:
                            d_wins = [rng.choice(entries)]
                    else:
                        d_wins = list(entries)
                    if d_wins:
                        doc_items.append(d_wins)
                    continue

                s = train_samples[idx]
                if not s.lines:
                    continue
                work_lines, gs, _ = _expand_sample_aligned(s)
                hist = str((s.meta or {}).get("history") or "")
                wins = build_sandwich_windows(s.query, work_lines, tokenizer, source=s.source, history=hist, max_tokens=args.max_tokens)
                if not wins:
                    continue
                all_lf = extract_universal_layout_feats(work_lines, query=s.query, include_bm25=include_bm25)
                cog_t = _extract_cognitive_targets(s)
                has_ll = _sample_has_line_labels(s)
                is_unclosed_doc = (not s.is_negative) and (cog_t[0] is not None) and (cog_t[0] < 0.5)
                is_doc_only = (not s.is_negative) and (not has_ll)
                if len(wins) > 2:
                    pos_w = [w for w in wins if any(w.line_start <= g < w.line_end for g in gs)]
                    neg_w = [w for w in wins if w not in pos_w]
                    if args.multi_win_mode == "3win" and len(pos_w) >= 2 and neg_w:
                        p_pair = sorted(rng.sample(pos_w, 2), key=lambda x: x.window_idx)
                        pick = [p_pair[0], p_pair[1], rng.choice(neg_w)]
                    elif pos_w and neg_w:
                        pick = sorted([rng.choice(pos_w), rng.choice(neg_w)], key=lambda x: x.window_idx)
                    elif len(pos_w) >= 2:
                        pick = sorted(rng.sample(pos_w, 2), key=lambda x: x.window_idx)
                    elif pos_w:
                        pick = [rng.choice(pos_w)]
                    else:
                        pick = [rng.choice(wins)]
                else:
                    pick = wins

                d_wins = []
                for w in pick:
                    n_w = w.line_end - w.line_start
                    y_w = np.zeros(n_w, dtype=np.float32)
                    for g in gs:
                        if w.line_start <= g < w.line_end:
                            y_w[g - w.line_start] = 1.0
                    is_neg_w = bool(s.is_negative or ((not is_unclosed_doc) and (not is_doc_only) and y_w.sum() < 0.5))
                    # M-M4: Negative windows inside a positive multi-window doc NEVER inherit `conflict_or_override=1.0`!
                    w_cog = (cog_t[0], 0.0 if cog_t[1] is not None else None) if (is_neg_w and not s.is_negative) else cog_t
                    lf = all_lf[w.line_start : w.line_end]
                    d_wins.append((w, lf, y_w, is_neg_w, w_cog, has_ll))
                if d_wins:
                    doc_items.append(d_wins)

            if not doc_items:
                continue
            opt.zero_grad(set_to_none=True)
            n_total_wins = float(sum(len(d) for d in doc_items))
            grp_loss_val = 0.0
            grp_stats = {"psbf": 0.0, "rank": 0.0, "exists": 0.0, "cog": 0.0, "xw": 0.0}

            # Partition multi-window docs that exceed effective pack/micro-batch budget (accounting for CUDA pad_align=64):
            # - Mixed polarity (e.g. `[pos, neg]` or `[pos_a, pos_b, neg_c]`) -> exact multi-window GradCache (peak 1 win!)
            # - Same polarity -> split into 1-window micro-batches (zero OOM!)
            eff_doc_budget = min(args.micro_batch_tokens, pack_budget)
            normal_docs = []
            for dw in doc_items:
                dw_lens = [len(x[0].input_ids) for x in dw]
                if _should_split_multi_window_doc(
                    dw_lens,
                    eff_doc_budget=eff_doc_budget,
                    bidir_from_layer=model.bidir_from_layer,
                ):
                    pos_cand = [x for x in dw if not x[3]]
                    neg_cand = [x for x in dw if x[3]]
                    if pos_cand and neg_cand and args.xwin_weight > 0.0:
                        gl, gs_d = _gradcache_cross_window_step(
                            model, loss_fn, pos_cand, neg_cand, device,
                            pad_token_id=pad_id, xwin_weight=args.xwin_weight, denom_wins=n_total_wins,
                            use_bounded_xwin=use_bounded_xwin,
                        )
                        grp_loss_val += gl
                        for sk in grp_stats:
                            grp_stats[sk] += gs_d[sk]
                        continue
                    for x_single in dw:
                        normal_docs.append([x_single])
                    continue
                normal_docs.append(dw)

            normal_docs.sort(key=lambda d: max(len(x[0].input_ids) for x in d))
            k = 0
            while k < len(normal_docs):
                mb_docs = [normal_docs[k]]
                mb_wins = len(normal_docs[k])
                min_l = min(len(x[0].input_ids) for x in normal_docs[k])
                max_l = max(len(x[0].input_ids) for x in normal_docs[k])
                k2 = k + 1
                while k2 < len(normal_docs):
                    dw = normal_docs[k2]
                    add_lens = [len(x[0].input_ids) for x in dw]
                    if _can_pack_windows(
                        min_l,
                        max_l,
                        mb_wins,
                        add_lens,
                        max_pack_wins=args.max_pack_wins,
                        pack_budget=pack_budget,
                        bidir_from_layer=model.bidir_from_layer,
                        ratio_tol=1.35,
                        pad_slack=64,
                        align_64=True,
                    ):
                        mb_docs.append(dw)
                        mb_wins += len(dw)
                        max_l = max(max_l, *add_lens)
                        min_l = min(min_l, *add_lens)
                        k2 += 1
                    else:
                        break
                flat_mb = [x for dw in mb_docs for x in dw]
                outs = model.forward_windows_batch([x[0] for x in flat_mb], [x[1] for x in flat_mb], device, pad_token_id=pad_id)
                mb_loss = torch.zeros((), device=device)
                off = 0
                for dw in mb_docs:
                    d_outs = outs[off : off + len(dw)]
                    off += len(dw)
                    pos_refs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
                    neg_refs: list[tuple[torch.Tensor, torch.Tensor]] = []
                    for (_, _, y_w, is_neg_w, cog_t, has_ll_w), o in zip(dw, d_outs):
                        y_t = torch.from_numpy(y_w).to(device)
                        l_i, info_i = loss_fn(
                            o, y_t, is_negative=is_neg_w, is_closed=cog_t[0], conflict_or_override=cog_t[1], has_line_labels=has_ll_w
                        )
                        mb_loss = mb_loss + l_i / n_total_wins
                        for sk in ("psbf", "rank", "exists", "cog"):
                            grp_stats[sk] += info_i[sk] / n_total_wins
                        if not is_neg_w:
                            pos_refs.append((o.line_logits, y_t, o.exists_logit))
                        else:
                            neg_refs.append((o.line_logits, o.exists_logit))
                    if args.xwin_weight > 0.0 and pos_refs and neg_refs:
                        n_pairs = float(len(pos_refs) * len(neg_refs))
                        l_xw_doc = torch.zeros((), device=device)
                        for p_u, p_y, p_e in pos_refs:
                            for n_u, n_e in neg_refs:
                                l_xw_doc = l_xw_doc + FoveaV1Loss.cross_window_margin(
                                    p_u, p_y, n_u, pos_exists=p_e, neg_exists=n_e,
                                    use_bounded_xwin=use_bounded_xwin,
                                ) / n_pairs
                        mb_loss = mb_loss + (args.xwin_weight * l_xw_doc) / n_total_wins
                        grp_stats["xw"] += float(l_xw_doc.item()) / n_total_wins
                mb_loss.backward()
                grp_loss_val += float(mb_loss.detach().item())
                k = k2

            # Step-0 Non-Zero Gradient Assertion (catches broken grad flows on step 1!)
            if not grad_verified:
                lora_gn = sum(float(p.grad.abs().sum().item()) for p in lora_ps if p.grad is not None)
                head_gn = sum(float(p.grad.abs().sum().item()) for p in head_ps if p.grad is not None)
                assert lora_gn > 0.0 and math.isfinite(lora_gn), f"Step-0 FAIL: zero/NaN LoRA grad ({lora_gn})!"
                assert head_gn > 0.0 and math.isfinite(head_gn), f"Step-0 FAIL: zero/NaN head grad ({head_gn})!"
                if bidir_norm_ps:
                    norm_gn = sum(float(p.grad.abs().sum().item()) for p in bidir_norm_ps if p.grad is not None)
                    assert norm_gn > 0.0 and math.isfinite(norm_gn), f"Step-0 FAIL: zero/NaN bidir norm grad ({norm_gn})!"
                grad_verified = True

            torch.nn.utils.clip_grad_norm_(lora_ps + head_ps, 1.0)
            opt.step()
            sched.step()
            global_step += 1
            if global_step in (1, 5) or global_step % 10 == 0 or gi == len(groups) - 1:
                print(
                    f"  [ep {ep}/{args.epochs} step {global_step}/{total_steps}] loss={grp_loss_val:.4f} "
                    f"(psbf={grp_stats['psbf']:.3f} rk={grp_stats['rank']:.3f} ex={grp_stats['exists']:.3f} cog={grp_stats['cog']:.3f} xw={grp_stats['xw']:.3f}) "
                    f"elapsed={time.perf_counter()-t_start:.0f}s",
                    flush=True,
                )
            if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0 and gi != len(groups) - 1:
                _eval_and_save(f"Ep {ep} Step {global_step}", ep, global_step)
                model.train()
            if args.save_every_steps > 0 and global_step % args.save_every_steps == 0 and gi != len(groups) - 1:
                _save_lora_snapshot(
                    args.out_dir / f"step_{global_step:05d}",
                    model,
                    tokenizer,
                    {
                        "epoch": ep,
                        "step": global_step,
                        "calibration": {"exists_temp": 1.0},
                        "train_hparams": train_hparams,
                    },
                )
                _sync_dir_backup(args.out_dir / f"step_{global_step:05d}", args.drive_backup_dir)
                _save_resume_checkpoint(
                    args.out_dir / "latest_resume.pt",
                    model,
                    opt,
                    sched,
                    rng,
                    epoch=ep,
                    group_idx=gi,
                    epoch_order=order,
                    global_step=global_step,
                    best_comp=best_comp,
                    train_hparams=train_hparams,
                )
                _sync_dir_backup(args.out_dir / "latest_resume.pt", args.drive_backup_dir)
        _eval_and_save(f"Ep {ep}", ep, global_step)
        ep_dir = args.out_dir / f"epoch_{ep:02d}"
        _save_lora_snapshot(
            ep_dir,
            model,
            tokenizer,
            {
                "epoch": ep,
                "step": global_step,
                "calibration": {"exists_temp": 1.0},
                "train_hparams": train_hparams,
            },
        )
        _sync_dir_backup(ep_dir, args.drive_backup_dir)
        _save_resume_checkpoint(
            args.out_dir / "latest_resume.pt",
            model,
            opt,
            sched,
            rng,
            epoch=ep,
            group_idx=len(groups) - 1,
            epoch_order=order,
            global_step=global_step,
            best_comp=best_comp,
            train_hparams=train_hparams,
        )
        _sync_dir_backup(args.out_dir / "latest_resume.pt", args.drive_backup_dir)

    if any(
        d is not None
        for d in (args.export_hf_dir, args.export_bnb_int8_dir, args.export_bnb_nf4_dir, args.export_w8a8_dir, args.export_nf4_dir)
    ):
        if not (args.out_dir / "best_v1_lora").is_dir():
            _save_lora_snapshot(
                args.out_dir / "best_v1_lora",
                model,
                tokenizer,
                {"epoch": args.epochs, "step": global_step, "train_hparams": train_hparams},
            )
        del model, backbone, head, opt, sched
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if _orig_lora_cast_restore is not None:
            _orig_lora_cast_restore[0]._cast_input_dtype = _orig_lora_cast_restore[1]
        if _liger_global_orig is not None:
            import transformers.models.llama.modeling_llama as _llama_mod

            for _k, _v in _liger_global_orig.items():
                setattr(_llama_mod, _k, _v)
            print("Restored native LlamaModel modules before PTQ export/calibration", flush=True)
        hf_dir = args.export_hf_dir or (args.out_dir / "hf_bf16_export")
        val_calib_p = args.val_calib or (args.data_dir / "val_calib.jsonl" if (args.data_dir / "val_calib.jsonl").is_file() else None)
        eff_max_native = int(args.max_native_tokens) if int(args.max_native_tokens) > 0 else int(args.max_tokens)
        skip_4b_layers = [int(x.strip()) for x in str(args.export_bnb_nf4_skip_layers).split(",") if x.strip()]
        rep: dict[str, Any] | None = None
        try:
            rep = _export_v1_bundles(
                args.base_model,
                args.out_dir / "best_v1_lora",
                hf_dir,
                bnb_int8_export_dir=args.export_bnb_int8_dir,
                bnb_nf4_export_dir=args.export_bnb_nf4_dir,
                bnb_nf4_skip_layers=skip_4b_layers,
                w8a8_export_dir=args.export_w8a8_dir,
                nf4_export_dir=args.export_nf4_dir,
                val_calib_path=val_calib_p,
                llm_int8_threshold=args.llm_int8_threshold,
                model_id=args.model_id,
                max_tokens=args.max_tokens,
                max_native_tokens=eff_max_native,
                device=device,
                calib_tau=args.calib_tau,
            )
            (args.out_dir / "export_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        finally:
            if (args.out_dir / "export_report.json").is_file():
                _sync_dir_backup(args.out_dir / "export_report.json", args.drive_backup_dir)
            elif (hf_dir / "export_verification_report.json").is_file():
                _sync_dir_backup(hf_dir / "export_verification_report.json", args.drive_backup_dir)
            for exp_d in (hf_dir, args.export_bnb_int8_dir, args.export_bnb_nf4_dir, args.export_w8a8_dir, args.export_nf4_dir):
                if exp_d is not None and exp_d.is_dir() and (exp_d / "SHA256SUMS").is_file() and (exp_d / MANIFEST_FILENAME).is_file():
                    if rep is not None or exp_d == hf_dir:
                        _sync_dir_backup(exp_d, args.drive_backup_dir)


if __name__ == "__main__":
    main()
