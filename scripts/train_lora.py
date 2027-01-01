"""Joint Matryoshka Dual-Exit (L16 + L22) LoRA/QLoRA + FoveaHeads training for Fovea-3B.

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
import contextlib
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig, LlamaConfig, LlamaModel

from data_factory.schema import FoveaSample, load_jsonl
from fovea.heads import HeadConfig, FoveaHeads, FoveaLoss, cross_window_margin_loss
from fovea.metrics import abstain_auroc, compute_ece, recall_at_frac, roc_auc_score
from fovea.prompt import build_sandwich_windows
from fovea.qk_probe import LlamaQKProbeCapture, aggregate_multilayer_probe_attn
from fovea.runtime import (
    configure_bidirectional_layers,
    discover_exit_dirs,
    load_heads_checkpoint,
    save_heads_checkpoint,
)


def load_nanbeige_as_native_llama(
    base_model: str,
    *,
    qlora: bool = False,
    attn_implementation: str = "sdpa",
    use_liger: bool = False,
) -> LlamaModel:
    """Load Nanbeige4.3-3B Loop-1 (22L) weights directly into native `LlamaModel` with SDPA/FlashAttention.

    Avoids `modeling_nanbeige.py` eager O(N^2) attention and num_loops=2 44L overhead, strips
    `lm_head.weight` at load time, and guarantees 100% weight parity with standard LlamaModel export.
    """
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file as st_load

    if use_liger:
        from liger_kernel.transformers import apply_liger_kernel_to_llama

        apply_liger_kernel_to_llama(
            rope=True,
            rms_norm=True,
            swiglu=True,
            cross_entropy=False,
            fused_linear_cross_entropy=False,
        )
        print("Liger-Kernel enabled for LlamaModel (fused RMSNorm + RoPE + SwiGLU, lossless BF16)", flush=True)

    cfg = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    # Native Llama backbones (e.g. openbmb/MiniCPM5-1B): load directly via `LlamaModel.from_pretrained`
    # so `rotary_emb.inv_freq` stays bit-exact FP32 (never BF16-truncated!).
    if getattr(cfg, "model_type", "") == "llama":
        if qlora:
            return LlamaModel.from_pretrained(
                base_model,
                attn_implementation=attn_implementation,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                ),
                device_map="auto",
            )
        model = LlamaModel.from_pretrained(
            base_model,
            dtype=dtype,
            attn_implementation=attn_implementation,
            low_cpu_mem_usage=True,
        )
        if hasattr(model, "rotary_emb"):
            for rope_attr in ("inv_freq", "original_inv_freq"):
                buf = getattr(model.rotary_emb, rope_attr, None)
                if isinstance(buf, torch.Tensor) and buf.dtype != torch.float32:
                    setattr(model.rotary_emb, rope_attr, buf.to(torch.float32))
        return model

    rp = getattr(cfg, "rope_parameters", None) or {}
    rope_theta = float(rp.get("rope_theta") or getattr(cfg, "rope_theta", None) or 5000000.0)
    head_dim = int(getattr(cfg, "head_dim", None) or (int(cfg.hidden_size) // int(cfg.num_attention_heads)))
    llama_kwargs: dict[str, Any] = dict(
        vocab_size=int(cfg.vocab_size),
        hidden_size=int(cfg.hidden_size),
        intermediate_size=int(cfg.intermediate_size),
        num_hidden_layers=int(cfg.num_hidden_layers),
        num_attention_heads=int(cfg.num_attention_heads),
        num_key_value_heads=int(cfg.num_key_value_heads),
        head_dim=head_dim,
        hidden_act=str(cfg.hidden_act),
        max_position_embeddings=int(cfg.max_position_embeddings),
        rms_norm_eps=float(cfg.rms_norm_eps),
        rope_theta=rope_theta,
        attention_bias=bool(getattr(cfg, "attention_bias", False)),
        mlp_bias=False,
        tie_word_embeddings=False,
    )
    for tok_attr in ("bos_token_id", "eos_token_id", "pad_token_id"):
        tv = getattr(cfg, tok_attr, None)
        if tv is not None:
            llama_kwargs[tok_attr] = tv
    rs = getattr(cfg, "rope_scaling", None)
    if rs is not None:
        llama_kwargs["rope_scaling"] = rs
    llama_cfg = LlamaConfig(**llama_kwargs)
    llama_cfg._attn_implementation = attn_implementation

    base_p = Path(str(base_model))
    snap_dir = base_p if base_p.is_dir() else Path(snapshot_download(base_model, allow_patterns=["*.safetensors", "*.json"]))
    state: dict[str, torch.Tensor] = {}
    for sf in sorted(snap_dir.glob("*.safetensors")):
        shard = st_load(str(sf), device="cpu")
        for k, v in shard.items():
            if k.startswith("lm_head."):
                continue
            nk = k[len("model."):] if k.startswith("model.") else k
            state[nk] = v

    def _instantiate_native_llama() -> LlamaModel:
        """Instantiate `LlamaModel` directly in target `dtype` (halves CPU RAM peak) while keeping RoPE in FP32."""
        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            m = LlamaModel(llama_cfg)
        finally:
            torch.set_default_dtype(prev_dtype)
        if hasattr(m, "rotary_emb"):
            for rope_attr in ("inv_freq", "original_inv_freq"):
                buf = getattr(m.rotary_emb, rope_attr, None)
                if isinstance(buf, torch.Tensor) and buf.dtype != torch.float32:
                    setattr(m.rotary_emb, rope_attr, buf.to(torch.float32))
        return m

    if qlora:
        # Save clean temp LlamaModel keyed by model slug so 3B and Lite-1B never collide
        slug = "".join(c if c.isalnum() else "_" for c in str(base_model))[-48:]
        tmp_dir = Path(f"/tmp/fovea_llama_{slug}")
        if not (tmp_dir / "config.json").is_file():
            m_cpu = _instantiate_native_llama()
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

    model = _instantiate_native_llama()
    missing, unexpected = model.load_state_dict(state, strict=True)
    assert not missing and not unexpected, f"Weight map mismatch: {missing} / {unexpected}"
    del state
    return model


def _unit_rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def _find_decoder_layers(backbone: nn.Module) -> nn.ModuleList | None:
    cur: Any = backbone
    for _ in range(6):
        if hasattr(cur, "layers") and isinstance(cur.layers, nn.ModuleList):
            return cur.layers
        if hasattr(cur, "base_model"):
            cur = cur.base_model
        elif hasattr(cur, "model"):
            cur = cur.model
        else:
            break
    return None


def _sdpa_context(backend: str, device: torch.device):
    if device.type != "cuda" or backend == "auto":
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        mapping = {
            "cudnn": [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION],
            "flash": [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION],
            "efficient": [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION],
        }
        return sdpa_kernel(mapping[backend])
    except Exception:
        return contextlib.nullcontext()


def _build_shared_line_idx(
    line_end_pos: list[int],
    line_rel_toks: list[list[int]] | None,
    doc_start: int,
    seq_len: int,
    need_pool: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    idx_t = torch.tensor(line_end_pos, dtype=torch.long, device=device)
    if not need_pool or not line_rel_toks:
        return idx_t, None, None
    tok_pos_list: list[int] = []
    line_id_list: list[int] = []
    for li, rels in enumerate(line_rel_toks):
        if rels:
            for r in rels:
                ap = doc_start + r
                if 0 <= ap < seq_len:
                    tok_pos_list.append(ap)
                    line_id_list.append(li)
        else:
            tok_pos_list.append(int(line_end_pos[li]))
            line_id_list.append(li)
    tok_idx = torch.tensor(tok_pos_list, dtype=torch.long, device=device)
    line_ids = torch.tensor(line_id_list, dtype=torch.long, device=device)
    return idx_t, tok_idx, line_ids


def _apply_selective_grad_ckpt(backbone: nn.Module, num_layers: int) -> None:
    """Checkpoint only the first `num_layers` decoder layers so 96GB GPUs trade unused VRAM for speed."""
    layers = _find_decoder_layers(backbone)
    if layers is None or num_layers <= 0 or num_layers >= len(layers):
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return
    from torch.utils.checkpoint import checkpoint as _ckpt

    for li in range(num_layers):
        lay = layers[li]
        orig_fwd = lay.forward

        def _make_wrapped(fn):
            def _wrapped(*args, **kwargs):
                if torch.is_grad_enabled():
                    return _ckpt(lambda *a: fn(*a, **kwargs), *args, use_reentrant=False)
                return fn(*args, **kwargs)

            return _wrapped

        lay.forward = _make_wrapped(orig_fwd)  # type: ignore[method-assign]


class FoveaDualExitModel(nn.Module):
    """Single-loop 22L Nanbeige4.3-3B (no lm_head) + Matryoshka L16 & L22 FoveaHeads.

    Automatically taps any requested `aux_layers` (e.g. L12, L16 for multi-layer fusion) and
    optional O(L) `attn_layers` (`Q_probe @ K^T` with 50% Branch Dropout) via lightweight hooks.
    """

    def __init__(
        self,
        backbone: nn.Module,
        heads_l16: FoveaHeads,
        heads_l22: FoveaHeads,
        *,
        rms_norm_eps: float = 1e-5,
        l16_index: int = 16,
        sdpa_backend: str = "auto",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.heads_l16 = heads_l16
        self.heads_l22 = heads_l22
        self.rms_norm_eps = rms_norm_eps
        self.l16_index = int(l16_index)
        self.sdpa_backend = sdpa_backend

        # Tap L16 + any auxiliary hidden layers (e.g. L12) cleanly without output_hidden_states=True
        want_taps = {self.l16_index}
        for h_mod in (heads_l16, heads_l22):
            for li in (getattr(h_mod.cfg, "aux_layers", None) or []):
                want_taps.add(int(li))
        self._tap_layers = sorted(want_taps)
        self._tap_buf: dict[int, torch.Tensor] = {}
        self._tap_active: dict[int, bool] = {}
        self._tap_hooks: list[Any] = []
        self._l16_hook = None  # backward-compatible attribute for parity test toggle

        layers = _find_decoder_layers(backbone)
        if layers is not None and all(1 <= li <= len(layers) for li in self._tap_layers):
            for li in self._tap_layers:
                def _make_tap(layer_1b: int):
                    def _cap(_mod: Any, _inp: Any, out: Any) -> None:
                        if self._tap_active.get(layer_1b, False):
                            self._tap_buf[layer_1b] = out[0] if isinstance(out, tuple) else out
                            self._tap_active[layer_1b] = False
                    return _cap
                h = layers[li - 1].register_forward_hook(_make_tap(li))
                self._tap_hooks.append(h)
                if li == self.l16_index:
                    self._l16_hook = h

        # Optional O(L) Q_probe @ K^T hook capture (zero extra autograd VRAM)
        all_attn_layers = sorted(
            {
                int(x)
                for h_mod in (heads_l16, heads_l22)
                if h_mod.cfg.attn_dim > 0
                for x in (getattr(h_mod.cfg, "attn_layers", None) or [])
            }
        )
        self._qk_capture = LlamaQKProbeCapture(backbone, all_attn_layers) if all_attn_layers else None

        # Optional v0.6 Track 1: top-K bidirectional attention unmasking (`bidir_from_layer`, e.g. 17 -> L17..L22)
        # Uses exact boolean `[B, 1, 1, max_l]` key-valid mask via pre-hook ONLY when right-padding is present (`B>1`),
        # keeping zero-overhead native Flash/cuDNN SDPA `is_causal=False` for unpadded single windows!
        self.bidir_from_layer = max(
            int(getattr(heads_l16.cfg, "bidir_from_layer", 0) or 0),
            int(getattr(heads_l22.cfg, "bidir_from_layer", 0) or 0),
        )
        self._bidir_pad_mask: torch.Tensor | None = None
        self._bidir_hooks: list[Any] = []
        bidir_layers = configure_bidirectional_layers(backbone, self.bidir_from_layer)
        for lay in bidir_layers:
            attn_mod = getattr(lay, "self_attn", None)
            if attn_mod is None:
                continue

            def _inject_bidir_mask(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
                if self._bidir_pad_mask is not None:
                    kwargs = dict(kwargs)
                    kwargs["attention_mask"] = self._bidir_pad_mask
                    return args, kwargs
                return None

            self._bidir_hooks.append(attn_mod.register_forward_pre_hook(_inject_bidir_mask, with_kwargs=True))

    def _run_backbone_taps(
        self, input_ids: torch.Tensor, *, bidir_pad_mask: torch.Tensor | None = None
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
        """Run one pass returning `({layer_1b: [B,T,H]}, h22_batch [B,T,H])` (supports top-K bidirectional unmasking)."""
        eff_backend = "auto" if (bidir_pad_mask is not None and self.sdpa_backend == "flash") else self.sdpa_backend
        self._bidir_pad_mask = bidir_pad_mask
        with _sdpa_context(eff_backend, input_ids.device):
            if self._qk_capture is not None:
                self._qk_capture.begin()
            if self._l16_hook is not None and self._tap_hooks:
                self._tap_buf.clear()
                for li in self._tap_layers:
                    self._tap_active[li] = True
                try:
                    out = self.backbone(input_ids=input_ids, use_cache=False, output_hidden_states=False)
                finally:
                    self._bidir_pad_mask = None
                    for li in self._tap_layers:
                        self._tap_active[li] = False
                    if self._qk_capture is not None:
                        self._qk_capture.end()
                taps = dict(self._tap_buf)
                self._tap_buf.clear()
                h22_batch = out.last_hidden_state
                del out
                if self.l16_index not in taps:
                    raise RuntimeError("L16 forward hook did not capture hidden state")
                return taps, h22_batch

            try:
                out = self.backbone(input_ids=input_ids, use_cache=False, output_hidden_states=True)
            finally:
                self._bidir_pad_mask = None
                if self._qk_capture is not None:
                    self._qk_capture.end()
            taps = {li: out.hidden_states[li] for li in self._tap_layers if li < len(out.hidden_states)}
            h22_batch = out.last_hidden_state
            del out
            return taps, h22_batch

    def _run_backbone_dual(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Backward-compatible wrapper returning `(h16_batch, h22_batch)`."""
        taps, h22_batch = self._run_backbone_taps(input_ids)
        return taps[self.l16_index], h22_batch

    def _score_item_from_taps(
        self,
        taps: dict[int, torch.Tensor],
        h22_batch: torch.Tensor,
        batch_idx: int,
        seq_len: int,
        line_end_pos: list[int],
        line_rel_toks: list[list[int]] | None,
        doc_start: int,
        dec_pos: int,
        line_struct_feats: list[list[float]] | None = None,
    ):
        hs16 = _unit_rms_norm(taps[self.l16_index][batch_idx, :seq_len], self.rms_norm_eps)
        hs22 = h22_batch[batch_idx, :seq_len].float()
        rel = line_rel_toks if line_rel_toks is not None else [[] for _ in line_end_pos]
        need_tok_idx = (
            self.heads_l16.cfg.pooling_mode != "end"
            or self.heads_l22.cfg.pooling_mode != "end"
            or self._qk_capture is not None
        )
        shared_idx = _build_shared_line_idx(line_end_pos, rel, doc_start, seq_len, need_tok_idx, hs16.device)
        idx_t, tok_idx, line_ids = shared_idx

        aux16: list[torch.Tensor] | None = None
        if getattr(self.heads_l16.cfg, "aux_layers", None):
            aux16 = [
                _unit_rms_norm(taps[int(li)][batch_idx, idx_t], self.rms_norm_eps)
                for li in self.heads_l16.cfg.aux_layers
                if int(li) in taps
            ]
        aux22: list[torch.Tensor] | None = None
        if getattr(self.heads_l22.cfg, "aux_layers", None):
            aux22 = [
                _unit_rms_norm(taps[int(li)][batch_idx, idx_t], self.rms_norm_eps)
                for li in self.heads_l22.cfg.aux_layers
                if int(li) in taps
            ]

        a16: torch.Tensor | None = None
        a22: torch.Tensor | None = None
        if self._qk_capture is not None and tok_idx is not None and line_ids is not None:
            qk_map = self._qk_capture.extract_item_qk(batch_idx, seq_len, dec_pos)
            n_lines = len(line_end_pos)
            if self.heads_l16.cfg.attn_dim > 0 and getattr(self.heads_l16.cfg, "attn_layers", None):
                a16 = aggregate_multilayer_probe_attn(qk_map, list(self.heads_l16.cfg.attn_layers), tok_idx, line_ids, n_lines)
            if self.heads_l22.cfg.attn_dim > 0 and getattr(self.heads_l22.cfg, "attn_layers", None):
                a22 = aggregate_multilayer_probe_attn(qk_map, list(self.heads_l22.cfg.attn_layers), tok_idx, line_ids, n_lines)

        sf_t: torch.Tensor | None = None
        if (
            line_struct_feats is not None
            and (getattr(self.heads_l16.cfg, "struct_feat_dim", 0) > 0 or getattr(self.heads_l22.cfg, "struct_feat_dim", 0) > 0)
        ):
            sf_t = torch.tensor(line_struct_feats, dtype=torch.float32, device=hs16.device)

        o16 = self.heads_l16.forward_from_sequence(
            hs16, line_end_pos, rel, doc_start, dec_pos, a16, precomputed_idx=shared_idx, aux_h_lines=aux16, struct_feats=sf_t
        )
        o22 = self.heads_l22.forward_from_sequence(
            hs22, line_end_pos, rel, doc_start, dec_pos, a22, precomputed_idx=shared_idx, aux_h_lines=aux22, struct_feats=sf_t
        )
        return o16, o22

    def forward_window(
        self,
        input_ids: torch.Tensor,
        line_end_pos: list[int],
        dec_pos: int,
        *,
        line_rel_toks: list[list[int]] | None = None,
        doc_start: int = 0,
        line_struct_feats: list[list[float]] | None = None,
    ):
        taps, h22_batch = self._run_backbone_taps(input_ids)
        try:
            return self._score_item_from_taps(
                taps, h22_batch, 0, int(input_ids.shape[1]), line_end_pos, line_rel_toks, doc_start, dec_pos, line_struct_feats
            )
        finally:
            if self._qk_capture is not None:
                self._qk_capture.clear()

    def forward_windows_batch(
        self,
        windows: list[Any],
        device: torch.device,
        *,
        pad_token_id: int = 0,
        pad_align: int = 64,
    ) -> list[tuple[Any, Any]]:
        """Lossless right-padded micro-batch forward (strict pad-mask isolation when bidirectional unmasking is active)."""
        bsz = len(windows)
        if bsz == 0:
            return []
        if bsz == 1 and (
            self.bidir_from_layer > 0
            or device.type != "cuda"
            or pad_align <= 1
            or len(windows[0].input_ids) % pad_align == 0
        ):
            w = windows[0]
            ids = torch.tensor([w.input_ids], dtype=torch.long, device=device)
            return [
                self.forward_window(
                    ids, w.line_end_pos, w.dec_pos,
                    line_rel_toks=w.line_rel_toks, doc_start=w.doc_start,
                    line_struct_feats=getattr(w, "line_struct_feats", None),
                )
            ]

        lens = [len(w.input_ids) for w in windows]
        max_l = max(lens)
        if device.type == "cuda" and pad_align > 1:
            max_l = ((max_l + pad_align - 1) // pad_align) * pad_align
        ids_cpu = torch.full((bsz, max_l), int(pad_token_id), dtype=torch.long)
        for b, w in enumerate(windows):
            ids_cpu[b, : lens[b]] = torch.tensor(w.input_ids, dtype=torch.long)
        if device.type == "cuda":
            ids = ids_cpu.pin_memory().to(device, non_blocking=True)
        else:
            ids = ids_cpu.to(device)

        bidir_pad_mask: torch.Tensor | None = None
        if self.bidir_from_layer > 0 and any(l < max_l for l in lens):
            lens_t = torch.tensor(lens, dtype=torch.long, device=device)
            # [B, 1, 1, max_l] bool: True = valid key token, False = masked right-padding token
            bidir_pad_mask = (torch.arange(max_l, device=device).unsqueeze(0) < lens_t.unsqueeze(1)).unsqueeze(1).unsqueeze(2)
        taps, h22_batch = self._run_backbone_taps(ids, bidir_pad_mask=bidir_pad_mask)

        results: list[tuple[Any, Any]] = []
        try:
            for b, w in enumerate(windows):
                results.append(
                    self._score_item_from_taps(
                        taps,
                        h22_batch,
                        b,
                        lens[b],
                        w.line_end_pos,
                        getattr(w, "line_rel_toks", None),
                        w.doc_start,
                        w.dec_pos,
                        getattr(w, "line_struct_feats", None),
                    )
                )
        finally:
            if self._qk_capture is not None:
                self._qk_capture.clear()
        return results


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


def compute_kd_loss(
    student_out: Any,
    teacher_line_logits: torch.Tensor,
    teacher_abstain_prob: float | None = None,
    teacher_budget_risk: list[float] | None = None,
    *,
    temp: float = 1.5,
) -> torch.Tensor:
    """Soft-logit + abstain + budget-risk knowledge distillation loss (e.g. Fovea-3B -> Fovea-Lite-1B)."""
    s_lg = student_out.line_logits.float()
    t_lg = teacher_line_logits.to(device=s_lg.device, dtype=torch.float32)
    n = min(int(s_lg.shape[0]), int(t_lg.shape[0]))
    if n <= 0:
        return s_lg.sum() * 0.0
    s_lg = s_lg[:n]
    t_lg = t_lg[:n]
    inv_t = 1.0 / max(0.5, float(temp))
    soft_p = torch.sigmoid(t_lg * inv_t)
    loss_line = (
        F.binary_cross_entropy_with_logits(s_lg * inv_t, soft_p) * (float(temp) ** 2)
        + 0.25 * F.smooth_l1_loss(s_lg, t_lg)
    )
    loss = loss_line
    if teacher_abstain_prob is not None:
        t_abs = torch.tensor(float(np.clip(teacher_abstain_prob, 1e-4, 1.0 - 1e-4)), device=s_lg.device, dtype=torch.float32)
        loss = loss + 0.25 * F.binary_cross_entropy_with_logits(student_out.abstain_logit.float().reshape(()), t_abs)
    if teacher_budget_risk and student_out.budget_risk_logits is not None:
        nb = min(len(teacher_budget_risk), int(student_out.budget_risk_logits.shape[0]))
        if nb > 0:
            t_br = torch.tensor(teacher_budget_risk[:nb], device=s_lg.device, dtype=torch.float32).clamp(1e-4, 1.0 - 1e-4)
            loss = loss + 0.25 * F.binary_cross_entropy_with_logits(student_out.budget_risk_logits[:nb].float(), t_br)
    return loss


@dataclass
class _PreparedTrainItem:
    step_i: int
    window: Any
    local_gold: list[int]
    is_neg_w: bool
    paired_neg_w: Any | None
    tok_lens: list[int]
    local_grades: list[float] | None = None
    paired_pos2_w: Any | None = None
    paired_pos2_gold: list[int] | None = None
    paired_pos2_tok_lens: list[int] | None = None
    paired_pos2_grades: list[float] | None = None
    sample_id: str = ""

    @property
    def max_tok_len(self) -> int:
        lens = [len(self.window.input_ids)]
        if self.paired_neg_w is not None:
            lens.append(len(self.paired_neg_w.input_ids))
        if self.paired_pos2_w is not None:
            lens.append(len(self.paired_pos2_w.input_ids))
        return max(lens)

    @property
    def n_windows(self) -> int:
        cnt = 1
        if self.paired_neg_w is not None and self.local_gold:
            cnt += 1
        if self.paired_pos2_w is not None and self.paired_pos2_gold:
            cnt += 1
        return cnt


def _build_local_grades(s: FoveaSample, w: Any) -> list[float] | None:
    meta = s.meta or {}
    l4 = meta.get("level4_lines")
    l3 = meta.get("level3_lines")
    st = meta.get("struct_lines")
    if l4 is None and l3 is None and st is None:
        return None
    l4_set = set(l4 or ())
    l3_set = set(l3 or ())
    st_set = set(st or ())
    grades = [0.0] * (w.line_end - w.line_start)
    for gi in range(w.line_start, w.line_end):
        li = gi - w.line_start
        if gi in l4_set:
            grades[li] = 1.0
        elif gi in l3_set:
            grades[li] = 0.70
        elif gi in st_set:
            grades[li] = 0.35
    return grades


def _prepare_train_item(
    step_i: int,
    s: FoveaSample,
    inc_top: bool,
    choice_seed: int,
    tokenizer: Any,
    max_tokens: int,
    cross_window: bool,
    win_cache: dict[tuple[str, bool], list[Any]] | None = None,
    *,
    graded_utility: bool = False,
    multi_pos_window: bool = False,
) -> _PreparedTrainItem:
    local_rng = random.Random(choice_seed)
    ck = (s.sample_id, inc_top)
    if win_cache is not None and ck in win_cache:
        wins = win_cache[ck]
    else:
        wins = build_sandwich_windows(
            s.query, s.lines, tokenizer, source=s.source, max_tokens=max_tokens, include_top_query=inc_top
        )
        if win_cache is not None:
            win_cache[ck] = wins
    gold_set = set(s.gold_lines)
    pos_wins = [w for w in wins if any(w.line_start <= g < w.line_end for g in gold_set)] if not s.is_negative else []
    neg_wins = [w for w in wins if not any(w.line_start <= g < w.line_end for g in gold_set)]

    paired_pos2_w = None
    if not s.is_negative and len(wins) > 1 and pos_wins:
        if multi_pos_window and len(pos_wins) >= 2:
            w, paired_pos2_w = local_rng.sample(pos_wins, 2)
        else:
            w = local_rng.choice(pos_wins)
        paired_neg_w = local_rng.choice(neg_wins) if (cross_window and neg_wins) else None
    else:
        w = wins[0]
        paired_neg_w = None

    local_gold = [g - w.line_start for g in gold_set if w.line_start <= g < w.line_end]
    is_neg_w = bool(s.is_negative or not local_gold)
    tok_lens = [max(1, len(r)) for r in w.line_rel_toks]
    local_grades = _build_local_grades(s, w) if (graded_utility and not is_neg_w) else None

    p2_gold: list[int] | None = None
    p2_toks: list[int] | None = None
    p2_grades: list[float] | None = None
    if paired_pos2_w is not None:
        p2_gold = [g - paired_pos2_w.line_start for g in gold_set if paired_pos2_w.line_start <= g < paired_pos2_w.line_end]
        if p2_gold:
            p2_toks = [max(1, len(r)) for r in paired_pos2_w.line_rel_toks]
            p2_grades = _build_local_grades(s, paired_pos2_w) if graded_utility else None
        else:
            paired_pos2_w = None

    return _PreparedTrainItem(
        step_i=step_i,
        window=w,
        local_gold=local_gold,
        is_neg_w=is_neg_w,
        paired_neg_w=paired_neg_w if local_gold else None,
        tok_lens=tok_lens,
        local_grades=local_grades,
        paired_pos2_w=paired_pos2_w,
        paired_pos2_gold=p2_gold,
        paired_pos2_tok_lens=p2_toks,
        paired_pos2_grades=p2_grades,
        sample_id=str(s.sample_id),
    )


def pack_micro_batches(
    items: list[_PreparedTrainItem],
    *,
    max_batch_tokens: int,
    max_batch_windows: int = 8,
    max_pad_ratio: float = 1.5,
) -> list[list[_PreparedTrainItem]]:
    """Bucket a grad_accum group by length into low-padding micro-batches (100% same optimizer-step set)."""
    if max_batch_tokens <= 0 or len(items) <= 1:
        return [[it] for it in items]
    ordered = sorted(items, key=lambda it: it.max_tok_len)
    batches: list[list[_PreparedTrainItem]] = []
    cur: list[_PreparedTrainItem] = []
    cur_wins = 0
    cur_min_l = 0
    cur_max_l = 0
    for it in ordered:
        it_l = it.max_tok_len
        it_w = it.n_windows
        if not cur:
            cur = [it]
            cur_wins = it_w
            cur_min_l = it_l
            cur_max_l = it_l
            continue
        new_wins = cur_wins + it_w
        new_max_l = max(cur_max_l, it_l)
        if (
            new_wins <= max_batch_windows
            and new_wins * new_max_l <= max_batch_tokens
            and new_max_l <= int(cur_min_l * max_pad_ratio) + 64
        ):
            cur.append(it)
            cur_wins = new_wins
            cur_max_l = new_max_l
        else:
            batches.append(cur)
            cur = [it]
            cur_wins = it_w
            cur_min_l = it_l
            cur_max_l = it_l
    if cur:
        batches.append(cur)
    return batches


@torch.inference_mode()
def evaluate_samples(
    model: FoveaDualExitModel,
    tokenizer: Any,
    samples: list[FoveaSample],
    device: torch.device,
    *,
    max_tokens: int = 6144,
    eval_batch_tokens: int = 16384,
    eval_max_batch: int = 8,
    prefetch_workers: int = 4,
    cached_windows: list[list[Any]] | None = None,
) -> dict[str, Any]:
    model.eval()
    stats = {
        tag: {"aucs": [], "r15s": [], "r25s": [], "is_negs": [], "abs_logits": [], "risk_logits": [], "risk_labels": [], "pol_feats": [], "pol_r25": []}
        for tag in ("L16", "L22")
    }
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)

    def _build_one(s: FoveaSample):
        return build_sandwich_windows(s.query, s.lines, tokenizer, source=s.source, max_tokens=max_tokens)

    if cached_windows is not None:
        all_wins = cached_windows
    elif prefetch_workers > 1 and len(samples) > 16:
        with ThreadPoolExecutor(max_workers=prefetch_workers) as pool:
            all_wins = list(pool.map(_build_one, samples))
    else:
        all_wins = [_build_one(s) for s in samples]

    merged_list = [
        {"L16": np.full(len(s.lines), -1e9, dtype=np.float32), "L22": np.full(len(s.lines), -1e9, dtype=np.float32)}
        for s in samples
    ]
    w_abs_list = [{"L16": [], "L22": []} for _ in samples]
    w_risk_list = [{"L16": [], "L22": []} for _ in samples]

    flat_jobs = [(si, w) for si, wins in enumerate(all_wins) for w in wins]
    if eval_batch_tokens > 0 and len(flat_jobs) > 1:
        flat_jobs.sort(key=lambda x: len(x[1].input_ids))
        i = 0
        n_jobs = len(flat_jobs)
        while i < n_jobs:
            batch_jobs = [flat_jobs[i]]
            min_l = len(flat_jobs[i][1].input_ids)
            max_l = min_l
            j = i + 1
            while j < n_jobs and len(batch_jobs) < eval_max_batch:
                cand_l = len(flat_jobs[j][1].input_ids)
                new_max = max(max_l, cand_l)
                if (len(batch_jobs) + 1) * new_max <= eval_batch_tokens and new_max <= int(min_l * 1.5) + 64:
                    batch_jobs.append(flat_jobs[j])
                    max_l = new_max
                    j += 1
                else:
                    break
            outs = model.forward_windows_batch([w for _, w in batch_jobs], device, pad_token_id=pad_id)
            for (si, w), (o16, o22) in zip(batch_jobs, outs):
                for tag, o, h_mod in (("L16", o16, model.heads_l16), ("L22", o22, model.heads_l22)):
                    merged_list[si][tag][w.line_start : w.line_end] = np.maximum(
                        merged_list[si][tag][w.line_start : w.line_end], o.line_logits.cpu().numpy()
                    )
                    w_abs_list[si][tag].append(float(o.abstain_logit.item()) * h_mod.cfg.abstain_temp)
                    w_risk_list[si][tag].append(float(o.risk_logits[0].item()) * h_mod.cfg.risk_temp)
            i = j
    else:
        for si, w in flat_jobs:
            ids = torch.tensor([w.input_ids], dtype=torch.long, device=device)
            o16, o22 = model.forward_window(
                ids,
                w.line_end_pos,
                w.dec_pos,
                line_rel_toks=w.line_rel_toks,
                doc_start=w.doc_start,
                line_struct_feats=w.line_struct_feats,
            )
            for tag, o, h_mod in (("L16", o16, model.heads_l16), ("L22", o22, model.heads_l22)):
                merged_list[si][tag][w.line_start : w.line_end] = np.maximum(
                    merged_list[si][tag][w.line_start : w.line_end], o.line_logits.cpu().numpy()
                )
                w_abs_list[si][tag].append(float(o.abstain_logit.item()) * h_mod.cfg.abstain_temp)
                w_risk_list[si][tag].append(float(o.risk_logits[0].item()) * h_mod.cfg.risk_temp)

    for si, s in enumerate(samples):
        n = len(s.lines)
        merged = merged_list[si]
        w_abs = w_abs_list[si]
        w_risk = w_risk_list[si]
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
                o16, o22 = model.forward_window(
                    ids, w.line_end_pos, w.dec_pos, line_rel_toks=w.line_rel_toks, doc_start=w.doc_start
                )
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
                    o16, o22 = model.forward_window(
                        ids, w.line_end_pos, w.dec_pos, line_rel_toks=w.line_rel_toks, doc_start=w.doc_start
                    )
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
    ap.add_argument("--train-file", default="train.jsonl", help="Training JSONL filename inside --data-dir (or absolute path)")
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
    ap.add_argument("--pooling-mode", default="end", choices=["end", "end_mean", "multi"], help="Line hidden readout pooling mode")
    ap.add_argument("--pos-weight-cap", type=float, default=12.0, help="Max BCE pos_weight cap (v0.2=12.0, v0.3 calibrated=2.5)")
    ap.add_argument("--pos-weight-mult", type=float, default=2.0, help="BCE pos_weight sqrt multiplier (v0.2=2.0, v0.3=1.0)")
    ap.add_argument("--smooth-weight", type=float, default=0.05, help="Adjacent same-label smoothness weight")
    ap.add_argument("--boundary-weight", type=float, default=0.0, help="Optional span-boundary cliff margin weight")
    ap.add_argument("--cross-window", action="store_true", help="Sample pos+neg windows from multi-window docs with Cross-Window Margin Loss")
    ap.add_argument("--multi-pos-window", action="store_true", help="v0.6 Exp C: sample 2 distinct positive windows (+ neg window) with cross-positive scale alignment")
    ap.add_argument("--graded-utility", action="store_true", help="v0.6 Exp B1: use 3-tier graded utility targets (L4=1.0, L3=0.70, struct=0.35) from sample.meta")
    ap.add_argument("--direct-delta-u-escalate", action="store_true", help="v0.6 Exp D: supervise L16 escalate_deep_prob directly on strict 20%%-budget Delta-U = U(L22)-U(L16)")
    ap.add_argument("--doc-threshold", action="store_true", help="v0.6 Exp T1: enable per-document dynamic logit threshold head (tau_doc) trained with Soft-F1")
    ap.add_argument("--tau-weight", type=float, default=1.0, help="Soft-F1 loss weight for tau_doc head (detached line_logits)")
    ap.add_argument("--f1-line-weight", type=float, default=0.15, help="Gentle Soft-F1 sharpening weight on line_logits around detached tau_doc")
    ap.add_argument("--bidir-from-layer", type=int, default=0, help="v0.6 Track 1: 1-based layer to switch Causal->Bidirectional (0=off, 17=L17..L22 full bidir)")
    ap.add_argument("--struct-feats", action="store_true", help="v0.6 Track 2: inject 6 deterministic 0-ms line structural features into FoveaHeads")
    ap.add_argument("--listwise-weight", type=float, default=0.0, help="v0.6 Track 2: ListNet KL divergence ranking calibration weight (e.g. 0.30)")
    ap.add_argument("--distant-neg-weight", type=float, default=0.0, help="v0.6 Track 2: extra ranking weight on distant hard negatives (dist>=5 lines, e.g. 0.50)")
    ap.add_argument("--xwin-weight", type=float, default=0.5, help="Weight of cross-window margin loss")
    ap.add_argument("--budget-risk", action="store_true", help="Enable 4-bin Token-Budget miss risk head (10%%/20%%/30%%/50%%)")
    ap.add_argument("--multi-layer", action="store_true", help="Enable L12+L16+L22 pure hidden-state residual fusion")
    ap.add_argument("--qk-probe", action="store_true", help="Enable anti-collapse O(L) Q_probe @ K^T hybrid branch")
    ap.add_argument("--attn-branch-dropout", type=float, default=0.50, help="Branch dropout for --qk-probe (0.50 = dual-mode fallback)")
    ap.add_argument("--max-train-samples", type=int, default=0, help="Optional cap on train samples for fast controlled ablations")
    ap.add_argument("--micro-batch-tokens", type=int, default=0, help="Lossless length-bucketed micro-batch token cap (0=B=1 legacy; 8192-12288 on 96GB GPU)")
    ap.add_argument("--max-micro-batch", type=int, default=8, help="Max windows per micro-batch when --micro-batch-tokens > 0")
    ap.add_argument("--prefetch-workers", type=int, default=4, help="CPU threads for async window tokenization prefetch")
    ap.add_argument("--liger", action="store_true", help="Use lossless Liger-Kernel fused RMSNorm+RoPE+SwiGLU for LlamaModel")
    ap.add_argument("--sdpa-backend", default="auto", choices=["auto", "cudnn", "flash", "efficient"], help="Pin CUDA SDPA kernel preference")
    ap.add_argument("--grad-ckpt-layers", type=int, default=0, help="Selective checkpointing: checkpoint only first K layers (0=all layers when grad-ckpt active)")
    ap.add_argument("--eval-every-steps", type=int, default=0, help="Evaluate VAL/VAL_OOD & update best_dual_lora every N optimizer steps (0=epoch end only)")
    ap.add_argument("--save-every-steps", type=int, default=0, help="Save rolling step_*_lora + atomic latest_resume.pt every N optimizer steps (0=off)")
    ap.add_argument("--keep-last-ckpts", type=int, default=3, help="Max rolling step_*_lora checkpoints to retain (0=keep all)")
    ap.add_argument("--resume-from", type=Path, default=None, help="Resume interrupted run from latest_resume.pt (or run dir containing it)")
    ap.add_argument("--fast-exit-layer", type=int, default=16, help="1-based intermediate Matryoshka fast-exit layer (default: 16)")
    ap.add_argument("--kd-targets", type=Path, default=None, help="Optional teacher soft-logit JSONL (scripts/generate_kd_targets.py) for Lite KD")
    ap.add_argument("--kd-weight", type=float, default=0.5, help="Weight of teacher soft-logit KD loss when --kd-targets is set")
    ap.add_argument("--kd-temp", type=float, default=1.5, help="Soft-logit distillation temperature (>0.5)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    resume_state: dict[str, Any] | None = None
    if args.resume_from is not None:
        rp = args.resume_from / "latest_resume.pt" if args.resume_from.is_dir() else args.resume_from
        if not rp.is_file():
            raise FileNotFoundError(f"Resume state file not found: {rp}")
        resume_state = torch.load(rp, map_location="cpu", weights_only=False)
        print(
            f"Loaded resume state from {rp}: epoch={resume_state['epoch']} group_idx={resume_state['group_idx']} "
            f"global_step={resume_state['global_step']} best_comp={resume_state['best_comp']:.5f}",
            flush=True,
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} | bf16={torch.cuda.is_bf16_supported() if device.type == 'cuda' else False}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    print(
        f"Loading {args.base_model} into native LlamaModel(attn_implementation='sdpa', 22L Loop-1, no lm_head, "
        f"qlora={args.qlora}, liger={args.liger}, micro_batch_tokens={args.micro_batch_tokens})...",
        flush=True,
    )
    use_grad_ckpt = bool(args.grad_ckpt or args.cross_window)
    backbone = load_nanbeige_as_native_llama(
        args.base_model, qlora=args.qlora, attn_implementation="sdpa", use_liger=args.liger
    )
    if args.qlora:
        backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=True)
    else:
        backbone = backbone.to(device)
        if use_grad_ckpt:
            if args.grad_ckpt_layers > 0:
                _apply_selective_grad_ckpt(backbone, args.grad_ckpt_layers)
                print(f"Selective gradient checkpointing enabled on first {args.grad_ckpt_layers} layers", flush=True)
            else:
                backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                print("Gradient checkpointing enabled (non-reentrant, safe for dual-window 8K training)", flush=True)

    hsz = int(backbone.config.hidden_size)
    num_layers = int(backbone.config.num_hidden_layers)
    fast_idx = min(max(1, int(args.fast_exit_layer)), max(1, num_layers - 1))
    fast_tag = f"L{fast_idx}"
    deep_tag = f"L{num_layers}"
    fast_sub = f"heads_l{fast_idx}"
    deep_sub = f"heads_l{num_layers}"
    init_ckpt_dir = Path(resume_state["step_ckpt"]) if resume_state is not None else args.init_from_lora
    if init_ckpt_dir is not None:
        print(f"Warm-starting LoRA + {fast_tag}/{deep_tag} heads from {init_ckpt_dir} ...", flush=True)
        backbone = PeftModel.from_pretrained(backbone, init_ckpt_dir / "lora_adapter", is_trainable=True)
        found_exits = discover_exit_dirs(init_ckpt_dir)
        f_dir = found_exits[0][2] if found_exits else (init_ckpt_dir / fast_sub)
        d_dir = found_exits[-1][2] if len(found_exits) >= 2 else (init_ckpt_dir / deep_sub)
        heads_l16 = load_heads_checkpoint(f_dir, device=device).train()
        heads_l22 = load_heads_checkpoint(d_dir, device=device).train()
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
        num_bb = 4 if args.budget_risk else 0
        num_kv = int(backbone.config.num_key_value_heads)
        aux_l16 = [12] if args.multi_layer else []
        aux_l22 = [12, fast_idx] if args.multi_layer else []
        attn_l16 = [12, fast_idx] if args.qk_probe else []
        attn_l22 = [12, fast_idx, max(fast_idx + 1, num_layers - 3), num_layers] if args.qk_probe else []
        adim_l16 = 2 * num_kv * len(attn_l16)
        adim_l22 = 2 * num_kv * len(attn_l22)
        adrop = args.attn_branch_dropout if args.qk_probe else 0.0
        sf_dim = 6 if args.struct_feats else 0
        heads_l16 = FoveaHeads(
            HeadConfig(
                hidden_size=hsz, attn_dim=adim_l16, d_model=256, num_heads=4, num_layers=2,
                layer_tag=fast_tag, pooling_mode=args.pooling_mode, num_budget_bins=num_bb,
                aux_layers=aux_l16, attn_layers=attn_l16, attn_branch_dropout=adrop,
                use_doc_threshold=args.doc_threshold,
                bidir_from_layer=args.bidir_from_layer if (0 < args.bidir_from_layer <= fast_idx) else 0,
                struct_feat_dim=sf_dim,
            )
        ).to(device)
        heads_l22 = FoveaHeads(
            HeadConfig(
                hidden_size=hsz, attn_dim=adim_l22, d_model=256, num_heads=4, num_layers=2,
                layer_tag=deep_tag, pooling_mode=args.pooling_mode, num_budget_bins=num_bb,
                aux_layers=aux_l22, attn_layers=attn_l22, attn_branch_dropout=adrop,
                use_doc_threshold=args.doc_threshold,
                bidir_from_layer=args.bidir_from_layer,
                struct_feat_dim=sf_dim,
            )
        ).to(device)
    if use_grad_ckpt and not args.qlora and hasattr(backbone, "enable_input_require_grads"):
        backbone.enable_input_require_grads()
    backbone.print_trainable_parameters()

    model = FoveaDualExitModel(
        backbone,
        heads_l16,
        heads_l22,
        rms_norm_eps=float(getattr(backbone.config, "rms_norm_eps", 1e-5)),
        l16_index=fast_idx,
        sdpa_backend=args.sdpa_backend,
    )

    kd_map: dict[str, dict[str, Any]] = {}
    if args.kd_targets is not None:
        if not args.kd_targets.is_file():
            raise FileNotFoundError(f"--kd-targets file not found: {args.kd_targets}")
        for ln in args.kd_targets.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            kd_map[str(obj["sample_id"])] = obj
        print(f"Loaded {len(kd_map)} teacher KD targets from {args.kd_targets} (weight={args.kd_weight}, temp={args.kd_temp})", flush=True)

    tf_p = Path(args.train_file)
    train_path = tf_p if tf_p.is_file() else (args.data_dir / args.train_file)
    train_s = load_jsonl(train_path)
    if args.max_train_samples > 0 and len(train_s) > args.max_train_samples:
        rng_sub = random.Random(args.seed)
        rng_sub.shuffle(train_s)
        train_s = train_s[: args.max_train_samples]
    val_s = load_jsonl(args.data_dir / "val.jsonl")
    val_ood_path = args.val_ood if args.val_ood is not None else (args.data_dir / "val_ood.jsonl")
    val_ood_s = load_jsonl(val_ood_path) if val_ood_path.is_file() else []
    print(
        f"Dataset loaded: train={len(train_s)}, val={len(val_s)}, val_ood={len(val_ood_s)} | "
        f"pooling={args.pooling_mode} pos_w_cap={args.pos_weight_cap} cross_win={args.cross_window} "
        f"multi_pos={args.multi_pos_window} graded={args.graded_utility} delta_u={args.direct_delta_u_escalate} "
        f"bidir_from={args.bidir_from_layer} struct={args.struct_feats} listwise={args.listwise_weight} "
        f"dist_neg={args.distant_neg_weight} doc_thr={args.doc_threshold} budget_risk={args.budget_risk}",
        flush=True,
    )

    loss_fn = FoveaLoss(
        abstain_label_smooth=0.05,
        pos_weight_mult=args.pos_weight_mult,
        pos_weight_cap=args.pos_weight_cap,
        smooth_weight=args.smooth_weight,
        boundary_weight=args.boundary_weight,
        tau_weight=args.tau_weight,
        f1_line_weight=args.f1_line_weight,
        listwise_weight=args.listwise_weight,
        distant_neg_weight=args.distant_neg_weight,
    )
    opt_groups = [
        {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": args.lr_lora, "weight_decay": 0.01},
        {"params": list(model.heads_l16.parameters()) + list(model.heads_l22.parameters()), "lr": args.lr_heads, "weight_decay": 0.02},
    ]
    try:
        opt = torch.optim.AdamW(opt_groups, fused=(device.type == "cuda"))
    except TypeError:
        opt = torch.optim.AdamW(opt_groups)
    total_steps = max(1, (len(train_s) * args.epochs) // args.grad_accum)
    warmup_steps = min(max(8, int(total_steps * 0.05)), max(1, total_steps // 4))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_comp = -1.0
    global_step = 0
    start_epoch = 1
    resume_group_idx = 0
    resume_epoch_rng_state: Any = None
    eval_history: list[dict[str, Any]] = []
    hist_path = args.out_dir / "eval_history.json"
    if resume_state is not None:
        opt.load_state_dict(resume_state["opt"])
        sched.load_state_dict(resume_state["sched"])
        best_comp = float(resume_state["best_comp"])
        global_step = int(resume_state["global_step"])
        start_epoch = int(resume_state["epoch"])
        resume_group_idx = int(resume_state["group_idx"])
        resume_epoch_rng_state = resume_state.get("epoch_start_rng_state")
        if resume_state.get("np_state") is not None:
            np.random.set_state(resume_state["np_state"])
        if resume_state.get("torch_state") is not None:
            torch.set_rng_state(resume_state["torch_state"])
        if hist_path.is_file():
            try:
                eval_history = json.loads(hist_path.read_text(encoding="utf-8"))
            except Exception:
                eval_history = []
    t0 = time.perf_counter()

    def _strict_tok20_recall(lg_t: torch.Tensor, g_indices: list[int], tlens: list[int]) -> float:
        if not g_indices:
            return 1.0
        n_l = int(lg_t.shape[0])
        tl = tlens if len(tlens) == n_l else [1] * n_l
        tot = max(1, sum(tl))
        lim = max(1, int(math.ceil(tot * 0.20)))
        order = torch.argsort(lg_t.detach(), descending=True).tolist()
        gset = set(g_indices)
        acc = 0
        hit = 0
        for idx_i in order:
            if acc + tl[idx_i] > lim:
                continue
            acc += tl[idx_i]
            if idx_i in gset:
                hit += 1
            if acc >= lim:
                break
        return hit / len(gset)

    def _compute_item_loss(
        it: _PreparedTrainItem,
        o16: Any,
        o22: Any,
        neg_out: tuple[Any, Any] | None,
        pos2_out: tuple[Any, Any] | None,
        ep_i: int,
    ) -> torch.Tensor:
        w = it.window
        gmask = torch.zeros(w.line_end - w.line_start, device=device, dtype=torch.float32)
        if it.local_gold:
            gmask[it.local_gold] = 1.0
        grades_t = torch.tensor(it.local_grades, device=device, dtype=torch.float32) if it.local_grades is not None else None
        train_risk = (init_ckpt_dir is not None) or ep_i >= 2 or it.step_i > len(train_s) // 2
        esc_override_16: float | None = None
        if args.direct_delta_u_escalate and train_risk and (not it.is_neg_w) and it.local_gold:
            u16 = _strict_tok20_recall(o16.line_logits, it.local_gold, it.tok_lens)
            u22 = _strict_tok20_recall(o22.line_logits, it.local_gold, it.tok_lens)
            esc_override_16 = 1.0 if (u22 - u16) >= 0.05 else 0.0
        l16, _ = loss_fn(
            o16, gmask, it.is_neg_w, train_risk=train_risk, line_tok_lens=it.tok_lens,
            line_grades=grades_t, escalate_target_override=esc_override_16, return_info=False,
        )
        l22, _ = loss_fn(
            o22, gmask, it.is_neg_w, train_risk=train_risk, line_tok_lens=it.tok_lens,
            line_grades=grades_t, return_info=False,
        )
        reg = args.logit_reg * (o16.line_logits.pow(2).mean() + o22.line_logits.pow(2).mean())
        loss = 0.45 * l16 + 0.55 * l22 + reg

        # Optional teacher soft-logit Knowledge Distillation (Fovea-3B -> Fovea-Lite-1B)
        if kd_map and args.kd_weight > 0.0 and it.sample_id in kd_map:
            kd_rec = kd_map[it.sample_id]
            t_all = kd_rec.get("line_logits") or []
            if len(t_all) >= w.line_end:
                t_slice = torch.tensor(t_all[w.line_start : w.line_end], device=device, dtype=torch.float32)
                t_abs = kd_rec.get("abstain_prob")
                t_br = kd_rec.get("budget_risk_probs")
                kd_deep = compute_kd_loss(o22, t_slice, t_abs, t_br, temp=args.kd_temp)
                kd_fast = compute_kd_loss(o16, t_slice, t_abs, t_br, temp=args.kd_temp)
                loss = loss + args.kd_weight * (0.35 * kd_fast + 0.65 * kd_deep)

        # Optional 2nd positive window (v0.6 Exp C: multi-positive-window joint ranking & scale alignment)
        all_gold_o16 = [o16.line_logits[torch.tensor(it.local_gold, dtype=torch.long, device=device)]] if it.local_gold else []
        all_gold_o22 = [o22.line_logits[torch.tensor(it.local_gold, dtype=torch.long, device=device)]] if it.local_gold else []
        if pos2_out is not None and it.paired_pos2_w is not None and it.paired_pos2_gold:
            o16_p2, o22_p2 = pos2_out
            w2 = it.paired_pos2_w
            gmask2 = torch.zeros(w2.line_end - w2.line_start, device=device, dtype=torch.float32)
            gmask2[it.paired_pos2_gold] = 1.0
            gr2_t = torch.tensor(it.paired_pos2_grades, device=device, dtype=torch.float32) if it.paired_pos2_grades is not None else None
            lp2_16, _ = loss_fn(o16_p2, gmask2, False, train_risk=False, line_tok_lens=it.paired_pos2_tok_lens, line_grades=gr2_t, return_info=False)
            lp2_22, _ = loss_fn(o22_p2, gmask2, False, train_risk=False, line_tok_lens=it.paired_pos2_tok_lens, line_grades=gr2_t, return_info=False)
            g2_idx_t = torch.tensor(it.paired_pos2_gold, dtype=torch.long, device=device)
            p2_g16 = o16_p2.line_logits[g2_idx_t]
            p2_g22 = o22_p2.line_logits[g2_idx_t]
            all_gold_o16.append(p2_g16)
            all_gold_o22.append(p2_g22)
            # Align peak gold logit scales across scattered positive windows (hinge margin 1.0 so neither window drowns out the other)
            align16 = F.relu(torch.abs(all_gold_o16[0].max() - p2_g16.max()) - 1.0)
            align22 = F.relu(torch.abs(all_gold_o22[0].max() - p2_g22.max()) - 1.0)
            loss = loss + 0.5 * (0.45 * lp2_16 + 0.55 * lp2_22) + 0.25 * (0.45 * align16 + 0.55 * align22)

        if neg_out is not None and it.paired_neg_w is not None and all_gold_o16:
            o16_n, o22_n = neg_out
            nw = it.paired_neg_w
            gmask_n = torch.zeros(nw.line_end - nw.line_start, device=device, dtype=torch.float32)
            ln16, _ = loss_fn(o16_n, gmask_n, True, train_risk=False, return_info=False)
            ln22, _ = loss_fn(o22_n, gmask_n, True, train_risk=False, return_info=False)
            xw16 = cross_window_margin_loss(torch.cat(all_gold_o16, dim=0), o16_n.line_logits)
            xw22 = cross_window_margin_loss(torch.cat(all_gold_o22, dim=0), o22_n.line_logits)
            loss = loss + args.xwin_weight * (0.45 * (ln16 * 0.5 + xw16) + 0.55 * (ln22 * 0.5 + xw22))
        return loss

    # Cache tokenized windows in RAM across epochs and repeated mid-epoch evaluations
    need_eval_cache = (args.epochs >= 2) or (args.eval_every_steps > 0)
    train_win_cache: dict[tuple[str, bool], list[Any]] | None = {} if args.epochs >= 2 else None
    val_win_cache: list[list[Any]] | None = None
    val_ood_win_cache: list[list[Any]] | None = None
    eval_bt = max(args.micro_batch_tokens, 16384) if args.micro_batch_tokens > 0 else 16384

    def _save_snapshot(dst_dir: Path, extra_meta: dict[str, Any], policies: dict[str, Any] | None = None) -> None:
        dst_dir.mkdir(parents=True, exist_ok=True)
        model.backbone.save_pretrained(dst_dir / "lora_adapter")
        m16 = dict(extra_meta)
        m22 = dict(extra_meta)
        if policies is not None:
            m16["policy"] = policies["L16"]
            m22["policy"] = policies["L22"]
        save_heads_checkpoint(model.heads_l16, dst_dir / fast_sub, extra_meta=m16)
        save_heads_checkpoint(model.heads_l22, dst_dir / deep_sub, extra_meta=m22)
        tokenizer.save_pretrained(dst_dir)

    def _save_step_and_resume(ep_i: int, next_gi: int, n_ok_i: int, next_log_i: int, run_loss_val: float, ep_rng_st: Any) -> None:
        step_dir = args.out_dir / f"step_{global_step:05d}_lora"
        _save_snapshot(step_dir, {"epoch": ep_i, "global_step": global_step, "samples_seen": n_ok_i})
        payload = {
            "epoch": ep_i,
            "group_idx": next_gi,
            "global_step": global_step,
            "best_comp": best_comp,
            "step_ckpt": str(step_dir),
            "n_ok": n_ok_i,
            "next_log_at": next_log_i,
            "run_loss": run_loss_val,
            "seed": args.seed,
            "epoch_start_rng_state": ep_rng_st,
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "np_state": np.random.get_state(),
            "torch_state": torch.get_rng_state(),
        }
        tmp_p = args.out_dir / "latest_resume.pt.tmp"
        dst_p = args.out_dir / "latest_resume.pt"
        torch.save(payload, tmp_p)
        os.replace(tmp_p, dst_p)
        print(f"  Saved step checkpoint & resume state: {step_dir.name} (step={global_step})", flush=True)
        if args.keep_last_ckpts > 0:
            step_dirs = sorted(p for p in args.out_dir.glob("step_*_lora") if p.is_dir())
            for old_dir in step_dirs[: -args.keep_last_ckpts]:
                shutil.rmtree(old_dir, ignore_errors=True)

    def _run_eval_and_maybe_save_best(label: str, ep_i: int, step_i: int, samples_i: int) -> float:
        nonlocal best_comp, val_win_cache, val_ood_win_cache
        for hm in (model.heads_l16, model.heads_l22):
            hm.cfg.abstain_temp = 1.0
            hm.cfg.risk_temp = 1.0

        if val_win_cache is None and need_eval_cache:
            with ThreadPoolExecutor(max_workers=max(1, int(args.prefetch_workers))) as epool:
                val_win_cache = list(
                    epool.map(lambda s: build_sandwich_windows(s.query, s.lines, tokenizer, source=s.source, max_tokens=args.max_tokens), val_s)
                )
        vm = evaluate_samples(
            model, tokenizer, val_s, device, max_tokens=args.max_tokens,
            eval_batch_tokens=eval_bt, prefetch_workers=args.prefetch_workers,
            cached_windows=val_win_cache,
        )
        c16 = 0.5 * vm["L16"]["auc"] + 0.3 * vm["L16"]["r15"] + 0.2 * vm["L16"]["abs_auroc"]
        c22 = 0.5 * vm["L22"]["auc"] + 0.3 * vm["L22"]["r15"] + 0.2 * vm["L22"]["abs_auroc"]
        val_comp = 0.45 * c16 + 0.55 * c22
        print(
            f"==> {label} VAL     | L16: auc={vm['L16']['auc']:.4f} r15={vm['L16']['r15']*100:.1f}% r25={vm['L16']['r25']*100:.1f}% abs={vm['L16']['abs_auroc']:.4f} | "
            f"L22: auc={vm['L22']['auc']:.4f} r15={vm['L22']['r15']*100:.1f}% r25={vm['L22']['r25']*100:.1f}% abs={vm['L22']['abs_auroc']:.4f}",
            flush=True,
        )

        cal_vm = vm
        comp = val_comp
        vm_ood = None
        if val_ood_s:
            if val_ood_win_cache is None and need_eval_cache:
                with ThreadPoolExecutor(max_workers=max(1, int(args.prefetch_workers))) as epool:
                    val_ood_win_cache = list(
                        epool.map(lambda s: build_sandwich_windows(s.query, s.lines, tokenizer, source=s.source, max_tokens=args.max_tokens), val_ood_s)
                    )
            vm_ood = evaluate_samples(
                model, tokenizer, val_ood_s, device, max_tokens=args.max_tokens,
                eval_batch_tokens=eval_bt, prefetch_workers=args.prefetch_workers,
                cached_windows=val_ood_win_cache,
            )
            o16 = 0.5 * vm_ood["L16"]["auc"] + 0.3 * vm_ood["L16"]["r15"] + 0.2 * vm_ood["L16"]["abs_auroc"]
            o22 = 0.5 * vm_ood["L22"]["auc"] + 0.3 * vm_ood["L22"]["r15"] + 0.2 * vm_ood["L22"]["abs_auroc"]
            ood_comp = 0.45 * o16 + 0.55 * o22
            comp = 0.30 * val_comp + 0.70 * ood_comp
            cal_vm = vm_ood
            print(
                f"==> {label} VAL_OOD | L16: auc={vm_ood['L16']['auc']:.4f} r15={vm_ood['L16']['r15']*100:.1f}% r25={vm_ood['L16']['r25']*100:.1f}% abs={vm_ood['L16']['abs_auroc']:.4f} | "
                f"L22: auc={vm_ood['L22']['auc']:.4f} r15={vm_ood['L22']['r15']*100:.1f}% r25={vm_ood['L22']['r25']*100:.1f}% abs={vm_ood['L22']['abs_auroc']:.4f}",
                flush=True,
            )

        is_best = comp > best_comp
        policies: dict[str, Any] | None = None
        if is_best:
            best_comp = comp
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
            _save_snapshot(best_dir, {"epoch": ep_i, "global_step": step_i, "samples_seen": samples_i, "comp": round(comp, 6)}, policies=policies)
            print(f"  Saved best dual-exit checkpoint to {best_dir} (comp={comp:.5f})", flush=True)
        else:
            print(f"  [Eval {label}] comp={comp:.5f} <= best={best_comp:.5f} (keeping existing best_dual_lora)", flush=True)

        rec: dict[str, Any] = {
            "label": label,
            "epoch": ep_i,
            "global_step": step_i,
            "samples_seen": samples_i,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "comp": round(comp, 6),
            "is_best": is_best,
            "val_l16_auc": round(float(vm["L16"]["auc"]), 4),
            "val_l22_auc": round(float(vm["L22"]["auc"]), 4),
        }
        if vm_ood is not None:
            rec.update({
                "ood_l16_auc": round(float(vm_ood["L16"]["auc"]), 4),
                "ood_l22_auc": round(float(vm_ood["L22"]["auc"]), 4),
                "ood_l22_r15": round(float(vm_ood["L22"]["r15"]), 4),
                "ood_l22_r25": round(float(vm_ood["L22"]["r25"]), 4),
                "ood_l22_abs": round(float(vm_ood["L22"]["abs_auroc"]), 4),
            })
        if policies is not None:
            rec["safe_fold_l16"] = policies["L16"]["val_safe_fold_rate"]
            rec["safe_fold_l22"] = policies["L22"]["val_safe_fold_rate"]
        eval_history.append(rec)
        hist_path.write_text(json.dumps(eval_history, indent=2), encoding="utf-8")

        for hm in (model.heads_l16, model.heads_l22):
            hm.cfg.abstain_temp = 1.0
            hm.cfg.risk_temp = 1.0
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model.train()
        return comp

    # Anchor best_dual_lora at Step 0 when warm-starting with step-level eval so we NEVER regress below the warm-start baseline
    if args.init_from_lora is not None and resume_state is None and args.eval_every_steps > 0:
        print("=== Running Step-0 baseline eval on warm-start checkpoint ===", flush=True)
        _run_eval_and_maybe_save_best("Step 0 (init)", ep_i=0, step_i=0, samples_i=0)

    for ep in range(start_epoch, args.epochs + 1):
        model.train()
        if resume_state is not None and ep == start_epoch and resume_epoch_rng_state is not None:
            rng.setstate(resume_epoch_rng_state)
            ep_start_rng_state = resume_epoch_rng_state
            start_gi = resume_group_idx
            run_loss_t = torch.tensor(float(resume_state.get("run_loss", 0.0)), device=device, dtype=torch.float32)
            n_ok = int(resume_state.get("n_ok", 0))
            next_log_at = int(resume_state.get("next_log_at", 200))
        else:
            ep_start_rng_state = rng.getstate()
            start_gi = 0
            run_loss_t = torch.zeros((), device=device, dtype=torch.float32)
            n_ok = 0
            next_log_at = 200

        rng.shuffle(train_s)
        opt.zero_grad(set_to_none=True)

        # Pre-generate deterministic per-sample flags on main thread so async CPU prefetch is 100% seed-reproducible
        plan = [
            (idx + 1, train_s[idx], rng.random() >= args.top_query_dropout, rng.randint(0, 2**31 - 1))
            for idx in range(len(train_s))
        ]
        groups = [plan[i : i + args.grad_accum] for i in range(0, len(plan), args.grad_accum)]
        if start_gi >= len(groups):
            print(f"Epoch {ep} already completed at resume (group_idx={start_gi}/{len(groups)}); running end-of-epoch eval.", flush=True)

        def _prep_group(grp: list[tuple[int, FoveaSample, bool, int]]) -> list[_PreparedTrainItem]:
            return [
                _prepare_train_item(
                    si, s, inc_t, cseed, tokenizer, args.max_tokens, args.cross_window, train_win_cache,
                    graded_utility=args.graded_utility, multi_pos_window=args.multi_pos_window,
                )
                for si, s, inc_t, cseed in grp
            ]

        n_workers = max(1, int(args.prefetch_workers)) if args.micro_batch_tokens > 0 or args.prefetch_workers > 1 else 1
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            # Prefetch up to 3 grad_accum groups ahead (48 samples) so CPU tokenization overlaps 100% with GPU
            futs: dict[int, Any] = {}
            submit_idx = start_gi
            while submit_idx < min(start_gi + 3, len(groups)):
                futs[submit_idx] = pool.submit(_prep_group, groups[submit_idx])
                submit_idx += 1

            for gi in range(start_gi, len(groups)):
                prepared_group = futs.pop(gi).result()
                if submit_idx < len(groups):
                    futs[submit_idx] = pool.submit(_prep_group, groups[submit_idx])
                    submit_idx += 1

                micro_batches = pack_micro_batches(
                    prepared_group,
                    max_batch_tokens=args.micro_batch_tokens,
                    max_batch_windows=args.max_micro_batch,
                )
                for mb in micro_batches:
                    mb_wins: list[Any] = []
                    pos_slots: list[int] = []
                    neg_slots: list[int | None] = []
                    pos2_slots: list[int | None] = []
                    for it in mb:
                        pos_slots.append(len(mb_wins))
                        mb_wins.append(it.window)
                        if it.paired_neg_w is not None and it.local_gold:
                            neg_slots.append(len(mb_wins))
                            mb_wins.append(it.paired_neg_w)
                        else:
                            neg_slots.append(None)
                        if it.paired_pos2_w is not None and it.paired_pos2_gold:
                            pos2_slots.append(len(mb_wins))
                            mb_wins.append(it.paired_pos2_w)
                        else:
                            pos2_slots.append(None)

                    outs = model.forward_windows_batch(mb_wins, device, pad_token_id=pad_id)
                    mb_losses: list[torch.Tensor] = []
                    for it, ps, ns, p2s in zip(mb, pos_slots, neg_slots, pos2_slots):
                        o16, o22 = outs[ps]
                        neg_o = outs[ns] if ns is not None else None
                        pos2_o = outs[p2s] if p2s is not None else None
                        loss_i = _compute_item_loss(it, o16, o22, neg_o, pos2_o, ep)
                        mb_losses.append(loss_i)
                        run_loss_t += loss_i.detach()
                        n_ok += 1
                    (torch.stack(mb_losses).sum() / args.grad_accum).backward()

                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                if n_ok >= next_log_at or n_ok == len(train_s):
                    cur_lr = opt.param_groups[0]["lr"]
                    print(
                        f"  [ep {ep}/{args.epochs} step {global_step}] {n_ok}/{len(train_s)} "
                        f"loss={float(run_loss_t.item())/max(n_ok,1):.4f} lr={cur_lr:.2e} "
                        f"elapsed={time.perf_counter()-t0:.0f}s",
                        flush=True,
                    )
                    while next_log_at <= n_ok:
                        next_log_at += 200

                is_last_group = (gi == len(groups) - 1)
                if args.eval_every_steps > 0 and (global_step % args.eval_every_steps == 0) and not is_last_group:
                    _run_eval_and_maybe_save_best(f"Ep {ep} Step {global_step}", ep_i=ep, step_i=global_step, samples_i=n_ok)

                if args.save_every_steps > 0 and (global_step % args.save_every_steps == 0) and not is_last_group:
                    _save_step_and_resume(ep, gi + 1, n_ok, next_log_at, float(run_loss_t.item()), ep_start_rng_state)

        _run_eval_and_maybe_save_best(f"Ep {ep}", ep_i=ep, step_i=global_step, samples_i=n_ok)

        # Always keep per-epoch snapshot on multi-epoch runs (and save resume state if step-saving enabled)
        if args.epochs >= 2:
            ep_dir = args.out_dir / f"epoch_{ep}_lora"
            _save_snapshot(ep_dir, {"epoch": ep, "global_step": global_step, "samples_seen": n_ok})
            print(f"  Saved epoch backup checkpoint to {ep_dir}", flush=True)
        if args.save_every_steps > 0:
            _save_step_and_resume(ep + 1, 0, 0, 200, 0.0, rng.getstate())

    # Reload winning best_dual_lora before final heldout_31 eval so heldout_31_report.json matches exported weights!
    best_dir = args.out_dir / "best_dual_lora"
    if best_dir.is_dir():
        try:
            model.backbone.load_adapter(str(best_dir / "lora_adapter"), adapter_name="best_eval")
            model.backbone.set_adapter("best_eval")
            model.heads_l16 = load_heads_checkpoint(best_dir / fast_sub, device=device).eval()
            model.heads_l22 = load_heads_checkpoint(best_dir / deep_sub, device=device).eval()
            print(f"Reloaded winning checkpoint {best_dir} for zero-leakage heldout_31 eval.", flush=True)
        except Exception as e:
            print(f"WARN: could not reload {best_dir} for heldout_31 eval ({e}); evaluating final weights.", flush=True)

    # Post-training strict zero-leakage report on heldout_31_eval.jsonl (NEVER touched above!)
    held_p = args.data_dir / "heldout_31_eval.jsonl"
    if not held_p.is_file():
        alt_held = Path(__file__).resolve().parent.parent / "data" / "v3" / "heldout_31_eval.jsonl"
        if alt_held.is_file():
            held_p = alt_held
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
