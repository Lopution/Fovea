"""Standalone inference & SAFE_FOLD / FOCUS_MAP / ABSTAIN runtime for Fovea-3B."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save

from fovea.heads import HeadConfig, SpotlightHeads


@dataclass
class CompiledResult:
    mode: str  # "SAFE_FOLD" | "FOCUS_MAP" | "ABSTAIN" | "LOOP2_ESCALATE"
    line_logits: np.ndarray
    abstain_prob: float
    safe_fold_prob: float
    escalate_deep_prob: float
    kept_indices: list[int] = field(default_factory=list)
    ms: float = 0.0
    hops_used: int = 1
    input_tokens: int = 0
    exit_layer: str = "L22"


def select_hop_anchors(
    hop_logits: np.ndarray,
    lines: list[str],
    seen_anchors: set[int],
    *,
    min_logit: float = 1.2,
    rel_margin: float = 1.5,
    max_anchors: int = 2,
) -> list[int]:
    """Pick unseen high-confidence frontier anchor line indices for the next multi-hop pass.

    Domain-agnostic: picks only unseen non-empty lines scoring >= `min_logit` and within
    `rel_margin` of the highest-scoring unseen line on this hop (prevents distractor drift).
    """
    n = min(len(hop_logits), len(lines))
    if n == 0 or max_anchors <= 0:
        return []
    order = np.argsort(-hop_logits[:n])
    best_unseen: float | None = None
    picked: list[int] = []
    for raw_idx in order:
        i = int(raw_idx)
        if i in seen_anchors:
            continue
        score = float(hop_logits[i])
        if score < min_logit:
            break
        if not lines[i].strip():
            continue
        if best_unseen is None:
            best_unseen = score
        elif best_unseen - score > rel_margin:
            break
        # 1D NMS: avoid picking Conv1d (kernel=5) halo lines right next to an already-picked peak
        if any(abs(i - p) <= 4 for p in picked):
            continue
        picked.append(i)
        if len(picked) >= max_anchors:
            break
    return picked


def build_hop_query(
    orig_query: str,
    frontier_lines: list[str],
    *,
    max_chars: int = 580,
) -> str:
    """Build a frontier-first domain-agnostic next-hop query so new references dominate causal attention."""
    base = " ".join(orig_query.strip().split())
    anchors = [" ".join(ln.strip().split())[:160] for ln in frontier_lines if ln.strip()]
    if not anchors:
        return base[:max_chars]
    bridge = " ; ".join(anchors)
    prefix = f"Find definitions, values, or next references for: {bridge}"
    rem = max_chars - len(prefix) - 12
    if rem >= 40 and base:
        return f"{prefix} (goal: {base[:rem].rstrip()})"[:max_chars]
    return prefix[:max_chars]


def save_heads_checkpoint(heads: SpotlightHeads, out_dir: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in heads.state_dict().items()}
    st_save(state, str(out / "spotlight_heads.safetensors"))
    cfg = heads.cfg.to_dict()
    if extra_meta:
        cfg["meta"] = extra_meta
    (out / "spotlight_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def load_heads_checkpoint(ckpt_dir: str | Path, device: str | torch.device = "cuda") -> SpotlightHeads:
    ckpt = Path(ckpt_dir)
    cfg = HeadConfig.from_dict(json.loads((ckpt / "spotlight_config.json").read_text(encoding="utf-8")))
    heads = SpotlightHeads(cfg).to(device).eval()
    state = st_load(str(ckpt / "spotlight_heads.safetensors"))
    heads.load_state_dict({k: v.to(device) for k, v in state.items()})
    return heads


@torch.no_grad()
def score_window_features(
    heads: SpotlightHeads,
    window_feats: list[Any],
    n_lines: int,
    *,
    abstain_thresh: float = 0.55,
    safe_fold_thresh: float = 0.55,
    escalate_thresh: float = 0.65,
    keep_frac: float = 0.20,
    context_pad: int = 2,
) -> CompiledResult:
    """Merge single or multi-window scores into document-level line logits & routing mode."""
    device = next(heads.parameters()).device
    layer_tag = heads.cfg.layer_tag
    use_attn = heads.cfg.attn_dim > 0

    merged = np.full(n_lines, -1e9, dtype=np.float32)
    abstain_probs: list[float] = []
    safe_probs: list[float] = []
    esc_probs: list[float] = []
    total_ms = 0.0

    for wf in window_feats:
        total_ms += float(wf.ms)
        if layer_tag == "L22" and wf.h_line_l22 is not None:
            hl = torch.from_numpy(wf.h_line_l22).to(device)
            hd = torch.from_numpy(wf.h_dec_l22).to(device)
        else:
            hl = torch.from_numpy(wf.h_line_l16).to(device)
            hd = torch.from_numpy(wf.h_dec_l16).to(device)
        al = torch.from_numpy(wf.a_line).to(device) if use_attn else None

        out = heads(hl, hd, al)
        logits_np = out.line_logits.cpu().numpy()
        s, e = wf.line_start, wf.line_end
        merged[s:e] = np.maximum(merged[s:e], logits_np)
        abstain_probs.append(float(out.abstain_prob.item()))
        safe_probs.append(float(out.safe_fold_prob.item()))
        esc_probs.append(float(out.escalate_deep_prob.item()))

    # Across windows: document abstains only if ALL windows abstain (min abstain_prob)
    doc_abstain = float(min(abstain_probs)) if abstain_probs else 1.0
    doc_safe = float(min(safe_probs)) if safe_probs else 0.0
    doc_esc = float(max(esc_probs)) if esc_probs else 0.0

    if doc_abstain >= abstain_thresh:
        mode = "ABSTAIN"
        kept: list[int] = []
    else:
        k = max(1, int(round(n_lines * keep_frac)))
        top_idx = np.argsort(-merged)[:k].tolist()
        kept_set: set[int] = set()
        for idx in top_idx:
            for j in range(max(0, idx - context_pad), min(n_lines, idx + context_pad + 1)):
                kept_set.add(j)
        kept = sorted(kept_set)
        if doc_safe >= safe_fold_thresh:
            mode = "SAFE_FOLD"
        elif doc_esc >= escalate_thresh:
            mode = "LOOP2_ESCALATE"
        else:
            mode = "FOCUS_MAP"

    return CompiledResult(
        mode=mode,
        line_logits=merged,
        abstain_prob=doc_abstain,
        safe_fold_prob=doc_safe,
        escalate_deep_prob=doc_esc,
        kept_indices=kept,
        ms=total_ms,
    )
