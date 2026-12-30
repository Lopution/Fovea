"""Standalone inference & SAFE_FOLD / FOCUS_MAP / ABSTAIN runtime for Fovea-3B."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save

from fovea.heads import HeadConfig, SpotlightHeads
from fovea.qk_probe import LlamaQKProbeCapture, aggregate_multilayer_probe_attn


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
    budget_risk_probs: list[float] | None = None  # v0.3+ [P(miss_90% | 10%, 20%, 30%, 50% token budget)]
    requested_exit_layer: str = "L22"
    rerank_applied: bool = False
    windows_scored: int = 1
    rerank_candidate_count: int = 0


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


def decode_hysteresis_spans(
    probs: np.ndarray,
    *,
    t_high: float = 0.60,
    t_low: float = 0.35,
    max_gap: int = 2,
) -> list[int]:
    """Two-threshold hysteresis contiguous-span decoder (0 ms, eliminates single-threshold holes in long blocks).

    1. Seeds kept regions at every line with `probs[i] >= t_high`.
    2. Expands left/right from seeds while `probs[j] >= t_low`.
    3. Bridges gaps of `<= max_gap` lines between two kept regions (e.g. blank lines / closing braces).
    """
    n = int(len(probs))
    if n == 0:
        return []
    kept = [False] * n
    for i in range(n):
        if float(probs[i]) >= t_high:
            kept[i] = True
            j = i - 1
            while j >= 0 and not kept[j] and float(probs[j]) >= t_low:
                kept[j] = True
                j -= 1
            j = i + 1
            while j < n and not kept[j] and float(probs[j]) >= t_low:
                kept[j] = True
                j += 1
    if max_gap > 0:
        idx = [i for i, v in enumerate(kept) if v]
        for a, b in zip(idx, idx[1:]):
            if 1 < (b - a) <= max_gap + 1:
                for k in range(a + 1, b):
                    kept[k] = True
    return [i for i, v in enumerate(kept) if v]


_VITERBI_BOUNDARY_RE = re.compile(
    r"^\s*(?:def |async def |class |fn |pub fn |func |function |impl |struct |interface |diff --git |@@ |--- |\+\+\+ |=== |# |// |/\*|\{\s*$|\}\s*$)"
)


def decode_viterbi_spans(
    logits: np.ndarray,
    *,
    tau: float = 0.0,
    switch_penalty: float = 1.6,
    lines: list[str] | None = None,
    struct_aware: bool = True,
) -> list[int]:
    """Exact O(N) 2-state Viterbi global MAP contiguous-span decoder (~0.1 ms, zero model overhead).

    Maximizes `sum_i z_i * (logits[i] - tau) - sum_{i>=1} lam_i * I[z_i != z_{i-1}]`.
    When `struct_aware=True` and `lines` is given, transitions inside an indented block pay
    1.45x switch penalty (eliminating mid-function Swiss-cheese holes) while natural structural
    boundaries (blank lines, def/class/func, dedent, diff headers) pay 0.65x.
    """
    n = len(logits)
    if n == 0:
        return []
    gain = np.asarray(logits, dtype=np.float64) - float(tau)
    lam = float(switch_penalty)
    if struct_aware and lines is not None and len(lines) == n:
        indents = [len(ln.expandtabs(4)) - len(ln.expandtabs(4).lstrip(" ")) if ln.strip() else -1 for ln in lines]
        lams = np.full(n, lam, dtype=np.float64)
        for i in range(1, n):
            cur_s = lines[i].strip()
            prev_s = lines[i - 1].strip()
            if not cur_s or not prev_s or _VITERBI_BOUNDARY_RE.match(lines[i]):
                lams[i] = lam * 0.65
            elif indents[i] >= 0 and indents[i - 1] >= 0:
                if indents[i] < indents[i - 1]:
                    lams[i] = lam * 0.75
                elif indents[i] >= indents[i - 1] and indents[i] >= 4:
                    lams[i] = lam * 1.45
    else:
        lams = np.full(n, lam, dtype=np.float64)

    back0 = np.zeros(n, dtype=np.int8)
    back1 = np.zeros(n, dtype=np.int8)
    dp0 = 0.0
    dp1 = float(gain[0]) - lam * 0.5
    for i in range(1, n):
        c = float(lams[i])
        stay0 = dp0
        sw10 = dp1 - c
        if stay0 >= sw10:
            ndp0, b0 = stay0, 0
        else:
            ndp0, b0 = sw10, 1
        stay1 = dp1 + float(gain[i])
        sw01 = dp0 - c + float(gain[i])
        if stay1 >= sw01:
            ndp1, b1 = stay1, 1
        else:
            ndp1, b1 = sw01, 0
        back0[i] = b0
        back1[i] = b1
        dp0, dp1 = ndp0, ndp1

    state = 1 if (dp1 - lam * 0.5) > dp0 else 0
    z = [0] * n
    z[n - 1] = state
    for i in range(n - 1, 0, -1):
        state = int(back1[i] if state == 1 else back0[i])
        z[i - 1] = state
    return [i for i, v in enumerate(z) if v == 1]


@torch.no_grad()
def forward_llama_with_heads(
    model: Any,
    heads: SpotlightHeads,
    win: Any,
    device: torch.device | str,
    eps: float = 1e-5,
    *,
    qk_capture: LlamaQKProbeCapture | None = None,
):
    """Canonical single-window forward for HuggingFace `LlamaModel` + any v0.2/v0.3/v0.4 `SpotlightHeads`.

    Automatically handles L16/L22 exit, `pooling_mode`, multi-layer `aux_layers`, and O(L) `attn_layers`.
    """
    ids = torch.tensor([win.input_ids], dtype=torch.long, device=device)
    layer_tag = heads.cfg.layer_tag.upper()
    aux_layers = list(getattr(heads.cfg, "aux_layers", None) or [])
    attn_layers = list(getattr(heads.cfg, "attn_layers", None) or [])
    need_hidden = (layer_tag == "L16") or bool(aux_layers)

    own_cap = None
    cap = qk_capture
    if attn_layers and heads.cfg.attn_dim > 0 and cap is None:
        own_cap = LlamaQKProbeCapture(model, attn_layers)
        cap = own_cap

    if cap is not None and attn_layers:
        cap.begin()
    try:
        out = model(input_ids=ids, use_cache=False, output_hidden_states=need_hidden)
    finally:
        if cap is not None and attn_layers:
            cap.end()

    if layer_tag == "L16" and out.hidden_states is not None and len(out.hidden_states) > 16:
        xf = out.hidden_states[16][0].float()
        hs_final = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    else:
        hs_final = out.last_hidden_state[0].float()

    idx_t = torch.tensor(win.line_end_pos, dtype=torch.long, device=device)
    aux_h_lines: list[torch.Tensor] | None = None
    if aux_layers and out.hidden_states is not None:
        aux_h_lines = []
        for li in aux_layers:
            if li < len(out.hidden_states):
                ah = out.hidden_states[li][0, idx_t].float()
                aux_h_lines.append(ah * torch.rsqrt(ah.pow(2).mean(dim=-1, keepdim=True) + eps))

    a_line: torch.Tensor | None = None
    if attn_layers and heads.cfg.attn_dim > 0 and cap is not None:
        qk_map = cap.extract_item_qk(0, len(win.input_ids), win.dec_pos)
        cap.clear()
        tok_pos_list: list[int] = []
        line_id_list: list[int] = []
        seq_len = len(win.input_ids)
        for li_idx, rels in enumerate(win.line_rel_toks):
            if rels:
                for r in rels:
                    ap = win.doc_start + r
                    if 0 <= ap < seq_len:
                        tok_pos_list.append(ap)
                        line_id_list.append(li_idx)
            else:
                tok_pos_list.append(int(win.line_end_pos[li_idx]))
                line_id_list.append(li_idx)
        tok_idx = torch.tensor(tok_pos_list, dtype=torch.long, device=device)
        line_ids = torch.tensor(line_id_list, dtype=torch.long, device=device)
        a_line = aggregate_multilayer_probe_attn(qk_map, attn_layers, tok_idx, line_ids, len(win.line_end_pos))

    if own_cap is not None:
        for h in own_cap._handles:
            h.remove()

    return heads.forward_from_sequence(
        hs_final,
        win.line_end_pos,
        win.line_rel_toks,
        win.doc_start,
        win.dec_pos,
        a_line,
        aux_h_lines=aux_h_lines,
    )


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
