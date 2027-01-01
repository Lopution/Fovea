"""Standalone inference & SAFE_FOLD / FOCUS_MAP / ABSTAIN runtime for Fovea-3B."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save

from fovea.backends import CompiledResult
from fovea.heads import HeadConfig, SpotlightHeads
from fovea.qk_probe import LlamaQKProbeCapture, aggregate_multilayer_probe_attn


def select_hop_anchors(
    hop_logits: np.ndarray,
    lines: list[str],
    seen_anchors: set[int],
    *,
    min_logit: float = 0.0,
    min_above_median: float = 2.5,
    rel_margin: float = 1.5,
    max_anchors: int = 2,
) -> list[int]:
    """Pick unseen high-confidence frontier anchor line indices for the next multi-hop pass.

    Domain-agnostic: picks unseen non-empty lines scoring >= `max(min_logit, median + min_above_median)`
    and within `rel_margin` of the highest-scoring unseen line on this hop (works across both v0.2 and
    calibrated v0.5/v0.6 logit scales without triggering on noisy flat documents).
    """
    n = min(len(hop_logits), len(lines))
    if n == 0 or max_anchors <= 0:
        return []
    eff_floor = max(float(min_logit), float(np.median(hop_logits[:n])) + float(min_above_median))
    order = np.argsort(-hop_logits[:n])
    best_unseen: float | None = None
    picked: list[int] = []
    for raw_idx in order:
        i = int(raw_idx)
        if i in seen_anchors:
            continue
        score = float(hop_logits[i])
        if score < eff_floor:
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


def configure_bidirectional_layers(backbone: Any, bidir_from_layer: int) -> list[Any]:
    """Set `self_attn.is_causal = False` on 1-based layers `>= bidir_from_layer` (0 = all causal).

    Works on bare `LlamaModel`, `LlamaForCausalLM`, and `PeftModel`-wrapped backbones.
    Returns the list of decoder layers modified to bidirectional mode.
    """
    cur = backbone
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
        return []
    bidir_layers: list[Any] = []
    for idx0, lay in enumerate(layers):
        attn = getattr(lay, "self_attn", None)
        if attn is None:
            continue
        is_bidir = bool(bidir_from_layer > 0 and (idx0 + 1) >= bidir_from_layer)
        attn.is_causal = not is_bidir
        if is_bidir:
            bidir_layers.append(lay)
    return bidir_layers


_EXIT_DIR_RE = re.compile(r"^heads_l(\d+)$")


def discover_exit_dirs(model_dir: str | Path) -> list[tuple[int, str, Path]]:
    """Discover numeric Matryoshka exit head dirs (`heads_l16`, `heads_l22`, `heads_l24`, ...) sorted by layer."""
    root = Path(model_dir)
    found: list[tuple[int, str, Path]] = []
    if not root.is_dir():
        return found
    for sub in root.iterdir():
        if not sub.is_dir():
            continue
        m = _EXIT_DIR_RE.match(sub.name)
        if m and (sub / "spotlight_config.json").is_file():
            idx = int(m.group(1))
            found.append((idx, f"L{idx}", sub))
    found.sort(key=lambda x: x[0])
    return found


def resolve_exit_name(requested: str, available: list[str]) -> str:
    """Resolve explicit (`L16`, `L22`, `L24`), alias (`FAST`, `DEEP`, `AUTO`), or legacy `L22`->deep exit."""
    req = (requested or "DEEP").strip().upper()
    if req == "AUTO":
        return "AUTO"
    if not available:
        return req
    ordered = sorted(available, key=lambda s: int(s[1:]) if s.startswith("L") and s[1:].isdigit() else 999)
    if req in ordered:
        return req
    if req == "FAST":
        return ordered[0]
    if req in ("DEEP", "L22"):
        return ordered[-1]
    return ordered[-1]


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
    """Canonical single-window forward for HuggingFace `LlamaModel` + any v0.2/v0.3/v0.4/v0.6 `SpotlightHeads`.

    Automatically handles dynamic Matryoshka exits (`L16`/`L22`/`L24`), `pooling_mode`,
    `struct_feat_dim`, `bidir_from_layer`, multi-layer `aux_layers`, and O(L) `attn_layers`.
    """
    ids = torch.tensor([win.input_ids], dtype=torch.long, device=device)
    layer_tag = heads.cfg.layer_tag.upper()
    aux_layers = list(getattr(heads.cfg, "aux_layers", None) or [])
    attn_layers = list(getattr(heads.cfg, "attn_layers", None) or [])
    bidir_from = int(getattr(heads.cfg, "bidir_from_layer", 0) or 0)
    configure_bidirectional_layers(model, bidir_from)
    n_model_layers = int(getattr(getattr(model, "config", None), "num_hidden_layers", 22))
    req_layer_num = int(layer_tag[1:]) if (layer_tag.startswith("L") and layer_tag[1:].isdigit()) else n_model_layers
    is_intermediate_exit = 0 < req_layer_num < n_model_layers
    need_hidden = is_intermediate_exit or bool(aux_layers)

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

    if is_intermediate_exit and out.hidden_states is not None and len(out.hidden_states) > req_layer_num:
        xf = out.hidden_states[req_layer_num][0].float()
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

    sf_t: torch.Tensor | None = None
    if getattr(heads.cfg, "struct_feat_dim", 0) > 0 and getattr(win, "line_struct_feats", None) is not None:
        sf_t = torch.tensor(win.line_struct_feats, dtype=torch.float32, device=device)

    return heads.forward_from_sequence(
        hs_final,
        win.line_end_pos,
        win.line_rel_toks,
        win.doc_start,
        win.dec_pos,
        a_line,
        aux_h_lines=aux_h_lines,
        struct_feats=sf_t,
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


def extract_doc_threshold_features(
    logits: np.ndarray,
    abstain_prob: float = 0.0,
) -> np.ndarray:
    """Extract 14 domain-agnostic distribution features from a document's line logits."""
    arr = np.asarray(logits, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.zeros(14, dtype=np.float64)
    s = np.sort(arr)[::-1]
    top1 = float(s[0])
    top3 = float(s[: min(3, n)].mean())
    top5 = float(s[: min(5, n)].mean())
    top10 = float(s[: min(10, n)].mean())
    q90 = float(s[min(n - 1, int(0.10 * (n - 1)))])
    q75 = float(s[min(n - 1, int(0.25 * (n - 1)))])
    med = float(s[n // 2])
    mean = float(arr.mean())
    std = float(arr.std()) if n > 1 else 0.0
    gap90 = top1 - q90
    frac0 = float(np.mean(arr > 0.0))
    frac1 = float(np.mean(arr > 1.0))
    return np.array(
        [
            top1, top3, top5, top10, q90, q75, med, mean, std,
            gap90, frac0, frac1, math.log1p(n), float(abstain_prob),
        ],
        dtype=np.float64,
    )


def predict_doc_threshold(
    calibrator: dict[str, Any],
    logits: np.ndarray,
    abstain_prob: float = 0.0,
) -> float:
    """Apply a fitted post-hoc `doc_threshold_calibrator` to a document (pure NumPy, <0.05 ms)."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    top1 = float(np.max(arr))
    floor = float(calibrator.get("floor", -1.5))
    if calibrator.get("type") != "soft_fbeta_mlp_v1":
        return max(floor, top1 - float(calibrator.get("delta", 2.0)))
    x = extract_doc_threshold_features(arr, abstain_prob)
    mu = np.asarray(calibrator["norm_mu"], dtype=np.float64)
    sd = np.asarray(calibrator["norm_sd"], dtype=np.float64)
    xn = np.clip((x - mu) / np.maximum(sd, 1e-4), -5.0, 5.0)
    w1 = np.asarray(calibrator["w1"], dtype=np.float64)
    b1 = np.asarray(calibrator["b1"], dtype=np.float64)
    w2 = np.asarray(calibrator["w2"], dtype=np.float64)
    b2 = np.asarray(calibrator["b2"], dtype=np.float64)
    h = xn @ w1.T + b1
    h = h / (1.0 + np.exp(-np.clip(h, -30.0, 30.0)))  # SiLU = x * sigmoid(x)
    raw = float((h @ w2.T + b2).reshape(-1)[0])
    delta = 0.20 + 5.80 / (1.0 + math.exp(-max(-30.0, min(30.0, raw))))
    return float(max(floor, top1 - delta))
