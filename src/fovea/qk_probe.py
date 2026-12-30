"""O(L) Probe-Attention (`Q_probe @ K^T`) feature extractor for Fovea-3B hybrid ablation.

Computes exact causal attention weights from the final completion-trigger probe token (`dec_pos`)
to every document token across selected Transformer layers WITHOUT materializing an O(L^2) matrix
and WITHOUT disabling FlashAttention / SDPA:
    A_h = softmax(Q_{dec, h} @ K_h^T / sqrt(d_h))   # [num_kv_heads, group_size, L] -> ~1.5 MB at 8K!

Aggregates per KV-head group (mean over query group) into length-invariant per-line features:
    log1p(line_sum * seq_len)  and  log1p(line_max * seq_len)
so feature magnitude stays consistent across 500-token and 32K-token documents.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to `x` of shape `[H, T, D]` with `cos, sin` of shape `[1, T, D]`."""
    return (x * cos) + (_rotate_half(x) * sin)


@torch.no_grad()
def compute_layer_probe_line_feats(
    q_dec: torch.Tensor,  # [num_q_heads, 1, head_dim] (post-RoPE at dec_pos)
    k_seq: torch.Tensor,  # [num_kv_heads, L, head_dim] (post-RoPE for 0..L-1)
    tok_idx: torch.Tensor,  # [M] absolute token positions of doc tokens
    line_ids: torch.Tensor,  # [M] corresponding 0-based line index
    n_lines: int,
) -> torch.Tensor:
    """Return length-invariant `[N_lines, 2 * num_kv_heads]` float32 probe-attention features."""
    num_q, _, head_dim = q_dec.shape
    num_kv, seq_len, _ = k_seq.shape
    group = max(1, num_q // num_kv)

    # Zero-copy GQA einsum: [K, G, D] x [K, L, D] -> [K, G, L]
    q_f = q_dec.float().squeeze(1).view(num_kv, group, head_dim)
    k_f = k_seq.float()
    logits = torch.einsum("kgd,kld->kgl", q_f, k_f) / math.sqrt(head_dim)
    probs = F.softmax(logits, dim=-1).mean(dim=1)  # [num_kv, L]

    # Length-invariant scaling: 1.0 == uniform attention regardless of seq_len
    scaled = (probs * float(seq_len)).transpose(0, 1).contiguous()  # [L, num_kv]
    if tok_idx.numel() == 0:
        return torch.zeros((n_lines, 2 * num_kv), dtype=torch.float32, device=q_dec.device)

    tok_vals = scaled.index_select(0, tok_idx)  # [M, num_kv]
    l_sum = torch.zeros((n_lines, num_kv), dtype=torch.float32, device=q_dec.device)
    l_sum.index_add_(0, line_ids, tok_vals)

    l_max = torch.zeros((n_lines, num_kv), dtype=torch.float32, device=q_dec.device)
    l_max.scatter_reduce_(
        0,
        line_ids.unsqueeze(-1).expand(-1, num_kv),
        tok_vals,
        reduce="amax",
        include_self=True,
    )
    return torch.cat([torch.log1p(l_sum.clamp_min(0.0)), torch.log1p(l_max.clamp_min(0.0))], dim=-1)


def aggregate_multilayer_probe_attn(
    qk_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]],
    layer_list: list[int],
    tok_idx: torch.Tensor,
    line_ids: torch.Tensor,
    n_lines: int,
) -> torch.Tensor | None:
    """Concatenate per-layer `[N_lines, 2*num_kv]` probe features in deterministic `layer_list` order."""
    if not layer_list:
        return None
    parts: list[torch.Tensor] = []
    for li in layer_list:
        if li not in qk_by_layer:
            return None
        qd, ks = qk_by_layer[li]
        parts.append(compute_layer_probe_line_feats(qd, ks, tok_idx, line_ids, n_lines))
    return torch.cat(parts, dim=-1) if parts else None


class LlamaQKProbeCapture:
    """Non-intrusive forward hooks on selected `LlamaModel` attention layers to capture post-RoPE Q/K.

    Runs strictly under `torch.no_grad()` so SDPA/FlashAttention stays 100% active and zero extra
    autograd activations are stored. Re-applies exact Llama RoPE only on the selected layers.
    """

    def __init__(self, backbone: nn.Module, layer_indices_1based: list[int]) -> None:
        self.layer_indices = sorted(set(int(x) for x in layer_indices_1based if int(x) > 0))
        self._handles: list[Any] = []
        self._q_buf: dict[int, torch.Tensor] = {}
        self._k_buf: dict[int, torch.Tensor] = {}
        self._active: bool = False
        self._llama_model = self._unwrap_llama(backbone)
        if self._llama_model is None or not self.layer_indices:
            return
        cfg = self._llama_model.config
        self.num_q = int(cfg.num_attention_heads)
        self.num_kv = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", int(cfg.hidden_size) // self.num_q))
        rotary = getattr(self._llama_model, "rotary_emb", None)
        if rotary is not None and hasattr(rotary, "inv_freq") and isinstance(rotary.inv_freq, torch.Tensor):
            self._inv_freq = rotary.inv_freq.detach().float().cpu()
        else:
            rope_theta = float((getattr(cfg, "rope_parameters", None) or {}).get("rope_theta", getattr(cfg, "rope_theta", 120000000.0)))
            self._inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))

        layers = self._llama_model.layers
        for li in self.layer_indices:
            if li > len(layers):
                continue
            attn = layers[li - 1].self_attn

            def _make_q_hook(layer_1b: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    if self._active:
                        t = out[0] if isinstance(out, tuple) else out
                        self._q_buf[layer_1b] = t.detach()
                return _hook

            def _make_k_hook(layer_1b: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    if self._active:
                        t = out[0] if isinstance(out, tuple) else out
                        self._k_buf[layer_1b] = t.detach()
                return _hook

            self._handles.append(attn.q_proj.register_forward_hook(_make_q_hook(li)))
            self._handles.append(attn.k_proj.register_forward_hook(_make_k_hook(li)))

    @staticmethod
    def _unwrap_llama(backbone: nn.Module) -> Any:
        cur: Any = backbone
        for _ in range(6):
            if hasattr(cur, "layers") and isinstance(cur.layers, nn.ModuleList):
                return cur
            if hasattr(cur, "base_model"):
                cur = cur.base_model
            elif hasattr(cur, "model"):
                cur = cur.model
            else:
                break
        return None

    def begin(self) -> None:
        self._q_buf.clear()
        self._k_buf.clear()
        self._active = True

    def end(self) -> None:
        self._active = False

    @torch.no_grad()
    def extract_item_qk(self, batch_idx: int, seq_len: int, dec_pos: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Return `{layer_1b: (q_dec [num_q, 1, D], k_seq [num_kv, seq_len, D])}` post-RoPE for one item."""
        if not self._q_buf:
            return {}
        sample_t = next(iter(self._q_buf.values()))
        device = sample_t.device
        causal_len = min(int(seq_len), int(dec_pos) + 1)
        inv = self._inv_freq.to(device=device)
        pos = torch.arange(0, causal_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(0)  # [1, causal_len, D]
        sin = emb.sin().unsqueeze(0)  # [1, causal_len, D]
        cos_dec = cos[:, dec_pos : dec_pos + 1, :]
        sin_dec = sin[:, dec_pos : dec_pos + 1, :]

        out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for li in self.layer_indices:
            if li not in self._q_buf or li not in self._k_buf:
                continue
            q_raw = self._q_buf[li][batch_idx, dec_pos : dec_pos + 1, :].float().view(1, self.num_q, self.head_dim).transpose(0, 1)
            k_raw = self._k_buf[li][batch_idx, :causal_len, :].float().view(causal_len, self.num_kv, self.head_dim).transpose(0, 1)
            q_rot = _apply_rope_2d(q_raw, cos_dec, sin_dec)
            k_rot = _apply_rope_2d(k_raw, cos, sin)
            out[li] = (q_rot, k_rot)
        return out

    def clear(self) -> None:
        self._q_buf.clear()
        self._k_buf.clear()
        self._active = False
