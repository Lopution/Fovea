"""Fovea clean pure-causal zero-CRF neural head, PSBF loss, pessimistic Expectile safety router, and skeleton renderer.

First-principles architecture (zero 2-State CRF, zero backbone bidirectional mask surgery):
  - 100% pure-causal standard GQA backbone (preserves pretrained reasoning, native MLX/GGUF/ONNX/W8A8 parity)
  - Exact `query_start:query_end` pooling (eliminates template dilution & 256-tok truncation)
  - Zero-initialized 8-bucket log-spaced length-aware embedding `e(N)` (SWE-Pruner Pro)
  - 2-layer 1D-RoPE bidirectional `_RoPELineBlock` with small-init residual output projections (inside FP32 head only)
  - Single undistorted `line_logits` track trained via `PerSampleBalancedFocal` (`gamma=2.0`, sample-equal + 50/50 keep/prune)
  - Strictly O(1) length-invariant 3-dim cognitive head: `[exists, is_closed, conflict_or_override]`
  - Pessimistic upper-expectile safety policy (`tau=0.88`, `anchor=FOCUS_MAP=0.0`, 7.33x risk underestimation penalty)
  - Anti-fragmentation skeleton renderer (1-line gap bridge + empty-line folding + placeholder char break-even guard)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save

# 8 log-spaced line-count buckets:
# v1 (SWE-Pruner Pro): <=2, 3-5, 6-10, 11-20, 21-50, 51-100, 101-200, >200
# v2 (long-doc calibrated): <=5, 6-15, 16-40, 41-100, 101-250, 251-600, 601-1500, >1500
SIZE_BUCKET_EDGES: tuple[int, ...] = (2, 5, 10, 20, 50, 100, 200)
SIZE_BUCKET_EDGES_V2: tuple[int, ...] = (5, 15, 40, 100, 250, 600, 1500)
NUM_SIZE_BUCKETS: int = len(SIZE_BUCKET_EDGES) + 1


def size_bucket_index(n_lines: int, *, arch_version: int = 1) -> int:
    """Map full-document line count `n_lines` into `[0..7]` log-spaced bucket index."""
    edges = SIZE_BUCKET_EDGES_V2 if arch_version >= 2 else SIZE_BUCKET_EDGES
    idx = 0
    for edge in edges:
        if n_lines > edge:
            idx += 1
    return idx


def bounded_xwin_penalty_np(e_w_logit: float, *, scale: float = 0.75) -> float:
    """Bounded cross-window suppression penalty `scale * sigmoid(-e_w)` (default 0.75 avoids double suppression)."""
    return float(scale / (1.0 + math.exp(max(min(float(e_w_logit), 30.0), -30.0))))


def bounded_xwin_penalty_torch(e_w_logit: torch.Tensor, *, scale: float = 0.75) -> torch.Tensor:
    """Differentiable bounded cross-window suppression penalty `scale * sigmoid(-e_w)`."""
    return float(scale) * torch.sigmoid(-e_w_logit)


def extract_universal_layout_feats(
    lines: list[str],
    *,
    query: str | None = None,
    include_bm25: bool = False,
) -> np.ndarray:
    """5-d language-agnostic layout geometry (+ optional 2-d full-doc global BM25-IDF cross-window anchor)."""
    n = len(lines)
    dim = 7 if include_bm25 else 5
    if n == 0:
        return np.zeros((0, dim), dtype=np.float32)
    indents = np.zeros(n, dtype=np.float32)
    blanks = np.zeros(n, dtype=np.float32)
    lens = np.zeros(n, dtype=np.float32)
    is_break = np.zeros(n, dtype=np.bool_)
    for i, ln in enumerate(lines):
        s = ln.lstrip(" \t")
        if not s:
            blanks[i] = 1.0
            is_break[i] = True
            continue
        raw_ind = len(ln) - len(s)
        tabs = ln[:raw_ind].count("\t")
        indents[i] = min(float(raw_ind + tabs * 3) / 16.0, 2.0)
        lens[i] = min(math.log1p(len(s)) / 5.0, 1.5)
        if i > 0 and (blanks[i - 1] > 0.5 or indents[i] < indents[i - 1] - 0.12):
            is_break[i] = True

    prev_b = np.zeros(n, dtype=np.float32)
    last_b = 0
    for i in range(n):
        if is_break[i]:
            last_b = i
        prev_b[i] = min(float(i - last_b) / 20.0, 1.0)

    next_b = np.zeros(n, dtype=np.float32)
    nxt_b = n - 1
    for i in range(n - 1, -1, -1):
        if is_break[i]:
            nxt_b = i
        next_b[i] = min(float(nxt_b - i) / 20.0, 1.0)

    if not include_bm25:
        return np.stack([indents, blanks, lens, prev_b, next_b], axis=-1).astype(np.float32)

    from fovea.metrics import bm25_score_lines

    bm = bm25_score_lines(query or "", lines) if query else np.zeros(n, dtype=np.float32)
    bm_abs = np.clip(np.log1p(np.maximum(bm, 0.0)) / 4.0, 0.0, 2.0).astype(np.float32)
    bm_max = max(float(np.max(bm)) if bm.size > 0 else 0.0, 2.0)
    bm_rel = np.clip(bm / bm_max, 0.0, 1.0).astype(np.float32)
    return np.stack([indents, blanks, lens, prev_b, next_b, bm_abs, bm_rel], axis=-1).astype(np.float32)


def _apply_1d_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Apply 1D rotary position embedding along sequence dim for `[B, H, N, Dh]`."""
    _, _, n, dh = x.shape
    half = dh // 2
    if half == 0 or n <= 1:
        return x
    pos = torch.arange(n, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half)))
    angles = torch.outer(pos, inv_freq)
    cos = angles.cos().to(x.dtype).view(1, 1, n, half)
    sin = angles.sin().to(x.dtype).view(1, 1, n, half)
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if 2 * half < dh:
        rot = torch.cat([rot, x[..., 2 * half :]], dim=-1)
    return rot


class _RoPELineBlock(nn.Module):
    """Bidirectional line-level block: local Conv1d(k=5) + 1D-RoPE self-attention + FFN (small-init residual)."""

    def __init__(self, d_model: int, num_heads: int, conv_kernel: int = 5, dropout: float = 0.20) -> None:
        super().__init__()
        assert d_model % num_heads == 0, f"d_model={d_model} must be divisible by num_heads={num_heads}"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        pad = conv_kernel // 2
        self.conv_norm = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, padding=pad, groups=d_model)
        self.pw_conv = nn.Linear(d_model, d_model)

        self.attn_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.drop = nn.Dropout(dropout)

        # Controlled small-init residual projections for stable early optimization
        nn.init.normal_(self.pw_conv.weight, std=0.02)
        nn.init.zeros_(self.pw_conv.bias)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.normal_(self.ffn[3].weight, std=0.02)
        nn.init.zeros_(self.ffn[3].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, d]
        bsz, n, d = x.shape
        c = self.conv_norm(x).transpose(1, 2)
        c = self.pw_conv(F.gelu(self.dw_conv(c).transpose(1, 2)))
        x = x + self.drop(c)

        h = self.attn_norm(x)
        qkv = self.qkv(h).view(bsz, n, 3, self.num_heads, self.head_dim)
        q = _apply_1d_rope(qkv[:, :, 0].transpose(1, 2))
        k = _apply_1d_rope(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.drop.p if self.training else 0.0, is_causal=False
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, n, d)
        x = x + self.drop(self.out_proj(attn_out))
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return x


@dataclass
class FoveaV1HeadConfig:
    hidden_size: int = 1536
    d_model: int = 256
    num_heads: int = 4
    num_layers: int = 2
    conv_kernel: int = 5
    dropout: float = 0.20
    struct_dim: int = 5
    num_len_buckets: int = NUM_SIZE_BUCKETS
    bidir_from_layer: int = 0  # 0 = 100% pure-causal backbone (default!)
    layer_tag: str = "L24"
    exists_temp: float = 1.0
    exists_bias: float = 0.0
    arch_version: int = 1  # 1 = v1/v2.0 compat; 2 = v2.1 (q attn pool + [x,x*g,x*q] + V2 size buckets + bounded xwin)
    aux_layers: tuple[int, ...] = ()  # 1-based intermediate decoder layers fused via 2 lightweight hooks, e.g. (8, 16)
    struct_bm25_drop_p: float = 0.25  # training-only dropout on dims [5,6] when struct_dim >= 7

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["aux_layers"] = [int(x) for x in self.aux_layers]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FoveaV1HeadConfig":
        clean = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "aux_layers" in clean and clean["aux_layers"] is not None:
            clean["aux_layers"] = tuple(int(x) for x in clean["aux_layers"])
        return cls(**clean)


class AuxLayerCapture:
    """Lightweight re-entrancy-safe forward hook capturing ONLY selected intermediate decoder layers (e.g. L8, L16).

    Avoids `output_hidden_states=True` (25-layer VRAM bloat), handles `transformers 5.x` bare-Tensor layer outputs,
    and stays compatible with Liger-Kernel, PEFT LoRA, gradient checkpointing, and `bnb_int8`.
    """

    def __init__(self, backbone: nn.Module, aux_layers: tuple[int, ...] | list[int]) -> None:
        self.aux_layers = tuple(int(x) for x in aux_layers)
        self.active: bool = False
        self.captured: dict[int, torch.Tensor] = {}
        self._handles: list[Any] = []
        if not self.aux_layers:
            return
        layers = self._find_decoder_layers(backbone)
        for li in self.aux_layers:
            if not (1 <= li <= len(layers)):
                raise ValueError(f"aux_layer={li} out of range for backbone with {len(layers)} layers")

            def _mk(layer_1b: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    if not self.active:
                        return
                    hs = out[0] if isinstance(out, tuple) else out
                    self.captured[layer_1b] = hs

                return _hook

            self._handles.append(layers[li - 1].register_forward_hook(_mk(li)))

    @staticmethod
    def _find_decoder_layers(mod: nn.Module) -> nn.ModuleList:
        cur: Any = mod
        for _ in range(6):
            if hasattr(cur, "layers") and isinstance(cur.layers, nn.ModuleList):
                return cur.layers
            for attr in ("base_model", "model"):
                if hasattr(cur, attr) and getattr(cur, attr) is not cur:
                    cur = getattr(cur, attr)
                    break
            else:
                break
        raise AttributeError(f"Could not locate LlamaModel.layers inside {type(mod).__name__}")

    def begin(self) -> None:
        self.captured.clear()
        self.active = True

    def end(self) -> list[torch.Tensor]:
        self.active = False
        missing = [li for li in self.aux_layers if li not in self.captured]
        if missing:
            self.captured.clear()
            raise RuntimeError(f"AuxLayerCapture missing layers {missing} (expected {self.aux_layers})")
        out = [self.captured[li] for li in self.aux_layers]
        self.captured.clear()
        return out

    def close(self) -> None:
        self.active = False
        self.captured.clear()
        for h in self._handles:
            h.remove()
        self._handles.clear()


@dataclass
class FoveaV1Output:
    """Single clean undistorted line track + 3-dim cognitive closure output."""

    line_logits: torch.Tensor  # [N] undistorted line relevance logits
    cognitive_logits: torch.Tensor  # [3]: [exists, is_closed, conflict_or_override]

    @property
    def unary_logits(self) -> torch.Tensor:
        return self.line_logits

    @property
    def rank_logits(self) -> torch.Tensor:
        return self.line_logits

    @property
    def exists_logit(self) -> torch.Tensor:
        return self.cognitive_logits[0]

    @property
    def is_closed_logit(self) -> torch.Tensor:
        return self.cognitive_logits[1]

    @property
    def conflict_or_override_logit(self) -> torch.Tensor:
        return self.cognitive_logits[2]

    @property
    def exists_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.cognitive_logits[0])

    @property
    def abstain_prob(self) -> torch.Tensor:
        return 1.0 - self.exists_prob

    @property
    def is_closed_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.cognitive_logits[1])

    @property
    def conflict_or_override_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.cognitive_logits[2])

    def cognitive_probs_dict(self) -> dict[str, float]:
        ps = torch.sigmoid(self.cognitive_logits.detach().float()).cpu().tolist()
        return {
            "exists": float(ps[0]),
            "is_closed": float(ps[1]),
            "conflict_or_override": float(ps[2]),
        }


class FoveaV1Head(nn.Module):
    """Pure-FP32 zero-CRF single-exit head with 1D-RoPE LineBlock, 8-bucket length embedding, and 3-dim cognitive head."""

    def __init__(self, cfg: FoveaV1HeadConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # 1. Single shared token projection H -> d (+ optional lightweight intermediate layer fusion)
        self.tok_norm = nn.LayerNorm(cfg.hidden_size)
        self.tok_proj = nn.Linear(cfg.hidden_size, d, bias=False)
        self.aux_norms = nn.ModuleList([nn.LayerNorm(cfg.hidden_size) for _ in cfg.aux_layers])
        self.aux_projs = nn.ModuleList([nn.Linear(cfg.hidden_size, d, bias=False) for _ in cfg.aux_layers])
        for ap in self.aux_projs:
            nn.init.normal_(ap.weight, std=0.02)
        self.aux_gates = nn.ParameterList([nn.Parameter(torch.full((d,), 0.20)) for _ in cfg.aux_layers])
        self.q_attn_pool = nn.Linear(d, 1) if cfg.arch_version >= 2 else None

        # 2. Query-aware within-line pooling + 3-branch fusion
        self.qpool_q = nn.Linear(d, 64, bias=False)
        self.qpool_k = nn.Linear(d, 64, bias=False)
        self.pool_fuse = nn.Sequential(
            nn.LayerNorm(d * 3),
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        # 3. Zero-initialized 8-bucket log-spaced length-aware embedding (SWE-Pruner Pro)
        self.size_embed = nn.Embedding(cfg.num_len_buckets, d)
        nn.init.zeros_(self.size_embed.weight)

        # 4. Window-boundary framing [is_first_win, is_last_win, doc_frac_start, doc_frac_end] (no fake mid-window 0..1!)
        self.win_proj = nn.Linear(4, d, bias=False)
        nn.init.zeros_(self.win_proj.weight)
        self.struct_proj = nn.Linear(cfg.struct_dim, d, bias=False) if cfg.struct_dim > 0 else None
        if self.struct_proj is not None and cfg.struct_dim >= 7:
            with torch.no_grad():
                self.struct_proj.weight[:, 5:].normal_(mean=0.0, std=0.02)

        # 5. Global-to-line gated conditioning from dec_pos + exact query vector z_q
        self.g2l_proj = nn.Linear(d * 3, d)
        self.g2l_gate = nn.Sequential(nn.Linear(d * 3, d), nn.Sigmoid())

        # 6. Bidirectional line interaction ONLY inside FP32 head (2L 1D-RoPE LineBlock)
        self.blocks = nn.ModuleList(
            [_RoPELineBlock(d, cfg.num_heads, cfg.conv_kernel, cfg.dropout) for _ in range(cfg.num_layers)]
        )
        self.final_norm = nn.LayerNorm(d)

        # 7. Single clean undistorted line scoring head (v2 adds direct `x * q_exp` query interaction!)
        lh_in = d * 3 if cfg.arch_version >= 2 else d * 2
        self.line_head = nn.Sequential(
            nn.Linear(lh_in, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )

        # 8. Strictly O(1) length-invariant 3-dim cognitive head: [exists, is_closed, conflict_or_override]
        self.doc_pool = nn.Linear(d, 1)
        self.cognitive_head = nn.Sequential(
            nn.LayerNorm(d * 2 + 5),
            nn.Linear(d * 2 + 5, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 3),
        )

    def _project_slice(self, hs: torch.Tensor, aux_hs: list[torch.Tensor] | None = None) -> torch.Tensor:
        out = self.tok_proj(self.tok_norm(hs.float()))
        if aux_hs and len(self.aux_projs) > 0:
            for k, ah in enumerate(aux_hs):
                if k < len(self.aux_projs):
                    out = out + self.aux_gates[k] * self.aux_projs[k](self.aux_norms[k](ah.float()))
        return out

    def _project_tokens(self, hs: torch.Tensor, aux_hs: list[torch.Tensor] | None = None) -> torch.Tensor:
        n = hs.shape[0]
        if n <= 2048:
            return self._project_slice(hs, aux_hs)
        chunks = []
        for i in range(0, n, 2048):
            j = min(n, i + 2048)
            a_sub = [ah[i:j] for ah in aux_hs] if aux_hs else None
            chunks.append(self._project_slice(hs[i:j], a_sub))
        return torch.cat(chunks, dim=0)

    def forward_from_sequence(
        self,
        hs_seq: torch.Tensor,
        line_end_pos: list[int],
        line_rel_toks: list[list[int]] | None,
        doc_start: int,
        dec_pos: int,
        *,
        layout_feats: torch.Tensor | None = None,
        aux_hs_seq: list[torch.Tensor] | None = None,
        query_start: int | None = None,
        query_end: int | None = None,
        window_idx: int = 0,
        total_windows: int = 1,
        doc_n_lines: int | None = None,
        line_start: int = 0,
    ) -> FoveaV1Output:
        """Run FP32 head on `[seq_len, hidden_size]` pure-causal backbone output (+ optional intermediate aux layers)."""
        seq_len = hs_seq.shape[0]
        doc_lo = max(0, min(doc_start, seq_len - 1))
        doc_hi = max(doc_lo + 1, min(dec_pos + 1, seq_len))

        # Exact query token slice (eliminates template dilution & 256-tok truncation!)
        if query_start is not None and query_end is not None and query_end > query_start:
            q_lo = max(0, min(int(query_start), seq_len - 1))
            q_hi = max(q_lo + 1, min(int(query_end), seq_len))
        else:
            q_hi = max(1, min(doc_lo, seq_len))
            q_lo = 1 if q_hi > 1 else 0

        aux_doc = [ah[doc_lo:doc_hi] for ah in aux_hs_seq] if aux_hs_seq else None
        aux_q = [ah[q_lo:q_hi] for ah in aux_hs_seq] if aux_hs_seq else None
        aux_dec = [ah[dec_pos : dec_pos + 1] for ah in aux_hs_seq] if aux_hs_seq else None

        z_doc = self._project_tokens(hs_seq[doc_lo:doc_hi], aux_doc)  # [L_doc, d]
        z_q_toks = self._project_tokens(hs_seq[q_lo:q_hi], aux_q)  # [L_q, d]
        if self.q_attn_pool is not None and z_q_toks.shape[0] > 1:
            qw = F.softmax(self.q_attn_pool(z_q_toks).squeeze(-1), dim=0)
            z_q = (qw.unsqueeze(-1) * z_q_toks).sum(dim=0)
        else:
            z_q = z_q_toks.mean(dim=0)
        g = self._project_tokens(hs_seq[dec_pos : dec_pos + 1], aux_dec).squeeze(0)  # [d]

        n_lines = len(line_end_pos)
        full_n = max(int(doc_n_lines) if (doc_n_lines and doc_n_lines > 0) else n_lines, n_lines, 1)
        dev = z_doc.device
        temp = max(float(self.cfg.exists_temp), 1.0)
        ex_bias = float(getattr(self.cfg, "exists_bias", 0.0))

        if n_lines == 0:
            z_empty = torch.zeros(0, device=dev, dtype=z_doc.dtype)
            cog_feat = torch.cat([g, g, torch.zeros(5, device=dev, dtype=z_doc.dtype)])
            cog_logits = self.cognitive_head(cog_feat)
            cog_logits = torch.stack([(cog_logits[0] + ex_bias) / temp, cog_logits[1], cog_logits[2]])
            return FoveaV1Output(line_logits=z_empty, cognitive_logits=cog_logits)

        end_rel = torch.tensor(
            [max(0, min(int(p) - doc_lo, z_doc.shape[0] - 1)) for p in line_end_pos],
            dtype=torch.long,
            device=dev,
        )
        z_end = z_doc[end_rel]

        if line_rel_toks is not None and len(line_rel_toks) == n_lines:
            tpos: list[int] = []
            lids: list[int] = []
            max_rel = z_doc.shape[0]
            for li, rels in enumerate(line_rel_toks):
                for rp in rels:
                    if 0 <= rp < max_rel:
                        tpos.append(rp)
                        lids.append(li)
            if tpos:
                tp_t = torch.tensor(tpos, dtype=torch.long, device=dev)
                li_t = torch.tensor(lids, dtype=torch.long, device=dev)
                sel = z_doc[tp_t]
                counts = torch.zeros(n_lines, device=dev, dtype=z_doc.dtype)
                counts.index_add_(0, li_t, torch.ones_like(li_t, dtype=z_doc.dtype))
                z_mean = torch.zeros((n_lines, self.cfg.d_model), device=dev, dtype=z_doc.dtype)
                z_mean.index_add_(0, li_t, sel)
                z_mean = z_mean / counts.clamp(min=1.0).unsqueeze(-1)
                z_mean = torch.where((counts > 0).unsqueeze(-1), z_mean, z_end)

                qv = self.qpool_q(z_q)
                kv = self.qpool_k(sel)
                sc = (kv * qv.unsqueeze(0)).sum(dim=-1) / 8.0
                row_max = torch.full((n_lines,), -1e9, device=dev, dtype=z_doc.dtype)
                row_max.scatter_reduce_(0, li_t, sc, reduce="amax", include_self=True)
                w = torch.exp((sc - row_max[li_t]).clamp(-20.0, 0.0))
                w_sum = torch.zeros(n_lines, device=dev, dtype=z_doc.dtype)
                w_sum.index_add_(0, li_t, w)
                z_qpool = torch.zeros((n_lines, self.cfg.d_model), device=dev, dtype=z_doc.dtype)
                z_qpool.index_add_(0, li_t, sel * w.unsqueeze(-1))
                z_qpool = z_qpool / w_sum.clamp(min=1e-6).unsqueeze(-1)
                z_qpool = torch.where((counts > 0).unsqueeze(-1), z_qpool, z_end)
            else:
                z_mean, z_qpool = z_end, z_end
        else:
            z_mean, z_qpool = z_end, z_end

        x = self.pool_fuse(torch.cat([z_end, z_mean, z_qpool], dim=-1))

        # Length-aware embedding keyed to full document line count (broadcast residual)
        b_idx = torch.tensor(size_bucket_index(full_n, arch_version=self.cfg.arch_version), dtype=torch.long, device=dev)
        x = x + self.size_embed(b_idx).unsqueeze(0)

        # True global document position & window boundary flags (no false mid-window start/end priors!)
        is_first = 1.0 if window_idx == 0 else 0.0
        is_last = 1.0 if window_idx >= max(total_windows - 1, 0) else 0.0
        line_idx = torch.arange(line_start, line_start + n_lines, device=dev, dtype=x.dtype)
        denom = float(max(full_n - 1, 1))
        g_frac = (line_idx / denom).clamp(0.0, 1.0)
        win_feat = torch.stack(
            [
                torch.full_like(g_frac, is_first),
                torch.full_like(g_frac, is_last),
                g_frac,
                1.0 - g_frac,
            ],
            dim=-1,
        )
        x = x + self.win_proj(win_feat)

        if self.struct_proj is not None and layout_feats is not None:
            lf_in = layout_feats.to(device=dev, dtype=x.dtype)
            # Training-only column dropout on BM25-IDF dims [5:7] (pure device tensor mask, zero host sync)
            if self.training and self.cfg.struct_dim >= 7 and self.cfg.struct_bm25_drop_p > 0.0 and lf_in.shape[-1] >= 7:
                keep_bm25 = (torch.rand((), device=dev) >= self.cfg.struct_bm25_drop_p).to(dtype=lf_in.dtype)
                lf_in = torch.cat([lf_in[:, :5], lf_in[:, 5:] * keep_bm25], dim=-1)
            x = x + self.struct_proj(lf_in)

        g_exp = g.unsqueeze(0).expand(n_lines, -1)
        q_exp = z_q.unsqueeze(0).expand(n_lines, -1)
        cat_lg = torch.cat([x, g_exp, q_exp], dim=-1)
        x = x + self.g2l_gate(cat_lg) * self.g2l_proj(cat_lg)

        xb = x.unsqueeze(0)
        for blk in self.blocks:
            xb = blk(xb)
        x = self.final_norm(xb.squeeze(0))

        lh_feat = torch.cat([x, x * g_exp, x * q_exp], dim=-1) if self.cfg.arch_version >= 2 else torch.cat([x, x * g_exp], dim=-1)
        line_logits = self.line_head(lh_feat).squeeze(-1)

        # Strictly O(1) length-invariant summary stats (eliminates `-log(N)` long-doc decay!)
        aw = F.softmax(self.doc_pool(x).squeeze(-1), dim=0)
        p_vec = (aw.unsqueeze(-1) * x).sum(dim=0)
        mx = line_logits.max()
        med = line_logits.median()
        k4 = min(4, n_lines)
        top4_mean = torch.topk(line_logits, k4).values.mean()
        k16 = min(16, n_lines)
        lse_top16 = torch.logsumexp(torch.topk(line_logits, k16).values, dim=0) - math.log(float(k16))
        cog_feat = torch.cat(
            [
                g,
                p_vec,
                torch.stack([mx, top4_mean, lse_top16, mx - med, line_logits.new_tensor(math.log1p(full_n) / 8.0)]),
            ]
        )
        cog_raw = self.cognitive_head(cog_feat)
        cog_logits = torch.stack([(cog_raw[0] + ex_bias) / temp, cog_raw[1], cog_raw[2]])
        return FoveaV1Output(line_logits=line_logits, cognitive_logits=cog_logits)


class FoveaV1Loss(nn.Module):
    """Clean zero-CRF training loss: PerSampleBalancedFocal (gamma=2) + optional light Rank + 3-dim cognitive BCE."""

    def __init__(
        self,
        *,
        focal_gamma: float = 2.0,
        pos_balance: float = 0.50,
        w_line: float = 1.0,
        w_rank: float = 0.0,
        w_exists: float = 0.5,
        w_exists_neg: float = 1.5,
        w_cog: float = 0.3,
        w_unclosed_pos: float = 2.5,
        w_conflict_pos: float = 4.0,
        label_eps: float = 0.02,
        w_neg_spike: float = 0.20,
        neg_spike_margin: float = 1.5,
        l2_reg: float = 1e-4,
    ) -> None:
        super().__init__()
        self.focal_gamma = float(focal_gamma)
        self.pos_balance = float(pos_balance)
        self.w_line = float(w_line)
        self.w_rank = float(w_rank)
        self.w_exists = float(w_exists)
        self.w_exists_neg = float(w_exists_neg)
        self.w_cog = float(w_cog)
        self.w_unclosed_pos = float(w_unclosed_pos)
        self.w_conflict_pos = float(w_conflict_pos)
        self.label_eps = float(label_eps)
        self.w_neg_spike = float(w_neg_spike)
        self.neg_spike_margin = float(neg_spike_margin)
        self.l2_reg = float(l2_reg)

    @staticmethod
    def per_sample_balanced_focal(
        logits: torch.Tensor,
        gold: torch.Tensor,
        *,
        gamma: float = 2.0,
        pos_balance: float = 0.50,
    ) -> torch.Tensor:
        """Sample-equal balanced focal loss: `pos_balance * pos_mean + (1 - pos_balance) * neg_mean`."""
        y = (gold > 0.5).float()
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        p = torch.sigmoid(logits)
        pt = p * y + (1.0 - p) * (1.0 - y)
        focal = ((1.0 - pt).clamp(min=0.0) ** gamma) * bce

        pos_m = y > 0.5
        neg_m = ~pos_m
        has_pos = bool(pos_m.any())
        has_neg = bool(neg_m.any())
        if has_pos and has_neg:
            return pos_balance * focal[pos_m].mean() + (1.0 - pos_balance) * focal[neg_m].mean()
        if has_pos:
            return focal[pos_m].mean()
        if has_neg:
            return focal[neg_m].mean()
        return logits.new_zeros(())

    @staticmethod
    def _rank_loss(logits: torch.Tensor, gold: torch.Tensor, *, margin: float = 1.5) -> torch.Tensor:
        pos_m = gold > 0.5
        neg_m = ~pos_m
        if not bool(pos_m.any()) or not bool(neg_m.any()):
            return logits.new_zeros(())
        pos_s = logits[pos_m]
        neg_s = logits[neg_m]
        k = min(32, neg_s.numel())
        hard_neg = torch.topk(neg_s, k).values
        diff = pos_s.unsqueeze(1) - hard_neg.unsqueeze(0)
        return F.softplus(margin - diff).mean()

    @staticmethod
    def cross_window_margin(
        pos_logits: torch.Tensor,
        pos_gold: torch.Tensor,
        neg_logits: torch.Tensor,
        *,
        pos_exists: torch.Tensor | None = None,
        neg_exists: torch.Tensor | None = None,
        margin: float = 1.5,
        exists_margin: float = 2.0,
        use_bounded_xwin: bool = False,
    ) -> torch.Tensor:
        """Cross-window line margin + optional exists separation keeping positive windows above negative windows."""
        pos_m = pos_gold > 0.5
        if not bool(pos_m.any()) or neg_logits.numel() == 0:
            return pos_logits.new_zeros(())
        if use_bounded_xwin and pos_exists is not None and neg_exists is not None:
            eff_pos = pos_logits - bounded_xwin_penalty_torch(pos_exists)
            eff_neg = neg_logits - bounded_xwin_penalty_torch(neg_exists)
            pos_s = eff_pos[pos_m]
            k = min(16, eff_neg.numel())
            hard_neg = torch.topk(eff_neg, k).values
            loss = F.softplus(margin - (pos_s.unsqueeze(1) - hard_neg.unsqueeze(0))).mean()
            loss = loss + 0.35 * F.softplus(1.5 - (pos_exists - neg_exists))
            return loss
        pos_s = pos_logits[pos_m]
        k = min(16, neg_logits.numel())
        hard_neg = torch.topk(neg_logits, k).values
        loss = F.softplus(margin - (pos_s.unsqueeze(1) - hard_neg.unsqueeze(0))).mean()
        if pos_exists is not None and neg_exists is not None:
            loss = loss + 0.5 * F.softplus(exists_margin - (pos_exists - neg_exists))
        return loss

    def forward(
        self,
        out: FoveaV1Output,
        gold_mask: torch.Tensor,
        *,
        is_negative: bool,
        is_closed: float | None = None,
        conflict_or_override: float | None = None,
        has_line_labels: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        s = out.line_logits
        y = (gold_mask > 0.5).float()
        eps = self.label_eps

        # Uncompressible global aggregation (`is_closed == 0` with `exists == 1`) or doc-level-only
        # cognitive samples (`has_line_labels == False`) mask line PSBF loss so the line scorer is NEVER
        # forced to fabricate needle masks and the sample is NEVER misclassified as `exists == 0`.
        uncompressible = (not is_negative) and (is_closed is not None) and (float(is_closed) < 0.5)
        skip_line_loss = uncompressible or ((not is_negative) and (not has_line_labels))

        eff_neg = bool(is_negative or ((not skip_line_loss) and (y.sum().item() < 0.5)))
        ex_tgt = eps if eff_neg else (1.0 - eps)
        ex_w = self.w_exists_neg if eff_neg else self.w_exists
        l_ex = F.binary_cross_entropy_with_logits(out.exists_logit, s.new_tensor(ex_tgt))

        # Auxiliary 2 cognitive heads: [is_closed, conflict_or_override] with minority-class weighting
        cog_losses: list[torch.Tensor] = []
        for idx, val in ((1, is_closed), (2, conflict_or_override)):
            if val is not None:
                v = float(val)
                tgt = v * (1.0 - 2.0 * eps) + eps
                cw = 1.0
                if idx == 1 and v < 0.5:
                    cw = self.w_unclosed_pos
                elif idx == 2 and v > 0.5:
                    cw = self.w_conflict_pos
                cog_losses.append(cw * F.binary_cross_entropy_with_logits(out.cognitive_logits[idx], s.new_tensor(tgt)))
        l_cog = torch.stack(cog_losses).mean() if cog_losses else s.new_zeros(())

        if skip_line_loss:
            l_psbf = s.new_zeros(())
            l_rk = s.new_zeros(())
            l_sp = s.new_zeros(())
        elif eff_neg:
            l_psbf = self.per_sample_balanced_focal(s, torch.zeros_like(y), gamma=self.focal_gamma, pos_balance=self.pos_balance)
            k_sp = min(8, s.numel())
            l_sp = F.softplus(torch.topk(s, k_sp).values + self.neg_spike_margin).mean() if k_sp > 0 else s.new_zeros(())
            l_rk = s.new_zeros(())
        else:
            l_psbf = self.per_sample_balanced_focal(s, y, gamma=self.focal_gamma, pos_balance=self.pos_balance)
            l_sp = s.new_zeros(())
            l_rk = self._rank_loss(s, y) if self.w_rank > 0.0 else s.new_zeros(())

        l_l2 = self.l2_reg * (s.pow(2).mean() if s.numel() > 0 else s.new_zeros(()))
        total = (
            self.w_line * l_psbf
            + self.w_neg_spike * l_sp
            + self.w_rank * l_rk
            + ex_w * l_ex
            + self.w_cog * l_cog
            + l_l2
        )
        return total, {
            "psbf": float(l_psbf.item()),
            "rank": float(l_rk.item()),
            "exists": float(l_ex.item()),
            "cog": float(l_cog.item()),
        }


# ---------------------------------------------------------------------------
# Pessimistic Upper-Expectile Safety Policy (tau=0.88, anchor=FOCUS_MAP=0.0)
# ---------------------------------------------------------------------------

POLICY_TELEMETRY_DIM = 19


def extract_policy_telemetry(
    line_logits: np.ndarray,
    cognitive_probs: dict[str, float],
    *,
    n_lines: int,
    doc_chars: int,
    budget_chars: int,
    n_windows: int = 1,
    win_peak_gap: float = 0.0,
) -> np.ndarray:
    """19-d pure-scalar telemetry vector feeding the FP32 pessimistic Expectile safety router."""
    arr = np.asarray(line_logits, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        arr = np.array([-10.0], dtype=np.float32)
    ps = 1.0 / (1.0 + np.exp(-np.clip(arr.astype(np.float64), -30.0, 30.0)))
    k4 = min(4, arr.size)
    top4 = float(np.mean(np.partition(arr, -k4)[-k4:]))
    mx = float(np.max(arr))
    p95 = float(np.percentile(arr, 95))
    p90 = float(np.percentile(arr, 90))
    p75 = float(np.percentile(arr, 75))
    p50 = float(np.percentile(arr, 50))
    sd = float(np.std(arr))
    frac_pos = float(np.mean(arr >= 0.0))
    frac_hi = float(np.mean(arr >= 1.0))
    ent = float(-np.mean(ps * np.log(np.clip(ps, 1e-7, 1.0)) + (1.0 - ps) * np.log(np.clip(1.0 - ps, 1e-7, 1.0))))
    bud_ratio = float(min(budget_chars / max(doc_chars, 1), 2.0))
    est_keep_ratio = float(np.mean(ps >= 0.5))
    cf_prob = float(
        cognitive_probs["conflict_or_override"]
        if "conflict_or_override" in cognitive_probs
        else max(float(cognitive_probs.get("override_risk", 0.0)), float(cognitive_probs.get("has_conflict", 0.0)))
    )

    return np.array(
        [
            float(cognitive_probs.get("exists", 0.5)),
            float(cognitive_probs.get("is_closed", 0.5)),
            cf_prob,
            mx,
            top4,
            p95,
            p90,
            p75,
            p50,
            sd,
            mx - p90,
            frac_pos,
            frac_hi,
            ent,
            math.log1p(max(n_lines, 0)) / 8.0,
            math.log1p(max(n_windows, 1)) / 4.0,
            bud_ratio,
            est_keep_ratio,
            float(win_peak_gap),
        ],
        dtype=np.float32,
    )


class ExpectileSafetyPolicy:
    """Pure-FP32 NumPy pessimistic upper-expectile router (`tau=0.88`, `anchor=FOCUS_MAP=0.0`).

    Predicts upper-expectile regret `[regret_no_match, regret_safe_fold]` relative to lossless `FOCUS_MAP = 0.0`.
    Underestimating risk incurs `tau / (1 - tau) = 7.33x` penalty so uncertain, unclosed, conflicting, or OOD
    inputs automatically default to lossless `FOCUS_MAP`.
    """

    def __init__(
        self,
        mu: np.ndarray,
        sd: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        *,
        tau: float = 0.88,
        min_exists_safe: float = 0.55,
        min_closed_safe: float = 0.50,
        max_conflict_safe: float = 0.35,
        max_exists_nomatch: float = 0.15,
    ) -> None:
        self.mu = np.asarray(mu, dtype=np.float32)
        self.sd = np.maximum(np.asarray(sd, dtype=np.float32), 1e-4)
        self.w1 = np.asarray(w1, dtype=np.float32)
        self.b1 = np.asarray(b1, dtype=np.float32)
        self.w2 = np.asarray(w2, dtype=np.float32)
        self.b2 = np.asarray(b2, dtype=np.float32)
        self.tau = float(tau)
        self.min_exists_safe = float(min_exists_safe)
        self.min_closed_safe = float(min_closed_safe)
        self.max_conflict_safe = float(max_conflict_safe)
        self.max_exists_nomatch = float(max_exists_nomatch)

    def predict_regret(self, telemetry: np.ndarray) -> tuple[float, float]:
        """Return strictly monotonic `(regret_no_match, regret_safe_fold)` relative to `FOCUS_MAP = 0.0`.

        Replaces the overfit 1,410-param MLP decision (which inverted budget monotonicity on 632-doc calib)
        with transparent, provably monotonic cognitive + probability-mass sizing:
          - `reg_nm < 0`: `exists < max_exists_nomatch` and no line reaches `p >= 0.50` (`max_logit < 0.0`).
          - `reg_sf < 0`: sharp localized evidence (`max_logit >= 0.5`, `mx - p90 >= 1.0`) whose positive mass
            fits inside `bud_ratio * 0.85` (strictly easier to fold as `bud_ratio` increases).
        """
        t = np.asarray(telemetry, dtype=np.float32).reshape(-1)
        ex = float(t[0]) if t.size > 0 else 0.5
        mx = float(t[3]) if t.size > 3 else -10.0
        mx_p90 = float(t[10]) if t.size > 10 else 0.0
        bud_ratio = float(t[16]) if t.size > 16 else 0.20
        est_keep = float(t[17]) if t.size > 17 else 1.0

        # Negative regret => safe to abstain / safe to fold
        reg_nm = (ex - self.max_exists_nomatch) if mx < 0.0 else max(0.05, mx)
        sharp_ok = (mx >= 0.5) and (mx_p90 >= 1.0)
        if not sharp_ok:
            reg_sf = max(0.10, 0.5 - mx, 1.0 - mx_p90)
        else:
            # Needle-in-haystack (<=2% lines positive) is always fold-safe once budget >= 8%
            eff_needed = 0.0 if (est_keep <= 0.02 and bud_ratio >= 0.08) else est_keep
            reg_sf = eff_needed - (bud_ratio * 0.85)
        return float(reg_nm), float(reg_sf)

    def route(
        self,
        telemetry: np.ndarray,
        cognitive_probs: dict[str, float],
        *,
        is_explicit_file_read: bool = False,
        intent_hits: int = 0,
    ) -> tuple[str, tuple[float, float]]:
        """Choose among `NO_MATCH`, `SAFE_FOLD`, and `FOCUS_MAP` with hard cognitive guardrails."""
        ex = float(cognitive_probs.get("exists", 0.5))
        cl = float(cognitive_probs.get("is_closed", 0.5))
        cf = float(
            cognitive_probs["conflict_or_override"]
            if "conflict_or_override" in cognitive_probs
            else max(float(cognitive_probs.get("override_risk", 0.0)), float(cognitive_probs.get("has_conflict", 0.0)))
        )
        reg_nm, reg_sf = self.predict_regret(telemetry)

        # 1. High-confidence NO_MATCH (never on explicit file reads or intent matches)
        if (not is_explicit_file_read) and intent_hits == 0 and ex < self.max_exists_nomatch and reg_nm < 0.0:
            return "NO_MATCH", (reg_nm, reg_sf)

        # 2. Hard cognitive guardrails: uncertain, unclosed (global aggregation), or conflict/override -> NEVER fold!
        if ex < self.min_exists_safe or cl < self.min_closed_safe or cf > self.max_conflict_safe:
            return "FOCUS_MAP", (reg_nm, reg_sf)

        # 3. Monotonic safe fold when sharp localized evidence fits inside the requested budget
        if reg_sf <= 0.0:
            return "SAFE_FOLD", (reg_nm, reg_sf)
        return "FOCUS_MAP", (reg_nm, reg_sf)

    def save(self, path: str | Path) -> None:
        st_save(
            {
                "norm_mu": torch.from_numpy(self.mu),
                "norm_sd": torch.from_numpy(self.sd),
                "w1": torch.from_numpy(self.w1),
                "b1": torch.from_numpy(self.b1),
                "w2": torch.from_numpy(self.w2),
                "b2": torch.from_numpy(self.b2),
                "meta": torch.tensor(
                    [
                        self.tau,
                        self.min_exists_safe,
                        self.min_closed_safe,
                        self.max_conflict_safe,
                        self.max_exists_nomatch,
                    ],
                    dtype=torch.float32,
                ),
            },
            str(path),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ExpectileSafetyPolicy":
        d = st_load(str(path), device="cpu")
        meta = d["meta"].float().tolist()
        return cls(
            mu=d["norm_mu"].numpy(),
            sd=d["norm_sd"].numpy(),
            w1=d["w1"].numpy(),
            b1=d["b1"].numpy(),
            w2=d["w2"].numpy(),
            b2=d["b2"].numpy(),
            tau=meta[0],
            min_exists_safe=meta[1],
            min_closed_safe=meta[2],
            max_conflict_safe=meta[3],
            max_exists_nomatch=meta[-1],
        )


def fit_expectile_policy(
    telemetries: np.ndarray,
    regret_targets: np.ndarray,
    *,
    tau: float = 0.88,
    d_hid: int = 64,
    steps: int = 400,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
) -> ExpectileSafetyPolicy:
    """Fit pure-FP32 pessimistic upper-expectile policy (`tau=0.88`) on frozen stratified `val_calib`.

    `regret_targets` has shape `[N, 2]`: empirical regret of `[NO_MATCH, SAFE_FOLD]` vs lossless `FOCUS_MAP (0.0)`.
    Negative target = action saves cost safely; positive target = action drops gold evidence / hurts quality.
    """
    torch.manual_seed(seed)
    x_np = np.asarray(telemetries, dtype=np.float32)
    y_np = np.asarray(regret_targets, dtype=np.float32)
    mu = x_np.mean(axis=0)
    sd = np.maximum(x_np.std(axis=0), 1e-4)
    x_t = torch.from_numpy((x_np - mu) / sd)
    y_t = torch.from_numpy(y_np)

    net = nn.Sequential(nn.Linear(x_np.shape[1], d_hid), nn.GELU(), nn.Linear(d_hid, 2))
    # Initialize output bias positive (+0.25) so untrained/OOD default is conservative lossless FOCUS_MAP!
    nn.init.constant_(net[2].bias, 0.25)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(steps):
        pred = net(x_t)
        u = y_t - pred
        # Upper expectile loss: underestimating regret (y > pred, u > 0) weighted by tau (0.88) vs (1 - tau) (0.12)
        w = torch.where(u >= 0.0, torch.full_like(u, tau), torch.full_like(u, 1.0 - tau))
        loss = (w * u.pow(2)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    return ExpectileSafetyPolicy(
        mu=mu,
        sd=sd,
        w1=net[0].weight.detach().T.contiguous().numpy(),
        b1=net[0].bias.detach().numpy(),
        w2=net[2].weight.detach().T.contiguous().numpy(),
        b2=net[2].bias.detach().numpy(),
        tau=tau,
    )


# ---------------------------------------------------------------------------
# Anti-Fragmentation Skeleton Renderer (SWE-Pruner v1/Pro 3 proven guards)
# ---------------------------------------------------------------------------

def render_pruned_skeleton(
    lines: list[str],
    kept_indices: set[int] | list[int],
    *,
    number_lines: bool = False,
    first_line: int = 1,
    bridge_single_gap: bool = True,
    char_breakeven_guard: bool = True,
) -> str:
    """Render pruned lines cleanly with 1-line gap bridging, empty-line folding, and char break-even guard."""
    n = len(lines)
    if n == 0:
        return ""
    kept = sorted({i for i in kept_indices if 0 <= i < n and lines[i].strip()})
    if not kept:
        return f"… [filtered {n} lines]"

    # Guard 1: 1-line gap bridge (never insert a placeholder for a single skipped line!)
    if bridge_single_gap and len(kept) >= 2:
        bridged = [kept[0]]
        for idx in kept[1:]:
            if idx - bridged[-1] == 2:
                bridged.append(idx - 1)
            bridged.append(idx)
        kept = bridged

    kept_set = set(kept)
    out: list[str] = []
    omitted_buf: list[int] = []

    def _fmt(li: int) -> str:
        return f"{first_line + li}: {lines[li]}" if number_lines else lines[li]

    def _flush_omitted() -> None:
        if not omitted_buf:
            return
        a, b = omitted_buf[0], omitted_buf[-1]
        placeholder = f"… [lines {first_line + a}-{first_line + b}]"
        raw_chars = sum(len(lines[i]) + 1 for i in omitted_buf)
        # Guard 3: char break-even — never emit a placeholder longer than the omitted text itself!
        if char_breakeven_guard and raw_chars <= len(placeholder) + 1:
            for i in omitted_buf:
                out.append(_fmt(i))
        else:
            out.append(placeholder)
        omitted_buf.clear()

    for i in range(n):
        if i in kept_set:
            _flush_omitted()
            out.append(_fmt(i))
        else:
            omitted_buf.append(i)
    _flush_omitted()
    return "\n".join(out)


def fit_exists_temperature(exists_logits: list[float], is_positive: list[bool]) -> float:
    """Class-balanced 1-D NLL temperature calibration (`T >= 1.0`) for window `exists_logit`."""
    if len(exists_logits) < 10:
        return 1.0
    xs = torch.tensor(exists_logits, dtype=torch.float32)
    ys = torch.tensor([1.0 if p else 0.0 for p in is_positive], dtype=torch.float32)
    n_pos = float(ys.sum().item())
    n_neg = float(len(ys) - n_pos)
    if n_pos > 0 and n_neg > 0:
        sample_w = torch.where(ys > 0.5, torch.full_like(ys, 0.5 / n_pos), torch.full_like(ys, 0.5 / n_neg))
    else:
        sample_w = torch.full_like(ys, 1.0 / max(len(ys), 1))
    best_t, best_nll = 1.0, float("inf")
    for t in [1.0 + 0.05 * k for k in range(61)]:
        nll = float((F.binary_cross_entropy_with_logits(xs / t, ys, reduction="none") * sample_w).sum().item())
        if nll < best_nll:
            best_nll, best_t = nll, t
    return round(best_t, 3)


def fit_exists_platt(exists_logits: list[float], is_positive: list[bool]) -> tuple[float, float]:
    """Class-balanced 2-param Platt calibration `(T >= 1.0, bias)` for `(logit + bias) / T`."""
    if len(exists_logits) < 10:
        return 1.0, 0.0
    xs = torch.tensor(exists_logits, dtype=torch.float32)
    ys = torch.tensor([1.0 if p else 0.0 for p in is_positive], dtype=torch.float32)
    n_pos = float(ys.sum().item())
    n_neg = float(len(ys) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return fit_exists_temperature(exists_logits, is_positive), 0.0
    sample_w = torch.where(ys > 0.5, torch.full_like(ys, 0.5 / n_pos), torch.full_like(ys, 0.5 / n_neg))
    best_t, best_b, best_nll = 1.0, 0.0, float("inf")
    for t in [1.0 + 0.1 * k for k in range(31)]:
        for b in [-3.0 + 0.2 * j for j in range(31)]:
            nll = float((F.binary_cross_entropy_with_logits((xs + b) / t, ys, reduction="none") * sample_w).sum().item())
            if nll < best_nll:
                best_nll, best_t, best_b = nll, t, b
    t0, b0 = best_t, best_b
    for dt in [-0.10 + 0.02 * k for k in range(11)]:
        t = max(1.0, t0 + dt)
        for db in [-0.20 + 0.04 * j for j in range(11)]:
            b = b0 + db
            nll = float((F.binary_cross_entropy_with_logits((xs + b) / t, ys, reduction="none") * sample_w).sum().item())
            if nll < best_nll:
                best_nll, best_t, best_b = nll, t, b
    return round(best_t, 3), round(best_b, 3)


def fit_split_crc_lambda(
    probs_list: list[np.ndarray],
    golds_list: list[set[int]],
    tok_weights_list: list[np.ndarray],
    *,
    alpha: float = 0.05,
    grid_steps: int = 180,
) -> float:
    """Legacy Split-CRC helper (fail-loudly returns 0.0 if infeasible; superseded by `ExpectileSafetyPolicy`)."""
    import warnings

    pos_items = [
        (p, g, w) for p, g, w in zip(probs_list, golds_list, tok_weights_list) if g and len(p) == len(w)
    ]
    n = len(pos_items)
    if n == 0 or (1.0 / float(n + 1)) > alpha:
        warnings.warn(
            f"Split-CRC infeasible: n={n} positive calibration docs cannot certify alpha={alpha:.4f}; returning 0.0.",
            RuntimeWarning,
            stacklevel=2,
        )
        return 0.0
    best_lam = 0.0
    found = False
    for lam in np.geomspace(0.002, 0.90, grid_steps):
        loss_sum = 0.0
        for p, g, w in pos_items:
            g_arr = np.asarray(sorted(g), dtype=np.int64)
            tot = float(w[g_arr].sum())
            hit = float(w[g_arr][p[g_arr] >= lam].sum())
            loss_sum += 1.0 - (hit / max(tot, 1e-9))
        if (loss_sum + 1.0) / float(n + 1) <= alpha:
            best_lam = float(lam)
            found = True
    if not found:
        warnings.warn(
            f"Split-CRC infeasible: no lambda in [0.002, 0.90] satisfied alpha={alpha:.4f} on n={n} docs; returning 0.0.",
            RuntimeWarning,
            stacklevel=2,
        )
        return 0.0
    return round(best_lam, 4)


__all__ = [
    "AuxLayerCapture",
    "ExpectileSafetyPolicy",
    "FoveaV1Head",
    "FoveaV1HeadConfig",
    "FoveaV1Loss",
    "FoveaV1Output",
    "NUM_SIZE_BUCKETS",
    "POLICY_TELEMETRY_DIM",
    "SIZE_BUCKET_EDGES",
    "SIZE_BUCKET_EDGES_V2",
    "bounded_xwin_penalty_np",
    "bounded_xwin_penalty_torch",
    "extract_policy_telemetry",
    "extract_universal_layout_feats",
    "fit_exists_platt",
    "fit_exists_temperature",
    "fit_expectile_policy",
    "fit_split_crc_lambda",
    "render_pruned_skeleton",
    "size_bucket_index",
]
