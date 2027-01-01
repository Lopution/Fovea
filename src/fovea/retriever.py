"""Frozen-Backbone Layer-8 Hybrid Cross-Document Retrieval Side-Head (<1.6 MB FP16).

Designed to sit directly on top of a 100% FROZEN Fovea-3B Layer-8 hidden state
(zero impact on L16/L22 weights, ~36% of L22 compute) for ultra-fast whole-repo
file/chunk coarse retrieval:
  1. Dense branch: attention-pooled + mean-pooled 256-d L2-normalized embedding.
  2. Neural-IDF sparse branch: learned per-token salience (`softplus`) aggregated
     by max per token_id — preserves exact code symbol/error/identifier recall
     (like SPLADE-lite) while staying <1 KB per indexed file.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save


@dataclass
class RetrieverConfig:
    hidden_size: int = 2560
    embed_dim: int = 256
    layer_idx: int = 8  # 1-based layer index (default L8 = 36% depth of 22L backbone)
    top_sparse_terms: int = 64
    init_logit_scale: float = 20.0
    init_sparse_alpha: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "embed_dim": self.embed_dim,
            "layer_idx": self.layer_idx,
            "top_sparse_terms": self.top_sparse_terms,
            "init_logit_scale": self.init_logit_scale,
            "init_sparse_alpha": self.init_sparse_alpha,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RetrieverConfig":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class HybridL8RetrieverHead(nn.Module):
    """~0.79M-param (~1.59 MB FP16) Dense + Neural-IDF side-head on frozen L8 states."""

    def __init__(self, cfg: RetrieverConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_size
        e = cfg.embed_dim
        self.norm = _RMSNorm(d)
        self.shared_proj = nn.Linear(d, e, bias=False)
        self.q_adapter = nn.Linear(e, e, bias=False)
        self.d_adapter = nn.Linear(e, e, bias=False)
        # Residual init near identity for fast stable convergence on frozen L8 states
        nn.init.eye_(self.q_adapter.weight)
        nn.init.eye_(self.d_adapter.weight)
        self.pool_gate = nn.Linear(d, 1)
        self.tok_salience = nn.Linear(d, 1)
        nn.init.zeros_(self.pool_gate.weight)
        nn.init.zeros_(self.pool_gate.bias)
        nn.init.normal_(self.tok_salience.weight, std=0.02)
        nn.init.constant_(self.tok_salience.bias, -1.0)
        self.log_logit_scale = nn.Parameter(torch.tensor(math.log(cfg.init_logit_scale), dtype=torch.float32))
        self.log_sparse_alpha = nn.Parameter(torch.tensor(math.log(max(cfg.init_sparse_alpha, 1e-3)), dtype=torch.float32))

    @property
    def logit_scale(self) -> torch.Tensor:
        return self.log_logit_scale.exp().clamp(min=1.0, max=60.0)

    @property
    def sparse_alpha(self) -> torch.Tensor:
        return self.log_sparse_alpha.exp().clamp(min=0.01, max=2.0)

    def encode(
        self,
        hidden_l8: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        is_query: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode frozen L8 hidden states `[B, T, H]` -> `(dense [B, E], tok_weights [B, T])`."""
        h = self.norm(hidden_l8.float())
        if attention_mask is None:
            mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        else:
            mask = attention_mask.bool()

        # Attention-weighted + mean pooling (handles long code files without diluting key lines)
        gate_logits = self.pool_gate(h).squeeze(-1).masked_fill(~mask, -1e4)
        attn_w = torch.softmax(gate_logits, dim=-1)
        h_attn = torch.einsum("bt,bth->bh", attn_w, h)
        m_f = mask.float()
        h_mean = (h * m_f.unsqueeze(-1)).sum(dim=1) / m_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_pool = 0.5 * (h_attn + h_mean)

        z = self.shared_proj(h_pool)
        z = self.q_adapter(z) if is_query else self.d_adapter(z)
        dense = F.normalize(z, p=2, dim=-1)

        # Neural-IDF positive token salience: log1p(relu(s)) keeps sparse weights bounded & crisp
        sal = torch.log1p(F.relu(self.tok_salience(h).squeeze(-1))) * m_f
        return dense, sal

    @staticmethod
    def sparse_bag_from_tokens(
        input_ids: torch.Tensor,
        tok_weights: torch.Tensor,
        *,
        top_k: int = 64,
        ignore_ids: set[int] | None = None,
    ) -> dict[int, float]:
        """Aggregate 1D `[T]` token salience into `{token_id: max_weight}` keeping top-K terms."""
        ids = input_ids.detach().cpu().tolist()
        ws = tok_weights.detach().cpu().tolist()
        bag: dict[int, float] = {}
        ign = ignore_ids or set()
        for tid, w in zip(ids, ws):
            if w <= 1e-4 or tid in ign:
                continue
            prev = bag.get(tid)
            if prev is None or w > prev:
                bag[tid] = float(w)
        if len(bag) > top_k:
            bag = dict(sorted(bag.items(), key=lambda kv: -kv[1])[:top_k])
        return bag

    def compute_hybrid_logits(
        self,
        q_dense: torch.Tensor,
        d_dense: torch.Tensor,
        q_ids: torch.Tensor,
        q_sal: torch.Tensor,
        d_ids: torch.Tensor,
        d_sal: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `[B_q, B_d]` hybrid dense + neural-IDF similarity matrix (fully differentiable!)."""
        dense_sim = q_dense @ d_dense.T  # [Bq, Bd]

        # Differentiable exact token-overlap inner product on matching token IDs:
        # match[i, j, tq, td] = (q_ids[i, tq] == d_ids[j, td]) without O(V) dense scatter!
        # Aggregate per-sample max weight per unique token ID inside each sequence via small loop/mask:
        bq, bd = q_ids.shape[0], d_ids.shape[0]
        sparse_sim = torch.zeros((bq, bd), dtype=q_dense.dtype, device=q_dense.device)
        # Keep only positive salience positions (typically compact after log1p(relu))
        for i in range(bq):
            qi = q_ids[i]
            qw = q_sal[i]
            # Deduplicate query token weights by taking max over identical token ids
            nz_q = qw > 0
            if not bool(nz_q.any()):
                continue
            qi_nz = qi[nz_q]
            qw_nz = qw[nz_q]
            # Deduplicate query token IDs via max salience (matches sparse_bag_from_tokens exactly!)
            uq_ids, inv = torch.unique(qi_nz, return_inverse=True)
            uq_w = torch.zeros(uq_ids.shape[0], dtype=qw_nz.dtype, device=qw_nz.device)
            uq_w.scatter_reduce_(0, inv, qw_nz, reduce="amax", include_self=False)
            # Pairwise match against all docs `[Bd, Td]`
            eq = d_ids.unsqueeze(1) == uq_ids.view(1, -1, 1)  # [Bd, Uq, Td]
            matched_dw = (eq.float() * d_sal.unsqueeze(1)).amax(dim=-1)  # [Bd, Uq]
            q_norm = uq_w.pow(2).sum().sqrt().clamp(min=1.0)
            d_norm = d_sal.pow(2).sum(dim=-1).sqrt().clamp(min=1.0)
            sparse_sim[i] = (matched_dw @ uq_w) / (q_norm * d_norm)

        return self.logit_scale * (dense_sim + self.sparse_alpha * sparse_sim)


def save_retriever_checkpoint(
    head: HybridL8RetrieverHead,
    out_dir: str | Path,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    st_save(state, str(out / "retriever.safetensors"))
    cfg = head.cfg.to_dict()
    if extra_meta:
        cfg["meta"] = extra_meta
    (out / "retriever_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def load_retriever_checkpoint(ckpt_dir: str | Path, device: str | torch.device = "cpu") -> HybridL8RetrieverHead:
    ckpt = Path(ckpt_dir)
    cfg = RetrieverConfig.from_dict(json.loads((ckpt / "retriever_config.json").read_text(encoding="utf-8")))
    head = HybridL8RetrieverHead(cfg).to(device).eval()
    state = st_load(str(ckpt / "retriever.safetensors"))
    head.load_state_dict({k: v.to(device) for k, v in state.items()})
    return head


@dataclass
class HybridRepoIndex:
    """In-memory ultra-lightweight hybrid repo index (<1 KB per indexed file/chunk)."""

    doc_ids: list[str] = field(default_factory=list)
    dense_vecs: np.ndarray | None = None  # [N, E] float32 unit-normalized
    sparse_bags: list[dict[int, float]] = field(default_factory=list)
    sparse_norms: np.ndarray | None = None
    sparse_alpha: float = 0.25

    def add_batch(self, doc_ids: list[str], dense: np.ndarray, sparse_bags: list[dict[int, float]]) -> None:
        arr = np.asarray(dense, dtype=np.float32)
        norms = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
        arr = arr / norms
        sn = np.array([max(1.0, math.sqrt(sum(v * v for v in b.values()))) for b in sparse_bags], dtype=np.float32)
        self.doc_ids.extend(doc_ids)
        self.sparse_bags.extend(sparse_bags)
        self.dense_vecs = arr if self.dense_vecs is None else np.vstack([self.dense_vecs, arr])
        self.sparse_norms = sn if self.sparse_norms is None else np.concatenate([self.sparse_norms, sn])

    def search(self, q_dense: np.ndarray, q_sparse: dict[int, float], *, top_k: int = 10) -> list[tuple[str, float]]:
        if not self.doc_ids or self.dense_vecs is None or self.sparse_norms is None:
            return []
        qv = np.asarray(q_dense, dtype=np.float32).reshape(-1)
        qv = qv / max(float(np.linalg.norm(qv)), 1e-8)
        scores = self.dense_vecs @ qv
        if q_sparse and self.sparse_alpha > 0.0:
            qn = max(1.0, math.sqrt(sum(v * v for v in q_sparse.values())))
            sp = np.zeros(len(self.doc_ids), dtype=np.float32)
            for idx, bag in enumerate(self.sparse_bags):
                dot = 0.0
                for tid, qw in q_sparse.items():
                    dw = bag.get(tid)
                    if dw is not None:
                        dot += qw * dw
                if dot > 0.0:
                    sp[idx] = dot / (qn * float(self.sparse_norms[idx]))
            scores = scores + self.sparse_alpha * sp
        order = np.argsort(-scores)[:top_k]
        return [(self.doc_ids[int(i)], float(scores[int(i)])) for i in order]
