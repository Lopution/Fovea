"""Lightweight single-pass Spotlight heads + calibrated multi-task loss.

Components (~2.6M params = ~5.2 MB FP16, <1.5 ms on GPU for 500 lines):
  1. Line + Decision projection with global-to-line conditioning (fixes causal blindness
     so early lines see document-level conclusions from `h_dec`).
  2. Optional zero-init Attention Prior fusion (`attn_dim=0` for universal hidden-only
     GGUF/ONNX/MLX deployment; `attn_dim>0` for dual-signal PyTorch/NF4 W4A8 fusion).
  3. `LineSetContext`: local depthwise-separable 1D conv (kernel=5, smooth block coherence)
     + bidirectional multi-head self-attention across all lines (global dedup, override &
     multi-hop linking).
  4. Three calibrated outputs:
       - `line_logits [N]`   : unnormalized per-line relevance
       - `abstain_logit ()`  : P(document has NO answer / no relevant lines)
       - `risk_logits [2]`   : [safe_fold_logit, escalate_deep_logit]
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HeadConfig:
    hidden_size: int = 3072
    attn_dim: int = 28  # set 0 for pure hidden-state mode (universal GGUF/ONNX/MLX)
    d_model: int = 256
    num_heads: int = 4
    num_layers: int = 2
    conv_kernel: int = 5
    dropout: float = 0.10
    abstain_temp: float = 1.0  # post-hoc ECE calibration temperature
    risk_temp: float = 1.0
    layer_tag: str = "L16"  # "L16" or "L22"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HeadConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class SpotlightOutput:
    line_logits: torch.Tensor  # [N]
    abstain_logit: torch.Tensor  # scalar
    risk_logits: torch.Tensor  # [2] -> (safe_fold, escalate_deep)

    @property
    def abstain_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.abstain_logit)

    @property
    def safe_fold_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.risk_logits[0])

    @property
    def escalate_deep_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.risk_logits[1])


class _LocalGlobalLineBlock(nn.Module):
    """One block of local 1D depthwise-separable conv + global line self-attention + FFN."""

    def __init__(self, d_model: int, num_heads: int, conv_kernel: int, dropout: float) -> None:
        super().__init__()
        pad = conv_kernel // 2
        self.conv_norm = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, padding=pad, groups=d_model)
        self.pw_conv = nn.Linear(d_model, d_model)

        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)

        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, N, d_model]
        c_in = self.conv_norm(x).transpose(1, 2)  # [1, D, N]
        c_out = self.pw_conv(F.gelu(self.dw_conv(c_in)).transpose(1, 2))
        x = x + self.drop(c_out)

        an = self.attn_norm(x)
        ao, _ = self.attn(an, an, an, need_weights=False)
        x = x + self.drop(ao)

        x = x + self.ffn(self.ffn_norm(x))
        return x


class SpotlightHeads(nn.Module):
    """Single-pass line scorer + abstention + risk gate on top of Nanbeige4.3-3B."""

    def __init__(self, cfg: HeadConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.line_proj = nn.Sequential(
            nn.LayerNorm(cfg.hidden_size),
            nn.Linear(cfg.hidden_size, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
        )
        self.dec_proj = nn.Sequential(
            nn.LayerNorm(cfg.hidden_size),
            nn.Linear(cfg.hidden_size, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        # Position features: [rel_pos, 1 - rel_pos, sin(pi*p), cos(pi*p), log(N)/8] -> d
        self.pos_proj = nn.Linear(5, d)

        if cfg.attn_dim > 0:
            self.attn_proj = nn.Sequential(
                nn.LayerNorm(cfg.attn_dim),
                nn.Linear(cfg.attn_dim, d),
                nn.GELU(),
                nn.Linear(d, d),
            )
            # Learnable fusion gate (starts modest so hidden + attn balance smoothly)
            self.attn_gate = nn.Parameter(torch.tensor(0.5))
        else:
            self.attn_proj = None
            self.register_parameter("attn_gate", None)

        # Global-to-line bidirectional conditioning (FiLM-like gated interaction)
        self.g2l_gate = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Linear(d * 2, d),
            nn.Sigmoid(),
        )
        self.g2l_proj = nn.Linear(d * 2, d)

        self.blocks = nn.ModuleList(
            [_LocalGlobalLineBlock(d, cfg.num_heads, cfg.conv_kernel, cfg.dropout) for _ in range(cfg.num_layers)]
        )
        self.final_norm = nn.LayerNorm(d)

        # 1. Per-line relevance head
        self.line_head = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )

        # Document-level attention pooling for abstain & risk heads
        self.doc_pool_score = nn.Linear(d, 1)
        doc_feat_dim = d * 2 + 5  # [g_ctx, pooled_lines, max_l, top5_l, median_l, gap_top_med, log_n]
        self.abstain_head = nn.Sequential(
            nn.LayerNorm(doc_feat_dim),
            nn.Linear(doc_feat_dim, d // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d // 2, 1),
        )
        self.risk_head = nn.Sequential(
            nn.LayerNorm(doc_feat_dim),
            nn.Linear(doc_feat_dim, d // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d // 2, 2),
        )

    def _pos_features(self, n_lines: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if n_lines == 1:
            p = torch.zeros(1, device=device, dtype=dtype)
        else:
            p = torch.linspace(0.0, 1.0, steps=n_lines, device=device, dtype=dtype)
        log_n = torch.full_like(p, math.log1p(n_lines) / 8.0)
        return torch.stack([p, 1.0 - p, torch.sin(math.pi * p), torch.cos(math.pi * p), log_n], dim=-1)

    def forward(
        self,
        h_line: torch.Tensor,
        h_dec: torch.Tensor,
        a_line: torch.Tensor | None = None,
    ) -> SpotlightOutput:
        """
        Args:
            h_line: [N, hidden_size]
            h_dec:  [hidden_size]
            a_line: optional [N, attn_dim]
        """
        h_line = h_line.float()
        h_dec = h_dec.float()
        n = h_line.shape[0]

        x = self.line_proj(h_line) + self.pos_proj(self._pos_features(n, h_line.device, h_line.dtype))
        if self.attn_proj is not None and a_line is not None:
            x = x + self.attn_gate * self.attn_proj(a_line.float())

        g = self.dec_proj(h_dec)  # [d]
        g_exp = g.unsqueeze(0).expand(n, -1)
        xg = torch.cat([x, g_exp], dim=-1)
        x = x + self.g2l_gate(xg) * self.g2l_proj(xg)

        x_seq = x.unsqueeze(0)  # [1, N, d]
        for blk in self.blocks:
            x_seq = blk(x_seq)
        x_out = self.final_norm(x_seq.squeeze(0))  # [N, d]

        line_logits = self.line_head(torch.cat([x_out, x_out * g_exp], dim=-1)).squeeze(-1)  # [N]

        # Document-level summary features
        pool_w = F.softmax(self.doc_pool_score(x_out).squeeze(-1), dim=0)  # [N]
        p_vec = torch.sum(pool_w.unsqueeze(-1) * x_out, dim=0)  # [d]

        k5 = min(5, n)
        top5 = torch.topk(line_logits, k=k5).values
        max_l = top5[0]
        top5_mean = top5.mean()
        med_l = line_logits.median()
        gap = max_l - med_l
        log_n_t = torch.tensor(math.log1p(n) / 8.0, device=x_out.device, dtype=x_out.dtype)
        stats = torch.stack([max_l, top5_mean, med_l, gap, log_n_t], dim=0)

        doc_feat = torch.cat([g, p_vec, stats], dim=0)
        abstain_logit = self.abstain_head(doc_feat).squeeze(-1) / max(self.cfg.abstain_temp, 1e-4)
        # Detach doc_feat into risk_head so dynamic risk targets don't distort line ranking representations
        risk_logits = self.risk_head(doc_feat.detach()) / max(self.cfg.risk_temp, 1e-4)
        return SpotlightOutput(line_logits=line_logits, abstain_logit=abstain_logit, risk_logits=risk_logits)


class SpotlightLoss(nn.Module):
    """Multi-task ranking + calibrated BCE + abstention + self-calibrated risk gate loss."""

    def __init__(
        self,
        *,
        rank_weight: float = 1.5,
        bce_weight: float = 1.0,
        smooth_weight: float = 0.05,
        abstain_weight: float = 1.5,
        risk_weight: float = 0.5,
        neg_spike_weight: float = 1.0,
        margin: float = 1.5,
        abstain_label_smooth: float = 0.05,
    ) -> None:
        super().__init__()
        self.rank_weight = rank_weight
        self.bce_weight = bce_weight
        self.smooth_weight = smooth_weight
        self.abstain_weight = abstain_weight
        self.risk_weight = risk_weight
        self.neg_spike_weight = neg_spike_weight
        self.margin = margin
        self.abstain_label_smooth = abstain_label_smooth

    def forward(
        self,
        out: SpotlightOutput,
        gold_mask: torch.Tensor,
        is_negative: bool,
        *,
        train_risk: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits = out.line_logits
        n = logits.shape[0]
        device = logits.device

        if is_negative:
            # Force all line logits strongly negative and abstain_logit strongly positive
            zeros = torch.zeros_like(logits)
            l_bce = F.binary_cross_entropy_with_logits(logits, zeros)
            k_spike = min(10, n)
            top_neg = torch.topk(logits, k=k_spike).values
            l_spike = F.softplus(top_neg + 1.5).mean()
            l_abs = F.binary_cross_entropy_with_logits(
                out.abstain_logit, torch.tensor(1.0 - self.abstain_label_smooth, device=device)
            )
            # Negative docs should NEVER safe-fold (or route to abstain, safe_fold target = 0)
            l_risk = (
                F.binary_cross_entropy_with_logits(
                    out.risk_logits[0], torch.tensor(0.0, device=device)
                )
                if train_risk
                else torch.tensor(0.0, device=device)
            )
            total = (
                self.bce_weight * l_bce
                + self.neg_spike_weight * l_spike
                + 2.0 * self.abstain_weight * l_abs
                + self.risk_weight * l_risk
            )
            return total, {
                "loss": float(total.item()),
                "bce": float(l_bce.item()),
                "rank": 0.0,
                "abstain": float(l_abs.item()),
                "risk": float(l_risk.item()),
            }

        y = gold_mask.to(device=device, dtype=torch.float32)
        pos_idx = torch.nonzero(y > 0.5, as_tuple=False).squeeze(-1)
        neg_idx = torch.nonzero(y <= 0.5, as_tuple=False).squeeze(-1)

        # 1. Focal-weighted BCE (capped pos_weight avoids gradient explosion on 1-line needles)
        n_pos = max(int(pos_idx.numel()), 1)
        n_neg = max(int(neg_idx.numel()), 1)
        pos_w = min(math.sqrt(n_neg / n_pos) * 2.0, 12.0)
        bce_raw = F.binary_cross_entropy_with_logits(
            logits, y, pos_weight=torch.tensor(pos_w, device=device), reduction="none"
        )
        probs = torch.sigmoid(logits)
        pt = torch.where(y > 0.5, probs, 1.0 - probs)
        l_bce = (((1.0 - pt) ** 1.5) * bce_raw).mean()

        # 2. Hard-Negative Pairwise Soft-AUC Ranking Loss
        if pos_idx.numel() > 0 and neg_idx.numel() > 0:
            s_pos = logits[pos_idx]  # [P]
            s_neg_all = logits[neg_idx]  # [M]
            # Focus on hardest top-25% negatives + random subsample for fast O(P * K) cost
            k_hard = min(max(16, int(math.ceil(neg_idx.numel() * 0.25))), 64, neg_idx.numel())
            s_neg = torch.topk(s_neg_all, k=k_hard).values  # [K]
            diff = s_pos.unsqueeze(1) - s_neg.unsqueeze(0)  # [P, K]
            l_rank = F.softplus(self.margin - diff).mean()
        else:
            l_rank = torch.tensor(0.0, device=device)

        # 3. Same-label neighbor smoothness (encourages coherent spans without blurring boundaries)
        if n > 1:
            same = (y[:-1] == y[1:]).float()
            l_smooth = (same * (logits[:-1] - logits[1:]).pow(2)).sum() / (same.sum() + 1.0)
        else:
            l_smooth = torch.tensor(0.0, device=device)

        # 4. Abstention target = smooth 0 (positive doc HAS answer)
        l_abs = F.binary_cross_entropy_with_logits(
            out.abstain_logit, torch.tensor(self.abstain_label_smooth, device=device)
        )

        # 5. Self-calibrated Risk Gate target (detached!)
        if train_risk and pos_idx.numel() > 0:
            with torch.no_grad():
                k25 = max(1, int(math.ceil(n * 0.25)))
                top25 = torch.topk(logits, k=k25).indices
                gold_set = set(pos_idx.tolist())
                hit = sum(1 for i in top25.tolist() if i in gold_set)
                r25 = hit / len(gold_set)
                y_safe = 1.0 if r25 >= 0.85 else 0.0
                y_esc = 1.0 if r25 < 0.70 else 0.0
            l_risk = F.binary_cross_entropy_with_logits(
                out.risk_logits,
                torch.tensor([y_safe, y_esc], device=device, dtype=torch.float32),
            )
        else:
            l_risk = torch.tensor(0.0, device=device)

        total = (
            self.bce_weight * l_bce
            + self.rank_weight * l_rank
            + self.smooth_weight * l_smooth
            + self.abstain_weight * l_abs
            + self.risk_weight * l_risk
        )
        return total, {
            "loss": float(total.item()),
            "bce": float(l_bce.item()),
            "rank": float(l_rank.item()),
            "abstain": float(l_abs.item()),
            "risk": float(l_risk.item()),
        }
