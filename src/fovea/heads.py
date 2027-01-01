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
from dataclasses import asdict, dataclass, field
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
    pooling_mode: str = "end"  # "end" (v0.2), "end_mean", or "multi" (end + mean + query-aware token pooling)
    num_budget_bins: int = 0  # 0 (v0.2) or 4 (v0.3 token-budget miss risk at 10%/20%/30%/50%)
    aux_layers: list[int] = field(default_factory=list)  # e.g. [12] for L16, [12, 16] for L22 multi-layer fusion
    attn_layers: list[int] = field(default_factory=list)  # 1-based layers for O(L) Q_probe @ K^T when attn_dim > 0
    attn_branch_dropout: float = 0.0  # anti-collapse branch dropout (e.g. 0.50 during training -> dual-mode fallback)
    use_doc_threshold: bool = False  # v0.6 Exp T1: learned per-document dynamic logit threshold head (tau_doc)
    bidir_from_layer: int = 0  # v0.6 Track 1: 1-based layer from which backbone attention switches Causal -> Bidirectional (e.g. 17 -> L17..L22)
    struct_feat_dim: int = 0  # v0.6 Track 2: 0 (off) or 6 (deterministic indent/header/blank/len/break features)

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
    budget_risk_logits: torch.Tensor | None = None  # optional [B] -> P(miss_90% | q, D, budget_b)
    doc_threshold: torch.Tensor | None = None  # optional scalar per-doc logit cutoff (v0.6 Exp T1)

    @property
    def abstain_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.abstain_logit)

    @property
    def safe_fold_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.risk_logits[0])

    @property
    def escalate_deep_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.risk_logits[1])

    @property
    def budget_risk_probs(self) -> torch.Tensor | None:
        return torch.sigmoid(self.budget_risk_logits) if self.budget_risk_logits is not None else None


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
        if cfg.struct_feat_dim > 0:
            self.struct_proj = nn.Linear(cfg.struct_feat_dim, d)
            nn.init.zeros_(self.struct_proj.weight)
            nn.init.zeros_(self.struct_proj.bias)
        else:
            self.struct_proj = None

        if cfg.attn_dim > 0:
            self.attn_proj = nn.Sequential(
                nn.LayerNorm(cfg.attn_dim),
                nn.Linear(cfg.attn_dim, d),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(d, d),
            )
            # Zero-init gate when anti-collapse dropout is enabled so hidden states lead safely
            init_g = 0.0 if cfg.attn_branch_dropout > 0.0 else 0.5
            self.attn_gate = nn.Parameter(torch.tensor(init_g))
        else:
            self.attn_proj = None
            self.register_parameter("attn_gate", None)

        # Optional multi-layer pure hidden-state fusion (zero-init residual gates on e.g. L12 / L16)
        if cfg.aux_layers:
            self.aux_projs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(cfg.hidden_size),
                        nn.Linear(cfg.hidden_size, d),
                        nn.GELU(),
                        nn.Dropout(cfg.dropout),
                        nn.Linear(d, d),
                    )
                    for _ in cfg.aux_layers
                ]
            )
            self.aux_gates = nn.Parameter(torch.zeros(len(cfg.aux_layers)))
        else:
            self.aux_projs = None
            self.register_parameter("aux_gates", None)

        # Optional v0.3 multi-granularity line pooling (100% pure hidden states, zero attention hooks)
        if cfg.pooling_mode in ("end_mean", "multi"):
            self.mean_proj = nn.Sequential(
                nn.LayerNorm(cfg.hidden_size),
                nn.Linear(cfg.hidden_size, d),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(d, d),
            )
            self.mean_gate = nn.Parameter(torch.tensor(0.25))
        else:
            self.mean_proj = None
            self.register_parameter("mean_gate", None)

        if cfg.pooling_mode == "multi":
            self.qpool_dim = 128
            self.qpool_q = nn.Sequential(nn.LayerNorm(cfg.hidden_size), nn.Linear(cfg.hidden_size, self.qpool_dim))
            self.qpool_k = nn.Sequential(nn.LayerNorm(cfg.hidden_size), nn.Linear(cfg.hidden_size, self.qpool_dim))
            self.qpool_proj = nn.Sequential(
                nn.LayerNorm(cfg.hidden_size),
                nn.Linear(cfg.hidden_size, d),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(d, d),
            )
            self.qpool_gate = nn.Parameter(torch.tensor(0.25))
        else:
            self.qpool_dim = 0
            self.qpool_q = None
            self.qpool_k = None
            self.qpool_proj = None
            self.register_parameter("qpool_gate", None)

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
        if cfg.num_budget_bins > 0:
            self.budget_risk_head = nn.Sequential(
                nn.LayerNorm(doc_feat_dim),
                nn.Linear(doc_feat_dim, d // 2),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(d // 2, cfg.num_budget_bins),
            )
        else:
            self.budget_risk_head = None

        # Optional v0.6 Exp T1: per-document dynamic logit threshold head (tau_doc = max_l - delta_below_peak)
        # Takes detached [g, p_vec, 12 distribution stats] so threshold calibration never corrupts line rankings.
        if cfg.use_doc_threshold:
            tau_feat_dim = d * 2 + 12
            self.tau_head = nn.Sequential(
                nn.LayerNorm(tau_feat_dim),
                nn.Linear(tau_feat_dim, d // 2),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(d // 2, 1),
            )
            # Zero-init final weights + bias=-0.77 -> initial delta_below_peak ≈ 2.0 (RelPeak prior)
            nn.init.zeros_(self.tau_head[-1].weight)
            nn.init.constant_(self.tau_head[-1].bias, -0.77)
        else:
            self.tau_head = None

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
        *,
        h_mean: torch.Tensor | None = None,
        h_qpool: torch.Tensor | None = None,
        aux_h_lines: list[torch.Tensor] | None = None,
        struct_feats: torch.Tensor | None = None,
    ) -> SpotlightOutput:
        """
        Args:
            h_line:  [N, hidden_size] (line-end hidden states)
            h_dec:   [hidden_size]    (document decision cursor hidden state)
            a_line:  optional [N, attn_dim]
            h_mean:  optional [N, hidden_size] (line mean-pooled hidden states)
            h_qpool: optional [N, hidden_size] (query-aware token-pooled hidden states)
            aux_h_lines: optional list of [N, hidden_size] auxiliary-layer line-end hidden states
        """
        h_line = h_line.float()
        h_dec = h_dec.float()
        n = h_line.shape[0]

        x = self.line_proj(h_line) + self.pos_proj(self._pos_features(n, h_line.device, h_line.dtype))
        if self.struct_proj is not None and struct_feats is not None:
            x = x + self.struct_proj(struct_feats.to(device=h_line.device, dtype=h_line.dtype))
        if self.mean_proj is not None and h_mean is not None:
            x = x + self.mean_gate * self.mean_proj(h_mean.float())
        if self.qpool_proj is not None and h_qpool is not None:
            x = x + self.qpool_gate * self.qpool_proj(h_qpool.float())
        if self.aux_projs is not None and aux_h_lines is not None:
            for gi, (proj, ah) in enumerate(zip(self.aux_projs, aux_h_lines)):
                x = x + self.aux_gates[gi] * proj(ah.float())
        if self.attn_proj is not None and a_line is not None:
            drop_attn = (
                self.training
                and self.cfg.attn_branch_dropout > 0.0
                and float(torch.rand(()).item()) < self.cfg.attn_branch_dropout
            )
            if not drop_attn:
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
        det_feat = doc_feat.detach()
        risk_logits = self.risk_head(det_feat) / max(self.cfg.risk_temp, 1e-4)
        budget_risk_logits = (
            self.budget_risk_head(det_feat) / max(self.cfg.risk_temp, 1e-4)
            if self.budget_risk_head is not None
            else None
        )
        doc_threshold: torch.Tensor | None = None
        if self.tau_head is not None:
            sorted_l = torch.sort(line_logits.detach(), descending=True).values
            t_max = sorted_l[0]
            t_top3 = sorted_l[: min(3, n)].mean()
            t_top5 = sorted_l[: min(5, n)].mean()
            t_top10 = sorted_l[: min(10, n)].mean()
            t_q90 = sorted_l[min(n - 1, int(0.10 * (n - 1)))]
            t_q75 = sorted_l[min(n - 1, int(0.25 * (n - 1)))]
            t_med = sorted_l[n // 2]
            t_mean = sorted_l.mean()
            t_std = sorted_l.std(unbiased=False) if n > 1 else torch.zeros_like(t_max)
            t_gap90 = t_max - t_q90
            t_frac0 = (sorted_l > 0.0).float().mean()
            tau_stats = torch.stack(
                [t_max, t_top3, t_top5, t_top10, t_q90, t_q75, t_med, t_mean, t_std, t_gap90, t_frac0, log_n_t],
                dim=0,
            )
            tau_feat = torch.cat([g.detach(), p_vec.detach(), tau_stats], dim=0)
            delta_below_peak = 0.15 + 5.85 * torch.sigmoid(self.tau_head(tau_feat).squeeze(-1))
            doc_threshold = t_max - delta_below_peak
        return SpotlightOutput(
            line_logits=line_logits,
            abstain_logit=abstain_logit,
            risk_logits=risk_logits,
            budget_risk_logits=budget_risk_logits,
            doc_threshold=doc_threshold,
        )

    def forward_from_sequence(
        self,
        hs_seq: torch.Tensor,
        line_end_pos: list[int],
        line_rel_toks: list[list[int]],
        doc_start: int,
        dec_pos: int,
        a_line: torch.Tensor | None = None,
        *,
        precomputed_idx: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None = None,
        aux_h_lines: list[torch.Tensor] | None = None,
        struct_feats: torch.Tensor | None = None,
    ) -> SpotlightOutput:
        """Vectorized single-pass line readout directly from sequence hidden states `[L, H]`."""
        device = hs_seq.device
        if precomputed_idx is not None:
            idx_t, tok_idx, line_ids = precomputed_idx
        else:
            idx_t = torch.tensor(line_end_pos, dtype=torch.long, device=device)
            tok_idx = None
            line_ids = None
        h_end = hs_seq[idx_t].float()
        h_dec = hs_seq[dec_pos].float()
        if self.cfg.pooling_mode == "end" or self.mean_proj is None:
            return self.forward(h_end, h_dec, a_line, aux_h_lines=aux_h_lines, struct_feats=struct_feats)

        n_lines = len(line_end_pos)
        seq_len = hs_seq.shape[0]
        if tok_idx is None or line_ids is None:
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
            if not tok_pos_list:
                return self.forward(h_end, h_dec, a_line, h_mean=h_end, h_qpool=h_end, aux_h_lines=aux_h_lines)
            tok_idx = torch.tensor(tok_pos_list, dtype=torch.long, device=device)
            line_ids = torch.tensor(line_id_list, dtype=torch.long, device=device)
        elif tok_idx.numel() == 0:
            return self.forward(h_end, h_dec, a_line, h_mean=h_end, h_qpool=h_end, aux_h_lines=aux_h_lines)

        hs_tok = hs_seq[tok_idx].float()

        h_mean = torch.zeros((n_lines, hs_tok.shape[-1]), dtype=torch.float32, device=device)
        counts = torch.zeros((n_lines,), dtype=torch.float32, device=device)
        h_mean.index_add_(0, line_ids, hs_tok)
        counts.index_add_(0, line_ids, torch.ones_like(line_ids, dtype=torch.float32))
        h_mean = h_mean / counts.clamp_min(1.0).unsqueeze(-1)

        h_qpool: torch.Tensor | None = None
        if self.cfg.pooling_mode == "multi" and self.qpool_q is not None and self.qpool_k is not None:
            q_vec = self.qpool_q(h_dec)
            k_tok = self.qpool_k(hs_tok)
            raw_s = torch.matmul(k_tok, q_vec) / math.sqrt(self.qpool_dim)
            line_max = torch.full((n_lines,), -1e9, dtype=torch.float32, device=device)
            line_max.scatter_reduce_(0, line_ids, raw_s, reduce="amax", include_self=True)
            exp_s = torch.exp((raw_s - line_max[line_ids]).clamp(-20.0, 0.0))
            line_sum = torch.zeros((n_lines,), dtype=torch.float32, device=device)
            line_sum.index_add_(0, line_ids, exp_s)
            attn_w = exp_s / line_sum[line_ids].clamp_min(1e-6)
            h_qpool = torch.zeros((n_lines, hs_tok.shape[-1]), dtype=torch.float32, device=device)
            h_qpool.index_add_(0, line_ids, hs_tok * attn_w.unsqueeze(-1))

        return self.forward(h_end, h_dec, a_line, h_mean=h_mean, h_qpool=h_qpool, aux_h_lines=aux_h_lines, struct_feats=struct_feats)


def cross_window_margin_loss(
    pos_gold_logits: torch.Tensor,
    neg_win_logits: torch.Tensor,
    *,
    margin: float = 1.5,
    k_hard: int = 32,
) -> torch.Tensor:
    """Align absolute logit scales across windows by separating positive-window gold lines from hard distractors in negative windows."""
    if pos_gold_logits.numel() == 0 or neg_win_logits.numel() == 0:
        return torch.tensor(0.0, device=pos_gold_logits.device if pos_gold_logits.numel() else neg_win_logits.device)
    k = min(k_hard, int(neg_win_logits.numel()))
    hard_neg = torch.topk(neg_win_logits, k=k).values
    diff = pos_gold_logits.unsqueeze(1) - hard_neg.unsqueeze(0)
    return F.softplus(margin - diff).mean()


class SpotlightLoss(nn.Module):
    """Multi-task ranking + calibrated BCE + abstention + budget-aware risk gate loss."""

    def __init__(
        self,
        *,
        rank_weight: float = 1.5,
        bce_weight: float = 1.0,
        smooth_weight: float = 0.05,
        boundary_weight: float = 0.0,
        abstain_weight: float = 1.5,
        risk_weight: float = 0.5,
        budget_risk_weight: float = 0.4,
        neg_spike_weight: float = 1.0,
        margin: float = 1.5,
        abstain_label_smooth: float = 0.05,
        pos_weight_mult: float = 2.0,
        pos_weight_cap: float = 12.0,
        budget_bins: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50),
        tau_weight: float = 1.0,
        f1_line_weight: float = 0.15,
        listwise_weight: float = 0.0,
        distant_neg_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.rank_weight = rank_weight
        self.bce_weight = bce_weight
        self.smooth_weight = smooth_weight
        self.boundary_weight = boundary_weight
        self.abstain_weight = abstain_weight
        self.risk_weight = risk_weight
        self.budget_risk_weight = budget_risk_weight
        self.neg_spike_weight = neg_spike_weight
        self.margin = margin
        self.abstain_label_smooth = abstain_label_smooth
        self.pos_weight_mult = pos_weight_mult
        self.pos_weight_cap = pos_weight_cap
        self.budget_bins = budget_bins
        self.tau_weight = tau_weight
        self.f1_line_weight = f1_line_weight
        self.listwise_weight = listwise_weight
        self.distant_neg_weight = distant_neg_weight

    def forward(
        self,
        out: SpotlightOutput,
        gold_mask: torch.Tensor,
        is_negative: bool,
        *,
        train_risk: bool = True,
        line_tok_lens: list[int] | None = None,
        line_grades: torch.Tensor | None = None,
        escalate_target_override: float | None = None,
        return_info: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        logits = out.line_logits
        n = logits.shape[0]
        device = logits.device

        if is_negative:
            zeros = torch.zeros_like(logits)
            l_bce = F.binary_cross_entropy_with_logits(logits, zeros)
            k_spike = min(10, n)
            top_neg = torch.topk(logits, k=k_spike).values
            l_spike = F.softplus(top_neg + 1.5).mean()
            l_abs = F.binary_cross_entropy_with_logits(
                out.abstain_logit, torch.tensor(1.0 - self.abstain_label_smooth, device=device)
            )
            l_risk = (
                F.binary_cross_entropy_with_logits(out.risk_logits[0], torch.tensor(0.0, device=device))
                if train_risk
                else torch.tensor(0.0, device=device)
            )
            l_brisk = (
                F.binary_cross_entropy_with_logits(
                    out.budget_risk_logits, torch.zeros_like(out.budget_risk_logits)
                )
                if (train_risk and out.budget_risk_logits is not None)
                else torch.tensor(0.0, device=device)
            )
            total = (
                self.bce_weight * l_bce
                + self.neg_spike_weight * l_spike
                + 2.0 * self.abstain_weight * l_abs
                + self.risk_weight * l_risk
                + self.budget_risk_weight * l_brisk
            )
            if not return_info:
                return total, {}
            return total, {
                "loss": float(total.item()),
                "bce": float(l_bce.item()),
                "rank": 0.0,
                "abstain": float(l_abs.item()),
                "risk": float(l_risk.item()),
            }

        y = gold_mask.to(device=device, dtype=torch.float32)
        g_t = line_grades.to(device=device, dtype=torch.float32) if line_grades is not None else None
        pos_idx = torch.nonzero((g_t > 0.55) if g_t is not None else (y > 0.5), as_tuple=False).squeeze(-1)
        if pos_idx.numel() == 0:
            pos_idx = torch.nonzero(y > 0.5, as_tuple=False).squeeze(-1)
        neg_idx = torch.nonzero((g_t <= 0.05) if g_t is not None else (y <= 0.5), as_tuple=False).squeeze(-1)

        # 1. Calibrated Focal-weighted BCE (supports 3-tier graded utility targets when `line_grades` is provided)
        n_pos = max(int(pos_idx.numel()), 1)
        n_neg = max(int(neg_idx.numel()), 1)
        pos_w = max(1.0, min(math.sqrt(n_neg / n_pos) * self.pos_weight_mult, self.pos_weight_cap))
        if g_t is not None:
            y_target = g_t.clamp(0.0, 1.0)
            sample_w = torch.where(g_t >= 0.85, pos_w, torch.where(g_t >= 0.55, 1.0 + 0.65 * (pos_w - 1.0), 1.0))
            bce_raw = F.binary_cross_entropy_with_logits(logits, y_target, reduction="none") * sample_w
            probs = torch.sigmoid(logits)
            pt = y_target * probs + (1.0 - y_target) * (1.0 - probs)
            l_bce = (((1.0 - pt) ** 1.5) * bce_raw).mean()
        else:
            bce_raw = F.binary_cross_entropy_with_logits(
                logits, y, pos_weight=torch.tensor(pos_w, device=device), reduction="none"
            )
            probs = torch.sigmoid(logits)
            pt = torch.where(y > 0.5, probs, 1.0 - probs)
            l_bce = (((1.0 - pt) ** 1.5) * bce_raw).mean()

        # 2. Hard-Negative Pairwise Soft-AUC Ranking Loss (+ optional core > structural tier margin & distant hard-neg focus)
        l_listwise = torch.tensor(0.0, device=device)
        if pos_idx.numel() > 0 and neg_idx.numel() > 0:
            s_pos = logits[pos_idx]
            s_neg_all = logits[neg_idx]
            k_hard = min(max(16, int(math.ceil(neg_idx.numel() * 0.25))), 64, neg_idx.numel())
            s_neg = torch.topk(s_neg_all, k=k_hard).values
            diff = s_pos.unsqueeze(1) - s_neg.unsqueeze(0)
            l_rank = F.softplus(self.margin - diff).mean()
            # Explicit distant hard-negative focus (dist >= 5 lines from every gold line -> targets 72.2% Squeez FP mode!)
            if self.distant_neg_weight > 0.0:
                dists = (neg_idx.unsqueeze(1) - pos_idx.unsqueeze(0)).abs().min(dim=1).values
                dist_mask = dists >= 5
                if bool(dist_mask.any().item()):
                    s_dist_all = logits[neg_idx[dist_mask]]
                    k_dist = min(24, int(s_dist_all.numel()))
                    s_dist = torch.topk(s_dist_all, k=k_dist).values
                    l_rank = l_rank + self.distant_neg_weight * F.softplus(self.margin - (s_pos.unsqueeze(1) - s_dist.unsqueeze(0))).mean()
            if g_t is not None:
                core_idx = torch.nonzero(g_t >= 0.85, as_tuple=False).squeeze(-1)
                struct_idx = torch.nonzero((g_t > 0.05) & (g_t <= 0.55), as_tuple=False).squeeze(-1)
                if core_idx.numel() > 0 and struct_idx.numel() > 0:
                    tier_diff = logits[core_idx].unsqueeze(1) - logits[struct_idx].unsqueeze(0)
                    l_rank = l_rank + 0.35 * F.softplus(0.8 - tier_diff).mean()
            # Optional ListNet KL calibration (optimizes top-of-list precision & cross-doc relative probability mass)
            if self.listwise_weight > 0.0:
                q_raw = g_t.clamp(min=0.0) if g_t is not None else y.clamp(min=0.0)
                q_sum = q_raw.sum()
                if q_sum.item() > 0:
                    q_dist = q_raw / q_sum
                    log_p = F.log_softmax(logits, dim=0)
                    ent_q = -(q_dist * torch.log(q_dist.clamp(min=1e-8))).sum()
                    l_listwise = (-(q_dist * log_p).sum() - ent_q).clamp(min=0.0)
        else:
            l_rank = torch.tensor(0.0, device=device)

        # 3. 1D Span-Coherence & Boundary-Cliff Contrast (100% vectorized, zero GPU-CPU sync!)
        # Normalizes positive-block coherence separately so long blocks aren't drowned out 20:1 by negative pairs,
        # and sharpens exact span start/end cliffs (`y[i] != y[i+1]`) for crisp contiguous block decoding.
        l_boundary = torch.tensor(0.0, device=device)
        if n > 1:
            y_l, y_r = y[:-1], y[1:]
            diff_adj = logits[:-1] - logits[1:]
            both_pos = ((y_l > 0.5) & (y_r > 0.5)).float()
            both_neg = ((y_l <= 0.5) & (y_r <= 0.5)).float()
            edge = (y_l != y_r).float()
            l_pos_coh = (both_pos * F.smooth_l1_loss(logits[:-1], logits[1:], beta=0.5, reduction="none")).sum() / (
                both_pos.sum() + 1.0
            )
            l_neg_coh = (both_neg * diff_adj.pow(2)).sum() / (both_neg.sum() + 1.0)
            l_smooth = 2.0 * l_pos_coh + 0.5 * l_neg_coh
            if self.boundary_weight > 0.0:
                sign_edge = torch.where(y_l > 0.5, 1.0, -1.0)
                signed_gap = sign_edge * diff_adj
                l_boundary = (edge * F.softplus(self.margin - signed_gap)).sum() / (edge.sum() + 1.0)
        else:
            l_smooth = torch.tensor(0.0, device=device)

        # 4. Abstention target = smooth 0 (positive doc HAS answer)
        l_abs = F.binary_cross_entropy_with_logits(
            out.abstain_logit, torch.tensor(self.abstain_label_smooth, device=device)
        )

        # 5. Self-calibrated Risk Gate target + Strict Token-Budget Miss Risk targets (detached!)
        l_brisk = torch.tensor(0.0, device=device)
        if train_risk and pos_idx.numel() > 0:
            with torch.no_grad():
                order = torch.argsort(logits, descending=True).tolist()
                gold_set = set(pos_idx.tolist())
                tok_lens = line_tok_lens if (line_tok_lens and len(line_tok_lens) == n) else [1] * n
                total_toks = max(1, sum(tok_lens))

                def _tok_recall(frac: float) -> float:
                    lim = max(1, int(math.ceil(total_toks * frac)))
                    acc = 0
                    hit = 0
                    for idx_i in order:
                        if acc + tok_lens[idx_i] > lim:
                            continue
                        acc += tok_lens[idx_i]
                        if idx_i in gold_set:
                            hit += 1
                        if acc >= lim:
                            break
                    return hit / len(gold_set)

                r25 = _tok_recall(0.25)
                y_safe = 1.0 if r25 >= 0.85 else 0.0
                y_esc = float(escalate_target_override) if escalate_target_override is not None else (1.0 if r25 < 0.70 else 0.0)
                if out.budget_risk_logits is not None:
                    bins = self.budget_bins[: int(out.budget_risk_logits.shape[0])]
                    y_miss = [1.0 if _tok_recall(b) < 0.90 else 0.0 for b in bins]
                    y_miss_t = torch.tensor(y_miss, device=device, dtype=torch.float32)
            l_risk = F.binary_cross_entropy_with_logits(
                out.risk_logits,
                torch.tensor([y_safe, y_esc], device=device, dtype=torch.float32),
            )
            if out.budget_risk_logits is not None:
                l_brisk = F.binary_cross_entropy_with_logits(out.budget_risk_logits, y_miss_t)
        else:
            l_risk = torch.tensor(0.0, device=device)

        # 6. Per-document dynamic threshold Soft-F1 loss (v0.6 Exp T1, decoupled bi-level)
        # - l_tau trains tau_head against detached line_logits (never distorts global rankings)
        # - l_f1_line gently sharpens line_logits around detached tau_doc for crisp precision/recall separation
        l_tau = torch.tensor(0.0, device=device)
        l_f1_line = torch.tensor(0.0, device=device)
        if out.doc_threshold is not None and pos_idx.numel() > 0:
            y_f1 = (g_t >= 0.55).float() if g_t is not None else (y > 0.5).float()
            if y_f1.sum().item() > 0:
                pred_tau = torch.sigmoid(2.5 * (logits.detach() - out.doc_threshold))
                tp_tau = (pred_tau * y_f1).sum()
                l_tau = 1.0 - (2.0 * tp_tau) / (pred_tau.sum() + y_f1.sum() + 1e-6)
                if self.f1_line_weight > 0.0:
                    pred_line = torch.sigmoid(2.0 * (logits - out.doc_threshold.detach()))
                    tp_line = (pred_line * y_f1).sum()
                    l_f1_line = 1.0 - (2.0 * tp_line) / (pred_line.sum() + y_f1.sum() + 1e-6)

        total = (
            self.bce_weight * l_bce
            + self.rank_weight * l_rank
            + self.listwise_weight * l_listwise
            + self.smooth_weight * l_smooth
            + self.boundary_weight * l_boundary
            + self.abstain_weight * l_abs
            + self.risk_weight * l_risk
            + self.budget_risk_weight * l_brisk
            + self.tau_weight * l_tau
            + self.f1_line_weight * l_f1_line
        )
        if not return_info:
            return total, {}
        return total, {
            "loss": float(total.item()),
            "bce": float(l_bce.item()),
            "rank": float(l_rank.item()),
            "abstain": float(l_abs.item()),
            "risk": float(l_risk.item()),
            "tau": float(l_tau.item()),
        }
