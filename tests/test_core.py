"""Core unit tests for prompt windowing, heads, loss, runtime save/load, and metrics."""
from __future__ import annotations

import numpy as np
import torch

from fovea.heads import HeadConfig, SpotlightHeads, SpotlightLoss
from fovea.metrics import abstain_auroc, compute_ece, recall_at_frac, roc_auc_score
from fovea.prompt import build_sandwich_windows
from fovea.runtime import load_heads_checkpoint, save_heads_checkpoint


class _DummyTokenizer:
    bos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Deterministic byte-chunk tokenizer (1 token per ~4 chars)
        return [10 + (ord(c) % 200) for c in text[::3]] or [2]


def test_sandwich_windows_exact_coverage_and_overlap() -> None:
    tok = _DummyTokenizer()
    lines = [f"def helper_{i}(x): return x + {i}  # payload text" for i in range(60)]
    wins = build_sandwich_windows("find bug", lines, tok, source="foo.py", max_tokens=220, window_overlap_lines=5)
    assert len(wins) >= 2
    covered = set()
    for w in wins:
        assert w.line_end > w.line_start
        assert len(w.line_end_pos) == w.line_end - w.line_start
        assert len(w.line_rel_toks) == w.line_end - w.line_start
        assert w.doc_start < w.doc_end == w.probe_start < w.dec_pos == len(w.input_ids) - 1
        assert all(w.doc_start <= p < w.doc_end for p in w.line_end_pos)
        covered.update(range(w.line_start, w.line_end))
    assert covered == set(range(len(lines)))


def test_heads_forward_and_loss_both_modes(tmp_path) -> None:
    torch.manual_seed(0)
    for attn_dim in (0, 28):
        cfg = HeadConfig(hidden_size=64, attn_dim=attn_dim, d_model=32, num_heads=4, num_layers=2)
        model = SpotlightHeads(cfg)
        loss_fn = SpotlightLoss()

        h_line = torch.randn(40, 64)
        h_dec = torch.randn(64)
        a_line = torch.randn(40, attn_dim) if attn_dim > 0 else None

        # Positive sample
        out_pos = model(h_line, h_dec, a_line)
        assert out_pos.line_logits.shape == (40,)
        assert out_pos.risk_logits.shape == (2,)
        gold = torch.zeros(40)
        gold[10:14] = 1.0
        loss_p, d_p = loss_fn(out_pos, gold, is_negative=False)
        assert torch.isfinite(loss_p) and d_p["rank"] >= 0.0
        loss_p.backward()

        # Negative sample
        model.zero_grad()
        out_neg = model(h_line, h_dec, a_line)
        loss_n, d_n = loss_fn(out_neg, torch.zeros(40), is_negative=True)
        assert torch.isfinite(loss_n) and d_n["abstain"] >= 0.0
        loss_n.backward()

        # Checkpoint roundtrip
        ckpt = tmp_path / f"ckpt_{attn_dim}"
        save_heads_checkpoint(model, ckpt)
        reloaded = load_heads_checkpoint(ckpt, device="cpu")
        with torch.no_grad():
            o1 = model.eval()(h_line, h_dec, a_line)
            o2 = reloaded(h_line, h_dec, a_line)
            assert torch.allclose(o1.line_logits, o2.line_logits, atol=1e-6)


def test_metrics_exactness() -> None:
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert roc_auc_score(y, s) == 1.0
    assert roc_auc_score(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert recall_at_frac(s, {2, 3}, 0.5) == 1.0
    assert abstain_auroc([False, False, True, True], [0.1, 0.2, 0.9, 0.8]) == 1.0
    assert compute_ece(np.array([0.0, 1.0]), np.array([0.0, 1.0])) == 0.0
