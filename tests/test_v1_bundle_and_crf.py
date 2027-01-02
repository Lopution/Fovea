"""Behavioral, numerical & parity tests for pure-causal zero-CRF Fovea head, PSBF, GradCache, Expectile Policy & PTQ W8A8/NF4."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaModel

from fovea.bundle import (
    MANIFEST_FILENAME,
    SafeOpenInt8Embedding,
    _hf_dir_has_embed_weight,
    _strip_embed_tokens_from_hf_dir,
    apply_offline_swiglu_smooth,
    is_fovea_bundle_v1,
    pack_hf_model_to_bundle_bnb_nf4,
    pack_hf_model_to_bundle_v1,
    pack_hf_model_to_bundle_w8a8,
    quantize_embed_int8,
    save_v1_heads_safetensors,
)
from fovea.prompt import build_sandwich_windows
from fovea.v1 import (
    FoveaV1Head,
    FoveaV1HeadConfig,
    FoveaV1Loss,
    bounded_xwin_penalty_np,
    bounded_xwin_penalty_torch,
    extract_policy_telemetry,
    extract_universal_layout_feats,
    fit_expectile_policy,
    fit_split_crc_lambda,
    render_pruned_skeleton,
    size_bucket_index,
)


class _ZeroBosTokenizer:
    """Minimal byte-level tokenizer mimicking MiniCPM5-1B (`bos_token_id=0`)."""

    bos_token_id = 0
    eos_token_id = 1
    pad_token_id = 0
    vocab_size = 256

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [max(2, min(255, ord(c))) for c in text]
        return ([0] + ids) if add_special_tokens else ids

    def save_pretrained(self, dst: Path) -> None:
        (dst / "tokenizer_config.json").write_text(json.dumps({"bos_token_id": 0, "eos_token_id": 1}), encoding="utf-8")


def test_zero_crf_removed_and_head_invariants() -> None:
    """Verify CRF is completely deleted, size_embed is zero-init, and query_start/end + O(1) cognitive head work."""
    import fovea.v1 as v1_mod

    assert not hasattr(v1_mod, "LinearChainCRF2State")
    assert not hasattr(v1_mod, "_CRFLogPartitionFn")
    assert size_bucket_index(1) == 0 and size_bucket_index(50) == 4 and size_bucket_index(500) == 7

    torch.manual_seed(7)
    cfg = FoveaV1HeadConfig(hidden_size=32, d_model=16, num_heads=4, num_layers=2, struct_dim=5, dropout=0.0)
    assert cfg.bidir_from_layer == 0  # 100% pure-causal default
    head = FoveaV1Head(cfg).eval()
    assert float(head.size_embed.weight.abs().max().item()) == 0.0

    # Verify query_start:query_end isolates query tokens from template/source tokens!
    hs = torch.randn(30, 32)
    hs_perturbed_template = hs.clone()
    hs_perturbed_template[0:2] += 100.0  # Task: prefix tokens outside [query_start=2, query_end=6)
    hs_perturbed_template[6:10] += 100.0  # Source: tokens outside [query_start=2, query_end=6)
    lf = torch.randn(6, 5)
    end_pos = [12, 15, 18, 21, 24, 27]
    rel = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14], [15, 16, 17]]
    o1 = head.forward_from_sequence(hs, end_pos, rel, doc_start=10, dec_pos=29, layout_feats=lf, query_start=2, query_end=6, doc_n_lines=6)
    o2 = head.forward_from_sequence(
        hs_perturbed_template, end_pos, rel, doc_start=10, dec_pos=29, layout_feats=lf, query_start=2, query_end=6, doc_n_lines=6
    )
    assert float((o1.line_logits - o2.line_logits).abs().max().item()) < 1e-6
    assert o1.cognitive_logits.shape == (3,)


def test_psbf_loss_uncompressible_mask_and_gradcache_exact_parity() -> None:
    """Verify (1) PSBF balances sparse needles & masks uncompressible is_closed=0 docs, and (2) GradCache == joint forward."""
    from scripts.train_v1 import FoveaV1TrainModel, _gradcache_cross_window_step

    torch.manual_seed(11)
    # 1. PSBF masks line loss when is_closed == 0 (global aggregation teaches ONLY cognitive head!)
    cfg = FoveaV1HeadConfig(hidden_size=32, d_model=16, num_heads=4, num_layers=1, struct_dim=5, dropout=0.0)
    head = FoveaV1Head(cfg)
    loss_fn = FoveaV1Loss(focal_gamma=2.0, w_rank=0.0)
    hs = torch.randn(24, 32)
    lf = torch.randn(6, 5)
    end_pos = [5, 8, 11, 14, 17, 20]
    rel = [[i * 3, i * 3 + 1, i * 3 + 2] for i in range(6)]
    out = head.forward_from_sequence(hs, end_pos, rel, doc_start=3, dec_pos=23, layout_feats=lf, query_start=1, query_end=3)
    l_unc, info_unc = loss_fn(out, torch.zeros(6), is_negative=False, is_closed=0.0, conflict_or_override=0.0)
    assert info_unc["psbf"] == 0.0 and info_unc["cog"] > 0.0 and torch.isfinite(l_unc)

    # 2. Exact GradCache parity vs joint 2-window forward!
    lcfg = LlamaConfig(
        vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
    )
    bb1 = LlamaModel(lcfg).to(torch.float32)
    h1 = FoveaV1Head(FoveaV1HeadConfig(hidden_size=32, d_model=16, num_heads=4, num_layers=1, struct_dim=5, dropout=0.0))
    m_joint = FoveaV1TrainModel(bb1, h1, bidir_from_layer=0).eval()

    bb2 = LlamaModel(lcfg).to(torch.float32)
    bb2.load_state_dict(bb1.state_dict())
    h2 = FoveaV1Head(h1.cfg)
    h2.load_state_dict(h1.state_dict())
    m_gc = FoveaV1TrainModel(bb2, h2, bidir_from_layer=0).eval()

    tok = _ZeroBosTokenizer()
    l_pos = ["def bug(): return 1/0", "x = 2", "y = 3"]
    l_neg = ["a = 10", "b = 20", "c = 30"]
    w_p = build_sandwich_windows("find div zero", l_pos, tok, max_tokens=256)[0]
    w_n = build_sandwich_windows("find div zero", l_neg, tok, max_tokens=256)[0]
    lf_p = extract_universal_layout_feats(l_pos)
    lf_n = extract_universal_layout_feats(l_neg)
    y_p = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    y_n = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    # Joint forward+backward
    m_joint.zero_grad()
    op, on = m_joint.forward_windows_batch([w_p, w_n], [lf_p, lf_n], torch.device("cpu"))
    lp, _ = loss_fn(op, torch.from_numpy(y_p), is_negative=False, is_closed=1.0)
    ln, _ = loss_fn(on, torch.from_numpy(y_n), is_negative=True, is_closed=1.0)
    lxw = FoveaV1Loss.cross_window_margin(op.line_logits, torch.from_numpy(y_p), on.line_logits, pos_exists=op.exists_logit, neg_exists=on.exists_logit)
    ((lp + ln + 0.5 * lxw) / 2.0).backward()

    # GradCache single-window forward+backward
    m_gc.zero_grad()
    _gradcache_cross_window_step(
        m_gc, loss_fn,
        (w_p, lf_p, y_p, False, (1.0, None)),
        (w_n, lf_n, y_n, True, (1.0, None)),
        torch.device("cpu"), pad_token_id=0, xwin_weight=0.5, denom_wins=2.0,
    )
    max_gdiff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(m_joint.parameters(), m_gc.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert max_gdiff < 1e-5, f"GradCache gradient diverged from joint forward: {max_gdiff}"

    # 3. Exact 3-window `[pos_a, pos_b, neg_c]` GradCache parity vs joint 3-window forward (with dropout + BM25-drop!)
    bb3 = LlamaModel(lcfg).to(torch.float32)
    h3 = FoveaV1Head(
        FoveaV1HeadConfig(
            hidden_size=32, d_model=16, num_heads=4, num_layers=1, struct_dim=7, dropout=0.1,
            arch_version=2, aux_layers=(1,), struct_bm25_drop_p=0.5,
        )
    )
    m3_joint = FoveaV1TrainModel(bb3, h3, bidir_from_layer=0).train()
    bb4 = LlamaModel(lcfg).to(torch.float32)
    bb4.load_state_dict(bb3.state_dict())
    h4 = FoveaV1Head(h3.cfg)
    h4.load_state_dict(h3.state_dict())
    m3_gc = FoveaV1TrainModel(bb4, h4, bidir_from_layer=0).train()

    l_pos2 = ["z = 99", "def verify_sig(a, b): return a == b", "w = 4"]
    w_p1 = build_sandwich_windows("find div zero or verify_sig", l_pos, tok, max_tokens=256)[0]
    w_p2 = build_sandwich_windows("find div zero or verify_sig", l_pos2, tok, max_tokens=256)[0]
    w_n1 = build_sandwich_windows("find div zero or verify_sig", l_neg, tok, max_tokens=256)[0]
    lf_p1 = extract_universal_layout_feats(l_pos, query="find div zero or verify_sig", include_bm25=True)
    lf_p2 = extract_universal_layout_feats(l_pos2, query="find div zero or verify_sig", include_bm25=True)
    lf_n1 = extract_universal_layout_feats(l_neg, query="find div zero or verify_sig", include_bm25=True)
    y_p1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    y_p2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    y_n1 = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    # Joint 3-window forward+backward (each window single-batched with identical RNG sequence)
    m3_joint.zero_grad()
    torch.manual_seed(777)
    o_p1 = m3_joint.forward_windows_batch([w_p1], [lf_p1], torch.device("cpu"))[0]
    o_p2 = m3_joint.forward_windows_batch([w_p2], [lf_p2], torch.device("cpu"))[0]
    o_n1 = m3_joint.forward_windows_batch([w_n1], [lf_n1], torch.device("cpu"))[0]
    l_p1, _ = loss_fn(o_p1, torch.from_numpy(y_p1), is_negative=False, is_closed=1.0)
    l_p2, _ = loss_fn(o_p2, torch.from_numpy(y_p2), is_negative=False, is_closed=1.0)
    l_n1, _ = loss_fn(o_n1, torch.from_numpy(y_n1), is_negative=True, is_closed=1.0)
    lxw_1 = FoveaV1Loss.cross_window_margin(o_p1.line_logits, torch.from_numpy(y_p1), o_n1.line_logits, pos_exists=o_p1.exists_logit, neg_exists=o_n1.exists_logit, use_bounded_xwin=True)
    lxw_2 = FoveaV1Loss.cross_window_margin(o_p2.line_logits, torch.from_numpy(y_p2), o_n1.line_logits, pos_exists=o_p2.exists_logit, neg_exists=o_n1.exists_logit, use_bounded_xwin=True)
    ((l_p1 + l_p2 + l_n1 + 0.35 * 0.5 * (lxw_1 + lxw_2)) / 3.0).backward()

    # 3-window GradCache forward+backward from identical RNG seed
    m3_gc.zero_grad()
    torch.manual_seed(777)
    _gradcache_cross_window_step(
        m3_gc, loss_fn,
        [(w_p1, lf_p1, y_p1, False, (1.0, None)), (w_p2, lf_p2, y_p2, False, (1.0, None))],
        [(w_n1, lf_n1, y_n1, True, (1.0, None))],
        torch.device("cpu"), pad_token_id=0, xwin_weight=0.35, denom_wins=3.0, use_bounded_xwin=True,
    )
    max_gdiff_3w = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(m3_joint.parameters(), m3_gc.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert max_gdiff_3w < 1e-5, f"3-window GradCache gradient diverged from joint forward: {max_gdiff_3w}"


def test_pessimistic_expectile_policy_and_skeleton_renderer(tmp_path: Path) -> None:
    """Verify tau=0.88 Expectile policy refuses SAFE_FOLD on unclosed/conflict/low-exists docs, plus skeleton guards."""
    rng = np.random.RandomState(0)
    tels, tgts = [], []
    for i in range(120):
        safe = i < 60
        cog = {
            "exists": 0.95 if safe else 0.30,
            "is_closed": 0.95 if safe else 0.20,
            "conflict_or_override": 0.05 if safe else 0.70,
        }
        if safe:
            # Realistic localized evidence: 2 high-logit lines out of 20 (~10% < 250/800 budget)
            lg = rng.normal(-2.5, 0.3, size=20).astype(np.float32)
            lg[[4, 5]] = 3.5
        else:
            lg = rng.normal(-0.5, 0.5, size=20).astype(np.float32)
        tels.append(extract_policy_telemetry(lg, cog, n_lines=20, doc_chars=800, budget_chars=250))
        tgts.append([0.5, -0.4] if safe else [0.2, 1.0])
    pol = fit_expectile_policy(np.stack(tels), np.stack(tgts), tau=0.88, steps=250)
    p_file = tmp_path / "fovea_policy.safetensors"
    pol.save(p_file)
    pol2 = pol.load(p_file)

    # Safe localized closed sample -> SAFE_FOLD; monotonic regret decreases as budget grows
    m_sf, _ = pol2.route(tels[0], {"exists": 0.95, "is_closed": 0.95, "conflict_or_override": 0.05})
    assert m_sf == "SAFE_FOLD"
    lg_loc = np.full(20, -2.5, dtype=np.float32)
    lg_loc[[2, 3, 4]] = 3.5
    reg_sfs = [
        pol2.predict_regret(extract_policy_telemetry(lg_loc, {"exists": 0.95, "is_closed": 0.95, "conflict_or_override": 0.05}, n_lines=20, doc_chars=1000, budget_chars=int(1000 * b)))[1]
        for b in (0.15, 0.25, 0.35, 0.50, 0.65)
    ]
    assert all(reg_sfs[i] >= reg_sfs[i + 1] for i in range(len(reg_sfs) - 1)), f"Non-monotonic reg_sf: {reg_sfs}"
    # Unclosed global aggregation -> MUST route to lossless FOCUS_MAP even if exists=0.98!
    m_unc, _ = pol2.route(tels[0], {"exists": 0.98, "is_closed": 0.20, "conflict_or_override": 0.05})
    assert m_unc == "FOCUS_MAP"
    # High conflict/override -> MUST route to lossless FOCUS_MAP!
    m_cf, _ = pol2.route(tels[0], {"exists": 0.98, "is_closed": 0.95, "conflict_or_override": 0.70})
    assert m_cf == "FOCUS_MAP"

    # Skeleton renderer: 1-line gap bridge + char break-even guard
    lines = ["def f():", "    x = 1", "    y = 2", "a", "b", "    return x + y"]
    # Kept {0, 2, 5}: gap at index 1 is 1 line -> bridged! Gap at 3..4 is "a\nb\n" (4 chars <= placeholder) -> kept!
    sk = render_pruned_skeleton(lines, {0, 2, 5})
    assert "x = 1" in sk and "a\nb" in sk and "…" not in sk
    # Large omitted block -> collapsed cleanly
    big = ["def g():"] + [f"    noisy_line_{i} = 'x' * 40" for i in range(10)] + ["    return 42"]
    sk_big = render_pruned_skeleton(big, {0, 11}, number_lines=True)
    assert "… [lines 2-11]" in sk_big and "1: def g():" in sk_big and "12:     return 42" in sk_big


def test_w8a8_and_nf4_bundle_roundtrip_parity(tmp_path: Path) -> None:
    """Verify pure-causal MiniCPM5-style geometry packs cleanly into BOTH zero-QAT W8A8 & NF4 bundles with tight parity."""
    torch.manual_seed(19)
    lcfg = LlamaConfig(
        vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=512,
    )
    bb = LlamaModel(lcfg).to(torch.float32).eval()
    hcfg = FoveaV1HeadConfig(hidden_size=128, d_model=32, num_heads=4, num_layers=2, struct_dim=5, dropout=0.0, bidir_from_layer=0, layer_tag="L2")
    head = FoveaV1Head(hcfg).eval()
    tok = _ZeroBosTokenizer()
    lines = ["import os", "def b(y):", "    if y > 0:", "        return y * 2", "    return 0", "# end", "z = b(3)"]

    hf_dir = tmp_path / "hf_bundle"
    w8_dir = tmp_path / "w8a8_bundle"
    nf4_dir = tmp_path / "nf4_bundle"
    hf_dir.mkdir()
    bb.save_pretrained(hf_dir, safe_serialization=True)
    tok.save_pretrained(hf_dir)
    save_v1_heads_safetensors(head, hf_dir / "fovea_heads.safetensors")
    (hf_dir / MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "format": "fovea_bundle_v1",
                "model_id": "test-1b",
                "backbone_format": "hf_bf16",
                "heads_file": "fovea_heads.safetensors",
                "bidir_from_layer": 0,
                "head_config": hcfg.to_dict(),
                "calibration": {"exists_temp": 1.0},
            }
        ),
        encoding="utf-8",
    )

    m_w8 = pack_hf_model_to_bundle_w8a8(hf_dir, w8_dir, head=head, model_id="test-1b-w8a8", bidir_from_layer=0)
    assert m_w8["backbone_format"] == "int8_w8a8" and is_fovea_bundle_v1(w8_dir)
    m_nf4 = pack_hf_model_to_bundle_v1(hf_dir, nf4_dir, head=head, model_id="test-1b-nf4", bidir_from_layer=0, fp16_down_layers=[])
    assert m_nf4["backbone_format"] == "nf4_packed" and is_fovea_bundle_v1(nf4_dir)

    import fovea.nf4_engine as eng_mod

    orig_at = eng_mod.AutoTokenizer
    try:
        class _FakeAT:
            @staticmethod
            def from_pretrained(*_a, **_kw):
                return tok

        eng_mod.AutoTokenizer = _FakeAT  # type: ignore[assignment]
        hf_eng = eng_mod.load_fovea_engine(hf_dir, device="cpu", dtype="fp32")
        w8_eng = eng_mod.load_fovea_engine(w8_dir, device="cpu", dtype="fp32")
        nf4_eng = eng_mod.load_fovea_engine(nf4_dir, device="cpu", dtype="fp32")
        r_hf = hf_eng.score_document("find b return", lines)
        r_w8 = w8_eng.score_document("find b return", lines)
        r_nf4 = nf4_eng.score_document("find b return", lines)
    finally:
        eng_mod.AutoTokenizer = orig_at

    w8_diff = float(np.max(np.abs(r_hf.line_logits - r_w8.line_logits)))
    nf4_diff = float(np.max(np.abs(r_hf.line_logits - r_nf4.line_logits)))
    assert w8_diff < 0.02, f"W8A8 drift too high: {w8_diff}"
    assert nf4_diff < 0.15, f"NF4 drift too high: {nf4_diff}"
    assert r_w8.cognitive_probs is not None and set(r_w8.cognitive_probs.keys()) == {"exists", "is_closed", "conflict_or_override"}


def test_split_crc_infeasible_and_stage01_fixes() -> None:
    """Verify legacy Split-CRC fail-loud, cuda:0 device kind, RULER length parity, and trailing empty line."""
    import warnings
    from fovea.device import _device_kind
    from scripts.eval_ruler_stress import _make_haystack_lines

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert fit_split_crc_lambda([np.zeros(10)] * 5, [{1}] * 5, [np.ones(10)] * 5, alpha=0.05) == 0.0
        assert len(caught) >= 1

    assert _device_kind("cuda:0") == "cuda"
    hs = _make_haystack_lines(random.Random(42), 16384)
    est_toks = sum((len(ln) + 1) / 4.0 for ln in hs)
    assert 15500 <= est_toks <= 17200

    class _OffsetTok:
        bos_token_id = 0

        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
            return {"input_ids": [10 + (ord(c) % 100) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

        def encode(self, text: str, add_special_tokens: bool = False):
            return [10 + (ord(c) % 100) for c in text]

    wins = build_sandwich_windows("find x", ["alpha = 1", ""], _OffsetTok(), max_tokens=256)
    assert len(wins) == 1 and wins[0].line_end_pos[1] > wins[0].line_end_pos[0]
    assert wins[0].query_end > wins[0].query_start > 0


def test_redteam_blockers_mb1_mb2_mb3_mb4_regressions(tmp_path: Path) -> None:
    """Verify M-B2 BPE query offset bounds, M-B3/has_line_labels loss+eval, M-B4 server+calibration roundtrip."""
    from data_factory.schema import FoveaSample, save_jsonl
    from fovea.server import resolve_shape_risk_mode
    from fovea.v1 import FoveaV1Output
    from scripts.fit_v1_calibration import calibrate_v1_bundle

    # M-B2: Mock BPE tokenizer that merges trailing space of `"Task: "` with first word `" verify"`
    class _SpaceMergeBpeTok:
        bos_token_id = 0
        eos_token_id = 1
        pad_token_id = 0

        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
            toks, offs = [], []
            i = 0
            n = len(text)
            while i < n:
                if text.startswith("Task:", i):
                    toks.append(10)
                    offs.append((i, i + 5))
                    i += 5
                elif text.startswith(" verify", i):
                    toks.append(11)
                    offs.append((i, i + 7))
                    i += 7
                elif text.startswith("_sig", i):
                    toks.append(12)
                    offs.append((i, i + 4))
                    i += 4
                else:
                    toks.append(max(20, min(250, ord(text[i]))))
                    offs.append((i, i + 1))
                    i += 1
            out = {"input_ids": toks}
            if return_offsets_mapping:
                out["offset_mapping"] = offs
            return out

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return self(text, add_special_tokens=add_special_tokens)["input_ids"]

    bpe = _SpaceMergeBpeTok()
    w = build_sandwich_windows("verify_sig", ["def verify_sig(): pass", "x = 1"], bpe, max_tokens=256)[0]
    q_slice = w.input_ids[w.query_start : w.query_end]
    assert q_slice == [11, 12], f"M-B2 regression: first query token dropped or template leaked: {q_slice}"

    # M-B3 + has_line_labels=False: doc-level conflict=1 without gold_lines MUST keep exists=1 & mask PSBF!
    loss_fn = FoveaV1Loss(focal_gamma=2.0, w_rank=0.0)
    o_hi = FoveaV1Output(line_logits=torch.zeros(4), cognitive_logits=torch.tensor([4.0, 2.0, 3.0]))
    o_lo = FoveaV1Output(line_logits=torch.zeros(4), cognitive_logits=torch.tensor([-4.0, 2.0, 3.0]))
    l_hi, info_hi = loss_fn(o_hi, torch.zeros(4), is_negative=False, is_closed=1.0, conflict_or_override=1.0, has_line_labels=False)
    l_lo, _ = loss_fn(o_lo, torch.zeros(4), is_negative=False, is_closed=1.0, conflict_or_override=1.0, has_line_labels=False)
    assert info_hi["psbf"] == 0.0 and float(l_hi.item()) < float(l_lo.item()), "has_line_labels=False inverted exists target!"

    # M-B4: server.py resolve_shape_risk_mode MUST block safe_fold on conflict_or_override > 0.35 or is_closed < 0.50
    m_cf, _ = resolve_shape_risk_mode(
        abstain_prob=0.05, safe_fold_prob=0.9, max_logit=3.0, budget_chars=1000, text_len=5000,
        is_explicit_file_read=False, intent_hits=2, engine_mode="SAFE_FOLD",
        cognitive_probs={"exists": 0.95, "is_closed": 0.95, "conflict_or_override": 0.65},
    )
    assert m_cf == "uncertain", f"Conflict sample wrongly safe-folded: {m_cf}"
    m_sf, _ = resolve_shape_risk_mode(
        abstain_prob=0.05, safe_fold_prob=0.9, max_logit=3.0, budget_chars=1000, text_len=5000,
        is_explicit_file_read=False, intent_hits=2, engine_mode="SAFE_FOLD",
        cognitive_probs={"exists": 0.95, "is_closed": 0.95, "conflict_or_override": 0.05},
    )
    assert m_sf == "safe_fold"

    # M-B4: End-to-end fit_v1_calibration roundtrip on tiny hf_bf16 bundle
    torch.manual_seed(23)
    lcfg = LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256,
    )
    bb = LlamaModel(lcfg).to(torch.float32).eval()
    hcfg = FoveaV1HeadConfig(hidden_size=64, d_model=16, num_heads=4, num_layers=1, struct_dim=5, dropout=0.0, bidir_from_layer=0, layer_tag="L1")
    hd = FoveaV1Head(hcfg).eval()
    tok = _ZeroBosTokenizer()
    bdir = tmp_path / "cal_bundle"
    bdir.mkdir()
    bb.save_pretrained(bdir, safe_serialization=True)
    tok.save_pretrained(bdir)
    save_v1_heads_safetensors(hd, bdir / "fovea_heads.safetensors")
    (bdir / MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "format": "fovea_bundle_v1",
                "model_id": "test-cal",
                "backbone_format": "hf_bf16",
                "heads_file": "fovea_heads.safetensors",
                "bidir_from_layer": 0,
                "head_config": hcfg.to_dict(),
                "calibration": {"exists_temp": 1.0},
            }
        ),
        encoding="utf-8",
    )
    calib_samples = [
        FoveaSample(sample_id=f"p{i}", domain="code", source="a.py", query="find bug", lines=["a = 1", "return 1/0", "b = 2"], gold_lines=[1], is_negative=False, meta={"cognitive": {"is_closed": 1.0, "conflict_or_override": 0.0}})
        for i in range(6)
    ] + [
        FoveaSample(sample_id=f"n{i}", domain="code", source="b.py", query="find auth", lines=["x = 1", "y = 2", "z = 3"], gold_lines=[], is_negative=True, meta={"cognitive": {"is_closed": 1.0, "conflict_or_override": 0.0}})
        for i in range(6)
    ] + [
        FoveaSample(sample_id=f"u{i}", domain="meeting", source="m.txt", query="summarize all", lines=["m1", "m2", "m3"], gold_lines=[], is_negative=False, meta={"cognitive": {"is_closed": 0.0, "conflict_or_override": 0.0}})
        for i in range(2)
    ]
    cal_path = tmp_path / "val_calib.jsonl"
    save_jsonl(calib_samples, cal_path)

    import fovea.nf4_engine as eng_mod
    orig_at = eng_mod.AutoTokenizer
    try:
        class _FakeAT:
            @staticmethod
            def from_pretrained(*_a, **_kw):
                return tok
        eng_mod.AutoTokenizer = _FakeAT  # type: ignore[assignment]
        rep = calibrate_v1_bundle(bdir, cal_path, device="cpu", dtype="fp32", steps=30)
        assert (bdir / "fovea_policy.safetensors").is_file()
        assert (bdir / "SHA256SUMS").is_file()
        assert rep["val_calib_docs"] == 14 and rep["exists_temp"] >= 1.0
        eng = eng_mod.load_fovea_engine(bdir, device="cpu", dtype="fp32")
        assert eng.safety_policy is not None
        r_doc = eng.score_document("find bug", ["a = 1", "return 1/0", "b = 2"], history="checked config")
        assert r_doc.mode in ("SAFE_FOLD", "FOCUS_MAP", "ABSTAIN")
    finally:
        eng_mod.AutoTokenizer = orig_at


def test_train_v1_manifest_drift_guard(tmp_path: Path) -> None:
    """Verify --check-manifest catches unintended d_model / hparam drift before touching GPU."""
    import argparse
    import pytest
    from scripts.train_v1 import _extract_train_hparams, check_manifest_drift

    def _mk_args(**overrides: Any) -> argparse.Namespace:
        base = dict(
            base_model="openbmb/MiniCPM5-1B",
            arch_version=2,
            aux_layers="8,16",
            struct_dim=7,
            bm25_drop_p=0.25,
            bidir_from_layer=0,
            d_model=256,
            head_layers=2,
            dropout=0.10,
            lora_r=32,
            lora_alpha=64,
            lr_lora=1.5e-4,
            lr_heads=6.0e-4,
            focal_gamma=1.5,
            pos_balance=0.42,
            w_line=3.0,
            w_rank=0.25,
            xwin_weight=0.35,
            label_eps=0.02,
            w_exists=0.50,
            w_exists_neg=0.75,
            w_neg_spike=0.10,
            neg_spike_margin=0.75,
            w_cog=0.25,
            w_unclosed_pos=1.5,
            w_conflict_pos=2.5,
            calib_tau=0.82,
            epochs=2,
            max_tokens=8192,
            grad_accum=16,
            seed=42,
        )
        base.update(overrides)
        return argparse.Namespace(**base)

    # 1. Legacy v2.1 manifest (head_config only, no train_hparams) catches accidental d_model=512
    legacy_dir = tmp_path / "v21_ep2"
    legacy_dir.mkdir()
    (legacy_dir / MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "format": "fovea_bundle_v1",
                "head_config": {
                    "d_model": 256,
                    "num_layers": 2,
                    "dropout": 0.10,
                    "struct_dim": 7,
                    "bidir_from_layer": 0,
                    "arch_version": 2,
                    "aux_layers": [8, 16],
                    "struct_bm25_drop_p": 0.25,
                },
            }
        ),
        encoding="utf-8",
    )
    assert check_manifest_drift(_mk_args(), legacy_dir) == {}
    with pytest.raises(ValueError, match="d_model"):
        check_manifest_drift(_mk_args(d_model=512), legacy_dir)
    assert check_manifest_drift(_mk_args(d_model=512), legacy_dir, allow_diff={"d_model"}) == {"d_model": (256, 512)}

    # 2. Full manifest with train_hparams catches training LR / loss-weight drift too
    full_m = tmp_path / "v22_manifest.json"
    full_m.write_text(
        json.dumps({"head_config": {"d_model": 256}, "train_hparams": _extract_train_hparams(_mk_args())}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="xwin_weight"):
        check_manifest_drift(_mk_args(xwin_weight=0.15, lr_lora=8e-5), full_m, allow_diff={"lr_lora"})
    diffs = check_manifest_drift(_mk_args(xwin_weight=0.15, lr_lora=8e-5), full_m, allow_diff={"lr_lora", "xwin_weight"})
    assert diffs == {"lr_lora": (1.5e-4, 8e-5), "xwin_weight": (0.35, 0.15)}
    with pytest.raises(ValueError, match="multi_win_mode"):
        check_manifest_drift(_mk_args(multi_win_mode="3win"), full_m)


def test_v2_3b_bundle_bnb_nf4_mmap_smooth_and_offload(tmp_path: Path) -> None:
    """Verify true-mmap INT8 embed, sharded embed stripping, lossless SwiGLU smooth, and bnb_nf4 round-trip."""
    from safetensors.torch import save_file as st_save

    # 1. True OS-mmap SafeOpenInt8Embedding
    torch.manual_seed(7)
    raw_emb = torch.randn(64, 32, dtype=torch.float32)
    emb_path = tmp_path / "embed_int8.safetensors"
    st_save(quantize_embed_int8(raw_emb), str(emb_path))
    emb = SafeOpenInt8Embedding(emb_path)
    assert isinstance(emb._weight_i8, np.memmap)
    ids = torch.tensor([[3, 17, 3, 42]], dtype=torch.long)
    out_emb = emb.embed_to_device(ids, device="cpu", dtype=torch.float32)
    assert out_emb.shape == (1, 4, 32)
    assert float((out_emb[0, 0] - out_emb[0, 2]).abs().max()) == 0.0
    assert float((out_emb[0, 1] - raw_emb[17]).abs().max()) < 0.06

    # 2. Sharded HF directory embed_tokens stripping + header-only presence check
    sharded = tmp_path / "sharded_hf"
    sharded.mkdir()
    w_emb = torch.randn(16, 8, dtype=torch.float16)
    w_norm = torch.ones(8, dtype=torch.float16)
    w_q = torch.randn(8, 8, dtype=torch.float16)
    st_save({"embed_tokens.weight": w_emb, "norm.weight": w_norm}, str(sharded / "model-00001-of-00002.safetensors"))
    st_save({"layers.0.self_attn.q_proj.weight": w_q}, str(sharded / "model-00002-of-00002.safetensors"))
    orig_total = (w_emb.numel() + w_norm.numel() + w_q.numel()) * 2
    (sharded / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": orig_total},
                "weight_map": {
                    "embed_tokens.weight": "model-00001-of-00002.safetensors",
                    "norm.weight": "model-00001-of-00002.safetensors",
                    "layers.0.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    assert _hf_dir_has_embed_weight(sharded) is True
    _strip_embed_tokens_from_hf_dir(sharded)
    assert _hf_dir_has_embed_weight(sharded) is False
    idx_after = json.loads((sharded / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert "embed_tokens.weight" not in idx_after["weight_map"]
    assert idx_after["weight_map"]["norm.weight"] == "model-00001-of-00002.safetensors"
    assert idx_after["metadata"]["total_size"] == orig_total - w_emb.numel() * 2

    # 3. Lossless offline SwiGLU smoothing (`W_up /= s`, `W_down *= s`) preserves exact forward output
    lcfg = LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    bb = LlamaModel(lcfg).to(torch.float32).eval()
    probe_ids = torch.randint(0, 256, (1, 24), dtype=torch.long)
    with torch.no_grad():
        y_before = bb(input_ids=probe_ids, use_cache=False).last_hidden_state.clone()
    scales = {0: torch.empty(256).uniform_(0.25, 4.0), 1: torch.empty(256).uniform_(0.25, 4.0)}
    apply_offline_swiglu_smooth(bb, scales)
    with torch.no_grad():
        y_after = bb(input_ids=probe_ids, use_cache=False).last_hidden_state.clone()
    assert float((y_before - y_after).abs().max()) < 1e-5

    # 4. bnb_nf4 pack + zero-spike load + Params4bit CPU offload/wake bit-exact parity (CUDA)
    if torch.cuda.is_available():
        tok = _ZeroBosTokenizer()
        hcfg = FoveaV1HeadConfig(
            hidden_size=128,
            d_model=32,
            num_heads=4,
            num_layers=1,
            struct_dim=7,
            dropout=0.0,
            bidir_from_layer=0,
            layer_tag="L2",
            arch_version=2,
            aux_layers=(1,),
        )
        head = FoveaV1Head(hcfg).eval()
        hf_dir = tmp_path / "hf_src"
        nf4_dir = tmp_path / "bnb_nf4_out"
        hf_dir.mkdir()
        bb.to(torch.float16).save_pretrained(hf_dir, safe_serialization=True)
        tok.save_pretrained(hf_dir)
        man = pack_hf_model_to_bundle_bnb_nf4(
            hf_dir,
            nf4_dir,
            head=head,
            model_id="test-3b-bnb-nf4",
            bidir_from_layer=0,
            fp16_down_layers=[],
            max_native_tokens=16384,
        )
        assert man["backbone_format"] == "bnb_nf4" and is_fovea_bundle_v1(nf4_dir)
        assert not _hf_dir_has_embed_weight(nf4_dir)

        import fovea.nf4_engine as eng_mod

        orig_at = eng_mod.AutoTokenizer
        try:
            class _FakeAT:
                @staticmethod
                def from_pretrained(*_a, **_kw):
                    return tok

            eng_mod.AutoTokenizer = _FakeAT  # type: ignore[assignment]
            eng = eng_mod.load_fovea_engine(nf4_dir, device="cuda:0")
            assert eng._is_bnb_nf4 and eng.max_native_tokens == 16384
            lines = ["import os", "def verify(a, b):", "    return a == b", "# ok"]
            r1 = eng.score_document("find verify bug", lines)
            off_ms = eng.offload_resident_to_cpu()
            assert off_ms >= 0.0 and not eng.resident_on_gpu
            assert torch.cuda.memory_allocated() / (1024 * 1024) < 1.0
            r2 = eng.score_document("find verify bug", lines)
            assert eng.resident_on_gpu
            assert float(np.max(np.abs(r1.line_logits - r2.line_logits))) < 1e-6
        finally:
            eng_mod.AutoTokenizer = orig_at


def test_v2_xwin_relative_stitching_and_server_contract(tmp_path: Path) -> None:
    """Verify 0.75 xwin penalty cap, relative delta_w logit/prob alignment, aux fail-loud, and server contracts."""
    import asyncio
    import pytest
    import fovea.server as srv

    # 1. Bounded xwin cap = 0.75
    assert abs(bounded_xwin_penalty_np(-30.0) - 0.75) < 1e-4
    assert abs(float(bounded_xwin_penalty_torch(torch.tensor(-30.0)).item()) - 0.75) < 1e-4
    assert abs(bounded_xwin_penalty_np(0.0) - 0.375) < 1e-6

    # 2. Multi-window relative delta_w alignment: line_probs == sigmoid(line_logits) even across >=2 windows
    torch.manual_seed(11)
    lcfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    bb = LlamaModel(lcfg).to(torch.float32).eval()
    hcfg = FoveaV1HeadConfig(
        hidden_size=64,
        d_model=16,
        num_heads=4,
        num_layers=1,
        struct_dim=7,
        dropout=0.0,
        bidir_from_layer=0,
        layer_tag="L2",
        arch_version=2,
        aux_layers=(1,),
    )
    head = FoveaV1Head(hcfg).eval()
    tok = _ZeroBosTokenizer()
    bdir = tmp_path / "xwin_bundle"
    bdir.mkdir()
    bb.save_pretrained(bdir, safe_serialization=True)
    tok.save_pretrained(bdir)
    save_v1_heads_safetensors(head, bdir / "fovea_heads.safetensors")
    (bdir / MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "format": "fovea_bundle_v1",
                "model_id": "test-xwin",
                "backbone_format": "hf_bf16",
                "heads_file": "fovea_heads.safetensors",
                "bidir_from_layer": 0,
                "max_native_tokens": 128,
                "head_config": hcfg.to_dict(),
                "calibration": {"exists_temp": 1.0, "exists_bias": 0.0},
            }
        ),
        encoding="utf-8",
    )

    import fovea.nf4_engine as eng_mod

    orig_at = eng_mod.AutoTokenizer
    try:
        class _FakeAT:
            @staticmethod
            def from_pretrained(*_a, **_kw):
                return tok

        eng_mod.AutoTokenizer = _FakeAT  # type: ignore[assignment]
        eng = eng_mod.load_fovea_engine(bdir, device="cpu", dtype="fp32")
        assert eng.max_native_tokens == 128
        many_lines = [f"def fn_{i:02d}(x): return x + {i}" for i in range(28)]
        res = eng.score_document("find fn_20", many_lines)  # inherits max_native_tokens=128 -> >=2 windows
        assert res.windows_scored >= 2 and res.line_probs is not None
        expected_probs = 1.0 / (1.0 + np.exp(-np.clip(res.line_logits.astype(np.float64), -30.0, 30.0)))
        assert float(np.max(np.abs(res.line_probs - expected_probs))) < 1e-5

        # 3. Missing aux_layers fails loudly instead of silently passing truncated list
        eng.heads.cfg.aux_layers = (99,)
        with pytest.raises(RuntimeError, match="Missing aux_layers"):
            eng.score_document("find fn_20", many_lines[:3])
    finally:
        eng_mod.AutoTokenizer = orig_at

    # 4. Server /health quant reporting & /v1/offload truthfulness when engine stays on GPU
    class _StubEng:
        backend_name = "fovea"
        model_id = "stub"
        model_dir = Path("/tmp")
        device = "cuda:0"
        dtype = torch.float16
        exit_layer = "L22"
        available_exits = ["L22"]
        compute_kernel = "bnb_int8_fp16"
        packed_checkpoint = False
        _is_bnb_int8 = True
        _is_bnb_nf4 = False
        _backbone_format = "bnb_int8"
        resident_on_gpu = True
        offload_count = 0
        last_wake_ms = 0.0
        load_time_s = 1.0
        static_vram_mb = 650.0

        def offload_resident_to_cpu(self) -> float:
            return 0.0  # bnb_int8 refuses offload

    prev_eng, prev_lock = srv.state.engine, srv.state.lock
    try:
        srv.state.engine = _StubEng()  # type: ignore[assignment]
        srv.state.lock = asyncio.Lock()
        h_int8 = json.loads(asyncio.run(srv.health(None)).body.decode("utf-8"))  # type: ignore[arg-type]
        assert h_int8["quant"] == "bnb_int8"
        resp = asyncio.run(srv.offload_now(None))  # type: ignore[arg-type]
        body = json.loads(resp.body.decode("utf-8"))
        assert body["offloaded"] is False and body["resident_on_gpu"] is True

        srv.state.engine._is_bnb_int8 = False
        srv.state.engine._is_bnb_nf4 = True
        h_nf4 = json.loads(asyncio.run(srv.health(None)).body.decode("utf-8"))  # type: ignore[arg-type]
        assert h_nf4["quant"] == "bnb_nf4"
    finally:
        srv.state.engine, srv.state.lock = prev_eng, prev_lock


def test_clean_shaper_rewrite_behavioral_regressions(tmp_path: Path) -> None:
    """Behavioral regression suite for the from-scratch shaper/server/hook/engine P0 & P1 fixes."""
    import asyncio
    import importlib.util
    import os
    from concurrent.futures import ThreadPoolExecutor
    from typing import Any
    from starlette.testclient import TestClient
    import fovea.server as srv
    from fovea.backends import CompiledResult
    from fovea.shaper import collapse_short_seen, outline_source, shape_test_run, shape_window_calibrated

    # 1. Calibrated window ranking: long high-logit line beats short low-logit line (no tanh/len^0.05 inversion)
    lines_rank = [f"noise_line_{i:03d} " + ("x" * 60) for i in range(80)]
    lines_rank[30] = "short_low_val = 1"
    lines_rank[50] = "critical_long_gold_line = " + ("y" * 220)
    probs_rank = np.full(80, 0.05, dtype=np.float64)
    logits_rank = np.full(80, -3.0, dtype=np.float32)
    probs_rank[30], logits_rank[30] = 0.88, 2.0
    probs_rank[50], logits_rank[50] = 0.98, 4.0
    out_r = shape_window_calibrated(lines_rank, probs_rank, budget_chars=800, calibrated=True, rank_scores=logits_rank)
    assert "critical_long_gold_line" in out_r.shaped_text

    # 2. Uniform detector NEVER suppresses high-probability neural anomalies (e.g. status=500 in HTTP logs)
    u_lines = [f"2027-01-02T00:00:{i % 60:02d}Z GET /api/v1/items/{i} status=200 latency={10 + (i % 5)}ms" for i in range(90)]
    u_lines[45] = "2027-01-02T00:00:45Z GET /api/v1/items/45 status=500 latency=12ms"
    u_probs = np.full(90, 0.02, dtype=np.float64)
    u_probs[45] = 0.95
    out_u = shape_window_calibrated(u_lines, u_probs, budget_chars=1200, calibrated=True)
    assert "status=500" in out_u.shaped_text

    # 3. Under-budget output with seen_lines collapses seen run without dropping any non-seen lines
    s_lines = [f"line_{i:02d}_payload_content_padding_text" for i in range(20)]
    s_lines[10] = "{"
    out_s = shape_window_calibrated(s_lines, np.full(20, 0.1), budget_chars=5000, seen_lines=set(range(2, 8)))
    assert "↺ [2-7]" in out_s.shaped_text and "line_15_payload_content_padding_text" in out_s.shaped_text and "{" in out_s.shaped_text

    # 4. shape_test_run preserves AssertionError even when line mentions PASSED
    t_lines = [f"tests/test_ok_{i}.py::test_fn PASSED" for i in range(70)]
    t_lines[30] = "AssertionError: Expected PASSED, got FAILED"
    t_lines.append("1 failed, 69 passed in 1.2s")
    out_t = shape_test_run(t_lines)
    assert out_t is not None and "AssertionError: Expected PASSED, got FAILED" in out_t.shaped_text

    # 5. outline_source separates current query_names from 220 polluted historical conversation_names
    src_lines = ["class App:"]
    for i in range(15):
        src_lines.append(f"    def handler_{i}(self, x: int) -> int:")
        for j in range(16):
            src_lines.append(f"        step_{j} = x + {i * 100 + j}")
        src_lines.append("        return step_15")
    src_probs = np.full(len(src_lines), 0.05, dtype=np.float64)
    # Neural peak inside handler_11
    h11_idx = next(idx for idx, ln in enumerate(src_lines) if "def handler_11" in ln)
    src_probs[h11_idx + 2 : h11_idx + 8] = 0.96
    polluted = {f"handler_{i}" for i in range(15)} | {f"stale_sym_{k}" for k in range(210)}
    out_o = outline_source(src_lines, src_probs, conversation_names=polluted, query_names={"handler_11"})
    assert out_o is not None and "step_15" in out_o.shaped_text
    assert f"step_5 = x + {11 * 100 + 5}" in out_o.shaped_text
    assert f"step_5 = x + {0 * 100 + 5}" not in out_o.shaped_text  # polluted history did NOT open handler_0!

    # 6. collapse_short_seen collapses paying heredoc echo (>=100 chars) at 0 ms GPU
    hd_lines = [
        "alpha_payload_line_001_with_sufficient_padding_bytes",
        "beta_payload_line_002_with_sufficient_padding_bytes",
        "gamma_payload_line_003_with_sufficient_padding_bytes",
        "delta_payload_line_004_with_sufficient_padding_bytes",
        "DONE",
    ]
    heredoc_cmd = "cat <<'EOF'\n" + "\n".join(hd_lines[:-1]) + "\nEOF"
    hd_out = collapse_short_seen(hd_lines, wrote_text=heredoc_cmd)
    assert "seen" in hd_out.steps and "↺ [1-4]" in hd_out.shaped_text and "DONE" in hd_out.shaped_text

    # 7. Real Starlette HTTP /v1/shape contract: short_seen skips engine; source_whole skips dump compaction; cognitive v1 sets is_calibrated
    class _CountingScorer:
        backend_name = "fovea"
        model_dir = Path("/tmp")
        device = "cpu"
        dtype = "float32"
        compute_kernel = "stub"
        packed_checkpoint = False
        available_exits = ["DEEP"]
        resident_on_gpu = False
        supports_offload = False
        static_vram_mb = 0.0
        load_time_s = 0.0
        offload_count = 0
        last_wake_ms = 0.0
        calls = 0

        def ensure_resident_on_gpu(self) -> float:
            return 0.0

        def offload_resident_to_cpu(self) -> float:
            return 0.0

        def score_document(self, query: str, lines: list[str], **kwargs: Any) -> CompiledResult:
            self.calls += 1
            n = len(lines)
            logits = np.full(n, -3.0, dtype=np.float32)
            logits[min(20, n - 1)] = 4.0
            probs = 1.0 / (1.0 + np.exp(-logits))
            return CompiledResult(
                mode="SAFE_FOLD",
                line_logits=logits,
                line_probs=probs,
                abstain_prob=0.04,
                safe_fold_prob=0.92,
                escalate_deep_prob=0.02,
                exit_layer="DEEP",
                cognitive_probs={"exists": 0.96, "is_closed": 0.95, "conflict_or_override": 0.03},
            )

    prev_eng, prev_lock = srv.state.engine, srv.state.lock
    scorer = _CountingScorer()
    try:
        srv.state.engine = scorer  # type: ignore[assignment]
        srv.state.lock = asyncio.Lock()
        client = TestClient(srv.app)
        # short_seen uses 0 scorer calls
        r_ss = client.post(
            "/v1/shape",
            json={
                "text": "\n".join(hd_lines),
                "shape_kind": "short_seen",
                "wrote_text": heredoc_cmd,
            },
        )
        assert r_ss.status_code == 200 and scorer.calls == 0 and r_ss.json()["steps"] == ["seen"]

        # Normal shape routes via SAFE_FOLD cognitive tier cleanly
        big_txt = "\n".join(f"log_entry_{i:03d}: worker processed batch payload padding padding" for i in range(120))
        r_sh = client.post("/v1/shape", json={"text": big_txt, "intent": "find log_entry_020", "budget_chars": 1500})
        assert r_sh.status_code == 200 and scorer.calls == 1
        assert "safe_fold" in r_sh.json()["mode"] and "log_entry_020" in r_sh.json()["shaped_text"]
    finally:
        srv.state.engine, srv.state.lock = prev_eng, prev_lock

    # 8. Hook ShapeState concurrent flock safety + parallel stepIdx does NOT wipe state
    hook_path = Path(__file__).resolve().parent.parent / "adapters" / "antigravity" / "fovea-shaper.py"
    spec = importlib.util.spec_from_file_location("fovea_shaper_hook", hook_path)
    assert spec is not None and spec.loader is not None
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    cid = f"pytest-concurrent-{os.getpid()}"
    try:
        def _worker(idx: int) -> None:
            with hook._locked_store(cid) as st:
                hook._sync_meta_in_place(st, cache_read_tokens=50_000, last_edit_step=0)
                hook._record_state_in_place(st, [f"line_{idx}_a_payload", f"line_{idx}_b_payload"], [1, 2], 1, conv_names=[f"sym_{idx:03d}"])

        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(_worker, range(12)))
        with hook._locked_store(cid) as st:
            assert len(st["names"]) == 12, f"Lost concurrent writes under flock: {len(st['names'])}"
            # Compaction (>40% cache_read drop) resets cleanly
            hook._sync_meta_in_place(st, cache_read_tokens=10_000, last_edit_step=0)
            assert st["names"] == [] and st["pairs"] == []
    finally:
        for suf in (".json", ".lock"):
            sf = hook._seen_file(cid).with_suffix(suf)
            if sf.exists():
                sf.unlink()


def test_clean_room_audit_p0_p1_regressions(tmp_path: Path) -> None:
    """Prove every P0/P1 caught by the clean-room adversarial audit is permanently fixed."""
    import asyncio
    import gzip
    import importlib.util
    import re
    from typing import Any
    from starlette.testclient import TestClient
    import fovea.server as srv
    from fovea.backends import CompiledResult
    from fovea.shaper import (
        MARKER_RE,
        collapse_carriage_returns,
        compact_data_dump,
        fold_markdown_doc,
        outline_source,
        shape_test_run,
        shape_window_calibrated,
    )
    from fovea.shaper.lines import collect_hidden_and_collapsed

    # P0-3: collapse_carriage_returns strictly preserves 1:1 line count while retaining errors
    cr_in = "ERROR: retry 1 failed\rOK: retry 2 succeeded\nline2\nline3"
    cr_out, _ = collapse_carriage_returns(cr_in)
    assert len(cr_out.split("\n")) == 3 and "ERROR: retry 1 failed" in cr_out.split("\n")[0] and "OK: retry 2 succeeded" in cr_out.split("\n")[0]

    # P0-8: shape_test_run keeps camelCase *Error / Timeout / assert even with ✓ / Warning, and doesn't end fail section on "tests 2 cases"
    t_lines = [f"PASSED test_ok_{i}" for i in range(120)]
    t_lines[20] = "  ✓ test_x: TypeError: cannot read property 'foo' of undefined"
    t_lines[45] = "Warning: Timeout exceeded connecting to db"
    t_lines[80] = "=== FAILURES ==="
    t_lines[81] = "tests 2 cases here"
    t_lines[82] = "critical_traceback_context_line"
    t_lines[90] = "=== short test summary info ==="
    t_lines.append("1 failed, 119 passed in 1.0s")
    tr = shape_test_run(t_lines)
    assert tr is not None
    assert "TypeError" in tr.shaped_text and "Timeout exceeded" in tr.shaped_text and "critical_traceback_context_line" in tr.shaped_text
    assert tr.raw_view_lines and tr.line_spans

    # P1-9: MARKER_RE must NOT match JS/TS `...props,` or `[display only] = 1`
    assert MARKER_RE.match("  ...props,") is None
    assert MARKER_RE.match("[display only] = 1") is None
    assert MARKER_RE.match("… [10-20]") is not None and MARKER_RE.match("↺ [5-9]") is not None

    # P1-11: uniform preserves local anomalies (<0.40 when calibrated, and high-score when uncalibrated)
    u_lines = [f"2026-01-01 req id={i} status=200 latency=12ms ok" for i in range(80)]
    u_lines[40] = "2026-01-01 req id=40 status=500 latency=12ms ok"
    p_cal = np.full(80, 0.02, dtype=np.float64); p_cal[40] = 0.35
    assert "status=500" in shape_window_calibrated(u_lines, p_cal, budget_chars=1200, calibrated=True).shaped_text
    p_uncal = np.full(80, 0.02, dtype=np.float64); p_uncal[40] = 0.95
    assert "status=500" in shape_window_calibrated(u_lines, p_uncal, budget_chars=1200, calibrated=False).shaped_text

    # P1-12: fold_markdown_doc returns None when neural probs exist but are all < 0.15 (never falls back to conv names)
    md = ["# Doc"] + [ln for i in range(10) for ln in ([f"## Section{i}"] + [f"Body paragraph {i}.{j} padding text." for j in range(10)])]
    assert fold_markdown_doc(md, np.full(len(md), 0.12), conversation_names={"Section7"}) is None

    # P1-13: _keep_headings pulls `# Heading` ONLY when is_markdown=True (never `# Python comment` when is_markdown=False)
    py_out = ["# Secret Python Comment"] + [f"def fn_{i}({', '.join(f'arg_{k}' for k in range(1 + (i % 6)))}): return 'payload_{i:04d}'" for i in range(80)]
    p_py = np.full(len(py_out), 0.02, dtype=np.float64); p_py[0] = 0.001; p_py[45] = 0.95
    w_py = shape_window_calibrated(py_out, p_py, budget_chars=300, is_read=False, is_markdown=False, head=0, tail=0)
    assert "# Secret Python Comment" not in w_py.shaped_text
    w_md = shape_window_calibrated(py_out, p_py, budget_chars=300, is_read=False, is_markdown=True, head=0, tail=0)
    assert "# Secret Python Comment" in w_md.shaped_text

    # P1-16: collect_hidden_and_collapsed keeps collecting hid even after 500 short col lines; dumps distinguishes missing vs null & escapes `|`
    many = [f"short_line_{i:04d}" for i in range(520)] + [f"very_long_hidden_line_payload_{i:04d}_abcdef" for i in range(10)]
    hid, col = collect_hidden_and_collapsed(many, [False] * len(many), [False] * len(many))
    assert len(col) == 500 and len(hid) == 10
    j_txt = json.dumps([{"a": "x|y", "b": None}, {"a": "z"}] * 25, indent=2)
    d_out = compact_data_dump(j_txt)
    assert d_out is not None and "x\\|y | null" in d_out.shaped_text and "z | <absent>" in d_out.shaped_text
    # Round-3 P0-3: JSON key \r\n escaped & literal "-" never collides with missing key
    jk = json.dumps({"k\r\n1": 1, "items": [{"a": "-", "b": 0}, {"b": 0}] * 30}, indent=2)
    dk = compact_data_dump(jk)
    assert dk is not None and "\r" not in dk.shaped_text and "- | 0" in dk.shaped_text and "<absent> | 0" in dk.shaped_text

    # P0-1, P0-2, P0-4, P0-5, P1-15: Server wire contracts (/v1/rank, test_run fallthrough, dump fallthrough, NaN, validation, gzip)
    class _EdgeScorer:
        backend_name = "fovea"
        model_dir = Path("/tmp")
        device = "cpu"
        dtype = "float32"
        compute_kernel = "stub"
        packed_checkpoint = False
        available_exits = ["DEEP"]
        resident_on_gpu = False
        supports_offload = False
        static_vram_mb = 0.0
        load_time_s = 0.0
        offload_count = 0
        last_wake_ms = 0.0
        emit_nan = False

        def ensure_resident_on_gpu(self) -> float: return 0.0
        def offload_resident_to_cpu(self) -> float: return 0.0

        def score_document(self, query: str, lines: list[str], **kwargs: Any) -> CompiledResult:
            n = len(lines)
            lg = np.full(n, -2.0, dtype=np.float32)
            if self.emit_nan and n > 0:
                lg[0] = np.nan
            elif n > 5:
                lg[5] = 4.5
            pr = np.where(np.isfinite(lg), 1.0 / (1.0 + np.exp(-np.clip(lg, -30.0, 30.0))), np.nan)
            return CompiledResult(
                mode="SAFE_FOLD", line_logits=lg, line_probs=pr,
                abstain_prob=0.05, safe_fold_prob=0.90, escalate_deep_prob=0.02,
                input_tokens=42, exit_layer="DEEP",
                cognitive_probs={"exists": 0.95, "is_closed": 0.95, "conflict_or_override": 0.02},
            )

    prev_eng, prev_lock, prev_spill = srv.state.engine, srv.state.lock, srv.state.spill_dir
    sc = _EdgeScorer()
    try:
        srv.state.engine = sc  # type: ignore[assignment]
        srv.state.lock = asyncio.Lock()
        srv.state.spill_dir = tmp_path / "spills"
        client = TestClient(srv.app)

        # P0-1: GET /v1/rank -> 204; POST /v1/rank -> {"answers": ..., "usage": {"input_tokens": ...}}
        assert client.get("/v1/rank").status_code == 204
        r_rank = client.post("/v1/rank", json={"items": ["a.py", "b.py"], "questions": {"files": {"probe": None}}})
        assert r_rank.status_code == 200
        rj = r_rank.json()
        assert "answers" in rj and len(rj["answers"]["files"]["scores"]) == 2 and rj["usage"]["input_tokens"] == 42

        # P0-2: test_run fallthrough (>7800 chars) has NO double line-number prefixes & preserves [cut: spill]
        big_t = [f"PASSED test_a_{i}" for i in range(60)] + [f"ERROR detail line {i} " + ("z" * 160) for i in range(60)]
        r_tf = client.post("/v1/shape", json={"text": "\n".join(big_t), "shape_kind": "test_run", "number_lines": True, "budget_chars": 2000, "save_spill": True})
        assert r_tf.status_code == 200
        tfj = r_tf.json()
        assert tfj["total_lines"] == 120 and "[cut:" in tfj["shaped_text"]
        assert not any(re.match(r"^\d+\|\d+\|", ln) for ln in tfj["shaped_text"].split("\n"))

        # P0-4: dump fallthrough ignores raw seen_lines on compacted rows and preserves total_lines
        big_json = json.dumps([{"id": i, "payload": f"row_val_{i}_" + ("k" * 80)} for i in range(80)], indent=2)
        r_df = client.post("/v1/shape", json={"text": big_json, "budget_chars": 1200, "seen_lines": list(range(1, 20)), "save_spill": True})
        assert r_df.status_code == 200
        dfj = r_df.json()
        assert dfj["total_lines"] == len(big_json.split("\n")) and "↺ [" not in dfj["shaped_text"] and dfj["kept_line_numbers"] == []

        # P0-5 & P1-15: NaN logits never crash JSONResponse; invalid budget_chars/max_hops return 400
        sc.emit_nan = True
        r_nan = client.post("/v1/shape", json={"text": "\n".join(f"line_{i}_payload_padding" for i in range(80)), "budget_chars": 900})
        assert r_nan.status_code == 200
        sc.emit_nan = False
        assert client.post("/v1/shape", json={"text": "hello", "budget_chars": "abc"}).status_code == 400
        assert client.post("/v1/shape", json={"text": "hello", "max_hops": "nope"}).status_code == 400
        # Oversized gzip bomb rejected cleanly with 400
        bomb = gzip.compress(b'{"text":"' + (b"a" * (srv.MAX_BODY_BYTES + 1024)) + b'"}', compresslevel=1)
        assert client.post("/v1/shape", content=bomb, headers={"Content-Encoding": "gzip", "Content-Type": "application/json"}).status_code == 400
    finally:
        srv.state.engine, srv.state.lock, srv.state.spill_dir = prev_eng, prev_lock, prev_spill

    # P0-7, P1-10, P1-16: Hook shell parsing, prose-free query_names, and _BLOCK_META_RE backreference
    hook_path = Path(__file__).resolve().parent.parent / "adapters" / "antigravity" / "fovea-shaper.py"
    spec = importlib.util.spec_from_file_location("fovea_shaper_hook_audit", hook_path)
    assert spec is not None and spec.loader is not None
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    assert not hook._is_search_cmd('find . -name "*.py" | xargs pytest')
    assert not hook._is_search_cmd("rg foo src/ | python3 analyze.py")
    assert hook._is_search_cmd('rg "<<" src/')
    assert hook._is_search_cmd("rg pattern src/ || true")
    assert hook._is_test_cmd('echo "foo\\\\" && pytest tests/')
    assert hook._extract_code_query_names("load and save this data please") == []
    assert "parse_token" in hook._extract_code_query_names("inspect `parse_token` and AuthService")
    assert "REAL USER QUERY" in hook._clean_text("<ADDITIONAL_METADATA>unclosed REAL USER QUERY <SYSTEM_MESSAGE>sys</SYSTEM_MESSAGE>", 200)
    ok_f, path_f = hook._extract_whole_shell_file('cat "my file.py" # comment', "/tmp")
    assert ok_f and path_f == Path("/tmp/my file.py")
    assert hook._extract_whole_shell_file("bat -r 1:50 foo.py", "/tmp") == (False, None)
    assert hook._extract_whole_shell_file("bat -r1:50 foo.py", "/tmp") == (False, None)
    assert hook._extract_whole_shell_file("echo hdr && cat foo.py", "/tmp") == (False, None)
    assert hook._extract_whole_shell_file("cat -n foo.py", "/tmp") == (False, None)
    assert hook._extract_whole_shell_file("nl -ba foo.py", "/tmp") == (False, None)
    assert not hook._is_search_cmd("find . -name '*.py' -exec pytest {} +")
    assert hook._extract_code_query_names("config (stale?)") == []
    assert hook._is_narrow_shell_slice("cat /root/.local/share/fovea/spills/fovea-abc.log | tail -n +50 | head -n 40")

    # Round-2 P0/P1 regressions: test_run fallthrough never invokes uniform; NaN in fold_markdown_doc returns None;
    # JS const arrow fn recognized; server rejects bad types/non-dict MCP params; MCP fovea_search blocks symlink escape; cli plain diff -u
    from fovea.cli import _parse_unified_diff_hunks
    tr_many = [f"E   AssertionError: fail_{i} " + ("x" * 160) for i in range(60)]
    w_tr = shape_window_calibrated(tr_many, np.full(60, 0.55), budget_chars=3000, prior_steps=("tests",), calibrated=False)
    assert "[uniform:" not in w_tr.shaped_text
    assert fold_markdown_doc(md, np.full(len(md), np.nan), conversation_names={"Section7"}) is None
    js_lines = []
    for i in range(25):
        js_lines.append(f"const handleRequest_{i} = async (req, res) => {{")
        for j in range(8):
            js_lines.append(f"  const v_{j} = req.body[{j}] + {i};")
        js_lines.append("};")
    js_out = outline_source(js_lines, np.full(len(js_lines), 0.02), query_names={"handleRequest_12"})
    assert js_out is not None and "req.body[4] + 12" in js_out.shaped_text
    plain_diff = "--- a/foo.py\n+++ b/foo.py\n@@ -1,2 +1,2 @@\n-old\n+new\n"
    dh, _ = _parse_unified_diff_hunks(plain_diff)
    assert len(dh) == 1 and dh[0]["file"] == "foo.py"
    sp_diff = "diff --git a/foo b/bar.py b/foo b/bar.py\n@@ -1,1 +1,1 @@\n-a\n+b\n"
    dh2, _ = _parse_unified_diff_hunks(sp_diff)
    assert len(dh2) == 1 and dh2[0]["file"] == "foo b/bar.py"

    # Server bad types, explicit query_names=[], non-dict MCP params, and MCP symlink boundary
    try:
        srv.state.engine = sc  # type: ignore[assignment]
        srv.state.lock = asyncio.Lock()
        client2 = TestClient(srv.app)
        assert client2.post("/v1/shape", json={"text": "hi", "seen_lines": 123}).status_code == 400
        assert client2.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": ["x"]}).status_code == 400
        # Symlink outside root must NOT be read by fovea_search
        outside = tmp_path / "secret.txt"
        outside.write_text("TOP_SECRET_LEAK_TOKEN_999\n", encoding="utf-8")
        repo_r = tmp_path / "repo"
        repo_r.mkdir()
        (repo_r / "ok.py").write_text("def hello(): return 'ok'\n", encoding="utf-8")
        (repo_r / "link.txt").symlink_to(outside)
        r_mcp_s = client2.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "fovea_search", "arguments": {"root": str(repo_r), "query": "secret"}}})
        assert r_mcp_s.status_code == 200 and "TOP_SECRET_LEAK_TOKEN_999" not in r_mcp_s.text
        # Round-3 P1-6: strict payload type validation
        assert client2.post("/v1/shape", json={"text": 12345}).status_code == 400
        assert client2.post("/v1/shape", json={"text": "hi", "is_read": "false"}).status_code == 400
        assert client2.post("/v1/rank", json={"items": ["a"], "questions": {"q": "p"}, "state": []}).status_code == 400
    finally:
        srv.state.engine, srv.state.lock = prev_eng, prev_lock

    # Round-3 P0-1, P0-2, P0-4, P1-2, P1-3, P1-5 regressions
    tw = [f"test_{i} PASSED" for i in range(50)]
    tw[15] = "Expected: 'PASSED' Warning"
    tw[30] = "  at handleWarning (src/auth.ts:42:10)"
    tw[20] = "× test auth Warning"
    ow = shape_test_run(tw, first_line=10, number_lines=True)
    assert ow is not None and all(ln in ow.kept_line_numbers for ln in (25, 30, 40))

    py_nan = ["def big_fn():"] + [f"    x_{i} = {i}" for i in range(180)] + ["def other_fn():"] + [f"    y_{i} = {i}" for i in range(40)]
    p_nan = np.zeros(len(py_nan)); p_nan[25] = np.nan; p_nan[140] = 0.90
    o_nan = outline_source(py_nan, p_nan, query_names={"big_fn"}, keep_share=0.10)
    assert o_nan is not None and 141 in o_nan.kept_line_numbers

    del_diff = "--- a/keep.py\n+++ b/keep.py\n@@ -1,1 +1,1 @@\n-a=1\n+a=2\n--- a/gone.py\n+++ /dev/null\n@@ -1,1 +0,0 @@\n-gone=1\n"
    dd, _ = _parse_unified_diff_hunks(del_diff)
    assert [h["file"] for h in dd] == ["keep.py", "gone.py"]
    crlf_lock = "diff --git a/Cargo.lock b/Cargo.lock\r\n--- a/Cargo.lock\r\n+++ b/Cargo.lock\r\n@@ -1,1 +1,1 @@\r\n-a=1\r\n+a=2\r\n"
    dl, dsk = _parse_unified_diff_hunks(crlf_lock)
    assert dl == [] and dsk == ["Cargo.lock"]

    from fovea.shaper import collapse_short_seen
    all_seen_read = collapse_short_seen([f"read_line_{i}_with_enough_padding_chars_here" for i in range(10)], seen_lines=set(range(1, 11)), is_read=True)
    assert all_seen_read.steps == ("none",)
    assert hook._is_narrow_shell_slice("head -n 100 spill.log | tail -n 50 | nl")
    assert hook._extract_whole_shell_file("bat --diff a.py", "/tmp") == (False, None)
    assert hook._extract_whole_shell_file("cat-file -p HEAD", "/tmp") == (False, None)
    assert not hook._is_search_cmd("find . -name '*.py' -okdir rm {} \\;")


def test_stage2_bidir_lora_norms_and_p17_packing(tmp_path: Path) -> None:
    """Verify layered bidir LoRA rank_pattern, FP32 unfrozen RMSNorms (incl. Liger swap & merge/resume), P1-7 packing, and manifest guard."""
    import argparse
    import copy
    import pytest
    from peft import PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    from scripts.train_v1 import (
        BIDIR_PACK_MAX_LEN,
        FoveaV1TrainModel,
        _can_pack_windows,
        _extract_train_hparams,
        build_lora_config,
        build_optimizer_param_groups,
        check_manifest_drift,
        prepare_bidir_unfrozen_norms,
    )

    def _mk_args(**over: object) -> argparse.Namespace:
        base: dict[str, object] = dict(
            base_model="openbmb/MiniCPM5-1B",
            arch_version=2,
            aux_layers="8,16",
            struct_dim=7,
            bm25_drop_p=0.25,
            bidir_from_layer=19,
            bidir_lora_r=32,
            bidir_lora_alpha=64,
            bidir_lr_mult=1.5,
            bidir_unfreeze_norms=True,
            d_model=256,
            head_layers=2,
            dropout=0.1,
            lora_r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            lr_lora=1e-4,
            lr_heads=5e-4,
            warmup_ratio=0.10,
            weight_decay=1e-2,
            head_weight_decay=0.01,
            multi_win_mode="2win",
            focal_gamma=1.5,
            pos_balance=0.42,
            w_line=3.0,
            w_rank=0.25,
            xwin_weight=0.20,
            label_eps=0.02,
            w_exists=0.5,
            w_exists_neg=1.5,
            w_neg_spike=0.2,
            neg_spike_margin=1.5,
            w_cog=0.3,
            w_unclosed_pos=2.5,
            w_conflict_pos=4.0,
            calib_tau=0.82,
            epochs=2,
            max_tokens=16384,
            grad_accum=16,
            seed=42,
        )
        base.update(over)
        return argparse.Namespace(**base)

    # 1. Fail loudly on invalid bidir arg combos
    with pytest.raises(ValueError, match="require --bidir-from-layer > 0"):
        build_lora_config(_mk_args(bidir_from_layer=0, bidir_lora_r=32, bidir_unfreeze_norms=False, bidir_lr_mult=1.0), 24)
    with pytest.raises(ValueError, match="out of range"):
        build_lora_config(_mk_args(bidir_from_layer=25), 24)
    with pytest.raises(ValueError, match="bidir-lora-alpha requires"):
        build_lora_config(_mk_args(bidir_from_layer=19, bidir_lora_r=0, bidir_lora_alpha=64), 24)
    # Uniform pure-causal config still works cleanly (empty dict rank_pattern, NOT None)
    lcfg_causal = build_lora_config(
        _mk_args(bidir_from_layer=0, bidir_lora_r=0, bidir_lora_alpha=0, bidir_lr_mult=1.0, bidir_unfreeze_norms=False),
        24,
    )
    assert lcfg_causal.rank_pattern == {} and lcfg_causal.modules_to_save is None

    # 2. Exact layer split on 24L geometry (bidir_from_layer=19 -> 0-based layers 18..23 get r=32 & unfrozen norms)
    lcfg_24 = build_lora_config(_mk_args(bidir_from_layer=19, bidir_lora_r=32, bidir_lora_alpha=0, bidir_unfreeze_norms=True), 24)
    assert "layers.17.self_attn.q_proj" not in lcfg_24.rank_pattern
    assert lcfg_24.rank_pattern["layers.18.self_attn.q_proj"] == 32
    assert lcfg_24.alpha_pattern["layers.23.mlp.down_proj"] == 64
    assert lcfg_24.modules_to_save is not None and len(lcfg_24.modules_to_save) == 12
    assert "layers.17.input_layernorm" not in lcfg_24.modules_to_save
    assert "layers.18.input_layernorm" in lcfg_24.modules_to_save and "layers.23.post_attention_layernorm" in lcfg_24.modules_to_save

    # 3. End-to-end 6L BF16 + mock LigerRMSNorm swap + FP32 AdamW update + non-autocast eval + resume + merge_and_unload
    class _MockLigerRMSNorm(torch.nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(hidden_size))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert x.dtype == self.weight.dtype, "LigerRMSNorm requires matching input/weight dtype"
            v = x.float().pow(2).mean(-1, keepdim=True)
            return (x.float() * torch.rsqrt(v + self.eps)).to(x.dtype) * self.weight

    torch.manual_seed(11)
    mcfg = LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    )
    mcfg._attn_implementation = "sdpa"
    base_native = LlamaModel(mcfg).to(torch.bfloat16)
    base_reload = copy.deepcopy(base_native)
    base_resume = copy.deepcopy(base_native)
    # Simulate Liger replacing RMSNorm on all layers before PEFT
    for lay in base_native.layers:
        for attr in ("input_layernorm", "post_attention_layernorm"):
            old = getattr(lay, attr)
            rep = _MockLigerRMSNorm(64, eps=float(old.variance_epsilon)).to(torch.bfloat16)
            with torch.no_grad():
                rep.weight.copy_(old.weight)
            setattr(lay, attr, rep)

    args6 = _mk_args(bidir_from_layer=5, bidir_lora_r=32, bidir_lora_alpha=64, bidir_lr_mult=2.0, bidir_unfreeze_norms=True, lr_lora=2e-3)
    lcfg6 = build_lora_config(args6, 6)
    pm = get_peft_model(base_native, lcfg6)
    norm_ps = prepare_bidir_unfrozen_norms(pm, 5, 6, native_rmsnorm_cls=LlamaRMSNorm)
    assert len(norm_ps) == 4 and all(p.dtype == torch.float32 and p.requires_grad for p in norm_ps)
    # Causal layers 0..3 stay r=16; bidir layers 4..5 get r=32
    assert pm.base_model.model.layers[3].self_attn.q_proj.r["default"] == 16
    assert pm.base_model.model.layers[4].self_attn.q_proj.r["default"] == 32

    head6 = FoveaV1Head(FoveaV1HeadConfig(hidden_size=64, d_model=32, num_heads=4, num_layers=1, struct_dim=5, dropout=0.0, bidir_from_layer=5, layer_tag="L6", arch_version=2, aux_layers=(2, 4)))
    tmodel = FoveaV1TrainModel(pm, head6, bidir_from_layer=5)
    groups, bb_ps, hd_ps = build_optimizer_param_groups(tmodel, args6)
    # Verify unfrozen 1D norms got bidir_lr_mult * lr_lora AND weight_decay=0.0
    norm_ids = {id(p) for p in norm_ps}
    norm_group = [g for g in groups if any(id(p) in norm_ids for p in g["params"])]
    assert len(norm_group) == 1
    assert abs(norm_group[0]["lr"] - 4e-3) < 1e-12 and norm_group[0]["weight_decay"] == 0.0
    assert sum(len(g["params"]) for g in groups) == len(bb_ps) + len(hd_ps)

    opt = torch.optim.AdamW(groups)
    ids = torch.randint(0, 256, (1, 16))
    for _ in range(5):
        opt.zero_grad()
        hs = tmodel.backbone(input_ids=ids, use_cache=False).last_hidden_state
        assert hs.dtype == torch.bfloat16
        hs.float().pow(2).mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().sum()) > 0 for p in norm_ps)
        opt.step()
    assert max(float((p.detach() - 1.0).abs().max()) for p in norm_ps) > 0.01

    # Resume state_dict round-trip preserves trained FP32 norms
    sd = get_peft_model_state_dict(pm)
    pm_res = get_peft_model(base_resume, lcfg6)
    norm_ps_res = prepare_bidir_unfrozen_norms(pm_res, 5, 6, native_rmsnorm_cls=LlamaRMSNorm)
    set_peft_model_state_dict(pm_res, sd)
    assert all(p.dtype == torch.float32 for p in norm_ps_res)
    for p_orig, p_res in zip(norm_ps, norm_ps_res):
        assert torch.allclose(p_orig, p_res, atol=0.0)

    # Save -> PeftModel.from_pretrained(BF16 native) -> non-autocast forward -> merge_and_unload uniform BF16
    ad_dir = tmp_path / "lora_adapter"
    pm.save_pretrained(ad_dir)
    pm_rel = PeftModel.from_pretrained(base_reload, ad_dir).eval()
    with torch.no_grad():
        out_rel = pm_rel(input_ids=ids, use_cache=False).last_hidden_state
    assert out_rel.dtype == torch.bfloat16
    merged = pm_rel.merge_and_unload().eval()
    assert isinstance(merged.layers[4].input_layernorm, LlamaRMSNorm)
    assert all(p.dtype == torch.bfloat16 for p in merged.parameters())
    assert torch.equal(merged.layers[4].input_layernorm.weight, norm_ps[0].detach().to(torch.bfloat16))
    assert float((merged.layers[4].input_layernorm.weight.float() - 1.0).abs().max()) > 0.0

    # 4. P1-7 bidir packing rules + equal-length zero-pad_mask preservation
    assert _can_pack_windows(4096, 4096, 1, [4096], max_pack_wins=8, pack_budget=16384, bidir_from_layer=19, ratio_tol=1.35, pad_slack=64)
    assert not _can_pack_windows(2048, 2048, 1, [2060], max_pack_wins=8, pack_budget=16384, bidir_from_layer=19, ratio_tol=1.35, pad_slack=64)
    assert _can_pack_windows(800, 800, 1, [900], max_pack_wins=8, pack_budget=16384, bidir_from_layer=19, ratio_tol=1.35, pad_slack=64)
    assert not _can_pack_windows(800, 800, 1, [1100], max_pack_wins=8, pack_budget=16384, bidir_from_layer=19, ratio_tol=1.35, pad_slack=64)
    assert _can_pack_windows(2048, 2048, 1, [2400], max_pack_wins=8, pack_budget=16384, bidir_from_layer=0, ratio_tol=1.35, pad_slack=64)
    assert BIDIR_PACK_MAX_LEN == 1536

    # Equal-length bidir batch on CUDA/CPU must keep bidir_pad_mask=None (no artificial 64-align padding)
    seen_masks: list[object] = []
    def _cap_mask(_mod: object, args_m: tuple[object, ...], kwargs_m: dict[str, object]) -> None:
        seen_masks.append(kwargs_m.get("attention_mask"))
    h_cap = tmodel.backbone.base_model.model.layers[4].register_forward_pre_hook(_cap_mask, with_kwargs=True)
    try:
        tok = _ZeroBosTokenizer()
        w_eq = build_sandwich_windows("find bug", ["a = 1", "b = 2", "c = 3"], tok)[0]
        lf_eq = extract_universal_layout_feats(["a = 1", "b = 2", "c = 3"])
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tmodel = tmodel.to(dev).eval()
        with torch.no_grad():
            tmodel.forward_windows_batch([w_eq, w_eq], [lf_eq, lf_eq], dev, pad_align=64)
        assert seen_masks and seen_masks[-1] is None, f"Equal-length bidir batch unexpectedly built pad mask: {seen_masks[-1]}"
    finally:
        h_cap.remove()

    # 5. Manifest drift guard covers new bidir/warmup fields
    m_prev = tmp_path / "fovea_manifest.json"
    m_prev.write_text(json.dumps({"head_config": {"bidir_from_layer": 5}, "train_hparams": _extract_train_hparams(args6)}), encoding="utf-8")
    assert check_manifest_drift(args6, m_prev) == {}
    with pytest.raises(ValueError, match="bidir_lora_r"):
        check_manifest_drift(
            _mk_args(bidir_from_layer=5, bidir_lora_r=16, bidir_lora_alpha=64, bidir_lr_mult=2.0, bidir_unfreeze_norms=True, lr_lora=2e-3),
            m_prev,
        )
    diffs = check_manifest_drift(
        _mk_args(bidir_from_layer=5, bidir_lora_r=16, bidir_lora_alpha=64, bidir_lr_mult=2.0, bidir_unfreeze_norms=True, lr_lora=2e-3),
        m_prev,
        allow_diff={"bidir_lora_r"},
    )
    assert diffs == {"bidir_lora_r": (32, 16)}


def test_stage2_preflight_multiwin_bidir_split_version_guard_and_manifest_hparams(tmp_path: Path) -> None:
    """Verify P0-1 multi-window bidir split, P0-2 transformers >=5.6 guard, and P1-2 manifest train_hparams propagation."""
    import pytest

    from fovea.bundle import MANIFEST_FILENAME, _read_src_train_hparams
    from scripts.train_v1 import (
        _assert_bidir_grad_ckpt_transformers_version,
        _should_split_multi_window_doc,
    )

    # P0-1: Unequal-length long multi-window doc under bidir > 0 MUST split via GradCache/bsz=1 even when within eff_doc_budget
    assert _should_split_multi_window_doc([7800, 7920], eff_doc_budget=16384, bidir_from_layer=19)
    assert _should_split_multi_window_doc([15000, 15400], eff_doc_budget=32768, bidir_from_layer=19)
    assert not _should_split_multi_window_doc([4096, 4096], eff_doc_budget=16384, bidir_from_layer=19)
    assert not _should_split_multi_window_doc([1200, 1400], eff_doc_budget=16384, bidir_from_layer=19)
    assert not _should_split_multi_window_doc([7800, 7920], eff_doc_budget=16384, bidir_from_layer=0)
    assert _should_split_multi_window_doc([8192, 8192], eff_doc_budget=16000, bidir_from_layer=0)
    assert not _should_split_multi_window_doc([8192], eff_doc_budget=8192, bidir_from_layer=19)

    # P0-2: bidir > 0 + grad_ckpt requires transformers >= 5.6
    with pytest.raises(RuntimeError, match="transformers >= 5.6"):
        _assert_bidir_grad_ckpt_transformers_version(19, True, version_str="4.57.1")
    with pytest.raises(RuntimeError, match="transformers >= 5.6"):
        _assert_bidir_grad_ckpt_transformers_version(19, True, version_str="5.5.0")
    _assert_bidir_grad_ckpt_transformers_version(19, True, version_str="5.6.2")
    _assert_bidir_grad_ckpt_transformers_version(19, True, version_str="5.27.1")
    _assert_bidir_grad_ckpt_transformers_version(19, False, version_str="4.57.1")
    _assert_bidir_grad_ckpt_transformers_version(0, True, version_str="4.57.1")

    # P1-2: bundle helper preserves train_hparams from source HF manifest
    src_hf = tmp_path / "hf_export"
    src_hf.mkdir()
    assert _read_src_train_hparams(src_hf) is None
    hp = {"bidir_from_layer": 19, "bidir_lora_r": 48, "lr_lora": 1.2e-4}
    (src_hf / MANIFEST_FILENAME).write_text(json.dumps({"head_config": {}, "train_hparams": hp}), encoding="utf-8")
    assert _read_src_train_hparams(src_hf) == hp






