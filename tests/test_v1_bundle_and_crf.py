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
        lg = rng.normal(2.5 if safe else -0.5, 0.5, size=20).astype(np.float32)
        tels.append(extract_policy_telemetry(lg, cog, n_lines=20, doc_chars=800, budget_chars=250))
        tgts.append([0.5, -0.4] if safe else [0.2, 1.0])
    pol = fit_expectile_policy(np.stack(tels), np.stack(tgts), tau=0.88, steps=250)
    p_file = tmp_path / "fovea_policy.safetensors"
    pol.save(p_file)
    pol2 = pol.load(p_file)

    # Safe closed sample -> SAFE_FOLD
    m_sf, _ = pol2.route(tels[0], {"exists": 0.95, "is_closed": 0.95, "conflict_or_override": 0.05})
    assert m_sf == "SAFE_FOLD"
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
        h_int8 = asyncio.run(srv.health())
        assert h_int8["quant"] == "bnb_int8"
        resp = asyncio.run(srv.manual_offload_http())
        body = json.loads(resp.body.decode("utf-8"))
        assert body["offloaded"] is False and body["resident_on_gpu"] is True

        srv.state.engine._is_bnb_int8 = False
        srv.state.engine._is_bnb_nf4 = True
        h_nf4 = asyncio.run(srv.health())
        assert h_nf4["quant"] == "bnb_nf4"
    finally:
        srv.state.engine, srv.state.lock = prev_eng, prev_lock


