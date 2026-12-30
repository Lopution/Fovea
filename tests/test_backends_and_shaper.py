"""Unit tests for cross-platform backends, pure-PyTorch NF4 dequantization, omp_shaper, and CLI."""
from __future__ import annotations

import json
import numpy as np
import torch

from fovea.heads import HeadConfig, SpotlightHeads, SpotlightLoss, cross_window_margin_loss
from fovea.nf4_engine import PackedNF4Linear, resolve_device, resolve_dtype
from fovea.prompt import build_sandwich_windows, expand_long_lines
from fovea.server import _count_intent_hits, resolve_shape_risk_mode
from fovea.omp_shaper import (
    collapse_carriage_returns,
    compact_data_dump,
    fold_markdown_doc,
    outline_source,
    shape_test_run,
    shape_window_calibrated,
)


def test_resolve_device_and_dtype_cpu() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_dtype("cpu", "fp32") == torch.float32
    assert resolve_dtype("cpu", "fp16") == torch.float16
    assert resolve_dtype("cpu", "bf16") == torch.bfloat16
    assert resolve_dtype("cpu", "auto") in (torch.bfloat16, torch.float32)


def test_packed_nf4_linear_pure_pytorch_cpu_exact() -> None:
    """Verify pure-PyTorch double-quant NF4 dequantization on CPU with zero bitsandbytes/triton."""
    out_dim, in_dim = 4, 64
    blocksize = 64
    nested_bs = 4
    qmap = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
    nmap = torch.linspace(-1.0, 1.0, 256, dtype=torch.float32)
    absmax_u8 = torch.tensor([10, 80, 160, 240], dtype=torch.uint8)
    nabs = torch.tensor([0.5], dtype=torch.float32)
    offset = 0.05

    # Pack nibbles: hi = 15 (+1.0), lo = 0 (-1.0) -> byte 0xF0
    w_packed = torch.full((out_dim * in_dim // 2,), 0xF0, dtype=torch.uint8)
    lin = PackedNF4Linear(
        w_packed=w_packed,
        absmax=absmax_u8,
        nested_absmax=nabs,
        nested_quant_map=nmap,
        quant_map=qmap,
        nested_offset=offset,
        blocksize=blocksize,
        nested_blocksize=nested_bs,
        out_features=out_dim,
        in_features=in_dim,
        use_triton_fp16=False,
    )
    w = lin.dequantize(torch.float32)
    assert w.shape == (out_dim, in_dim)
    expected_scales = nmap[absmax_u8.long()] * 0.5 + offset
    for r in range(out_dim):
        assert torch.allclose(w[r, 0::2], expected_scales[r].expand(in_dim // 2), atol=1e-6)
        assert torch.allclose(w[r, 1::2], (-expected_scales[r]).expand(in_dim // 2), atol=1e-6)

    x = torch.ones((2, in_dim), dtype=torch.float32)
    y = lin(x)
    assert y.shape == (2, out_dim)
    # Alternating +s, -s sums to 0 across each row
    assert torch.allclose(y, torch.zeros((2, out_dim)), atol=1e-5)


def test_omp_shaper_outline_docs_tests_dump() -> None:
    # 1. Structural source outlining
    src_lines: list[str] = ["class Worker:"]
    for i in range(12):
        src_lines.append(f"    def task_{i}(self, x: int) -> int:")
        for j in range(18):
            src_lines.append(f"        val_{j} = x + {i * 100 + j}")
        src_lines.append("        return val_17")
    probs = np.full(len(src_lines), 0.05, dtype=np.float32)
    probs[40:50] = 0.95
    out_src = outline_source(src_lines, probs)
    assert out_src is not None
    assert "class Worker:" in out_src.shaped_text
    assert "def task_0" in out_src.shaped_text
    assert "… [lines " in out_src.shaped_text
    assert out_src.folded_spans

    # 2. Markdown heading-preserving fold
    md_lines: list[str] = ["# Spec"]
    for i in range(10):
        md_lines.append(f"## Section {i}")
        for j in range(14):
            md_lines.append(f"Paragraph {i}.{j} describing background architecture details and notes.")
    md_probs = np.full(len(md_lines), 0.05, dtype=np.float32)
    md_probs[50:60] = 0.95
    out_md = fold_markdown_doc(md_lines, md_probs)
    assert out_md is not None
    for i in range(10):
        assert f"## Section {i}" in out_md.shaped_text
    assert "… [lines " in out_md.shaped_text

    # 3. Deterministic test run shaper + \r progress collapse
    cr_raw = "\r".join(f"00:{i:02d} +{i}: running test case {i}" for i in range(40)) + "\n00:40 +40 -1: FAILED test_auth\nAssertionError: expected 200 got 500\n"
    collapsed, saved = collapse_carriage_returns(cr_raw)
    assert saved > 500 and "FAILED test_auth" in collapsed and "AssertionError" in collapsed
    t_lines = [f"PASSED tests/test_mod_{i}.py::test_ok_{i}" for i in range(60)]
    t_lines[35] = "FAILED tests/test_auth.py::test_token - AssertionError: mismatch"
    t_lines.append("1 failed, 59 passed in 2.4s")
    out_test = shape_test_run(t_lines)
    assert out_test is not None
    assert "FAILED tests/test_auth.py" in out_test.shaped_text
    assert "1 failed, 59 passed" in out_test.shaped_text
    assert out_test.kept_lines < len(t_lines)

    # 4. Lossless JSON dump compaction
    pretty = json.dumps({"items": [{"id": i, "status": "ok", "tags": ["a", "b"]} for i in range(30)]}, indent=2)
    comp = compact_data_dump(pretty)
    assert comp is not None and len(comp[0]) < len(pretty) * 0.6

    # 5. Calibrated window shaper + seen dedup
    w_lines = [f"2026-12-29T12:00:{i:02d}Z INFO worker_{i % 5} handled request id={i * 17}" for i in range(120)]
    w_lines[60] = "ERROR: ConnectionRefusedError while dialing primary replica 10.0.4.12:5432"
    w_lines[61] = "  at DatabasePool.connect (src/db/pool.py:142)"
    w_lines[62] = "  caused by: upstream socket reset after 1500ms timeout"
    w_probs = np.full(120, 0.05, dtype=np.float32)
    w_probs[60:63] = 0.98
    out_w = shape_window_calibrated(w_lines, w_probs, budget_chars=1200, seen_lines=set(range(10, 30)), number_lines=True)
    assert "ConnectionRefusedError" in out_w.shaped_text
    assert "↺ [" in out_w.shaped_text


class _DummyTokenizer:
    bos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (i % 97) for i in range(max(1, len(text) // 4))]


def test_expand_long_lines_and_dynamic_query_budget() -> None:
    # Fast path: short lines return (lines, None) without copying
    short = ["alpha", "beta", "gamma"]
    out_s, lmap_s = expand_long_lines(short, max_line_chars=1200)
    assert out_s is short and lmap_s is None

    # Oversized single line (e.g. minified JSON) expands into virtual chunks mapped back to orig index
    long_json = "{" + ",".join(f'"k{i}":"val_{i}"' for i in range(260)) + ',"target_secret":"needle_at_end"}'
    assert len(long_json) > 3000
    expanded, lmap = expand_long_lines(["header", long_json, "footer"], max_line_chars=1200)
    assert lmap is not None
    assert lmap[0] == 0 and lmap[-1] == 2
    assert any("needle_at_end" in chunk for chunk in expanded)
    assert all(idx == 1 for idx in lmap[1:-1])

    # Dynamic query budget preserves >600-char intent while capping safely on small windows
    tok = _DummyTokenizer()
    long_q = "Investigate authentication token refresh failure across " + ("retry_policy_config " * 45)
    wins = build_sandwich_windows(long_q, ["line 1", "line 2", "line 3"], tok, max_tokens=2048)
    assert len(wins) == 1
    assert len(wins[0].input_ids) <= 2048


def test_risk_routing_three_way_no_match_vs_uncertain() -> None:
    # 1. Ambiguous OOD search result with exact keyword hits MUST widen (`uncertain`), never shrink to 1400
    hits = _count_intent_hits("ContextBench benchmark retrieval results for coding agents", "Check ContextBench details")
    assert hits >= 1
    mode_u, bud_u = resolve_shape_risk_mode(
        abstain_prob=0.76,
        safe_fold_prob=0.22,
        max_logit=-1.30,
        budget_chars=3000,
        text_len=30_000,
        is_explicit_file_read=False,
        intent_hits=hits,
    )
    assert mode_u == "uncertain"
    assert bud_u > 3000

    # 2. High-confidence irrelevant output with zero intent hits folds aggressively (`no_match`)
    hits_none = _count_intent_hits("unrelated webpack css bundle build succeeded in 4s", "Locate Postgres deadlock")
    assert hits_none == 0
    mode_nm, bud_nm = resolve_shape_risk_mode(
        abstain_prob=0.91,
        safe_fold_prob=0.10,
        max_logit=-3.40,
        budget_chars=3000,
        text_len=25_000,
        is_explicit_file_read=False,
        intent_hits=hits_none,
    )
    assert mode_nm == "no_match"
    assert bud_nm == 1400

    # 3. Confident localized match keeps standard calibrated budget (`safe_fold`)
    mode_sf, bud_sf = resolve_shape_risk_mode(
        abstain_prob=0.04,
        safe_fold_prob=0.78,
        max_logit=4.20,
        budget_chars=3000,
        text_len=20_000,
        is_explicit_file_read=True,
        intent_hits=2,
        budget_risk_probs=[0.08, 0.04, 0.02, 0.01],
    )
    assert mode_sf == "safe_fold"
    assert bud_sf == 3000

    # 4. v0.3+/v0.4 budget-aware risk head widens automatically when current 10-15% budget risks missing evidence
    mode_br, bud_br = resolve_shape_risk_mode(
        abstain_prob=0.05,
        safe_fold_prob=0.72,
        max_logit=3.10,
        budget_chars=3000,
        text_len=25_000,
        is_explicit_file_read=False,
        intent_hits=2,
        budget_risk_probs=[0.62, 0.41, 0.14, 0.05],  # 10% & 20% risky, 30% safe!
    )
    assert mode_br == "uncertain"
    assert bud_br == 7500  # 30% of 25_000 = 7500 chars!


def test_v03_multi_granularity_pooling_and_budget_risk_backprop() -> None:
    """Verify v0.3 multi-granularity pooling (end+mean+qpool), budget risk head, and cross-window loss."""
    h_dim = 64
    cfg = HeadConfig(
        hidden_size=h_dim, attn_dim=0, d_model=32, num_heads=4, num_layers=1,
        layer_tag="L22", pooling_mode="multi", num_budget_bins=4,
    )
    head = SpotlightHeads(cfg)
    hs = torch.randn((40, h_dim), requires_grad=True)
    line_rel_toks = [[0, 1, 2, 3], [4, 5, 6, 7, 8], [9, 10], [11, 12, 13, 14, 15], [16, 17, 18]]
    doc_start = 5
    line_end_pos = [doc_start + r[-1] for r in line_rel_toks]
    dec_pos = 39

    out = head.forward_from_sequence(hs, line_end_pos, line_rel_toks, doc_start, dec_pos)
    assert out.line_logits.shape == (5,)
    assert out.budget_risk_logits is not None and out.budget_risk_logits.shape == (4,)

    loss_fn = SpotlightLoss(pos_weight_mult=1.0, pos_weight_cap=2.5)
    gmask = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0])
    tok_lens = [len(r) for r in line_rel_toks]
    loss, info = loss_fn(out, gmask, False, train_risk=True, line_tok_lens=tok_lens)
    neg_logits = torch.randn((6,), requires_grad=True)
    xw = cross_window_margin_loss(out.line_logits[[1, 3]], neg_logits)
    (loss + 0.5 * xw).backward()
    assert hs.grad is not None and torch.isfinite(hs.grad).all()
    assert head.qpool_q[1].weight.grad is not None and head.budget_risk_head[1].weight.grad is not None
    assert info["loss"] > 0.0


def test_lossless_batched_training_and_hook_parity() -> None:
    """Verify right-padded causal micro-batching + L16 hook matches B=1 forward AND backward gradients identically."""
    from types import SimpleNamespace
    from transformers import LlamaConfig, LlamaModel
    from scripts.train_lora import FoveaDualExitModel, _PreparedTrainItem, pack_micro_batches

    torch.manual_seed(7)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
    )
    cfg._attn_implementation = "sdpa"
    backbone = LlamaModel(cfg).eval()
    h16 = SpotlightHeads(HeadConfig(hidden_size=64, attn_dim=0, d_model=32, num_heads=4, num_layers=1, dropout=0.0, layer_tag="L16", pooling_mode="multi")).eval()
    h22 = SpotlightHeads(HeadConfig(hidden_size=64, attn_dim=0, d_model=32, num_heads=4, num_layers=1, dropout=0.0, layer_tag="L22", pooling_mode="multi")).eval()
    model = FoveaDualExitModel(backbone, h16, h22, rms_norm_eps=1e-5, l16_index=2)
    device = torch.device("cpu")

    # Three variable-length windows (19, 31, 47 tokens) -> heavy right-padding when batched!
    wins = [
        SimpleNamespace(input_ids=list(range(10, 29)), line_end_pos=[8, 12, 16], line_rel_toks=[[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]], doc_start=5, dec_pos=18),
        SimpleNamespace(input_ids=list(range(30, 61)), line_end_pos=[10, 18, 25, 29], line_rel_toks=[[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11, 12, 13], [14, 15, 16, 17, 18, 19, 20], [21, 22, 23, 24]], doc_start=5, dec_pos=30),
        SimpleNamespace(input_ids=list(range(70, 117)), line_end_pos=[15, 30, 44], line_rel_toks=[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25], [26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39]], doc_start=5, dec_pos=46),
    ]

    # 1. Hook vs output_hidden_states=True exact parity
    ids0 = torch.tensor([wins[0].input_ids], dtype=torch.long)
    with torch.no_grad():
        ref_hs = backbone(input_ids=ids0, use_cache=False, output_hidden_states=True).hidden_states[2]
        hook_hs, _ = model._run_backbone_dual(ids0)
        assert float((ref_hs - hook_hs).abs().max().item()) == 0.0

    # 2. Forward parity: B=1 sequential vs right-padded B=3 single pass
    with torch.no_grad():
        seq_outs = [model.forward_windows_batch([w], device)[0] for w in wins]
        bat_outs = model.forward_windows_batch(wins, device, pad_token_id=0)
        for (s16, s22), (b16, b22) in zip(seq_outs, bat_outs):
            assert float((s16.line_logits - b16.line_logits).abs().max().item()) < 1e-5
            assert float((s22.line_logits - b22.line_logits).abs().max().item()) < 1e-5

    # 3. Backward gradient parity (including non-reentrant gradient checkpointing!)
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.zero_grad()
    for w in wins:
        o16, o22 = model.forward_windows_batch([w], device)[0]
        ((o16.line_logits.sum() + o22.line_logits.sum()) / 3.0).backward()
    grads_seq = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}

    model.zero_grad()
    bat_outs = model.forward_windows_batch(wins, device, pad_token_id=0)
    (sum(o16.line_logits.sum() + o22.line_logits.sum() for o16, o22 in bat_outs) / 3.0).backward()
    grads_bat = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    assert set(grads_seq.keys()) == set(grads_bat.keys())
    max_gdiff = max(float((grads_seq[k] - grads_bat[k]).abs().max().item()) for k in grads_seq)
    assert max_gdiff < 1e-4, f"Gradient mismatch between B=1 and B=3: {max_gdiff}"

    # 4. Pack micro-batches preserves all items with zero drops/duplicates
    prep = [_PreparedTrainItem(i + 1, w, [0], False, None, [1] * len(w.line_end_pos)) for i, w in enumerate(wins)]
    packed = pack_micro_batches(prep, max_batch_tokens=200, max_batch_windows=8)
    assert sorted(it.step_i for mb in packed for it in mb) == [1, 2, 3]


def test_multilayer_qk_probe_loop2_hysteresis_and_v6_miner() -> None:
    """Verify L12+L16+L22 aux fusion, O(L) Q_probe@K^T parity + a_line=None fallback, Loop-2, hysteresis, and v6 utility miner."""
    from types import SimpleNamespace
    from transformers import LlamaConfig, LlamaModel
    from fovea.runtime import decode_hysteresis_spans, forward_llama_with_heads
    from scripts.train_lora import FoveaDualExitModel

    # 1. Hysteresis span decoding bridges 1-2 line holes & drops weak noise
    probs = np.array([0.05, 0.42, 0.85, 0.40, 0.15, 0.78, 0.38, 0.10, 0.45, 0.12], dtype=np.float32)
    kept = decode_hysteresis_spans(probs, t_high=0.60, t_low=0.35, max_gap=2)
    assert kept == [1, 2, 3, 4, 5, 6], f"Unexpected hysteresis spans: {kept}"

    # 2. Multi-layer aux fusion + O(L) Q_probe @ K^T parity between FoveaDualExitModel and forward_llama_with_heads
    torch.manual_seed(11)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
    )
    cfg._attn_implementation = "sdpa"
    backbone = LlamaModel(cfg).eval()
    h16 = SpotlightHeads(
        HeadConfig(
            hidden_size=64, attn_dim=2 * 2 * 2, d_model=32, num_heads=4, num_layers=1, dropout=0.0,
            layer_tag="L16", pooling_mode="multi", num_budget_bins=4,
            aux_layers=[1], attn_layers=[1, 2], attn_branch_dropout=0.50,
        )
    )
    h22 = SpotlightHeads(
        HeadConfig(
            hidden_size=64, attn_dim=2 * 2 * 3, d_model=32, num_heads=4, num_layers=1, dropout=0.0,
            layer_tag="L22", pooling_mode="multi", num_budget_bins=4,
            aux_layers=[1, 2], attn_layers=[1, 2, 4], attn_branch_dropout=0.50,
        )
    )
    # Open residual gates slightly to verify non-zero aux + QK contributions match identically across paths
    with torch.no_grad():
        h16.aux_gates.fill_(0.25)
        h22.aux_gates.fill_(0.25)
        h16.attn_gate.fill_(0.30)
        h22.attn_gate.fill_(0.30)
    h16.eval()
    h22.eval()

    dual = FoveaDualExitModel(backbone, h16, h22, rms_norm_eps=1e-5, l16_index=2).eval()
    win = SimpleNamespace(
        input_ids=list(range(10, 41)),
        line_end_pos=[10, 18, 25, 29],
        line_rel_toks=[[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11, 12, 13], [14, 15, 16, 17, 18, 19, 20], [21, 22, 23, 24]],
        doc_start=5,
        dec_pos=30,
    )
    device = torch.device("cpu")
    with torch.no_grad():
        _, o22_dual = dual.forward_windows_batch([win], device, pad_align=1)[0]
        o22_canon = forward_llama_with_heads(backbone, h22, win, device, 1e-5)
        assert float((o22_dual.line_logits - o22_canon.line_logits).abs().max().item()) < 1e-5

        # Dual-mode pure-hidden fallback (a_line=None) runs cleanly with finite outputs!
        saved_cap = dual._qk_capture
        dual._qk_capture = None
        _, o22_fallback = dual.forward_windows_batch([win], device, pad_align=1)[0]
        dual._qk_capture = saved_cap
        assert torch.isfinite(o22_fallback.line_logits).all()
        assert float((o22_dual.line_logits - o22_fallback.line_logits).abs().max().item()) > 1e-4

        # Loop-2 bit-exactness check: inputs_embeds=h_loop1 produces finite refined hidden states
        ids = torch.tensor([win.input_ids], dtype=torch.long)
        h_l1 = backbone(input_ids=ids, use_cache=False).last_hidden_state
        h_l2 = backbone(inputs_embeds=h_l1, use_cache=False).last_hidden_state
        assert h_l2.shape == h_l1.shape and torch.isfinite(h_l2).all()

    # Backprop verifies gradients flow through aux_gates, aux_projs, and attn_proj cleanly
    dual.train()
    h22.cfg.attn_branch_dropout = 0.0  # deterministic grad check
    o16_t, o22_t = dual.forward_windows_batch([win], device, pad_align=1)[0]
    (o16_t.line_logits.sum() + o22_t.line_logits.sum()).backward()
    assert h22.aux_gates.grad is not None and torch.isfinite(h22.aux_gates.grad).all()
    assert h22.attn_gate.grad is not None and torch.isfinite(h22.attn_gate.grad).all()

    # 3. v6 utility trajectory miner causal-isolation & post-edit filtering unit check
    import sys, types
    if "datasets" not in sys.modules:
        dm = types.ModuleType("datasets")
        dm.load_dataset = None  # type: ignore[attr-defined]
        sys.modules["datasets"] = dm
    from data_factory.build_dataset_v6_utility import mine_utility_samples_from_trajectory

    code_body = "\n".join([f"    cached_entry_{i} = compute_ledger_balance(account_id={i}, currency='USD')" for i in range(18)] + [
        "def calculate_tax(amount, rate):",
        "    return amount * rate + broken_offset_value",
        "    # trailing context for billing ledger verification",
    ] + [f"    archived_entry_{i} = serialize_invoice_record(invoice_id={i * 2}, tax_exempt=False)" for i in range(18)])
    fake_msgs = [
        {"role": "user", "content": "<pr_description>Fix wrong tax calculation in billing module</pr_description>"},
        {"role": "assistant", "content": "Inspecting billing/tax.py", "tool_calls": [{"function": {"name": "bash", "arguments": '{"command": "cat -n billing/tax.py"}'}}]},
        {"role": "tool", "content": f"<returncode>0</returncode>\n<output>\n{code_body}\n</output>"},
        {"role": "assistant", "content": "Now editing billing/tax.py", "tool_calls": [{"function": {"name": "bash", "arguments": '{"command": "git diff"}'}}]},
        {"role": "tool", "content": "<returncode>0</returncode>\n<output>\ndiff --git a/billing/tax.py b/billing/tax.py\n" + "\n".join(["+ok"] * 30) + "\n</output>"},
    ]
    fake_patch = "diff --git a/billing/tax.py b/billing/tax.py\n--- a/billing/tax.py\n+++ b/billing/tax.py\n@@ -19,2 +19,2 @@ def calculate_tax(amount, rate):\n-    return amount * rate + broken_offset_value\n+    return amount * rate\n"
    mined = mine_utility_samples_from_trajectory(
        task_id="org__repo-1", messages=fake_msgs, patch_text=fake_patch, domain_tag="unit", held_grams=set()
    )
    assert len(mined) == 1, f"Expected 1 clean turn (filtering post-edit git diff), got {len(mined)}"
    assert "broken_offset_value" not in mined[0].query  # strict causal isolation!
    assert 19 in mined[0].gold_lines and 18 in mined[0].gold_lines  # Level-4 patch line + enclosing def header!


def test_long_line_window_overlap_cap_and_span_boundary_loss() -> None:
    # 1. Verify long-line window overlap cap prevents 10x+ window explosion
    class _CharTok:
        bos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [2] * max(1, len(text) // 3)

    long_lines = [f"L{i:03d} " + ("x" * 1190) for i in range(60)]
    wins = build_sandwich_windows("find error", long_lines, _CharTok(), max_tokens=2048, window_overlap_lines=16)
    # 60 lines * ~400 tok = ~24K tok -> at 2048 budget (~4 lines/win), capped 20% overlap advances >=3 lines/win -> <= 22 wins (NOT 60!)
    assert len(wins) <= 24, f"Expected bounded window count with 20% overlap cap, got {len(wins)}"
    assert wins[-1].line_end == len(long_lines)

    # 2. Verify 1D Span-Coherence & Boundary-Cliff Contrast Loss rewards flat contiguous blocks & sharp boundaries
    from fovea.heads import SpotlightLoss, SpotlightOutput

    loss_fn = SpotlightLoss(bce_weight=0.0, rank_weight=0.0, abstain_weight=0.0, risk_weight=0.0, budget_risk_weight=0.0, smooth_weight=1.0, boundary_weight=1.0)
    gold = torch.zeros(20)
    gold[5:15] = 1.0

    flat_sharp = torch.full((20,), -2.0, requires_grad=True)
    with torch.no_grad():
        flat_sharp[5:15] = 2.0
    flat_sharp = flat_sharp.detach().requires_grad_(True)

    holey_blurry = flat_sharp.detach().clone()
    holey_blurry[9] = -1.5  # Swiss-cheese hole inside positive span
    holey_blurry[4] = 1.5   # blurry pre-boundary spill
    holey_blurry = holey_blurry.requires_grad_(True)

    o_clean = SpotlightOutput(line_logits=flat_sharp, abstain_logit=torch.tensor(-3.0), risk_logits=torch.zeros(2))
    o_bad = SpotlightOutput(line_logits=holey_blurry, abstain_logit=torch.tensor(-3.0), risk_logits=torch.zeros(2))
    l_clean, _ = loss_fn(o_clean, gold, False, train_risk=False, return_info=False)
    l_bad, _ = loss_fn(o_bad, gold, False, train_risk=False, return_info=False)
    assert float(l_bad.item()) > float(l_clean.item()) + 1.0
    l_bad.backward()
    assert holey_blurry.grad is not None and torch.isfinite(holey_blurry.grad).all()
    # Gradient at the mid-span hole (idx 9) should push logit UP (negative grad) to repair the hole!
    assert float(holey_blurry.grad[9].item()) < 0.0
    # Gradient at the blurry boundary spill (idx 4, neg side) should push logit DOWN (positive grad)!
    assert float(holey_blurry.grad[4].item()) > 0.0


def test_p0_boundary_invariants_rerank_budget_risk_and_megaline() -> None:
    """Permanent regression suite for 4 P0/P1 boundary bugs:
    1) Global rerank packs high-score anchors at head/middle/tail (never truncates by line index)
       and honestly reports actual `exit_layer` & `rerank_applied`.
    2) `resolve_shape_risk_mode` NEVER shrinks requested budget on either `uncertain` branch
       across 600..24000 chars while preserving `no_match` compression.
    3) `eval_fixed_budget_curves` enforces 0% overflow in strict token budget while separately
       reporting soft at-least-1 recall, overflow rate, and real token fraction.
    4) `expand_long_lines(..., max_chunks_per_line=0)` covers 100% of mega-lines with zero
       middle blind spots, while bounded fast mode explicitly reports `unscanned_long_line_spans`.
    """
    from fovea.nf4_engine import _FoveaBaseEngine
    from fovea.prompt import expand_long_lines, unscanned_long_line_spans
    from fovea.server import resolve_shape_risk_mode
    from scripts.eval_squeez_618 import eval_fixed_budget_curves

    # 1. Global rerank position-invariance + honest exit_layer telemetry
    class _FixedScores(_FoveaBaseEngine):
        def __init__(self) -> None:
            self.device = "cpu"
            self.exit_layer = "L22"
            self._resident_on_gpu = True
            self.heads_by_exit = {"L16": True, "L22": True}
            self.policy_by_exit = {}
            self.policy = {}
            self.calls: list[tuple[str, int, bool]] = []

        def _score_single_pass(self, query, lines, *, source="", max_tokens=8192, exit_layer=None, full_line_scan=False):
            self.calls.append((str(exit_layer), len(lines), any("GOLD" in s for s in lines)))
            scores = np.array(
                [10.0 if "GOLD" in s else 1.0 if "TOP" in s else -1.0 for s in lines],
                dtype=np.float32,
            )
            return scores, 0.01, 0.95, 0.0, 30 * len(lines), [0.15, 0.1, 0.05, 0.01]

    # Single-window doc (100 lines * 30 = 3000 <= 8192) -> only L16 ran, must honestly report L16 & rerank_applied=False
    eng_small = _FixedScores()
    small_lines = [(f"{i}GOLD" if i == 50 else f"{i}TOP" if i % 4 == 0 else str(i)).ljust(99, "z") for i in range(100)]
    res_small = eng_small.score_document("find", small_lines, max_tokens=8192, exit_layer="L22", global_rerank=True)
    assert res_small.exit_layer == "L16"
    assert res_small.requested_exit_layer == "L22"
    assert res_small.rerank_applied is False

    # Multi-window doc (1000 lines * 30 = 30000 > 8192): unique top anchor at head/mid/tail MUST enter L22 rerank!
    for pos in (0, 500, 999):
        lines = [(f"{i}GOLD" if i == pos else f"{i}TOP" if i % 4 == 0 else str(i)).ljust(99, "z") for i in range(1000)]
        eng = _FixedScores()
        res = eng.score_document("find", lines, max_tokens=8192, exit_layer="L22", global_rerank=True)
        assert res.exit_layer == "L22"
        assert res.rerank_applied is True
        assert len(eng.calls) == 2 and eng.calls[1][0] == "L22" and eng.calls[1][2] is True
        assert float(res.line_logits[pos]) == 10.0
        assert pos in res.kept_indices

    # 2. Risk routing never shrinks requested budget on either `uncertain` branch across 600..24000
    for budget in (600, 3000, 9000, 12000, 18000, 24000):
        for p_abs in (0.60, 0.10):
            mode, eff = resolve_shape_risk_mode(
                abstain_prob=p_abs,
                safe_fold_prob=0.80,
                max_logit=3.0,
                budget_chars=budget,
                text_len=60000,
                is_explicit_file_read=True,
                intent_hits=1,
                budget_risk_probs=[0.6, 0.5, 0.4, 0.3],
            )
            assert mode == "uncertain", f"expected uncertain for budget={budget}, p={p_abs}, got {mode}"
            assert eff >= budget, f"uncertain shrunk budget {budget} -> {eff}"
    # Verify no_match still compresses aggressively
    nm_mode, nm_eff = resolve_shape_risk_mode(
        abstain_prob=0.95, safe_fold_prob=0.9, max_logit=-2.5,
        budget_chars=12000, text_len=60000, is_explicit_file_read=False, intent_hits=0,
    )
    assert nm_mode == "no_match" and nm_eff == 1400

    # 3. Strict token budget enforces 0% overflow while soft mode reports overflow honestly
    row = {"tool_output": "big gold line\nsmall", "gold_spans": [{"start_line": 1, "end_line": 1}]}
    rep = eval_fixed_budget_curves([row], [np.array([1.0, 0.0])], [[90, 10]], name="budget_strict_vs_soft")
    for bk in ("10%", "20%", "30%", "50%"):
        assert rep["token_budget_recall"][bk] == 0.0, f"strict budget overflowed at {bk}"
        assert rep["token_budget_soft_recall"][bk] == 1.0
        assert rep["token_budget_soft_overflow_rate"][bk] == 1.0
        assert rep["token_budget_soft_actual_frac"][bk] == 0.9

    # 4. Mega-line full scan covers 100% (no middle blind spot) + fast mode reports unscanned spans
    mega = "a" * 30000 + "KEY" + "b" * 29997
    fast_chunks, _ = expand_long_lines([mega], max_line_chars=1200, max_chunks_per_line=16)
    assert len(fast_chunks) == 16
    gaps = unscanned_long_line_spans([mega], max_line_chars=1200, max_chunks_per_line=16)
    assert 0 in gaps and len(gaps[0]) > 0
    full_chunks, full_map = expand_long_lines([mega], max_line_chars=1200, max_chunks_per_line=0)
    assert full_map is not None and len(full_chunks) == 50
    assert sum(len(c) for c in full_chunks) == len(mega)
    assert "KEY" in "".join(full_chunks)
    assert unscanned_long_line_spans([mega], max_line_chars=1200, max_chunks_per_line=0) == {}
