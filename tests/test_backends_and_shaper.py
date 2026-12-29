"""Unit tests for cross-platform backends, pure-PyTorch NF4 dequantization, omp_shaper, and CLI."""
from __future__ import annotations

import json
import numpy as np
import torch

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
    )
    assert mode_sf == "safe_fold"
    assert bud_sf == 3000
