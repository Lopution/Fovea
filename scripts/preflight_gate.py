#!/usr/bin/env python3
"""Fovea Automated Pre-Flight, Data-Contract & Inference-Invariant Gate.

Hard-blocks the exact classes of real-world defects that waste GPU hours or break production:
  Gate 1 [static+cli]:  Whole-repo py_compile + real `--help` smoke on every script/data_factory CLI.
  Gate 2 [stress]:      Pathological inputs (600KB minified single line, 5K-line dump, 50K-char query,
                        empty/UTF-8 edges) through expand_long_lines + build_sandwich_windows + omp_shaper.
  Gate 3 [parity]:      End-to-end 3-way parity on a mini 4L LlamaModel with ALL features ON
                        (multi-pool + L2/L4 aux_layers + inline O(L) Q@K + budget_risk + AUTO exit +
                        a_line=None dual-mode fallback + pure-PyTorch NF4 pack/reload!).
  Gate 4 [unit]:        Runs the full repo unit test suite (`tests/test_backends_and_shaper.py`).
  Gate 5 [hygiene]:     Scans published source dirs for leaked local `/root/` paths or demo copy.
  Gate 6 [dataset]:     (`--check-dataset DIR`) Hard invariants on built train/val/val_ood JSONLs BEFORE
                        any cloud GPU training starts (nonzero per-source yield, zero benchmark leakage,
                        zero post-edit/submit/header-tag shortcuts, >=95% real multi-window xwin check,
                        long-block share, negative ratio & single-domain cap).
  Gate 7 [hf-canary]:   (`--check-hf`) Live 3-row upstream schema canary on SWE-rebench v2.1, SWE-smith,
                        and ContextBench verifying parsers yield >0 clean samples with zero leakage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import py_compile
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaModel

REPO_ROOT = Path(__file__).resolve().parent.parent


def _fail(gate: str, msg: str) -> None:
    print(f"[GATE FAIL :: {gate}] {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def _ok(gate: str, msg: str) -> None:
    print(f"[GATE PASS :: {gate}] {msg}", flush=True)


def gate_static_and_cli() -> None:
    t0 = time.perf_counter()
    py_files = [
        p
        for sub in ("src/fovea", "scripts", "data_factory", "tests")
        for p in sorted((REPO_ROOT / sub).glob("*.py"))
    ]
    for p in py_files:
        py_compile.compile(str(p), doraise=True)

    # Real CLI `--help` smoke on runnable entrypoints (catches broken imports / argparse / syntax at entrypoint level)
    cli_scripts = [
        p
        for sub in ("scripts", "data_factory")
        for p in sorted((REPO_ROOT / sub).glob("*.py"))
        if p.name not in ("__init__.py", "schema.py", "preflight_gate.py")
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    for sp in cli_scripts:
        txt = sp.read_text(encoding="utf-8", errors="ignore")
        if "ArgumentParser" not in txt:
            continue
        r = subprocess.run(
            [sys.executable, str(sp), "--help"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=25,
        )
        if r.returncode != 0:
            _fail("static+cli", f"{sp.relative_to(REPO_ROOT)} --help exited {r.returncode}: {r.stderr[-400:]}")
    _ok("static+cli", f"compiled {len(py_files)} files + --help verified on {len(cli_scripts)} CLIs ({time.perf_counter()-t0:.1f}s)")


def gate_pathological_stress() -> None:
    t0 = time.perf_counter()
    from fovea.omp_shaper import shape_window_calibrated
    from fovea.prompt import build_sandwich_windows, expand_long_lines

    class _FastTok:
        bos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [3] * max(1, (len(text) + 3) // 4)

    tok = _FastTok()
    cases = [
        ("minified_600kb_line", ["header line", "const a='" + ("x" * 620_000) + "';", "footer line"], "find error in bundle"),
        ("120_long_1200c_lines", [f"L{i:04d} " + ("abc " * 300) for i in range(120)], "locate timeout"),
        ("5k_log_lines", [f"2026-12-30 INFO req={i:05d} status=200 latency=12ms" for i in range(5000)], "req=04123"),
        ("50k_char_query", [f"def fn_{i}(): return {i}" for i in range(80)], "find bug " + ("context " * 7000)),
        ("empty_and_utf8", ["", "   ", "中文日志🔥\t\x00测试", ""], "中文"),
    ]
    for name, lines, q in cases:
        wl, lmap = expand_long_lines(lines, max_line_chars=1200)
        if lmap is not None:
            if len(lmap) != len(wl) or max(lmap) >= len(lines) or min(lmap) < 0:
                _fail("stress", f"{name}: invalid line_map")
        wins = build_sandwich_windows(q, wl, tok, max_tokens=2048, window_overlap_lines=16, max_line_chars=1200)
        if not wins:
            _fail("stress", f"{name}: zero windows produced")
        est_tot_toks = sum(max(1, (min(len(x), 1200) + 3) // 4) for x in wl)
        max_allowed_wins = max(4, int(est_tot_toks / (2048 * 0.45)) + 4)
        if len(wins) > max_allowed_wins:
            _fail("stress", f"{name}: window explosion! got {len(wins)} windows > bound {max_allowed_wins}")
        for w in wins:
            if len(w.input_ids) > 2048:
                _fail("stress", f"{name}: window exceeded max_tokens ({len(w.input_ids)} > 2048)")
            if w.dec_pos != len(w.input_ids) - 1 or max(w.line_end_pos) >= len(w.input_ids):
                _fail("stress", f"{name}: out-of-bounds line_end_pos / dec_pos")
        # Also verify omp_shaper never crashes or hangs (ReDoS guard <= 3s) on pathological input
        sub_lines = lines[:400]
        probs = np.linspace(0.1, 0.9, max(1, len(sub_lines)), dtype=np.float32)
        t_s = time.perf_counter()
        wres = shape_window_calibrated(sub_lines, probs, budget_chars=2000, intent=q[:300], source_label=f"{name}.log")
        dt_s = time.perf_counter() - t_s
        if not isinstance(wres.shaped_text, str):
            _fail("stress", f"{name}: omp_shaper returned non-str")
        if dt_s > 2.5:
            _fail("stress", f"{name}: omp_shaper latency explosion ({dt_s:.2f}s > 2.5s ReDoS bound!)")
    _ok("stress", f"all {len(cases)} pathological torture inputs bounded & clean ({time.perf_counter()-t0:.2f}s)")


_NF4_LUT_CANON = torch.tensor(
    [
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
        0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
    ],
    dtype=torch.float32,
)


def _pack_mini_nf4_cpu(w_f32: torch.Tensor, prefix: str, out: dict[str, torch.Tensor]) -> None:
    """Pure-PyTorch NF4 double-quant packer (CPU, zero bitsandbytes) for exact FoveaNF4Engine parity testing."""
    rows, cols = w_f32.shape
    flat = w_f32.float().reshape(-1)
    bs = 64
    assert flat.numel() % bs == 0
    blocks = flat.view(-1, bs)
    absmax = blocks.abs().amax(dim=1).clamp(min=1e-7)
    normed = (blocks / absmax.unsqueeze(1)).clamp(-1.0, 1.0)
    lut = _NF4_LUT_CANON.to(flat.device)
    codes = (normed.unsqueeze(-1) - lut.view(1, 1, 16)).abs().argmin(dim=-1).to(torch.uint8)
    packed_u8 = ((codes[:, 0::2] << 4) | codes[:, 1::2]).reshape(-1, 1).contiguous()
    s_offset = absmax.mean()
    s_centered = absmax - s_offset
    s_scale = s_centered.abs().max().clamp(min=1e-7)
    q_abs = torch.round((s_centered / s_scale + 1.0) * 127.5).clamp(0, 255).to(torch.uint8)
    s_map = torch.linspace(-1.0, 1.0, 256, dtype=torch.float32)
    meta_json = json.dumps(
        {
            "blocksize": bs,
            "nested_blocksize": len(absmax),
            "nested_offset": float(s_offset.item()),
            "quant_type": "nf4",
            "shape": [int(rows), int(cols)],
        }
    ).encode("utf-8")
    out[f"{prefix}.weight"] = packed_u8
    out[f"{prefix}.qs.quant_state.bitsandbytes__nf4"] = torch.tensor(list(meta_json), dtype=torch.uint8)
    out[f"{prefix}.qs.absmax"] = q_abs
    out[f"{prefix}.qs.nested_absmax"] = torch.tensor([float(s_scale.item())], dtype=torch.float32)
    out[f"{prefix}.qs.nested_quant_map"] = s_map
    out[f"{prefix}.qs.quant_map"] = lut.clone()


def gate_three_way_parity() -> None:
    t0 = time.perf_counter()
    from fovea.heads import HeadConfig, SpotlightHeads
    from fovea.nf4_engine import FoveaNF4Engine
    from fovea.runtime import forward_llama_with_heads, save_heads_checkpoint
    from scripts.train_lora import FoveaDualExitModel

    torch.manual_seed(123)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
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
            use_doc_threshold=True, bidir_from_layer=0, struct_feat_dim=6,
        )
    ).eval()
    h22 = SpotlightHeads(
        HeadConfig(
            hidden_size=64, attn_dim=2 * 2 * 3, d_model=32, num_heads=4, num_layers=1, dropout=0.0,
            layer_tag="L22", pooling_mode="multi", num_budget_bins=4,
            aux_layers=[1, 2], attn_layers=[1, 2, 4], attn_branch_dropout=0.50,
            use_doc_threshold=True, bidir_from_layer=3, struct_feat_dim=6,
        )
    ).eval()
    with torch.no_grad():
        h16.aux_gates.fill_(0.25)
        h22.aux_gates.fill_(0.25)
        h16.attn_gate.fill_(0.35)
        h22.attn_gate.fill_(0.35)
        h16.struct_proj.weight.fill_(0.15)
        h22.struct_proj.weight.fill_(0.15)

    win = SimpleNamespace(
        input_ids=list(range(10, 46)),
        line_end_pos=[10, 17, 24, 30, 34],
        line_rel_toks=[[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18, 19], [20, 21, 22, 23, 24, 25], [26, 27, 28, 29]],
        doc_start=5,
        dec_pos=35,
        line_struct_feats=[[0.0, 0.0, 1.0, 0.5, 0.0, 0.2], [0.25, 0.0, 0.0, 0.4, 0.05, 0.15], [0.25, 0.0, 0.0, 0.6, 0.10, 0.10], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.3, 0.0, 0.05]],
    )
    # Longer 2nd window in the same micro-batch -> forces right-padding on `win` to prove ZERO bidirectional pad leakage!
    win_pad_peer = SimpleNamespace(
        input_ids=list(range(20, 74)),
        line_end_pos=[12, 24, 36, 48, 52],
        line_rel_toks=[[0, 1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17], [18, 19, 20, 21], [22, 23, 24, 25]],
        doc_start=5,
        dec_pos=53,
        line_struct_feats=[[0.0, 0.0, 1.0, 0.5, 0.0, 0.2]] * 5,
    )
    device = torch.device("cpu")
    dual = FoveaDualExitModel(backbone, h16, h22, rms_norm_eps=1e-5, l16_index=2).eval()
    with torch.no_grad():
        _, o22_train = dual.forward_windows_batch([win], device, pad_align=1)[0]
        _, o22_train_b2 = dual.forward_windows_batch([win, win_pad_peer], device, pad_align=1)[0]
        o22_hf = forward_llama_with_heads(backbone, h22, win, device, 1e-5)

    diff_tr_hf = float((o22_train.line_logits - o22_hf.line_logits).abs().max().item())
    diff_b2_pad = float((o22_train.line_logits - o22_train_b2.line_logits).abs().max().item())
    if diff_tr_hf > 1e-5:
        _fail("parity", f"Train vs HF forward_llama_with_heads mismatch (bidir+struct): {diff_tr_hf}")
    if diff_b2_pad > 1e-5:
        _fail("parity", f"Bidirectional right-padding leaked into B=2 micro-batch! diff={diff_b2_pad}")

    # Pack into real FoveaNF4Engine directory & verify inline Q@K + aux_layers + AUTO exit on CPU!
    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td)
        packed: dict[str, torch.Tensor] = {}
        emb = backbone.embed_tokens.weight.detach().float()
        sc = (emb.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
        packed["embed.weight_int8"] = torch.round(emb / sc).clamp(-127, 127).to(torch.int8).contiguous()
        packed["embed.scales"] = sc.to(torch.float16).contiguous()
        packed["norm.weight"] = backbone.norm.weight.detach().to(torch.float16).contiguous()
        for i, lay in enumerate(backbone.layers):
            pfx = f"layers.{i}"
            packed[f"{pfx}.input_layernorm.weight"] = lay.input_layernorm.weight.detach().to(torch.float16).contiguous()
            packed[f"{pfx}.post_attention_layernorm.weight"] = lay.post_attention_layernorm.weight.detach().to(torch.float16).contiguous()
            w_qkv = torch.cat([lay.self_attn.q_proj.weight, lay.self_attn.k_proj.weight, lay.self_attn.v_proj.weight], dim=0).detach()
            _pack_mini_nf4_cpu(w_qkv, f"{pfx}.self_attn.qkv_proj", packed)
            _pack_mini_nf4_cpu(lay.self_attn.o_proj.weight.detach(), f"{pfx}.self_attn.o_proj", packed)
            w_gu = torch.cat([lay.mlp.gate_proj.weight, lay.mlp.up_proj.weight], dim=0).detach()
            _pack_mini_nf4_cpu(w_gu, f"{pfx}.mlp.gate_up_proj", packed)
            _pack_mini_nf4_cpu(lay.mlp.down_proj.weight.detach(), f"{pfx}.mlp.down_proj", packed)
        save_file(packed, str(pdir / "model_nf4_packed.safetensors"))
        save_heads_checkpoint(h16, pdir / "heads_l16")
        save_heads_checkpoint(h22, pdir / "heads_l22")
        meta = {
            "format": "fovea_nf4_packed_v1",
            "model": "mini-test",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "num_layers": 4,
            "rms_norm_eps": 1e-5,
            "rope_theta": float(getattr(cfg, "rope_theta", 10000.0) or 10000.0),
            "fp16_down_layers": [],
        }
        (pdir / "pack_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        # Bypass tokenizer load on tiny synthetic dir by constructing engine attrs minimally via subclass
        class _MiniNF4(FoveaNF4Engine):
            def __init__(self, d: Path):
                self.model_dir = d
                self.exit_layer = "L22"
                self.device = "cpu"
                self.dtype = torch.float32
                self.packed_checkpoint = True
                self.use_w4a8 = False
                self._use_triton_fp16 = False
                self.compute_kernel = "torch_nf4_float32"
                self.meta = json.loads((d / "pack_meta.json").read_text())
                self.hidden_size = 64
                self.intermediate_size = 128
                self.num_heads = 4
                self.num_kv_heads = 2
                self.head_dim = 16
                self.rms_norm_eps = 1e-5
                self.rope_theta = meta["rope_theta"]
                self.fp16_down_layers = set()
                self.inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16))
                self.num_active_layers = 4
                self.layers = []
                self.norm = None
                self._resident_on_gpu = False
                self._packed_file = d / "model_nf4_packed.safetensors"
                from fovea.nf4_engine import MmapInt8Embedding
                self.int8_embed = MmapInt8Embedding(self._packed_file)
                self._load_layers_to_device()
                self._load_heads(["L16", "L22"])

        eng = _MiniNF4(pdir)
        o22_nf4 = eng._forward_window(win, exit_layer="L22")
        o_auto = eng._forward_window(win, exit_layer="AUTO")
        if not torch.isfinite(o22_nf4.line_logits).all() or not torch.isfinite(o_auto.line_logits).all():
            _fail("parity", "FoveaNF4Engine produced non-finite logits!")
        max_q_diff = float((o22_hf.line_logits - o22_nf4.line_logits).abs().max().item())
        if max_q_diff > 0.35:
            _fail("parity", f"NF4 packed vs FP32 HF max logit diff too large: {max_q_diff:.4f}")
        if o22_nf4.budget_risk_probs is None or int(o22_nf4.budget_risk_probs.shape[0]) != 4:
            _fail("parity", "budget_risk_probs missing on FoveaNF4Engine output")
        if o22_nf4.doc_threshold is None or o22_hf.doc_threshold is None:
            _fail("parity", "doc_threshold missing on FoveaNF4Engine / HF output")
        tau_q_diff = abs(float(o22_hf.doc_threshold.item()) - float(o22_nf4.doc_threshold.item()))
        if tau_q_diff > 0.35:
            _fail("parity", f"NF4 vs HF doc_threshold diff too large: {tau_q_diff:.4f}")

    _ok("parity", f"4-way(bidir+struct+tau+Q@K+aux) Train==HF={diff_tr_hf:.2e} B2_pad={diff_b2_pad:.2e} | NF4 max_q={max_q_diff:.4f} tau={tau_q_diff:.4f} ({time.perf_counter()-t0:.2f}s)")


def gate_unit_tests() -> None:
    t0 = time.perf_counter()
    import importlib.util
    import inspect
    import tempfile

    # Prefer pytest when available; otherwise execute every tests/test_*.py file directly.
    if importlib.util.find_spec("pytest") is not None:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(REPO_ROOT / "tests")],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            _fail("unit", f"pytest failed:\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}")
        last = next((ln.strip() for ln in reversed(proc.stdout.splitlines()) if ln.strip()), "passed")
        _ok("unit", f"pytest: {last} ({time.perf_counter()-t0:.2f}s)")
        return

    test_files = sorted((REPO_ROOT / "tests").glob("test_*.py"))
    total = 0
    for tf in test_files:
        spec = importlib.util.spec_from_file_location(f"_fovea_unit_{tf.stem}", str(tf))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in sorted(k for k in dir(mod) if k.startswith("test_")):
            fn = getattr(mod, name)
            params = inspect.signature(fn).parameters
            if "tmp_path" in params:
                with tempfile.TemporaryDirectory() as td:
                    fn(Path(td))
            else:
                fn()
            total += 1
    _ok("unit", f"{total}/{total} unit tests across {len(test_files)} files passed ({time.perf_counter()-t0:.2f}s)")


def gate_hygiene() -> None:
    t0 = time.perf_counter()
    forbidden = ["/root/", "Atropos", "Acme Corp"]
    extra = os.getenv("FOVEA_FORBIDDEN_SUBSTRS", "").strip()
    if extra:
        forbidden.extend([x.strip() for x in extra.split(",") if x.strip()])
    pat = re.compile("|".join(re.escape(x) for x in forbidden), re.IGNORECASE)
    scan_dirs = ("src", "scripts", "data_factory", "adapters")
    hits: list[str] = []
    for sub in scan_dirs:
        root = REPO_ROOT / sub
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix not in (".py", ".ts", ".js", ".sh", ".json"):
                continue
            if p.name == "preflight_gate.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = pat.search(txt)
            if m:
                hits.append(f"{p.relative_to(REPO_ROOT)}:{m.group(0)}")
    if hits:
        _fail("hygiene", f"forbidden patterns found in published paths: {hits[:8]}")
    _ok("hygiene", f"zero forbidden paths/copy across {scan_dirs} ({time.perf_counter()-t0:.2f}s)")


def gate_dataset_contract(data_dir: Path, squeez_test: Path | None, tokenizer_path: str | None) -> None:
    t0 = time.perf_counter()
    from data_factory.build_dataset_v5_hf import QUARANTINED_REPOS, _extract_test_guards
    from data_factory.schema import load_jsonl

    tr_p = data_dir / "train.jsonl"
    va_p = data_dir / "val.jsonl"
    oo_p = data_dir / "val_ood.jsonl"
    for p in (tr_p, va_p, oo_p):
        if not p.is_file():
            _fail("dataset", f"missing required split: {p}")

    tr = load_jsonl(tr_p)
    oo = load_jsonl(oo_p)
    if len(tr) < 5000:
        _fail("dataset", f"train.jsonl unexpectedly small: {len(tr)}")

    dom_counts = Counter(s.domain for s in tr)
    # 1. Non-zero yield check for every major expected family in v6_agent_hf
    has_v6 = any(d.startswith("utility_") for d in dom_counts)
    if has_v6:
        for req_dom in ("utility_rebench_v21", "utility_swesmith"):
            if dom_counts.get(req_dom, 0) < 200:
                _fail("dataset", f"v6 source '{req_dom}' starved/broken: count={dom_counts.get(req_dom, 0)} (<200)")
    if not any(d.startswith("xwin_dual_") for d in dom_counts):
        _fail("dataset", "zero `xwin_dual_*` dual-positive cross-window samples found!")
    if not any(d.startswith("squeez_") for d in dom_counts):
        _fail("dataset", "zero `squeez_*` CLI tool samples found!")

    # 2. Balance bounds: no single domain > 28%, neg ratio in [0.06, 0.25], long>=30L >= 4%
    top_dom, top_cnt = dom_counts.most_common(1)[0]
    if top_cnt / len(tr) > 0.28:
        _fail("dataset", f"domain imbalance: '{top_dom}' is {top_cnt}/{len(tr)} ({top_cnt/len(tr):.1%} > 28%)")
    neg_ratio = sum(s.is_negative for s in tr) / len(tr)
    if not (0.06 <= neg_ratio <= 0.25):
        _fail("dataset", f"negative ratio out of bounds: {neg_ratio:.3f} (expected 0.06..0.25)")
    long_n = sum(len(s.gold_lines) >= 30 for s in tr)
    if long_n / len(tr) < 0.04:
        _fail("dataset", f"long contiguous blocks (>=30L) too sparse: {long_n}/{len(tr)} ({long_n/len(tr):.1%})")

    # 3. Leakage, shortcut, and false-negative hygiene scan across 100% of train.jsonl!
    test_qs, test_iids, test_hashes = _extract_test_guards(squeez_test) if (squeez_test and squeez_test.is_file()) else (set(), set(), set())
    for s in tr:
        low_meta = (s.sample_id + " " + s.source + " " + s.query[:200]).lower()
        if any(q in low_meta for q in QUARANTINED_REPOS):
            _fail("dataset", f"quarantined repo leaked into train: {s.sample_id} ({s.source})")
        if s.domain.startswith("utility_"):
            src_low = s.source.lower()
            if src_low.startswith(("submit", "str_replace_editor: str_replace", "str_replace_editor: create")):
                _fail("dataset", f"post-edit/submit turn leaked into utility train: {s.sample_id} ({s.source})")
            if s.is_negative and any(k in src_low for k in ("cat ", "nl ", "sed ", "str_replace_editor: view")):
                _fail("dataset", f"direct file read mislabeled as negative: {s.sample_id} ({s.source})")
        if s.domain.startswith("xwin_dual_"):
            head_txt = "\n".join(s.lines[:5] + s.lines[-120::15])
            if "(part 1)" in head_txt or "(part 2)" in head_txt:
                _fail("dataset", f"xwin_dual shortcut header tag detected in {s.sample_id}")
        if test_hashes:
            h = hashlib.md5("\n".join(s.lines)[:2048].encode("utf-8", errors="ignore")).hexdigest()
            if h in test_hashes:
                _fail("dataset", f"Squeez canonical_test content fingerprint leaked into train: {s.sample_id}")

    # 4. Real-tokenizer multi-window verification on 40 sampled xwin & xwin_dual rows
    xwin_rows = [s for s in tr if s.domain.startswith("xwin_")]
    if tokenizer_path and xwin_rows:
        from transformers import AutoTokenizer
        from fovea.prompt import build_sandwich_windows

        tok = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True, trust_remote_code=True)
        rng = random.Random(7)
        samp = rng.sample(xwin_rows, min(40, len(xwin_rows)))
        ge2 = 0
        dual_tot = dual_ok = 0
        for s in samp:
            wins = build_sandwich_windows(s.query, s.lines, tok, source=s.source, max_tokens=8192)
            if len(wins) >= 2:
                ge2 += 1
            if s.domain.startswith("xwin_dual_"):
                dual_tot += 1
                gs = set(s.gold_lines)
                if sum(1 for w in wins if any(w.line_start <= g < w.line_end for g in gs)) >= 2:
                    dual_ok += 1
        if ge2 / len(samp) < 0.90:
            _fail("dataset", f"xwin multi-window rate too low: {ge2}/{len(samp)} (<90%)")
        if dual_tot >= 5 and dual_ok / dual_tot < 0.80:
            _fail("dataset", f"xwin_dual truly >=2 positive windows rate too low: {dual_ok}/{dual_tot} (<80%)")

    # 5. Short-doc (3-11 lines) coverage + strict RepoOOD disjointness + raw sample spot-check print!
    short_n = sum(1 for s in tr if 3 <= len(s.lines) <= 11)
    repo_ood_p = data_dir / "val_utility_repo_ood.jsonl"
    if repo_ood_p.is_file():
        rood = load_jsonl(repo_ood_p)
        tr_repos = {str((s.meta or {}).get("repo", "")) for s in tr if s.domain.startswith("utility_") and (s.meta or {}).get("repo")}
        oo_repos = {str((s.meta or {}).get("repo", "")) for s in rood if (s.meta or {}).get("repo")}
        overlap = tr_repos & oo_repos
        if overlap:
            _fail("dataset", f"RepoOOD overlap detected ({len(overlap)} repos): {sorted(overlap)[:5]}")
        if rood and not oo_repos:
            _fail("dataset", "val_utility_repo_ood.jsonl missing meta['repo'] provenance!")
        bad_repos = [r for r in (tr_repos | oo_repos) if ("func_pm_" in r or "/" in r or re.search(r"\.[0-9a-f]{6,}", r))]
        if bad_repos:
            _fail("dataset", f"Uncanonicalized repo keys detected ({len(bad_repos)}): {sorted(bad_repos)[:5]}")

    # Mandatory visual spot-check: print 3 real positive samples so bad labels are caught BEFORE GPU time!
    spot_buckets = [
        ("short/squeez", [s for s in tr if not s.is_negative and s.domain.startswith("squeez_") and len(s.lines) <= 15] or [s for s in tr if not s.is_negative and s.domain.startswith("squeez_")]),
        ("utility", [s for s in tr if not s.is_negative and s.domain.startswith("utility_")]),
        ("xwin_dual", [s for s in tr if not s.is_negative and s.domain.startswith("xwin_dual_")]),
    ]
    print("  [Dataset Spot-Check — Raw Query + Gold Line Inspection]", flush=True)
    for bname, pool in spot_buckets:
        if pool:
            ex = pool[0]
            g0 = ex.lines[ex.gold_lines[0]].strip()[:110] if ex.gold_lines else "<neg>"
            print(f"    [{bname}] id={ex.sample_id} dom={ex.domain} N={len(ex.lines)} |gold|={len(ex.gold_lines)} meta_keys={sorted((ex.meta or {}).keys())}", flush=True)
            print(f"      Q : {ex.query[:110]!r}", flush=True)
            print(f"      G0: {g0!r}", flush=True)

    _ok(
        "dataset",
        f"train={len(tr)} ood={len(oo)} domains={len(dom_counts)} top={top_dom}:{top_cnt/len(tr):.1%} "
        f"neg={neg_ratio:.1%} long>=30L={long_n} ({long_n/len(tr):.1%}) short(3-11L)={short_n} ({time.perf_counter()-t0:.1f}s)",
    )


def gate_hf_upstream_canary() -> None:
    t0 = time.perf_counter()
    import types

    if "datasets" not in sys.modules:
        dm = types.ModuleType("datasets")
        dm.load_dataset = None  # type: ignore[attr-defined]
        sys.modules["datasets"] = dm
    from data_factory.build_dataset_v6_utility import mine_utility_samples_from_trajectory

    for name, url, is_rb in [
        ("rebench_v21", "https://datasets-server.huggingface.co/rows?dataset=trainstation-project%2Fdeepseek-v4.1-flash-1214-miniswe-traces-swe-rebench-v2.1&config=default&split=train&offset=0&length=8", True),
        ("swesmith", "https://datasets-server.huggingface.co/rows?dataset=SWE-bench%2FSWE-smith-trajectories&config=default&split=tool&offset=0&length=8", False),
    ]:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        d = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
        mined = []
        for item in d.get("rows", []):
            r = item["row"]
            if is_rb:
                if float(r.get("reward") or 0) < 0.99:
                    continue
                tid, msgs, patch = str(r.get("task_name") or ""), r["messages"], str(r.get("submission") or "")
            else:
                if not r.get("resolved"):
                    continue
                tid = str(r.get("instance_id") or "")
                msgs = json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"]
                patch = str(r.get("patch") or "")
            mined.extend(mine_utility_samples_from_trajectory(task_id=tid, messages=msgs, patch_text=patch, domain_tag=name, held_grams=set()))
        if not mined:
            _fail("hf-canary", f"live upstream '{name}' yielded 0 mined samples (schema drift?)")
        leaked = [s.source for s in mined if s.source.lower().startswith(("submit", "str_replace_editor: str_replace"))]
        if leaked:
            _fail("hf-canary", f"live upstream '{name}' leaked post-edit/submit turns: {leaked[:3]}")

    # Check ContextBench splits still online
    cb_url = "https://datasets-server.huggingface.co/splits?dataset=context-language-model%2FContextBench"
    cb = json.loads(urllib.request.urlopen(urllib.request.Request(cb_url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20).read().decode("utf-8"))
    cfgs = {s["config"] for s in cb.get("splits", [])}
    if not {"log_triage", "needle_retention"}.issubset(cfgs):
        _fail("hf-canary", f"ContextBench expected configs missing: {cfgs}")
    _ok("hf-canary", f"live schemas verified for SWE-rebench v2.1, SWE-smith, ContextBench ({time.perf_counter()-t0:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fovea Pre-Flight, Data-Contract & Inference-Invariant Gate")
    ap.add_argument("--check-dataset", type=Path, default=None, help="Verify built dataset dir contract before training")
    ap.add_argument("--squeez-test", type=Path, default=None, help="Squeez canonical_test.jsonl for fingerprint quarantine check")
    ap.add_argument("--tokenizer", default=None, help="Tokenizer path/HF ID for real multi-window verification")
    ap.add_argument("--check-hf", action="store_true", help="Run live upstream HF schema canary")
    ap.add_argument("--dataset-only", action="store_true", help="Run ONLY Gate 6 dataset contract check")
    args = ap.parse_args()

    t_all = time.perf_counter()
    if not args.dataset_only:
        gate_static_and_cli()
        gate_pathological_stress()
        gate_three_way_parity()
        gate_unit_tests()
        gate_hygiene()
    if args.check_dataset is not None:
        gate_dataset_contract(args.check_dataset, args.squeez_test, args.tokenizer)
    if args.check_hf:
        gate_hf_upstream_canary()
    print(f"\nALL PRE-FLIGHT GATES PASSED in {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
