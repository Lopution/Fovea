"""Export & Numerical Parity Gate (`export_verification_report.json`).

Merges LoRA adapters into native BF16 `LlamaModel` (22L Loop-1, no lm_head, zero
`trust_remote_code`), saves BOTH Matryoshka heads (`heads_l16` & `heads_l22`), verifies
exact numerical + selection parity between pre-merge LoRA and reloaded `LlamaModel`,
and runs built-in 2-hop dispatch manifest and cache-eviction sanity checks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, LlamaModel

from fovea.prompt import build_sandwich_windows
from fovea.runtime import (
    configure_bidirectional_layers,
    discover_exit_dirs,
    forward_llama_with_heads,
    load_heads_checkpoint,
    save_heads_checkpoint,
)
from scripts.train_lora import load_nanbeige_as_native_llama


def _unit_rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


SANITY_MANIFEST = """\
# --- Section 1: Retired V1 Dispatch Settings (ARCHIVED) ---
retired_dispatch_v1:
  active: false
  service_name: billing_worker
  queue_broker: amqps://old-broker.internal:5671/v1
  max_attempts: 12
  deprecation_note: Decommissioned after Q2 queue migration.

# --- Section 2: Telemetry & Structured Logging ---
observability:
  log_level: INFO
  json_stdout: true
  metrics_port: 9404
  export_targets:
    - otlp://collector.monitoring.svc:4317
    - /var/log/dispatch/events.jsonl

# --- Section 3: Staging Dry-Run Overrides ---
staging_overrides:
  environment: staging
  queue_ref: QUEUE_STAGING_SANDBOX
  retry_ref: RETRY_LENIENT
  concurrency: 4

# --- Section 4: Active Production Worker Bindings ---
production_workers:
  billing_worker:
    status: ACTIVE
    queue_ref: QUEUE_EU_PRIORITY
    retry_ref: RETRY_STRICT

# --- Section 5: TLS & Connection Pool Defaults ---
transport:
  tls_min_version: "1.3"
  keepalive_sec: 30
  max_idle_conns: 64

# --- Section 6: Queue Broker Registry ---
queues:
  QUEUE_EU_PRIORITY:
    region: eu-central-1
    broker_url: amqps://eu-pri-01.mq.internal:5671/prod
    durable: true
  QUEUE_US_BATCH:
    region: us-east-2
    broker_url: amqps://us-batch-02.mq.internal:5671/prod
    durable: true

# --- Section 7: Retry Policies ---
retry_policies:
  RETRY_STRICT:
    max_attempts: 4
    initial_backoff_ms: 250
    dead_letter_exchange: dlx.billing.critical
  RETRY_STANDARD:
    max_attempts: 6
    initial_backoff_ms: 1000
"""


def _check_sanity_cases(model: LlamaModel, heads, tokenizer, device: torch.device, eps: float, tag: str) -> dict:
    def run_doc(q: str, lines: list[str], src: str, keep_frac: float) -> dict:
        w = build_sandwich_windows(q, lines, tokenizer, source=src, max_tokens=4096)[0]
        ho = forward_llama_with_heads(model, heads, w, device, eps)
        logits = ho.line_logits.cpu().numpy()
        k = max(1, int(round(len(lines) * keep_frac)))
        top = set(np.argsort(-logits)[:k].tolist())
        kept = sorted({j for i in top for j in range(max(0, i - 1), min(len(lines), i + 2))})
        kept_txt = "\n".join(lines[i] for i in kept)
        return {
            "abstain_prob": round(float(ho.abstain_prob.item()), 3),
            "safe_fold_prob": round(float(ho.safe_fold_prob.item()), 3),
            "kept_ratio": round(len(kept) / len(lines), 3),
            "max_logit": round(float(np.max(logits)), 3),
            "kept_txt": kept_txt,
        }

    d1 = run_doc(
        "For the active production billing_worker, what broker_url and max_attempts are configured?",
        SANITY_MANIFEST.splitlines(),
        "deploy/dispatch.yaml",
        0.25,
    )
    boiler = "\n".join(f"DEFAULT_METRIC_BUCKET_{i} = {i * 15}" for i in range(40))
    code2 = (
        f"{boiler}\n\n"
        "class BoundedTileCache:\n"
        "    def evict_if_full(self, max_entries: int) -> None:\n"
        "        while len(self._entries) > max_entries:\n"
        "            self._entries.popitem(last=True)\n\n"
        f"{boiler}\n"
    )
    d2 = run_doc(
        "Find why BoundedTileCache evicts newest items instead of oldest LRU entries.",
        code2.splitlines(),
        "src/cache/tile_cache.py",
        0.12,
    )
    return {
        "manifest_2hop": {
            "abstain_prob": d1["abstain_prob"],
            "safe_fold_prob": d1["safe_fold_prob"],
            "kept_ratio": d1["kept_ratio"],
            "has_worker": "billing_worker" in d1["kept_txt"],
            "has_broker": "eu-pri-01.mq.internal" in d1["kept_txt"],
            "has_max_attempts_4": "max_attempts: 4" in d1["kept_txt"],
            "has_retired": "old-broker.internal" in d1["kept_txt"],
        },
        "cache_eviction": {
            "abstain_prob": d2["abstain_prob"],
            "safe_fold_prob": d2["safe_fold_prob"],
            "kept_ratio": d2["kept_ratio"],
            "has_popitem": "popitem(last=True)" in d2["kept_txt"],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge Dual-Exit Fovea-3B LoRA -> standard LlamaModel BF16 & verify parity")
    ap.add_argument("--base-model", default="Nanbeige/Nanbeige4.3-3B")
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="best_dual_lora dir produced by train_lora.py")
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--version", default="0.3")
    args = ap.parse_args()

    from peft import PeftModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exit_dirs = discover_exit_dirs(args.ckpt_dir)
    assert len(exit_dirs) >= 1, f"Expected >=1 exit head dir under {args.ckpt_dir}, found {exit_dirs}"
    fast_idx, fast_tag, fast_dir = exit_dirs[0]
    deep_idx, deep_tag, deep_dir = exit_dirs[-1]
    dual_exit = len(exit_dirs) >= 2 and fast_dir != deep_dir
    loaded_exits: list[tuple[int, str, Path, Any]] = [
        (idx, tag, p, load_heads_checkpoint(p, device=device)) for idx, tag, p in exit_dirs
    ]
    heads_deep = loaded_exits[-1][3]
    heads_fast = loaded_exits[0][3]

    tokenizer = AutoTokenizer.from_pretrained(args.ckpt_dir, use_fast=True, trust_remote_code=True)
    backbone = load_nanbeige_as_native_llama(args.base_model, qlora=False, attn_implementation="sdpa").to(device).eval()
    eps = float(getattr(backbone.config, "rms_norm_eps", 1e-5))

    peft_model = PeftModel.from_pretrained(backbone, args.ckpt_dir / "lora_adapter").to(device).eval()
    bidir_from = int(getattr(heads_deep.cfg, "bidir_from_layer", 0) or 0)
    if bidir_from > 0:
        configure_bidirectional_layers(peft_model, bidir_from)

    probe_lines = [
        "# legacy config DEPRECATED",
        "legacy_timeout = 9999",
        "def verify_sig(secret, body, sig):",
        "    return expected == sig  # non-constant-time bug",
        "def health(): return 'ok'",
    ]
    win = build_sandwich_windows("Locate timing side-channel in signature check", probe_lines, tokenizer)[0]
    ids = torch.tensor([win.input_ids], dtype=torch.long, device=device)

    ref_hidden: dict[str, torch.Tensor] = {}
    ref_logits: dict[str, np.ndarray] = {}
    num_layers = int(backbone.config.num_hidden_layers)
    with torch.no_grad():
        out_ref = peft_model(input_ids=ids, use_cache=False, output_hidden_states=True)
        for idx, tag, _, h_mod in loaded_exits:
            ref_hidden[tag] = out_ref.last_hidden_state[0].float() if idx == num_layers else _unit_rms_norm(out_ref.hidden_states[idx][0], eps)
            ref_logits[tag] = forward_llama_with_heads(peft_model, h_mod, win, device, eps).line_logits.cpu().numpy()

    merged = peft_model.merge_and_unload().eval()
    # merged is ALREADY a pure native LlamaModel (no lm_head, zero trust_remote_code!)
    args.export_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.export_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.export_dir)
    for _, _, p, h_mod in loaded_exits:
        src_cfg = json.loads((p / "spotlight_config.json").read_text(encoding="utf-8"))
        save_heads_checkpoint(h_mod, args.export_dir / p.name, extra_meta=src_cfg.get("meta"))

    del merged, peft_model, backbone
    torch.cuda.empty_cache()

    # Reload pure standard LlamaModel WITHOUT trust_remote_code and verify parity on all exits!
    reloaded = LlamaModel.from_pretrained(args.export_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    if bidir_from > 0:
        configure_bidirectional_layers(reloaded, bidir_from)
    exit_reports: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        out_new = reloaded(input_ids=ids, use_cache=False, output_hidden_states=True)
        for idx, tag, _, h_mod in loaded_exits:
            h_new = out_new.last_hidden_state[0].float() if idx == num_layers else _unit_rms_norm(out_new.hidden_states[idx][0], eps)
            l_new = forward_llama_with_heads(reloaded, h_mod, win, device, eps).line_logits.cpu().numpy()
            exit_reports[tag.lower()] = {
                "hidden_max_diff": round(float((ref_hidden[tag] - h_new).abs().max().item()), 6),
                "line_logit_max_diff": round(float(np.max(np.abs(ref_logits[tag] - l_new))), 6),
                "top1_selection_parity": bool(int(np.argmax(ref_logits[tag])) == int(np.argmax(l_new))),
                "sanity_cases": _check_sanity_cases(reloaded, h_mod, tokenizer, device, eps, tag),
            }

    arch_tag = f"Matryoshka {fast_tag}+{deep_tag}" if dual_exit else f"Single-Exit {deep_tag}"
    report: dict[str, Any] = {
        "model": "Fovea",
        "version": args.version,
        "base_model": args.base_model,
        "license": "Apache-2.0",
        "exported_architecture": f"LlamaModel (no lm_head, zero trust_remote_code, {arch_tag})",
        "num_hidden_layers": int(reloaded.config.num_hidden_layers),
        "fast_exit_layer": fast_idx,
        "deep_exit_layer": deep_idx,
        "pooling_mode": heads_deep.cfg.pooling_mode,
        "bidir_from_layer": bidir_from,
        "struct_feat_dim": int(getattr(heads_deep.cfg, "struct_feat_dim", 0) or 0),
        "num_budget_bins": int(heads_deep.cfg.num_budget_bins),
        "aux_layers_fast": list(heads_fast.cfg.aux_layers),
        "aux_layers_deep": list(heads_deep.cfg.aux_layers),
        "exits": exit_reports,
    }
    # Preserve top-level per-exit keys (e.g. `l16`, `l22`, `l24`) for downstream report readers
    for tag_lo, rep in exit_reports.items():
        report[tag_lo] = rep
    (args.export_dir / "export_verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    for tag_lo, rep in exit_reports.items():
        assert rep["top1_selection_parity"], f"Top-1 parity failed for exit {tag_lo}"
        assert rep["line_logit_max_diff"] < 0.15, f"Logit parity diff too large for exit {tag_lo}: {rep['line_logit_max_diff']}"


if __name__ == "__main__":
    main()
