"""Example 01: Single-pass context compression with Fovea-3B before calling any downstream LLM.

Original synthetic scenario: resolves a 2-hop service routing chain
(`billing_worker` -> `QUEUE_EU_PRIORITY` -> `RETRY_STRICT`) inside a multi-section
deployment manifest while discarding an archived legacy block and unrelated telemetry.

Works on CUDA (Triton W4A8 or NF4), AMD ROCm, Apple Silicon MPS, and CPU via `load_fovea_engine`.

Usage:
    python examples/01_compress_before_llm.py --model /path/to/Fovea-3B-v0.2-NF4-Packed
    python examples/01_compress_before_llm.py --model /path/to/Fovea-3B-v0.2 --device auto
    python examples/01_compress_before_llm.py --model ... --file src/my_module.py --query "..."
    OPENAI_API_KEY=... OPENAI_MODEL=gpt-4o-mini python examples/01_compress_before_llm.py --model ... --call-llm
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

from fovea import load_fovea_engine

DEMO_MANIFEST = """\
# --- Section 1: Retired V1 Dispatch Settings (ARCHIVED) ---
retired_dispatch_v1:
  active: false
  service_name: billing_worker
  queue_broker: amqps://old-broker.internal:5671/v1
  max_attempts: 12
  deprecation_note: Decommissioned after Q2 queue migration; do not route live traffic here.

# --- Section 2: Telemetry & Structured Logging ---
observability:
  log_level: INFO
  json_stdout: true
  metrics_port: 9404
  trace_sample_rate: 0.05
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
  invoice_pdf:
    status: ACTIVE
    queue_ref: QUEUE_US_BATCH
    retry_ref: RETRY_STANDARD
  billing_worker:
    status: ACTIVE
    queue_ref: QUEUE_EU_PRIORITY
    retry_ref: RETRY_STRICT

# --- Section 5: TLS & Connection Pool Defaults ---
transport:
  tls_min_version: "1.3"
  keepalive_sec: 30
  max_idle_conns: 64
  dial_timeout_ms: 1500

# --- Section 6: Queue Broker Registry ---
queues:
  QUEUE_EU_PRIORITY:
    region: eu-central-1
    broker_url: amqps://eu-pri-01.mq.internal:5671/prod
    prefetch_count: 16
    durable: true
  QUEUE_US_BATCH:
    region: us-east-2
    broker_url: amqps://us-batch-02.mq.internal:5671/prod
    prefetch_count: 64
    durable: true

# --- Section 7: Retry & Dead-Letter Policies ---
retry_policies:
  RETRY_STRICT:
    max_attempts: 4
    initial_backoff_ms: 250
    dead_letter_exchange: dlx.billing.critical
  RETRY_STANDARD:
    max_attempts: 6
    initial_backoff_ms: 1000
    dead_letter_exchange: dlx.general
"""


def _render_kept(lines: list[str], kept_indices: list[int]) -> str:
    kept_set = set(kept_indices)
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        if i in kept_set:
            out.append(f"{i + 1}|{lines[i]}")
            i += 1
        else:
            j = i + 1
            while j < n and j not in kept_set:
                j += 1
            out.append(f"… [{i + 1}-{j}]")
            i = j
    return "\n".join(out)


def _call_openai(query: str, compiled: str) -> str:
    api_key = os.environ["OPENAI_API_KEY"]
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": "Answer strictly using the compiled context below."},
            {"role": "user", "content": f"Compiled context:\n{compiled}\n\nQuestion: {query}"},
        ],
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-pass pre-LLM context compression with Fovea-3B")
    ap.add_argument("--model", "--model-dir", dest="model", required=True, help="Local model dir or HuggingFace repo ID")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "xpu", "cpu"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    ap.add_argument("--exit-layer", default="L22", choices=["L16", "L22"])
    ap.add_argument("--file", type=Path, default=None)
    ap.add_argument(
        "--query",
        default="For the active production billing_worker, what broker_url, max_attempts, and dead_letter_exchange are configured?",
    )
    ap.add_argument("--keep-frac", type=float, default=0.25)
    ap.add_argument("--call-llm", action="store_true")
    args = ap.parse_args()

    text = args.file.read_text(encoding="utf-8") if args.file else DEMO_MANIFEST
    lines = text.splitlines()

    engine = load_fovea_engine(args.model, exit_layer=args.exit_layer, device=args.device, dtype=args.dtype)
    res = engine.score_document(
        args.query,
        lines,
        source=str(args.file or "deploy/dispatch.yaml"),
        keep_frac=args.keep_frac,
        context_pad=1,
    )

    compiled = _render_kept(lines, res.kept_indices)
    ratio = len(text) / max(len(compiled), 1)
    print(f"Backend       : device={engine.device} kernel={engine.compute_kernel} exit={res.exit_layer}")
    print(f"Routing Mode  : {res.mode} (abstain={res.abstain_prob:.3f}, safe_fold={res.safe_fold_prob:.3f}, {res.ms:.1f}ms)")
    print(f"Compression   : {len(text)} -> {len(compiled)} chars ({ratio:.2f}x, kept {len(res.kept_indices)}/{len(lines)} lines)")
    print("\n--- COMPILED CONTEXT ---\n")
    print(compiled)

    if args.call_llm:
        print("\n--- DOWNSTREAM LLM ANSWER ---\n")
        print(_call_openai(args.query, compiled))


if __name__ == "__main__":
    main()
