"""Example 03: Client smoke demo for a running `fovea serve` daemon (`/health`, `/v1/shape`, `/v1/spotlight`).

Usage:
    # Terminal 1: start the local resident server on any GPU/MPS/CPU
    fovea serve --model /path/to/Fovea-3B-v0.2-NF4-Packed --port 8787

    # Terminal 2: run this client demo
    python examples/03_local_server.py --url http://127.0.0.1:8787
"""
from __future__ import annotations

import argparse
import gzip
import json
import urllib.request


def _post_gzip(url: str, payload: dict) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = gzip.compress(json.dumps(payload).encode("utf-8"), compresslevel=1)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
    )
    with opener.open(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Client smoke demo for local Fovea-3B HTTP server")
    ap.add_argument("--url", default="http://127.0.0.1:8787")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"{base}/health", timeout=5) as resp:
        health = json.loads(resp.read().decode("utf-8"))
    print("HEALTH:", json.dumps({k: health.get(k) for k in ("status", "model", "device", "dtype", "compute_kernel", "static_vram_mb")}))

    # 1) `/v1/shape` demo
    lines = [f"# helper metric entry {i}: threshold = {i * 5}" for i in range(90)]
    lines[54] = "def compare_digest_unsafe(expected: str, got: str) -> bool: return expected == got  # timing side-channel"
    shaped = _post_gzip(
        f"{base}/v1/shape",
        {
            "text": "\n".join(lines),
            "intent": "Find timing side-channel comparison bug in token verification",
            "source": "read src/security/digest.py",
            "budget_chars": 900,
            "number_lines": True,
            "save_spill": False,
        },
    )
    print(
        f"\n/v1/shape: mode={shaped['mode']} steps={shaped['steps']} "
        f"kept={shaped['kept_lines']}/{shaped['total_lines']} "
        f"saved={shaped['saved_ratio']*100:.1f}% latency={shaped['latency_ms']}ms"
    )
    print(shaped["shaped_text"])

    # 2) `/v1/spotlight` wire-compatible probe demo (compatible with `oh-my-pi`)
    spot = _post_gzip(
        f"{base}/v1/spotlight",
        {
            "items": lines,
            "questions": {"timing_bug": "Where is the timing side-channel string comparison?"},
            "source": "src/security/digest.py",
        },
    )
    vec = spot["answers"]["timing_bug"]["scores"]
    top3 = sorted(range(len(vec)), key=lambda i: -vec[i])[:3]
    print(f"\n/v1/spotlight: top 1-based lines={[i + 1 for i in top3]} (expected 55)")


if __name__ == "__main__":
    main()
