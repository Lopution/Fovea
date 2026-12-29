"""Unified CLI entrypoint for Fovea (`fovea serve`, `fovea shape`, `fovea doctor`)."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import sys
import urllib.request
from pathlib import Path
from typing import Any


def _cmd_doctor(args: argparse.Namespace) -> int:
    import torch

    from fovea.nf4_engine import resolve_device, resolve_dtype
    from fovea.triton_w4a8 import TRITON_AVAILABLE, can_use_triton_nf4, can_use_w4a8

    dev = resolve_device(args.device)
    w4_ok = can_use_w4a8(dev)
    dt = resolve_dtype(dev, args.dtype, prefer_fp16=w4_ok)
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "resolved_device": dev,
        "resolved_dtype": str(dt).replace("torch.", ""),
        "triton_available": TRITON_AVAILABLE,
        "triton_nf4_eligible": can_use_triton_nf4(dev),
        "triton_w4a8_eligible": w4_ok,
    }
    if dev == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["compute_capability"] = f"{props.major}.{props.minor}"
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["rocm_hip"] = getattr(torch.version, "hip", None)

    url = args.url.rstrip("/")
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{url}/health", timeout=2.0) as resp:
            info["server_health"] = json.loads(resp.read().decode("utf-8"))
    except Exception:
        info["server_health"] = "unreachable"

    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def _cmd_shape(args: argparse.Namespace) -> int:
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8", errors="replace")
        source = args.source or f"read {args.file}"
    else:
        text = sys.stdin.read()
        source = args.source or "stdin"
    if not text:
        return 0

    payload = {
        "text": text,
        "intent": args.intent,
        "source": source,
        "budget_chars": args.budget,
        "thinking": "max" if args.deep else "low",
        "number_lines": not args.no_line_numbers,
        "save_spill": False,
    }
    body = gzip.compress(json.dumps(payload).encode("utf-8"), compresslevel=1)
    req = urllib.request.Request(
        args.url.rstrip("/") + "/v1/shape",
        data=body,
        headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=args.timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    print(data.get("shaped_text", text))
    return 0


def _cmd_serve(rest: list[str]) -> int:
    from fovea import server

    sys.argv = ["fovea serve", *rest]
    server.main()
    return 0


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "serve":
        return _cmd_serve(args_list[1:])

    default_url = os.getenv("FOVEA_URL", os.getenv("SPOTLIGHT_LOCAL_URL", "http://127.0.0.1:8787"))
    ap = argparse.ArgumentParser(
        prog="fovea",
        description="Fovea-3B: single-pass neural context compiler & agent tool-output shaper",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("serve", help="Start the resident HTTP + MCP Fovea server (pass --help after `fovea serve`)")

    p_doc = sub.add_parser("doctor", help="Inspect hardware, accelerator kernel eligibility, and local server health")
    p_doc.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "xpu", "cpu"])
    p_doc.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    p_doc.add_argument("--url", default=default_url)

    p_sh = sub.add_parser("shape", help="Shape a file or stdin via a running `fovea serve` daemon")
    p_sh.add_argument("file", nargs="?", default=None, help="Optional file path (defaults to stdin)")
    p_sh.add_argument("-i", "--intent", default="", help="Intent / query guiding line selection")
    p_sh.add_argument("--source", default="", help="Source label (e.g. `read src/app.py`)")
    p_sh.add_argument("--budget", type=int, default=3000, help="Target output character budget")
    p_sh.add_argument("--deep", action="store_true", help="Enable multi-hop deep retrieval (L22, up to 4 hops)")
    p_sh.add_argument("--no-line-numbers", action="store_true", help="Do not prepend 1-based line numbers")
    p_sh.add_argument("--url", default=default_url)
    p_sh.add_argument("--timeout", type=float, default=20.0)

    ns = ap.parse_args(args_list)
    if ns.cmd == "doctor":
        return _cmd_doctor(ns)
    if ns.cmd == "shape":
        return _cmd_shape(ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
