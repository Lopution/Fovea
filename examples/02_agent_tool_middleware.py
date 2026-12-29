"""Example 02: Drop-in agent tool-output middleware with SAFE_FOLD / FOCUS_MAP / ABSTAIN routing.

Demonstrates how Fovea-3B shapes verbose agent tool outputs locally across any hardware backend:
  - Positive code inspection -> `SAFE_FOLD` keeping the target eviction bug and folding boilerplate.
  - Absent-target log scan  -> `ABSTAIN` reporting absence immediately without flooding context.
  - Low-confidence fallback -> `FOCUS_MAP` preserving context with top line pointers.

Usage:
    python examples/02_agent_tool_middleware.py --model /path/to/Fovea-3B-v0.2-NF4-Packed
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from fovea import load_fovea_engine


@dataclass
class MiddlewareOutput:
    mode: str
    text: str
    kept_lines: int
    total_lines: int
    abstain_prob: float
    safe_fold_prob: float
    latency_ms: float


class FoveaAgentMiddleware:
    def __init__(self, model: str, *, exit_layer: str = "L22", device: str = "auto") -> None:
        self.engine = load_fovea_engine(model, exit_layer=exit_layer, device=device)

    def compile_tool_output(
        self,
        query: str,
        raw_output: str,
        *,
        source: str = "read cache.py",
        keep_frac: float = 0.15,
    ) -> MiddlewareOutput:
        lines = raw_output.splitlines()
        res = self.engine.score_document(query, lines, source=source, keep_frac=keep_frac, context_pad=1)
        is_explicit_read = source.strip().lower().startswith("read ")

        if res.mode == "ABSTAIN" and not is_explicit_read:
            summary = (
                f"# [Fovea ABSTAIN p={res.abstain_prob:.2f}: no matching signal in {len(lines)} lines]\n"
                + "\n".join(lines[:5])
            )
            return MiddlewareOutput("ABSTAIN", summary, 5, len(lines), res.abstain_prob, res.safe_fold_prob, res.ms)

        if res.mode == "SAFE_FOLD":
            kept_set = set(res.kept_indices)
            out: list[str] = []
            i = 0
            while i < len(lines):
                if i in kept_set:
                    out.append(f"{i + 1}|{lines[i]}")
                    i += 1
                else:
                    j = i + 1
                    while j < len(lines) and j not in kept_set:
                        j += 1
                    out.append(f"… [{i + 1}-{j}]")
                    i = j
            return MiddlewareOutput(
                "SAFE_FOLD",
                "\n".join(out),
                len(res.kept_indices),
                len(lines),
                res.abstain_prob,
                res.safe_fold_prob,
                res.ms,
            )

        top3 = sorted(int(i) + 1 for i in np.argsort(-res.line_logits)[:3])
        header = f"# [Fovea FOCUS_MAP (lossless) | Suggested lines: {top3}]\n"
        body = "\n".join(f"{i + 1}|{ln}" for i, ln in enumerate(lines))
        return MiddlewareOutput("FOCUS_MAP", header + body, len(lines), len(lines), res.abstain_prob, res.safe_fold_prob, res.ms)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fovea-3B adaptive agent tool-output middleware demo")
    ap.add_argument("--model", "--model-dir", dest="model", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "xpu", "cpu"])
    ap.add_argument("--exit-layer", default="L22", choices=["L16", "L22"])
    args = ap.parse_args()

    mw = FoveaAgentMiddleware(args.model, exit_layer=args.exit_layer, device=args.device)

    # Case 1: Original boilerplate-heavy cache module with an eviction bug
    top_pad = "\n".join(f"DEFAULT_METRIC_BUCKET_{i} = {i * 15}" for i in range(40))
    bot_pad = "\n".join(f"def format_stat_{i}(v: int) -> str: return f'bucket_{i}={{v}}'" for i in range(40))
    code = (
        f"{top_pad}\n\n"
        "class BoundedTileCache:\n"
        "    def evict_if_full(self, max_entries: int) -> None:\n"
        "        while len(self._entries) > max_entries:\n"
        "            # BUG: popitem(last=True) evicts newest entry (LIFO) instead of oldest (LRU)\n"
        "            self._entries.popitem(last=True)\n\n"
        f"{bot_pad}\n"
    )
    r1 = mw.compile_tool_output(
        "Find why BoundedTileCache evicts recently inserted entries instead of oldest LRU items.",
        code,
        source="read src/cache/tile_cache.py",
        keep_frac=0.12,
    )
    print(
        f"=== DEMO A (Code Inspection) ===\n"
        f"Mode={r1.mode} kept={r1.kept_lines}/{r1.total_lines} "
        f"abs={r1.abstain_prob:.3f} safe={r1.safe_fold_prob:.3f} ms={r1.latency_ms:.1f}\n{r1.text}\n"
    )

    # Case 2: Healthy worker log scan with no database deadlock -> ABSTAIN
    logs = "\n".join(
        f"2026-12-29T10:15:{i:02d}Z INFO shard={i % 4} req_ok=true status=200 duration_ms={3 + (i % 5)}"
        for i in range(60)
    )
    r2 = mw.compile_tool_output(
        "Locate any PostgreSQL deadlock or lock-wait timeout exception in the worker logs.",
        logs,
        source="kubectl logs deploy/billing-worker",
    )
    print(
        f"=== DEMO B (Absent-Target Log Scan) ===\n"
        f"Mode={r2.mode} kept={r2.kept_lines}/{r2.total_lines} "
        f"abs={r2.abstain_prob:.3f} safe={r2.safe_fold_prob:.3f} ms={r2.latency_ms:.1f}\n{r2.text}"
    )


if __name__ == "__main__":
    main()
