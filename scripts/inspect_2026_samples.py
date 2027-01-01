#!/usr/bin/env python3
"""Gate-6 Zero-LLM Human/Agent Spot-Check Inspector for 2026 6-Source Dataset."""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.schema import load_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, required=True)
    ap.add_argument("--per-group", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    samples = load_jsonl(args.jsonl)
    groups = defaultdict(list)
    for s in samples:
        m = s.meta or {}
        cog = m.get("cognitive") or {}
        sub = m.get("subkind") or f"ex{cog.get('exists', 1)}_cl{cog.get('is_closed', 1)}_cf{cog.get('conflict_or_override', 0)}"
        groups[(s.domain, sub)].append(s)

    for (dom, sub), items in sorted(groups.items()):
        print(f"\n==================== {dom} | {sub} (n={len(items)}) ====================")
        picks = rng.sample(items, min(args.per_group, len(items)))
        for s in picks:
            m = s.meta or {}
            cog = m.get("cognitive") or {}
            n = len(s.lines)
            chars = sum(len(x) + 1 for x in s.lines)
            print(
                f"ID={s.sample_id} | repo={m.get('repo') or '-'} | lines={n} | chars={chars} | "
                f"gold={len(s.gold_lines)} ({len(s.gold_lines)/max(n,1)*100:.1f}%) | "
                f"cog={cog} | has_ll={m.get('has_line_labels', True)} | bm25={m.get('bm25_auc')}"
            )
            print(f"  Q: {s.query[:180]}")
            if s.gold_lines:
                shown = s.gold_lines[:4]
                for gi in shown:
                    if 0 <= gi < n:
                        print(f"  [GOLD L{gi}] {s.lines[gi][:140]}")
                if len(s.gold_lines) > 4:
                    print(f"  ... (+{len(s.gold_lines) - 4} more gold lines)")
            else:
                print(f"  [HEAD L0..L2] {' | '.join(x[:55] for x in s.lines[:3])}")


if __name__ == "__main__":
    main()
