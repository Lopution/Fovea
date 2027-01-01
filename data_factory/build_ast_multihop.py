#!/usr/bin/env python3
"""Extract real intra-file Python AST 2-4 hop call chains strictly from quarantined training files.

Zero synthetic RULER templates! Parses real training source files with stdlib `ast`, finds
genuine 2-4 hop function/method call chains `f0 -> f1 -> f2 [-> f3]` where functions are
separated in the file, formats a realistic debugging/trace query mentioning ONLY the entry
point `f0` and the leaf effect/operation (WITHOUT naming intermediate bridge functions!),
and labels the exact call-site + signature + leaf lines across all hops as positive.
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
from pathlib import Path
from typing import Any

from data_factory.build_dataset_v4_hf import _load_heldout_6grams, _passes_clean_check
from data_factory.schema import SpotlightSample, load_jsonl, save_jsonl

_LINE_PREFIX_RE = re.compile(r"^\s*\d+(?:\t|: ?|\| ?)")


def _strip_line_nums(lines: list[str]) -> list[str]:
    # Strip `cat -n` / `nl` prefixes ONLY if >=70% of non-empty lines have them
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return lines
    hits = sum(1 for ln in non_empty if _LINE_PREFIX_RE.match(ln))
    if hits / len(non_empty) >= 0.70:
        return [_LINE_PREFIX_RE.sub("", ln, count=1) for ln in lines]
    return lines


def _extract_chains_from_source(lines: list[str], *, min_hops: int = 2, max_hops: int = 4) -> list[dict[str, Any]]:
    clean = _strip_line_nums(lines)
    src = "\n".join(clean)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []

    # Collect all FunctionDef / AsyncFunctionDef nodes by name (keep unique names to avoid ambiguity)
    defs_by_name: dict[str, list[ast.AST]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("__"):
                defs_by_name.setdefault(node.name, []).append(node)
    uniq_defs: dict[str, ast.AST] = {k: v[0] for k, v in defs_by_name.items() if len(v) == 1}
    if len(uniq_defs) < 3:
        return []

    # Build directed call graph: caller -> list of (callee, call_lineno_0based)
    adj: dict[str, list[tuple[str, int]]] = {}
    for fname, fnode in uniq_defs.items():
        edges: list[tuple[str, int]] = []
        seen_c: set[str] = set()
        for sub in ast.walk(fnode):
            if isinstance(sub, ast.Call):
                callee = None
                if isinstance(sub.func, ast.Name):
                    callee = sub.func.id
                elif isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name) and sub.func.value.id in ("self", "cls"):
                    callee = sub.func.attr
                if callee and callee != fname and callee in uniq_defs and callee not in seen_c:
                    seen_c.add(callee)
                    edges.append((callee, max(0, int(sub.lineno) - 1)))
        if edges:
            adj[fname] = edges

    # DFS to find genuine non-cyclic 2..4 hop call chains with distinct line positions
    chains: list[dict[str, Any]] = []
    for start in sorted(adj.keys()):
        stack: list[tuple[list[str], list[int]]] = [([start], [])]
        while stack:
            path, call_lines = stack.pop()
            if len(path) >= min_hops + 1:
                chains.append({"funcs": list(path), "call_lines": list(call_lines)})
            if len(path) >= max_hops + 1:
                continue
            cur = path[-1]
            for nxt, cln in adj.get(cur, []):
                if nxt not in path:
                    stack.append((path + [nxt], call_lines + [cln]))

    # Prefer longer chains (3-4 hops) whose nodes are well-separated in the file
    good: list[dict[str, Any]] = []
    for ch in chains:
        funcs = ch["funcs"]
        def_lns = [max(0, int(uniq_defs[f].lineno) - 1) for f in funcs]
        if max(def_lns) - min(def_lns) < 25:
            continue
        # Find a concrete leaf statement (return / raise / last body line) in the final callee
        leaf_node = uniq_defs[funcs[-1]]
        leaf_lns = [max(0, int(leaf_node.lineno) - 1)]
        for sub in ast.walk(leaf_node):
            if isinstance(sub, (ast.Raise, ast.Return)):
                ln0 = max(0, int(sub.lineno) - 1)
                if 0 <= ln0 < len(lines) and lines[ln0].strip():
                    leaf_lns.append(ln0)
                    if len(leaf_lns) >= 3:
                        break
        gold = sorted({ln for ln in (def_lns + ch["call_lines"] + leaf_lns) if 0 <= ln < len(lines) and lines[ln].strip()})
        if 3 <= len(gold) <= 18:
            good.append({
                "funcs": funcs,
                "hops": len(funcs) - 1,
                "gold_lines": gold,
                "leaf_text": clean[leaf_lns[-1]].strip()[:90] if leaf_lns else "",
            })
    good.sort(key=lambda x: (-x["hops"], -len(x["gold_lines"])))
    return good


def build_ast_multihop_samples(
    train_pool: list[SpotlightSample],
    *,
    n_samples: int = 320,
    seed: int = 202609,
    held_grams: set[str] | None = None,
) -> list[SpotlightSample]:
    rng = random.Random(seed)
    grams = held_grams or set()
    cands = [
        s for s in train_pool
        if (not s.is_negative)
        and s.domain in ("squeez_read_file", "commit_code_loc", "codesearchnet", "utility_rebench_v21", "utility_swesmith")
        and 60 <= len(s.lines) <= 500
    ]
    rng.shuffle(cands)

    out: list[SpotlightSample] = []
    seen_files: set[str] = set()
    for idx, s in enumerate(cands):
        if len(out) >= n_samples:
            break
        fkey = f"{s.source}:{len(s.lines)}"
        if fkey in seen_files:
            continue
        chains = _extract_chains_from_source(s.lines, min_hops=2, max_hops=4)
        if not chains:
            continue
        seen_files.add(fkey)
        ch = chains[0]
        entry_fn = ch["funcs"][0]
        leaf_fn = ch["funcs"][-1]
        hops = ch["hops"]

        # Query names ONLY entry function (and optionally general intent) — NEVER leaks intermediate hop names!
        q_templates = [
            f"Trace the complete {hops}-hop internal call chain starting from `{entry_fn}` down to its leaf helper/return implementation.",
            f"Starting at `{entry_fn}`, locate every internal helper definition and call site along the delegation chain that reaches the final return/error behavior.",
            f"Follow the full call path from `{entry_fn}` through all intermediate helpers to find where the leaf logic (`{leaf_fn}` / final return) is executed.",
        ]
        # Half omit leaf_fn completely (pure forward pointer tracing!); half name entry+leaf (bridge finding!)
        q = rng.choice(q_templates[:2]) if (len(out) % 2 == 0) else q_templates[2]
        cand = SpotlightSample(
            sample_id=f"ast_mhop_{idx:04d}",
            domain="ast_callchain_multihop",
            difficulty="hard",
            source=s.source,
            query=q,
            lines=s.lines,
            gold_lines=ch["gold_lines"],
            is_negative=False,
            meta={"hops": hops, "chain_funcs": ch["funcs"], "orig_domain": s.domain},
        )
        if _passes_clean_check(cand, grams):
            out.append(cand)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract real Python AST 2-4 hop call chains from quarantined train.jsonl")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--heldout-fixture", type=Path, default=None)
    ap.add_argument("--n-samples", type=int, default=320)
    args = ap.parse_args()

    pool = load_jsonl(args.train_jsonl)
    grams = _load_heldout_6grams(args.heldout_fixture if args.heldout_fixture and args.heldout_fixture.is_file() else None)
    samples = build_ast_multihop_samples(pool, n_samples=args.n_samples, held_grams=grams)
    save_jsonl(samples, args.out_jsonl)
    from collections import Counter
    hops_c = Counter((s.meta or {}).get("hops") for s in samples)
    print(f"Extracted {len(samples)} real AST multi-hop call chains -> {args.out_jsonl} | hops={dict(hops_c)}")
    for i, s in enumerate(samples[:3], 1):
        print(f"\n--- AST SPOT-CHECK {i}: {s.sample_id} ({len(s.lines)}L, gold={len(s.gold_lines)}L, chain={(s.meta or {}).get('chain_funcs')}) ---")
        print(f"  Q: {s.query}")
        print("  Gold: " + " | ".join(f"[{g}] {s.lines[g].strip()[:55]}" for g in s.gold_lines[:5]))


if __name__ == "__main__":
    main()
