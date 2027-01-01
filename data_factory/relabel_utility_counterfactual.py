#!/usr/bin/env python3
"""Data Upgrade 2: Strong-Model Counterfactual Utility Relabeling (strictly TRAIN-ONLY).

Refines noisy lexical heuristic labels (`level4_lines` / `level3_lines` / `struct_lines`)
on high-leverage `utility_rebench_v21` & `utility_swesmith` training turns using headless
`pi` (`opencode-go/deepseek-v4.1-flash`, zero tools, isolated session).

Strictly preserves zero-leakage:
  - Operates ONLY on `train.jsonl` (NEVER touches `val_utility_repo_ood` or `val_utility_task_ood`).
  - Prioritizes noisy / dispersed turns (`len(L3)+len(struct) >= 10` or broad heuristic spans)
    spread evenly across distinct training repos (`--max-per-repo`).
  - Resume-safe: skips `sample_id`s already written to `--out-jsonl`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from data_factory.schema import SpotlightSample, load_jsonl

SYSTEM_PROMPT = """You are a senior software engineer auditing line-level evidence labels for a coding-agent context compiler.
For each coding-agent turn, you receive:
- `sample_id`, `source`, `query` (the agent's bug/feature task)
- Numbered tool output lines `[0]` .. `[N-1]`
- Current lexical heuristic tags: `heuristic_l4` (lines matching the final patch), `heuristic_l3` (lexical symbol matches), `heuristic_struct` (enclosing headers).

Apply strict COUNTERFACTUAL ABLATION to produce cleaner, higher-signal labels:
1. `l4_ranges`: inclusive 0-based `[start, end]` ranges strictly INDISPENSABLE to diagnose the root cause or apply the right edit. If these lines were hidden, a strong engineer could NOT make the right move. Preserve genuine edit targets AND rescue missed causal clues (failing assertion, exception/error line, buggy condition/return, critical config/default).
2. `l3_ranges`: inclusive 0-based `[start, end]` ranges of genuinely helpful supporting context directly tied to `l4_ranges` (called helpers, relevant types/constants, trace frames). AGGRESSIVELY PRUNE coincidental lexical symbol collisions (e.g. generic `self`, `config`, `value`, `return`, boilerplate imports, unrelated methods).
3. `struct_lines`: list of individual 0-based line indices for ONLY the immediate enclosing `class`/`def`/`fn` headers of `l4_ranges` (usually 0-5 lines; NEVER dump every signature in the file).
4. `reason`: 1 concise sentence stating what heuristic noise was pruned and/or what missed causal line was rescued.

Output ONLY a raw JSON array of objects with keys:
`[{"sample_id": "...", "l4_ranges": [[s, e], ...], "l3_ranges": [[s, e], ...], "struct_lines": [i, ...], "reason": "..."}]`
No extra commentary outside the JSON array."""


def _compress_indices(idxs: list[int]) -> list[list[int]]:
    if not idxs:
        return []
    s = sorted(set(int(x) for x in idxs))
    out: list[list[int]] = [[s[0], s[0]]]
    for v in s[1:]:
        if v <= out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


def _expand_ranges(ranges: Any, n_lines: int, lines: list[str]) -> set[int]:
    out: set[int] = set()
    if not isinstance(ranges, list):
        return out
    for item in ranges:
        if isinstance(item, int):
            if 0 <= item < n_lines and lines[item].strip():
                out.add(item)
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            try:
                a, b = int(item[0]), int(item[1])
            except (TypeError, ValueError):
                continue
            if a > b:
                a, b = b, a
            a = max(0, a)
            b = min(n_lines - 1, b)
            for i in range(a, b + 1):
                if lines[i].strip():
                    out.add(i)
    return out


def _extract_json_array(text: str) -> list[dict[str, Any]]:
    raw = text.strip()
    # Strip optional markdown code fences
    m = re.search(r"```(?:json)?\s*(\[[\s\S]*\])\s*```", raw)
    if m:
        raw = m.group(1)
    else:
        lo = raw.find("[")
        hi = raw.rfind("]")
        if lo != -1 and hi > lo:
            raw = raw[lo : hi + 1]
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("Expected JSON list")
    return [x for x in parsed if isinstance(x, dict)]


def _select_high_leverage_candidates(
    samples: list[SpotlightSample],
    done_ids: set[str],
    *,
    limit: int,
    max_per_repo: int,
    min_lines: int = 35,
    max_lines: int = 380,
) -> list[SpotlightSample]:
    """Rank utility train turns by heuristic noise/leverage and spread across unique repos."""
    scored: list[tuple[float, SpotlightSample]] = []
    for s in samples:
        if s.sample_id in done_ids:
            continue
        if not s.domain.startswith("utility_") or s.is_negative or not s.gold_lines:
            continue
        n = len(s.lines)
        if n < min_lines or n > max_lines:
            continue
        meta = s.meta or {}
        l4 = meta.get("level4_lines") or []
        l3 = meta.get("level3_lines") or []
        st = meta.get("struct_lines") or []
        ng = len(set(s.gold_lines))
        # High leverage: lots of L3/struct noise relative to L4, or dispersed clusters, or high gold density
        gs = sorted(set(s.gold_lines))
        n_clusters = 1 + sum(1 for a, b in zip(gs, gs[1:]) if b - a >= 6)
        noise_score = (
            1.5 * len(l3)
            + 1.0 * len(st)
            + 4.0 * max(0, n_clusters - 2)
            + (15.0 if ng / max(1, n) >= 0.25 else 0.0)
            + (6.0 if len(l4) == 0 else 0.0)
        )
        scored.append((noise_score, s))

    scored.sort(key=lambda kv: -kv[0])
    chosen: list[SpotlightSample] = []
    repo_cnt: Counter[str] = Counter()
    # Two-pass repo cap: pass 1 enforces max_per_repo; pass 2 fills any remainder
    for cap in (max_per_repo, max_per_repo * 3):
        for _, s in scored:
            if len(chosen) >= limit:
                break
            if any(x.sample_id == s.sample_id for x in chosen):
                continue
            repo = str((s.meta or {}).get("repo") or "unknown")
            if repo_cnt[repo] >= cap:
                continue
            chosen.append(s)
            repo_cnt[repo] += 1
    return chosen


def _build_batch_prompt(batch: list[SpotlightSample]) -> str:
    parts: list[str] = [f"Audit and counterfactually relabel these {len(batch)} turns. Return a JSON array of length {len(batch)}.\n"]
    for idx, s in enumerate(batch, 1):
        meta = s.meta or {}
        l4_r = _compress_indices(meta.get("level4_lines") or [])
        l3_r = _compress_indices(meta.get("level3_lines") or [])
        st_i = sorted(set(int(x) for x in (meta.get("struct_lines") or [])))[:24]
        numbered = "\n".join(f"[{i}] {ln[:220]}" for i, ln in enumerate(s.lines))
        parts.append(
            f"=== TURN {idx} ===\n"
            f"sample_id: {s.sample_id}\n"
            f"source: {s.source}\n"
            f"query: {s.query[:700]}\n"
            f"heuristic_l4: {l4_r}\n"
            f"heuristic_l3: {l3_r}\n"
            f"heuristic_struct: {st_i}\n"
            f"tool_output ({len(s.lines)} lines):\n{numbered}\n"
        )
    return "\n".join(parts)


def _call_pi_batch(
    batch: list[SpotlightSample],
    *,
    pi_bin: str,
    model: str,
    thinking: str,
    timeout_s: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    prompt = _build_batch_prompt(batch)
    cmd = [
        pi_bin,
        "-p",
        "--mode", "json",
        "--model", model,
        "--thinking", thinking,
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
        "--no-mcp",
        "--no-approve",
        "--no-tools",
        "--append-system-prompt", SYSTEM_PROMPT,
        "--",
        prompt,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    last_assistant: dict[str, Any] | None = None
    usage_tot = {"input": 0, "output": 0, "cacheRead": 0}
    for ln in proc.stdout.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            evt = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if evt.get("type") == "message_end":
            msg = evt.get("message") or {}
            if msg.get("role") == "assistant":
                last_assistant = msg
                u = msg.get("usage") or {}
                usage_tot["input"] += int(u.get("input") or 0)
                usage_tot["output"] += int(u.get("output") or 0)
                usage_tot["cacheRead"] += int(u.get("cacheRead") or 0)

    err_msg = str((last_assistant or {}).get("errorMessage") or "")
    stop_reason = str((last_assistant or {}).get("stopReason") or "")
    if proc.returncode != 0 or last_assistant is None or stop_reason == "error" or err_msg:
        low = (err_msg + " " + proc.stderr).lower()
        if any(k in low for k in ("401", "402", "403", "unauthorized", "invalid api key", "quota", "entitlement")):
            raise PermissionError(f"OpenCode Go auth/quota error: {err_msg or proc.stderr[:240]}")
        raise RuntimeError(f"pi failed rc={proc.returncode} stop={stop_reason} err={err_msg or proc.stderr[:240]}")

    text_chunks = [
        str(b.get("text", ""))
        for b in (last_assistant.get("content") or [])
        if isinstance(b, dict) and b.get("type") == "text"
    ]
    full_text = "\n".join(text_chunks).strip()
    items = _extract_json_array(full_text)
    return items, usage_tot


def _apply_relabel(sample: SpotlightSample, item: dict[str, Any]) -> SpotlightSample | None:
    n = len(sample.lines)
    l4 = _expand_ranges(item.get("l4_ranges"), n, sample.lines)
    l3 = _expand_ranges(item.get("l3_ranges"), n, sample.lines) - l4
    st_raw = item.get("struct_lines") or []
    st = {int(i) for i in st_raw if isinstance(i, int) and 0 <= i < n and sample.lines[i].strip()} - l4 - l3
    new_gold = sorted(l4 | l3 | st)

    # Strict sanity checks: must keep >=1 causal core line and never mark >60% of a long file
    if not l4 or not new_gold:
        return None
    if n >= 60 and len(new_gold) > max(70, int(0.60 * n)):
        return None

    meta = dict(sample.meta or {})
    meta["heur_gold_count"] = len(set(sample.gold_lines))
    meta["heur_l4_count"] = len(meta.get("level4_lines") or [])
    meta["heur_l3_count"] = len(meta.get("level3_lines") or [])
    meta["level4_lines"] = sorted(l4)
    meta["level3_lines"] = sorted(l3)
    meta["struct_lines"] = sorted(st)
    meta["counterfactual_cleaned"] = True
    meta["cf_reason"] = str(item.get("reason") or "")[:240]

    return SpotlightSample(
        sample_id=sample.sample_id,
        domain=sample.domain,
        difficulty=sample.difficulty,
        source=sample.source,
        query=sample.query,
        lines=sample.lines,
        gold_lines=new_gold,
        is_negative=False,
        meta=meta,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Counterfactual strong-model relabeling for utility training turns")
    ap.add_argument("--train-jsonl", type=Path, required=True, help="v7_repo_ood_graded/train.jsonl (TRAIN ONLY!)")
    ap.add_argument("--out-jsonl", type=Path, required=True, help="Output resume-safe JSONL of relabeled turns")
    ap.add_argument("--limit", type=int, default=400, help="Number of high-leverage turns to relabel")
    ap.add_argument("--max-per-repo", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--model", default="opencode-go/deepseek-v4.1-flash")
    ap.add_argument("--thinking", default="low")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--spot-check", type=int, default=3, help="Print N before/after samples for human inspection")
    args = ap.parse_args()

    # Safety check: refuse to run on OOD / val / test splits!
    low_name = args.train_jsonl.name.lower()
    if any(tok in low_name for tok in ("val", "ood", "test", "heldout")):
        raise SystemExit(f"REFUSED: relabeling is strictly TRAIN-ONLY, got {args.train_jsonl}")

    pi_bin = shutil.which("pi") or "/usr/local/bin/pi"
    if not os.path.isfile(pi_bin):
        raise SystemExit(f"pi CLI not found at {pi_bin}")

    all_train = load_jsonl(args.train_jsonl)
    done_ids: set[str] = set()
    if args.out_jsonl.is_file():
        for ln in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_ids.add(str(json.loads(ln)["sample_id"]))
                except Exception:
                    pass

    remaining = max(0, args.limit - len(done_ids))
    if remaining == 0:
        print(f"Already have {len(done_ids)} relabeled samples in {args.out_jsonl}; nothing to do.")
        return

    cands = _select_high_leverage_candidates(
        all_train, done_ids, limit=remaining, max_per_repo=args.max_per_repo,
    )
    print(
        f"Selected {len(cands)} high-leverage utility turns across "
        f"{len({(s.meta or {}).get('repo') for s in cands})} unique repos "
        f"(already_done={len(done_ids)}, batch={args.batch_size}, workers={args.concurrency})",
        flush=True,
    )
    batches = [cands[i : i + args.batch_size] for i in range(0, len(cands), args.batch_size)]

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n_ok = 0
    n_rej = 0
    n_err = 0
    heur_tot = 0
    cf_tot = 0
    tok_in = 0
    tok_out = 0
    tok_cache = 0
    spot_samples: list[tuple[SpotlightSample, SpotlightSample]] = []

    def _run_one(b: list[SpotlightSample]) -> tuple[list[SpotlightSample], list[dict[str, Any]], dict[str, int]]:
        items, usage = _call_pi_batch(
            b, pi_bin=pi_bin, model=args.model, thinking=args.thinking, timeout_s=args.timeout,
        )
        return b, items, usage

    with args.out_jsonl.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(_run_one, b) for b in batches]
            for bi, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                try:
                    batch, items, usage = fut.result()
                except PermissionError as pe:
                    print(f"[FATAL AUTH/QUOTA] {pe}", file=sys.stderr, flush=True)
                    raise SystemExit(2)
                except Exception as e:
                    n_err += 1
                    print(f"[warn] batch {bi}/{len(batches)} failed: {e}", file=sys.stderr, flush=True)
                    continue

                tok_in += usage["input"]
                tok_out += usage["output"]
                tok_cache += usage["cacheRead"]
                by_id = {str(it.get("sample_id") or ""): it for it in items}
                for s in batch:
                    it = by_id.get(s.sample_id)
                    if not it:
                        n_rej += 1
                        continue
                    cleaned = _apply_relabel(s, it)
                    if cleaned is None:
                        n_rej += 1
                        continue
                    fout.write(cleaned.to_json() + "\n")
                    n_ok += 1
                    heur_tot += len(set(s.gold_lines))
                    cf_tot += len(cleaned.gold_lines)
                    if len(spot_samples) < args.spot_check:
                        spot_samples.append((s, cleaned))
                fout.flush()
                if bi % 5 == 0 or bi == len(batches):
                    print(
                        f"  [batch {bi}/{len(batches)}] ok={n_ok} rej={n_rej} err={n_err} "
                        f"avg_gold: {heur_tot/max(1,n_ok):.1f} -> {cf_tot/max(1,n_ok):.1f} "
                        f"tok(in={tok_in}, out={tok_out}, cache={tok_cache}) elapsed={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

    print(
        f"\nDONE relabeling: ok={n_ok} rej={n_rej} err={n_err} | "
        f"avg_gold {heur_tot/max(1,n_ok):.1f} -> {cf_tot/max(1,n_ok):.1f} | "
        f"elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    for idx, (old_s, new_s) in enumerate(spot_samples, 1):
        om, nm = old_s.meta or {}, new_s.meta or {}
        old_g, new_g = set(old_s.gold_lines), set(new_s.gold_lines)
        pruned = sorted(old_g - new_g)
        added = sorted(new_g - old_g)
        print(f"\n--- SPOT-CHECK {idx}: {old_s.sample_id} ({om.get('repo')}, {len(old_s.lines)}L) ---")
        print(f"  Query:   {old_s.query[:160]}")
        print(f"  Before:  gold={len(old_g)} (L4={len(om.get('level4_lines') or [])}, L3={len(om.get('level3_lines') or [])}, ST={len(om.get('struct_lines') or [])})")
        print(f"  After:   gold={len(new_g)} (L4={len(nm.get('level4_lines') or [])}, L3={len(nm.get('level3_lines') or [])}, ST={len(nm.get('struct_lines') or [])})")
        print(f"  Reason:  {nm.get('cf_reason')}")
        if pruned:
            print(f"  Pruned ({len(pruned)}L) e.g.: " + " | ".join(f"[{i}] {old_s.lines[i].strip()[:60]}" for i in pruned[:3]))
        if added:
            print(f"  Added  ({len(added)}L) e.g.: " + " | ".join(f"[{i}] {old_s.lines[i].strip()[:60]}" for i in added[:3]))


if __name__ == "__main__":
    main()
