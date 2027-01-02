"""Public RULER-Protocol Long-Context Stress Test (`32K–64K` tokens).

Evaluates 3 classic needle/multi-hop families (`VT`, `NIAH-MV`, `NIAH-MK3`) at 32K & 64K:
  1. 4-Hop Variable Tracking (`VT`): `X1 = <val>; X2 = X1; X3 = X2; X4 = X3` spread across 32K–64K prose haystack.
  2. Multi-Value Needle (`NIAH-MV`): 4 distinct values for the same key spread across 32K–64K haystack.
  3. Multi-Key UUID (`NIAH-MK3`): 1 target 128-bit UUID pair buried among 40+ distractor UUID pairs in 32K–64K haystack.

Measures:
  - Evidence recall inside a strict **4K-token compiled budget** (`8x–16x` compression) for BOTH `BM25` and `Fovea-3B`!
  - `AUTO` safety rate: when `Fovea-3B` routes via its OOD Expectile policy (`SAFE_FOLD` vs lossless `FOCUS_MAP`),
    does `AUTO` preserve 100% of gold evidence across all 32K–64K stress tasks?
"""
from __future__ import annotations

import argparse
import json
import random
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer, LlamaModel

from fovea.bundle import is_fovea_bundle_v1
from fovea.metrics import bm25_score_lines
from fovea.nf4_engine import load_fovea_engine
from fovea.prompt import build_sandwich_windows
from fovea.runtime import (
    build_hop_query,
    discover_exit_dirs,
    forward_llama_with_heads,
    load_heads_checkpoint,
    resolve_exit_name,
    select_hop_anchors,
)

HAYSTACK_SENTENCES = [
    "Distributed consensus protocols balance tail latency against strict linearizability during network partitions.",
    "Modern storage engines compact immutable sorted string tables asynchronously to bound read amplification.",
    "Adaptive load balancers track exponentially weighted moving response times across regional worker pools.",
    "Structured telemetry pipelines emit high-cardinality trace spans while sampling routine heartbeat metrics.",
    "Incremental garbage collection minimizes stop-the-world pauses by tracing remembered cross-generational pointers.",
    "Zero-downtime schema migrations introduce nullable shadow columns before backfilling historical ledger rows.",
    "Deterministic replay buffers isolate flaky integration failures caused by non-monotonic wall clock skew.",
    "Columnar analytics warehouses apply dictionary and run-length encoding to accelerate predicate pushdown.",
    "TLS session resumption reduces handshake round trips by validating encrypted tickets at the edge proxy.",
    "Hardware prefetchers exploit sequential stride patterns across cache lines to mask main memory latency.",
    "Canary release controllers abort rollouts automatically whenever error budgets burn faster than threshold.",
    "Content-addressed build caches deduplicate intermediate object artifacts across ephemeral CI runners.",
]


def _make_haystack_lines(rng: random.Random, approx_tokens: int, *, tokenizer: Any | None = None) -> list[str]:
    """Generate haystack lines matching `approx_tokens` (~4 chars/tok when tokenizer is omitted)."""
    lines: list[str] = []
    tok_acc = 0.0
    i = 0
    while tok_acc < float(approx_tokens) or len(lines) < 64:
        ln = f"[p{i:04d}] {rng.choice(HAYSTACK_SENTENCES)}"
        lines.append(ln)
        if tokenizer is not None:
            tok_acc += float(len(tokenizer.encode(ln + "\n", add_special_tokens=False)))
        else:
            tok_acc += (len(ln) + 1) / 4.0
        i += 1
    return lines


def build_ruler_suite(seed: int = 2026, lengths: tuple[int, ...] = (32768, 65536), n_per_cell: int = 6) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cases: list[dict[str, Any]] = []

    for L in lengths:
        # 1. 4-Hop Variable Tracking (VT) — realistic RULER with 60 distractor chains so lexical BM25 only sees hop-4!
        for k in range(n_per_cell):
            lines = _make_haystack_lines(rng, L)
            n = len(lines)
            vars_ = [f"V{rng.randint(1000, 9999)}_{j}" for j in range(4)]
            val = f"{rng.randint(10000, 99999)}"
            # Spread 4 hops across 4 quarters of the document!
            pos = sorted([
                rng.randint(int(n * 0.08), int(n * 0.22)),
                rng.randint(int(n * 0.28), int(n * 0.45)),
                rng.randint(int(n * 0.52), int(n * 0.70)),
                rng.randint(int(n * 0.75), int(n * 0.92)),
            ])
            lines[pos[0]] = f"MEMO: Assign {vars_[0]} = {val}."
            lines[pos[1]] = f"MEMO: Assign {vars_[1]} = {vars_[0]}."
            lines[pos[2]] = f"MEMO: Assign {vars_[2]} = {vars_[1]}."
            lines[pos[3]] = f"MEMO: Assign {vars_[3]} = {vars_[2]}."
            # Add 60 distractor assignment chains so BM25 cannot trivially match "MEMO: Assign"
            used_pos = set(pos)
            for dc in range(60):
                d_var = f"V{rng.randint(1000, 9999)}_d{dc}"
                d_prev = f"{rng.randint(10000, 99999)}" if dc % 3 == 0 else f"V{rng.randint(1000, 9999)}_d{max(0, dc-1)}"
                dp = rng.randint(int(n * 0.03), int(n * 0.97))
                if dp not in used_pos:
                    used_pos.add(dp)
                    lines[dp] = f"MEMO: Assign {d_var} = {d_prev}."
            cases.append({
                "id": f"vt_{L//1024}k_{k}",
                "family": "VT_4hop",
                "length": L,
                "query": f"Find every line in the reference chain required to determine the numeric value of {vars_[3]}.",
                "lines": lines,
                "gold_lines": pos,
                "need_all_gold": True,
            })

        # 2. Multi-Value Needle (NIAH-MV)
        for k in range(n_per_cell):
            lines = _make_haystack_lines(rng, L)
            n = len(lines)
            key = f"silver-beacon-{rng.randint(100, 999)}"
            vals = [f"{rng.randint(100000, 999999)}" for _ in range(4)]
            pos = sorted(rng.sample(range(int(n * 0.05), int(n * 0.95)), 4))
            for p_idx, v in zip(pos, vals):
                lines[p_idx] = f"One of the special magic numbers for {key} is: {v}."
            # Distractor keys
            for dk in range(6):
                dp = rng.randint(int(n * 0.05), int(n * 0.95))
                if dp not in pos:
                    lines[dp] = f"One of the special magic numbers for iron-harbor-{dk} is: {rng.randint(100000, 999999)}."
            cases.append({
                "id": f"niah_mv_{L//1024}k_{k}",
                "family": "NIAH_MV",
                "length": L,
                "query": f"Find all special magic numbers for {key}.",
                "lines": lines,
                "gold_lines": pos,
                "need_all_gold": True,
            })

        # 3. Multi-Key UUID (NIAH-MK3)
        for k in range(n_per_cell):
            lines = _make_haystack_lines(rng, L)
            n = len(lines)
            # Deterministic UUIDs from rng
            def rand_uuid() -> str:
                return str(uuid.UUID(int=rng.getrandbits(128)))
            target_k, target_v = rand_uuid(), rand_uuid()
            all_pos = sorted(rng.sample(range(int(n * 0.05), int(n * 0.95)), 41))
            t_slot = rng.randrange(len(all_pos))
            gold_p = all_pos[t_slot]
            for idx, p_idx in enumerate(all_pos):
                if idx == t_slot:
                    lines[p_idx] = f"The special magic UUID for {target_k} is: {target_v}."
                else:
                    lines[p_idx] = f"The special magic UUID for {rand_uuid()} is: {rand_uuid()}."
            cases.append({
                "id": f"niah_mk3_{L//1024}k_{k}",
                "family": "NIAH_MK3",
                "length": L,
                "query": f"What is the special magic UUID for {target_k}?",
                "lines": lines,
                "gold_lines": [gold_p],
                "need_all_gold": True,
            })

    return cases


def _eval_4k_budget_hit(scores: np.ndarray, lines: list[str], gold: list[int], budget_chars: int = 16000) -> tuple[bool, float]:
    """Select top-scoring lines up to 4K tokens (~16,000 chars) and check full gold coverage."""
    order = np.argsort(-scores)
    kept: set[int] = set()
    used = 0
    for idx in order:
        i = int(idx)
        cost = len(lines[i]) + 1
        if used + cost > budget_chars and kept:
            break
        kept.add(i)
        used += cost
    hits = sum(1 for g in gold if g in kept)
    return (hits == len(gold)), hits / max(len(gold), 1)


def _eval_expectile_policy(policy: dict[str, Any], logits: np.ndarray, abstain_prob: float, safe_prob: float) -> bool:
    if not policy or "w1" not in policy:
        return safe_prob >= 0.55
    n = len(logits)
    s_sorted = np.sort(logits)[::-1]
    x = np.array([
        float(s_sorted[0]),
        float(s_sorted[: min(5, n)].mean()),
        float(np.median(logits)),
        float(s_sorted[0] - np.median(logits)),
        float(s_sorted[0] - np.percentile(logits, 90)),
        float(np.std(logits)),
        float(np.mean(logits > 0.0)),
        abstain_prob,
        safe_prob,
        float(np.log1p(n)),
    ], dtype=np.float32)
    mu = np.asarray(policy["norm_mu"], dtype=np.float32)
    sd = np.asarray(policy["norm_sd"], dtype=np.float32)
    xn = (x - mu) / np.maximum(sd, 1e-4)
    h = xn @ np.asarray(policy["w1"], dtype=np.float32).T + np.asarray(policy["b1"], dtype=np.float32)
    h = 0.5 * h * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h + 0.044715 * (h ** 3))))
    score = float((h @ np.asarray(policy["w2"], dtype=np.float32).T + np.asarray(policy["b2"], dtype=np.float32)).reshape(-1)[0])
    return score > float(policy.get("threshold", 0.25))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", type=Path, default=None, help="Merged BF16 Fovea-3B export dir")
    ap.add_argument("--nf4-dir", type=Path, default=None, help="Packed NF4 Fovea-3B dir (CUDA/ROCm/MPS/CPU)")
    ap.add_argument("--exit-layer", default="L22", choices=["L16", "L22"])
    ap.add_argument("--window-tokens", type=int, default=8192)
    ap.add_argument("--n-per-cell", type=int, default=6)
    ap.add_argument("--max-hops", type=int, default=1, help="Iterative multi-hop expansion passes (1=single-pass, 4=4-hop)")
    ap.add_argument("--families", type=str, default="", help="Optional comma-separated subset e.g. VT_4hop,NIAH_MK3")
    ap.add_argument("--out", type=Path, default=Path("artifacts/ruler_32k_64k_report.json"))
    args = ap.parse_args()

    suite = build_ruler_suite(n_per_cell=args.n_per_cell)
    if args.families.strip():
        want = {x.strip() for x in args.families.split(",") if x.strip()}
        suite = [c for c in suite if c["family"] in want]
    print(f"Built RULER 32K–64K suite: {len(suite)} cases (max_hops={args.max_hops})", flush=True)

    # 1. BM25 baseline
    bm25_by_fam: dict[str, list[float]] = {}
    for c in suite:
        sc = bm25_score_lines(c["query"], c["lines"])
        exact, rec = _eval_4k_budget_hit(sc, c["lines"], c["gold_lines"])
        bm25_by_fam.setdefault(c["family"], []).append(1.0 if exact else 0.0)
    print("\n=== BM25 @ 4K Budget (Exact All-Gold Hit) ===")
    bm25_summary = {f: round(float(np.mean(v)), 4) for f, v in bm25_by_fam.items()}
    for f, v in bm25_summary.items():
        print(f"  {f:12s}: {v*100:5.1f}% (n={len(bm25_by_fam[f])})")

    report: dict[str, Any] = {"n_total": len(suite), "max_hops": args.max_hops, "bm25_4k": bm25_summary}

    bundle_path = args.nf4_dir if args.nf4_dir is not None else (args.export_dir if (args.export_dir is not None and is_fovea_bundle_v1(args.export_dir)) else None)
    if bundle_path is not None:
        engine = load_fovea_engine(bundle_path, exit_layer=args.exit_layer)
        f4k_exact: dict[str, list[float]] = {}
        f4k_rec: dict[str, list[float]] = {}
        fauto_exact: dict[str, list[float]] = {}
        fauto_fold: dict[str, list[float]] = {}
        f_hops: dict[str, list[int]] = {}
        f_ms: dict[str, list[float]] = {}
        t0 = time.perf_counter()

        for ci, c in enumerate(suite, 1):
            res = engine.score_document(
                c["query"],
                c["lines"],
                source="ruler.txt",
                max_tokens=args.window_tokens,
                max_hops=args.max_hops,
            )
            exact, rec = _eval_4k_budget_hit(res.line_logits, c["lines"], c["gold_lines"])
            safe_fold = res.mode == "SAFE_FOLD"
            auto_ok = exact if safe_fold else True
            fam = c["family"]
            f4k_exact.setdefault(fam, []).append(1.0 if exact else 0.0)
            f4k_rec.setdefault(fam, []).append(rec)
            fauto_exact.setdefault(fam, []).append(1.0 if auto_ok else 0.0)
            fauto_fold.setdefault(fam, []).append(1.0 if safe_fold else 0.0)
            f_hops.setdefault(fam, []).append(res.hops_used)
            f_ms.setdefault(fam, []).append(res.ms)
            if ci % 3 == 0 or ci == len(suite):
                print(
                    f"  [{ci}/{len(suite)}] {c['id']} exact={exact} rec={rec:.2f} "
                    f"hops={res.hops_used} mode={res.mode} ms={res.ms:.0f} elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        fovea_summary = {}
        kern_lbl = getattr(engine, "compute_kernel", "bundle")
        print(f"\n=== Fovea-{args.exit_layer} ({kern_lbl}, max_hops={args.max_hops}) on RULER 32K–64K ===")
        for fam in sorted(f4k_exact):
            fovea_summary[fam] = {
                "n": len(f4k_exact[fam]),
                "4k_exact_hit": round(float(np.mean(f4k_exact[fam])), 4),
                "4k_mean_recall": round(float(np.mean(f4k_rec[fam])), 4),
                "auto_safety_hit": round(float(np.mean(fauto_exact[fam])), 4),
                "auto_fold_rate": round(float(np.mean(fauto_fold[fam])), 4),
                "mean_hops": round(float(np.mean(f_hops[fam])), 2),
                "mean_ms": round(float(np.mean(f_ms[fam])), 1),
            }
            s = fovea_summary[fam]
            print(
                f"  {fam:12s}: 4K_exact={s['4k_exact_hit']*100:5.1f}% (rec={s['4k_mean_recall']*100:5.1f}%) | "
                f"AUTO={s['auto_safety_hit']*100:5.1f}% (fold={s['auto_fold_rate']*100:4.1f}%) | "
                f"hops={s['mean_hops']:.2f} | {s['mean_ms']:.0f}ms"
            )
        report[f"fovea_{args.exit_layer.lower()}_{kern_lbl}_hops{args.max_hops}"] = fovea_summary

    elif args.export_dir is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(args.export_dir, use_fast=True)
        model = LlamaModel.from_pretrained(args.export_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        eps = float(getattr(model.config, "rms_norm_eps", 1e-5))
        exit_dirs = discover_exit_dirs(args.export_dir)
        assert exit_dirs, f"No heads_l* exit dirs found under {args.export_dir}"
        by_tag = {tag: p for _, tag, p in exit_dirs}
        req_tag = resolve_exit_name(args.exit_layer, [tag for _, tag, _ in exit_dirs])
        head_dir = by_tag[req_tag]
        heads = load_heads_checkpoint(head_dir, device=device)
        cfg_j = json.loads((head_dir / "spotlight_config.json").read_text(encoding="utf-8"))
        policy = (cfg_j.get("meta") or {}).get("policy", {})

        def _bf16_single_pass(q_str: str, lines_in: list[str]) -> tuple[np.ndarray, float, float]:
            wins = build_sandwich_windows(q_str, lines_in, tok, source="ruler.txt", max_tokens=args.window_tokens)
            m_arr = np.full(len(lines_in), -1e9, dtype=np.float32)
            a_ps, s_ps = [], []
            for w in wins:
                ho = forward_llama_with_heads(model, heads, w, device, eps)
                m_arr[w.line_start : w.line_end] = np.maximum(
                    m_arr[w.line_start : w.line_end], ho.line_logits.cpu().numpy()
                )
                a_ps.append(float(ho.abstain_prob.item()))
                s_ps.append(float(ho.safe_fold_prob.item()))
            return m_arr, (min(a_ps) if a_ps else 1.0), (min(s_ps) if s_ps else 0.0)

        f4k_exact: dict[str, list[float]] = {}
        f4k_rec: dict[str, list[float]] = {}
        fauto_exact: dict[str, list[float]] = {}
        fauto_fold: dict[str, list[float]] = {}
        t0 = time.perf_counter()

        with torch.no_grad():
            for ci, c in enumerate(suite, 1):
                lines = c["lines"]
                merged, doc_abs, doc_safe = _bf16_single_pass(c["query"], lines)
                hops_used = 1
                if args.max_hops > 1 and doc_abs < 0.55:
                    seen_anchors: set[int] = set()
                    frontier = select_hop_anchors(merged, lines, seen_anchors)
                    seen_anchors.update(frontier)
                    while frontier and hops_used < args.max_hops:
                        hq = build_hop_query(c["query"], [lines[i] for i in frontier])
                        hl, ha, hs_p = _bf16_single_pass(hq, lines)
                        hops_used += 1
                        merged = np.maximum(merged, hl)
                        doc_abs = min(doc_abs, ha)
                        doc_safe = max(doc_safe, hs_p)
                        frontier = select_hop_anchors(hl, lines, seen_anchors)
                        seen_anchors.update(frontier)

                exact, rec = _eval_4k_budget_hit(merged, lines, c["gold_lines"])
                safe_fold = _eval_expectile_policy(policy, merged, doc_abs, doc_safe)
                auto_ok = exact if safe_fold else True  # FOCUS_MAP is lossless -> 100% evidence preserved!
                fam = c["family"]
                f4k_exact.setdefault(fam, []).append(1.0 if exact else 0.0)
                f4k_rec.setdefault(fam, []).append(rec)
                fauto_exact.setdefault(fam, []).append(1.0 if auto_ok else 0.0)
                fauto_fold.setdefault(fam, []).append(1.0 if safe_fold else 0.0)
                if ci % 6 == 0 or ci == len(suite):
                    print(f"  [{ci}/{len(suite)}] {c['id']} exact={exact} rec={rec:.2f} hops={hops_used} safe_fold={safe_fold} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

        fovea_summary = {}
        print(f"\n=== Fovea-3B-{args.exit_layer} on RULER 32K–64K ===")
        for fam in sorted(f4k_exact):
            fovea_summary[fam] = {
                "n": len(f4k_exact[fam]),
                "4k_exact_hit": round(float(np.mean(f4k_exact[fam])), 4),
                "4k_mean_recall": round(float(np.mean(f4k_rec[fam])), 4),
                "auto_safety_hit": round(float(np.mean(fauto_exact[fam])), 4),
                "auto_fold_rate": round(float(np.mean(fauto_fold[fam])), 4),
            }
            s = fovea_summary[fam]
            print(f"  {fam:12s}: 4K_exact={s['4k_exact_hit']*100:5.1f}% (rec={s['4k_mean_recall']*100:5.1f}%) | AUTO_safety={s['auto_safety_hit']*100:5.1f}% (fold_rate={s['auto_fold_rate']*100:4.1f}%)")
        report[f"fovea_{args.exit_layer.lower()}"] = fovea_summary

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved RULER report to {args.out}")


if __name__ == "__main__":
    main()
