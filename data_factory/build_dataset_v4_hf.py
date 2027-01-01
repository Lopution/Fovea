"""Build Fovea-3B v4_hf: 100% Public Human-Authored, Zero-Leakage Multi-Domain Dataset.

Strict Zero-Leakage Contract:
  - 100% sourced from public HuggingFace datasets (`train` split -> train/val; official `validation`
    split or strict commit-hash holdout -> `val_ood.jsonl`).
  - Zero local repo/config files and zero LongBench-v2 / RULER evaluation templates.
  - Runs directly on Colab G4 (multi-Gbps HF streaming) in ~60-90 seconds.

13 Balanced Domains (~6,400 train + ~600 official-validation val_ood):
  Code & Agent (52%):
    1. commit_code_loc    (bigcode/commitpackft, 8 langs: py/go/rs/ts/dart/cpp/java/sh)
    2. commit_diff_review (bigcode/commitpackft, multi-file unified PR diffs, 8 langs)
    3. commit_multifile   (bigcode/commitpackft, 4-6 file 450-1350L long repo bundles, 8 langs)
    4. multilang_explore  (bigcode/commitpackft, broad structural whole-file reads, 8 langs, NEVER ABSTAIN)
    5. codesearchnet      (sentence-transformers/codesearchnet, real docstrings packed into modules)
    6. commit_path_find   (bigcode/commitpackft, real GitHub file trees + real commit descriptions)
  General Long-Context, Multi-Hop, Tables, Chinese & Dialogue (48%):
    7. hotpot_multihop    (hotpotqa/hotpot_qa distractor, exact supporting_facts sentences)
    8. musique_multihop   (dgslibisey/MuSiQue, 2-4 hop + official answerable=False hard negs)
    9. qasper_paper       (allenai/qasper parquet, full NLP papers + exact evidence + unanswerable)
   10. squad_v2_long      (rajpurkar/squad_v2, packed long docs + 50% official adversarial unanswerables)
   11. cmrc2018_zh        (hfl/cmrc2018, packed long Chinese articles + real human Chinese QA)
   12. tatqa_table        (next-tat/TAT-QA parquet, real financial Markdown tables + paragraphs)
   13. dialogsum_hist     (knkarthick/dialogsum, multi-dialogue long conversation retrieval)
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from datasets import load_dataset  # type: ignore[import-not-found]
except ImportError:  # Allow importing pure helpers / `--help` in inference-only envs
    load_dataset = None  # type: ignore[assignment]

from data_factory.schema import SpotlightSample, save_jsonl

# Optional contamination guard substrings (extend via env/config if evaluating private repos)
HARD_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = ()

DECL_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "python": [re.compile(r"^(?:class|def|async\s+def)\s+[A-Za-z_]\w*"), re.compile(r"^\s{4}(?:def|async\s+def)\s+[A-Za-z_]\w*")],
    "go": [re.compile(r"^type\s+[A-Za-z_]\w*\s+(?:struct|interface)\b"), re.compile(r"^func\s+(?:\([^)]*\)\s*)?[A-Za-z_]\w*\s*\(")],
    "rust": [re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|impl)\s+[A-Za-z_]\w*"), re.compile(r"^\s{0,4}(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+[A-Za-z_]\w*")],
    "typescript": [re.compile(r"^(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(?:class|interface|type|enum)\s+[A-Za-z_]\w*"), re.compile(r"^\s{0,4}(?:export\s+)?(?:async\s+)?function\s+[A-Za-z_]\w*")],
    "dart": [re.compile(r"^(?:abstract\s+|base\s+|final\s+|sealed\s+|mixin\s+)?(?:class|enum|mixin|extension)\s+[A-Z]\w*"), re.compile(r"^\s{2}(?:static\s+|Future<[^>]+>\s+|void\s+|bool\s+|int\s+|double\s+|String\s+|Widget\s+|[\w<>?]+\s+)+[_a-zA-Z]\w*\s*\([^;]*\{")],
    "c++": [re.compile(r"^(?:class|struct|enum|namespace)\s+[A-Za-z_]\w*"), re.compile(r"^(?:static\s+|inline\s+|virtual\s+|extern\s+|const\s+)*[\w:<>*&\s]+\s+[A-Za-z_]\w*\s*\([^;]*\)\s*(?:const\s*)?\{")],
    "java": [re.compile(r"^\s*(?:public|private|protected)?\s*(?:abstract\s+|final\s+|static\s+)*(?:class|interface|enum|record)\s+[A-Za-z_]\w*"), re.compile(r"^\s{2,6}(?:public|private|protected)\s+(?:static\s+|final\s+|synchronized\s+)*[\w<>?\[\]]+\s+[a-zA-Z_]\w*\s*\([^;]*\{")],
    "shell": [re.compile(r"^(?:function\s+)?[A-Za-z_]\w*\s*\(\s*\)\s*\{?")],
}

ZH_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；\n])")
EN_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _is_ood_hash(key: str, mod: int = 10) -> bool:
    return int(hashlib.md5(key.encode("utf-8", errors="ignore")).hexdigest()[:8], 16) % mod == 0


def _passes_clean_check(s: SpotlightSample, heldout_6grams: set[str]) -> bool:
    if len(s.lines) < 3 or not s.query.strip():
        return False
    if not s.is_negative and not s.gold_lines:
        return False
    if s.is_negative and s.gold_lines:
        return False
    if any(g < 0 or g >= len(s.lines) for g in s.gold_lines):
        return False
    max_gold = max(90, int(len(s.lines) * (0.90 if len(s.lines) <= 20 else 0.78)))
    if not s.is_negative and len(s.gold_lines) > max_gold:
        return False
    low = (s.query + "\n" + s.source + "\n" + "\n".join(s.lines[:40])).lower()
    if any(b in low for b in HARD_FORBIDDEN_SUBSTRINGS):
        return False
    if heldout_6grams:
        toks = re.findall(r"[A-Za-z0-9_]{3,}", low)
        if len(toks) >= 6:
            for i in range(0, min(len(toks) - 5, 120), 4):
                if " ".join(toks[i : i + 6]) in heldout_6grams:
                    return False
    return True


def _load_heldout_6grams(heldout_path: Path | None = None) -> set[str]:
    grams: set[str] = set()
    if heldout_path is None or not heldout_path.is_file():
        return grams
    for ln in heldout_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        o = json.loads(ln)
        for text in (o.get("task", ""), o.get("question", ""), "\n".join(o.get("lines", [])[:60])):
            toks = re.findall(r"[A-Za-z0-9_]{3,}", text.lower())
            for i in range(0, max(0, len(toks) - 5), 2):
                grams.add(" ".join(toks[i : i + 6]))
    return grams


def _diff_changed_old_lines(old_lines: list[str], new_lines: list[str]) -> list[int]:
    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    gold: set[int] = set()
    n = len(old_lines)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "delete"):
            for i in range(i1, i2):
                if 0 <= i < n:
                    gold.add(i)
        elif tag == "insert":
            # Anchor insertion point to surrounding old lines
            for i in (i1 - 1, i1):
                if 0 <= i < n:
                    gold.add(i)
    return sorted(gold)


def _extract_skeleton(lang: str, lines: list[str], max_gold: int = 24) -> list[int]:
    pats = DECL_PATTERNS.get(lang, [])
    gold: list[int] = []
    for i, ln in enumerate(lines):
        if any(p.match(ln) for p in pats):
            gold.append(i)
            if i + 1 < len(lines) and len(lines[i + 1].strip()) > 3:
                gold.append(i + 1)
    if len(gold) > max_gold:
        step = len(gold) / max_gold
        gold = [gold[int(k * step)] for k in range(max_gold)]
    return sorted(set(gold))


TRIVIAL_COMMIT_RE = re.compile(
    r"^(?:merge\b|wip\b|typo\b|bump\b|fmt\b|format\b|lint\b|update readme|initial commit|first commit|release\s+v?\d|minor\s+(?:fix|changes?|updates?)$|fix\s+(?:bug|bugs|issue|typo|lint|build|ci)$|cleanup$|refactor(?:ing)?$)",
    re.IGNORECASE,
)


def build_commitpack_domains(
    rng: random.Random,
    *,
    per_lang_pool: int = 240,
    n_loc_per_lang: int = 100,
    n_diff_per_lang: int = 56,
    n_multi_per_lang: int = 56,
    n_explore_per_lang: int = 64,
    n_path_total: int = 320,
) -> tuple[list[SpotlightSample], list[SpotlightSample]]:
    langs = ["python", "go", "rust", "typescript", "dart", "c++", "java", "shell"]
    train_out: list[SpotlightSample] = []
    ood_out: list[SpotlightSample] = []

    all_paths_tr: list[tuple[str, str]] = []
    all_paths_oo: list[tuple[str, str]] = []

    for lang in langs:
        t0 = time.perf_counter()
        url = f"hf://datasets/bigcode/commitpack/data/{lang}/{lang}-0001.jsonl"
        ds = load_dataset("json", data_files=url, split="train", streaming=True)
        pool_tr: list[dict[str, Any]] = []
        pool_oo: list[dict[str, Any]] = []
        ood_cap = max(36, per_lang_pool // 5)

        for row in ds:
            old_c = str(row.get("old_contents") or "")
            new_c = str(row.get("new_contents") or "")
            subj = " ".join(str(row.get("subject") or "").strip().split())
            msg = " ".join(str(row.get("message") or "").strip().split())
            fpath = str(row.get("old_file") or row.get("new_file") or f"src/file.{lang}").strip()
            cid = str(row.get("commit") or "")
            repo_key = str(row.get("repos") or cid or fpath)
            if len(subj) < 18 or TRIVIAL_COMMIT_RE.match(subj) or old_c == new_c:
                continue
            old_lines = old_c.splitlines()
            new_lines = new_c.splitlines()
            if not (65 <= len(old_lines) <= 650):
                continue
            if max((len(x) for x in old_lines[:40]), default=0) > 320:
                continue
            gold_old = _diff_changed_old_lines(old_lines, new_lines)
            if not (1 <= len(gold_old) <= 28):
                continue

            q_text = subj if len(subj) >= 42 or len(msg) <= len(subj) + 12 else msg[:260]
            rec = {
                "cid": cid,
                "repo": repo_key,
                "lang": lang,
                "file": fpath,
                "old_lines": old_lines,
                "new_lines": new_lines,
                "gold_old": gold_old,
                "query": q_text,
            }
            if _is_ood_hash(repo_key, mod=7):
                if len(pool_oo) < ood_cap:
                    pool_oo.append(rec)
            else:
                if len(pool_tr) < per_lang_pool:
                    pool_tr.append(rec)
            if len(pool_tr) >= per_lang_pool and len(pool_oo) >= ood_cap:
                break

        # Also harvest clean 120-650L files from `bigcode/the-stack-smol-xl` for rich 8-language exploratory reads!
        st_url = f"hf://datasets/bigcode/the-stack-smol-xl/data/{lang}/data.json"
        st_tr: list[tuple[str, list[str]]] = []
        st_oo: list[tuple[str, list[str]]] = []
        try:
            sds = load_dataset("json", data_files=st_url, split="train", streaming=True)
            for srow in sds:
                sc = str(srow.get("content") or "")
                sp = str(srow.get("path") or f"src/mod.{lang}")
                srepo = str(srow.get("repository_name") or sp)
                sl = sc.splitlines()
                if not (120 <= len(sl) <= 650):
                    continue
                if max((len(x) for x in sl[:40]), default=0) > 320:
                    continue
                if len(_extract_skeleton(lang, sl)) < 4:
                    continue
                if _is_ood_hash(srepo, mod=7):
                    if len(st_oo) < 18:
                        st_oo.append((sp, sl))
                else:
                    if len(st_tr) < 90:
                        st_tr.append((sp, sl))
                if len(st_tr) >= 90 and len(st_oo) >= 18:
                    break
        except Exception:
            pass

        print(
            f"  [commitpack+stack/{lang:10s}] cp_tr={len(pool_tr)} cp_oo={len(pool_oo)} "
            f"stack_tr={len(st_tr)} stack_oo={len(st_oo)} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        for split_name, pool, st_pool, dst_list, scale in (
            ("tr", pool_tr, st_tr, train_out, 1.0),
            ("oo", pool_oo, st_oo, ood_out, 0.14),
        ):
            if len(pool) < 10:
                continue
            rng.shuffle(pool)
            for r in pool:
                (all_paths_tr if split_name == "tr" else all_paths_oo).append((r["file"], r["query"]))

            # 1. commit_code_loc (80% pos, 20% cross-repo same-lang neg; 15% pos with generic shell prefix)
            n_loc = max(4, int(round(n_loc_per_lang * scale)))
            n_loc_neg = max(1, int(round(n_loc * 0.20)))
            n_loc_pos = n_loc - n_loc_neg
            for i in range(min(n_loc_pos, len(pool))):
                r = pool[i]
                q = r["query"]
                if rng.random() < 0.15:
                    q = f"sed -n '1,{len(r['old_lines'])}p' {r['file']} | {q}"
                dst_list.append(
                    SpotlightSample(
                        sample_id=f"cploc_{lang}_{split_name}_{i:04d}",
                        domain="commit_code_loc",
                        difficulty="hard",
                        source=f"read {r['file']}",
                        query=q,
                        lines=r["old_lines"],
                        gold_lines=r["gold_old"],
                        is_negative=False,
                        meta={"lang": lang, "commit": r["cid"][:10]},
                    )
                )
            for i in range(n_loc_neg):
                r1, r2 = rng.sample(pool, 2)
                if r1["repo"] == r2["repo"] or r1["file"] == r2["file"]:
                    continue
                q_toks = [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{5,}", r2["query"]) if w.lower() not in {"return", "update", "change", "remove", "should", "handle", "method", "function", "support", "default"}]
                joined1 = "\n".join(r1["old_lines"])
                if q_toks and any(w in joined1 for w in q_toks[:3]):
                    continue
                dst_list.append(
                    SpotlightSample(
                        sample_id=f"cploc_neg_{lang}_{split_name}_{i:04d}",
                        domain="commit_code_loc",
                        difficulty="hard",
                        source=f"read {r1['file']}",
                        query=r2["query"],
                        lines=r1["old_lines"],
                        gold_lines=[],
                        is_negative=True,
                        meta={"lang": lang},
                    )
                )

            # 2. commit_diff_review (multi-file real PR unified diff)
            n_diff = max(3, int(round(n_diff_per_lang * scale)))
            n_diff_neg = max(1, int(round(n_diff * 0.20)))
            for i in range(n_diff):
                is_neg = i >= (n_diff - n_diff_neg)
                k_files = rng.randint(4, 7)
                picks = rng.sample(pool, min(k_files + (1 if is_neg else 0), len(pool)))
                target_r = picks[0]
                diff_picks = picks[1:] if is_neg else picks
                rng.shuffle(diff_picks)

                combined: list[str] = []
                gold_d: list[int] = []
                for pr in diff_picks:
                    ud = list(
                        difflib.unified_diff(
                            pr["old_lines"],
                            pr["new_lines"],
                            fromfile=f"a/{pr['file']}",
                            tofile=f"b/{pr['file']}",
                            n=3,
                            lineterm="",
                        )
                    )
                    if not ud:
                        continue
                    ud = ud[:100]
                    start_off = len(combined)
                    combined.append(f"diff --git a/{pr['file']} b/{pr['file']}")
                    combined.extend(ud)
                    end_off = len(combined)
                    if (not is_neg) and pr["cid"] == target_r["cid"]:
                        g_cands = [idx for idx in range(start_off, end_off) if idx == start_off or combined[idx].startswith(("@@", "+", "-"))]
                        gold_d = g_cands[:24]
                if len(combined) < 35 or ((not is_neg) and not gold_d):
                    continue
                dst_list.append(
                    SpotlightSample(
                        sample_id=f"cpdiff_{lang}_{split_name}_{i:04d}",
                        domain="commit_diff_review",
                        difficulty="hard",
                        source="git diff HEAD~1..HEAD",
                        query=target_r["query"],
                        lines=combined,
                        gold_lines=[] if is_neg else gold_d,
                        is_negative=is_neg,
                        meta={"lang": lang},
                    )
                )

            # 3. commit_multifile (5-8 real files concatenated, 450-1,450 lines!)
            n_multi = max(2, int(round(n_multi_per_lang * scale)))
            n_multi_neg = max(1, int(round(n_multi * 0.20)))
            for i in range(n_multi):
                is_neg = i >= (n_multi - n_multi_neg)
                k_files = rng.randint(5, 8)
                picks = rng.sample(pool, min(k_files + (1 if is_neg else 0), len(pool)))
                target_r = picks[0]
                bundle_picks = picks[1:] if is_neg else picks
                rng.shuffle(bundle_picks)
                combined = []
                gold_m: list[int] = []
                for pr in bundle_picks:
                    combined.append(f"=== FILE: {pr['file']} ===")
                    off = len(combined)
                    clip_l = pr["old_lines"][:240]
                    combined.extend(clip_l)
                    combined.append("")
                    if (not is_neg) and pr["cid"] == target_r["cid"]:
                        gold_m = [off + g for g in pr["gold_old"] if g < len(clip_l)]
                if len(combined) < 350 or len(combined) > 1550 or ((not is_neg) and not gold_m):
                    continue
                dst_list.append(
                    SpotlightSample(
                        sample_id=f"cpmulti_{lang}_{split_name}_{i:04d}",
                        domain="commit_multifile",
                        difficulty="hard",
                        source=f"repo_bundle ({len(bundle_picks)} {lang} files)",
                        query=target_r["query"],
                        lines=combined,
                        gold_lines=[] if is_neg else gold_m,
                        is_negative=is_neg,
                        meta={"lang": lang, "n_files": len(bundle_picks)},
                    )
                )

            # 4. multilang_explore (broad structural whole-file read across 8 languages, NEVER ABSTAIN!)
            n_exp = max(3, int(round(n_explore_per_lang * scale)))
            exp_sources: list[tuple[str, list[str]]] = list(st_pool) + [
                (r["file"], r["old_lines"]) for r in pool if len(r["old_lines"]) >= 110
            ]
            rng.shuffle(exp_sources)
            exp_cnt = 0
            for fpath, flines in exp_sources:
                if exp_cnt >= n_exp:
                    break
                skel = _extract_skeleton(lang, flines)
                if len(skel) < 4:
                    continue
                fname = Path(fpath).name
                q = rng.choice([
                    f"Read {fname} thoroughly to understand its main types, classes, and public entry functions.",
                    f"Give a structural overview of {fpath}: map out all core definitions and methods before editing.",
                    f"通读 {fname} 了解该模块的核心类/结构体定义、公开接口与关键函数入口。",
                    f"Inspect {fname} completely to see its architecture and primary symbols.",
                    f"sed -n '1,{len(flines)}p' {fpath} | Understand the main structure and key functions in {fname}",
                ])
                dst_list.append(
                    SpotlightSample(
                        sample_id=f"explore_{lang}_{split_name}_{exp_cnt:04d}",
                        domain="multilang_explore",
                        difficulty="medium",
                        source=f"read {fpath}",
                        query=q,
                        lines=flines,
                        gold_lines=skel,
                        is_negative=False,
                        meta={"lang": lang, "exploratory": True},
                    )
                )
                exp_cnt += 1

    # 6. commit_path_find (real GitHub repo file trees + real commit descriptions!)
    for split_name, paths_pool, dst_list, target_n in (
        ("tr", all_paths_tr, train_out, n_path_total),
        ("oo", all_paths_oo, ood_out, max(24, n_path_total // 10)),
    ):
        if len(paths_pool) < 90:
            continue
        n_neg = max(2, int(round(target_n * 0.20)))
        for i in range(target_n):
            is_neg = i >= (target_n - n_neg)
            k = rng.randint(80, min(180, len(paths_pool) - 1))
            picks = rng.sample(paths_pool, k + 1)
            target_path, target_q = picks[0]
            listing = [p for p, _ in (picks[1:] if is_neg else picks[:k])]
            if is_neg and target_path in listing:
                continue
            # Deduplicate while preserving list
            listing = list(dict.fromkeys(listing))
            rng.shuffle(listing)
            gold = [] if is_neg else [listing.index(target_path)]
            dst_list.append(
                SpotlightSample(
                    sample_id=f"cppath_{split_name}_{i:04d}",
                    domain="commit_path_find",
                    difficulty="medium",
                    source="git ls-files",
                    query=f"Find the source file relevant to: {target_q}",
                    lines=listing,
                    gold_lines=gold,
                    is_negative=is_neg,
                    meta={},
                )
            )

    return train_out, ood_out


def build_codesearchnet_domain(rng: random.Random, n_train: int = 640, n_ood: int = 56) -> tuple[list[SpotlightSample], list[SpotlightSample]]:
    t0 = time.perf_counter()
    ds = load_dataset("sentence-transformers/codesearchnet", "pair", split="train", streaming=True)
    pool_tr: list[tuple[str, list[str]]] = []
    pool_oo: list[tuple[str, list[str]]] = []
    for row in ds:
        cmt = " ".join(str(row.get("comment") or "").strip().split())
        code = str(row.get("code") or "")
        clines = code.splitlines()
        if len(cmt) < 20 or len(cmt) > 320 or not (6 <= len(clines) <= 45):
            continue
        if _is_ood_hash(code[:120], mod=10):
            if len(pool_oo) < 400:
                pool_oo.append((cmt, clines))
        else:
            if len(pool_tr) < 2400:
                pool_tr.append((cmt, clines))
        if len(pool_tr) >= 2400 and len(pool_oo) >= 400:
            break
    print(f"  [codesearchnet] harvested train_pool={len(pool_tr)} ood_pool={len(pool_oo)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    out_tr, out_oo = [], []
    for split_name, pool, dst, target_n in (("tr", pool_tr, out_tr, n_train), ("oo", pool_oo, out_oo, n_ood)):
        n_neg = max(2, int(round(target_n * 0.20)))
        for i in range(target_n):
            is_neg = i >= (target_n - n_neg)
            # 30% long modules (22-36 functions ~500-1000L), 70% normal (10-18 functions)
            k = rng.randint(22, 36) if rng.random() < 0.30 else rng.randint(10, 18)
            picks = rng.sample(pool, min(k + 1, len(pool)))
            t_cmt, t_lines = picks[0]
            mod_picks = picks[1:] if is_neg else picks[:k]
            rng.shuffle(mod_picks)
            lines: list[str] = []
            gold: list[int] = []
            for idx_p, (c, ls) in enumerate(mod_picks):
                off = len(lines)
                lines.extend(ls)
                lines.append("")
                if (not is_neg) and c == t_cmt and ls == t_lines:
                    gold = [off + j for j in range(min(len(ls), 22)) if ls[j].strip()]
            if len(lines) < 80 or ((not is_neg) and not gold):
                continue
            dst.append(
                SpotlightSample(
                    sample_id=f"csn_{split_name}_{i:04d}",
                    domain="codesearchnet",
                    difficulty="medium",
                    source="read src/module_bundle.code",
                    query=t_cmt,
                    lines=lines,
                    gold_lines=[] if is_neg else gold,
                    is_negative=is_neg,
                    meta={},
                )
            )
    return out_tr, out_oo


def build_hotpot_domain(rng: random.Random, n_train: int = 720, n_ood: int = 64) -> tuple[list[SpotlightSample], list[SpotlightSample]]:
    out = {}
    for split_name, hf_split, target_n in (("tr", "train", n_train), ("oo", "validation", n_ood)):
        t0 = time.perf_counter()
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=hf_split, streaming=True)
        res: list[SpotlightSample] = []
        n_neg = max(2, int(round(target_n * 0.20)))
        n_pos = target_n - n_neg
        pos_c = neg_c = 0
        for row in ds:
            if pos_c >= n_pos and neg_c >= n_neg:
                break
            q = str(row["question"]).strip()
            sf = row["supporting_facts"]
            sf_set = set(zip(sf["title"], sf["sent_id"]))
            sf_titles = set(sf["title"])
            ctx = row["context"]
            titles, sents_list = ctx["title"], ctx["sentences"]

            make_neg = neg_c < n_neg and (pos_c >= n_pos or rng.random() < 0.20)
            lines: list[str] = []
            gold: list[int] = []
            for title, sents in zip(titles, sents_list):
                if make_neg and title in sf_titles:
                    continue
                lines.append(f"## {title}")
                for si, sent in enumerate(sents):
                    s_clean = " ".join(str(sent).split())
                    if not s_clean:
                        continue
                    if (not make_neg) and (title, si) in sf_set:
                        gold.append(len(lines))
                    lines.append(s_clean)
            if len(lines) < 30 or ((not make_neg) and len(gold) < 2):
                continue
            res.append(
                SpotlightSample(
                    sample_id=f"hotpot_{split_name}_{len(res):04d}",
                    domain="hotpot_multihop",
                    difficulty="hard",
                    source="multi_doc_wiki",
                    query=q,
                    lines=lines,
                    gold_lines=[] if make_neg else sorted(gold),
                    is_negative=make_neg,
                    meta={"type": row.get("type")},
                )
            )
            if make_neg:
                neg_c += 1
            else:
                pos_c += 1
        print(f"  [hotpot_qa/{hf_split}] built {len(res)} (pos={pos_c} neg={neg_c}, {time.perf_counter()-t0:.1f}s)", flush=True)
        out[split_name] = res
    return out["tr"], out["oo"]


def build_musique_domain(rng: random.Random, n_train: int = 560, n_ood: int = 56) -> tuple[list[SpotlightSample], list[SpotlightSample]]:
    out = {}
    for split_name, hf_split, target_n in (("tr", "train", n_train), ("oo", "validation", n_ood)):
        t0 = time.perf_counter()
        ds = load_dataset("bdsaglam/musique", "default", split=hf_split, streaming=True)
        res: list[SpotlightSample] = []
        n_neg_cap = max(4, int(round(target_n * 0.28)))
        n_pos_cap = target_n - n_neg_cap
        pos_c = neg_c = 0
        for row in ds:
            if pos_c >= n_pos_cap and neg_c >= n_neg_cap:
                break
            ans_able = bool(row.get("answerable", True))
            if ans_able and pos_c >= n_pos_cap:
                continue
            if (not ans_able) and neg_c >= n_neg_cap:
                continue
            q = str(row["question"]).strip()
            paras = row.get("paragraphs") or []
            lines: list[str] = []
            gold: list[int] = []
            for p in paras:
                title = str(p.get("title") or "").strip()
                ptxt = " ".join(str(p.get("paragraph_text") or "").split())
                if not ptxt:
                    continue
                is_sup = bool(p.get("is_supporting"))
                lines.append(f"### {title}")
                sents = [x.strip() for x in EN_SENT_SPLIT_RE.split(ptxt) if x.strip()]
                for s in sents:
                    if ans_able and is_sup:
                        gold.append(len(lines))
                    lines.append(s)
            if len(lines) < 40 or (ans_able and not gold):
                continue
            res.append(
                SpotlightSample(
                    sample_id=f"musique_{split_name}_{len(res):04d}",
                    domain="musique_multihop",
                    difficulty="hard",
                    source="multi_hop_docs",
                    query=q,
                    lines=lines,
                    gold_lines=sorted(gold) if ans_able else [],
                    is_negative=not ans_able,
                    meta={"id": str(row.get("id", ""))[:20]},
                )
            )
            if ans_able:
                pos_c += 1
            else:
                neg_c += 1
        print(f"  [MuSiQue/{hf_split}] built {len(res)} (pos={pos_c} neg={neg_c}, {time.perf_counter()-t0:.1f}s)", flush=True)
        out[split_name] = res
    return out["tr"], out["oo"]


def build_qasper_domain(rng: random.Random, n_train: int = 440, n_ood: int = 48) -> tuple[list[SpotlightSample], list[SpotlightSample]]:
    out = {}
    for split_name, pq_split, target_n in (("tr", "train", n_train), ("oo", "validation", n_ood)):
        t0 = time.perf_counter()
        url = f"hf://datasets/allenai/qasper@refs/convert/parquet/qasper/{pq_split}/0000.parquet"
        ds = load_dataset("parquet", data_files=url, split="train", streaming=True)
        res: list[SpotlightSample] = []
        n_neg_cap = max(4, int(round(target_n * 0.22)))
        n_pos_cap = target_n - n_neg_cap
        pos_c = neg_c = 0
        for row in ds:
            if pos_c >= n_pos_cap and neg_c >= n_neg_cap:
                break
            ft = row.get("full_text") or {}
            sec_names = ft.get("section_name") or []
            sec_paras = ft.get("paragraphs") or []
            lines: list[str] = [f"# {row.get('title', '')}", f"Abstract: {' '.join(str(row.get('abstract', '')).split())}"]
            for sname, plist in zip(sec_names, sec_paras):
                lines.append(f"## {sname}")
                for para in (plist or []):
                    pc = " ".join(str(para).split())
                    if pc:
                        lines.append(pc)
            if not (35 <= len(lines) <= 450):
                continue
            qas = row.get("qas") or {}
            qs = qas.get("question") or []
            ans_list = qas.get("answers") or []
            for q_txt, a_wrap in zip(qs, ans_list):
                if pos_c >= n_pos_cap and neg_c >= n_neg_cap:
                    break
                anns = (a_wrap or {}).get("answer") or []
                if not anns:
                    continue
                unans_votes = sum(1 for a in anns if a.get("unanswerable"))
                if unans_votes == len(anns):
                    if neg_c >= n_neg_cap:
                        continue
                    res.append(
                        SpotlightSample(
                            sample_id=f"qasper_{split_name}_{len(res):04d}",
                            domain="qasper_paper",
                            difficulty="hard",
                            source=f"paper/{row.get('id', 'arxiv')}.md",
                            query=str(q_txt).strip(),
                            lines=lines,
                            gold_lines=[],
                            is_negative=True,
                            meta={"paper_id": str(row.get("id", ""))},
                        )
                    )
                    neg_c += 1
                elif unans_votes == 0:
                    if pos_c >= n_pos_cap:
                        continue
                    ev_texts = []
                    for a in anns:
                        ev_texts.extend(a.get("evidence") or [])
                    ev_norm = {" ".join(str(e).split())[:90] for e in ev_texts if len(str(e).strip()) >= 20}
                    if not ev_norm:
                        continue
                    gold = [i for i, ln in enumerate(lines) if any(en in ln for en in ev_norm)]
                    if not (1 <= len(gold) <= 18):
                        continue
                    res.append(
                        SpotlightSample(
                            sample_id=f"qasper_{split_name}_{len(res):04d}",
                            domain="qasper_paper",
                            difficulty="hard",
                            source=f"paper/{row.get('id', 'arxiv')}.md",
                            query=str(q_txt).strip(),
                            lines=lines,
                            gold_lines=sorted(gold),
                            is_negative=False,
                            meta={"paper_id": str(row.get("id", ""))},
                        )
                    )
                    pos_c += 1
        print(f"  [qasper/{pq_split}] built {len(res)} (pos={pos_c} neg={neg_c}, {time.perf_counter()-t0:.1f}s)", flush=True)
        out[split_name] = res
    return out["tr"], out["oo"]


def build_squad_v2_domain(rng: random.Random, n_train: int = 520, n_ood: int = 56) -> tuple[list[SpotlightSample], list[SpotlightSample]]:
    """Packed long docs with 50% official SQuAD v2 adversarial unanswerables (same paragraph IS present!)."""
    out = {}
    for split_name, hf_split, target_n in (("tr", "train", n_train), ("oo", "validation", n_ood)):
        t0 = time.perf_counter()
        ds = load_dataset("rajpurkar/squad_v2", split=hf_split, streaming=True)
        pos_rows, neg_rows, all_paras = [], [], []
        seen_p: set[str] = set()
        for row in ds:
            ctx = " ".join(str(row["context"]).split())
            if ctx not in seen_p and len(ctx) >= 120:
                seen_p.add(ctx)
                all_paras.append((str(row["title"]), ctx))
            ans = (row.get("answers") or {}).get("text") or []
            if ans and len(pos_rows) < target_n:
                pos_rows.append(row)
            elif (not ans) and len(neg_rows) < target_n:
                neg_rows.append(row)
            if len(pos_rows) >= target_n and len(neg_rows) >= target_n and len(all_paras) >= 350:
                break

        res: list[SpotlightSample] = []
        half = target_n // 2
        for is_neg, src_rows in ((False, pos_rows[:half]), (True, neg_rows[: target_n - half])):
            for r in src_rows:
                t_ctx = " ".join(str(r["context"]).split())
                t_title = str(r["title"])
                k_dist = rng.randint(28, 46) if rng.random() < 0.30 else rng.randint(12, 20)
                dists = [p for p in rng.sample(all_paras, min(k_dist + 2, len(all_paras))) if p[1] != t_ctx][:k_dist]
                bundle = [(t_title, t_ctx, True)] + [(dt, dc, False) for dt, dc in dists]
                rng.shuffle(bundle)

                ans_texts = (r.get("answers") or {}).get("text") or []
                ans_norm = " ".join(str(ans_texts[0]).split()) if ans_texts else ""
                lines: list[str] = []
                gold: list[int] = []
                for title, ptxt, is_target in bundle:
                    lines.append(f"## {title}")
                    sents = [x.strip() for x in EN_SENT_SPLIT_RE.split(ptxt) if x.strip()]
                    for s in sents:
                        if (not is_neg) and is_target and ans_norm and ans_norm in s:
                            gold.append(len(lines))
                        lines.append(s)
                if (not is_neg) and not gold:
                    continue
                res.append(
                    SpotlightSample(
                        sample_id=f"squad2_{split_name}_{len(res):04d}",
                        domain="squad_v2_long",
                        difficulty="hard" if is_neg else "medium",
                        source="encyclopedia_bundle",
                        query=str(r["question"]).strip(),
                        lines=lines,
                        gold_lines=[] if is_neg else sorted(gold),
                        is_negative=is_neg,
                        meta={"adversarial_unans": is_neg},
                    )
                )
        print(f"  [squad_v2/{hf_split}] built {len(res)} (50% official adversarial unans, {time.perf_counter()-t0:.1f}s)", flush=True)
        out[split_name] = res
    return out["tr"], out["oo"]


def build_cmrc2018_domain(rng: random.Random, n_train: int = 440, n_ood: int = 48) -> tuple[list[SpotlightSample], list[SpotlightSample]]:
    out = {}
    for split_name, hf_split, target_n in (("tr", "train", n_train), ("oo", "validation", n_ood)):
        t0 = time.perf_counter()
        ds = load_dataset("hfl/cmrc2018", split=hf_split, streaming=True)
        rows = []
        all_ctxs: list[str] = []
        seen_c: set[str] = set()
        for r in ds:
            c = str(r["context"]).strip()
            if len(c) < 120:
                continue
            rows.append(r)
            if c not in seen_c:
                seen_c.add(c)
                all_ctxs.append(c)
            if len(rows) >= target_n * 2 and len(all_ctxs) >= 200:
                break
        rng.shuffle(rows)
        res: list[SpotlightSample] = []
        n_neg = max(2, int(round(target_n * 0.20)))
        for idx, r in enumerate(rows):
            if len(res) >= target_n:
                break
            is_neg = len(res) >= (target_n - n_neg)
            t_ctx = str(r["context"]).strip()
            ans_list = (r.get("answers") or {}).get("text") or []
            if not ans_list:
                continue
            ans_str = str(ans_list[0]).strip()
            k_dist = rng.randint(22, 36) if rng.random() < 0.30 else rng.randint(10, 16)
            dists = [c for c in rng.sample(all_ctxs, min(k_dist + 2, len(all_ctxs))) if c != t_ctx][:k_dist]
            bundle = [(dc, False) for dc in dists]
            if not is_neg:
                bundle.append((t_ctx, True))
            rng.shuffle(bundle)

            lines: list[str] = []
            gold: list[int] = []
            for p_i, (ctxt, is_t) in enumerate(bundle):
                lines.append(f"=== 中文文档 {p_i + 1} ===")
                sents = [s.strip() for s in ZH_SENT_SPLIT_RE.split(ctxt) if len(s.strip()) >= 4]
                for s in sents:
                    if (not is_neg) and is_t and ans_str in s:
                        gold.append(len(lines))
                    lines.append(s)
            if (not is_neg) and not gold:
                continue
            res.append(
                SpotlightSample(
                    sample_id=f"cmrc_zh_{split_name}_{len(res):04d}",
                    domain="cmrc2018_zh",
                    difficulty="medium",
                    source="zh_docs_bundle.md",
                    query=str(r["question"]).strip(),
                    lines=lines,
                    gold_lines=[] if is_neg else sorted(gold),
                    is_negative=is_neg,
                    meta={"lang": "zh"},
                )
            )
        print(f"  [cmrc2018/{hf_split}] built {len(res)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        out[split_name] = res
    return out["tr"], out["oo"]


def build_tatqa_domain(rng: random.Random, n_train: int = 440, n_ood: int = 48) -> tuple[list[SpotlightSample], list[SpotlightSample]]:
    out = {}
    for split_name, pq_split, target_n in (("tr", "train", n_train), ("oo", "validation", n_ood)):
        t0 = time.perf_counter()
        url = f"hf://datasets/next-tat/TAT-QA@refs/convert/parquet/default/{pq_split}/0000.parquet"
        ds = load_dataset("parquet", data_files=url, split="train", streaming=True)
        docs = []
        for row in ds:
            tbl = (row.get("table") or {}).get("table") or []
            paras = row.get("paragraphs") or []
            qs = row.get("questions") or []
            if not tbl or not qs:
                continue
            docs.append((tbl, paras, qs))
            if len(docs) >= max(180, target_n // 2):
                break

        res: list[SpotlightSample] = []
        n_neg = max(2, int(round(target_n * 0.20)))
        for idx in range(target_n * 2):
            if len(res) >= target_n:
                break
            is_neg = len(res) >= (target_n - n_neg)
            k_docs = rng.randint(7, 11) if rng.random() < 0.30 else rng.randint(3, 5)
            picks = rng.sample(docs, min(k_docs + (1 if is_neg else 0), len(docs)))
            t_tbl, t_paras, t_qs = picks[0]
            q_obj = rng.choice(t_qs)
            q_txt = str(q_obj.get("question") or "").strip()
            if len(q_txt) < 12:
                continue
            bundle = picks[1:] if is_neg else picks[:k_docs]
            rng.shuffle(bundle)

            rel_p = {str(x) for x in (q_obj.get("rel_paragraphs") or [])}
            ans_vals = [str(x).strip() for x in (q_obj.get("answer") if isinstance(q_obj.get("answer"), list) else [q_obj.get("answer")]) if str(x).strip()]
            deriv_nums = re.findall(r"\d[\d,\.]{1,}", str(q_obj.get("derivation") or ""))
            match_toks = [v for v in (ans_vals + deriv_nums) if len(v) >= 2]

            lines: list[str] = []
            gold: list[int] = []
            for d_i, (tbl, paras, _) in enumerate(bundle):
                is_t = (not is_neg) and (tbl is t_tbl)
                lines.append(f"=== Financial Report #{d_i + 1} ===")
                for r_i, trow in enumerate(tbl):
                    row_str = "| " + " | ".join(str(c).strip() for c in trow) + " |"
                    if is_t and (r_i == 0 or any(tok in row_str for tok in match_toks)):
                        gold.append(len(lines))
                    lines.append(row_str)
                for p in paras:
                    pt = " ".join(str(p.get("text") or "").split())
                    if not pt:
                        continue
                    if is_t and str(p.get("order")) in rel_p:
                        gold.append(len(lines))
                    lines.append(pt)
                lines.append("")
            if (not is_neg) and len(gold) < 1:
                continue
            res.append(
                SpotlightSample(
                    sample_id=f"tatqa_{split_name}_{len(res):04d}",
                    domain="tatqa_table",
                    difficulty="hard",
                    source="financial_tables_bundle.md",
                    query=q_txt,
                    lines=lines,
                    gold_lines=[] if is_neg else sorted(set(gold))[:24],
                    is_negative=is_neg,
                    meta={"answer_from": q_obj.get("answer_from")},
                )
            )
        print(f"  [TAT-QA/{pq_split}] built {len(res)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        out[split_name] = res
    return out["tr"], out["oo"]


def build_dialogsum_domain(rng: random.Random, n_train: int = 360, n_ood: int = 36) -> tuple[list[SpotlightSample], list[SpotlightSample]]:
    out = {}
    for split_name, hf_split, target_n in (("tr", "train", n_train), ("oo", "validation", n_ood)):
        t0 = time.perf_counter()
        ds = load_dataset("knkarthick/dialogsum", split=hf_split, streaming=True)
        pool = []
        for r in ds:
            dlg = str(r.get("dialogue") or "").strip()
            summ = " ".join(str(r.get("summary") or "").split())
            topic = " ".join(str(r.get("topic") or "").split())
            dlines = [x.strip() for x in dlg.splitlines() if x.strip()]
            if 4 <= len(dlines) <= 22 and len(summ) >= 25:
                pool.append((topic, summ, dlines))
            if len(pool) >= max(240, target_n):
                break
        res: list[SpotlightSample] = []
        n_neg = max(2, int(round(target_n * 0.20)))
        for idx in range(target_n):
            is_neg = idx >= (target_n - n_neg)
            k = rng.randint(8, 13)
            picks = rng.sample(pool, min(k + 1, len(pool)))
            t_topic, t_summ, t_lines = picks[0]
            bundle = picks[1:] if is_neg else picks[:k]
            rng.shuffle(bundle)
            lines: list[str] = []
            gold: list[int] = []
            for s_i, (tp, sm, dl) in enumerate(bundle):
                lines.append(f"--- Session #{s_i + 1} ---")
                off = len(lines)
                lines.extend(dl)
                if (not is_neg) and sm == t_summ and dl == t_lines:
                    gold = list(range(off, off + len(dl)))
            if (not is_neg) and not gold:
                continue
            q = rng.choice([
                f"Locate the dialogue turns relevant to: {t_topic} ({t_summ[:160]})",
                f"Find the earlier conversation session discussing `{t_topic}`.",
                f"Which turns in this dialogue history cover: {t_summ[:180]}",
            ])
            res.append(
                SpotlightSample(
                    sample_id=f"dlgsum_{split_name}_{idx:04d}",
                    domain="dialogsum_hist",
                    difficulty="medium",
                    source="conversation_history",
                    query=q,
                    lines=lines,
                    gold_lines=[] if is_neg else gold[:24],
                    is_negative=is_neg,
                    meta={},
                )
            )
        print(f"  [dialogsum/{hf_split}] built {len(res)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        out[split_name] = res
    return out["tr"], out["oo"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 100% public HF zero-leakage Fovea v4_hf dataset")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/fovea/data/v4_hf"))
    ap.add_argument("--heldout-fixture", type=Path, default=Path("/content/fovea/data/v3/heldout_31_eval.jsonl"))
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    t_all = time.perf_counter()
    heldout_6grams = _load_heldout_6grams(args.heldout_fixture if args.heldout_fixture.is_file() else None)
    print(f"Loaded {len(heldout_6grams)} heldout 6-gram leakage guards.", flush=True)

    raw_tr: list[SpotlightSample] = []
    raw_oo: list[SpotlightSample] = []

    builders = [
        lambda: build_commitpack_domains(rng),
        lambda: build_codesearchnet_domain(rng),
        lambda: build_hotpot_domain(rng),
        lambda: build_musique_domain(rng),
        lambda: build_qasper_domain(rng),
        lambda: build_squad_v2_domain(rng),
        lambda: build_cmrc2018_domain(rng),
        lambda: build_tatqa_domain(rng),
        lambda: build_dialogsum_domain(rng),
    ]
    for fn in builders:
        tr_part, oo_part = fn()
        raw_tr.extend(tr_part)
        raw_oo.extend(oo_part)

    clean_tr = [s for s in raw_tr if _passes_clean_check(s, heldout_6grams)]
    clean_oo = [s for s in raw_oo if _passes_clean_check(s, heldout_6grams)]
    rng.shuffle(clean_tr)
    rng.shuffle(clean_oo)

    # Hold out 7% of train as in-dist `val.jsonl`, keep official `clean_oo` strictly as `val_ood.jsonl`!
    buckets: dict[tuple[str, bool], list[SpotlightSample]] = {}
    for s in clean_tr:
        buckets.setdefault((s.domain, s.is_negative), []).append(s)
    train_s, val_s = [], []
    for _, lst in sorted(buckets.items()):
        rng.shuffle(lst)
        nv = max(2, int(round(len(lst) * 0.07)))
        val_s.extend(lst[:nv])
        train_s.extend(lst[nv:])
    rng.shuffle(train_s)
    rng.shuffle(val_s)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(train_s, args.out_dir / "train.jsonl")
    save_jsonl(val_s, args.out_dir / "val.jsonl")
    save_jsonl(clean_oo, args.out_dir / "val_ood.jsonl")
    if args.heldout_fixture.is_file():
        (args.out_dir / "heldout_31_eval.jsonl").write_text(
            args.heldout_fixture.read_text(encoding="utf-8"), encoding="utf-8"
        )

    uniq_q = len({s.query[:80] for s in train_s})
    lens = sorted(len(s.lines) for s in train_s)
    stats = {
        "version": "v4_hf",
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "train_count": len(train_s),
        "val_count": len(val_s),
        "val_ood_count": len(clean_oo),
        "dropped_leak_or_qc_train": len(raw_tr) - len(clean_tr),
        "dropped_leak_or_qc_ood": len(raw_oo) - len(clean_oo),
        "unique_query_prefixes_train": uniq_q,
        "unique_query_ratio": round(uniq_q / max(len(train_s), 1), 4),
        "train_neg_ratio": round(sum(1 for s in train_s if s.is_negative) / max(len(train_s), 1), 3),
        "val_ood_neg_ratio": round(sum(1 for s in clean_oo if s.is_negative) / max(len(clean_oo), 1), 3),
        "train_by_domain": dict(Counter(s.domain for s in train_s)),
        "val_ood_by_domain": dict(Counter(s.domain for s in clean_oo)),
        "train_lines_p50_p90_max": [lens[len(lens) // 2], lens[int(0.9 * len(lens))], lens[-1]],
    }
    (args.out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== V4_HF DATASET STATS ===", flush=True)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
