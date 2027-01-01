#!/usr/bin/env python3
"""Build Fovea-3B `v6_agent_hf`: v5_hf + Real 2026 Coding-Agent Utility Trajectories.

Mines zero-cost, counterfactual-style Agent Utility supervision from public verified passing
trajectories using HuggingFace `streaming=True` (zero giant disk download):
  1. `trainstation-project/deepseek-v4.1-flash-1214-miniswe-traces-swe-rebench-v2.1`
     (2026-12-28, CC-BY-4.0, real Linux shell/pytest/grep/read observations + verified `submission` git patch).
  2. `SWE-bench/SWE-smith-trajectories` (`tool` split, MIT, resolved trajectories + patches / editor calls).

Strict anti-leakage & causal-isolation guarantees:
  - Query at turn `t` uses ONLY the initial PR description + turn `t` assistant intent/command
    (NEVER peeks at turns > `t` or the final patch).
  - Labels at turn `t` are inferred strictly from verified passing outcomes (`reward == 1.0` / `resolved == True`):
      * Level 4 (Essential): lines matching code modified in the final passing `git diff` / editor replacements.
      * Level 3 (Causal Support): lines introducing files/symbols that the agent explicitly inspects
        or cites in turns `t+1 .. t+3` (excluding symbols already present in turn `t`'s command).
      * Level 0 (Hard Negative): real observations from passing runs with zero future utility matches.
  - Strictly quarantines Squeez `canonical_test.jsonl`, `SWE-bench Verified` repos, and `v4` held-out 6-grams.
  - Deduplicates strictly by `task_name` (max 2 turns/task) and splits a repo-disjoint `val_utility_ood.jsonl`.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data_factory.build_dataset_v4_hf import _load_heldout_6grams, _passes_clean_check
from data_factory.build_dataset_v5_hf import QUARANTINED_REPOS, _extract_test_guards, build_cross_window_bundles
from data_factory.schema import SpotlightSample, load_jsonl, save_jsonl

# Extra quarantine for SWE-bench Verified / ContextBench repos so v6 NEVER touches eval benchmarks
BENCHMARK_QUARANTINE_SUBSTRS = (
    *QUARANTINED_REPOS,
    "astropy__astropy",
    "django__django",
    "matplotlib__matplotlib",
    "mwaskom__seaborn",
    "psf__requests",
    "pylint-dev__pylint",
    "pytest-dev__pytest",
    "scikit-learn__scikit-learn",
    "sphinx-doc__sphinx",
    "sympy__sympy",
)

_OUTPUT_TAG_RE = re.compile(r"<output>\s*(.*?)\s*</output>", re.DOTALL)
_PR_DESC_RE = re.compile(r"<pr_description>\s*(.*?)\s*</pr_description>", re.DOTALL)
_IDENT_RE = re.compile(r"\b(?:[A-Za-z_][A-Za-z0-9_]{5,}|[A-Za-z0-9_./-]+\.(?:py|rs|ts|tsx|js|go|java|c|cpp|h|yaml|yml|toml|json))\b")
_STOP_IDENTS = {
    "return", "import", "pytest", "python", "python3", "testbed", "stdout", "stderr",
    "returncode", "output", "string", "object", "number", "boolean", "default", "config",
    "system", "result", "errors", "failed", "passed", "assert", "command", "search",
    "function", "method", "module", "package", "format", "length", "values", "options",
    "content", "message", "status", "source", "target", "version", "script", "should",
    "before", "after", "within", "without", "because", "through", "between", "following",
    "please", "consider", "description", "repository", "structure", "relevant", "changes",
}
_LINE_NUM_PREFIX_RE = re.compile(r"^\s*\d+[\t:| ]+")


def _norm_code_line(s: str) -> str:
    s = _LINE_NUM_PREFIX_RE.sub("", s)
    return " ".join(s.strip().split())


def _extract_patch_anchors(patch_text: str) -> tuple[set[str], set[str]]:
    """Extract normalized changed code lines and modified file paths from a unified git diff."""
    files: set[str] = set()
    code_lines: set[str] = set()
    if not patch_text:
        return files, code_lines
    for ln in patch_text.splitlines():
        if ln.startswith("diff --git "):
            parts = ln.split()
            if len(parts) >= 4:
                for p in (parts[2], parts[3]):
                    p = p.lstrip("ab/")
                    if p:
                        files.add(p)
                        files.add(Path(p).name)
        elif ln.startswith("--- a/") or ln.startswith("+++ b/"):
            p = ln[6:].strip()
            if p and p != "/dev/null":
                files.add(p)
                files.add(Path(p).name)
        elif ln.startswith("-") and not ln.startswith("---"):
            norm = _norm_code_line(ln[1:])
            if len(norm) >= 14 and not norm.startswith(("#", "//", "/*", "*")):
                code_lines.add(norm)
        elif ln.startswith("@@ "):
            # Capture function header context after second @@
            parts = ln.split("@@")
            if len(parts) >= 3:
                hdr = _norm_code_line(parts[2])
                if len(hdr) >= 12:
                    code_lines.add(hdr)
    return files, code_lines


def _extract_msg_text(content: Any) -> str:
    if isinstance(content, str):
        s = content.strip()
        # SWE-smith stores tool/user content as Python-repr list strings: "[{'type': 'text', 'text': '...'}]"
        if s.startswith("[{") and s.endswith("}]") and ("'text'" in s[:80] or '"text"' in s[:80]):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, list):
                    content = parsed
                else:
                    return content
            except Exception:
                return content
        else:
            return content
    if isinstance(content, list):
        out = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                out.append(str(item["text"]))
            elif isinstance(item, str):
                out.append(item)
        return "\n".join(out)
    return str(content or "")


def _extract_tool_calls_detail(msg: dict[str, Any]) -> tuple[str, dict[str, str], list[str]]:
    """Extract `(joined_cmds, {tool_call_id: single_cmd}, old_str_lines)` from an assistant message."""
    cmds: list[str] = []
    by_id: dict[str, str] = {}
    old_strs: list[str] = []
    tcs = msg.get("tool_calls") or []
    if isinstance(tcs, str):
        try:
            tcs = json.loads(tcs)
        except Exception:
            try:
                tcs = ast.literal_eval(tcs)
            except Exception:
                tcs = []
    for tc in tcs if isinstance(tcs, list) else []:
        if not isinstance(tc, dict):
            continue
        tc_id = str(tc.get("id") or "").strip()
        fn = tc.get("function") or {}
        name = str(fn.get("name") or tc.get("name") or "")
        args_raw = fn.get("arguments") if isinstance(fn, dict) else tc.get("arguments")
        if isinstance(args_raw, str):
            try:
                args = json.loads(args_raw)
            except Exception:
                args = {"raw": args_raw}
        elif isinstance(args_raw, dict):
            args = args_raw
        else:
            args = {}
        cmd_v = str(args.get("command") or args.get("cmd") or "").strip()
        path_v = str(args.get("path") or "").strip()
        raw_v = str(args.get("raw") or "").strip()
        if cmd_v and path_v and path_v not in cmd_v:
            cmd = f"{cmd_v} {path_v}"
        else:
            cmd = cmd_v or path_v or raw_v
        if name and cmd:
            entry = f"{name}: {cmd[:180]}"
        elif cmd:
            entry = cmd[:180]
        elif name:
            entry = name
        else:
            entry = ""
        if entry:
            cmds.append(entry)
            if tc_id:
                by_id[tc_id] = entry
        old_s = args.get("old_str") or args.get("old_string")
        if isinstance(old_s, str):
            for ln in old_s.splitlines():
                norm = _norm_code_line(ln)
                if len(norm) >= 14:
                    old_strs.append(norm)
    if not cmds and msg.get("action"):
        cmds.append(str(msg["action"])[:180])
    return " ; ".join(cmds), by_id, old_strs


def _clean_tool_output(raw: str) -> str:
    raw = raw.replace("\r\n", "\n")
    m = _OUTPUT_TAG_RE.search(raw)
    if m:
        return m.group(1).strip()
    if raw.startswith("OBSERVATION:\n"):
        raw = raw[len("OBSERVATION:\n") :]
    # Strip SWE-smith's `Here's the result of running `cat -n` on /testbed/...:` header line cleanly
    if raw.startswith("Here's the result of running `cat -n` on "):
        nl = raw.find("\n")
        if nl != -1:
            raw = raw[nl + 1 :]
    return raw.strip()


def _extract_idents(text: str) -> set[str]:
    out: set[str] = set()
    for m in _IDENT_RE.findall(text):
        low = m.lower()
        if low in _STOP_IDENTS or len(low) < 6:
            continue
        if "_" in m or "." in m or "/" in m or any(c.isupper() for c in m[1:]):
            out.add(m)
    return out


def _normalize_repo_id(task_id: str, repo_hint: str = "") -> str:
    """Canonicalize SWE repository identity (`owner__repo` lowercase) for strict RepoOOD isolation."""
    for raw in (repo_hint, task_id):
        s = str(raw or "").strip()
        if not s:
            continue
        # Strip docker/registry prefix when `owner__repo` already follows `/` (e.g. `ibragim-badertdinov/roedoejet__g2p`)
        if "/" in s and "__" in s:
            s = s.rsplit("/", 1)[-1]
        elif "/" in s:
            parts = [p for p in s.strip("/").split("/") if p]
            if len(parts) >= 2:
                return f"{parts[-2]}__{parts[-1]}".lower()
        if "__" in s:
            owner, rest = s.split("__", 1)
            # Strip SWE-smith `.commit.mutation`, SWE-bench `-1234`, `_pr123`, or `:tag`
            repo = re.split(r"(?:\.[0-9a-f]{6,}|-\d+(?:$|\.)|_pr\d+|:)", rest, maxsplit=1)[0]
            if owner and repo:
                return f"{owner}__{repo}".lower()
    return str(task_id or "unknown").split(":")[0].lower()


def mine_utility_samples_from_trajectory(
    *,
    task_id: str,
    messages: list[dict[str, Any]],
    patch_text: str,
    domain_tag: str,
    held_grams: set[str],
    max_per_task: int = 2,
    repo_id: str = "",
    max_struct_expand: int = 32,
) -> list[SpotlightSample]:
    """Deterministically mine causal Agent Utility samples from a single verified passing trajectory."""
    if not messages or len(messages) < 4:
        return []
    repo_norm = _normalize_repo_id(task_id, repo_id)

    # 1. Extract initial task goal (strictly from initial user prompt — zero future info)
    task_goal = ""
    for m in messages[:3]:
        if isinstance(m, dict) and m.get("role") == "user":
            txt = _extract_msg_text(m.get("content"))
            pm = _PR_DESC_RE.search(txt)
            raw_goal = " ".join((pm.group(1) if pm else txt).split())
            raw_goal = re.sub(r"^Consider the following PR description:\s*", "", raw_goal, flags=re.IGNORECASE)
            task_goal = raw_goal[:260]
            break
    if not task_goal:
        return []

    # 2. Extract final verified patch anchors (plus later str_replace old_str edits) & exact tool_call_id map
    patch_files, patch_code = _extract_patch_anchors(patch_text)
    turn_cmds: list[str] = []
    turn_texts: list[str] = []
    tc_id_to_cmd: dict[str, str] = {}
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant":
            cmd, by_id, old_strs = _extract_tool_calls_detail(m)
            tc_id_to_cmd.update(by_id)
            for os_ln in old_strs:
                patch_code.add(os_ln)
            turn_cmds.append(cmd)
            turn_texts.append(_extract_msg_text(m.get("content"))[:240])
        else:
            turn_cmds.append("")
            turn_texts.append("")

    # 3. Walk turns strictly causally: turn `t` tool output gets query from turn <= t,
    #    and utility labels ONLY from final patch + turns t+1..t+3 actions!
    pos_cands: list[tuple[int, SpotlightSample]] = []
    neg_cands: list[SpotlightSample] = []
    seen_out_hashes: set[str] = set()

    last_asst_idx = -1
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "assistant":
            last_asst_idx = i
            continue
        if role != "tool" or last_asst_idx < 0:
            continue

        raw_out = _clean_tool_output(_extract_msg_text(m.get("content")))
        if len(raw_out) < 700 or len(raw_out) > 65_000:
            continue
        # Skip post-edit confirmation / final git-diff outputs (keep genuine read/search/debug turns!)
        low_head = raw_out[:300].lower()
        if (
            low_head.startswith(("diff --git ", "the file /testbed/", "file created successfully"))
            or "has been edited. here's the result" in low_head
        ):
            continue
        lines = raw_out.splitlines()
        if len(lines) < 22 or len(lines) > 700:
            continue

        out_md5 = hashlib.md5(raw_out[:2048].encode("utf-8", errors="ignore")).hexdigest()
        if out_md5 in seen_out_hashes:
            continue
        seen_out_hashes.add(out_md5)

        tc_id = str(m.get("tool_call_id") or "").strip()
        cur_cmd = tc_id_to_cmd.get(tc_id) or turn_cmds[last_asst_idx]
        cur_reason = " ".join(turn_texts[last_asst_idx].split())[:180]
        if not cur_cmd and not cur_reason:
            continue
        cmd_low = cur_cmd.lower()
        # Skip final submission / file-edit commands (only mine pre-edit inspection, search, debug & test outputs!)
        if (
            cmd_low.startswith(("submit", "str_replace_editor: str_replace", "str_replace_editor: create", "str_replace_editor: insert", "str_replace_editor: undo"))
            or "git diff" in cmd_low
            or "<<submission||" in low_head
        ):
            continue

        # Causal query strictly from turn <= t
        query_parts = [f"Task: {task_goal}"]
        if cur_reason:
            query_parts.append(f"Intent: {cur_reason}")
        if cur_cmd:
            query_parts.append(f"Command: {cur_cmd}")
        query = " | ".join(query_parts)[:520]

        # Future causal signals from turns t+1 .. t+3
        cmd_idents = _extract_idents(cur_cmd + " " + task_goal)
        followup_idents: set[str] = set()
        for fi in range(i + 1, min(len(messages), i + 7)):
            if isinstance(messages[fi], dict) and messages[fi].get("role") == "assistant":
                f_txt = turn_cmds[fi] + " " + turn_texts[fi]
                followup_idents.update(_extract_idents(f_txt) - cmd_idents)

        is_path_search_cmd = any(k in cmd_low for k in ("grep", "rg ", "find ", "ls ", "git status", "pytest", "unittest"))
        level4_idx: set[int] = set()
        level3_idx: set[int] = set()
        for li, ln in enumerate(lines):
            norm = _norm_code_line(ln)
            if len(norm) < 8:
                continue
            # Level 4: exact code line from verified passing patch
            if len(norm) >= 14 and any((pc in norm or norm in pc) for pc in patch_code):
                level4_idx.add(li)
                continue
            # Level 3: edited file path inside search/test/ls outputs, OR next-turn followed symbol
            if is_path_search_cmd and patch_files and any(pf in ln for pf in patch_files if len(pf) >= 6):
                level3_idx.add(li)
                continue
            if followup_idents and any(sym in ln for sym in followup_idents):
                level3_idx.add(li)

        # Include enclosing def/class header AND contiguous function body around Level-4 edits
        # so the model learns complete contiguous function-span recall (not just isolated diff lines!).
        struct_idx: set[int] = set()
        for li in level4_idx:
            fn_start = -1
            fn_indent = 0
            for back in range(li - 1, max(-1, li - 24), -1):
                raw_b = _LINE_NUM_PREFIX_RE.sub("", lines[back])
                st = raw_b.strip()
                if st.startswith(("def ", "async def ", "class ", "fn ", "impl ", "func ", "function ")):
                    fn_start = back
                    fn_indent = len(raw_b) - len(raw_b.lstrip(" \t"))
                    struct_idx.add(back)
                    break
            if fn_start >= 0:
                # Expand contiguous function body (bounded <= 48 lines so we never flood whole classes)
                fn_end = min(len(lines), fn_start + 48)
                for fwd in range(fn_start + 1, fn_end):
                    raw_f = _LINE_NUM_PREFIX_RE.sub("", lines[fwd])
                    st_f = raw_f.strip()
                    if not st_f:
                        continue
                    ind_f = len(raw_f) - len(raw_f.lstrip(" \t"))
                    if fwd > li and ind_f <= fn_indent and not st_f.startswith((")", "]", "}", "elif ", "else:", "except", "finally:")):
                        fn_end = fwd
                        break
                span_len = fn_end - fn_start
                if max_struct_expand > 0 and span_len <= max_struct_expand and (span_len <= int(len(lines) * 0.40) or span_len <= min(20, max_struct_expand)):
                    for k in range(fn_start, fn_end):
                        if _norm_code_line(lines[k]):
                            struct_idx.add(k)

        gold_set = level4_idx | level3_idx | struct_idx
        gold_sorted = sorted(gold_set)
        src_label = (cur_cmd[:90] if cur_cmd else f"agent_tool_{domain_tag}").replace("\n", " ")

        if gold_sorted:
            # Reject noisy over-broad or trivial 1-line-only-filename turns
            max_gold = max(85, int(len(lines) * 0.72))
            if len(gold_sorted) > max_gold:
                continue
            if not level4_idx and len(level3_idx) < 2:
                continue
            l4_only = sorted(level4_idx)
            l3_only = sorted(level3_idx - level4_idx)
            st_only = sorted(struct_idx - level4_idx - level3_idx)
            s = SpotlightSample(
                sample_id=f"v6u_{domain_tag}_{hashlib.md5(f'{task_id}_{i}'.encode()).hexdigest()[:10]}",
                domain=f"utility_{domain_tag}",
                query=query,
                source=src_label,
                lines=lines,
                gold_lines=gold_sorted,
                is_negative=False,
                difficulty="hard" if level4_idx else "medium",
                meta={
                    "repo": repo_norm,
                    "task_id": task_id,
                    "level4_lines": l4_only,
                    "level3_lines": l3_only,
                    "struct_lines": st_only,
                },
            )
            if _passes_clean_check(s, held_grams):
                # Prefer turns with Level-4 verified patch matches!
                priority = 2 if level4_idx else 1
                pos_cands.append((priority, s))
        else:
            # ONLY label search/test/log queries as zero-utility negatives (NEVER mark direct `cat`/`view`/`sed`
            # file reads as ABSTAIN just because the agent read a helper file without editing it!).
            is_direct_read = any(
                k in cmd_low for k in ("cat ", "nl ", "sed ", "head ", "tail ", "str_replace_editor: view", "view /")
            )
            if is_path_search_cmd and not is_direct_read and len(lines) >= 35:
                s_neg = SpotlightSample(
                    sample_id=f"v6u_{domain_tag}_neg_{hashlib.md5(f'{task_id}_{i}'.encode()).hexdigest()[:10]}",
                    domain=f"utility_{domain_tag}",
                    query=query,
                    source=src_label,
                    lines=lines,
                    gold_lines=[],
                    is_negative=True,
                    difficulty="hard",
                    meta={"repo": repo_norm, "task_id": task_id},
                )
                if _passes_clean_check(s_neg, held_grams):
                    neg_cands.append(s_neg)

    pos_cands.sort(key=lambda x: (-x[0], -len(x[1].gold_lines)))
    picked = [s for _, s in pos_cands[:max_per_task]]
    if len(picked) < max_per_task and neg_cands:
        picked.append(neg_cands[0])
    return picked


def _is_quarantined_task(task_id: str, test_inst_ids: set[str]) -> bool:
    low = task_id.lower()
    if low in test_inst_ids:
        return True
    return any(q in low for q in BENCHMARK_QUARANTINE_SUBSTRS)


def stream_swe_rebench_v21(
    *,
    target_samples: int,
    held_grams: set[str],
    test_inst_ids: set[str],
    test_out_hashes: set[str],
    max_scan_rows: int = 12_000,
    max_struct_expand: int = 32,
) -> tuple[list[SpotlightSample], dict[str, list[SpotlightSample]]]:
    """Stream 2026-12-28 SWE-rebench v2.1 verified passing trajectories."""
    from datasets import load_dataset

    ds = load_dataset(
        "trainstation-project/deepseek-v4.1-flash-1214-miniswe-traces-swe-rebench-v2.1",
        split="train",
        streaming=True,
    )
    by_task: dict[str, list[SpotlightSample]] = {}
    all_out: list[SpotlightSample] = []
    seen_tasks: set[str] = set()
    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > max_scan_rows or len(all_out) >= target_samples:
            break
        if float(row.get("reward") or 0.0) < 0.99:
            continue
        tname = str(row.get("task_name") or "").strip()
        if not tname or tname in seen_tasks or _is_quarantined_task(tname, test_inst_ids):
            continue
        seen_tasks.add(tname)
        msgs = row.get("messages") or []
        patch = str(row.get("submission") or "")
        mined = mine_utility_samples_from_trajectory(
            task_id=tname,
            messages=msgs,
            patch_text=patch,
            domain_tag="rebench_v21",
            held_grams=held_grams,
            max_per_task=2,
            repo_id=str(row.get("repo") or ""),
            max_struct_expand=max_struct_expand,
        )
        # Filter exact Squeez output fingerprint overlap
        clean = [
            s for s in mined
            if hashlib.md5("\n".join(s.lines)[:2048].encode("utf-8", errors="ignore")).hexdigest() not in test_out_hashes
        ]
        if clean:
            by_task[tname] = clean
            all_out.extend(clean)
    return all_out[:target_samples], by_task


def stream_swe_smith_tool(
    *,
    target_samples: int,
    held_grams: set[str],
    test_inst_ids: set[str],
    test_out_hashes: set[str],
    max_scan_rows: int = 8_000,
    max_struct_expand: int = 32,
) -> tuple[list[SpotlightSample], dict[str, list[SpotlightSample]]]:
    """Stream MIT SWE-smith resolved tool trajectories."""
    from datasets import load_dataset

    ds = load_dataset("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True)
    by_task: dict[str, list[SpotlightSample]] = {}
    all_out: list[SpotlightSample] = []
    seen_tasks: set[str] = set()
    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > max_scan_rows or len(all_out) >= target_samples:
            break
        if not bool(row.get("resolved")):
            continue
        inst = str(row.get("instance_id") or "").strip()
        if not inst or inst in seen_tasks or _is_quarantined_task(inst, test_inst_ids):
            continue
        seen_tasks.add(inst)
        raw_msgs = row.get("messages")
        try:
            msgs = json.loads(raw_msgs) if isinstance(raw_msgs, str) else list(raw_msgs or [])
        except Exception:
            continue
        patch = str(row.get("patch") or "")
        mined = mine_utility_samples_from_trajectory(
            task_id=inst,
            messages=msgs,
            patch_text=patch,
            domain_tag="swesmith",
            held_grams=held_grams,
            max_per_task=2,
            repo_id=str(row.get("repo") or ""),
            max_struct_expand=max_struct_expand,
        )
        clean = [
            s for s in mined
            if hashlib.md5("\n".join(s.lines)[:2048].encode("utf-8", errors="ignore")).hexdigest() not in test_out_hashes
        ]
        if clean:
            by_task[inst] = clean
            all_out.extend(clean)
    return all_out[:target_samples], by_task


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Fovea-3B v6_agent_hf dataset (v5_hf + 2026 Agent Utility trajectories)")
    ap.add_argument("--v5-dir", type=Path, default=None, help="Existing v5_hf dir to extend (if omitted, utility-only dry run)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--squeez-test-file", type=Path, default=None, help="Optional local canonical_test.jsonl for strict quarantine")
    ap.add_argument("--n-rebench", type=int, default=2600, help="Target utility samples from SWE-rebench v2.1")
    ap.add_argument("--n-swesmith", type=int, default=1900, help="Target utility samples from SWE-smith tool")
    ap.add_argument("--n-xwin-utility", type=int, default=260, help="Extra cross-window bundles built from v6 utility samples")
    ap.add_argument("--max-struct-expand", type=int, default=32, help="Max enclosing function body expansion lines (0=disable struct expansion)")
    ap.add_argument("--max-gold-lines", type=int, default=0, help="Optional cap on total gold_lines per mined utility sample (e.g. 24 or 32; 0=no extra cap)")
    ap.add_argument("--heldout-fixture", type=Path, default=Path("/content/fovea/data/v3/heldout_31_eval.jsonl"))
    ap.add_argument("--max-scan-rebench", type=int, default=12000)
    ap.add_argument("--max-scan-swesmith", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    held_grams = _load_heldout_6grams(args.heldout_fixture if args.heldout_fixture.is_file() else None)

    test_inst_ids: set[str] = set()
    test_out_hashes: set[str] = set()
    if args.squeez_test_file is not None and args.squeez_test_file.is_file():
        _, test_inst_ids, test_out_hashes = _extract_test_guards(args.squeez_test_file)

    print(f"Mining 2026 SWE-rebench v2.1 (target={args.n_rebench})...", flush=True)
    rb_all, rb_tasks = stream_swe_rebench_v21(
        target_samples=args.n_rebench,
        held_grams=held_grams,
        test_inst_ids=test_inst_ids,
        test_out_hashes=test_out_hashes,
        max_scan_rows=args.max_scan_rebench,
        max_struct_expand=args.max_struct_expand,
    )
    print(f"  SWE-rebench v2.1 mined: {len(rb_all)} samples across {len(rb_tasks)} distinct tasks ({time.perf_counter()-t0:.1f}s)", flush=True)

    sw_all: list[SpotlightSample] = []
    sw_tasks: dict[str, list[SpotlightSample]] = {}
    if args.n_swesmith > 0:
        t1 = time.perf_counter()
        print(f"Mining SWE-smith tool (target={args.n_swesmith})...", flush=True)
        sw_all, sw_tasks = stream_swe_smith_tool(
            target_samples=args.n_swesmith,
            held_grams=held_grams,
            test_inst_ids=test_inst_ids,
            test_out_hashes=test_out_hashes,
            max_scan_rows=args.max_scan_swesmith,
            max_struct_expand=args.max_struct_expand,
        )
        print(f"  SWE-smith mined: {len(sw_all)} samples across {len(sw_tasks)} distinct tasks ({time.perf_counter()-t1:.1f}s)", flush=True)

    # Optional tight-span cap before splitting
    merged_tasks: dict[str, list[SpotlightSample]] = {}
    for tid, grp in list(rb_tasks.items()) + list(sw_tasks.items()):
        if args.max_gold_lines > 0:
            grp = [s for s in grp if s.is_negative or (1 <= len(s.gold_lines) <= args.max_gold_lines)]
        if grp:
            merged_tasks[tid] = grp

    # Strict owner/repo-level isolation FIRST: zero repository overlap between train and val_utility_repo_ood!
    by_repo: dict[str, list[tuple[str, list[SpotlightSample]]]] = defaultdict(list)
    for tid, grp in merged_tasks.items():
        rk = str((grp[0].meta or {}).get("repo") or _normalize_repo_id(tid))
        by_repo[rk].append((tid, grp))

    repo_keys = sorted(by_repo.keys())
    rng.shuffle(repo_keys)
    n_ood_repos = max(1, int(round(len(repo_keys) * 0.12))) if len(repo_keys) >= 6 else 0
    repo_ood_keys = set(repo_keys[:n_ood_repos])
    train_repo_keys = repo_keys[n_ood_repos:]

    util_repo_ood: list[SpotlightSample] = [
        s for rk in repo_ood_keys for _, grp in by_repo[rk] for s in grp
    ]
    rem_tasks: list[tuple[str, list[SpotlightSample]]] = [
        item for rk in train_repo_keys for item in by_repo[rk]
    ]
    rng.shuffle(rem_tasks)
    n_task_ood = max(1, int(round(len(rem_tasks) * 0.05))) if len(rem_tasks) >= 10 else 0
    util_task_ood: list[SpotlightSample] = [s for _, grp in rem_tasks[:n_task_ood] for s in grp]
    util_train: list[SpotlightSample] = [s for _, grp in rem_tasks[n_task_ood:] for s in grp]

    train_repos_actual = {str((s.meta or {}).get("repo", "")) for s in util_train}
    repo_ood_actual = {str((s.meta or {}).get("repo", "")) for s in util_repo_ood}
    assert not (train_repos_actual & repo_ood_actual), "RepoOOD isolation violated!"
    util_ood = util_repo_ood  # Primary Utility_OOD is strictly repo-disjoint!

    # Cap utility negatives to <= 12%
    pos_u = [s for s in util_train if not s.is_negative]
    neg_u = [s for s in util_train if s.is_negative]
    max_neg = max(1, int(len(pos_u) * 0.14))
    util_train = pos_u + neg_u[:max_neg]

    # Build real Agent-utility cross-window bundles (single-pos + dual-pos scattered!)
    xwin_util = (
        build_cross_window_bundles(rng, pos_u, n_bundles=args.n_xwin_utility)
        if args.n_xwin_utility > 0 and len(pos_u) >= 16
        else []
    )
    util_train.extend(xwin_util)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.v5_dir is not None and (args.v5_dir / "train.jsonl").is_file():
        v5_train = load_jsonl(args.v5_dir / "train.jsonl")
        v5_val = load_jsonl(args.v5_dir / "val.jsonl")
        v5_ood = load_jsonl(args.v5_dir / "val_ood.jsonl")
        train_all = v5_train + util_train
        val_all = v5_val
        ood_all = v5_ood + util_ood
    else:
        train_all = util_train
        val_all = util_ood
        ood_all = util_ood

    rng.shuffle(train_all)
    save_jsonl(train_all, args.out_dir / "train.jsonl")
    save_jsonl(val_all, args.out_dir / "val.jsonl")
    save_jsonl(ood_all, args.out_dir / "val_ood.jsonl")
    save_jsonl(util_repo_ood, args.out_dir / "val_utility_ood.jsonl")
    save_jsonl(util_repo_ood, args.out_dir / "val_utility_repo_ood.jsonl")
    save_jsonl(util_task_ood, args.out_dir / "val_utility_task_ood.jsonl")

    manifest = {
        "n_train_repos": len(train_repos_actual),
        "n_repo_ood_repos": len(repo_ood_actual),
        "repo_overlap_count": len(train_repos_actual & repo_ood_actual),
        "repo_ood_repos": sorted(repo_ood_actual),
        "task_ood_count": len(util_task_ood),
    }
    (args.out_dir / "repo_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    stats = {
        "total_train": len(train_all),
        "total_val": len(val_all),
        "total_val_ood": len(ood_all),
        "utility_train_added": len(util_train),
        "utility_repo_ood_added": len(util_repo_ood),
        "utility_task_ood_added": len(util_task_ood),
        "train_unique_utility_repos": len(train_repos_actual),
        "ood_unique_utility_repos": len(repo_ood_actual),
        "utility_pos_count": len(pos_u),
        "utility_neg_count": len(neg_u[:max_neg]),
        "utility_hard_patch_count": sum(1 for s in pos_u if s.difficulty == "hard"),
        "max_struct_expand": args.max_struct_expand,
        "max_gold_lines": args.max_gold_lines,
        "domain_counts_train": dict(Counter(s.domain for s in train_all).most_common(25)),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== V6_AGENT_HF STATS ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
