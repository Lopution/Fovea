#!/usr/bin/env python3
"""Fovea v3 Coding-Agent-First Zero-LLM Builders (2026 Dual-Source, Red-Team Hardened).

Unifies two 2026 CC-BY-4.0 natural-execution coding sources under ONE red-team-hardened extractor:
  - `nvidia/Open-SWE-Traces` (2026-04..12, CC-BY-4.0, multi-language `swe-rebench-v2` + `scale-swe`)
  - `nebius/Longtail-SWE-trajectories` (2026-10..11, CC-BY-4.0, 13+ long-tail languages & repos)

Red-team P0/P1 invariants enforced by construction:
  - P0-2: Pass 0 harvests long code files (`>=16K/40K`, up to 2,200/2,500 lines) + long CLI (`>=10K`)
    before `max_per_repo` fills.
  - P0-3: Full 1,600-char `user_q` used across ALL filtering, quarantine, and global dedup; symmetric
    35% concise-intent shortening runs ONLY post-dedup keyed by `query_inst_id` (`>=45..280` chars).
  - P0-4: Hardened `_is_mutating_tool_call` + hard ban on mutable working-tree `git diff` + full
    `diff -u` hunk parsing (0 post-edit patch leakage).
  - P1-1: Completely decoupled `git_diff` vs `git_log` quotas & `xneg` pools; proportional
    40% same-traj / 60% cross-repo-error `bash_test_neg` (kills `has_err` shortcut).
  - P1-2: Per-repo cross-repo `xneg` degree cap (`deg <= 2`) prevents giant-component percolation;
    `query_repo` written on every cross-repo negative for `G-14`.
  - P1-4: Multi-ecosystem `bash_test` caps (`py/go/js_ts/rust/jvm/other`) so non-Python build logs thrive.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq

from data_factory.schema import FoveaSample
from data_factory.v2 import normalize_lines
from data_factory.v2.builders_2026 import (
    _BASH_ERR_RE,
    _BASH_TOOLS,
    _NON_CODE_EXT_RE,
    _PERMISSIVE_LICENSES,
    _READ_TOOLS,
    _TEST_OR_CFG_RE,
    _count_hunk_clusters,
    _extract_defined_symbols,
    _has_real_gold_content,
    _is_mutating_tool_call,
    _iter_parquet_rows,
    _norm_repo_path,
    _parse_reference_patch,
    _parse_tool_args,
    _strip_or_keep_line_numbers,
    _window_around_core,
    stable_hash_id,
)
from data_factory.v2.builders_l0 import (
    make_l0_sample,
    wrap_lines_and_remap,
)
from data_factory.v2.builders_v21 import (
    _BARE_LNUM_LINE_RE,
    _GENERIC_CODE_SYMS,
    _GROUPED_GREP_HDR_RE,
    _classify_cli_family,
    _clean_issue_query_v21,
    _clean_nonblank_gold,
    _content_hits_any_symbol,
    _expand_ast_enclosing_blocks,
    _extract_opened_basenames_from_cmd,
    _extract_query_code_symbols,
    _is_bare_working_tree_git_diff,
    _label_git_output,
    _parse_bash_file_view,
    _passes_v21_verified12_guard,
    _strip_cli_trailing_footers,
    _strip_tool_banners,
    _wrap_and_optionally_number,
)
from data_factory.v2.quarantine import (
    QuarantineRegistry,
    assign_disjoint_split,
    canonical_entity_key,
)

_LANG_NORM_MAP: dict[str, str] = {
    "py": "python", "python": "python",
    "go": "go", "golang": "go",
    "rust": "rust", "rs": "rust",
    "typescript": "typescript", "ts": "typescript", "tsx": "typescript",
    "javascript": "javascript", "js": "javascript", "jsx": "javascript",
    "java": "java", "kotlin": "kotlin", "kt": "kotlin", "scala": "scala",
    "php": "php", "c": "c", "cpp": "cpp", "c++": "cpp", "cc": "cpp", "cxx": "cpp", "h": "c", "hpp": "cpp",
    "julia": "julia", "jl": "julia",
    "elixir": "elixir", "ex": "elixir", "exs": "elixir",
    "erlang": "erlang", "erl": "erlang", "hrl": "erlang",
    "haskell": "haskell", "hs": "haskell",
    "lua": "lua", "r": "r",
    "ocaml": "ocaml", "ml": "ocaml", "mli": "ocaml",
    "clojure": "clojure", "clj": "clojure",
    "f#": "fsharp", "fs": "fsharp", "fsharp": "fsharp",
    "dart": "dart", "swift": "swift", "ruby": "ruby", "rb": "ruby",
}

_OSWE_SCAFFOLD_RE = re.compile(
    r"\s*<test_and_patch_integrity>.*?(?:</test_and_patch_integrity>|$)",
    re.IGNORECASE | re.DOTALL,
)
_LT_SCAFFOLD_TAIL_RE = re.compile(
    r"(?:^|\n|\s)(?:(?:#{1,4}\s*)?ADDITIONAL\s+ADVICE\b|"
    r"Since you are given a git repository,\s*you can use git commands|"
    r"(?:For example,\s*if you made a mistake and want to revert your changes,\s*)?you can use `git checkout|"
    r"(?:#{1,4}\s*)?Checklist\b|- \[[ xX]\]\s*I did not perform|"
    r"I want you to list every bullet from this checklist|"
    r"Repository has been uploaded and your shell is currently at|"
    r"\(Current directory:\s*/[^)]+\)\s*bash-\$).*$",
    re.IGNORECASE | re.DOTALL,
)
_POST_EDIT_BODY_RE = re.compile(
    r"(?:File updated\.\s+Please review the changes|Changes applied successfully|"
    r"Successfully replaced\s+\d+|The file .+ has been edited)",
    re.IGNORECASE,
)
_DIRTY_GIT_STATUS_BODY_RE = re.compile(
    r"(?:Changes not staged for commit:|Changes to be committed:|Untracked files:|not staged for commit)",
    re.IGNORECASE,
)
_GIT_STATUS_CMD_RE = re.compile(r"(?:^|[;&\n|]\s*)git(?:\s+(?:-C\s+\S+|--no-pager|-c\s+\S+))*\s+status\b", re.MULTILINE)
_GIT_DIFF_CONTENT_RE = re.compile(r"(?:^diff --git |^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@)", re.MULTILINE)
_GIT_LOG_COMMIT_LINE_RE = re.compile(r"^(?:commit\s+[0-9a-f]{7,40}\b|[0-9a-f]{7,12}\s+\S)")
_LS_CODE_SYNTAX_RE = re.compile(r"(?:^\s*(?:def |func |class |import |package |return |if |for |while |const |let |var |=== |--- )|[{};]{1})")
_POST_EDIT_HIST_RE = re.compile(
    r"(?:bash(?:_terminal)?\(\s*(?:cd\s+[^;)]*[;&]\s*)?(?:edit|replace|create|insert|apply_patch|delete_file)\b|"
    r"\bstr_replace_editor\(\s*(?:str_replace|create|insert|insert_line|undo_edit)\b|"
    r"\b(?:edit_file|write_file|apply_patch|replace_file)\()",
    re.IGNORECASE,
)

_CONCISE_HDR_STRIP_RE = re.compile(
    r"^(?:(?:#+\s*|\*\*)\s*)?(?:"
    r"\[(?:bug|feature(?:\s+request)?|issue|enhancement|rfc|pr|task)\]\s*[:\-]?\s*|"
    r"(?:bug|feature(?:\s+request)?|issue|enhancement|rfc|pr|task)\b\s*[:\-]\s*|"
    r"(?:issue\s+description|describe\s+the\s+bug|bug\s+report|feature\s+request|"
    r"problem\s+statement|description|summary|title|background|overview|motivation|goal)\b(?:\s*\*\*)?\s*[:\-]?\s*"
    r")+",
    re.IGNORECASE,
)


@dataclass
class TrajectoryRecord:
    inst_id: str
    repo: str
    lang: str
    harness: str
    source_dataset: str
    user_q: str
    patch: str
    messages: list[dict[str, Any]]


def _classify_bash_ecosystem(cmd: str, lang: str) -> str:
    cl = cmd.lower()
    if any(k in cl for k in ("go test", "go build", "go vet", "go run")):
        return "go"
    if any(k in cl for k in ("cargo ", "rustc")):
        return "rust"
    if any(k in cl for k in ("npm ", "yarn ", "pnpm ", "npx ", "jest", "vitest", "mocha", "tsc", "eslint", "bun test", "deno test", "node ")):
        return "js_ts"
    if any(k in cl for k in ("mvn ", "gradle", "gradlew", "sbt", "javac")):
        return "jvm"
    if any(k in cl for k in ("pytest", "py.test", "unittest", "python", "mypy", "ruff", "flake8", "pip ", "tox", "nox", "poetry", "uv ")):
        return "py"
    if any(k in cl for k in ("mix ", "rebar3", "julia", "stack test", "cabal", "dotnet ", "dart ", "flutter ", "swift ", "lein ", "dune ", "make", "cmake", "ninja", "meson", "bazel", "gcc", "g++", "clang", "ctest")):
        return "other"
    if lang == "python":
        return "py"
    if lang == "go":
        return "go"
    if lang in ("typescript", "javascript"):
        return "js_ts"
    if lang == "rust":
        return "rust"
    if lang in ("java", "kotlin", "scala"):
        return "jvm"
    return "other"


def _iter_open_swe_shard(pq_path: Path, harness: str) -> Iterator[TrajectoryRecord]:
    for row in _iter_parquet_rows(pq_path, batch_size=32):
        lic = str(row.get("license") or "").strip().lower()
        if lic and lic not in _PERMISSIVE_LICENSES and not any(k in lic for k in ("mit", "apache", "bsd", "isc", "mpl")):
            continue
        repo = str(row.get("repo") or "").strip()
        inst_id = str(row.get("instance_id") or "").strip()
        if not repo or "/" not in repo or not inst_id:
            continue
        md = row.get("metadata") or {}
        rp_raw = md.get("reference_patch") if isinstance(md, dict) else None
        if rp_raw is None:
            rp_raw = row.get("reference_patch") or row.get("patch")
        patch = rp_raw.get("patch", "") if isinstance(rp_raw, dict) else str(rp_raw or "")
        if not patch or "diff --git" not in patch:
            continue
        msgs = row.get("messages") or []
        if isinstance(msgs, str):
            try:
                msgs = json.loads(msgs)
            except Exception:
                continue
        if not msgs:
            continue
        user_q = ""
        for m in msgs:
            if m.get("role") == "user":
                raw_oswe_q = _OSWE_SCAFFOLD_RE.sub("", str(m.get("content") or "")).strip()
                user_q = _clean_issue_query_v21(raw_oswe_q, max_chars=1600)
                if len(user_q) >= 24:
                    break
        if not user_q:
            continue
        lang = _LANG_NORM_MAP.get(str(row.get("language") or "python").strip().lower(), "other")
        yield TrajectoryRecord(
            inst_id=inst_id,
            repo=repo,
            lang=lang,
            harness=harness,
            source_dataset="nvidia/Open-SWE-Traces",
            user_q=user_q,
            patch=patch,
            messages=msgs,
        )


def _iter_longtail_swe_shard(pq_path: Path) -> Iterator[TrajectoryRecord]:
    pf = pq.ParquetFile(pq_path)
    read_cols = [c for c in ("instance_id", "repo", "programming_language", "resolved", "model_patch", "scaffold", "trajectory") if c in set(pf.schema_arrow.names)]
    for batch in pf.iter_batches(batch_size=128, columns=read_cols):
        for row in batch.to_pylist():
            if not row.get("resolved"):
                continue
            repo = str(row.get("repo") or "").strip()
            inst_id = str(row.get("instance_id") or "").strip()
            patch = str(row.get("model_patch") or "")
            raw_tr = row.get("trajectory")
            if not repo or "/" not in repo or not inst_id or not patch or not raw_tr:
                continue
            try:
                tr = json.loads(raw_tr) if isinstance(raw_tr, str) else raw_tr
            except Exception:
                continue
            if not isinstance(tr, dict):
                continue
            raw_q = ""
            for pm in (tr.get("prompts") or []):
                if isinstance(pm, dict) and pm.get("role") == "user":
                    raw_q = str(pm.get("content") or "")
                    break
            if not raw_q:
                for ev in (tr.get("events") or []):
                    if isinstance(ev, dict) and ev.get("type") == "prompt":
                        for pm in (ev.get("messages") or []):
                            if isinstance(pm, dict) and pm.get("role") == "user":
                                raw_q = str(pm.get("content") or "")
                                break
                    if raw_q:
                        break
            raw_q = re.sub(r"^\s*#\s*ISSUE\s+DESCRIPTION\s*", "", raw_q, flags=re.IGNORECASE).strip()
            # Red-Team P1-1 FIX: Strip Longtail-SWE swelike scaffold checklist & shell prompt tail!
            raw_q = _LT_SCAFFOLD_TAIL_RE.sub("", raw_q).strip()
            user_q = _clean_issue_query_v21(raw_q, max_chars=1600)
            if len(user_q) < 20:
                continue

            # Convert event stream -> standard OpenAI-style `messages` list
            msgs: list[dict[str, Any]] = []
            for ev in (tr.get("events") or []):
                if not isinstance(ev, dict):
                    continue
                et = ev.get("type")
                if et == "tool_call":
                    tname = str(ev.get("tool") or "")
                    inp = ev.get("input")
                    if not isinstance(inp, dict):
                        inp = _parse_tool_args(inp)
                    cid = str(ev.get("tool_call_id") or "")
                    msgs.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": cid,
                                    "function": {"name": tname, "arguments": json.dumps(inp, ensure_ascii=False)},
                                }
                            ],
                        }
                    )
                elif et == "tool_result":
                    msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(ev.get("tool_call_id") or ""),
                            "content": str(ev.get("content") or ""),
                        }
                    )
            if not msgs:
                continue
            lang = _LANG_NORM_MAP.get(str(row.get("programming_language") or tr.get("language") or "other").strip().lower(), "other")
            harness = str(row.get("scaffold") or "swelike").strip().lower() or "swelike"
            yield TrajectoryRecord(
                inst_id=f"lt_{inst_id}",
                repo=repo,
                lang=lang,
                harness=harness,
                source_dataset="nebius/Longtail-SWE-trajectories",
                user_q=user_q,
                patch=patch,
                messages=msgs,
            )


_INLINE_SEC_HDR_RE = re.compile(
    r"\s*#{1,4}\s*(?:Issue\s+Description|Describe\s+the\s+bug|Bug\s+Report|Feature\s+Request|"
    r"Problem\s+Statement|Description|Summary|Background|Motivation|Goal|Overview|Checklist|Context|Details)\s*[:\-]?\s*",
    re.IGNORECASE,
)
_INLINE_STOP_HDR_RE = re.compile(
    r"\s*#{1,4}\s*(?:Steps\s+to\s+Reproduce|To\s+Reproduce|Reproduction(?:\s+Steps)?|"
    r"Expected\s+Behaviou?r|Actual\s+Behaviou?r|Environment|System\s+Info|Additional\s+Context)\b.*$",
    re.IGNORECASE | re.DOTALL,
)
_HTML_COMMENT_RE = re.compile(r"<!--.*?(?:-->|$)", re.DOTALL)
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]{0,160}>")
_MD_IMG_LINK_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*.*?```|```[a-zA-Z0-9_-]*.*$", re.DOTALL)
_MD_CHECKBOX_RE = re.compile(r"(?:^|\s)[-*]\s*\[[ xX]\]\s*")
_INLINE_ANY_HASH_HDR_RE = re.compile(r"(?:^|\s)#{1,6}\s+")


def extract_concise_issue_query(full_q: str, *, min_chars: int = 45, max_chars: int = 280) -> str:
    """Extract a clean concise 1-2 sentence real agent intent from a GitHub issue (P0-3/P1-2).

    Strips harness tags, markdown headers, HTML comments/tags, image links, code fences, checkboxes,
    and issue-template boilerplate; guarantees `len >= min_chars` when source allows, never exceeding `max_chars`.
    """
    raw = full_q or ""
    raw = _OSWE_SCAFFOLD_RE.sub(" ", raw)
    raw = _LT_SCAFFOLD_TAIL_RE.sub(" ", raw)
    raw = _HTML_COMMENT_RE.sub(" ", raw)
    raw = _MD_IMG_LINK_RE.sub(" ", raw)
    raw = _HTML_TAG_RE.sub(" ", raw)
    raw = _CODE_FENCE_RE.sub(" ", raw)
    raw = _MD_CHECKBOX_RE.sub(" ", raw)
    m_stop = _INLINE_STOP_HDR_RE.search(raw)
    if m_stop and len(raw[: m_stop.start()].strip()) >= min_chars:
        raw = raw[: m_stop.start()]
    pre = _INLINE_SEC_HDR_RE.sub(". ", raw)
    pre = _INLINE_ANY_HASH_HDR_RE.sub(" ", pre)
    raw_lines = [ln.strip() for ln in pre.splitlines() if ln.strip()]
    cleaned_parts: list[str] = []
    for ln in raw_lines:
        if ln.startswith(("```", "---", "===", "![", "<img", "http://", "https://")):
            continue
        s = re.sub(r"^#+\s*", "", ln).strip()
        s = _CONCISE_HDR_STRIP_RE.sub("", s).strip()
        s = re.sub(r"\s+", " ", s)
        s = re.sub(r"\.\s*\.", ".", s).lstrip(".:- ")
        if len(s) < 6 or s.lower() in ("description", "steps to reproduce", "expected behavior", "actual behavior", "environment", "context", "details"):
            continue
        cleaned_parts.append(s)
        joined = " ".join(cleaned_parts)
        if len(joined) >= min_chars:
            break
    out = " ".join(cleaned_parts).strip() if cleaned_parts else re.sub(r"\s+", " ", pre.strip())
    if len(out) > max_chars:
        cut = out[:max_chars]
        m_end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        if m_end >= min_chars:
            out = cut[: m_end + 1].strip()
        else:
            sp = cut.rfind(" ")
            out = (cut[:sp] if sp >= min_chars else cut).strip()
    # Balance stray single backticks & trim dangling punctuation (P1-2)
    if out.count("`") % 2 == 1:
        idx_bt = out.rfind("`")
        if idx_bt >= min_chars:
            out = out[:idx_bt].strip()
        else:
            out = out.replace("`", "")
    out = re.sub(r"[\s:;,/\-(]+$", "", out).strip()
    if len(out) < min_chars and len(full_q.strip()) >= min_chars:
        flat = re.sub(r"\s+", " ", pre.strip())
        flat = re.sub(r"[\s:;,/\-(]+$", "", flat[:max_chars].rsplit(" ", 1)[0] if len(flat) > max_chars else flat).strip()
        out = flat
    return out


def apply_post_dedup_concise_queries(
    samples: list[FoveaSample],
    *,
    concise_frac: float = 0.35,
    seed: int = 42,
) -> int:
    """Symmetrically shorten `concise_frac` of `code_swe`/`cli_bash` queries AFTER global dedup (P0-3).

    Deterministic per `query_inst_id` so the same underlying issue gets one consistent query style
    across all steps/harnesses and 100% independent of `exists`/`is_closed`/`subkind`.
    """
    n_short = 0
    for s in samples:
        if s.domain not in ("code_swe", "cli_bash"):
            continue
        m = s.meta if s.meta is not None else {}
        q_key = str(m.get("query_inst_id") or m.get("doc_id") or s.sample_id)
        h = int(hashlib.md5(f"{seed}:concise:{q_key}".encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
        m["full_query_orig"] = s.query
        if h < concise_frac:
            short_q = extract_concise_issue_query(s.query)
            if len(short_q) >= 45 and len(short_q) < len(s.query):
                s.query = short_q
                m["query_style"] = "concise"
                n_short += 1
            else:
                m["query_style"] = "full"
        else:
            m["query_style"] = "full"
        s.meta = m
    return n_short


def build_v3_coding_code_and_cli(
    quarantine: QuarantineRegistry,
    *,
    source_kind: str,  # "open_swe" or "longtail_swe"
    parquet_paths: list[Path],
    # S1A: code_swe targets
    target_read_pos: int = 3400,
    target_read_neg: int = 1050,
    target_read_unclosed: int = 950,
    target_read_long_ge16k: int = 900,
    max_python_frac_code: float = 0.48,
    # S1B: cli_bash targets (git_diff and git_log strictly decoupled!)
    target_git_diff_pos: int = 240,
    target_git_diff_neg: int = 85,
    target_git_log_pos: int = 180,
    target_git_log_neg: int = 55,
    target_bash_pos: int = 700,
    target_bash_neg: int = 200,
    target_grep_pos: int = 450,
    target_grep_neg: int = 140,
    target_ls_pos: int = 220,
    target_ls_neg: int = 80,
    target_cli_unclosed: int = 300,
    max_per_repo_code: int = 20,
    max_per_repo_cli: int = 24,
    xneg_max_repo_deg: int = 2,
    seed: int = 42,
) -> tuple[list[FoveaSample], list[FoveaSample]]:
    """Build v3 red-team-hardened `code_swe` + `cli_bash` from `Open-SWE-Traces` or `Longtail-SWE`."""
    assert source_kind in ("open_swe", "longtail_swe")
    rng = random.Random(seed)
    rng_cli = random.Random(seed + 1009)
    tag_pfx = "oswe3" if source_kind == "open_swe" else "ltswe3"

    # Interleave shards across harnesses for balanced repo/language ordering
    harnesses = ("claudecode", "openhands", "sweagent", "opencode", "minisweagent")
    if source_kind == "open_swe":
        by_h: dict[str, list[Path]] = defaultdict(list)
        for p in parquet_paths:
            h = next((x for x in p.parts if x in harnesses), "claudecode")
            by_h[h].append(p)
        iter_shards: list[tuple[str, Path]] = []
        max_len = max((len(v) for v in by_h.values()), default=0)
        for idx in range(max_len):
            for h in harnesses:
                if idx < len(by_h[h]):
                    iter_shards.append((h, by_h[h][idx]))
    else:
        iter_shards = [("swelike", p) for p in parquet_paths]

    targets: dict[str, int] = {
        "read_pos": target_read_pos,
        "read_neg": target_read_neg,
        "read_unclosed": target_read_unclosed,
        "git_diff_pos": target_git_diff_pos,
        "git_diff_neg": target_git_diff_neg,
        "git_log_pos": target_git_log_pos,
        "git_log_neg": target_git_log_neg,
        "bash_test_pos": target_bash_pos,
        "bash_test_neg": target_bash_neg,
        "grep_rg_pos": target_grep_pos,
        "grep_rg_neg": target_grep_neg,
        "ls_find_pos": target_ls_pos,
        "ls_find_neg": target_ls_neg,
        "cli_unclosed": target_cli_unclosed,
    }
    counts: Counter[str] = Counter()
    code_long_ge16k = 0
    code_py_counts: Counter[str] = Counter()
    bash_eco_pos: Counter[str] = Counter()
    cli_long_counts: Counter[str] = Counter()
    uncl_fam_counts: Counter[str] = Counter()
    code_repo_counts: Counter[str] = Counter()
    cli_repo_counts: Counter[str] = Counter()

    # Soft ecosystem caps for `bash_test_pos` so non-Python build logs never get drowned out (P1-4)
    bash_eco_caps = {
        "py": max(20, int(target_bash_pos * 0.36)),
        "go": max(15, int(target_bash_pos * 0.28)),
        "js_ts": max(15, int(target_bash_pos * 0.26)),
        "rust": max(10, int(target_bash_pos * 0.18)),
        "jvm": max(8, int(target_bash_pos * 0.12)),
        "other": max(10, int(target_bash_pos * 0.30)),
    }
    uncl_fam_caps = {
        "grep_rg": max(1, int(target_cli_unclosed * 0.35)),
        "bash_test": max(1, int(target_cli_unclosed * 0.32)),
        "ls_find": max(1, int(target_cli_unclosed * 0.24)),
        "git_diff": max(1, int(target_cli_unclosed * 0.10)),
        "git_log": max(1, int(target_cli_unclosed * 0.12)),
    }
    # Proportional same-traj vs cross-repo negative caps (P1-1 / Red-Team P0-3 length-shortcut fix!)
    same_traj_bash_neg_cap = int(target_bash_neg * 0.40)
    same_traj_grep_neg_cap = int(target_grep_neg * 0.45)
    same_traj_ls_neg_cap = int(target_ls_neg * 0.45)

    code_out: list[FoveaSample] = []
    cli_out: list[FoveaSample] = []
    seen_obs_keys: set[str] = set()
    seen_code_files: set[tuple[str, str]] = set()
    xneg_body_pools: dict[str, list[dict[str, Any]]] = {
        "git_diff": [],
        "git_log": [],
        "bash_test": [],
        "grep_rg": [],
        "ls_find": [],
    }
    xneg_body_seen: set[str] = set()
    xneg_query_pool: list[dict[str, Any]] = []
    xneg_query_seen: set[str] = set()

    def _code_full() -> bool:
        return (
            counts["read_pos"] >= target_read_pos
            and counts["read_neg"] >= target_read_neg
            and counts["read_unclosed"] >= target_read_unclosed
        )

    def _direct_cli_full() -> bool:
        return (
            counts["git_diff_pos"] >= target_git_diff_pos
            and counts["git_log_pos"] >= target_git_log_pos
            and counts["bash_test_pos"] >= target_bash_pos
            and counts["bash_test_neg"] >= same_traj_bash_neg_cap
            and counts["grep_rg_pos"] >= target_grep_pos
            and counts["grep_rg_neg"] >= same_traj_grep_neg_cap
            and counts["ls_find_pos"] >= target_ls_pos
            and counts["ls_find_neg"] >= same_traj_ls_neg_cap
            and counts["cli_unclosed"] >= target_cli_unclosed
        )

    def _pass_done(pass_idx: int) -> bool:
        if pass_idx == 0:
            return code_long_ge16k >= target_read_long_ge16k and _direct_cli_full()
        # Keep scanning Pass 1 until xneg_query_pool has rich coverage AND direct targets are met
        xneg_ready = len(xneg_query_pool) >= min(1500, max(120, (target_git_diff_neg + target_git_log_neg + target_bash_neg) * 3))
        if pass_idx == 1:
            return _code_full() and _direct_cli_full() and xneg_ready
        return _code_full() and _direct_cli_full()

    # Pass 0: long-first (`code >=16K`, `cli >=10K`) before `max_per_repo` fills (P0-2)
    # Pass 1: standard `code` (all lengths) + mid `cli >=4K` + xneg_query_pool
    # Pass 2: short `cli` (`1.2K..4K` for git, `2K..4K` for others) + code top-up (relax py cap)
    # Pass 3: fallback top-up for any remaining direct quotas
    for pass_idx in (0, 1, 2, 3):
        if _pass_done(pass_idx):
            break
        relax_py_cap = pass_idx >= 2
        for si, (shard_h, pq_path) in enumerate(iter_shards):
            if _pass_done(pass_idx):
                break
            before_c, before_cli = len(code_out), len(cli_out)
            rec_iter = (
                _iter_open_swe_shard(pq_path, shard_h)
                if source_kind == "open_swe"
                else _iter_longtail_swe_shard(pq_path)
            )
            for rec in rec_iter:
                if _pass_done(pass_idx):
                    break
                repo_low = rec.repo.lower()
                repo_code_full = code_repo_counts[repo_low] >= max_per_repo_code
                repo_cli_full = cli_repo_counts[repo_low] >= max_per_repo_cli
                need_q_pool = (pass_idx == 1) and (rec.inst_id not in xneg_query_seen) and (len(xneg_query_pool) < 4000)
                if repo_code_full and repo_cli_full and not need_q_pool:
                    continue

                ok_meta, _ = quarantine.check_sample(
                    full_text="",
                    query=rec.user_q,
                    repo=rec.repo,
                    doc_id=rec.inst_id,
                    source_dataset=rec.source_dataset,
                    domain="code_swe",
                )
                if not ok_meta:
                    continue
                if not _passes_v21_verified12_guard(source="", query=rec.user_q, full_text=""):
                    continue

                edited_files, removed_texts, patch_syms = _parse_reference_patch(rec.patch)
                if not edited_files:
                    continue

                # Hard pre-edit cutoff using P0-4 hardened `_is_mutating_tool_call`
                msgs = rec.messages
                first_edit_idx = len(msgs)
                all_edit_args_txt: list[str] = []
                all_read_paths_later: Counter[str] = Counter()
                for mi, m in enumerate(msgs):
                    if m.get("role") == "assistant":
                        for tc in (m.get("tool_calls") or []):
                            fn = str((tc.get("function") or {}).get("name") or tc.get("name") or "")
                            args = _parse_tool_args((tc.get("function") or {}).get("arguments") or tc.get("arguments"))
                            if _is_mutating_tool_call(fn, args):
                                if mi < first_edit_idx:
                                    first_edit_idx = mi
                                all_edit_args_txt.append(json.dumps(args, ensure_ascii=False))
                            if (fn.lower() in _READ_TOOLS) or (fn.lower() == "str_replace_editor" and str(args.get("command") or "").lower() == "view"):
                                rp_i = _norm_repo_path(str(args.get("file_path") or args.get("path") or ""))
                                if rp_i:
                                    all_read_paths_later[rp_i] += 1
                            elif fn.lower() in _BASH_TOOLS:
                                fv_i = _parse_bash_file_view(str(args.get("command") or args.get("cmd") or ""))
                                if fv_i:
                                    all_read_paths_later[fv_i[0]] += 1
                if first_edit_idx == 0:
                    continue
                edit_blob = "\n".join(all_edit_args_txt)

                call_map: dict[str, tuple[str, dict[str, Any], int, str]] = {}
                pending_fifo: deque[tuple[str, dict[str, Any], int, str]] = deque()
                pre_edit_obs: list[tuple[str, dict[str, Any], str, int, str]] = []
                hist_steps: list[str] = []

                for mi, m in enumerate(msgs):
                    if mi >= first_edit_idx:
                        break
                    role = m.get("role")
                    if role == "assistant":
                        for tc in (m.get("tool_calls") or []):
                            fn = str((tc.get("function") or {}).get("name") or tc.get("name") or "")
                            args = _parse_tool_args((tc.get("function") or {}).get("arguments") or tc.get("arguments"))
                            cid = str(tc.get("id") or "")
                            fp_arg = str(args.get("file_path") or args.get("path") or args.get("command") or args.get("cmd") or "")[:90]
                            item = (fn, args, mi, " | ".join(hist_steps[-3:]))
                            if cid:
                                call_map[cid] = item
                            pending_fifo.append(item)
                            hist_steps.append(f"{fn}({fp_arg})")
                    elif role == "tool":
                        cid = str(m.get("tool_call_id") or "")
                        info = call_map.pop(cid, None) if cid else None
                        if info is None and pending_fifo:
                            info = pending_fifo.popleft()
                        if info is None:
                            continue
                        fn, args, call_mi, hist_str = info
                        content = str(m.get("content") or "")
                        if len(content) >= 120:
                            pre_edit_obs.append((fn, args, content, call_mi, hist_str))

                if not pre_edit_obs:
                    continue

                n_obs = len(pre_edit_obs)
                subsequent_opened: list[set[str]] = [set() for _ in range(n_obs)]
                acc_opened: set[str] = set()
                for oi in range(n_obs - 1, -1, -1):
                    subsequent_opened[oi] = set(acc_opened)
                    fn_o, args_o, _, _, _ = pre_edit_obs[oi]
                    acc_opened.update(_extract_opened_basenames_from_cmd(fn_o.lower(), args_o))

                ef_rel_list = list(edited_files.keys())
                # Red-Team P1-5 FIX: Exclude non-code docs/changelogs/configs from CLI positive gold matching!
                cli_ef_rel_list = [ef for ef in ef_rel_list if not _NON_CODE_EXT_RE.search(Path(ef).name)]
                edited_basenames = {Path(ef).name for ef in edited_files}
                edited_code_basenames = {bn for bn in edited_basenames if not _NON_CODE_EXT_RE.search(bn) and len(bn) >= 6}
                sig_patch_syms = {s for s in patch_syms if len(s) >= 6 and s not in _GENERIC_CODE_SYMS}
                long_patch_syms = sorted(s for s in sig_patch_syms if len(s) >= 8)[:30]
                query_code_syms = _extract_query_code_symbols(rec.user_q)

                if need_q_pool:
                    nonempty_hists = [h for _, _, _, _, h in pre_edit_obs if h]
                    xneg_query_seen.add(rec.inst_id)
                    xneg_query_pool.append(
                        {
                            "repo": rec.repo,
                            "inst_id": rec.inst_id,
                            "lang": rec.lang,
                            "split": assign_disjoint_split(
                                canonical_entity_key(repo=rec.repo, source_dataset=rec.source_dataset)
                            ),
                            "user_q": rec.user_q,
                            "hist_str": nonempty_hists[len(nonempty_hists) // 2] if nonempty_hists else "",
                            "ef_rel_list": ef_rel_list,
                            "edited_basenames": set(edited_basenames),
                            "sig_patch_syms": set(sig_patch_syms),
                            "query_code_syms": set(query_code_syms),
                        }
                    )

                emitted_code_traj = 0
                emitted_read_pos_traj = 0
                emitted_read_neg_traj = 0
                emitted_cli_traj = 0
                emitted_cli_pos_traj = 0
                emitted_cli_neg_traj = 0
                seen_read_paths: set[str] = set()

                for oi, (fn, args, content, _mi, hist_str) in enumerate(pre_edit_obs):
                    obs_key = f"{rec.inst_id}:{oi}"
                    if obs_key in seen_obs_keys:
                        continue
                    # Red-Team P0-2 HARD GUARD: Never emit any observation with editor confirmation receipt or mutating history!
                    if _POST_EDIT_BODY_RE.search(content[:1500]) or (hist_str and _POST_EDIT_HIST_RE.search(hist_str)):
                        continue
                    fn_l = fn.lower()
                    is_std_read = (fn_l in _READ_TOOLS) or (
                        fn_l == "str_replace_editor" and str(args.get("command") or "").lower() == "view"
                    )
                    bash_fv: tuple[str, int] | None = None
                    cmd_str = str(args.get("command") or args.get("cmd") or "") if fn_l in _BASH_TOOLS else ""
                    if (not is_std_read) and fn_l in _BASH_TOOLS:
                        bash_fv = _parse_bash_file_view(cmd_str)

                    is_code_obs = is_std_read or (bash_fv is not None)
                    if is_code_obs:
                        if repo_code_full or code_repo_counts[repo_low] >= max_per_repo_code or emitted_code_traj >= 6:
                            continue
                        if pass_idx == 0 and len(content) < 16000:
                            continue
                        if pass_idx == 3 and _code_full():
                            continue
                    else:
                        if pass_idx == 0 and len(content) < 10000:
                            continue
                        elif pass_idx == 1 and len(content) < 4000:
                            continue
                        elif pass_idx == 2 and (len(content) < 1200 or len(content) >= 4000):
                            continue
                        elif pass_idx == 3 and len(content) < 1200:
                            continue

                    raw_lines = _strip_tool_banners(normalize_lines(content))
                    if len(raw_lines) < 15:
                        continue

                    # ==================== S1A: CODE FILE READS ====================
                    if is_code_obs:
                        if len(raw_lines) < 20 or len(raw_lines) > 2200:
                            continue
                        if sum(len(x) + 1 for x in raw_lines) > 160000:
                            continue
                        rel_p = (
                            _norm_repo_path(str(args.get("file_path") or args.get("path") or ""))
                            if is_std_read
                            else bash_fv[0]  # type: ignore[index]
                        )
                        if not rel_p or rel_p in seen_read_paths or (rec.inst_id, rel_p) in seen_code_files:
                            continue
                        seen_read_paths.add(rel_p)

                        matched_ef = None
                        if rel_p in edited_files:
                            matched_ef = rel_p
                        else:
                            for ef in edited_files:
                                if ef.endswith("/" + rel_p) or rel_p.endswith("/" + ef):
                                    matched_ef = ef
                                    break

                        _, orig_linenos, code_lines = _strip_or_keep_line_numbers(raw_lines, strip_nums=True)
                        if bash_fv is not None and bash_fv[1] > 1 and orig_linenos and orig_linenos[0] == 1:
                            off_ln = bash_fv[1] - 1
                            orig_linenos = [x + off_ln for x in orig_linenos]
                        if len(orig_linenos) >= 2 and any(b <= a for a, b in zip(orig_linenos, orig_linenos[1:])):
                            start_n = orig_linenos[0] if orig_linenos[0] >= 1 else 1
                            orig_linenos = list(range(start_n, start_n + len(code_lines)))
                        if len(code_lines) < 20 or code_lines[0].lstrip().startswith("OBSERVATION:"):
                            continue

                        ext = Path(rel_p).suffix.lstrip(".").lower()
                        file_lang = _LANG_NORM_MAP.get(ext, rec.lang)
                        add_linenos = rng.random() < 0.50
                        hist_val = hist_str if (hist_str and rng.random() < 0.35) else ""

                        def _py_ok(sub_k: str, tgt_n: int) -> bool:
                            if relax_py_cap or file_lang != "python" or source_kind == "longtail_swe":
                                return True
                            return code_py_counts[sub_k] < int(tgt_n * max_python_frac_code)

                        if matched_ef is not None:
                            target_1b = edited_files[matched_ef]
                            ln_to_idx = {lno: idx for idx, lno in enumerate(orig_linenos)}
                            anchors: set[int] = set()
                            if bash_fv is None or bash_fv[1] >= 1:
                                anchors = {ln_to_idx[t] for t in target_1b if t in ln_to_idx}
                            if not anchors and removed_texts.get(matched_ef):
                                for rtxt in removed_texts[matched_ef]:
                                    for i_l, cl in enumerate(code_lines):
                                        if rtxt in cl:
                                            anchors.add(i_l)
                            if not anchors:
                                continue

                            n_clust = _count_hunk_clusters(anchors, gap=5)
                            span_frac = (max(anchors) - min(anchors)) / float(max(len(code_lines) - 1, 1))
                            # Red-Team Round-2 P0-3 FIX: Cap Pass 0 (>=16K) read_unclosed at 45% & read_pos at 50%
                            # while allowing read_neg up to 65% in Pass 0 so code_swe lengths balance across labels!
                            uncl_pass_cap = int(target_read_unclosed * 0.45) if pass_idx == 0 else target_read_unclosed
                            if (
                                n_clust >= 3
                                and span_frac >= 0.55
                                and len(code_lines) >= 35
                                and counts["read_unclosed"] < uncl_pass_cap
                                and _py_ok("read_unclosed", target_read_unclosed)
                            ):
                                w_lines, _ = _wrap_and_optionally_number(code_lines, orig_linenos, set(), add_linenos=add_linenos)
                                if len(w_lines) > 2500:
                                    continue
                                full_t = "\n".join(w_lines)
                                if not _passes_v21_verified12_guard(source="code_file", query=rec.user_q, full_text=full_t):
                                    continue
                                ok_q, _ = quarantine.check_sample(
                                    full_text=full_t, query=rec.user_q, repo=rec.repo, doc_id=rec.inst_id,
                                    source_dataset=rec.source_dataset, domain="code_swe", source="code_file",
                                )
                                if not ok_q:
                                    continue
                                samp = make_l0_sample(
                                    sample_id=f"{tag_pfx}_{rec.harness}_{stable_hash_id(rec.inst_id, str(oi), 'uncl')}",
                                    domain="code_swe", source="code_file", query=rec.user_q, lines=w_lines,
                                    core_lines=set(), doc_type="code", lang=file_lang, repo=rec.repo,
                                    doc_id=rec.inst_id, source_dataset=rec.source_dataset,
                                    cognitive={"exists": 1, "is_closed": 0, "conflict_or_override": 0},
                                    apply_landmarks=False, has_line_labels=False,
                                    extra_meta={
                                        "history": hist_val, "is_post_edit": False, "harness": rec.harness,
                                        "subkind": "read_unclosed", "from_bash_view": bash_fv is not None,
                                        "has_line_numbers": add_linenos, "n_hunk_clusters": n_clust,
                                        "query_inst_id": rec.inst_id,
                                    },
                                )
                                if samp is not None:
                                    code_out.append(samp)
                                    seen_obs_keys.add(obs_key)
                                    seen_code_files.add((rec.inst_id, rel_p))
                                    counts["read_unclosed"] += 1
                                    if file_lang == "python":
                                        code_py_counts["read_unclosed"] += 1
                                    if len(full_t) >= 16000:
                                        code_long_ge16k += 1
                                    code_repo_counts[repo_low] += 1
                                    emitted_code_traj += 1
                                continue

                            pos_pass_cap = int(target_read_pos * 0.50) if pass_idx == 0 else target_read_pos
                            if counts["read_pos"] >= pos_pass_cap or emitted_read_pos_traj >= 3:
                                continue
                            if not _py_ok("read_pos", target_read_pos):
                                continue
                            expanded_gold = _expand_ast_enclosing_blocks(code_lines, anchors, lang=file_lang)
                            expanded_gold = _clean_nonblank_gold(code_lines, expanded_gold)
                            if not expanded_gold:
                                continue
                            w_lines, w_gold = _wrap_and_optionally_number(code_lines, orig_linenos, expanded_gold, add_linenos=add_linenos)
                            w_gold = _clean_nonblank_gold(w_lines, w_gold)
                            if len(w_lines) > 2500 or not w_gold:
                                continue
                            w_ratio = len(w_gold) / float(len(w_lines))
                            if w_ratio > 0.65 or w_ratio < 0.004 or not _has_real_gold_content(w_lines, w_gold):
                                continue
                            full_t = "\n".join(w_lines)
                            if not _passes_v21_verified12_guard(source="code_file", query=rec.user_q, full_text=full_t):
                                continue
                            ok_q, _ = quarantine.check_sample(
                                full_text=full_t, query=rec.user_q, repo=rec.repo, doc_id=rec.inst_id,
                                source_dataset=rec.source_dataset, domain="code_swe", source="code_file",
                            )
                            if not ok_q:
                                continue
                            samp = make_l0_sample(
                                sample_id=f"{tag_pfx}_{rec.harness}_{stable_hash_id(rec.inst_id, str(oi), 'pos')}",
                                domain="code_swe", source="code_file", query=rec.user_q, lines=w_lines,
                                core_lines=w_gold, doc_type="code", lang=file_lang, repo=rec.repo,
                                doc_id=rec.inst_id, source_dataset=rec.source_dataset,
                                cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 0},
                                apply_landmarks=False,
                                extra_meta={
                                    "history": hist_val, "is_post_edit": False, "harness": rec.harness,
                                    "subkind": "read_pos", "from_bash_view": bash_fv is not None,
                                    "has_line_numbers": add_linenos, "n_raw_anchors": len(anchors),
                                    "n_ast_expanded": len(expanded_gold), "query_inst_id": rec.inst_id,
                                },
                            )
                            if samp is not None:
                                code_out.append(samp)
                                seen_obs_keys.add(obs_key)
                                seen_code_files.add((rec.inst_id, rel_p))
                                counts["read_pos"] += 1
                                if file_lang == "python":
                                    code_py_counts["read_pos"] += 1
                                if len(full_t) >= 16000:
                                    code_long_ge16k += 1
                                code_repo_counts[repo_low] += 1
                                emitted_code_traj += 1
                                emitted_read_pos_traj += 1
                        else:
                            if counts["read_neg"] >= target_read_neg or emitted_read_neg_traj >= 1:
                                continue
                            if not _py_ok("read_neg", target_read_neg):
                                continue
                            if _TEST_OR_CFG_RE.search(rel_p) or _NON_CODE_EXT_RE.search(rel_p):
                                continue
                            bn = Path(rel_p).name
                            stem = Path(rel_p).stem
                            if bn in edited_basenames or len(stem) < 4:
                                continue
                            if all_read_paths_later.get(rel_p, 0) > 1:
                                continue
                            if stem in rec.patch or bn in edit_blob:
                                continue
                            def_syms = _extract_defined_symbols(code_lines)
                            if not def_syms or (def_syms & patch_syms):
                                continue
                            w_lines, _ = _wrap_and_optionally_number(code_lines, orig_linenos, set(), add_linenos=add_linenos)
                            if len(w_lines) > 2500:
                                continue
                            full_t = "\n".join(w_lines)
                            if not _passes_v21_verified12_guard(source="code_file", query=rec.user_q, full_text=full_t):
                                continue
                            ok_q, _ = quarantine.check_sample(
                                full_text=full_t, query=rec.user_q, repo=rec.repo, doc_id=rec.inst_id,
                                source_dataset=rec.source_dataset, domain="code_swe", source="code_file",
                            )
                            if not ok_q:
                                continue
                            samp = make_l0_sample(
                                sample_id=f"{tag_pfx}_{rec.harness}_{stable_hash_id(rec.inst_id, str(oi), 'neg')}",
                                domain="code_swe", source="code_file", query=rec.user_q, lines=w_lines,
                                core_lines=set(), doc_type="code", lang=file_lang, repo=rec.repo,
                                doc_id=rec.inst_id, source_dataset=rec.source_dataset,
                                cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                                apply_landmarks=False,
                                extra_meta={
                                    "history": hist_val, "is_post_edit": False, "harness": rec.harness,
                                    "subkind": "read_deadend", "from_bash_view": bash_fv is not None,
                                    "has_line_numbers": add_linenos, "query_inst_id": rec.inst_id,
                                },
                            )
                            if samp is not None:
                                code_out.append(samp)
                                seen_obs_keys.add(obs_key)
                                seen_code_files.add((rec.inst_id, rel_p))
                                counts["read_neg"] += 1
                                if file_lang == "python":
                                    code_py_counts["read_neg"] += 1
                                if len(full_t) >= 16000:
                                    code_long_ge16k += 1
                                code_repo_counts[repo_low] += 1
                                emitted_code_traj += 1
                                emitted_read_neg_traj += 1
                        continue

                    # ==================== S1B: PRE-EDIT CLI OUTPUTS ====================
                    if fn_l in _BASH_TOOLS or fn_l in ("grep", "glob"):
                        # Red-Team Round-2 P1-1: Drop `git status` commands and dirty working-tree outputs completely!
                        if _GIT_STATUS_CMD_RE.search(cmd_str) or _DIRTY_GIT_STATUS_BODY_RE.search(content[:4000]):
                            continue
                        fam = _classify_cli_family(fn_l, cmd_str, content)
                        if fam is None:
                            continue
                        # P0-4 / P1-1: Hard ban on working-tree `git diff` (including chained `&&`/`;` subcommands!)
                        if fam == "git" and _is_bare_working_tree_git_diff(cmd_str):
                            continue
                        if fam != "git" and len(content) < 2000:
                            continue
                        raw_lines = _strip_cli_trailing_footers(raw_lines)
                        if len(raw_lines) < 15:
                            continue
                        if len(raw_lines) > 3500:
                            raw_lines = raw_lines[:3500]
                        raw_chars = sum(len(x) + 1 for x in raw_lines)
                        is_long_cli = raw_chars >= 10000
                        has_err = bool(_BASH_ERR_RE.search(content))

                        # Red-Team Round-2 P1-2: Strict CLI content validators (zero Markdown/source misfires!)
                        if fam == "ls_find":
                            nb_ls = [x for x in raw_lines[:80] if x.strip()]
                            if nb_ls:
                                code_like = sum(1 for x in nb_ls if _LS_CODE_SYNTAX_RE.search(x)) / float(len(nb_ls))
                                if code_like >= 0.20:
                                    continue

                        ef_parents = {str(Path(ef).parent) for ef in cli_ef_rel_list if str(Path(ef).parent) not in ("", ".")}
                        core_b: set[int] = set()
                        has_edited_hit = False
                        has_sym_hit = False
                        git_info: dict[str, Any] = {}
                        if fam == "git":
                            if cli_ef_rel_list:
                                core_b, git_info = _label_git_output(
                                    raw_lines, cmd_str=cmd_str, edited_files=edited_files,
                                    removed_texts=removed_texts, ef_rel_list=cli_ef_rel_list,
                                    edited_code_basenames=edited_code_basenames,
                                    long_patch_syms=long_patch_syms, repo=rec.repo,
                                )
                                has_edited_hit = bool(git_info.get("has_ef_hit", False))
                                has_sym_hit = bool(git_info.get("has_sym_hit", False))
                        else:
                            for li, ln in enumerate(raw_lines):
                                ln_s = ln.strip()
                                if not ln_s:
                                    continue
                                hit_ef = any(ef in ln for ef in cli_ef_rel_list)
                                if (not hit_ef) and edited_code_basenames:
                                    if fam == "ls_find":
                                        if any(ep in cmd_str for ep in ef_parents) or "/" in ln:
                                            hit_ef = any(bn in ln for bn in edited_code_basenames)
                                    else:
                                        hit_ef = any(bn in ln for bn in edited_code_basenames)
                                hit_sym = bool(long_patch_syms) and any(sym in ln for sym in long_patch_syms)
                                if hit_ef:
                                    has_edited_hit = True
                                if hit_sym:
                                    has_sym_hit = True
                                if fam == "grep_rg":
                                    if hit_ef:
                                        core_b.add(li)
                                        if ":" not in ln_s:
                                            j = li + 1
                                            while j < len(raw_lines) and j <= li + 25:
                                                nxt = raw_lines[j].strip()
                                                if not nxt or _GROUPED_GREP_HDR_RE.match(nxt):
                                                    break
                                                if _BARE_LNUM_LINE_RE.match(nxt) or ":" in nxt:
                                                    core_b.add(j)
                                                else:
                                                    break
                                                j += 1
                                elif fam == "ls_find":
                                    if hit_ef:
                                        core_b.add(li)
                                elif fam == "bash_test":
                                    if hit_ef:
                                        core_b.add(li)
                                    elif _BASH_ERR_RE.search(ln) or ln_s.startswith(("File \"", "E       ", "FAILED ", "--- FAIL:")):
                                        core_b.add(li)
                                    elif hit_sym and has_err:
                                        core_b.add(li)

                        # Decouple `git_diff` vs `git_log` strictly (P1-1!) + enforce strict content validators (Round-2 P1-2!)
                        is_git_diff = bool(fam == "git" and git_info.get("is_git_diff", False))
                        git_skip_pos = bool(fam == "git" and git_info.get("skip_pos", False))
                        if fam == "git":
                            if is_git_diff:
                                if not _GIT_DIFF_CONTENT_RE.search("\n".join(raw_lines[:150])):
                                    continue
                                eff_fam = "git_diff"
                            else:
                                n_commit_lns = sum(1 for x in raw_lines[:200] if _GIT_LOG_COMMIT_LINE_RE.match(x.strip()))
                                if n_commit_lns < 1:
                                    continue
                                eff_fam = "git_log"
                        elif fam == "grep_rg" and core_b and not any(":" in raw_lines[g] for g in core_b):
                            eff_fam = "ls_find"
                        else:
                            eff_fam = fam

                        # Collect eligible CLI observations into decoupled cross-repo xneg pools (including >=4.5K grep/ls for P0-3!)
                        if eff_fam in xneg_body_pools and obs_key not in xneg_body_seen and len(xneg_body_pools[eff_fam]) < 2500:
                            if (
                                eff_fam in ("git_diff", "git_log")
                                or (eff_fam == "bash_test" and has_err)
                                or (eff_fam in ("grep_rg", "ls_find") and raw_chars >= 4500)
                            ):
                                xneg_body_seen.add(obs_key)
                                xneg_body_pools[eff_fam].append(
                                    {
                                        "obs_key": obs_key,
                                        "inst_id": rec.inst_id,
                                        "repo": rec.repo,
                                        "lang": rec.lang,
                                        "harness": rec.harness,
                                        "split": assign_disjoint_split(
                                            canonical_entity_key(repo=rec.repo, source_dataset=rec.source_dataset)
                                        ),
                                        "raw_lines": list(raw_lines),
                                        "raw_chars": raw_chars,
                                        "has_diff": is_git_diff,
                                        "has_err": has_err,
                                    }
                                )

                        if repo_cli_full or cli_repo_counts[repo_low] >= max_per_repo_cli or emitted_cli_traj >= (6 if is_long_cli else 4):
                            continue

                        work_lines = raw_lines
                        work_core = set(core_b)
                        if raw_chars > 65000:
                            if work_core:
                                work_lines, work_core = _window_around_core(work_lines, work_core, rng_cli, max_chars=rng_cli.randint(24000, 56000))
                            else:
                                st_c = 0 if is_git_diff else rng_cli.randint(0, max(1, len(work_lines) // 2))
                                sub_w: list[str] = []
                                acc_w = 0
                                cap_w = rng_cli.randint(18000, 52000)
                                for xln in work_lines[st_c:]:
                                    sub_w.append(xln)
                                    acc_w += len(xln) + 1
                                    if acc_w >= cap_w:
                                        break
                                work_lines = sub_w
                            raw_chars = sum(len(x) + 1 for x in work_lines)
                            is_long_cli = raw_chars >= 10000

                        hist_val = hist_str if (hist_str and rng_cli.random() < 0.35) else ""
                        eff_pos_key = f"{eff_fam}_pos"
                        eff_neg_key = f"{eff_fam}_neg"

                        # 1. `cli_unclosed` (Red-Team Round-2 P0-3 FIX: cap Pass 0 >=10K at 15% per family AND crop 55%
                        #    of >8.5K unclosed bash_test/git_diff/git_log cleanly to 3.5K-8K so length matches pos!)
                        git_uncl_ok = (not is_git_diff) or (git_skip_pos and bool(git_info.get("allow_unclosed", False)))
                        eff_uncl_cap = (
                            max(1, int(uncl_fam_caps[eff_fam] * 0.15))
                            if pass_idx == 0
                            else uncl_fam_caps[eff_fam]
                        )
                        if (
                            counts["cli_unclosed"] < target_cli_unclosed
                            and uncl_fam_counts[eff_fam] < eff_uncl_cap
                            and git_uncl_ok
                            and len(work_lines) >= 20
                            and len(work_core) >= 4
                            and has_edited_hit
                        ):
                            uncl_lines = work_lines
                            uncl_core = set(work_core)
                            if (
                                eff_fam in ("bash_test", "git_diff", "git_log")
                                and sum(len(x) + 1 for x in uncl_lines) > 8500
                                and rng_cli.random() < 0.55
                            ):
                                cap_u = rng_cli.randint(3500, 8200)
                                cand_l, cand_c = _window_around_core(uncl_lines, uncl_core, rng_cli, max_chars=cap_u)
                                if len(cand_l) >= 20 and len(cand_c) >= 4:
                                    uncl_lines, uncl_core = cand_l, cand_c
                            n_c_cli = int(git_info.get("n_matched_hunks", 0)) if (is_git_diff and uncl_lines is work_lines) else _count_hunk_clusters(uncl_core, gap=4)
                            span_cli = (max(uncl_core) - min(uncl_core)) / float(max(len(uncl_lines) - 1, 1))
                            if n_c_cli >= 3 and span_cli >= 0.45:
                                w_lines, _ = wrap_lines_and_remap(uncl_lines, set(), max_line_chars=950)
                                full_t = "\n".join(w_lines)
                                if _passes_v21_verified12_guard(source="bash_output", query=rec.user_q, full_text=full_t):
                                    ok_q, _ = quarantine.check_sample(
                                        full_text=full_t, query=rec.user_q, repo=rec.repo, doc_id=rec.inst_id,
                                        source_dataset=rec.source_dataset, domain="cli_bash", source="bash_output",
                                    )
                                    if ok_q:
                                        samp = make_l0_sample(
                                            sample_id=f"{tag_pfx}_{rec.harness}_{stable_hash_id(rec.inst_id, str(oi), eff_fam, 'uncl')}",
                                            domain="cli_bash", source="bash_output", query=rec.user_q, lines=w_lines,
                                            core_lines=set(), doc_type="log", lang=rec.lang, repo=rec.repo,
                                            doc_id=rec.inst_id, source_dataset=rec.source_dataset,
                                            cognitive={"exists": 1, "is_closed": 0, "conflict_or_override": 0},
                                            apply_landmarks=False, has_line_labels=False,
                                            extra_meta={
                                                "history": hist_val, "is_post_edit": False, "harness": rec.harness,
                                                "subkind": "cli_unclosed", "cli_family": eff_fam,
                                                "has_diff": is_git_diff, "has_err": has_err,
                                                "doc_chars": len(full_t), "query_inst_id": rec.inst_id,
                                            },
                                        )
                                        if samp is not None:
                                            cli_out.append(samp)
                                            seen_obs_keys.add(obs_key)
                                            counts["cli_unclosed"] += 1
                                            uncl_fam_counts[eff_fam] += 1
                                            if len(full_t) >= 10000:
                                                cli_long_counts["cli_unclosed"] += 1
                                            cli_repo_counts[repo_low] += 1
                                            emitted_cli_traj += 1
                                            continue

                        # 2. Positive CLI (`git_diff_pos`, `git_log_pos`, `bash_test_pos`, `grep_rg_pos`, `ls_find_pos`)
                        pos_ready = bool(work_core) and (not git_skip_pos) and (
                            has_edited_hit or (eff_fam == "bash_test" and has_err)
                        )
                        if pos_ready and counts[eff_pos_key] < targets[eff_pos_key] and emitted_cli_pos_traj < (4 if is_long_cli else 2):
                            eco = _classify_bash_ecosystem(cmd_str, rec.lang) if eff_fam == "bash_test" else ""
                            if eff_fam == "bash_test" and pass_idx < 3 and bash_eco_pos[eco] >= bash_eco_caps.get(eco, target_bash_pos):
                                continue
                            exp_core = set(work_core)
                            if eff_fam == "bash_test":
                                for g in list(work_core):
                                    for d in (-1, 1):
                                        if 0 <= g + d < len(work_lines) and work_lines[g + d].strip():
                                            exp_core.add(g + d)
                            w_lines, w_core = wrap_lines_and_remap(work_lines, exp_core, max_line_chars=950)
                            w_core = _clean_nonblank_gold(w_lines, w_core)
                            w_ratio = len(w_core) / float(max(len(w_lines), 1))
                            max_pos_ratio = 0.60 if eff_fam == "git_diff" else 0.55
                            if (
                                len(w_lines) >= 15
                                and w_core
                                and 0.004 <= w_ratio <= max_pos_ratio
                                and _has_real_gold_content(w_lines, w_core)
                                and (eff_fam != "grep_rg" or any(":" in w_lines[g] for g in w_core))
                            ):
                                full_t = "\n".join(w_lines)
                                if _passes_v21_verified12_guard(source="bash_output", query=rec.user_q, full_text=full_t):
                                    ok_q, _ = quarantine.check_sample(
                                        full_text=full_t, query=rec.user_q, repo=rec.repo, doc_id=rec.inst_id,
                                        source_dataset=rec.source_dataset, domain="cli_bash", source="bash_output",
                                    )
                                    if ok_q:
                                        samp = make_l0_sample(
                                            sample_id=f"{tag_pfx}_{rec.harness}_{stable_hash_id(rec.inst_id, str(oi), eff_fam, 'pos')}",
                                            domain="cli_bash", source="bash_output", query=rec.user_q, lines=w_lines,
                                            core_lines=w_core, doc_type="log", lang=rec.lang, repo=rec.repo,
                                            doc_id=rec.inst_id, source_dataset=rec.source_dataset,
                                            cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 0},
                                            apply_landmarks=False,
                                            extra_meta={
                                                "history": hist_val, "is_post_edit": False, "harness": rec.harness,
                                                "subkind": eff_pos_key, "cli_family": eff_fam,
                                                "git_diff_mode": str(git_info.get("git_diff_mode") or ""),
                                                "bash_eco": eco, "has_diff": is_git_diff, "has_err": has_err,
                                                "doc_chars": len(full_t), "query_inst_id": rec.inst_id,
                                            },
                                        )
                                        if samp is not None:
                                            cli_out.append(samp)
                                            seen_obs_keys.add(obs_key)
                                            counts[eff_pos_key] += 1
                                            if eco:
                                                bash_eco_pos[eco] += 1
                                            if len(full_t) >= 10000:
                                                cli_long_counts[eff_pos_key] += 1
                                            cli_repo_counts[repo_low] += 1
                                            emitted_cli_traj += 1
                                            emitted_cli_pos_traj += 1
                                            continue

                        # 3. Same-trajectory true negatives (40% bash_test_neg, 45% grep_rg_neg/ls_find_neg;
                        #    remainder comes from length-matched cross-repo xneg pools so neg/pos lengths match!)
                        if eff_fam == "bash_test":
                            same_cap = same_traj_bash_neg_cap
                        elif eff_fam == "grep_rg":
                            same_cap = same_traj_grep_neg_cap
                        elif eff_fam == "ls_find":
                            same_cap = same_traj_ls_neg_cap
                        elif eff_fam in ("git_diff", "git_log"):
                            same_cap = 0
                        else:
                            same_cap = targets[eff_neg_key]
                        if (
                            (not work_core)
                            and counts[eff_neg_key] < same_cap
                            and emitted_cli_neg_traj < (3 if is_long_cli else 2)
                        ):
                            if eff_fam == "grep_rg":
                                nb_sample = [x for x in work_lines[:40] if x.strip()]
                                if nb_sample:
                                    bare_frac = sum(1 for x in nb_sample if _BARE_LNUM_LINE_RE.match(x)) / float(len(nb_sample))
                                    if bare_frac >= 0.25:
                                        continue
                            if any(ef in content for ef in ef_rel_list):
                                continue
                            if any(bn in content for bn in edited_basenames if len(bn) >= 4):
                                continue
                            if any(sym in content for sym in sig_patch_syms):
                                continue
                            if _content_hits_any_symbol(content, query_code_syms):
                                continue
                            sub_op = subsequent_opened[oi]
                            if sub_op and any(op in content for op in sub_op):
                                continue
                            if eff_fam == "bash_test" and has_err:
                                continue
                            w_lines, _ = wrap_lines_and_remap(work_lines, set(), max_line_chars=950)
                            if len(w_lines) < 15:
                                continue
                            full_t = "\n".join(w_lines)
                            if not _passes_v21_verified12_guard(source="bash_output", query=rec.user_q, full_text=full_t):
                                continue
                            ok_q, _ = quarantine.check_sample(
                                full_text=full_t, query=rec.user_q, repo=rec.repo, doc_id=rec.inst_id,
                                source_dataset=rec.source_dataset, domain="cli_bash", source="bash_output",
                            )
                            if ok_q:
                                samp = make_l0_sample(
                                    sample_id=f"{tag_pfx}_{rec.harness}_{stable_hash_id(rec.inst_id, str(oi), eff_fam, 'neg')}",
                                    domain="cli_bash", source="bash_output", query=rec.user_q, lines=w_lines,
                                    core_lines=set(), doc_type="log", lang=rec.lang, repo=rec.repo,
                                    doc_id=rec.inst_id, source_dataset=rec.source_dataset,
                                    cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                                    apply_landmarks=False,
                                    extra_meta={
                                        "history": hist_val, "is_post_edit": False, "harness": rec.harness,
                                        "subkind": eff_neg_key, "cli_family": eff_fam,
                                        "has_diff": is_git_diff, "has_err": has_err,
                                        "doc_chars": len(full_t), "query_inst_id": rec.inst_id,
                                    },
                                )
                                if samp is not None:
                                    cli_out.append(samp)
                                    seen_obs_keys.add(obs_key)
                                    counts[eff_neg_key] += 1
                                    if len(full_t) >= 10000:
                                        cli_long_counts[eff_neg_key] += 1
                                    cli_repo_counts[repo_low] += 1
                                    emitted_cli_traj += 1
                                    emitted_cli_neg_traj += 1

            print(
                f"[{tag_pfx} p{pass_idx}] shard {si + 1}/{len(iter_shards)} ({shard_h}): "
                f"+code={len(code_out) - before_c} +cli={len(cli_out) - before_cli} "
                f"gd_pos={counts['git_diff_pos']} bt_pos={counts['bash_test_pos']} code16k={code_long_ge16k}",
                flush=True,
            )

    # ==================== CROSS-REPO SAME-LANGUAGE NEGATIVES WITH DEGREE CAP (P1-1, P1-2) ====================
    emitted_body_md5s: set[str] = set()
    for s in code_out + cli_out:
        b8 = "\n".join(s.lines or ())[:8000].strip()
        if len(b8) >= 300:
            emitted_body_md5s.add(hashlib.md5(b8.encode("utf-8", errors="ignore")).hexdigest())

    xneg_q_by_ls: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    xneg_q_by_s: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for qi in xneg_query_pool:
        xneg_q_by_ls[(qi["lang"], qi["split"])].append(qi)
        xneg_q_by_s[qi["split"]].append(qi)
    for lst in xneg_q_by_ls.values():
        rng_cli.shuffle(lst)
    for lst in xneg_q_by_s.values():
        rng_cli.shuffle(lst)

    xneg_repo_deg: Counter[str] = Counter()
    used_q_inst: set[str] = set()

    for fam in ("git_diff", "git_log", "bash_test", "grep_rg", "ls_find"):
        neg_key = f"{fam}_neg"
        need = max(0, targets[neg_key] - counts[neg_key])
        if need <= 0:
            continue
        cands = [b for b in xneg_body_pools[fam] if b["obs_key"] not in seen_obs_keys]
        rng_cli.shuffle(cands)
        # Prefer unused repos first to prevent giant-component percolation (P1-2); for grep/ls prefer >=7K bodies!
        long_thr = 7000 if fam in ("grep_rg", "ls_find") else 10000
        cands.sort(key=lambda b: (xneg_repo_deg[b["repo"].lower()], -int(b["raw_chars"] >= long_thr)))
        for b in cands:
            if counts[neg_key] >= targets[neg_key]:
                break
            b_repo_low = b["repo"].lower()
            if xneg_repo_deg[b_repo_low] >= xneg_max_repo_deg:
                continue
            q_pool = xneg_q_by_ls.get((b["lang"], b["split"])) or xneg_q_by_s.get(b["split"]) or []
            if not q_pool:
                continue
            work_lines = b["raw_lines"]
            if b["raw_chars"] > 65000:
                sub_w: list[str] = []
                acc_w = 0
                cap_w = rng_cli.randint(18000, 52000)
                for xln in work_lines:
                    sub_w.append(xln)
                    acc_w += len(xln) + 1
                    if acc_w >= cap_w:
                        break
                work_lines = sub_w
            w_lines, _ = wrap_lines_and_remap(work_lines, set(), max_line_chars=950)
            if len(w_lines) < 15:
                continue
            full_t = "\n".join(w_lines)
            b8 = full_t[:8000].strip()
            b8_h = hashlib.md5(b8.encode("utf-8", errors="ignore")).hexdigest() if len(b8) >= 300 else ""
            if b8_h and b8_h in emitted_body_md5s:
                continue

            # Pick disjoint Repo B query with deg < xneg_max_repo_deg and zero symbol/file overlap
            chosen_q = None
            for pass_deg in (0, 1):
                for qi in q_pool:
                    qr_low = qi["repo"].lower()
                    if qr_low == b_repo_low or qi["inst_id"] in used_q_inst:
                        continue
                    if xneg_repo_deg[qr_low] > pass_deg or xneg_repo_deg[qr_low] >= xneg_max_repo_deg:
                        continue
                    if any(ef in full_t for ef in qi["ef_rel_list"]):
                        continue
                    if any(bn in full_t for bn in qi["edited_basenames"] if len(bn) >= 4):
                        continue
                    if any(sym in full_t for sym in qi["sig_patch_syms"]):
                        continue
                    if _content_hits_any_symbol(full_t, qi["query_code_syms"]):
                        continue
                    chosen_q = qi
                    break
                if chosen_q is not None:
                    break
            if chosen_q is None:
                continue
            if not _passes_v21_verified12_guard(source="bash_output", query=chosen_q["user_q"], full_text=full_t):
                continue
            ok_q, _ = quarantine.check_sample(
                full_text=full_t, query=chosen_q["user_q"], repo=b["repo"], doc_id=b["inst_id"],
                source_dataset="nvidia/Open-SWE-Traces" if source_kind == "open_swe" else "nebius/Longtail-SWE-trajectories",
                domain="cli_bash", source="bash_output",
            )
            if not ok_q:
                continue
            # Red-Team P0-1 FIX: Explicitly verify `query_repo` against quarantine too!
            ok_qr, _ = quarantine.check_sample(
                full_text="", query=chosen_q["user_q"], repo=chosen_q["repo"], doc_id=chosen_q["inst_id"],
                source_dataset="nvidia/Open-SWE-Traces" if source_kind == "open_swe" else "nebius/Longtail-SWE-trajectories",
                domain="cli_bash", source="bash_output",
            )
            if not ok_qr:
                continue
            hist_val = chosen_q["hist_str"] if (chosen_q["hist_str"] and rng_cli.random() < 0.35) else ""
            src_ds = "nvidia/Open-SWE-Traces" if source_kind == "open_swe" else "nebius/Longtail-SWE-trajectories"
            samp = make_l0_sample(
                sample_id=f"{tag_pfx}_{b['harness']}_{stable_hash_id(b['obs_key'], chosen_q['inst_id'], fam, 'xneg')}",
                domain="cli_bash", source="bash_output", query=chosen_q["user_q"], lines=w_lines,
                core_lines=set(), doc_type="log", lang=b["lang"], repo=b["repo"],
                doc_id=b["inst_id"], source_dataset=src_ds,
                cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                apply_landmarks=False,
                extra_meta={
                    "history": hist_val, "is_post_edit": False, "harness": b["harness"],
                    "subkind": neg_key, "cli_family": fam, "is_cross_repo_neg": True,
                    "query_repo": chosen_q["repo"], "query_inst_id": chosen_q["inst_id"],
                    "has_diff": b["has_diff"], "has_err": b["has_err"],
                    "doc_chars": len(full_t),
                },
            )
            if samp is not None:
                cli_out.append(samp)
                seen_obs_keys.add(b["obs_key"])
                used_q_inst.add(chosen_q["inst_id"])
                if b8_h:
                    emitted_body_md5s.add(b8_h)
                xneg_repo_deg[b_repo_low] += 1
                xneg_repo_deg[chosen_q["repo"].lower()] += 1
                counts[neg_key] += 1
                if len(full_t) >= 10000:
                    cli_long_counts[neg_key] += 1

    print(
        f"[{tag_pfx} DONE] code_swe={len(code_out)} (pos={counts['read_pos']} neg={counts['read_neg']} "
        f"uncl={counts['read_unclosed']} >=16K={code_long_ge16k}) | "
        f"cli_bash={len(cli_out)} (gd={counts['git_diff_pos']}/{counts['git_diff_neg']} "
        f"gl={counts['git_log_pos']}/{counts['git_log_neg']} bt={counts['bash_test_pos']}/{counts['bash_test_neg']} "
        f"gr={counts['grep_rg_pos']}/{counts['grep_rg_neg']} ls={counts['ls_find_pos']}/{counts['ls_find_neg']} "
        f"uncl={counts['cli_unclosed']} | bash_eco={dict(bash_eco_pos)})",
        flush=True,
    )
    return code_out, cli_out
