"""2026 Six-Source Zero-LLM Pure-Natural Dataset Builders for Fovea-Lite-1B (`MiniCPM5-1B`).

100% deterministic ground truth, 0 LLM annotation calls, 0 synthetic text fabrication, 100% commercial SPDX:
  1. `build_2026_open_swe_traces`     : `nvidia/Open-SWE-Traces` (v2.0, 4 harnesses, 7 langs; patch+AST pos, 5-rule dead-end `exists=0`, Bash traceback pos/neg, multi-hunk `is_closed=0`)
  2. `build_2026_longcite`            : `zai-org/LongCite-45k` (EN+ZH 16K–200K `<cite>[a-b]</cite>` deterministic line mapping + natural `is_closed=0`)
  3. `build_2026_verbatim_spans`      : `KRLabsOrg/verbatim-spans` (`acl`+`ragbench` ONLY — hard-blocks `squeez`; stitched papers + native `answerable=False` hard negatives)
  4. `build_2026_multidoc_2025`       : `Anonymous-Team-HC-RAG/Multi-doc-2025` (train+val ONLY, 179 real SEC 10-K HTML->MD tables, cross-doc `is_closed=0`, cross-year `conflict=1`)
  5. `build_2026_meetings_and_science`: `jazzypajamas/mytown-local-gov-meetings` (global `is_closed=0` + local `is_closed=1`) + `laion/Scientific-Summaries` (OA full-paper `is_closed=0`)
  6. `build_2026_real_conflicts`      : `google-research-datasets/rag_conflicts` (p50=68.7K multi-web conflict + No-conflict) + `ibm-research/Wikipedia_contradict_benchmark`
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import random
import re
import urllib.request
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from bs4 import BeautifulSoup
from huggingface_hub import HfApi, hf_hub_download

from data_factory.schema import FoveaSample
from data_factory.v2 import normalize_lines
from data_factory.v2.builders_l0 import char_spans_to_lines, make_l0_sample, wrap_lines_and_remap
from data_factory.v2.quarantine import QuarantineRegistry


def stable_hash_id(*parts: str) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8", errors="replace")).hexdigest()[:16]

_PERMISSIVE_LICENSES = {
    "mit", "apache-2.0", "apache 2.0", "bsd-3-clause", "bsd-2-clause", "bsd", "isc",
    "mpl-2.0", "psf-2.0", "unlicense", "cc0-1.0", "zlib", "0bsd", "cc-by-4.0",
}

_DIFF_FILE_RE = re.compile(r"^\+\+\+\s+b/(.+)$")
_DIFF_HUNK_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")
_READ_LINENO_RE = re.compile(r"^\s*(\d+)(?:\t|→|\|)(.*)$")
_IDENT_DEF_RE = re.compile(
    r"^\s*(?:async\s+def|defmodule|defmacro|defp|defn|def|case\s+class|class|object|trait|"
    r"pub\s+fn|fn|func|fun|pub\s+struct|struct|interface|protocol|enum|type|data|newtype|module|"
    r"export\s+(?:async\s+)?function|local\s+function|function|let\s+rec|let)\s+([A-Za-z_][A-Za-z0-9_]{3,})\b"
)
_IDENT_TOK_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b")
_TEST_OR_CFG_RE = re.compile(
    r"(?:^|/)(?:tests?|specs?|__tests__|__init__\.py|conftest\.py|setup\.py|pyproject\.toml|"
    r"cargo\.toml|cargo\.lock|go\.mod|go\.sum|package\.json|package-lock\.json|yarn\.lock|"
    r"readme|changelog|license|makefile|dockerfile|cmakelists|\.github/|docs?/)",
    re.IGNORECASE,
)
_NON_CODE_EXT_RE = re.compile(r"\.(?:md|rst|txt|json|ya?ml|toml|ini|cfg|lock|xml|csv|svg|png|html|css)$", re.IGNORECASE)
_BASH_ERR_RE = re.compile(
    r"(?:Traceback \(most recent call last\)|^FAILED\s+|AssertionError|error\[E\d+\]|^---\s+FAIL:|"
    r"^\s*FAIL\t|^FAIL\s+\S|TypeError:|ValueError:|AttributeError:|KeyError:|ImportError:|SyntaxError:|"
    r"RuntimeError:|Segmentation fault|panic:|NullPointerException|ReferenceError:|"
    r"undefined reference to|fatal error:|AddressSanitizer|BUILD FAILURE|\berror TS\d+\b|"
    r"cannot find package|compilation failed|syntax error)",
    re.MULTILINE,
)
_BASH_DISC_CMD_RE = re.compile(r"\b(?:find|ls|git\s+(?:log|status|branch|show)|rg|grep|ag|fd|pytest|go\s+test|cargo\s+test|npm\s+test)\b", re.IGNORECASE)
_EDIT_TOOLS = {"edit", "write", "multiedit", "create_file", "apply_patch", "patch", "edit_file", "write_file", "create", "replace"}
_READ_TOOLS = {"read", "read_file", "view_file", "open_file"}
_BASH_TOOLS = {"bash", "execute_bash", "run_shell", "shell", "terminal", "bash_terminal"}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LONGCITE_CHUNK_RE = re.compile(r"<C(\d+)>")
_LONGCITE_CITE_RE = re.compile(r"<cite>\[([^\]]+)\]</cite>")


_BP_LINE_RE = re.compile(r"^\s*(?:\[File:[^\]]*\]|\[Document[^\]]*\]|===+|---+|```.*)?\s*$")


def _has_real_gold_content(lines: list[str], core: set[int]) -> bool:
    return any(0 <= g < len(lines) and not _BP_LINE_RE.match(lines[g]) for g in core)


def _clean_issue_query(raw_user_msg: str, max_chars: int = 460) -> str:
    txt = raw_user_msg.strip()
    m = re.search(r"<(?:issue|pr)_description>\s*(.*?)(?:</(?:issue|pr)_description>|$)", txt, re.DOTALL | re.IGNORECASE)
    if m:
        txt = m.group(1).strip()
    else:
        m2 = re.search(r"---\s*BEGIN ISSUE\s*---\s*(.*?)(?:---\s*END ISSUE\s*---|$)", txt, re.DOTALL | re.IGNORECASE)
        if m2:
            txt = m2.group(1).strip()
    txt = re.sub(r"<uploaded_files>.*?</uploaded_files>", "", txt, flags=re.DOTALL | re.IGNORECASE).strip()
    txt = re.sub(r"</?(?:issue|pr)_description>", "", txt, flags=re.IGNORECASE).strip()
    txt = re.sub(
        r"^(?:I'?ve uploaded a [^\n.]*repository[^\n.]*\.\s*Consider the following (?:issue|pr) description:\s*|"
        r"We are addressing the following issue[^\n]*\n+|Please solve the following[^\n]*\n+)",
        "",
        txt,
        flags=re.IGNORECASE,
    ).strip()
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:max_chars]


def _parse_reference_patch(patch_text: str) -> tuple[dict[str, set[int]], dict[str, list[str]], set[str]]:
    """Parse unified git diff -> `(edited_old_lines_by_file, removed_lines_by_file, patch_symbols)`."""
    edited_lines: dict[str, set[int]] = defaultdict(set)
    removed_texts: dict[str, list[str]] = defaultdict(list)
    patch_syms: set[str] = set()

    cur_file: str | None = None
    old_ln = 0
    for raw in patch_text.splitlines():
        if raw.startswith("+++ "):
            m = _DIFF_FILE_RE.match(raw)
            cur_file = m.group(1).strip().lstrip("./") if m else None
            continue
        if raw.startswith("@@ "):
            hm = _DIFF_HUNK_RE.match(raw)
            if hm and cur_file:
                old_ln = int(hm.group(1))
            continue
        if cur_file is None:
            continue
        if raw.startswith("-") and not raw.startswith("---"):
            edited_lines[cur_file].add(old_ln)
            body = raw[1:].strip()
            if len(body) >= 12:
                removed_texts[cur_file].append(body)
            patch_syms.update(_IDENT_TOK_RE.findall(raw[1:]))
            old_ln += 1
        elif raw.startswith("+") and not raw.startswith("+++"):
            # Anchor pure-insert hunk to the immediately preceding existing line (>=1)
            edited_lines[cur_file].add(max(1, old_ln - 1))
            patch_syms.update(_IDENT_TOK_RE.findall(raw[1:]))
        elif raw.startswith(" "):
            old_ln += 1
    return dict(edited_lines), dict(removed_texts), patch_syms


def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            d = json.loads(raw_args)
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}
    return {}


def _norm_repo_path(path_str: str) -> str:
    p = path_str.strip().replace("\\", "/")
    for pfx in ("/testbed/", "/workspace/", "/repo/", "/app/", "./"):
        if p.startswith(pfx):
            p = p[len(pfx) :]
    return p.lstrip("/")


_SAFE_REDIR_RE = re.compile(r"(?:\b\d*&?>\s*/dev/null|\b2>&1|\b1>&2|\b&>/dev/null)")
_BASH_MUTATE_RE = re.compile(
    r"(?:\b(?:sed\s+[^;\n]*-i|perl\s+[^;\n]*-[a-zA-Z]*i|ruby\s+[^;\n]*-[a-zA-Z]*i|"
    r"patch\s+[^;\n]*-p|tee\s+(?:-a\s+)?(?!/(?:dev/null|tmp/))|"
    r"git(?:\s+(?:-C\s+\S+|--no-pager|-c\s+\S+))*\s+(?:checkout\s+--(?:\s|$)|(?:apply|restore|reset|commit|add|mv|rm|am|cherry-pick)\b))|"
    r"(?:^|[;&\n]\s*)(?:edit|replace|create|insert|insert_line|apply_patch|delete_file|write_file|modify_file)\b|"
    r"\bcat\b[^|\n;]*>{1,2}\s*(?!/dev/null|/tmp/)|"
    r"\b(?:echo|printf)\b[^|\n;]*(?<![0-9&])>{1,2}\s*(?!/dev/null|/tmp/)|"
    r"\bpython[3]?\b[^\n]*<<|"
    r"(?:\.write_text\s*\(|\.write_bytes\s*\(|\.write\s*\(|open\([^)]*['\"][wax+]))",
    re.DOTALL | re.MULTILINE,
)


def _is_mutating_tool_call(name: str, args: dict[str, Any]) -> bool:
    nl = name.lower()
    if nl in _EDIT_TOOLS:
        return True
    if nl == "str_replace_editor" and str(args.get("command") or "").lower() in (
        "str_replace",
        "create",
        "insert",
        "insert_line",
        "undo_edit",
    ):
        return True
    if nl in _BASH_TOOLS:
        cmd = str(args.get("command") or args.get("cmd") or "")
        # Strip harmless stderr/devnull redirections before checking for mutating file writes (P0-4)
        cleaned_cmd = _SAFE_REDIR_RE.sub(" ", cmd)
        if _BASH_MUTATE_RE.search(cleaned_cmd):
            return True
    return False


def _strip_or_keep_line_numbers(raw_lines: list[str], strip_nums: bool) -> tuple[list[str], list[int], list[str]]:
    """Parse `N\\t<code>` numbered Read outputs -> `(display_lines, orig_1based_linenos, raw_code_lines)`."""
    n_numbered = sum(1 for ln in raw_lines[:20] if _READ_LINENO_RE.match(ln))
    has_nums = n_numbered >= max(3, int(0.6 * min(20, len(raw_lines))))
    disp: list[str] = []
    linenos: list[int] = []
    raw_code: list[str] = []
    next_ln = 1
    for ln in raw_lines:
        m = _READ_LINENO_RE.match(ln) if has_nums else None
        if m:
            ln_no = int(m.group(1))
            code_part = m.group(2)
            linenos.append(ln_no)
            raw_code.append(code_part)
            disp.append(code_part if strip_nums else ln)
            next_ln = ln_no + 1
        else:
            linenos.append(next_ln)
            raw_code.append(ln)
            disp.append(ln)
            next_ln += 1
    return disp, linenos, raw_code


def _extract_defined_symbols(code_lines: list[str]) -> set[str]:
    syms: set[str] = set()
    for ln in code_lines:
        m = _IDENT_DEF_RE.match(ln)
        if m:
            s = m.group(1)
            if s not in ("main", "init", "setup", "test", "parse", "build", "render", "close", "open", "read", "write"):
                syms.add(s)
    return syms


def _count_hunk_clusters(indices: set[int], gap: int = 6) -> int:
    if not indices:
        return 0
    s = sorted(indices)
    clusters = 1
    for a, b in zip(s, s[1:]):
        if b - a >= gap:
            clusters += 1
    return clusters


# ---------------------------------------------------------------------------
# Source 1: nvidia/Open-SWE-Traces v2.0 (100% 0-LLM: Read pos/neg/unclosed + Bash pos/neg)
# ---------------------------------------------------------------------------


def _iter_parquet_rows(path: Path, columns: list[str] | None = None, batch_size: int = 32):
    pf = pq.ParquetFile(str(path))
    cols = [c for c in (columns or pf.schema.names) if c in pf.schema.names] if columns else None
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        names = batch.schema.names
        n = len(batch)
        py_cols = {nm: batch.column(nm).to_pylist() for nm in names}
        for i in range(n):
            yield {nm: py_cols[nm][i] for nm in names}


def build_2026_open_swe_traces(
    quarantine: QuarantineRegistry,
    *,
    target_read_pos: int = 3000,
    target_read_neg: int = 800,
    target_read_unclosed: int = 350,
    target_bash_pos: int = 450,
    target_bash_neg: int = 550,
    max_per_repo: int = 20,
    pilot_mode: bool = False,
    use_cached_shards_only: bool = False,
    seed: int = 42,
) -> list[FoveaSample]:
    rng = random.Random(seed)
    out: list[FoveaSample] = []
    counts = Counter()
    repo_counts = Counter()
    harnesses = ("claudecode", "openhands", "sweagent", "opencode")
    lang_map = {"py": "python", "python": "python", "go": "go", "rust": "rust", "rs": "rust", "typescript": "typescript", "ts": "typescript", "javascript": "javascript", "js": "javascript", "java": "java", "php": "php"}

    def _done() -> bool:
        return (
            counts["read_pos"] >= target_read_pos
            and counts["read_neg"] >= target_read_neg
            and counts["read_unclosed"] >= target_read_unclosed
            and counts["bash_pos"] >= target_bash_pos
            and counts["bash_neg"] >= target_bash_neg
        )

    # Discover shards: when `use_cached_shards_only=True` and cached shards exist locally,
    # scan all locally cached shards across all 4 harnesses immediately (0 extra network wait!).
    local_shard_queue: list[tuple[str, Path]] = []
    if use_cached_shards_only:
        cached_pqs = sorted(Path("/root/.cache/huggingface/hub/datasets--nvidia--Open-SWE-Traces").rglob("*.parquet"))
        for cp in cached_pqs:
            parts = cp.parts
            h = next((x for x in parts if x in harnesses), "claudecode")
            local_shard_queue.append((h, cp))

    shard_queue: list[tuple[str, str]] = []
    if not local_shard_queue:
        api = HfApi()
        info = api.dataset_info("nvidia/Open-SWE-Traces", files_metadata=True)
        shards_by_h: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for sib in info.siblings:
            fn = sib.rfilename
            if not fn.endswith(".parquet") or not fn.startswith("data/"):
                continue
            parts = fn.split("/")
            if len(parts) >= 3 and parts[1] in harnesses and ("qwen38" in fn or "v2" in fn or "scale-swe" in fn or "swe-rebench-v2" in fn):
                shards_by_h[parts[1]].append((int(sib.size or 0), fn))
        for h in shards_by_h:
            shards_by_h[h].sort(key=lambda x: x[0])

        max_per_h = 2 if pilot_mode else 4
        for idx_s in range(max_per_h):
            for h in harnesses:
                if idx_s < len(shards_by_h[h]):
                    shard_queue.append((h, shards_by_h[h][idx_s][1]))

    iter_items: list[tuple[str, str | Path]] = list(local_shard_queue) if local_shard_queue else list(shard_queue)
    for si, (harness, shard_ref) in enumerate(iter_items):
        if _done():
            break
        if isinstance(shard_ref, Path):
            local_pq = shard_ref
        else:
            try:
                local_pq = Path(hf_hub_download("nvidia/Open-SWE-Traces", shard_ref, repo_type="dataset"))
            except Exception as e:
                print(f"[Open-SWE-Traces] warn shard={shard_ref}: {e}", flush=True)
                continue

        before_s = len(out)
        for scanned, row in enumerate(_iter_parquet_rows(local_pq, batch_size=24)):
            if _done():
                break
            if int(row.get("resolved") or 0) != 1:
                continue
            lic = str(row.get("license") or "").strip().lower()
            if lic and lic not in _PERMISSIVE_LICENSES and not any(k in lic for k in ("mit", "apache", "bsd", "isc", "mpl")):
                continue
            repo = str(row.get("repo") or "").strip()
            if not repo or repo_counts[repo.lower()] >= max_per_repo:
                continue
            ok_r, _ = quarantine.check_sample(full_text="", repo=repo, doc_id=str(row.get("instance_id") or ""), source_dataset="nvidia/Open-SWE-Traces", domain="code_swe")
            if not ok_r:
                continue

            md = row.get("metadata") or {}
            rp_raw = md.get("reference_patch")
            patch_txt = rp_raw.get("patch", "") if isinstance(rp_raw, dict) else str(rp_raw or "")
            if not patch_txt or "diff --git" not in patch_txt:
                continue
            edited_files, removed_texts, patch_syms = _parse_reference_patch(patch_txt)
            if not edited_files:
                continue

            msgs = row.get("messages") or []
            user_q = ""
            for m in msgs:
                if m.get("role") == "user":
                    user_q = _clean_issue_query(str(m.get("content") or ""))
                    if len(user_q) >= 24:
                        break
            if len(user_q) < 24:
                continue

            # Hard pre-edit cutoff (G-15): collect ALL tool calls BEFORE the very first edit!
            call_map: dict[str, tuple[str, dict[str, Any], int, str]] = {}
            pending_fifo: deque[tuple[str, dict[str, Any], int, str]] = deque()
            pre_edit_obs: list[tuple[str, dict[str, Any], str, int, str]] = []
            all_read_paths_later: Counter[str] = Counter()
            all_edit_args_txt: list[str] = []
            first_edit_idx = len(msgs)
            for mi, m in enumerate(msgs):
                for tc in (m.get("tool_calls") or []):
                    fn = (tc.get("function") or {}).get("name") or tc.get("name") or ""
                    args = _parse_tool_args((tc.get("function") or {}).get("arguments") or tc.get("arguments"))
                    if _is_mutating_tool_call(fn, args):
                        if mi < first_edit_idx:
                            first_edit_idx = mi
                        all_edit_args_txt.append(json.dumps(args))
                    if fn.lower() in _READ_TOOLS or (fn.lower() == "str_replace_editor" and str(args.get("command") or "").lower() == "view"):
                        fp = _norm_repo_path(str(args.get("file_path") or args.get("path") or ""))
                        if fp:
                            all_read_paths_later[fp] += 1

            edit_blob = "\n".join(all_edit_args_txt)
            prior_actions: list[str] = []
            for mi in range(first_edit_idx):
                m = msgs[mi]
                role = m.get("role")
                if role == "assistant":
                    for tc in (m.get("tool_calls") or []):
                        tid = str(tc.get("id") or "")
                        fn = str((tc.get("function") or {}).get("name") or tc.get("name") or "")
                        args = _parse_tool_args((tc.get("function") or {}).get("arguments") or tc.get("arguments"))
                        hist_str = "; ".join(prior_actions[-3:]) if prior_actions else ""
                        item = (fn, args, mi, hist_str)
                        if tid:
                            call_map[tid] = item
                        pending_fifo.append(item)
                        act_arg = _norm_repo_path(str(args.get("file_path") or args.get("path") or args.get("command") or ""))[:60]
                        prior_actions.append(f"{fn}({act_arg})")
                elif role == "tool":
                    tid = str(m.get("tool_call_id") or "")
                    matched_call = call_map.pop(tid, None) if tid else None
                    if matched_call is None and pending_fifo:
                        matched_call = pending_fifo.popleft()
                    elif matched_call is not None and pending_fifo and pending_fifo[0] == matched_call:
                        pending_fifo.popleft()
                    if matched_call is not None:
                        fn, args, call_mi, hist_str = matched_call
                        pre_edit_obs.append((fn, args, str(m.get("content") or ""), call_mi, hist_str))

            lang = lang_map.get(str(row.get("language") or "").lower(), "python")
            inst_id = str(row.get("instance_id") or row.get("trajectory_id") or scanned)
            edited_basenames = {Path(p).name for p in edited_files if len(Path(p).name) >= 5 and Path(p).name not in ("__init__.py", "index.js", "index.ts", "main.py", "main.go", "lib.rs", "mod.rs")}
            edited_code_basenames = {bn for bn in edited_basenames if not _NON_CODE_EXT_RE.search(bn)}
            sig_patch_syms = {s for s in patch_syms if len(s) >= 6}

            emitted_this_traj = 0
            emitted_read_pos_traj = 0
            seen_read_paths: set[str] = set()
            max_per_traj = 3 if pilot_mode else 6
            for oi, (fn, args, content, call_mi, hist_str) in enumerate(pre_edit_obs):
                if emitted_this_traj >= max_per_traj or repo_counts[repo.lower()] >= max_per_repo:
                    break
                fn_l = fn.lower()
                raw_lines = normalize_lines(content)
                if len(raw_lines) < 20 or len(raw_lines) > 1600:
                    continue
                if sum(len(x) + 1 for x in raw_lines) > 160000:
                    continue

                is_read_call = (fn_l in _READ_TOOLS) or (fn_l == "str_replace_editor" and str(args.get("command") or "").lower() == "view")
                is_bash_call = fn_l in _BASH_TOOLS

                # --- READ calls: positive, multi-hunk unclosed, or 5-rule dead-end negative ---
                if is_read_call:
                    rel_p = _norm_repo_path(str(args.get("file_path") or args.get("path") or ""))
                    if rel_p and rel_p in seen_read_paths:
                        continue
                    if not rel_p:
                        continue
                    matched_ef = None
                    if rel_p in edited_files:
                        matched_ef = rel_p
                    else:
                        for ef in edited_files:
                            if ef.endswith("/" + rel_p) or rel_p.endswith("/" + ef):
                                matched_ef = ef
                                break

                    strip_nums = rng.random() < 0.50
                    disp_lines, orig_linenos, code_lines = _strip_or_keep_line_numbers(raw_lines, strip_nums)
                    # Strip leading `[File:...]` or `Here's the result...` banner lines so Line 0 is real code!
                    while disp_lines and re.match(r"^\s*(?:Here's the result|\[File:|File:)", disp_lines[0]):
                        disp_lines.pop(0)
                        orig_linenos.pop(0)
                        code_lines.pop(0)
                    if len(disp_lines) < 20:
                        continue

                    hist_val = hist_str if (hist_str and rng.random() < 0.35) else ""

                    if matched_ef is not None:
                        target_1b = edited_files[matched_ef]
                        ln_to_idx = {ln_no: i for i, ln_no in enumerate(orig_linenos)}
                        core = {ln_to_idx[t] for t in target_1b if t in ln_to_idx and disp_lines[ln_to_idx[t]].strip()}
                        if not core and matched_ef in removed_texts:
                            for rtxt in removed_texts[matched_ef]:
                                for i, cl in enumerate(code_lines):
                                    if rtxt in cl:
                                        core.add(i)
                        if not core:
                            continue
                        core.discard(0)  # Never reward Line 0 blindly if only header touched
                        if not core:
                            continue

                        span_frac = (max(core) - min(core)) / float(max(len(disp_lines) - 1, 1))
                        n_clust = _count_hunk_clusters(core, gap=6)
                        if n_clust >= 4 and span_frac >= 0.72 and counts["read_unclosed"] < target_read_unclosed:
                            w_lines, _ = wrap_lines_and_remap(disp_lines, set(), max_line_chars=1000)
                            ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=user_q, repo=repo, doc_id=inst_id, source_dataset="nvidia/Open-SWE-Traces", domain="code_swe")
                            if not ok_q:
                                continue
                            samp = make_l0_sample(
                                sample_id=f"oswe_{harness}_{stable_hash_id(inst_id, str(oi), 'uncl')}",
                                domain="code_swe",
                                source="code_file",
                                query=user_q,
                                lines=w_lines,
                                core_lines=set(),
                                doc_type="code",
                                lang=lang,
                                repo=repo,
                                doc_id=inst_id,
                                source_dataset="nvidia/Open-SWE-Traces",
                                cognitive={"exists": 1, "is_closed": 0, "conflict_or_override": 0},
                                apply_landmarks=False,
                                has_line_labels=False,
                                extra_meta={"history": hist_val, "is_post_edit": False, "harness": harness, "subkind": "read_unclosed"},
                            )
                            if samp is not None:
                                out.append(samp)
                                counts["read_unclosed"] += 1
                                repo_counts[repo.lower()] += 1
                                emitted_this_traj += 1
                            continue

                        if counts["read_pos"] >= target_read_pos or emitted_read_pos_traj >= 2:
                            continue
                        w_lines, w_core = wrap_lines_and_remap(disp_lines, core, max_line_chars=1000)
                        if not _has_real_gold_content(w_lines, w_core):
                            continue
                        ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=user_q, repo=repo, doc_id=inst_id, source_dataset="nvidia/Open-SWE-Traces", domain="code_swe")
                        if not ok_q:
                            continue
                        samp = make_l0_sample(
                            sample_id=f"oswe_{harness}_{stable_hash_id(inst_id, str(oi), 'pos')}",
                            domain="code_swe",
                            source="code_file",
                            query=user_q,
                            lines=w_lines,
                            core_lines=w_core,
                            doc_type="code",
                            lang=lang,
                            repo=repo,
                            doc_id=inst_id,
                            source_dataset="nvidia/Open-SWE-Traces",
                            cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 0},
                            apply_landmarks=True,
                            extra_meta={"history": hist_val, "is_post_edit": False, "harness": harness, "subkind": "read_pos"},
                        )
                        if samp is not None and len(samp.gold_lines) <= int(0.65 * len(samp.lines)):
                            out.append(samp)
                            counts["read_pos"] += 1
                            repo_counts[repo.lower()] += 1
                            emitted_this_traj += 1
                            emitted_read_pos_traj += 1
                            if rel_p:
                                seen_read_paths.add(rel_p)

                    # 5-Rule Strict Deterministic Dead-End `exists=0`
                    elif counts["read_neg"] < target_read_neg:
                        if _TEST_OR_CFG_RE.search(rel_p) or _NON_CODE_EXT_RE.search(rel_p):
                            continue
                        bn = Path(rel_p).name
                        stem = Path(rel_p).stem
                        if bn in edited_basenames or len(stem) < 4:
                            continue
                        if stem in patch_txt or stem in edit_blob:
                            continue
                        if all_read_paths_later.get(rel_p, 0) > 1:
                            continue
                        def_syms = _extract_defined_symbols(code_lines)
                        if not def_syms or (def_syms & patch_syms):
                            continue
                        w_lines, _ = wrap_lines_and_remap(disp_lines, set(), max_line_chars=1000)
                        ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=user_q, repo=repo, doc_id=inst_id, source_dataset="nvidia/Open-SWE-Traces", domain="code_swe")
                        if not ok_q:
                            continue
                        samp = make_l0_sample(
                            sample_id=f"oswe_{harness}_{stable_hash_id(inst_id, str(oi), 'neg')}",
                            domain="code_swe",
                            source="code_file",
                            query=user_q,
                            lines=w_lines,
                            core_lines=set(),
                            doc_type="code",
                            lang=lang,
                            repo=repo,
                            doc_id=inst_id,
                            source_dataset="nvidia/Open-SWE-Traces",
                            cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                            apply_landmarks=False,
                            extra_meta={"history": hist_val, "is_post_edit": False, "harness": harness, "subkind": "read_deadend"},
                        )
                        if samp is not None:
                            out.append(samp)
                            counts["read_neg"] += 1
                            repo_counts[repo.lower()] += 1
                            emitted_this_traj += 1
                            if rel_p:
                                seen_read_paths.add(rel_p)

                # --- BASH calls: deterministic failing traceback positive OR dead-end CLI negative ---
                elif is_bash_call:
                    cmd_str = str(args.get("command") or args.get("cmd") or "")
                    hist_val = hist_str if (hist_str and rng.random() < 0.35) else ""
                    has_err = bool(_BASH_ERR_RE.search(content))

                    if has_err and (edited_code_basenames or sig_patch_syms) and counts["bash_pos"] < target_bash_pos:
                        core_b: set[int] = set()
                        file_hit = False
                        long_syms = [s for s in sig_patch_syms if len(s) >= 8][:30]
                        for li, ln in enumerate(raw_lines):
                            if li == 0:
                                continue
                            ln_s = ln.lstrip()
                            if ln_s.startswith(("#", "//", "/*", "*")):
                                continue
                            if any(bn in ln for bn in edited_code_basenames):
                                core_b.add(li)
                                file_hit = True
                            elif _BASH_ERR_RE.search(ln):
                                core_b.add(li)
                                if any(sym in ln for sym in long_syms):
                                    file_hit = True
                            elif any(sym in ln for sym in long_syms):
                                core_b.add(li)
                                file_hit = True
                        if not file_hit or not core_b:
                            continue
                        w_lines, w_core = wrap_lines_and_remap(raw_lines, core_b, max_line_chars=1000)
                        if not (0.004 <= len(w_core) / float(len(w_lines)) <= 0.35):
                            continue
                        ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=user_q, repo=repo, doc_id=inst_id, source_dataset="nvidia/Open-SWE-Traces", domain="cli_bash")
                        if not ok_q:
                            continue
                        samp = make_l0_sample(
                            sample_id=f"oswe_{harness}_{stable_hash_id(inst_id, str(oi), 'bpos')}",
                            domain="cli_bash",
                            source="bash_output",
                            query=user_q,
                            lines=w_lines,
                            core_lines=w_core,
                            doc_type="log",
                            lang="en",
                            repo=repo,
                            doc_id=inst_id,
                            source_dataset="nvidia/Open-SWE-Traces",
                            cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 0},
                            apply_landmarks=True,
                            extra_meta={"history": hist_val, "is_post_edit": False, "harness": harness, "subkind": "bash_traceback"},
                        )
                        if samp is not None and 0 not in samp.gold_lines and len(samp.gold_lines) <= int(0.45 * len(samp.lines)):
                            out.append(samp)
                            counts["bash_pos"] += 1
                            repo_counts[repo.lower()] += 1
                            emitted_this_traj += 1

                    elif (not has_err) and counts["bash_neg"] < target_bash_neg and _BASH_DISC_CMD_RE.search(cmd_str):
                        if len(raw_lines) < 26 or sum(len(x) + 1 for x in raw_lines) < 900:
                            continue
                        if any(ef in content for ef in edited_files) or any(bn in content for bn in edited_basenames):
                            continue
                        if any(sym in content for sym in list(sig_patch_syms)[:40]):
                            continue
                        w_lines, _ = wrap_lines_and_remap(raw_lines, set(), max_line_chars=1000)
                        ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=user_q, repo=repo, doc_id=inst_id, source_dataset="nvidia/Open-SWE-Traces", domain="cli_bash")
                        if not ok_q:
                            continue
                        samp = make_l0_sample(
                            sample_id=f"oswe_{harness}_{stable_hash_id(inst_id, str(oi), 'bneg')}",
                            domain="cli_bash",
                            source="bash_output",
                            query=user_q,
                            lines=w_lines,
                            core_lines=set(),
                            doc_type="log",
                            lang="en",
                            repo=repo,
                            doc_id=inst_id,
                            source_dataset="nvidia/Open-SWE-Traces",
                            cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                            apply_landmarks=False,
                            extra_meta={"history": hist_val, "is_post_edit": False, "harness": harness, "subkind": "bash_deadend"},
                        )
                        if samp is not None:
                            out.append(samp)
                            counts["bash_neg"] += 1
                            repo_counts[repo.lower()] += 1
                            emitted_this_traj += 1

        if (not pilot_mode) and len(out) > before_s:
            print(f"[Open-SWE-Traces] shard {si + 1}/{len(iter_items)} ({harness}): +{len(out) - before_s} -> total={len(out)} detail={dict(counts)}", flush=True)

    print(f"[Source 1 Open-SWE-Traces] built={len(out)} detail={dict(counts)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Source 2: zai-org/LongCite-45k (100% 0-LLM: EN+ZH long docs + natural is_closed=0)
# ---------------------------------------------------------------------------


def _parse_longcite_row(prompt: str, response: str) -> tuple[str, list[str], set[int]] | None:
    # Extract question from the tail of LongCite prompt (EN or ZH template)
    q = ""
    for pat in (
        r"(?:Question|User's question|问题)\s*[:：]\s*(.+?)(?:\n\s*(?:Answer|回答|Please|$))",
        r"\[Question\]\s*(.+?)$",
    ):
        m = re.search(pat, prompt[max(0, len(prompt) - 2500) :], re.DOTALL | re.IGNORECASE)
        if m:
            q = re.sub(r"\s+", " ", m.group(1)).strip()
            break
    if not q:
        # Fallback: last non-empty line after last </C> or last chunk
        tail_lines = [ln.strip() for ln in prompt[-1500:].splitlines() if ln.strip() and not ln.strip().startswith("<C")]
        if tail_lines:
            q = re.sub(r"^(?:Question|问题)\s*[:：]\s*", "", tail_lines[-1]).strip()
    if len(q) < 6:
        return None

    # Parse `<C0>text<C1>text...`
    matches = list(_LONGCITE_CHUNK_RE.finditer(prompt))
    if len(matches) < 15:
        return None

    # Truncate final chunk before the trailing Question section
    q_pos = prompt.rfind(q[:30]) if len(q) >= 12 else -1
    doc_end = q_pos if (q_pos > matches[-1].end()) else len(prompt)

    chunks: list[str] = []
    id_to_idx: dict[int, int] = {}
    for mi, m in enumerate(matches):
        cid = int(m.group(1))
        s = m.end()
        e = matches[mi + 1].start() if (mi + 1 < len(matches)) else doc_end
        txt = prompt[s:e].strip()
        txt = re.sub(r"(?:\n+|\s+)(?:Question|User's question|问题)\s*[:：].*$", "", txt, flags=re.DOTALL).strip()
        if not txt:
            continue
        id_to_idx[cid] = len(chunks)
        chunks.append(txt)

    if len(chunks) < 15:
        return None

    cited: set[int] = set()
    for cm in _LONGCITE_CITE_RE.finditer(response):
        body = cm.group(1)
        for part in body.split(","):
            part = part.strip()
            if "-" in part:
                ab = part.split("-", 1)
                if ab[0].strip().isdigit() and ab[1].strip().isdigit():
                    a, b = int(ab[0].strip()), int(ab[1].strip())
                    if 0 <= a <= b and (b - a) <= 30:
                        for x in range(a, b + 1):
                            if x in id_to_idx:
                                cited.add(id_to_idx[x])
            elif part.isdigit():
                x = int(part)
                if x in id_to_idx:
                    cited.add(id_to_idx[x])
    if not cited:
        return None
    return q[:500], chunks, cited


def _flatten_lines_and_remap(chunks: list[str], core_indices: set[int]) -> tuple[list[str], set[int]]:
    """Split every chunk into true single-line physical lines (ZERO embedded `\n`/`\r`) and remap core indices."""
    phys_lines: list[str] = []
    phys_core: set[int] = set()
    for ci, ch in enumerate(chunks):
        sub_ls = normalize_lines(ch)
        is_c = ci in core_indices
        for sl in sub_ls:
            li = len(phys_lines)
            phys_lines.append(sl)
            if is_c and sl.strip():
                phys_core.add(li)
    return phys_lines, phys_core


def sanitize_embedded_newlines(samples: list[FoveaSample]) -> list[FoveaSample]:
    """Ensure ZERO embedded `\\n`/`\\r` inside `s.lines[i]` on cached samples, faithfully remapping `gold_lines`."""
    cleaned: list[FoveaSample] = []
    for s in samples:
        if not any("\n" in ln or "\r" in ln for ln in s.lines):
            cleaned.append(s)
            continue
        p_lines, p_gold = _flatten_lines_and_remap(s.lines, set(s.gold_lines or ()))
        w_lines, w_gold = wrap_lines_and_remap(p_lines, p_gold, max_line_chars=950)
        if not w_lines:
            continue
        cog = (s.meta or {}).get("cognitive") or {}
        has_ll = bool((s.meta or {}).get("has_line_labels", True))
        if (not s.is_negative) and has_ll and cog.get("is_closed", 1) == 1 and not w_gold:
            continue
        s.lines = w_lines
        s.gold_lines = sorted(w_gold) if (has_ll and not s.is_negative) else []
        cleaned.append(s)
    return cleaned


def build_2026_longcite(
    quarantine: QuarantineRegistry,
    *,
    target_en_loc: int = 2800,
    target_en_unclosed: int = 500,
    target_zh_loc: int = 800,
    target_zh_unclosed: int = 200,
    max_doc_chars: int = 200000,
    max_rows: int = 18000,
    seed: int = 42,
) -> list[FoveaSample]:
    rng = random.Random(seed)
    buckets: dict[str, list[FoveaSample]] = defaultdict(list)
    targets = {
        "en_loc": target_en_loc,
        "en_uncl": target_en_unclosed,
        "zh_loc": target_zh_loc,
        "zh_uncl": target_zh_unclosed,
    }
    cap_mul = 1.15

    def _full() -> bool:
        return all(len(buckets[k]) >= int(v * cap_mul) for k, v in targets.items())

    # Stream `long.jsonl` line-by-line over HTTP so we NEVER block downloading all 5.73 GB unnecessarily!
    local_cached = sorted(Path("/root/.cache/huggingface/hub/datasets--zai-org--LongCite-45k/snapshots").glob("*/long.jsonl"))
    if local_cached:
        line_iter = (ln for ln in local_cached[0].open("r", encoding="utf-8"))
        resp_handle = None
    else:
        url = os.environ.get("FOVEA_LONGCITE_URL") or "https://huggingface.co/datasets/zai-org/LongCite-45k/resolve/main/long.jsonl"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        resp_handle = urllib.request.urlopen(req, timeout=60)
        line_iter = (raw.decode("utf-8", errors="replace") for raw in resp_handle)

    try:
        for idx, line in enumerate(line_iter):
            if _full() or idx >= max_rows:
                break
            if idx > 0 and idx % 1000 == 0:
                print(f"[Source 2 LongCite-45k] scanned={idx} buckets={ {k: len(v) for k, v in buckets.items()} }", flush=True)
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            parsed = _parse_longcite_row(str(obj.get("prompt") or ""), str(obj.get("response") or ""))
            if parsed is None:
                continue
            q, chunks, cited = parsed
            cjk_r = len(_CJK_RE.findall(q)) / float(max(len(q), 1))
            lang = "zh" if cjk_r >= 0.15 else "en"

            doc_chars = sum(len(c) + 1 for c in chunks)
            if doc_chars < 3000 or doc_chars > max_doc_chars:
                continue
            n_ch = len(chunks)
            span_r = (max(cited) - min(cited)) / float(max(n_ch - 1, 1))
            is_uncl = (span_r >= 0.65 and len(cited) >= 8) or (len(cited) / float(n_ch) >= 0.25 and len(cited) >= 8)
            bkey = f"{lang}_{'uncl' if is_uncl else 'loc'}"
            if len(buckets[bkey]) >= int(targets[bkey] * cap_mul):
                continue

            p_lines, p_cited = _flatten_lines_and_remap(chunks, cited)
            w_lines, w_gold = wrap_lines_and_remap(p_lines, p_cited, max_line_chars=950)
            full_text = "\n".join(w_lines)
            doc_hash = stable_hash_id(full_text[:4000], str(len(full_text)))
            ok_q, _ = quarantine.check_sample(full_text=full_text, query=q, doc_id=f"lc_{doc_hash}", source_dataset="zai-org/LongCite-45k", domain="long_doc")
            if not ok_q:
                continue

            samp = make_l0_sample(
                sample_id=f"longcite_{lang}_{idx:05d}",
                domain="long_doc",
                source="document",
                query=q,
                lines=w_lines,
                core_lines=set() if is_uncl else w_gold,
                doc_type="prose",
                lang=lang,
                doc_id=f"lc_{doc_hash}",
                source_dataset="zai-org/LongCite-45k",
                cognitive={"exists": 1, "is_closed": 0 if is_uncl else 1, "conflict_or_override": 0},
                apply_landmarks=False,
                has_line_labels=(not is_uncl),
                extra_meta={"doc_chars": doc_chars, "n_cited_chunks": len(cited)},
            )
            if samp is not None:
                buckets[bkey].append(samp)
    finally:
        if resp_handle is not None:
            resp_handle.close()

    out: list[FoveaSample] = []
    for bk, tgt in targets.items():
        items = buckets[bk]
        # Prefer >=40K docs for 60% of quota to ensure strong G-09 long-doc representation while keeping full length spectrum
        long_items = [s for s in items if (s.meta or {}).get("doc_chars", 0) >= 40000]
        short_items = [s for s in items if (s.meta or {}).get("doc_chars", 0) < 40000]
        rng.shuffle(long_items)
        rng.shuffle(short_items)
        want_long = min(len(long_items), int(tgt * 0.65))
        picked = long_items[:want_long] + short_items[: max(0, tgt - want_long)]
        if len(picked) < tgt:
            picked.extend(long_items[want_long : want_long + (tgt - len(picked))])
        out.extend(picked[:tgt])
    print(f"[Source 2 LongCite-45k] built={len(out)} buckets={ {k: min(len(v), targets[k]) for k, v in buckets.items()} }", flush=True)
    return out


def augment_longcite_crossdoc_negatives(
    longcite_pos: list[FoveaSample],
    quarantine: QuarantineRegistry,
    *,
    target_en_neg: int = 480,
    target_zh_neg: int = 160,
    seed: int = 42,
) -> list[FoveaSample]:
    """Deterministic 0-LLM cross-document `exists=0` hard negatives for LongCite-45k (EN & ZH).

    Pairs real LongCite queries with distinct same-language real LongCite documents whose body has
    near-zero overlap with the query's distinctive terms and gold cited lines — eliminating the
    `LongCite = 100% exists=1` & `Chinese = 100% exists=1` G-12 shortcut while preserving >=40K
    long-doc calibration tail coverage!
    """
    rng = random.Random(seed + 1337)
    en_pool = [s for s in longcite_pos if (getattr(s, "lang", "") or (s.meta or {}).get("lang")) == "en" and (s.meta or {}).get("cognitive", {}).get("exists", 1) == 1]
    zh_pool = [s for s in longcite_pos if (getattr(s, "lang", "") or (s.meta or {}).get("lang")) == "zh" and (s.meta or {}).get("cognitive", {}).get("exists", 1) == 1]

    def _sig_terms(q: str, lang: str) -> set[str]:
        if lang == "zh":
            cjk = "".join(_CJK_RE.findall(q))
            return {cjk[i : i + 2] for i in range(max(0, len(cjk) - 1))}
        stop = {"what", "which", "where", "when", "about", "there", "their", "these", "those", "would", "could", "should", "according", "document", "based", "mentioned", "following", "describe", "explain"}
        return {w for w in re.findall(r"[a-z]{5,}", q.lower()) if w not in stop}

    out_negs: list[FoveaSample] = []
    for lang, pool, target in (("en", en_pool, target_en_neg), ("zh", zh_pool, target_zh_neg)):
        if len(pool) < 10 or target <= 0:
            continue
        q_idxs = list(range(len(pool)))
        # Prioritize >=40K docs as target documents (~70%) so val_calib long-doc tail stays >33%!
        rng.shuffle(q_idxs)
        d_idxs = list(range(len(pool)))
        rng.shuffle(d_idxs)
        d_idxs.sort(key=lambda i: 0 if sum(len(x) + 1 for x in pool[i].lines) >= 40000 else 1)
        used_docs: set[str] = set()
        emitted = 0
        di_cursor = 0
        for qi in q_idxs:
            if emitted >= target:
                break
            sq = pool[qi]
            q_terms = _sig_terms(sq.query, lang)
            if len(q_terms) < 2:
                continue
            q_doc_id = str((sq.meta or {}).get("doc_id") or sq.sample_id)
            # Scan up to 16 candidate same-language docs for a verified zero-evidence mismatch
            for _ in range(min(16, len(d_idxs))):
                sd = pool[d_idxs[di_cursor % len(d_idxs)]]
                di_cursor += 1
                d_doc_id = str((sd.meta or {}).get("doc_id") or sd.sample_id)
                if d_doc_id == q_doc_id or d_doc_id in used_docs:
                    continue
                body_l = "\n".join(sd.lines).lower()
                hits = sum(1 for t in q_terms if t in body_l)
                if hits / float(len(q_terms)) > 0.20:
                    continue
                # Verified mismatch -> re-check quarantine on combined (query, body) before emitting!
                ok_q, _ = quarantine.check_sample(
                    full_text="\n".join(sd.lines),
                    query=sq.query,
                    doc_id=d_doc_id,
                    source_dataset="zai-org/LongCite-45k",
                    domain="long_doc",
                )
                if not ok_q:
                    continue
                samp = make_l0_sample(
                    sample_id=f"longcite_{lang}_xneg_{stable_hash_id(sq.sample_id, d_doc_id)}",
                    domain="long_doc",
                    source="document",
                    query=sq.query,
                    lines=list(sd.lines),
                    core_lines=set(),
                    doc_type="prose",
                    lang=lang,
                    doc_id=d_doc_id,
                    source_dataset="zai-org/LongCite-45k",
                    cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                    apply_landmarks=False,
                    has_line_labels=True,
                    extra_meta={"doc_chars": sum(len(x) + 1 for x in sd.lines), "subkind": "crossdoc_neg"},
                )
                if samp is not None:
                    out_negs.append(samp)
                    used_docs.add(d_doc_id)
                    emitted += 1
                    break
    print(f"[Source 2B LongCite cross-doc negs] built={len(out_negs)} (en+zh)", flush=True)
    return out_negs


# ---------------------------------------------------------------------------
# Source 3: KRLabsOrg/verbatim-spans (STRICTLY `acl` + `ragbench` ONLY — hard-blocks `squeez`!)
# ---------------------------------------------------------------------------


def build_2026_verbatim_spans(
    quarantine: QuarantineRegistry,
    *,
    target_acl_pos: int = 600,
    target_acl_neg: int = 550,
    target_rag_pos: int = 600,
    target_rag_neg: int = 750,
    target_wiki_ctrl: int = 450,
    target_yn_ctrl: int = 2400,
    seed: int = 42,
) -> list[FoveaSample]:
    rng = random.Random(seed)
    out: list[FoveaSample] = []
    counts = Counter()
    _YN_Q_RE = re.compile(
        r"^(?:can|does|is|was|do|did|are|should|will|has|have|were|could|would|when|who|where)\b",
        re.IGNORECASE,
    )

    # Download canonical train parquet once (128 MB, cached) and stream locally with PyArrow (ZERO HTTP streaming hang!)
    pq_path = Path(hf_hub_download("KRLabsOrg/verbatim-spans", "canonical/train-00000-of-00001.parquet", repo_type="dataset"))

    acl_by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rag_by_q: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for row in _iter_parquet_rows(pq_path, batch_size=2048):
        src_ds = str(row.get("source_dataset") or "").strip().lower()
        # HARD QUARANTINE: NEVER touch `squeez` subset!
        if src_ds not in ("acl", "ragbench"):
            continue
        if src_ds == "acl":
            pid = str(row.get("paper_id") or "")
            if pid and len(acl_by_paper[pid]) < 16:
                acl_by_paper[pid].append(row)
        else:
            pid = str(row.get("paper_id") or "")
            sub = pid.split("/")[1] if "/" in pid else "other"
            q_txt = str(row.get("question") or "").strip()
            if len(q_txt) < 10:
                continue
            # `cuad` asks the same 41 standard clause questions across 510 distinct 40K-120K legal contracts,
            # so group `cuad` by `(sub, paper_id, question)` instead of collapsing distinct contracts together!
            grp_key = (sub, f"{pid}||{q_txt}") if sub == "cuad" else (sub, q_txt)
            if len(rag_by_q[grp_key]) < 14:
                rag_by_q[grp_key].append(row)

    # 1. Process ACL papers (stitch same-paper chunks for natural multi-section length!)
    paper_ids = list(acl_by_paper.keys())
    rng.shuffle(paper_ids)
    for pid in paper_ids:
        if counts["acl_pos"] >= target_acl_pos and counts["acl_neg"] >= target_acl_neg:
            break
        rows = acl_by_paper[pid]
        chunk_map: dict[int, str] = {}
        for r in rows:
            ci = int(r.get("chunk_index") or 0)
            ch = str(r.get("chunk") or "").strip()
            if ch and ci not in chunk_map:
                chunk_map[ci] = ch
        ordered_cids = sorted(chunk_map.keys())
        stitched_parts: list[tuple[int, str]] = []
        tot_c = 0
        for ci in ordered_cids:
            txt = chunk_map[ci]
            if tot_c + len(txt) > 45000 and stitched_parts:
                break
            stitched_parts.append((ci, txt))
            tot_c += len(txt) + 2

        rng.shuffle(rows)
        for r in rows:
            ans = bool(r.get("answerable"))
            if ans and counts["acl_pos"] >= target_acl_pos:
                continue
            if (not ans) and counts["acl_neg"] >= target_acl_neg:
                continue
            q = str(r.get("question") or "").strip()
            if len(q) < 10:
                continue
            target_ci = int(r.get("chunk_index") or 0)
            target_txt = str(r.get("chunk") or "").strip()
            if not target_txt:
                continue
            parts = list(stitched_parts)
            if not any(ci == target_ci for ci, _ in parts):
                parts.append((target_ci, target_txt))
                parts.sort(key=lambda x: x[0])

            full_parts = []
            char_spans: list[tuple[int, int]] = []
            off = 0
            spans_obj = r.get("spans") or {}
            sp_starts = spans_obj.get("start") or []
            sp_ends = spans_obj.get("end") or []
            for ci, ptxt in parts:
                if ci == target_ci and ans:
                    for s0, e0 in zip(sp_starts, sp_ends):
                        if 0 <= int(s0) < int(e0) <= len(ptxt):
                            char_spans.append((off + int(s0), off + int(e0)))
                full_parts.append(ptxt)
                off += len(ptxt) + 2

            full_doc = "\n\n".join(full_parts)
            if len(full_doc) < 1400:
                continue
            if ans and not char_spans:
                continue
            wrap_w = rng.choice((75, 80, 85, 90))
            w_lines, w_core = char_spans_to_lines(full_doc, char_spans, hard_wrap_width=wrap_w, max_line_chars=950)
            w_lines = [re.sub(r"^#{1,4}\s+", "", ln) for ln in w_lines]
            if len(w_lines) < 24:
                continue
            if ans and not (0.03 <= len(w_core) / float(len(w_lines)) <= 0.48):
                continue
            ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=q, doc_id=f"acl_{pid}", source_dataset="KRLabsOrg/verbatim-spans:acl", domain="academic_rag")
            if not ok_q:
                continue
            samp = make_l0_sample(
                sample_id=f"vspan_acl_{stable_hash_id(pid, q, str(ans))}",
                domain="academic_rag",
                source="document",
                query=q,
                lines=w_lines,
                core_lines=w_core if ans else set(),
                doc_type="prose",
                lang="en",
                doc_id=f"acl_{pid}",
                source_dataset="KRLabsOrg/verbatim-spans:acl",
                cognitive={"exists": 1 if ans else 0, "is_closed": 1, "conflict_or_override": 0},
                apply_landmarks=ans,
            )
            if samp is not None:
                out.append(samp)
                counts["acl_pos" if ans else "acl_neg"] += 1
                break  # 1 sample per paper_id guarantees rich entity diversity!

    # 2. Process ragbench grouped by `(sub_source, question)` to reconstruct authentic multi-passage RAG packs!
    #    - `hotpotqa` -> `wiki_doc` (`conflict=0` matched control for WikiContradict!)
    #    - all other sub-sources -> `web_multi` (`conflict=0` + `exists=0` matched control for rag_conflicts!)
    rag_groups = list(rag_by_q.items())
    rng.shuffle(rag_groups)

    def _emit_rag_group(sub: str, raw_q_key: str, grp_rows: list[dict[str, Any]], *, want_ans: bool, domain_name: str) -> bool:
        q = raw_q_key.split("||", 1)[1] if (sub == "cuad" and "||" in raw_q_key) else raw_q_key
        ans_rows = [r for r in grp_rows if bool(r.get("answerable"))]
        unans_rows = [r for r in grp_rows if not bool(r.get("answerable"))]
        if want_ans and not ans_rows:
            return False
        if (not want_ans) and ans_rows:
            return False  # Strictly all-unanswerable pack for true hard negatives!

        # Deduplicate exact chunks while preserving answerable + distractor candidate passages
        seen_txt: set[str] = set()
        picked: list[dict[str, Any]] = []
        pool = list(ans_rows) + list(unans_rows) if want_ans else list(unans_rows)
        rng.shuffle(pool)
        tot_c = 0
        for r in pool:
            ch = str(r.get("chunk") or "").strip()
            if not ch or ch in seen_txt:
                continue
            if tot_c + len(ch) > 42000 and picked:
                continue
            seen_txt.add(ch)
            picked.append(r)
            tot_c += len(ch) + 2
        if want_ans and not any(bool(r.get("answerable")) for r in picked):
            return False

        full_parts: list[str] = []
        char_spans: list[tuple[int, int]] = []
        off = 0
        for r in picked:
            ch = str(r.get("chunk") or "").strip()
            if want_ans and bool(r.get("answerable")):
                spans_obj = r.get("spans") or {}
                for s0, e0 in zip(spans_obj.get("start") or [], spans_obj.get("end") or []):
                    if 0 <= int(s0) < int(e0) <= len(ch):
                        char_spans.append((off + int(s0), off + int(e0)))
            full_parts.append(ch)
            off += len(ch) + 2

        full_doc = "\n\n".join(full_parts)
        if len(full_doc) < 900:
            return False
        if want_ans and not char_spans:
            return False
        wrap_w = rng.choice((80, 85, 90, 95))
        w_lines, w_core = char_spans_to_lines(full_doc, char_spans, hard_wrap_width=wrap_w, max_line_chars=950)
        if len(w_lines) < 16:
            return False
        if want_ans and not (0.005 <= len(w_core) / float(len(w_lines)) <= 0.48):
            return False
        if sub == "cuad" and "||" in raw_q_key:
            base_contract = raw_q_key.split("||", 1)[0].split("__", 1)[0]
            ent_id = f"rag_cuad_{stable_hash_id(base_contract)}"
        else:
            ent_id = f"rag_{sub}_{stable_hash_id(sub, full_doc[:8000])}"
        ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=q, doc_id=ent_id, source_dataset=f"KRLabsOrg/verbatim-spans:ragbench/{sub}", domain=domain_name)
        if not ok_q:
            return False
        samp = make_l0_sample(
            sample_id=f"vspan_rag_{stable_hash_id(sub, raw_q_key, domain_name)}",
            domain=domain_name,
            source="document",
            query=q,
            lines=w_lines,
            core_lines=w_core if want_ans else set(),
            doc_type="prose",
            lang="en",
            doc_id=ent_id,
            source_dataset=f"KRLabsOrg/verbatim-spans:ragbench/{sub}",
            cognitive={"exists": 1 if want_ans else 0, "is_closed": 1, "conflict_or_override": 0},
            apply_landmarks=want_ans,
            extra_meta={"ragbench_sub": sub, "n_passages": len(picked)},
        )
        if samp is not None:
            out.append(samp)
            return True
        return False

    # Pass 0: Stratified Yes/No (`Can/Does/Is/Was/Do/Did/Are...`) `conflict=0` controls across `ragbench`
    #         (eliminates the Yes/No query-prefix shortcut on `rag_conflicts` + `WikiContradict`!)
    used_groups: set[tuple[str, str]] = set()
    sub_pos_counts: Counter[str] = Counter()
    sub_neg_counts: Counter[str] = Counter()

    yn_groups = [
        item
        for item in rag_groups
        if _YN_Q_RE.match(item[0][1].split("||", 1)[1] if (item[0][0] == "cuad" and "||" in item[0][1]) else item[0][1])
    ]
    seen_cuad_pids: set[str] = set()
    cuad_max_total = 175
    for (sub, q), grp in yn_groups:
        if counts["yn_ctrl"] >= target_yn_ctrl:
            break
        if sub == "cuad":
            cpid = q.split("||", 1)[0].split("__", 1)[0]
            if cpid in seen_cuad_pids or len(seen_cuad_pids) >= cuad_max_total:
                continue
        has_ans = any(bool(r.get("answerable")) for r in grp)
        if not has_ans:
            continue
        dom = "long_doc" if sub == "cuad" else ("wiki_doc" if sub in ("hotpotqa", "hagrid", "msmarco") else "web_multi")
        if _emit_rag_group(sub, q, grp, want_ans=True, domain_name=dom):
            counts["yn_ctrl"] += 1
            sub_pos_counts[sub] += 1
            if sub == "cuad":
                seen_cuad_pids.add(q.split("||", 1)[0].split("__", 1)[0])
            used_groups.add((sub, q))

    # Pass A: route `hotpotqa` / `hagrid` positives to `wiki_doc` (`conflict=0` matched control!)
    for (sub, q), grp in rag_groups:
        if (sub, q) in used_groups:
            continue
        if counts["wiki_ctrl"] >= target_wiki_ctrl:
            break
        if sub in ("hotpotqa", "hagrid"):
            if _emit_rag_group(sub, q, grp, want_ans=True, domain_name="wiki_doc"):
                counts["wiki_ctrl"] += 1
                sub_pos_counts[sub] += 1
                used_groups.add((sub, q))

    # Pass B1: emit `web_multi` positives first so we know exact per-sub-source positive counts!
    for (sub, q), grp in rag_groups:
        if (sub, q) in used_groups:
            continue
        if counts["rag_pos"] >= target_rag_pos and counts["wiki_ctrl"] >= target_wiki_ctrl:
            break
        if sub == "cuad":
            cpid = q.split("||", 1)[0].split("__", 1)[0]
            if cpid in seen_cuad_pids or len(seen_cuad_pids) >= cuad_max_total:
                continue
        has_ans = any(bool(r.get("answerable")) for r in grp)
        if not has_ans:
            continue
        if counts["wiki_ctrl"] < target_wiki_ctrl and sub in ("hotpotqa", "hagrid", "msmarco"):
            if _emit_rag_group(sub, q, grp, want_ans=True, domain_name="wiki_doc"):
                counts["wiki_ctrl"] += 1
                sub_pos_counts[sub] += 1
                used_groups.add((sub, q))
        elif counts["rag_pos"] < target_rag_pos:
            dom = "long_doc" if sub == "cuad" else "web_multi"
            if _emit_rag_group(sub, q, grp, want_ans=True, domain_name=dom):
                counts["rag_pos"] += 1
                sub_pos_counts[sub] += 1
                if sub == "cuad":
                    seen_cuad_pids.add(q.split("||", 1)[0].split("__", 1)[0])
                used_groups.add((sub, q))

    # Pass B2: emit `rag_neg` balanced PER SUB-SOURCE (caps every sub-source <= 0.55x its positives so no sub-source dominates `exists=0`!)
    per_sub_neg_cap = max(25, int(target_rag_neg * 0.24))
    for (sub, q), grp in rag_groups:
        if (sub, q) in used_groups:
            continue
        if counts["rag_neg"] >= target_rag_neg:
            break
        if sub == "cuad":
            cpid = q.split("||", 1)[0].split("__", 1)[0]
            if cpid in seen_cuad_pids or len(seen_cuad_pids) >= cuad_max_total:
                continue
        if any(bool(r.get("answerable")) for r in grp):
            continue
        sub_cap = min(per_sub_neg_cap, max(15, int(sub_pos_counts.get(sub, 0) * 0.55) + 8))
        if sub_neg_counts[sub] >= sub_cap:
            continue
        dom = "long_doc" if sub == "cuad" else ("wiki_doc" if sub in ("hotpotqa", "hagrid", "msmarco") else "web_multi")
        if _emit_rag_group(sub, q, grp, want_ans=False, domain_name=dom):
            counts["rag_neg"] += 1
            sub_neg_counts[sub] += 1
            if sub == "cuad":
                seen_cuad_pids.add(q.split("||", 1)[0].split("__", 1)[0])

    # Pass C: Deterministic cross-doc `exists=0` hard negatives for `wiki_doc` (hotpotqa/hagrid/msmarco)
    #         so `wiki_doc` has ~18-20% `exists=0` matching the global rate (zero `wiki_doc=0% neg` shortcut!).
    wiki_pos_pool = [s for s in out if s.domain == "wiki_doc" and not s.is_negative]
    target_wiki_xneg = min(len(wiki_pos_pool) // 4, max(8, int(len(wiki_pos_pool) * 0.22)))
    if len(wiki_pos_pool) >= 12 and target_wiki_xneg > 0:
        qi_l = list(range(len(wiki_pos_pool)))
        di_l = list(range(len(wiki_pos_pool)))
        rng.shuffle(qi_l)
        rng.shuffle(di_l)
        used_wd: set[str] = set()
        stop_w = {"which", "where", "there", "their", "about", "first", "after", "before", "under", "between", "known", "called", "named", "found", "based"}
        cur_w = 0
        for qi in qi_l:
            if counts["wiki_xneg"] >= target_wiki_xneg:
                break
            sq = wiki_pos_pool[qi]
            q_terms = {w for w in re.findall(r"[a-z]{5,}", sq.query.lower()) if w not in stop_w}
            if len(q_terms) < 2:
                continue
            q_did = str((sq.meta or {}).get("doc_id") or sq.sample_id)
            for _ in range(min(16, len(di_l))):
                sd = wiki_pos_pool[di_l[cur_w % len(di_l)]]
                cur_w += 1
                d_did = str((sd.meta or {}).get("doc_id") or sd.sample_id)
                if d_did == q_did or d_did in used_wd:
                    continue
                body_l = "\n".join(sd.lines).lower()
                if sum(1 for t in q_terms if t in body_l) / float(len(q_terms)) > 0.20:
                    continue
                orig_sd = str((sd.meta or {}).get("source_dataset") or "KRLabsOrg/verbatim-spans:ragbench/hotpotqa")
                ok_q, _ = quarantine.check_sample(full_text="\n".join(sd.lines), query=sq.query, doc_id=d_did, source_dataset=orig_sd, domain="wiki_doc")
                if not ok_q:
                    continue
                samp = make_l0_sample(
                    sample_id=f"vspan_wxneg_{stable_hash_id(sq.sample_id, d_did)}",
                    domain="wiki_doc",
                    source="document",
                    query=sq.query,
                    lines=list(sd.lines),
                    core_lines=set(),
                    doc_type="prose",
                    lang="en",
                    doc_id=d_did,
                    source_dataset=orig_sd,
                    cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                    apply_landmarks=False,
                    has_line_labels=True,
                    extra_meta={"subkind": "crossdoc_neg"},
                )
                if samp is not None:
                    out.append(samp)
                    used_wd.add(d_did)
                    counts["wiki_xneg"] += 1
                    break
            used_groups.add((sub, q))

    print(f"[Source 3 verbatim-spans acl+ragbench] built={len(out)} detail={dict(counts)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Source 4: Anonymous-Team-HC-RAG/Multi-doc-2025 (SEC 10-K HTML->MD tables + cross-year conflict)
# ---------------------------------------------------------------------------


def _sec_html_to_markdown_lines(html_path: Path, cache_dir: Path, max_chars: int = 450000) -> list[str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfile = cache_dir / (html_path.stem + ".v2.txt")
    if cfile.is_file():
        return cfile.read_text(encoding="utf-8").splitlines()

    import warnings
    from bs4 import XMLParsedAsHTMLWarning

    raw = html_path.read_text(encoding="utf-8", errors="ignore")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        try:
            soup = BeautifulSoup(raw, "lxml")
        except Exception:
            soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "ix:header", "ix:hidden"]):
        tag.decompose()

    out_lines: list[str] = []
    tot_c = 0
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "table", "div"]):
        if el.name == "div" and el.find(["p", "table", "div"]):
            continue
        if el.name == "table":
            rows_md: list[str] = []
            for tr in el.find_all("tr")[:80]:
                cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tr.find_all(["th", "td"])]
                cells = [c for c in cells if c]
                if len(cells) >= 2:
                    rows_md.append("| " + " | ".join(cells[:10]) + " |")
            if len(rows_md) >= 2:
                sep = "| " + " | ".join(["---"] * min(10, rows_md[0].count("|") - 1)) + " |"
                block = [rows_md[0], sep] + rows_md[1:]
                for b in block:
                    out_lines.append(b[:950])
                    tot_c += len(b) + 1
        else:
            txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if len(txt) < 12:
                continue
            if el.name in ("h1", "h2", "h3", "h4"):
                txt = f"## {txt}"
            out_lines.append(txt[:950])
            tot_c += len(txt) + 1
        if tot_c >= max_chars:
            break

    dedup: list[str] = []
    for ln in out_lines:
        if not dedup or dedup[-1] != ln:
            dedup.append(ln)
    cfile.write_text("\n".join(dedup), encoding="utf-8")
    return dedup


def _extract_answer_anchors(answer: str) -> list[str]:
    ans = str(answer or "").strip()
    if not ans:
        return []
    anchors: list[str] = []
    for num in re.findall(r"\b\d[\d,]*(?:\.\d+)?%?\b", ans):
        clean_n = num.replace(",", "")
        if len(clean_n) >= 3:
            anchors.append(num.lower())
            if clean_n != num.lower():
                anchors.append(clean_n)
    # Also extract distinctive proper-noun / financial phrases from non-numeric answers
    if not anchors and 6 <= len(ans) <= 120:
        anchors.append(ans.lower()[:60])
    elif 8 <= len(ans) <= 70:
        anchors.append(ans.lower())
    return list(dict.fromkeys(anchors))[:8]


def _window_around_core(lines: list[str], core: set[int], rng: random.Random, max_chars: int = 85000) -> tuple[list[str], set[int]]:
    """Slice a natural 40K–85K window covering `core` at a randomized relative position (prevents quintile bias!)."""
    tot_c = sum(len(x) + 1 for x in lines)
    if tot_c <= max_chars:
        return lines, core
    lo_c, hi_c = min(core), max(core)
    # Randomize how much context goes before `lo_c` (15%..85% of budget) so quintile distribution stays flat!
    before_budget = int(max_chars * rng.uniform(0.15, 0.85))
    start = lo_c
    acc = 0
    while start > 0 and acc < before_budget:
        start -= 1
        acc += len(lines[start]) + 1
    end = start
    acc2 = 0
    while end < len(lines) and (acc2 < max_chars or end <= hi_c):
        acc2 += len(lines[end]) + 1
        end += 1
        if acc2 > max_chars * 1.35 and end > hi_c:
            break
    sub = lines[start:end]
    new_core = {g - start for g in core if start <= g < end}
    return sub, new_core


def build_2026_multidoc_2025(
    quarantine: QuarantineRegistry,
    *,
    target_loc: int = 900,
    target_unclosed: int = 550,
    target_conflict: int = 297,
    cache_dir: Path = Path("/tmp/fovea_md2025_md_cache"),
    seed: int = 42,
) -> list[FoveaSample]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    # Strictly train + val ONLY (test.json is frozen blind benchmark!)
    for fn in ("train.json", "val.json"):
        p = hf_hub_download("Anonymous-Team-HC-RAG/Multi-doc-2025", fn, repo_type="dataset")
        rows.extend(json.load(open(p, encoding="utf-8")))

    # Group by company & prioritize already-cached HF HTMLs first so pilot/re-runs need ZERO extra downloads!
    cached_html_stems: set[str] = set()
    for snap in Path("/root/.cache/huggingface/hub/datasets--Anonymous-Team-HC-RAG--Multi-doc-2025/snapshots").glob("*/original_doc/*.html"):
        cached_html_stems.add(snap.stem)

    by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_comp[str(r.get("company") or "UNK")].append(r)
    comp_order = sorted(
        by_comp.keys(),
        key=lambda c: (0 if any(s.startswith(f"{c}_") for s in cached_html_stems) else 1, rng.random()),
    )
    ordered_rows: list[dict[str, Any]] = []
    for c in comp_order:
        grp = by_comp[c]
        rng.shuffle(grp)
        ordered_rows.extend(grp)

    out: list[FoveaSample] = []
    counts = Counter()
    html_cache: dict[str, list[str] | None] = {}

    def _get_10k(company: str, year: str) -> list[str] | None:
        key = f"{company}_{year}"
        if key in html_cache:
            return html_cache[key]
        try:
            hp = Path(hf_hub_download("Anonymous-Team-HC-RAG/Multi-doc-2025", f"original_doc/{key}.html", repo_type="dataset"))
            lines = _sec_html_to_markdown_lines(hp, cache_dir, max_chars=450000)
            html_cache[key] = lines if len(lines) >= 25 else None
        except Exception:
            html_cache[key] = None
        return html_cache[key]

    _MD25_OVERRIDE_RE = re.compile(
        r"\b(new|added|additional|revis|restat|updat|modif|introduc|shift|differ|diverg|discrep|contrast|replac|supersede|versus|vs\.?|rather than|no longer|removed|eliminat|policy|dividend|risk)\b",
        re.IGNORECASE,
    )

    for r in ordered_rows:
        if counts["loc"] >= target_loc and counts["unclosed"] >= target_unclosed and counts["conflict"] >= target_conflict:
            break
        q = str(r.get("question") or "").strip()
        if len(q) < 12:
            continue
        is_cy = bool(r.get("is_cross_year"))
        is_cd = bool(r.get("is_cross_doc"))
        intent = str(r.get("intent") or "").strip().lower()
        company = str(r.get("company") or "").strip()
        companies = [str(c).strip() for c in (r.get("companies") or ([company] if company else [])) if str(c).strip()]
        years = [str(y).strip() for y in (r.get("years_required") or ([r.get("year")] if r.get("year") else [])) if str(y).strip()]
        if not companies or not years:
            continue

        # 1. Cross-year filings: genuine revision/addition/override/comparative divergence -> `conflict_or_override=1`;
        #    pure numeric multi-year aggregation (`intent == "trend"` without revision/override) -> `is_closed=0, conflict=0`!
        def _slice_filing_body(ls: list[str], take_n: int) -> list[str]:
            # Skip statutory SEC cover-page & Item 1A header boilerplate (`[:120]`) and randomize interior window
            body = ls[120:] if len(ls) > 350 else ls
            if len(body) <= take_n:
                return body
            hi = max(1, len(body) - take_n)
            st = rng.randint(int(hi * 0.25), int(hi * 0.85))
            return body[st : st + take_n]

        if is_cy:
            is_genuine_override = (intent != "trend") or bool(_MD25_OVERRIDE_RE.search(q))
            if is_genuine_override and counts["conflict"] < target_conflict:
                docs_lines: list[str] = []
                pairs = [(c, y) for c in companies[:2] for y in years[:3]][:4]
                for comp, y in pairs:
                    ls = _get_10k(comp, y)
                    if ls:
                        docs_lines.append(f"# {comp} FY{y} Form 10-K")
                        docs_lines.extend(_slice_filing_body(ls, 320))
                if len(docs_lines) < 40:
                    continue
                w_lines, _ = wrap_lines_and_remap(docs_lines, set(), max_line_chars=950)
                ent_id = f"sec10k_{'_'.join(sorted(companies[:2]))}"
                ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=q, doc_id=ent_id, source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025", domain="finance_sec")
                if not ok_q:
                    continue
                samp = make_l0_sample(
                    sample_id=f"md25_cf_{r['id']}",
                    domain="finance_sec",
                    source="document",
                    query=q,
                    lines=w_lines,
                    core_lines=set(),
                    doc_type="table",
                    lang="en",
                    doc_id=ent_id,
                    source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025",
                    cognitive={"exists": 1, "is_closed": 0, "conflict_or_override": 1},
                    apply_landmarks=False,
                    has_line_labels=False,
                    extra_meta={"md25_intent": intent},
                )
                if samp is not None:
                    out.append(samp)
                    counts["conflict"] += 1
                continue
            elif (not is_genuine_override) and counts["unclosed"] < target_unclosed:
                docs_lines = []
                pairs = [(c, y) for c in companies[:2] for y in years[:3]][:4]
                for comp, y in pairs:
                    ls = _get_10k(comp, y)
                    if ls:
                        docs_lines.append(f"# {comp} FY{y} Form 10-K")
                        docs_lines.extend(_slice_filing_body(ls, 320))
                if len(docs_lines) < 40:
                    continue
                w_lines, _ = wrap_lines_and_remap(docs_lines, set(), max_line_chars=950)
                ent_id = f"sec10k_{'_'.join(sorted(companies[:2]))}"
                ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=q, doc_id=ent_id, source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025", domain="finance_sec")
                if not ok_q:
                    continue
                samp = make_l0_sample(
                    sample_id=f"md25_tr_{r['id']}",
                    domain="finance_sec",
                    source="document",
                    query=q,
                    lines=w_lines,
                    core_lines=set(),
                    doc_type="table",
                    lang="en",
                    doc_id=ent_id,
                    source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025",
                    cognitive={"exists": 1, "is_closed": 0, "conflict_or_override": 0},
                    apply_landmarks=False,
                    has_line_labels=False,
                    extra_meta={"md25_intent": intent},
                )
                if samp is not None:
                    out.append(samp)
                    counts["unclosed"] += 1
                continue

        # 2. Cross-company comparison (`is_closed=0`)
        if is_cd and (not is_cy) and counts["unclosed"] < target_unclosed:
            docs_lines = []
            for comp in companies[:2]:
                ls = _get_10k(comp, years[0])
                if ls:
                    docs_lines.append(f"# {comp} FY{years[0]} Form 10-K")
                    docs_lines.extend(_slice_filing_body(ls, 380))
            if len(docs_lines) < 40:
                continue
            w_lines, _ = wrap_lines_and_remap(docs_lines, set(), max_line_chars=950)
            ent_id = f"sec10k_{'_'.join(sorted(companies[:2]))}"
            ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=q, doc_id=ent_id, source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025", domain="finance_sec")
            if not ok_q:
                continue
            samp = make_l0_sample(
                sample_id=f"md25_uncl_{r['id']}",
                domain="finance_sec",
                source="document",
                query=q,
                lines=w_lines,
                core_lines=set(),
                doc_type="table",
                lang="en",
                doc_id=ent_id,
                source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025",
                cognitive={"exists": 1, "is_closed": 0, "conflict_or_override": 0},
                apply_landmarks=False,
                has_line_labels=False,
            )
            if samp is not None:
                out.append(samp)
                counts["unclosed"] += 1
            continue

        # 3. Single-10K localized table/prose QA (`is_closed=1, conflict=0`)
        if (not is_cd) and (not is_cy) and counts["loc"] < target_loc:
            ls = _get_10k(companies[0], years[0])
            if not ls:
                continue
            ls_body = ls[120:] if len(ls) > 350 else ls
            anchors = _extract_answer_anchors(str(r.get("answer") or ""))
            if not anchors:
                continue
            core: set[int] = set()
            for li, ln in enumerate(ls_body):
                ln_l = ln.lower()
                if any(a in ln_l for a in anchors):
                    core.add(li)
            if not core or len(core) > max(60, int(0.25 * len(ls_body))):
                continue
            win_ls, win_core = _window_around_core(ls_body, core, rng, max_chars=55000)
            if not win_core:
                continue
            w_lines, w_core = wrap_lines_and_remap(win_ls, win_core, max_line_chars=950)
            ent_id = f"sec10k_{companies[0]}"
            ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=q, doc_id=ent_id, source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025", domain="finance_sec")
            if not ok_q:
                continue
            samp = make_l0_sample(
                sample_id=f"md25_loc_{r['id']}",
                domain="finance_sec",
                source="document",
                query=q,
                lines=w_lines,
                core_lines=w_core,
                doc_type="table",
                lang="en",
                doc_id=ent_id,
                source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025",
                cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 0},
                apply_landmarks=True,
            )
            if samp is not None:
                out.append(samp)
                counts["loc"] += 1

    print(f"[Source 4 Multi-doc-2025] built={len(out)} detail={dict(counts)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Source 5: mytown-local-gov-meetings + laion/Scientific-Summaries (2026 P3 global + local control)
# ---------------------------------------------------------------------------

# Shared neutral query wrappers for `mytown` global & local (ZERO global-vs-local template split!)
_MEETING_SHARED_PATTERNS = [
    "{x}",
    "What happened regarding {x}?",
    "How did the meeting address {x}?",
    "What was discussed about {x}?",
    "Details and outcome for {x}",
    "What action was taken on {x}?",
]

_MEETING_OUTCOME_STRIP_RE = re.compile(
    r"^(?:(?:City\s+)?Council\s+|Board\s+|Commission\s+|Committee\s+)?(?:Approved|Approves|Denied|Denies|Adopted|Adopts|Tabled|Deferred|Recommended(?:\s+approval\s+for)?|Authorized|Directed|Voted\s+to\s+\w+|Found|Passed|Rejected|Amended)\s+",
    re.IGNORECASE,
)

_EN_STOP_COMMON = frozenset({"the", "and", "to", "of", "in", "that", "for", "is", "on", "we", "be", "it", "you", "this", "with", "are", "have", "not", "at", "as"})


def _is_clean_asr_transcript(raw_text: str) -> bool:
    """Reject garbled auto-caption transcripts (e.g. broken OCR/ASR word fragments)."""
    toks = re.findall(r"[A-Za-z']+", raw_text[:8000])
    if len(toks) < 120:
        return False
    low = [t.lower() for t in toks]
    stop_r = sum(1 for t in low if t in _EN_STOP_COMMON) / float(len(low))
    short_r = sum(1 for t in low if len(t) == 1 and t not in ("a", "i")) / float(len(low))
    # Broken captions also contain unusually high rates of non-vowel consonant soup tokens (>=4 chars with no vowel)
    novowel_r = sum(1 for t in low if len(t) >= 4 and not re.search(r"[aeiouy]", t)) / float(len(low))
    return stop_r >= 0.16 and short_r <= 0.03 and novowel_r <= 0.03


def _split_transcript_to_lines(raw_text: str) -> list[str]:
    # Split on `>>` speaker shifts or sentence boundaries into natural 120-260 char lines
    parts = re.split(r"(?=>>\s*)", raw_text)
    lines: list[str] = []
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip()
        if not p:
            continue
        if len(p) <= 240:
            lines.append(p)
        else:
            sents = re.split(r"(?<=[.!?])\s+", p)
            buf = ""
            for s in sents:
                if buf and len(buf) + len(s) + 1 > 220:
                    lines.append(buf)
                    buf = s
                else:
                    buf = f"{buf} {s}".strip() if buf else s
            if buf:
                lines.append(buf)
    return lines


def _distinctive_item_tokens(item_text: str) -> list[str]:
    toks = []
    # Dollar figures or proper nouns / ordinance numbers
    for m in re.findall(r"\$[\d,]+(?:\.\d+)?(?:[KMB])?|\b[A-Z][a-z]{3,}(?:\s+[A-Z][a-z]{2,}){1,2}\b|\b\d{4,}\b", item_text):
        ml = m.lower().strip()
        if ml not in ("council", "approved", "unanimous", "city council", "planning commission", "motion", "board"):
            toks.append(ml)
    return list(dict.fromkeys(toks))[:5]


def _fetch_hf_rows_cached(
    dataset: str,
    config: str,
    split: str,
    n_rows: int,
    cache_path: Path,
    *,
    page_size: int = 100,
    max_workers: int = 6,
) -> list[dict[str, Any]]:
    """Fast gzipped parallel HF datasets-server fetcher with incremental local JSONL cache."""
    import concurrent.futures
    import gzip
    import time as _time
    import urllib.parse

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: list[dict[str, Any]] = []
    if cache_path.is_file():
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        cached.append(json.loads(line))
                    except Exception:
                        continue
    if len(cached) >= n_rows:
        return cached[:n_rows]

    start_off = len(cached)
    offsets = list(range(start_off, n_rows, page_size))
    ds_q = urllib.parse.quote(dataset, safe="")
    cfg_q = urllib.parse.quote(config, safe="")

    def _fetch_page(off: int) -> tuple[int, list[dict[str, Any]] | None]:
        ln = min(page_size, n_rows - off)
        url = f"https://datasets-server.huggingface.co/rows?dataset={ds_q}&config={cfg_q}&split={split}&offset={off}&length={ln}"
        for attempt in range(6):
            try:
                _time.sleep(0.18)
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    raw = r.read()
                    if r.headers.get("Content-Encoding") == "gzip":
                        raw = gzip.decompress(raw)
                return off, [x["row"] for x in json.loads(raw).get("rows", [])]
            except Exception as e:
                wait_s = min(12.0, 1.5 * (2**attempt))
                if attempt == 5:
                    print(f"[hf_rows] warn {dataset}:{config} off={off} err={e}", flush=True)
                _time.sleep(wait_s)
        return off, None

    eff_workers = min(max_workers, 3)
    batch_pages = max(eff_workers * 3, 9)
    for bi in range(0, len(offsets), batch_pages):
        sub_offs = offsets[bi : bi + batch_pages]
        fetched_pages: dict[int, list[dict[str, Any]] | None] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as ex:
            for off, rows in ex.map(_fetch_page, sub_offs):
                fetched_pages[off] = rows

        new_rows: list[dict[str, Any]] = []
        hit_eof = False
        for off in sub_offs:
            rows = fetched_pages.get(off)
            if rows is None:
                # Transient error on one page: skip cleanly without aborting remaining batches!
                continue
            if len(rows) == 0:
                hit_eof = True
                break
            new_rows.extend(rows)

        if new_rows:
            with cache_path.open("a", encoding="utf-8") as fh:
                for r in new_rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            cached.extend(new_rows)
            if len(offsets) > batch_pages:
                print(f"[hf_rows] {dataset}:{config} cached={len(cached)}/{n_rows}", flush=True)
        if hit_eof:
            break
    return cached[:n_rows]


def build_2026_meetings_and_science(
    quarantine: QuarantineRegistry,
    *,
    target_mytown_global: int = 700,
    target_mytown_local: int = 500,
    target_sci_global: int = 800,
    cache_dir: Path = Path("/root/fovea/data/v2_2026/cache"),
    seed: int = 42,
) -> list[FoveaSample]:
    rng = random.Random(seed)
    out: list[FoveaSample] = []
    counts = Counter()

    # --- 5A: jazzypajamas/mytown-local-gov-meetings (gzipped parallel datasets-server + local JSONL cache!) ---
    want_tr = max(160, int((target_mytown_global + target_mytown_local) * 1.9))
    want_dec = max(550, int(want_tr * 2.2))
    dec_rows = _fetch_hf_rows_cached(
        "jazzypajamas/mytown-local-gov-meetings",
        "decisions",
        "train",
        want_dec,
        cache_dir / "mytown_decisions.jsonl",
        page_size=100,
        max_workers=3,
    )
    dec_by_mid: dict[int, dict[str, Any]] = {}
    for d in dec_rows:
        mid = d.get("meeting_id")
        if mid is not None:
            dec_by_mid[int(mid)] = d

    tr_rows = _fetch_hf_rows_cached(
        "jazzypajamas/mytown-local-gov-meetings",
        "transcripts",
        "train",
        want_tr,
        cache_dir / "mytown_transcripts.jsonl",
        page_size=40,
        max_workers=3,
    )
    for tr in tr_rows:
        if counts["mytown_global"] >= target_mytown_global and counts["mytown_local"] >= target_mytown_local:
            break
        mid = tr.get("meeting_id")
        if mid is None or int(mid) not in dec_by_mid:
            continue
        raw_t = html.unescape(str(tr.get("text") or "")).strip()
        if len(raw_t) < 6000 or len(raw_t) > 190000:
            continue
        if not _is_clean_asr_transcript(raw_t):
            continue
        dec = dec_by_mid[int(mid)]
        tags = dec.get("tags") or []
        if isinstance(tags, str):
            try:
                tags = json.loads(tags)
            except Exception:
                tags = []
        decs = dec.get("decisions") or []
        if isinstance(decs, str):
            try:
                decs = json.loads(decs)
            except Exception:
                decs = []
        if not decs:
            continue

        lines = _split_transcript_to_lines(raw_t)
        if len(lines) < 35:
            continue
        w_lines, _ = wrap_lines_and_remap(lines, set(), max_line_chars=950)
        full_text = "\n".join(w_lines)
        ok_q, _ = quarantine.check_sample(full_text=full_text, doc_id=f"mytown_{mid}", source_dataset="jazzypajamas/mytown-local-gov-meetings", domain="gov_meeting")
        if not ok_q:
            continue

        emitted_local = False
        if counts["mytown_local"] < target_mytown_local and (counts["mytown_local"] <= counts["mytown_global"] or counts["mytown_global"] >= target_mytown_global):
            rng.shuffle(decs)
            for item in decs[:5]:
                item_s = re.sub(r"\s*\([^)]*(?:votes?|\d+\s*-\s*\d+)[^)]*\)", "", str(item)).strip()
                item_s = re.sub(r"^(?:Approved|Denied|Adopted|Tabled|Deferred)\s+", "", item_s, flags=re.IGNORECASE).strip()
                if len(item_s) < 18 or len(item_s) > 140:
                    continue
                dtoks = _distinctive_item_tokens(item_s)
                if not dtoks:
                    continue
                hits = [i for i, ln in enumerate(w_lines) if any(dt in ln.lower() for dt in dtoks)]
                if 2 <= len(hits) <= max(25, int(0.18 * len(w_lines))):
                    span_r = (max(hits) - min(hits)) / float(max(len(w_lines) - 1, 1))
                    if span_r <= 0.35:
                        item_clean = _MEETING_OUTCOME_STRIP_RE.sub("", item_s).strip() or item_s
                        q_loc = rng.choice(_MEETING_SHARED_PATTERNS).format(x=item_clean)
                        samp = make_l0_sample(
                            sample_id=f"mytown_loc_{mid}",
                            domain="gov_meeting",
                            source="transcript",
                            query=q_loc,
                            lines=w_lines,
                            core_lines=set(hits),
                            doc_type="dialogue",
                            lang="en",
                            doc_id=f"mytown_{mid}",
                            source_dataset="jazzypajamas/mytown-local-gov-meetings",
                            cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 0},
                            apply_landmarks=True,
                        )
                        if samp is not None:
                            out.append(samp)
                            counts["mytown_local"] += 1
                            emitted_local = True
                            break

        if (not emitted_local) and counts["mytown_global"] < target_mytown_global:
            raw_hl = re.sub(r"\s*\([^)]*(?:votes?|\d+\s*-\s*\d+)[^)]*\)", "", str(dec.get("headline") or "")).strip()
            clean_hl = _MEETING_OUTCOME_STRIP_RE.sub("", raw_hl).strip()
            if len(clean_hl) < 14:
                clean_tags = [str(t).replace("-", " ") for t in tags if str(t).strip()][:3]
                clean_hl = ", ".join(clean_tags) if clean_tags else "municipal agenda items"
            q_glob = rng.choice(_MEETING_SHARED_PATTERNS).format(x=clean_hl[:130])
            samp = make_l0_sample(
                sample_id=f"mytown_glob_{mid}",
                domain="gov_meeting",
                source="transcript",
                query=q_glob,
                lines=w_lines,
                core_lines=set(),
                doc_type="dialogue",
                lang="en",
                doc_id=f"mytown_{mid}",
                source_dataset="jazzypajamas/mytown-local-gov-meetings",
                cognitive={"exists": 1, "is_closed": 0, "conflict_or_override": 0},
                apply_landmarks=False,
                has_line_labels=False,
            )
            if samp is not None:
                out.append(samp)
                counts["mytown_global"] += 1

    # --- 5B: laion/Scientific-Summaries (gzipped parallel datasets-server + local JSONL cache!) ---
    want_sci = max(75, int(target_sci_global * 1.45))
    sci_rows = _fetch_hf_rows_cached(
        "laion/Scientific-Summaries",
        "additional_summaries",
        "train",
        want_sci,
        cache_dir / "sci_summaries.jsonl",
        page_size=40,
        max_workers=3,
    )
    for ri, row in enumerate(sci_rows):
        if counts["sci_global"] >= target_sci_global:
            break
        if row.get("oa_is_open_access") is False:
            continue
        txt = str(row.get("text_sanitized") or row.get("text_raw") or "").strip()
        if len(txt) < 3000 or len(txt) > 120000:
            continue
        # Match `acl` paper length spectrum (`[2.0K, 10.5K]` chars) AND paragraph/line-length distribution!
        max_sci_c = rng.randint(2000, 10500)
        if len(txt) > max_sci_c:
            txt = txt[:max_sci_c]
        # Break dense plain-text walls into natural 2-4 sentence paragraphs with blank lines (matching `acl` mean line len!)
        raw_lines = normalize_lines(txt)
        norm_para: list[str] = []
        for ln in raw_lines:
            s_ln = re.sub(r"^#{1,4}\s+", "", ln.strip())
            if not s_ln:
                if norm_para and norm_para[-1] != "":
                    norm_para.append("")
                continue
            if len(s_ln) > 350:
                sents = re.split(r"(?<=[.!?])\s+", s_ln)
                step = rng.choice((2, 3, 4))
                for k in range(0, len(sents), step):
                    norm_para.append(" ".join(sents[k : k + step]))
                    norm_para.append("")
            else:
                norm_para.append(s_ln)
        wrap_w = rng.choice((60, 66, 72, 78))
        w_lines, _ = wrap_lines_and_remap(norm_para, set(), hard_wrap_width=wrap_w, max_line_chars=950)
        if len(w_lines) < 24:
            continue
        # Extract clean scholarly topic/question (NO broken `"How the ..."` or template prefixes!)
        q_sci = ""
        rq_raw = str(row.get("research_question_hypothesis") or "").strip()
        if rq_raw.startswith("["):
            try:
                rq_obj = json.loads(rq_raw)
                if isinstance(rq_obj, list) and rq_obj and isinstance(rq_obj[0], dict):
                    cand_q = str(next(iter(rq_obj[0].keys()), "")).strip()
                    if cand_q.endswith("?") and len(cand_q) >= 18:
                        q_sci = cand_q
            except Exception:
                q_sci = ""
        if len(q_sci) < 16:
            raw_title = str(row.get("source_title") or row.get("oa_title") or row.get("summary_title") or "").strip()
            # Keep natural content phrase (strip leading article `A / An / The / Study of` so it matches ACL keyword style!)
            raw_title = re.sub(r"^(?:A\s+Study\s+(?:of|on)\s+|An?\s+|The\s+)", "", raw_title, flags=re.IGNORECASE).strip()
            q_sci = re.sub(r"\s+", " ", raw_title).strip()
        q_sci = re.sub(r"\s+", " ", q_sci).strip()[:160]
        if len(q_sci) < 12:
            continue
        doc_key = str(row.get("openalex_id") or row.get("paper_id") or stable_hash_id(q_sci, str(ri)))
        ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=q_sci, doc_id=f"sci_{doc_key}", source_dataset="laion/Scientific-Summaries", domain="academic_rag")
        if not ok_q:
            continue
        samp = make_l0_sample(
            sample_id=f"scisum_{stable_hash_id(doc_key, str(ri))}",
            domain="academic_rag",
            source="document",
            query=q_sci,
            lines=w_lines,
            core_lines=set(),
            doc_type="prose",
            lang="en",
            doc_id=f"sci_{doc_key}",
            source_dataset="laion/Scientific-Summaries",
            cognitive={"exists": 1, "is_closed": 0, "conflict_or_override": 0},
            apply_landmarks=False,
            has_line_labels=False,
        )
        if samp is not None:
            out.append(samp)
            counts["sci_global"] += 1

    # --- 5C: Deterministic cross-meeting `exists=0` hard negatives for `gov_meeting` (eliminates `src_transcript` shortcut!) ---
    mt_pool = [s for s in out if s.domain == "gov_meeting"]
    target_mt_neg = min(len(mt_pool) // 3, max(12, int((target_mytown_global + target_mytown_local) * 0.22)))
    if len(mt_pool) >= 8 and target_mt_neg > 0:
        q_idx = list(range(len(mt_pool)))
        d_idx = list(range(len(mt_pool)))
        rng.shuffle(q_idx)
        rng.shuffle(d_idx)
        used_mt_docs: set[str] = set()
        stop_mt = {"council", "board", "meeting", "session", "hearing", "motion", "votes", "action", "actions", "public", "regarding", "decided", "recorded", "terms", "funding", "items", "agenda", "committee"}
        cur = 0
        for qi in q_idx:
            if counts["mytown_neg"] >= target_mt_neg:
                break
            sq = mt_pool[qi]
            q_terms = {w for w in re.findall(r"[a-z]{5,}", sq.query.lower()) if w not in stop_mt}
            if len(q_terms) < 2:
                continue
            q_did = str((sq.meta or {}).get("doc_id") or sq.sample_id)
            for _ in range(min(16, len(d_idx))):
                sd = mt_pool[d_idx[cur % len(d_idx)]]
                cur += 1
                d_did = str((sd.meta or {}).get("doc_id") or sd.sample_id)
                if d_did == q_did or d_did in used_mt_docs:
                    continue
                body_l = "\n".join(sd.lines).lower()
                if sum(1 for t in q_terms if t in body_l) / float(len(q_terms)) > 0.20:
                    continue
                ok_q, _ = quarantine.check_sample(full_text="\n".join(sd.lines), query=sq.query, doc_id=d_did, source_dataset="jazzypajamas/mytown-local-gov-meetings", domain="gov_meeting")
                if not ok_q:
                    continue
                samp = make_l0_sample(
                    sample_id=f"mytown_xneg_{stable_hash_id(sq.sample_id, d_did)}",
                    domain="gov_meeting",
                    source="transcript",
                    query=sq.query,
                    lines=list(sd.lines),
                    core_lines=set(),
                    doc_type="dialogue",
                    lang="en",
                    doc_id=d_did,
                    source_dataset="jazzypajamas/mytown-local-gov-meetings",
                    cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                    apply_landmarks=False,
                    has_line_labels=True,
                    extra_meta={"subkind": "crossdoc_neg"},
                )
                if samp is not None:
                    out.append(samp)
                    used_mt_docs.add(d_did)
                    counts["mytown_neg"] += 1
                    break

    # --- 5D: Deterministic cross-paper `exists=0` hard negatives for `scisum` (balances academic_rag `exists=0`!) ---
    sci_pool = [s for s in out if (s.meta or {}).get("source_dataset") == "laion/Scientific-Summaries"]
    target_sci_neg = min(len(sci_pool) // 3, max(10, int(target_sci_global * 0.24)))
    if len(sci_pool) >= 8 and target_sci_neg > 0:
        qi_s = list(range(len(sci_pool)))
        di_s = list(range(len(sci_pool)))
        rng.shuffle(qi_s)
        rng.shuffle(di_s)
        used_sd: set[str] = set()
        stop_sc = {"study", "analysis", "using", "based", "model", "method", "effects", "effect", "results", "system", "between", "through", "approach", "performance"}
        cur_s = 0
        for qi in qi_s:
            if counts["sci_neg"] >= target_sci_neg:
                break
            sq = sci_pool[qi]
            q_terms = {w for w in re.findall(r"[a-z]{5,}", sq.query.lower()) if w not in stop_sc}
            if len(q_terms) < 2:
                continue
            q_did = str((sq.meta or {}).get("doc_id") or sq.sample_id)
            for _ in range(min(16, len(di_s))):
                sd = sci_pool[di_s[cur_s % len(di_s)]]
                cur_s += 1
                d_did = str((sd.meta or {}).get("doc_id") or sd.sample_id)
                if d_did == q_did or d_did in used_sd:
                    continue
                body_l = "\n".join(sd.lines).lower()
                if sum(1 for t in q_terms if t in body_l) / float(len(q_terms)) > 0.20:
                    continue
                ok_q, _ = quarantine.check_sample(full_text="\n".join(sd.lines), query=sq.query, doc_id=d_did, source_dataset="laion/Scientific-Summaries", domain="academic_rag")
                if not ok_q:
                    continue
                samp = make_l0_sample(
                    sample_id=f"scisum_xneg_{stable_hash_id(sq.sample_id, d_did)}",
                    domain="academic_rag",
                    source="document",
                    query=sq.query,
                    lines=list(sd.lines),
                    core_lines=set(),
                    doc_type="prose",
                    lang="en",
                    doc_id=d_did,
                    source_dataset="laion/Scientific-Summaries",
                    cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                    apply_landmarks=False,
                    has_line_labels=True,
                    extra_meta={"subkind": "crossdoc_neg"},
                )
                if samp is not None:
                    out.append(samp)
                    used_sd.add(d_did)
                    counts["sci_neg"] += 1
                    break

    print(f"[Source 5 mytown+SciSummaries] built={len(out)} detail={dict(counts)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Source 6: google-research-datasets/rag_conflicts + ibm-research/Wikipedia_contradict_benchmark
# ---------------------------------------------------------------------------


def build_2026_real_conflicts(
    quarantine: QuarantineRegistry,
    *,
    max_rag_conflicts: int = 458,
    max_wiki_contradict: int = 253,
    cache_dir: Path = Path("/root/fovea/data/v2_2026/cache"),
    seed: int = 42,
) -> list[FoveaSample]:
    rng = random.Random(seed)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: list[FoveaSample] = []
    counts = Counter()

    # 6A: google-research-datasets/rag_conflicts (CONFLICTS, Apache-2.0)
    #     Format-matched to `web_multi` controls: plain passage headers (NO `## ` marker giveaway) +
    #     randomized [3.5K, 42K] length budget + randomized wrap width matching `ragbench`!
    rc_path = cache_dir / "rag_conflicts.jsonl"
    if not rc_path.is_file():
        url = "https://raw.githubusercontent.com/google-research-datasets/rag_conflicts/main/conflicts.jsonl"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            rc_path.write_bytes(resp.read())

    with rc_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if counts["rc_tot"] >= max_rag_conflicts:
                break
            if not line.strip():
                continue
            obj = json.loads(line)
            q = str(obj.get("question") or "").strip()
            ctype = str(obj.get("conflict_type") or "").strip()
            srs = obj.get("search_results") or []
            if not q or not srs:
                continue
            is_cf = 0 if ctype.lower() == "no conflict" else 1

            # Randomized target char budget overlapping `web_multi` controls (`[2.0K, 14K]`)
            char_budget = rng.randint(2000, 14000)
            per_sr_budget = max(600, char_budget // max(min(len(srs), 8), 2))
            doc_lines: list[str] = []
            core: set[int] = set()
            tot_c = 0
            for si, sr in enumerate(srs[:8]):
                body = str(sr.get("response_str") or sr.get("short_text") or "").strip()
                if not body:
                    continue
                if doc_lines:
                    doc_lines.append("")
                snips = [str(sr.get("short_text") or "").strip(), str(sr.get("snippet") or "").strip()]
                snip_keys = [re.sub(r"\s+", " ", s)[:80].lower() for s in snips if len(s.strip()) >= 25]
                body_lines = [ln.strip() for ln in normalize_lines(body) if ln.strip()]
                # Center per-source window around matching snippet line if body exceeds per_sr_budget
                hit_idxs = [bi for bi, bl in enumerate(body_lines) if any(sk in bl.lower() for sk in snip_keys)]
                if hit_idxs and sum(len(x) + 1 for x in body_lines) > per_sr_budget:
                    lo = max(0, hit_idxs[0] - 4)
                    sub_b: list[str] = []
                    sc = 0
                    for bl in body_lines[lo:]:
                        sub_b.append(bl)
                        sc += len(bl) + 1
                        if sc >= per_sr_budget and len(sub_b) >= 4:
                            break
                    body_lines = sub_b
                sr_c = 0
                for bl in body_lines:
                    if tot_c > char_budget or sr_c > per_sr_budget:
                        break
                    li = len(doc_lines)
                    doc_lines.append(bl[:950])
                    tot_c += len(bl) + 1
                    sr_c += len(bl) + 1
                    bl_l = bl.lower()
                    if any(sk in bl_l for sk in snip_keys):
                        core.add(li)
                if tot_c > char_budget:
                    break

            if len(doc_lines) < 16:
                continue
            wrap_w = rng.choice((80, 85, 90, 95))
            w_lines, w_core = wrap_lines_and_remap(doc_lines, core, hard_wrap_width=wrap_w, max_line_chars=950)
            has_ll = bool(w_core) and (len(w_core) <= int(0.45 * len(w_lines)))
            doc_id = f"ragcf_{idx:04d}"
            ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=q, doc_id=doc_id, source_dataset="google-research-datasets/rag_conflicts", domain="web_multi")
            if not ok_q:
                continue
            samp = make_l0_sample(
                sample_id=f"ragcf_{idx:04d}",
                domain="web_multi",
                source="document",
                query=q,
                lines=w_lines,
                core_lines=w_core if has_ll else set(),
                doc_type="prose",
                lang="en",
                doc_id=doc_id,
                source_dataset="google-research-datasets/rag_conflicts",
                cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": is_cf},
                apply_landmarks=has_ll,
                has_line_labels=has_ll,
                extra_meta={"conflict_type": ctype},
            )
            if samp is not None:
                out.append(samp)
                counts["rc_tot"] += 1
                counts["rc_cf" if is_cf else "rc_nocf"] += 1

    # 6B: ibm-research/Wikipedia_contradict_benchmark (MIT, 253 human-annotated real contradictions)
    #     Format-matched to `wiki_doc` (`ragbench/hotpotqa`) controls: NO `(Excerpt 1/2)` or `## ` markers!
    #     Interleaves the 2 genuine contradicting Wikipedia passages among 3–6 real unrelated Wikipedia
    #     paragraphs from cached `ragbench/hotpotqa` so length & formatting match `wiki_doc` controls cleanly.
    wiki_bg_pool: list[str] = []
    try:
        vspan_pq = Path(hf_hub_download("KRLabsOrg/verbatim-spans", "canonical/train-00000-of-00001.parquet", repo_type="dataset"))
        for row in _iter_parquet_rows(vspan_pq, columns=["source_dataset", "paper_id", "chunk"], batch_size=2048):
            if str(row.get("source_dataset") or "").lower() == "ragbench" and "/hotpotqa/" in str(row.get("paper_id") or ""):
                ch = str(row.get("chunk") or "").strip()
                if 260 <= len(ch) <= 1400:
                    wiki_bg_pool.append(ch)
                    if len(wiki_bg_pool) >= 1200:
                        break
    except Exception:
        wiki_bg_pool = []
    rng.shuffle(wiki_bg_pool)

    p_wc = Path(hf_hub_download("ibm-research/Wikipedia_contradict_benchmark", "WikiContradict_dataset_v1_rag_qa.csv", repo_type="dataset"))
    bg_cur = 0
    wc_title_counts: Counter[str] = Counter()
    with p_wc.open("r", encoding="utf-8") as fh:
        for idx, row in enumerate(csv.DictReader(fh)):
            if counts["wc_cf"] >= max_wiki_contradict:
                break
            q = str(row.get("question") or "").strip()
            c1 = str(row.get("context1") or "").strip()
            c2 = str(row.get("context2") or "").strip()
            title = str(row.get("WikipediaArticleTitle") or f"Article {idx}").strip()
            if not q or not c1 or not c2:
                continue
            # Cap at 2 questions per Wikipedia article so repeated entity names don't inflate 5-fold CV!
            if wc_title_counts[title.lower()] >= 2:
                continue
            q_nouns = {w for w in re.findall(r"[a-z]{5,}", q.lower()) if w not in ("which", "where", "there", "their", "about", "first", "after", "before", "under", "between")}
            passages = [c1, c2]
            n_bg = rng.randint(3, 6)
            if wiki_bg_pool:
                added = 0
                tries = 0
                while added < n_bg and tries < 40:
                    cand = wiki_bg_pool[bg_cur % len(wiki_bg_pool)]
                    bg_cur += 1
                    tries += 1
                    cl = cand.lower()
                    if title.lower() in cl or (q_nouns and any(w in cl for w in q_nouns)):
                        continue
                    passages.append(cand)
                    added += 1
            rng.shuffle(passages)
            raw_txt = "\n\n".join(passages)
            wrap_w = rng.choice((80, 85, 90, 95))
            w_lines, _ = wrap_lines_and_remap(normalize_lines(raw_txt), set(), hard_wrap_width=wrap_w, max_line_chars=950)
            if len(w_lines) < 16:
                continue
            doc_id = f"wikicon_{stable_hash_id(title)}"
            ok_q, _ = quarantine.check_sample(full_text="\n".join(w_lines), query=q, doc_id=doc_id, source_dataset="ibm-research/Wikipedia_contradict_benchmark", domain="wiki_doc")
            if not ok_q:
                continue
            samp = make_l0_sample(
                sample_id=f"wikicon_{idx:04d}",
                domain="wiki_doc",
                source="document",
                query=q,
                lines=w_lines,
                core_lines=set(),
                doc_type="prose",
                lang="en",
                doc_id=doc_id,
                source_dataset="ibm-research/Wikipedia_contradict_benchmark",
                cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 1},
                apply_landmarks=False,
                has_line_labels=False,
                extra_meta={"contradict_type": str(row.get("contradictType") or "")},
            )
            if samp is not None:
                out.append(samp)
                wc_title_counts[title.lower()] += 1
                counts["wc_cf"] += 1

    print(f"[Source 6 rag_conflicts+WikiContradict] built={len(out)} detail={dict(counts)}", flush=True)
    return out


__all__ = [
    "augment_longcite_crossdoc_negatives",
    "build_2026_longcite",
    "build_2026_meetings_and_science",
    "build_2026_multidoc_2025",
    "build_2026_open_swe_traces",
    "build_2026_real_conflicts",
    "build_2026_verbatim_spans",
    "sanitize_embedded_newlines",
]
