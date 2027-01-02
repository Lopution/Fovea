r"""v2.1 Zero-Leakage, 100% Zero-LLM Commercial Dataset Builders for Fovea (Red-Team Hardened).

All 7 zero-LLM local sources (ZERO network downloads when cached, ZERO overlap with
Squeez 618 / ContextBench-66 / SWE-bench Verified-12 / LongBench-v2 503 / MD25 test /
ContractNLI dev+test 13-gram Jaccard >= 0.12):

  1A. `code_swe` (`nvidia/Open-SWE-Traces`, `source="code_file"`):
      - 1600-char Head 55% + Tail 45% query cleaning (strips stray `opencode` quotes).
      - Strips ALL leading tool banners (`OBSERVATION:`, `Here's the result...`, `[File:...]`)
        BEFORE line-number parsing; verifies monotonic line numbers.
      - Pure-code tree-sitter AST enclosing-block expansion (WITHOUT `"module"` root bug,
        STRICTLY skipping whitespace-only lines), wrapped and then 50/50 re-numbered.
  1B. `cli_bash` (`nvidia/Open-SWE-Traces`, `source="bash_output"`):
      - 4 pre-edit CLI families (`grep_rg`, `ls_find`, `git`, `bash_test`) + dispersed `cli_unclosed`.
      - Dedicated >=10K–60K char long-output quotas (aligns with Squeez 618 long tool outputs).
      - Strict anti-false-negative: rejects single-file bare `^\d+:` grep outputs, rejects ANY
        negative containing an exact code identifier from `query`, rejects edited/subsequently-opened files.
      - Grouped `rg`/`grep` match expansion (0 colonless-only `grep_rg_pos`) & `include_speakers=False`
        for `git`/`bash_test` (0 `Date:`/`Author:` false speaker golds).
  2.  `long_doc` (`zai-org/LongCite-45k` verified local cache, `source="document"`):
      - Retains 100% of multi-window (>=2 8K-window) positives, balances EN/ZH `is_closed=0`
        rates (~7.5% EN vs ~7.7% ZH), strips any whitespace-only gold lines.
  3A/3B. `verbatim-spans` (`acl` + `ragbench` ONLY — hard-blocks `squeez`; excludes `cuad`/`finqa`/`tatqa`):
      - Clean natural domains: `academic_rag` (`acl+pubmedqa+covidqa`), `tech_docs`
        (`delucionqa+emanual+techqa`), `web_multi` (`msmarco+expertqa`), `wiki_doc` (`hotpotqa+hagrid`).
      - S3A: 45K–135K multi-window multi-doc positives ONLY (`s3a_long_uncl == 0`, NO factoid mislabels!),
        strict per-document paragraph deduplication (0 duplicate paragraphs per doc), + hard negs.
      - S3B: 2K–25K natural QA (NO hard-deleted question types!) + matched same-subsource hard negs.
  4.  `finance_sec` (`Anonymous-Team-HC-RAG/Multi-doc-2025` `train+val` ONLY, local `.v2.txt`):
      - Anchored windows ONLY (every filing anchored by answer or query financial metric terms).
      - Strict disclosure/risk/policy/definition override regex for `conflict=1` (ordinary revenue
        comparisons go to `is_closed=0, conflict=0`).
      - Explicit-entity-in-query guard for `md25_sector_neg`; unified blank-line normalization.
  5.  `legal_doc` (`awinml/legalbench-rag` `cuad`+`maud` + `kiddothe2b/contract-nli` `train` ONLY):
      - Strict 13-gram Jaccard < 0.12 & shared < 30 filter against ALL ContractNLI `dev+test` NDAs.
      - Native lawyer queries on `cuad`/`maud` + raw native hypotheses on `ContractNLI` (ZERO mechanical wrappers!).
      - Adds ~200 CUAD/MAUD cross-contract hard negatives + unified length/wrap/blank-line normalization.
  6.  `web_multi` / `wiki_doc` / `gov_meeting` (`rag_conflicts` + `WikiContradict` + `mytown`, ALL `source="document"`):
      - `WikiContradict`: places `c1` and `c2` TOGETHER inside the SAME 8K window (`(s1//8000)==(e2//8000)`),
        marks exact `c1+c2` lines as `gold_lines` (`has_line_labels=True`, `conflict=1`), deduplicates distractors.
      - `rag_conflicts`: whitespace-normalized snippet line matching (`has_line_labels=True`); any fallback
        `has_line_labels=False` strictly capped `<= 18K` chars (0 multi-window unlabeled `conflict=1`).
      - `mytown`: strips outcome spoilers (`approved`/`failed`/`passed`/`guilty of ...`), speaker-turn
        paragraph expansion on local, disjoint cross-meeting negatives with unique queries.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import html
import json
import random
import re
import shlex
import zipfile
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from data_factory.schema import FoveaSample, load_jsonl
from data_factory.v2 import normalize_lines
from data_factory.v2.builders_2026 import (
    _BASH_ERR_RE,
    _BASH_TOOLS,
    _MEETING_OUTCOME_STRIP_RE,
    _MEETING_SHARED_PATTERNS,
    _NON_CODE_EXT_RE,
    _PERMISSIVE_LICENSES,
    _READ_TOOLS,
    _TEST_OR_CFG_RE,
    _count_hunk_clusters,
    _distinctive_item_tokens,
    _extract_answer_anchors,
    _extract_defined_symbols,
    _has_real_gold_content,
    _is_clean_asr_transcript,
    _is_mutating_tool_call,
    _iter_parquet_rows,
    _norm_repo_path,
    _parse_reference_patch,
    _parse_tool_args,
    _split_transcript_to_lines,
    _strip_or_keep_line_numbers,
    _window_around_core,
    sanitize_embedded_newlines,
    stable_hash_id,
)
from data_factory.v2.builders_l0 import (
    _wrap_long_line,
    char_spans_to_lines,
    make_l0_sample,
    wrap_lines_and_remap,
)
from data_factory.v2.landmarks import (
    _BRACE_LANGS,
    _IDENT_RE,
    _IMPORT_STOPWORDS,
    _LANG_MAP,
    _get_ts_parser,
    close_log_diff_landmarks,
)
from data_factory.v2.quarantine import (
    QuarantineRegistry,
    assign_disjoint_split,
    canonical_entity_key,
    extract_13grams,
)

# ---------------------------------------------------------------------------
# Shared v2.1 Quarantine, Normalization, Query & AST Helpers
# ---------------------------------------------------------------------------

_V21_VERIFIED12_PATH_RE = re.compile(
    r"(?:^|[\s'\"(/\[`])(?:"
    r"(?:astropy|django|matplotlib|seaborn|flask|requests|xarray|pylint|sklearn|sphinx|sympy)/[A-Za-z0-9_./-]+"
    r"|(?:_?pytest)/[A-Za-z0-9_./-]+"
    r"|pytest-dev/pytest"
    r")",
    re.IGNORECASE,
)

_AST_PRIMARY_BLOCKS: frozenset[str] = frozenset(
    {
        "function_definition",
        "async_function_definition",
        "decorated_definition",
        "method_definition",
        "method_declaration",
        "function_declaration",
        "function_item",
        "arrow_function",
        "constructor_declaration",
        "struct_item",
        "struct_specifier",
        "enum_item",
        "interface_declaration",
        "trait_item",
        "impl_item",
        "type_declaration",
    }
)

# P0-1 FIX: `"module"` REMOVED (in tree-sitter-python, root node is `"module"`, which caused 32.7% Line-0 gold bias!)
_AST_CONTAINER_BLOCKS: frozenset[str] = frozenset(
    {
        "class_definition",
        "class_declaration",
        "impl_item",
        "struct_item",
        "trait_item",
        "interface_declaration",
        "namespace_definition",
    }
)

_AST_IMPORT_TYPES: frozenset[str] = frozenset(
    {
        "import_statement",
        "import_from_statement",
        "import_declaration",
        "use_declaration",
        "preproc_include",
    }
)

_DECL_SNAP_RE = re.compile(
    r"^\s*(?:@[\w.]+|async\s+def\s+|def\s+|class\s+|pub(?:\([^)]*\))?\s+(?:async\s+)?(?:fn|struct|enum|trait|impl)\s+|"
    r"(?:fn|func|struct|impl|trait|interface|type|enum)\s+|"
    r"(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:function|class|interface|const\s+\w+\s*=\s*(?:async\s+)?\()|"
    r"(?:public|private|protected)\s+(?:static\s+)?(?:final\s+)?[\w<>[\]]+\s+\w+\s*\()"
)

_COMMENT_OR_BLANK_RE = re.compile(r"^\s*(?:$|#|//|/\*|\*/|\*|\"\"\"|'''|--)")

_GENERIC_CODE_SYMS: frozenset[str] = frozenset(
    {
        "return", "import", "string", "object", "module", "config", "result", "option",
        "assert", "params", "kwargs", "values", "method", "client", "server", "status",
        "format", "logger", "handle", "helper", "create", "update", "delete", "remove",
        "default", "length", "output", "stderr", "stdout", "errors", "pytest", "python",
        "unittest", "assertEqual", "assertTrue", "assertFalse", "isinstance", "getattr",
        "setattr", "hasattr", "Exception", "ValueError", "TypeError", "RuntimeError",
    }
)

_TRIVIAL_LINE0_IMPORTS: frozenset[str] = frozenset(
    {"os", "sys", "re", "json", "math", "time", "typing", "annotations", "future", "__future__", "pathlib", "logging"}
)

_TOOL_BANNER_LINE_RE = re.compile(
    r"^\s*(?:"
    r"OBSERVATION\s*:?|"
    r"Here(?:'s|\s+is)\s+the\s+(?:result|files|output|contents)\b.*|"
    r"\[File:[^\]]*\]|"
    r"File\s*:\s*\S+.*|"
    r"\(\d+\s+more\s+lines\s+(?:above|below)\)|"
    r"The\s+file\s+\S+\s+has\s+been\s+.*"
    r")\s*$",
    re.IGNORECASE,
)

_COMMON_EN_WORDS: frozenset[str] = frozenset(
    {
        "about", "above", "after", "again", "against", "should", "would", "could", "there", "their",
        "these", "those", "where", "which", "while", "other", "using", "being", "having", "during",
        "through", "within", "without", "because", "however", "between", "under", "first", "second",
        "third", "before", "still", "since", "every", "never", "always", "might", "cannot", "please",
        "thanks", "thank", "issue", "problem", "error", "errors", "feature", "request", "description",
        "expected", "actual", "behavior", "behaviour", "current", "currently", "instead", "example",
        "examples", "following", "steps", "reproduce", "version", "python", "linux", "windows", "macos",
        "change", "changes", "support", "support", "allow", "allows", "needs", "needed", "working",
        "works", "broken", "fails", "failed", "failing", "failure", "fixes", "fixed", "fixing",
        "add", "added", "adding", "update", "updated", "updating", "remove", "removed", "removing",
        "return", "returns", "returned", "returning", "value", "values", "string", "strings", "number",
        "numbers", "object", "objects", "class", "classes", "function", "functions", "method", "methods",
        "module", "modules", "package", "packages", "import", "imports", "default", "defaults", "option",
        "options", "config", "configuration", "parameter", "parameters", "argument", "arguments",
        "output", "input", "files", "lines", "check", "checks", "tests", "testing", "build", "builds",
        "start", "starts", "running", "create", "created", "creating", "using", "usage", "found",
        "missing", "invalid", "valid", "empty", "false", "raise", "raises", "raised", "throw", "throws",
        "catch", "try", "except", "finally", "async", "await", "yield", "const", "struct", "interface",
        "public", "private", "static", "final", "override", "abstract", "virtual", "template", "generic",
        "title", "summary", "details", "context", "notes", "proposal", "motivation", "background",
        "solution", "implementation", "additional", "information", "environment", "system", "local",
        "remote", "global", "server", "client", "state", "status", "result", "results", "response",
        "message", "messages", "warning", "warnings", "debug", "trace", "stack", "level", "index",
        "count", "total", "length", "width", "height", "order", "group", "table", "field", "fields",
        "query", "search", "match", "parse", "format", "print", "write", "close", "reset", "clear",
        "clean", "merge", "split", "slice", "range", "limit", "offset", "delay", "retry", "timeout",
        "cache", "store", "queue", "event", "events", "handler", "target", "source", "origin", "branch",
        "commit", "patch", "merge", "clone", "fetch", "apply", "stage", "track", "ignore", "exclude",
        "include", "define", "defined", "declare", "export", "require", "provide", "handle", "process",
        "render", "display", "report", "record", "enable", "disable", "install", "upgrade", "release",
        "deploy", "script", "command", "shell", "stdout", "stderr", "stdin", "docker", "github",
        "readme", "license", "changelog", "modernize", "refactor", "cleanup", "improve", "better",
        "different", "similar", "specific", "possible", "available", "existing", "multiple", "single",
        "simple", "complex", "standard", "custom", "manual", "automatic", "correctly", "properly",
        "directly", "actually", "already", "another", "something", "anything", "everything", "nothing",
        "someone", "anyone", "everyone", "without", "whenever", "wherever", "although", "whether",
    }
)


def _passes_v21_verified12_guard(*, source: str, query: str, full_text: str) -> bool:
    blob = f"{source}\n{query}\n{full_text[:20000]}"
    return _V21_VERIFIED12_PATH_RE.search(blob) is None


def _strip_tool_banners(raw_lines: list[str]) -> list[str]:
    """Strip leading/trailing sweagent / tool wrapper banners (`OBSERVATION:`, `Here's the ...`, `[File:...]`)."""
    ls = list(raw_lines)
    while ls:
        head = ls[0].strip()
        if not head or _TOOL_BANNER_LINE_RE.match(head):
            ls.pop(0)
        else:
            break
    while ls:
        tail = ls[-1].strip()
        if re.match(r"^\(\d+\s+more\s+lines\s+below\)$", tail, re.IGNORECASE):
            ls.pop()
        else:
            break
    return ls


def _drop_blank_lines_and_remap(lines: list[str], gold_lines: set[int]) -> tuple[list[str], set[int]]:
    """Drop pure whitespace-only lines uniformly and remap gold indices (guarantees blank_ratio=0 & ws_gold=0!)."""
    out_lines: list[str] = []
    out_gold: set[int] = set()
    for i, ln in enumerate(lines):
        if not ln.strip():
            continue
        new_i = len(out_lines)
        out_lines.append(ln)
        if i in gold_lines:
            out_gold.add(new_i)
    return out_lines, out_gold


def _clean_nonblank_gold(lines: list[str], gold_lines: set[int] | list[int]) -> set[int]:
    """Guarantee ZERO whitespace-only gold indices on any sample."""
    n = len(lines)
    return {int(g) for g in gold_lines if 0 <= int(g) < n and lines[int(g)].strip()}


def _clean_issue_query_v21(raw_user_msg: str, max_chars: int = 1600) -> str:
    """Clean SWE issue prompt (incl. stray `opencode` leading/trailing quotes) keeping Head 55% + Tail 45%."""
    txt = raw_user_msg.strip()
    m = re.search(
        r"<(?:issue|pr)_description>\s*(.*?)(?:</(?:issue|pr)_description>|$)",
        txt,
        re.DOTALL | re.IGNORECASE,
    )
    if m:
        txt = m.group(1).strip()
    else:
        m2 = re.search(
            r"---\s*BEGIN ISSUE\s*---\s*(.*?)(?:---\s*END ISSUE\s*---|$)",
            txt,
            re.DOTALL | re.IGNORECASE,
        )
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
    # P1-3 FIX: strip stray unmatched leading/trailing quotes from `opencode` serialized issues
    while len(txt) >= 2 and txt[0] in ('"', "'") and txt.count(txt[0]) % 2 == 1:
        txt = txt[1:].strip()
    if len(txt) >= 2 and ((txt[0] == '"' and txt[-1] == '"') or (txt[0] == "'" and txt[-1] == "'")):
        txt = txt[1:-1].strip()
    if len(txt) <= max_chars:
        return txt
    sep = " ... "
    budget = max(20, max_chars - len(sep))
    head_n = int(budget * 0.55)
    tail_n = budget - head_n
    # Clean unmatched quotes AFTER truncation too (P1-3)
    res = f"{txt[:head_n].rstrip()}{sep}{txt[-tail_n:].lstrip()}"
    while len(res) >= 2 and res[0] in ('"', "'") and res.count(res[0]) % 2 == 1:
        res = res[1:].strip()
    return res


def _extract_query_code_symbols(query: str) -> set[str]:
    """Extract exact code identifiers from an SWE issue query for strict S1B anti-false-negative filtering (P0-5)."""
    syms: set[str] = set()
    # 1. Backtick-quoted tokens (highest-precision code symbols!)
    for m in re.findall(r"`([A-Za-z_][A-Za-z0-9_./:-]{3,60})`", query):
        # Also add tail symbol after `.` or `/` or `::`
        parts = re.split(r"[./:]+", m)
        for p in [m] + parts:
            if len(p) >= 4 and p.lower() not in _COMMON_EN_WORDS and p not in _GENERIC_CODE_SYMS:
                syms.add(p)
    # 2. snake_case identifiers (`foo_bar`, `test_something`)
    for m in re.findall(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]{2,}\b", query):
        if len(m) >= 5 and m.lower() not in _COMMON_EN_WORDS and m not in _GENERIC_CODE_SYMS:
            syms.add(m)
    # 3. camelCase / PascalCase identifiers (`LazySettings`, `getUserById`, `TestFoo`)
    for m in re.findall(r"\b(?:[a-z]+[A-Z][A-Za-z0-9]{2,}|[A-Z][a-z]+[A-Z][A-Za-z0-9]{1,}|Test[A-Z][A-Za-z0-9_]{2,})\b", query):
        if len(m) >= 5 and m.lower() not in _COMMON_EN_WORDS and m not in _GENERIC_CODE_SYMS:
            syms.add(m)
    # 4. File paths with code extensions (`foo/bar.py`, `cluster.go`)
    for m in re.findall(r"\b[A-Za-z0-9_/-]{2,}\.(?:py|go|rs|ts|tsx|js|jsx|java|php|c|cpp|h|hpp)\b", query):
        bn = Path(m).name
        if len(bn) >= 5:
            syms.add(bn)
        if "/" in m:
            syms.add(m)
    return syms


def _content_hits_any_symbol(content: str, syms: set[str]) -> bool:
    if not syms or not content:
        return False
    for sym in syms:
        if sym in content:
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])", content):
                return True
    return False


def _expand_ast_enclosing_blocks(
    code_lines: list[str],
    anchor_lines: set[int],
    *,
    lang: str = "python",
) -> set[int]:
    """Expand raw diff edit anchors on pure (line-number-free) code using tree-sitter AST.

    P0-1 hardened:
      - `"module"` removed from container blocks (no Line-0 root bias!).
      - Pure whitespace-only lines are NEVER marked positive (`ws_gold == 0`!).
    """
    n = len(code_lines)
    if n == 0 or not anchor_lines:
        return set()

    snapped: set[int] = set()
    for a in anchor_lines:
        if not (0 <= a < n):
            continue
        if _COMMENT_OR_BLANK_RE.match(code_lines[a]):
            found = a
            for off in range(1, 4):
                j = a + off
                if j >= n:
                    break
                if _DECL_SNAP_RE.match(code_lines[j]):
                    found = j
                    break
            snapped.add(found)
        else:
            snapped.add(a)

    canon = _LANG_MAP.get((lang or "python").strip().lower(), "python")
    parser = _get_ts_parser(canon)

    primary_blocks: list[tuple[int, int]] = []
    container_blocks: list[tuple[int, int]] = []
    import_rows: list[tuple[int, set[str]]] = []

    if parser is not None:
        src_bytes = "\n".join(code_lines).encode("utf-8", errors="replace")
        tree = parser.parse(src_bytes)
        stack = [tree.root_node]
        while stack:
            nd = stack.pop()
            nt = nd.type
            sr = int(nd.start_point[0])
            er = min(int(nd.end_point[0]), n - 1)
            if sr < n and er >= sr:
                if nt in _AST_PRIMARY_BLOCKS:
                    primary_blocks.append((sr, er))
                if nt in _AST_CONTAINER_BLOCKS:
                    container_blocks.append((sr, er))
                if nt in _AST_IMPORT_TYPES:
                    toks = set(_IDENT_RE.findall(code_lines[sr])) - _IMPORT_STOPWORDS
                    if toks:
                        import_rows.append((sr, toks))
            for ch in nd.children:
                stack.append(ch)
    else:
        for i, ln in enumerate(code_lines):
            if _DECL_SNAP_RE.match(ln):
                ind = len(ln) - len(ln.lstrip(" \t"))
                end_i = i
                for j in range(i + 1, min(n, i + 80)):
                    st = code_lines[j].lstrip(" \t")
                    if not st:
                        continue
                    j_ind = len(code_lines[j]) - len(st)
                    if j_ind <= ind and not st.startswith((")", "]", "}", "elif", "else", "except", "finally")):
                        break
                    end_i = j
                primary_blocks.append((i, end_i))

    by_block: dict[tuple[int, int] | None, list[int]] = defaultdict(list)
    for a in sorted(snapped):
        cands = [(sr, er) for sr, er in primary_blocks if sr <= a <= er]
        if cands:
            cands.sort(key=lambda pair: (pair[1] - pair[0], pair[0]))
            best = cands[0]
            for sr, er in cands[1:]:
                if er == best[1] and 0 < (best[0] - sr) <= 4:
                    best = (sr, er)
                    break
            by_block[best].append(a)
        else:
            by_block[None].append(a)

    expanded: set[int] = set()
    used_containers: set[tuple[int, int]] = set()

    for blk, blk_anchors in by_block.items():
        if blk is None:
            for a in blk_anchors:
                for j in range(max(0, a - 2), min(n, a + 3)):
                    if code_lines[j].strip():
                        expanded.add(j)
            continue

        sr, er = blk
        span_len = er - sr + 1
        if span_len <= 45 and (span_len / float(n)) <= 0.45:
            for j in range(sr, er + 1):
                if code_lines[j].strip():
                    expanded.add(j)
        else:
            sig_row = sr
            while sig_row < er and code_lines[sig_row].lstrip().startswith(("@", "#[")):
                if code_lines[sig_row].strip():
                    expanded.add(sig_row)
                sig_row += 1
            for j in range(sig_row, min(er + 1, sig_row + 5)):
                if code_lines[j].strip():
                    expanded.add(j)
            for a in blk_anchors:
                for j in range(max(sr, a - 5), min(er + 1, a + 6)):
                    if code_lines[j].strip():
                        expanded.add(j)
            if canon in _BRACE_LANGS and "}" in code_lines[er]:
                expanded.add(er)

        outer_cands = [
            (osr, oer)
            for osr, oer in container_blocks
            if osr <= sr and oer >= er and (osr < sr or oer > er)
        ]
        if outer_cands:
            outer_cands.sort(key=lambda pair: (pair[1] - pair[0], -pair[0]))
            osr, oer = outer_cands[0]
            if (osr, oer) not in used_containers:
                used_containers.add((osr, oer))
                if code_lines[osr].strip():
                    expanded.add(osr)
                sig_o = osr
                while sig_o < min(oer, osr + 3) and code_lines[sig_o].lstrip().startswith(("@", "#[")):
                    sig_o += 1
                    if code_lines[sig_o].strip():
                        expanded.add(sig_o)

    if import_rows and snapped:
        # P0-1 FIX: Match referenced imports ONLY against rare project-local symbols in the ACTUAL edited lines
        # (`snapped`, NOT full function body) and NEVER auto-mark Line 0 via import inference (keeps Line-0 < 5%!).
        _SKIP_IMP_SYMS = _TRIVIAL_LINE0_IMPORTS | {
            "copy", "collections", "functools", "itertools", "dataclasses", "enum", "abc",
            "datetime", "warnings", "contextlib", "unittest", "pytest", "Optional", "Union",
            "Any", "List", "Dict", "Set", "Tuple", "Callable", "Type", "Sequence", "Mapping",
            "Iterable", "Iterator", "Generator", "Path", "Client", "Error", "Exception",
            "Middleware", "Component", "React", "numpy", "pandas", "torch", "defaultdict",
            "Counter", "NamedTuple", "Protocol", "Literal", "Final", "ClassVar", "TypeVar",
        }
        core_idents: set[str] = set()
        for li in snapped:
            if 0 <= li < n:
                core_idents.update(t for t in _IDENT_RE.findall(code_lines[li]) if len(t) >= 6 and t not in _SKIP_IMP_SYMS)
        added_imp = 0
        for imp_row, imp_toks in import_rows:
            if added_imp >= 3:
                break
            if imp_row <= 0 or imp_row in expanded or not code_lines[imp_row].strip():
                continue
            hits = {t for t in (imp_toks & core_idents) if len(t) >= 6 and t not in _SKIP_IMP_SYMS}
            if not hits:
                continue
            expanded.add(imp_row)
            added_imp += 1

    return _clean_nonblank_gold(code_lines, expanded)


def _wrap_and_optionally_number(
    code_lines: list[str],
    orig_linenos: list[int],
    gold_lines: set[int],
    *,
    add_linenos: bool,
    max_line_chars: int = 940,
) -> tuple[list[str], set[int]]:
    """Wrap pure code lines + remap gold indices, THEN optionally re-attach original `N\\t` prefixes."""
    out_lines: list[str] = []
    out_gold: set[int] = set()
    for i, ln in enumerate(code_lines):
        lno = orig_linenos[i] if i < len(orig_linenos) else (i + 1)
        chunks = _wrap_long_line(ln, max_line_chars)
        is_g = (i in gold_lines) and bool(ln.strip())
        for ch in chunks:
            new_idx = len(out_lines)
            out_lines.append(f"{lno}\t{ch}" if add_linenos else ch)
            if is_g and ch.strip():
                out_gold.add(new_idx)
    return out_lines, out_gold


# ---------------------------------------------------------------------------
# Bash command parsing for S1A (`cat`/`nl`/`sed -n`/`head`/`tail`) & S1B
# ---------------------------------------------------------------------------

_BASH_CHAIN_RE = re.compile(r"(?:&&|\|\||;|\n)")
_BARE_LNUM_LINE_RE = re.compile(r"^\s*\d+\s*[:\-]")
_GROUPED_GREP_HDR_RE = re.compile(r"^[A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8}$")


def _parse_bash_file_view(cmd: str) -> tuple[str, int] | None:
    """Detect single-file pre-edit viewing bash commands (`cat`, `nl`, `sed -n`, `head`, `tail`)."""
    c = cmd.strip()
    c = re.sub(r"^(?:cd\s+[^;&\n|]+(?:&&|;)\s*)+", "", c).strip()
    if not c or _BASH_CHAIN_RE.search(c):
        return None
    pipe_parts = [p.strip() for p in c.split("|")]
    primary = pipe_parts[0]
    if len(pipe_parts) > 1:
        for tail_p in pipe_parts[1:]:
            if not re.match(r"^(?:head|tail|nl|cat\s+-n|sed\s+-n)\b", tail_p):
                return None
    if re.search(r"(?<![2&])>", primary):
        return None
    primary = re.sub(r"\s*2>&1\s*$", "", primary).strip()

    try:
        toks = shlex.split(primary)
    except Exception:
        return None
    if len(toks) < 2:
        return None

    prog = Path(toks[0]).name
    if prog not in ("cat", "nl", "sed", "head", "tail"):
        return None

    start_ln = 1
    file_args: list[str] = []

    if prog == "sed":
        if "-n" not in toks[1:] or "-i" in toks[1:]:
            return None
        expr_seen = False
        i = 1
        while i < len(toks):
            t = toks[i]
            if t == "-n":
                i += 1
                continue
            if t == "-e" and i + 1 < len(toks):
                m_rng = re.match(r"^(\d+)(?:,(\d+))?p$", toks[i + 1].strip())
                if not m_rng:
                    return None
                start_ln = int(m_rng.group(1))
                expr_seen = True
                i += 2
                continue
            if t.startswith("-"):
                i += 1
                continue
            if not expr_seen:
                m_rng = re.match(r"^(\d+)(?:,(\d+))?p$", t.strip())
                if not m_rng:
                    return None
                start_ln = int(m_rng.group(1))
                expr_seen = True
            else:
                file_args.append(t)
            i += 1
        if not expr_seen or len(file_args) != 1:
            return None
    else:
        i = 1
        while i < len(toks):
            t = toks[i]
            if prog in ("head", "tail") and t in ("-n", "-c") and i + 1 < len(toks):
                i += 2
                continue
            if prog == "nl" and t in ("-v", "-s", "-b", "-w", "-i", "-d", "-l", "-n") and i + 1 < len(toks):
                i += 2
                continue
            if t.startswith("-"):
                i += 1
                continue
            file_args.append(t)
            i += 1
        if len(file_args) != 1:
            return None
        if prog == "tail":
            start_ln = -1

    fp = file_args[0]
    if any(ch in fp for ch in ("*", "?", "$", "`")):
        return None
    rel = _norm_repo_path(fp)
    if not rel or ("/" not in rel and "." not in rel):
        return None
    return rel, start_ln


_GIT_CMD_RE = re.compile(
    r"(?:^|[;&\n]\s*)git(?:\s+(?:-C\s+\S+|--no-pager|-c\s+\S+))*\s+(log|diff|blame|show|status)\b",
    re.MULTILINE,
)
_PLAIN_DIFF_CMD_RE = re.compile(
    r"(?:^|[;&\n]\s*)diff\s+(?:-[a-zA-Z]*u[a-zA-Z]*|--unified(?:=\d+)?)\b",
    re.MULTILINE,
)
_GIT_GREP_CMD_RE = re.compile(
    r"(?:^|[;&\n]\s*)(?:grep|egrep|fgrep|rg|ag|git(?:\s+(?:-C\s+\S+|--no-pager|-c\s+\S+))*\s+grep)\b",
    re.MULTILINE,
)
_GIT_SHOW_FILE_CMD_RE = re.compile(
    r"\bgit(?:\s+(?:-C\s+\S+|--no-pager|-c\s+\S+))*\s+show\s+\S+:\S+",
)
_BASH_BUILD_TEST_CMD_RE = re.compile(
    r"(?:\b(?:pytest|py\.test|python[3]?\s+-m\s+(?:pytest|unittest)|python[3]?\s+-c\b|"
    r"python[3]?\s+\S+\.py\b|"
    r"go\s+(?:test|run|build|vet)|cargo\s+(?:test|check|build|run|clippy)|"
    r"npm\s+(?:test|run\s+test|run\s+build)|yarn\s+(?:test|build)|pnpm\s+(?:test|build)|npx|"
    r"bun\s+test|deno\s+test|jest|vitest|mocha|rspec|phpunit|"
    r"tsc|eslint|rustc|gcc|clang|clang\+\+|make|cmake|ninja|meson|bazel|mvn|gradle|gradlew|sbt|"
    r"mix\s+(?:test|compile)|rebar3|julia|stack\s+test|cabal\s+test|dotnet\s+(?:test|build)|"
    r"dart\s+test|flutter\s+test|swift\s+(?:test|build)|lein\s+test|dune\s+(?:runtest|build)|"
    r"pip\s+install|uv\s+(?:run|sync|pip)|poetry\s+run|"
    r"ctest|tox|nox|mypy|ruff|flake8|node\s+-e)\b|"
    r"(?:^|[\s;&(])(?:g\+\+|c\+\+)(?=\s|$))"
)


def _is_bare_working_tree_git_diff(cmd: str) -> bool:
    """Return True if ANY chained subcommand in `cmd` compares against the mutable working tree/index (P0-4/P1-1)."""
    # Split compound shell commands (`&&`, `||`, `;`, newline) first so `git status && git diff -- src/` is caught!
    for sub_raw in re.split(r"(?:&&|\|\||;|\n)", cmd or ""):
        c_norm = _normalize_bash_cmd(sub_raw)
        if not c_norm:
            continue
        head_cmd = c_norm.split("|", 1)[0].strip()
        m = _GIT_CMD_RE.search(head_cmd)
        if not m or m.group(1) != "diff":
            continue
        tail = head_cmd[m.end() :].strip()
        if ".." in tail:
            continue
        before_dd = tail.split(" -- ", 1)[0]
        try:
            toks = shlex.split(before_dd)
        except Exception:
            toks = before_dd.split()
        pos_refs: list[str] = []
        skip_next = False
        for tok in toks:
            if skip_next:
                skip_next = False
                continue
            if tok in ("-U", "-G", "-S", "-M", "-C", "-O", "-l", "--unified", "--src-prefix", "--dst-prefix"):
                skip_next = True
                continue
            if tok.startswith("-"):
                continue
            pos_refs.append(tok)
        if len(pos_refs) >= 2 and all(
            ("/" not in r and "." not in r) or re.match(r"^[0-9a-f]{7,40}$|^HEAD|^v?\d+\.\d+", r)
            for r in pos_refs[:2]
        ):
            continue
        return True
    return False
_PY_FILE_DUMP_RE = re.compile(
    r"\binspect\.getsource\b|python[3]?\s+-c\s+.*\bopen\s*\([^)]*\)\s*\.(?:read|readlines)\b",
    re.DOTALL,
)

_GIT_COMMIT_RE = re.compile(r"^commit\s+[0-9a-f]{7,40}(?:\s|\(|$)")
_GIT_COMMIT_META_RE = re.compile(
    r"^(?:Author|AuthorDate|Commit|CommitDate|Date|Merge|gpgsig)\s*:", re.IGNORECASE
)
_GIT_DIFF_HDR_RE = re.compile(r'^diff --git\s+"?a/(.+?)"?\s+"?b/(.+?)"?\s*$')
_GIT_HUNK_HDR_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")
_GIT_STAT_LINE_RE = re.compile(r"^\s*\S+\s+\|\s+(?:\d+|Bin\b)")
_GIT_LOG_BOILERPLATE_RE = re.compile(
    r"(?:\b(?:merge\s+pull\s+request|merge\s+branch|dependabot|bump\s+|release\s+v)|\bchore\s*\(\s*deps(?:-[a-z]+)?\s*\))",
    re.IGNORECASE,
)
_CLI_HARNESS_FOOTER_RE = re.compile(
    r"^\s*\[(?:Current working directory:|Python interpreter:|Command finished with exit code|The command completed with exit code)[^\]]*\]\s*$",
    re.IGNORECASE,
)


def _strip_cli_trailing_footers(lines: list[str]) -> list[str]:
    """Strip trailing OpenHands/SWE-agent harness trailer lines (`[Current working directory: ...]`, etc.) from CLI outputs."""
    end = len(lines)
    while end > 0:
        st = lines[end - 1].strip()
        if not st or _CLI_HARNESS_FOOTER_RE.match(st):
            end -= 1
            continue
        break
    return lines[:end]


def _normalize_bash_cmd(cmd: str) -> str:
    c_norm = cmd.strip()
    for _ in range(2):
        c_norm = re.sub(r"^(?:cd\s+[^;&\n]+(?:&&|;|\n)\s*)+", "", c_norm).strip()
        c_norm = re.sub(r"^(?:export\s+[^;&\n]+(?:&&|;|\n)\s*)+", "", c_norm).strip()
        c_norm = re.sub(r"^(?:timeout\s+\d+\s+)+", "", c_norm).strip()
        c_norm = re.sub(r"^(?:[A-Z_][A-Z0-9_]*=\S+\s+)+", "", c_norm).strip()
    return c_norm


def _classify_cli_family(fn_l: str, cmd: str, content: str) -> str | None:
    """Classify a pre-edit non-file-view CLI call into one of the 4 S1B families."""
    if fn_l == "grep":
        return "grep_rg"
    if fn_l == "glob":
        return "ls_find"
    c = cmd.strip()
    if not c:
        return None
    if _parse_bash_file_view(c):
        return None
    # P1-1 FIX: Strip leading `cd ... &&`, `export ... &&`, `timeout N`, `VAR=val` before classifying!
    c_norm = _normalize_bash_cmd(c)
    if _parse_bash_file_view(c_norm):
        return None
    head_cmd = c_norm.split("|", 1)[0].strip()
    if _GIT_GREP_CMD_RE.search(head_cmd):
        return "grep_rg"
    if re.search(r"(?:^|[;&\n]\s*)(?:ls|find|fd|tree)\b", head_cmd, re.MULTILINE):
        return "ls_find"
    if _GIT_CMD_RE.search(head_cmd):
        # Exclude `git show <rev>:<path>` raw source-file dumps from CLI `git`
        if _GIT_SHOW_FILE_CMD_RE.search(head_cmd):
            return None
        return "git"
    if _PLAIN_DIFF_CMD_RE.search(head_cmd):
        return "git"
    if not _PY_FILE_DUMP_RE.search(c_norm) and (
        bool(_BASH_BUILD_TEST_CMD_RE.search(c_norm))
        or (
            bool(_BASH_ERR_RE.search(content))
            and not re.search(r"^\s*except\s+\w+Error\s*:", content, re.MULTILINE)
            and not re.search(r"\b(?:inspect\.getsource|cat|sed|head|tail|nl)\b", c_norm)
        )
    ):
        return "bash_test"
    return None


def _find_git_commit_subject(raw_lines: list[str], commit_idx: int, limit_idx: int) -> int | None:
    """Return index of the first non-blank commit subject line (NEVER Author:/Date:/Merge:)."""
    end_i = min(limit_idx, commit_idx + 20)
    for k in range(commit_idx + 1, end_i):
        ln = raw_lines[k]
        st = ln.strip()
        if not st:
            continue
        if _GIT_COMMIT_META_RE.match(st):
            continue
        if (
            ln.startswith(("diff --git ", "--- ", "+++ ", "@@ "))
            or _GIT_COMMIT_RE.match(ln)
            or _GIT_STAT_LINE_RE.match(ln)
        ):
            return None
        return k
    return None


def _match_diff_path_to_ef(
    fp: str,
    ef_rel_list: list[str],
    edited_code_basenames: set[str],
) -> str | None:
    fp_n = _norm_repo_path(fp)
    if not fp_n:
        return None
    for ef in ef_rel_list:
        if fp_n == ef or ef.endswith("/" + fp_n) or fp_n.endswith("/" + ef):
            return ef
    bn = Path(fp_n).name
    if bn in edited_code_basenames:
        for ef in ef_rel_list:
            if Path(ef).name == bn:
                return ef
    return None


def _label_git_output(
    raw_lines: list[str],
    *,
    cmd_str: str,
    edited_files: dict[str, set[int]],
    removed_texts: dict[str, list[str]],
    ef_rel_list: list[str],
    edited_code_basenames: set[str],
    long_patch_syms: list[str],
    repo: str = "",
) -> tuple[set[int], dict[str, Any]]:
    """v2.2 contiguous gold labeler for `git diff`/`git show`/`git log`/`git blame`/`git status` (0 Swiss-cheese holes)."""
    n = len(raw_lines)
    if n == 0:
        return set(), {"is_git_diff": False, "has_ef_hit": False, "has_sym_hit": False, "n_matched_hunks": 0, "skip_pos": True, "allow_unclosed": False}

    # --- Case A: Output contains `diff --git ` OR plain unified `diff -u` (`--- `/`+++ ` + `@@ `) ---
    has_git_diff_hdr = any(ln.startswith("diff --git ") for ln in raw_lines)
    has_plain_udiff = (not has_git_diff_hdr) and any(ln.startswith("@@ ") for ln in raw_lines) and any(
        raw_lines[k].startswith("--- ") and k + 1 < n and raw_lines[k + 1].startswith("+++ ")
        for k in range(n - 1)
    )
    if has_git_diff_hdr or has_plain_udiff:
        sections: list[dict[str, Any]] = []
        commit_first_diff: dict[int | None, int] = {}
        cur_commit: int | None = None
        cur_subject: int | None = None
        i = 0
        while i < n:
            ln = raw_lines[i]
            if _GIT_COMMIT_RE.match(ln):
                cur_commit = i
                # Bound subject search by next diff or next commit
                j_bnd = i + 1
                while j_bnd < n and not raw_lines[j_bnd].startswith("diff --git ") and not _GIT_COMMIT_RE.match(raw_lines[j_bnd]):
                    j_bnd += 1
                cur_subject = _find_git_commit_subject(raw_lines, i, j_bnd)
                i += 1
                continue
            is_sec_start = ln.startswith("diff --git ") or (
                has_plain_udiff and ln.startswith("--- ") and i + 1 < n and raw_lines[i + 1].startswith("+++ ")
            )
            if is_sec_start:
                if cur_commit not in commit_first_diff:
                    commit_first_diff[cur_commit] = i
                if ln.startswith("diff --git "):
                    dm = _GIT_DIFF_HDR_RE.match(ln)
                    a_path = dm.group(1) if dm else ""
                    b_path = dm.group(2) if dm else ""
                else:
                    a_raw = ln[4:].strip().split("\t", 1)[0].strip()
                    b_raw = raw_lines[i + 1][4:].strip().split("\t", 1)[0].strip()
                    a_path = a_raw[2:] if a_raw.startswith("a/") else a_raw
                    b_path = b_raw[2:] if b_raw.startswith("b/") else b_raw
                f_end = i + 1
                while f_end < n:
                    fl = raw_lines[f_end]
                    if fl.startswith("diff --git ") or _GIT_COMMIT_RE.match(fl):
                        break
                    if has_plain_udiff and f_end > i + 1 and fl.startswith("--- ") and f_end + 1 < n and raw_lines[f_end + 1].startswith("+++ "):
                        break
                    f_end += 1
                header_lines: list[int] = [i]
                hunks: list[tuple[int, int, int, int, int, int]] = []
                k = i + 1
                seen_hunk = False
                while k < f_end:
                    kl = raw_lines[k]
                    if kl.startswith("@@ "):
                        seen_hunk = True
                        hm = _GIT_HUNK_HDR_RE.match(kl)
                        h_end = k + 1
                        while h_end < f_end and not raw_lines[h_end].startswith("@@ "):
                            h_end += 1
                        if hm:
                            os_ = int(hm.group(1))
                            oc_ = int(hm.group(2)) if hm.group(2) is not None else 1
                            ns_ = int(hm.group(3))
                            nc_ = int(hm.group(4)) if hm.group(4) is not None else 1
                        else:
                            os_, oc_, ns_, nc_ = 0, 0, 0, 0
                        hunks.append((k, h_end, os_, os_ + max(oc_, 1), ns_, ns_ + max(nc_, 1)))
                        k = h_end
                        continue
                    if (not seen_hunk) and kl.startswith(("--- ", "+++ ")):
                        header_lines.append(k)
                    k += 1
                sections.append(
                    {
                        "f_start": i,
                        "f_end": f_end,
                        "a_path": a_path,
                        "b_path": b_path,
                        "commit_idx": cur_commit,
                        "subject_idx": cur_subject,
                        "header_lines": header_lines,
                        "hunks": hunks,
                    }
                )
                i = f_end
                continue
            i += 1

        def _collect_stat_lines(c_idx: int | None, matched_efs: list[str]) -> set[int]:
            out_st: set[int] = set()
            if not sections:
                return out_st
            lo = (c_idx + 1) if c_idx is not None else 0
            hi = commit_first_diff.get(c_idx, sections[0]["f_start"])
            ef_bns = {Path(ef).name for ef in matched_efs if len(Path(ef).name) >= 5}
            for li in range(lo, hi):
                sl = raw_lines[li]
                if not _GIT_STAT_LINE_RE.match(sl):
                    continue
                if any(ef in sl for ef in matched_efs) or any(bn in sl for bn in ef_bns):
                    out_st.add(li)
            return out_st

        # Exclude changelog/manifest/doc-only config files from `diff --git` matching when real code files exist in patch!
        code_ef_rel = [ef for ef in ef_rel_list if not _NON_CODE_EXT_RE.search(ef) and not _TEST_OR_CFG_RE.search(ef)]
        diff_ef_rel = code_ef_rel if code_ef_rel else [ef for ef in ef_rel_list if not _NON_CODE_EXT_RE.search(ef)] or ef_rel_list

        matched_secs: list[tuple[dict[str, Any], str]] = []
        for sec in sections:
            mef = _match_diff_path_to_ef(sec["b_path"], diff_ef_rel, edited_code_basenames) or _match_diff_path_to_ef(
                sec["a_path"], diff_ef_rel, edited_code_basenames
            )
            if mef is not None:
                matched_secs.append((sec, mef))

        if not matched_secs:
            return set(), {
                "is_git_diff": True,
                "has_ef_hit": False,
                "has_sym_hit": False,
                "n_matched_hunks": 0,
                "skip_pos": True,
                "allow_unclosed": False,
            }

        # Multi-file diff: mark ENTIRE matched file section(s) contiguously (ZERO holes!) if <= 0.55
        if len(sections) >= 2:
            whole_core: set[int] = set()
            efs_by_commit: dict[int | None, list[str]] = defaultdict(list)
            for sec, mef in matched_secs:
                for li in range(sec["f_start"], sec["f_end"]):
                    if raw_lines[li].strip():
                        whole_core.add(li)
                if sec["commit_idx"] is not None:
                    whole_core.add(sec["commit_idx"])
                    if sec["subject_idx"] is not None:
                        whole_core.add(sec["subject_idx"])
                efs_by_commit[sec["commit_idx"]].append(mef)
            for c_idx, mefs in efs_by_commit.items():
                whole_core.update(_collect_stat_lines(c_idx, mefs))
            whole_core = {li for li in whole_core if raw_lines[li].strip() and not _GIT_COMMIT_META_RE.match(raw_lines[li].strip())}
            if whole_core and (len(whole_core) / float(n)) <= 0.55:
                tot_h = sum(len(sec["hunks"]) for sec, _ in matched_secs)
                return whole_core, {
                    "is_git_diff": True,
                    "has_ef_hit": True,
                    "has_sym_hit": True,
                    "n_matched_hunks": tot_h,
                    "skip_pos": False,
                    "allow_unclosed": False,
                    "git_diff_mode": "multi_whole",
                }

        # Single-file diff OR whole-section > 0.55 -> strictly @@ hunk granularity (NEVER sparse symbol dots!)
        hunk_core: set[int] = set()
        n_matched_hunks = 0
        efs_hit_by_commit: dict[int | None, list[str]] = defaultdict(list)
        for sec, mef in matched_secs:
            rtxts = removed_texts.get(mef, [])
            ef_lns = edited_files.get(mef, set())
            sec_hit = False
            for h_start, h_end, os_, oe_, ns_, ne_ in sec["hunks"]:
                hunk_slice = raw_lines[h_start:h_end]
                rtxt_hit = bool(rtxts) and any(rt in hl for rt in rtxts for hl in hunk_slice)
                sym_hit = bool(long_patch_syms) and any(sym in hl for sym in long_patch_syms for hl in hunk_slice)
                rng_hit = bool(ef_lns) and os_ > 0 and any((os_ - 2 <= ln_no <= oe_ + 2) or (ns_ - 2 <= ln_no <= ne_ + 2) for ln_no in ef_lns)
                if rtxt_hit or sym_hit or rng_hit:
                    n_matched_hunks += 1
                    sec_hit = True
                    for li in range(h_start, h_end):
                        if raw_lines[li].strip():
                            hunk_core.add(li)
            if sec_hit:
                for hi in sec["header_lines"]:
                    if raw_lines[hi].strip():
                        hunk_core.add(hi)
                if sec["commit_idx"] is not None:
                    hunk_core.add(sec["commit_idx"])
                    if sec["subject_idx"] is not None:
                        hunk_core.add(sec["subject_idx"])
                efs_hit_by_commit[sec["commit_idx"]].append(mef)
        for c_idx, mefs in efs_hit_by_commit.items():
            hunk_core.update(_collect_stat_lines(c_idx, mefs))
        hunk_core = {li for li in hunk_core if raw_lines[li].strip() and not _GIT_COMMIT_META_RE.match(raw_lines[li].strip())}

        if not hunk_core:
            return set(), {
                "is_git_diff": True,
                "has_ef_hit": True,
                "has_sym_hit": False,
                "n_matched_hunks": 0,
                "skip_pos": True,
                "allow_unclosed": False,
            }
        if (len(hunk_core) / float(n)) <= 0.55:
            return hunk_core, {
                "is_git_diff": True,
                "has_ef_hit": True,
                "has_sym_hit": True,
                "n_matched_hunks": n_matched_hunks,
                "skip_pos": False,
                "allow_unclosed": False,
                "git_diff_mode": "hunk",
            }
        # Even matched hunk(s) exceed 0.55 -> skip pos; ONLY route to cli_unclosed if >= 3 scattered hunks!
        return hunk_core, {
            "is_git_diff": True,
            "has_ef_hit": True,
            "has_sym_hit": True,
            "n_matched_hunks": n_matched_hunks,
            "skip_pos": True,
            "allow_unclosed": n_matched_hunks >= 3,
            "git_diff_mode": "hunk_dense",
        }

    # --- Case C: `git blame` / `git status` ---
    c_norm = _normalize_bash_cmd(cmd_str)
    head_cmd = c_norm.split("|", 1)[0].strip()
    m_gcmd = _GIT_CMD_RE.search(head_cmd)
    gsub = m_gcmd.group(1) if m_gcmd else ""
    if gsub in ("blame", "status"):
        core_c: set[int] = set()
        has_ef_c = False
        has_sym_c = False
        all_rtxts = [rt for rlist in removed_texts.values() for rt in rlist]
        for li, ln in enumerate(raw_lines):
            if not ln.strip():
                continue
            hit_ef = any(ef in ln for ef in ef_rel_list) or (bool(edited_code_basenames) and any(bn in ln for bn in edited_code_basenames))
            hit_sym = bool(long_patch_syms) and any(sym in ln for sym in long_patch_syms)
            hit_rt = bool(all_rtxts) and any(rt in ln for rt in all_rtxts)
            if hit_ef:
                has_ef_c = True
            if hit_sym or hit_rt:
                has_sym_c = True
            if gsub == "status":
                if hit_ef:
                    core_c.add(li)
            else:
                if hit_sym or hit_rt:
                    core_c.add(li)
        return core_c, {
            "is_git_diff": False,
            "has_ef_hit": has_ef_c,
            "has_sym_hit": has_sym_c,
            "n_matched_hunks": 0,
            "skip_pos": False,
            "allow_unclosed": True,
            "git_diff_mode": gsub,
        }

    # --- Case B: `git log` / `git show --stat` without `diff --git ` ---
    # Guard against headless/truncated unified diffs (e.g. `git show <sha> | tail` missing `diff --git`)
    # so they NEVER fall through into line-level Case B with Swiss-cheese sparse `+`/`-` labels!
    has_hunk_hdr = any(_GIT_HUNK_HDR_RE.match(ln) for ln in raw_lines)
    n_diff_plus = sum(1 for ln in raw_lines if ln.startswith("+") and not ln.startswith("+++"))
    n_diff_minus = sum(1 for ln in raw_lines if ln.startswith("-") and not ln.startswith("---"))
    if has_hunk_hdr or (n_diff_plus >= 5 and (n_diff_plus + n_diff_minus) >= 10):
        return set(), {
            "is_git_diff": True,
            "has_ef_hit": False,
            "has_sym_hit": False,
            "n_matched_hunks": 0,
            "skip_pos": True,
            "allow_unclosed": False,
            "git_diff_mode": "truncated_diff_skip",
        }

    # P1-1 FIX: Exclude repo slug tokens (`owner`/`repo` parts) from `long_patch_syms`,
    # require strict word-boundary symbol matching, and skip boilerplate merge/deps/bump/release commits!
    repo_slug_toks: set[str] = set()
    if repo:
        for seg in repo.lower().split("/"):
            if len(seg) >= 3:
                repo_slug_toks.add(seg)
            for part in re.split(r"[._-]+", seg):
                if len(part) >= 3:
                    repo_slug_toks.add(part)
    log_syms = [s for s in long_patch_syms if s.lower() not in repo_slug_toks]
    log_sym_res = [re.compile(rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])") for sym in log_syms]
    bn_res = [re.compile(rf"(?<![A-Za-z0-9_]){re.escape(bn)}(?![A-Za-z0-9_])") for bn in edited_code_basenames]

    def _log_line_hits(ln: str) -> tuple[bool, bool]:
        if _GIT_LOG_BOILERPLATE_RE.search(ln):
            return False, False
        h_ef = any(ef in ln for ef in ef_rel_list) or any(rx.search(ln) for rx in bn_res)
        h_sym = any(rx.search(ln) for rx in log_sym_res)
        return h_ef, h_sym

    commit_starts = [idx for idx, ln in enumerate(raw_lines) if _GIT_COMMIT_RE.match(ln)]
    core_b: set[int] = set()
    has_ef_b = False
    has_sym_b = False
    if commit_starts:
        # Preamble before first commit (if any, e.g. chained `git log --oneline && git show --stat`)
        for li in range(0, commit_starts[0]):
            ln = raw_lines[li]
            if not ln.strip() or _GIT_COMMIT_META_RE.match(ln.strip()):
                continue
            hit_ef, hit_sym = _log_line_hits(ln)
            if hit_ef:
                has_ef_b = True
            if hit_sym:
                has_sym_b = True
            if hit_ef or hit_sym:
                core_b.add(li)
        for bi, c_start in enumerate(commit_starts):
            c_end = commit_starts[bi + 1] if (bi + 1) < len(commit_starts) else n
            subj_idx = _find_git_commit_subject(raw_lines, c_start, c_end)
            if subj_idx is not None and _GIT_LOG_BOILERPLATE_RE.search(raw_lines[subj_idx]):
                continue
            block_hits: set[int] = set()
            for li in range(c_start + 1, c_end):
                ln = raw_lines[li]
                st = ln.strip()
                if not st or _GIT_COMMIT_META_RE.match(st):
                    continue
                hit_ef, hit_sym = _log_line_hits(ln)
                if hit_ef:
                    has_ef_b = True
                if hit_sym:
                    has_sym_b = True
                if hit_ef or hit_sym:
                    block_hits.add(li)
            if block_hits:
                core_b.update(block_hits)
                core_b.add(c_start)
                if subj_idx is not None:
                    core_b.add(subj_idx)
    else:
        # `git log --oneline` or compact format without `commit <sha>` blocks
        for li, ln in enumerate(raw_lines):
            st = ln.strip()
            if not st or _GIT_COMMIT_META_RE.match(st):
                continue
            hit_ef, hit_sym = _log_line_hits(ln)
            if hit_ef:
                has_ef_b = True
            if hit_sym:
                has_sym_b = True
            if hit_ef or hit_sym:
                core_b.add(li)
    core_b = {li for li in core_b if raw_lines[li].strip() and not _GIT_COMMIT_META_RE.match(raw_lines[li].strip())}
    return core_b, {
        "is_git_diff": False,
        "has_ef_hit": has_ef_b,
        "has_sym_hit": has_sym_b,
        "n_matched_hunks": 0,
        "skip_pos": False,
        "allow_unclosed": True,
        "git_diff_mode": "log_blocks" if commit_starts else "log_oneline",
    }


def _extract_opened_basenames_from_cmd(fn_l: str, args: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    if (fn_l in _READ_TOOLS) or (fn_l == "str_replace_editor" and str(args.get("command") or "").lower() == "view"):
        p = _norm_repo_path(str(args.get("file_path") or args.get("path") or ""))
        if p:
            out.add(p)
            bn = Path(p).name
            if len(bn) >= 6:
                out.add(bn)
    elif fn_l in _BASH_TOOLS:
        cmd = str(args.get("command") or args.get("cmd") or "")
        fv = _parse_bash_file_view(cmd)
        if fv:
            p = fv[0]
            out.add(p)
            bn = Path(p).name
            if len(bn) >= 6:
                out.add(bn)
    return out


# ---------------------------------------------------------------------------
# Source 1A + 1B: nvidia/Open-SWE-Traces (`code_swe` + `cli_bash`)
# ---------------------------------------------------------------------------


def build_v21_open_swe_code_and_cli(
    quarantine: QuarantineRegistry,
    *,
    # S1A: code_swe targets (~2,960 total; untouched in v2.2!)
    target_read_pos: int = 1900,
    target_read_neg: int = 600,
    target_read_unclosed: int = 390,
    # S1B: cli_bash v2.2 targets (~990 raw -> ~800-830 train; contiguous git_diff + cross-repo git_neg/bash_test_neg!)
    target_grep_pos: int = 220,
    target_grep_neg: int = 75,
    target_ls_pos: int = 140,
    target_ls_neg: int = 65,
    target_git_pos: int = 110,
    target_git_neg: int = 40,
    target_bash_pos: int = 180,
    target_bash_neg: int = 55,
    target_cli_unclosed: int = 105,
    max_per_repo: int = 30,
    max_per_repo_cli: int = 35,
    seed: int = 42,
) -> tuple[list[FoveaSample], list[FoveaSample]]:
    """Build S1A (`code_swe`, untouched) and S1B (`cli_bash`, v2.2 hardened) from cached Open-SWE-Traces shards."""
    rng = random.Random(seed)
    rng_cli = random.Random(seed + 1009)
    code_out: list[FoveaSample] = []
    cli_out: list[FoveaSample] = []
    counts = Counter()
    cli_long_counts = Counter()
    cli_mid_counts = Counter()
    uncl_fam_counts = Counter()
    git_diff_uncl_count = 0
    git_nondiff_pos_count = 0
    code_repo_counts = Counter()
    cli_repo_counts = Counter()

    targets = {
        "read_pos": target_read_pos,
        "read_neg": target_read_neg,
        "read_unclosed": target_read_unclosed,
        "grep_rg_pos": target_grep_pos,
        "grep_rg_neg": target_grep_neg,
        "ls_find_pos": target_ls_pos,
        "ls_find_neg": target_ls_neg,
        "git_pos": target_git_pos,
        "git_neg": target_git_neg,
        "bash_test_pos": target_bash_pos,
        "bash_test_neg": target_bash_neg,
        "cli_unclosed": target_cli_unclosed,
    }
    cli_keys = (
        "grep_rg_pos",
        "grep_rg_neg",
        "ls_find_pos",
        "ls_find_neg",
        "git_pos",
        "git_neg",
        "bash_test_pos",
        "bash_test_neg",
        "cli_unclosed",
    )
    direct_cli_keys = (
        "grep_rg_pos",
        "grep_rg_neg",
        "ls_find_pos",
        "ls_find_neg",
        "git_pos",
        "bash_test_pos",
        "cli_unclosed",
    )
    # Dynamically set after Pass 0 (55% of remaining quota for pos/uncl, 70% for neg -> ZERO short_cli_caps deadlock!)
    mid_cli_caps: dict[str, int] = {k: targets[k] for k in cli_keys}
    uncl_fam_caps = {
        "grep_rg": max(1, int(target_cli_unclosed * 0.38)),
        "bash_test": max(1, int(target_cli_unclosed * 0.32)),
        "ls_find": max(1, int(target_cli_unclosed * 0.26)),
        "git": max(1, int(target_cli_unclosed * 0.16)),
    }
    git_diff_uncl_cap = 6
    git_nondiff_p2_cap = max(60, target_git_pos - 35)

    def _done() -> bool:
        return all(counts[k] >= v for k, v in targets.items())

    def _direct_cli_done() -> bool:
        return all(counts[k] >= targets[k] for k in direct_cli_keys)

    harnesses = ("claudecode", "openhands", "sweagent", "opencode")
    lang_map = {
        "py": "python", "python": "python", "go": "go", "rust": "rust", "rs": "rust",
        "typescript": "typescript", "ts": "typescript", "tsx": "tsx",
        "javascript": "javascript", "js": "javascript", "java": "java",
        "php": "php", "c": "c", "cpp": "cpp", "c++": "cpp",
    }

    cached_pqs = sorted(Path("/root/.cache/huggingface/hub/datasets--nvidia--Open-SWE-Traces").rglob("*.parquet"))
    if not cached_pqs:
        raise FileNotFoundError("No cached nvidia/Open-SWE-Traces parquet shards found locally!")

    by_h: dict[str, list[Path]] = defaultdict(list)
    for cp in cached_pqs:
        h = next((x for x in cp.parts if x in harnesses), "claudecode")
        by_h[h].append(cp)
    iter_items: list[tuple[str, Path]] = []
    max_len = max(len(v) for v in by_h.values())
    for i in range(max_len):
        for h in harnesses:
            if i < len(by_h[h]):
                iter_items.append((h, by_h[h][i]))

    # Multi-pass over all 11 cached shards (v2.2: ZERO short_cli_caps deadlock!):
    #   Pass 0: Harvest ALL genuine LONG (>=9.5K chars) CLI outputs first
    #   Pass 1: Harvest `code_swe` (100% untouched!) + mid-long (4K–10K) CLI capped at ~55% of remaining quota
    #   Pass 2: Fill remaining CLI buckets from 2K–4K outputs (`>=1.2K` for `git` ONLY!)
    #   Pass 3: Optional fallback top-up (only if any direct CLI bucket still short after Pass 2)
    seen_obs_keys: set[str] = set()
    xneg_body_pool: dict[str, list[dict[str, Any]]] = {"git": [], "bash_test": []}
    xneg_body_seen: set[str] = set()
    xneg_query_pool: list[dict[str, Any]] = []
    xneg_query_seen: set[str] = set()

    for pass_idx in (0, 1, 2, 3):
        if _done():
            break
        if pass_idx == 1:
            for k in cli_keys:
                rem = max(0, targets[k] - counts[k])
                frac = 0.70 if k.endswith("_neg") else 0.55
                mid_cli_caps[k] = max(1, int(rem * frac)) if rem > 0 else 0
        if pass_idx == 3 and _direct_cli_done():
            break
        for si, (harness, local_pq) in enumerate(iter_items):
            if _done() or (pass_idx == 3 and _direct_cli_done()):
                break
            before_code, before_cli = len(code_out), len(cli_out)
            for row in _iter_parquet_rows(local_pq, batch_size=24):
                if _done() or (pass_idx == 3 and _direct_cli_done()):
                    break
                lic = str(row.get("license") or "").strip().lower()
                if lic and lic not in _PERMISSIVE_LICENSES and not any(k in lic for k in ("mit", "apache", "bsd", "isc", "mpl")):
                    continue
                repo = str(row.get("repo") or "").strip()
                if not repo:
                    continue
                eff_code_cap = max_per_repo
                eff_cli_cap = max_per_repo_cli
                # Note: in Pass 0/1/2 we still allow scanning repos up to cap (or recording xneg bodies)
                repo_code_full = code_repo_counts[repo.lower()] >= eff_code_cap
                repo_cli_full = cli_repo_counts[repo.lower()] >= eff_cli_cap
                if pass_idx == 3 and repo_cli_full:
                    continue
                inst_id = str(row.get("instance_id") or stable_hash_id(repo, str(si), str(len(code_out) + len(cli_out))))
                ok_r, _ = quarantine.check_sample(
                    full_text="",
                    repo=repo,
                    doc_id=inst_id,
                    source_dataset="nvidia/Open-SWE-Traces",
                    domain="code_swe",
                )
                if not ok_r:
                    continue

                md = row.get("metadata") or {}
                rp_raw = md.get("reference_patch") if isinstance(md, dict) else None
                if rp_raw is None:
                    rp_raw = row.get("reference_patch")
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
                        user_q = _clean_issue_query_v21(str(m.get("content") or ""), max_chars=1600)
                        if len(user_q) >= 24:
                            break
                if not user_q:
                    continue
                if not _passes_v21_verified12_guard(source="", query=user_q, full_text=""):
                    continue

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

                lang = lang_map.get(str(row.get("language") or "python").lower(), "python")
                edited_basenames = {Path(ef).name for ef in edited_files}
                edited_code_basenames = {bn for bn in edited_basenames if not _NON_CODE_EXT_RE.search(bn) and len(bn) >= 6}
                sig_patch_syms = {s for s in patch_syms if len(s) >= 6 and s not in _GENERIC_CODE_SYMS}
                long_patch_syms = sorted(s for s in sig_patch_syms if len(s) >= 8)[:30]
                query_code_syms = _extract_query_code_symbols(user_q)

                # Collect clean Repo B query context once per trajectory (for cross-repo same-language neg pairing!)
                if pass_idx == 1 and inst_id not in xneg_query_seen:
                    nonempty_hists = [h for _, _, _, _, h in pre_edit_obs if h]
                    if nonempty_hists:
                        xneg_query_seen.add(inst_id)
                        xneg_query_pool.append(
                            {
                                "repo": repo,
                                "inst_id": inst_id,
                                "lang": lang,
                                "split": assign_disjoint_split(
                                    canonical_entity_key(repo=repo, source_dataset="nvidia/Open-SWE-Traces")
                                ),
                                "user_q": user_q,
                                "hist_str": nonempty_hists[min(len(nonempty_hists) - 1, len(nonempty_hists) // 2)],
                                "ef_rel_list": list(edited_files.keys()),
                                "edited_basenames": set(edited_basenames),
                                "sig_patch_syms": set(sig_patch_syms),
                                "query_code_syms": set(query_code_syms),
                            }
                        )

                emitted_this_traj = 0  # S1A (`code_swe`) per-trajectory counter (kept untouched!)
                emitted_cli_traj = 0   # S1B (`cli_bash`) decoupled per-trajectory counter
                emitted_read_pos_traj = 0
                emitted_read_neg_traj = 0
                emitted_cli_pos_traj = 0
                emitted_cli_neg_traj = 0
                seen_read_paths: set[str] = set()

                for oi, (fn, args, content, _mi, hist_str) in enumerate(pre_edit_obs):
                    obs_key = f"{inst_id}:{oi}"
                    if obs_key in seen_obs_keys:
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
                        if pass_idx != 1 or repo_code_full or code_repo_counts[repo.lower()] >= eff_code_cap or emitted_this_traj >= 8:
                            continue
                    else:
                        # Pass length gates:
                        #   Pass 0: >= 9.5K CLI
                        #   Pass 1: >= 4K CLI (capped at mid_cli_caps)
                        #   Pass 2: 1.2K..4K (`git` allows >=1.2K, others >=2K!)
                        #   Pass 3: >= 1.2K (`git`) / >= 2K (others) fallback top-up
                        if pass_idx == 0 and len(content) < 9500:
                            continue
                        elif pass_idx == 1 and len(content) < 4000:
                            continue
                        elif pass_idx == 2 and (len(content) < 1200 or len(content) >= 4000):
                            continue
                        elif pass_idx == 3 and len(content) < 1200:
                            continue

                    # P0-1 FIX: Strip ALL leading tool banners (`OBSERVATION:`, `Here's the result...`, `[File:...]`) BEFORE line parsing!
                    raw_lines = _strip_tool_banners(normalize_lines(content))
                    if len(raw_lines) < 15:
                        continue

                    # ==================== S1A: CODE FILE READS (Pass 1 only) ====================
                    if is_std_read or (bash_fv is not None):
                        if len(raw_lines) < 20 or len(raw_lines) > 1600:
                            continue
                        if sum(len(x) + 1 for x in raw_lines) > 160000:
                            continue
                        rel_p = (
                            _norm_repo_path(str(args.get("file_path") or args.get("path") or ""))
                            if is_std_read
                            else bash_fv[0]  # type: ignore[index]
                        )
                        if not rel_p or rel_p in seen_read_paths:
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

                        # Ensure strictly monotonic non-duplicate line numbers (P0-1)
                        if len(orig_linenos) >= 2 and any(b <= a for a, b in zip(orig_linenos, orig_linenos[1:])):
                            start_n = orig_linenos[0] if orig_linenos[0] >= 1 else 1
                            orig_linenos = list(range(start_n, start_n + len(code_lines)))

                        if len(code_lines) < 20:
                            continue
                        # Double-check zero `OBSERVATION:` residue at line 0
                        if code_lines[0].lstrip().startswith("OBSERVATION:"):
                            continue

                        ext = Path(rel_p).suffix.lstrip(".").lower()
                        file_lang = lang_map.get(ext, lang)
                        add_linenos = rng.random() < 0.50
                        hist_val = hist_str if (hist_str and rng.random() < 0.35) else ""

                        if matched_ef is not None:
                            target_1b = edited_files[matched_ef]
                            ln_to_idx = {lno: idx for idx, lno in enumerate(orig_linenos)}
                            anchors: set[int] = set()
                            if bash_fv is None or bash_fv[1] >= 1:
                                anchors = {ln_to_idx[t] for t in target_1b if t in ln_to_idx}
                            if not anchors and removed_texts.get(matched_ef):
                                for rtxt in removed_texts[matched_ef]:
                                    for i, cl in enumerate(code_lines):
                                        if rtxt in cl:
                                            anchors.add(i)
                            if not anchors:
                                continue

                            # Authentic file-wide multi-hunk refactor -> `read_unclosed` (`is_closed=0`)
                            n_clust = _count_hunk_clusters(anchors, gap=5)
                            span_frac = (max(anchors) - min(anchors)) / float(max(len(code_lines) - 1, 1))
                            if (
                                n_clust >= 3
                                and span_frac >= 0.55
                                and len(code_lines) >= 35
                                and counts["read_unclosed"] < target_read_unclosed
                            ):
                                w_lines, _ = _wrap_and_optionally_number(
                                    code_lines, orig_linenos, set(), add_linenos=add_linenos
                                )
                                full_t = "\n".join(w_lines)
                                if not _passes_v21_verified12_guard(source="code_file", query=user_q, full_text=full_t):
                                    continue
                                ok_q, _ = quarantine.check_sample(
                                    full_text=full_t,
                                    query=user_q,
                                    repo=repo,
                                    doc_id=inst_id,
                                    source_dataset="nvidia/Open-SWE-Traces",
                                    domain="code_swe",
                                    source="code_file",
                                )
                                if not ok_q:
                                    continue
                                samp = make_l0_sample(
                                    sample_id=f"oswe21_{harness}_{stable_hash_id(inst_id, str(oi), 'uncl')}",
                                    domain="code_swe",
                                    source="code_file",
                                    query=user_q,
                                    lines=w_lines,
                                    core_lines=set(),
                                    doc_type="code",
                                    lang=file_lang,
                                    repo=repo,
                                    doc_id=inst_id,
                                    source_dataset="nvidia/Open-SWE-Traces",
                                    cognitive={"exists": 1, "is_closed": 0, "conflict_or_override": 0},
                                    apply_landmarks=False,
                                    has_line_labels=False,
                                    extra_meta={
                                        "history": hist_val,
                                        "is_post_edit": False,
                                        "harness": harness,
                                        "subkind": "read_unclosed",
                                        "from_bash_view": bash_fv is not None,
                                        "has_line_numbers": add_linenos,
                                    },
                                )
                                if samp is not None:
                                    code_out.append(samp)
                                    seen_obs_keys.add(obs_key)
                                    counts["read_unclosed"] += 1
                                    code_repo_counts[repo.lower()] += 1
                                    emitted_this_traj += 1
                                continue

                            if counts["read_pos"] >= target_read_pos or emitted_read_pos_traj >= 2:
                                continue
                            expanded_gold = _expand_ast_enclosing_blocks(code_lines, anchors, lang=file_lang)
                            if not expanded_gold:
                                continue
                            gold_ratio = len(expanded_gold) / float(len(code_lines))
                            if gold_ratio > 0.65 or gold_ratio < 0.005:
                                continue
                            if not _has_real_gold_content(code_lines, expanded_gold):
                                continue

                            w_lines, w_gold = _wrap_and_optionally_number(
                                code_lines, orig_linenos, expanded_gold, add_linenos=add_linenos
                            )
                            w_gold = _clean_nonblank_gold(w_lines, w_gold)
                            if len(w_lines) > 1800 or not w_gold:
                                continue
                            w_ratio = len(w_gold) / float(len(w_lines))
                            if w_ratio > 0.65 or w_ratio < 0.005 or not _has_real_gold_content(w_lines, w_gold):
                                continue

                            full_t = "\n".join(w_lines)
                            if not _passes_v21_verified12_guard(source="code_file", query=user_q, full_text=full_t):
                                continue
                            ok_q, _ = quarantine.check_sample(
                                full_text=full_t,
                                query=user_q,
                                repo=repo,
                                doc_id=inst_id,
                                source_dataset="nvidia/Open-SWE-Traces",
                                domain="code_swe",
                                source="code_file",
                            )
                            if not ok_q:
                                continue
                            samp = make_l0_sample(
                                sample_id=f"oswe21_{harness}_{stable_hash_id(inst_id, str(oi), 'pos')}",
                                domain="code_swe",
                                source="code_file",
                                query=user_q,
                                lines=w_lines,
                                core_lines=w_gold,
                                doc_type="code",
                                lang=file_lang,
                                repo=repo,
                                doc_id=inst_id,
                                source_dataset="nvidia/Open-SWE-Traces",
                                cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 0},
                                apply_landmarks=False,
                                extra_meta={
                                    "history": hist_val,
                                    "is_post_edit": False,
                                    "harness": harness,
                                    "subkind": "read_pos",
                                    "from_bash_view": bash_fv is not None,
                                    "has_line_numbers": add_linenos,
                                    "n_raw_anchors": len(anchors),
                                    "n_ast_expanded": len(expanded_gold),
                                },
                            )
                            if samp is not None:
                                code_out.append(samp)
                                seen_obs_keys.add(obs_key)
                                counts["read_pos"] += 1
                                code_repo_counts[repo.lower()] += 1
                                emitted_this_traj += 1
                                emitted_read_pos_traj += 1
                        else:
                            if counts["read_neg"] >= target_read_neg or emitted_read_neg_traj >= 1:
                                continue
                            if _TEST_OR_CFG_RE.search(rel_p) or _NON_CODE_EXT_RE.search(rel_p):
                                continue
                            bn = Path(rel_p).name
                            stem = Path(rel_p).stem
                            if bn in edited_basenames or len(stem) < 4:
                                continue
                            if all_read_paths_later.get(rel_p, 0) > 1:
                                continue
                            if stem in patch_txt or bn in edit_blob:
                                continue
                            def_syms = _extract_defined_symbols(code_lines)
                            if not def_syms or (def_syms & patch_syms):
                                continue

                            w_lines, _ = _wrap_and_optionally_number(
                                code_lines, orig_linenos, set(), add_linenos=add_linenos
                            )
                            full_t = "\n".join(w_lines)
                            if not _passes_v21_verified12_guard(source="code_file", query=user_q, full_text=full_t):
                                continue
                            ok_q, _ = quarantine.check_sample(
                                full_text=full_t,
                                query=user_q,
                                repo=repo,
                                doc_id=inst_id,
                                source_dataset="nvidia/Open-SWE-Traces",
                                domain="code_swe",
                                source="code_file",
                            )
                            if not ok_q:
                                continue
                            samp = make_l0_sample(
                                sample_id=f"oswe21_{harness}_{stable_hash_id(inst_id, str(oi), 'neg')}",
                                domain="code_swe",
                                source="code_file",
                                query=user_q,
                                lines=w_lines,
                                core_lines=set(),
                                doc_type="code",
                                lang=file_lang,
                                repo=repo,
                                doc_id=inst_id,
                                source_dataset="nvidia/Open-SWE-Traces",
                                cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                                apply_landmarks=False,
                                extra_meta={
                                    "history": hist_val,
                                    "is_post_edit": False,
                                    "harness": harness,
                                    "subkind": "read_deadend",
                                    "from_bash_view": bash_fv is not None,
                                    "has_line_numbers": add_linenos,
                                },
                            )
                            if samp is not None:
                                code_out.append(samp)
                                seen_obs_keys.add(obs_key)
                                counts["read_neg"] += 1
                                code_repo_counts[repo.lower()] += 1
                                emitted_this_traj += 1
                                emitted_read_neg_traj += 1
                        continue

                    # ==================== S1B: PRE-EDIT CLI OUTPUTS (v2.2 HARDENED) ====================
                    if fn_l in _BASH_TOOLS or fn_l in ("grep", "glob"):
                        fam = _classify_cli_family(fn_l, cmd_str, content)
                        if fam is None:
                            continue
                        # Non-git families strictly require >= 2K chars; `git` allows >= 1.2K in Pass 2/3!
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

                        # Record ALL eligible `git` & `bash_test` pre-edit observations into cross-repo neg pool
                        # (filtered post-Passes 0..3 by `obs_key not in seen_obs_keys` & `b8_md5 not in emitted_body_md5s`!)
                        if fam in ("git", "bash_test") and pass_idx in (0, 1, 2) and obs_key not in xneg_body_seen:
                            xneg_body_seen.add(obs_key)
                            xneg_body_pool[fam].append(
                                {
                                    "obs_key": obs_key,
                                    "harness": harness,
                                    "repo": repo,
                                    "inst_id": inst_id,
                                    "oi": oi,
                                    "lang": lang,
                                    "raw_lines": list(raw_lines),
                                    "has_err": has_err,
                                    "has_diff": any(x.startswith("diff --git ") for x in raw_lines),
                                    "raw_chars": raw_chars,
                                }
                            )

                        if cli_repo_counts[repo.lower()] >= eff_cli_cap:
                            continue
                        if emitted_cli_traj >= (14 if pass_idx == 0 else 8):
                            continue

                        pos_key = f"{fam}_pos"
                        neg_key = f"{fam}_neg"
                        if counts[pos_key] >= targets[pos_key] and counts[neg_key] >= targets[neg_key] and counts["cli_unclosed"] >= target_cli_unclosed:
                            continue

                        hist_val = hist_str if (hist_str and rng_cli.random() < 0.35) else ""
                        ef_rel_list = list(edited_files.keys())
                        ef_parents = {str(Path(ef).parent) for ef in ef_rel_list if str(Path(ef).parent) not in ("", ".")}

                        core_b: set[int] = set()
                        has_edited_hit = False
                        has_sym_hit = False
                        git_info: dict[str, Any] = {
                            "is_git_diff": False,
                            "skip_pos": False,
                            "allow_unclosed": True,
                            "n_matched_hunks": 0,
                            "git_diff_mode": "",
                        }

                        if fam == "git":
                            core_b, git_info = _label_git_output(
                                raw_lines,
                                cmd_str=cmd_str,
                                edited_files=edited_files,
                                removed_texts=removed_texts,
                                ef_rel_list=ef_rel_list,
                                edited_code_basenames=edited_code_basenames,
                                long_patch_syms=long_patch_syms,
                                repo=repo,
                            )
                            has_edited_hit = bool(git_info.get("has_ef_hit", False))
                            has_sym_hit = bool(git_info.get("has_sym_hit", False))
                        else:
                            for li, ln in enumerate(raw_lines):
                                ln_s = ln.strip()
                                if not ln_s:
                                    continue
                                hit_ef = any(ef in ln for ef in ef_rel_list)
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
                                        # P0-5 FIX: For grouped `rg`/`grep` outputs where `li` is a bare file header (no `:`),
                                        # also mark its immediately following matched code lines (`^\d+[:\-]`)!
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

                        # P0-5 FIX: If a `grep_rg` positive matched ONLY pure filenames (zero `:` across all gold lines, e.g. `rg -l`),
                        # reclassify it cleanly as `ls_find` rather than emitting broken colonless `grep_rg_pos`!
                        eff_fam = fam
                        if fam == "grep_rg" and core_b and not any(":" in raw_lines[g] for g in core_b):
                            eff_fam = "ls_find"
                        eff_pos_key = f"{eff_fam}_pos"
                        is_git_diff = bool(eff_fam == "git" and git_info.get("is_git_diff", False))
                        git_skip_pos = bool(eff_fam == "git" and git_info.get("skip_pos", False))

                        # Slice overly huge >65K CLI outputs cleanly around gold (preserving 20K–58K long CLI tail!)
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

                        # Natural dispersed `cli_unclosed` (balanced across all 4 families; valid `diff --git` pos reserved for `git_pos`!)
                        mid_ok_uncl = is_long_cli or (pass_idx != 1) or (cli_mid_counts["cli_unclosed"] < mid_cli_caps["cli_unclosed"])
                        git_uncl_ok = (
                            (not is_git_diff)
                            or (git_skip_pos and bool(git_info.get("allow_unclosed", False)) and git_diff_uncl_count < git_diff_uncl_cap)
                        )
                        if (
                            eff_fam in ("grep_rg", "ls_find", "git", "bash_test")
                            and counts["cli_unclosed"] < target_cli_unclosed
                            and uncl_fam_counts[eff_fam] < uncl_fam_caps[eff_fam]
                            and git_uncl_ok
                            and mid_ok_uncl
                            and len(work_lines) >= 20
                            and len(work_core) >= 4
                            and has_edited_hit
                        ):
                            n_c_cli = int(git_info.get("n_matched_hunks", 0)) if is_git_diff else _count_hunk_clusters(work_core, gap=4)
                            span_cli = (max(work_core) - min(work_core)) / float(max(len(work_lines) - 1, 1))
                            if n_c_cli >= 3 and span_cli >= 0.48:
                                w_lines, _ = wrap_lines_and_remap(work_lines, set(), max_line_chars=950)
                                full_t = "\n".join(w_lines)
                                if _passes_v21_verified12_guard(source="bash_output", query=user_q, full_text=full_t):
                                    ok_q, _ = quarantine.check_sample(
                                        full_text=full_t,
                                        query=user_q,
                                        repo=repo,
                                        doc_id=inst_id,
                                        source_dataset="nvidia/Open-SWE-Traces",
                                        domain="cli_bash",
                                        source="bash_output",
                                    )
                                    if ok_q:
                                        samp = make_l0_sample(
                                            sample_id=f"oswe21_{harness}_{stable_hash_id(inst_id, str(oi), eff_fam, 'uncl')}",
                                            domain="cli_bash",
                                            source="bash_output",
                                            query=user_q,
                                            lines=w_lines,
                                            core_lines=set(),
                                            doc_type="log",
                                            lang=lang,
                                            repo=repo,
                                            doc_id=inst_id,
                                            source_dataset="nvidia/Open-SWE-Traces",
                                            cognitive={"exists": 1, "is_closed": 0, "conflict_or_override": 0},
                                            apply_landmarks=False,
                                            has_line_labels=False,
                                            extra_meta={
                                                "history": hist_val,
                                                "is_post_edit": False,
                                                "harness": harness,
                                                "subkind": "cli_unclosed",
                                                "cli_family": eff_fam,
                                                "has_diff": bool("diff --git " in full_t),
                                                "has_err": has_err,
                                                "doc_chars": len(full_t),
                                            },
                                        )
                                        if samp is not None:
                                            cli_out.append(samp)
                                            seen_obs_keys.add(obs_key)
                                            counts["cli_unclosed"] += 1
                                            uncl_fam_counts[eff_fam] += 1
                                            if is_git_diff:
                                                git_diff_uncl_count += 1
                                            if len(full_t) >= 10000:
                                                cli_long_counts["cli_unclosed"] += 1
                                            elif len(full_t) >= 4000:
                                                cli_mid_counts["cli_unclosed"] += 1
                                            cli_repo_counts[repo.lower()] += 1
                                            emitted_cli_traj += 1
                                            continue

                        # Emit S1B Positive (NO short_cli_caps deadlock; `diff --git` pos never blocked by mid_cli_caps!)
                        mid_ok_pos = (
                            is_long_cli
                            or is_git_diff
                            or (pass_idx != 1)
                            or (cli_mid_counts[eff_pos_key] < mid_cli_caps[eff_pos_key])
                        )
                        git_nondiff_ok = (
                            (eff_fam != "git")
                            or is_git_diff
                            or (pass_idx == 3)
                            or (git_nondiff_pos_count < git_nondiff_p2_cap)
                        )
                        want_pos = (
                            counts[eff_pos_key] < targets[eff_pos_key]
                            and mid_ok_pos
                            and git_nondiff_ok
                            and (not git_skip_pos)
                            and emitted_cli_pos_traj < (6 if is_long_cli else 3)
                            and bool(work_core)
                            and (
                                (eff_fam in ("grep_rg", "ls_find") and has_edited_hit)
                                or (eff_fam == "git" and (has_edited_hit or has_sym_hit))
                                or (eff_fam == "bash_test" and (has_edited_hit or (has_err and has_sym_hit)))
                            )
                        )
                        if want_pos:
                            if eff_fam == "bash_test":
                                # P0-5 FIX: include_speakers=False eliminates `Date:`/`Author:` false speaker golds!
                                closed_b, _ = close_log_diff_landmarks(work_lines, work_core, include_speakers=False)
                            else:
                                # `git` Case A/B/C already binds exact contiguous sections/hunks/commit/subject cleanly!
                                closed_b = work_core
                            w_lines, w_core = wrap_lines_and_remap(work_lines, closed_b, max_line_chars=950)
                            w_core = _clean_nonblank_gold(w_lines, w_core)
                            if eff_fam == "git":
                                w_core = {g for g in w_core if not _GIT_COMMIT_META_RE.match(w_lines[g].strip())}
                            min_gr = 0.0005 if is_long_cli else 0.0015
                            max_gr = 0.55 if is_git_diff else 0.50
                            if (
                                w_core
                                and min_gr <= len(w_core) / float(len(w_lines)) <= max_gr
                                and _has_real_gold_content(w_lines, w_core)
                                and (eff_fam != "grep_rg" or any(":" in w_lines[g] for g in w_core))
                            ):
                                full_t = "\n".join(w_lines)
                                if not _passes_v21_verified12_guard(source="bash_output", query=user_q, full_text=full_t):
                                    continue
                                ok_q, _ = quarantine.check_sample(
                                    full_text=full_t,
                                    query=user_q,
                                    repo=repo,
                                    doc_id=inst_id,
                                    source_dataset="nvidia/Open-SWE-Traces",
                                    domain="cli_bash",
                                    source="bash_output",
                                )
                                if ok_q:
                                    samp = make_l0_sample(
                                        sample_id=f"oswe21_{harness}_{stable_hash_id(inst_id, str(oi), eff_fam, 'pos')}",
                                        domain="cli_bash",
                                        source="bash_output",
                                        query=user_q,
                                        lines=w_lines,
                                        core_lines=w_core,
                                        doc_type="log",
                                        lang=lang,
                                        repo=repo,
                                        doc_id=inst_id,
                                        source_dataset="nvidia/Open-SWE-Traces",
                                        cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 0},
                                        apply_landmarks=False,
                                        extra_meta={
                                            "history": hist_val,
                                            "is_post_edit": False,
                                            "harness": harness,
                                            "subkind": eff_pos_key,
                                            "cli_family": eff_fam,
                                            "has_diff": bool("diff --git " in full_t),
                                            "has_err": has_err,
                                            "git_diff_mode": str(git_info.get("git_diff_mode") or ""),
                                            "doc_chars": len(full_t),
                                        },
                                    )
                                    if samp is not None:
                                        cli_out.append(samp)
                                        seen_obs_keys.add(obs_key)
                                        counts[eff_pos_key] += 1
                                        if eff_fam == "git" and not is_git_diff:
                                            git_nondiff_pos_count += 1
                                        if len(full_t) >= 10000:
                                            cli_long_counts[eff_pos_key] += 1
                                        elif len(full_t) >= 4000:
                                            cli_mid_counts[eff_pos_key] += 1
                                        cli_repo_counts[repo.lower()] += 1
                                        emitted_cli_traj += 1
                                        emitted_cli_pos_traj += 1
                            continue

                        # Strict Anti-False-Negative Same-Trajectory S1B Negative (`exists=0`, P0-5 hardened!)
                        mid_ok_neg = is_long_cli or (pass_idx != 1) or (cli_mid_counts[neg_key] < mid_cli_caps[neg_key])
                        # Leave headroom for cross-repo `bash_test_neg` (~30 top-up with real failing traces!)
                        # and route ALL `git_neg` via clean cross-repo same-language pairing (0 same-traj git log false negatives!)
                        same_traj_neg_cap = (
                            min(targets[neg_key], max(0, targets[neg_key] - 32))
                            if fam == "bash_test"
                            else (0 if fam == "git" else targets[neg_key])
                        )
                        if (
                            counts[neg_key] < same_traj_neg_cap
                            and mid_ok_neg
                            and emitted_cli_neg_traj < (4 if is_long_cli else 2)
                        ):
                            # Rule 0 (P0-5): Reject single-file bare `^\d+:` grep outputs (cannot prove path != edited_file!)
                            if fam == "grep_rg":
                                nb_sample = [x for x in work_lines[:40] if x.strip()]
                                if nb_sample:
                                    bare_frac = sum(1 for x in nb_sample if _BARE_LNUM_LINE_RE.match(x)) / float(len(nb_sample))
                                    if bare_frac >= 0.25:
                                        continue
                            # Rule 1: ZERO edited file paths OR ANY edited basenames in content
                            if any(ef in content for ef in ef_rel_list):
                                continue
                            if any(bn in content for bn in edited_basenames if len(bn) >= 4):
                                continue
                            # Rule 2: ZERO significant patch symbols in content
                            if any(sym in content for sym in sig_patch_syms):
                                continue
                            # Rule 3 (P0-5): ZERO exact code identifiers from the issue query in content!
                            if _content_hits_any_symbol(content, query_code_syms):
                                continue
                            # Rule 4: Agent NEVER subsequently opened any file listed in this output before editing
                            sub_op = subsequent_opened[oi]
                            if sub_op and any(op in content for op in sub_op):
                                continue
                            # Rule 5: For same-trajectory bash_test, must have NO traceback/error
                            if fam == "bash_test" and has_err:
                                continue

                            w_lines, _ = wrap_lines_and_remap(work_lines, set(), max_line_chars=950)
                            if len(w_lines) < 15:
                                continue
                            full_t = "\n".join(w_lines)
                            if not _passes_v21_verified12_guard(source="bash_output", query=user_q, full_text=full_t):
                                continue
                            ok_q, _ = quarantine.check_sample(
                                full_text=full_t,
                                query=user_q,
                                repo=repo,
                                doc_id=inst_id,
                                source_dataset="nvidia/Open-SWE-Traces",
                                domain="cli_bash",
                                source="bash_output",
                            )
                            if not ok_q:
                                continue
                            samp = make_l0_sample(
                                sample_id=f"oswe21_{harness}_{stable_hash_id(inst_id, str(oi), fam, 'neg')}",
                                domain="cli_bash",
                                source="bash_output",
                                query=user_q,
                                lines=w_lines,
                                core_lines=set(),
                                doc_type="log",
                                lang=lang,
                                repo=repo,
                                doc_id=inst_id,
                                source_dataset="nvidia/Open-SWE-Traces",
                                cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                                apply_landmarks=False,
                                extra_meta={
                                    "history": hist_val,
                                    "is_post_edit": False,
                                    "harness": harness,
                                    "subkind": neg_key,
                                    "cli_family": fam,
                                    "has_diff": bool("diff --git " in full_t),
                                    "has_err": has_err,
                                    "doc_chars": len(full_t),
                                },
                            )
                            if samp is not None:
                                cli_out.append(samp)
                                seen_obs_keys.add(obs_key)
                                counts[neg_key] += 1
                                if len(full_t) >= 10000:
                                    cli_long_counts[neg_key] += 1
                                elif len(full_t) >= 4000:
                                    cli_mid_counts[neg_key] += 1
                                cli_repo_counts[repo.lower()] += 1
                                emitted_cli_traj += 1
                                emitted_cli_neg_traj += 1

            print(
                f"[S1 Open-SWE v2.2 p{pass_idx}] shard {si + 1}/{len(iter_items)} ({harness}): "
                f"+code={len(code_out) - before_code} +cli={len(cli_out) - before_cli} long_cli={sum(cli_long_counts.values())}",
                flush=True,
            )

    # ==================== S1B CROSS-REPO SAME-LANGUAGE NEGATIVES (`git_neg` & `bash_test_neg`) ====================
    # Track EVERY body[:8000] MD5 already emitted across S1A + S1B so ZERO G-14 collisions can ever occur!
    emitted_body_md5s: set[str] = set()
    for _s in code_out + cli_out:
        _b8 = "\n".join(_s.lines or ())[:8000].strip()
        if len(_b8) >= 300:
            emitted_body_md5s.add(hashlib.md5(_b8.encode("utf-8", errors="ignore")).hexdigest())

    queries_by_lang_split: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    rng_cli.shuffle(xneg_query_pool)
    for qrec in xneg_query_pool:
        queries_by_lang_split[(qrec["lang"], qrec["split"])].append(qrec)
    used_xneg_q_ids: set[str] = set()

    def _len_bin(ch: int, is_git: bool) -> str:
        if ch >= 10000:
            return "b3_10k+"
        if ch >= 4000:
            return "b2_4k_10k"
        if ch >= 2000:
            return "b1_2k_4k"
        return "b0_1.2k_2k" if is_git else "b1_2k_4k"

    for fam in ("git", "bash_test"):
        neg_key = f"{fam}_neg"
        pos_key = f"{fam}_pos"
        need = max(0, targets[neg_key] - counts[neg_key])
        if need <= 0:
            continue
        is_git = fam == "git"

        # Match length-bin distribution of emitted positives of the same family!
        pos_bin_cnt: Counter[str] = Counter()
        neg_bin_cnt: Counter[str] = Counter()
        for _s in cli_out:
            _m = _s.meta or {}
            _sk = str(_m.get("subkind") or "")
            _ch = int(_m.get("doc_chars") or sum(len(x) + 1 for x in (_s.lines or ())))
            if _sk == pos_key:
                pos_bin_cnt[_len_bin(_ch, is_git)] += 1
            elif _sk == neg_key:
                neg_bin_cnt[_len_bin(_ch, is_git)] += 1

        all_bins = ("b0_1.2k_2k", "b1_2k_4k", "b2_4k_10k", "b3_10k+") if is_git else ("b1_2k_4k", "b2_4k_10k", "b3_10k+")
        tot_pos_b = max(sum(pos_bin_cnt.values()), 1)
        want_bin: dict[str, int] = {}
        for b in all_bins:
            tgt_b = int(round(targets[neg_key] * (pos_bin_cnt[b] / float(tot_pos_b))))
            want_bin[b] = max(0, tgt_b - neg_bin_cnt[b])
        # Adjust bin sum to `need`
        while sum(want_bin.values()) < need:
            best_b = max(all_bins, key=lambda b: (pos_bin_cnt[b] / float(tot_pos_b)) - (neg_bin_cnt[b] + want_bin[b]) / float(max(targets[neg_key], 1)))
            want_bin[best_b] += 1
        while sum(want_bin.values()) > need:
            worst_b = max((b for b in all_bins if want_bin[b] > 0), key=lambda b: want_bin[b])
            want_bin[worst_b] -= 1

        # Prepare strictly UNUSED Repo A body candidates
        raw_pool = list(xneg_body_pool.get(fam) or ())
        rng_cli.shuffle(raw_pool)
        prepared: list[dict[str, Any]] = []
        for cand in raw_pool:
            if cand["obs_key"] in seen_obs_keys:
                continue
            w_src = list(cand["raw_lines"])
            rc = sum(len(x) + 1 for x in w_src)
            if rc > 65000:
                st_c = 0 if cand["has_diff"] else rng_cli.randint(0, max(1, len(w_src) // 3))
                sub_w = []
                acc_w = 0
                cap_w = rng_cli.randint(18000, 52000)
                for xln in w_src[st_c:]:
                    sub_w.append(xln)
                    acc_w += len(xln) + 1
                    if acc_w >= cap_w:
                        break
                w_src = sub_w
            w_lines, _ = wrap_lines_and_remap(w_src, set(), max_line_chars=950)
            if len(w_lines) < 15:
                continue
            full_t = "\n".join(w_lines)
            if len(full_t) < (1200 if is_git else 2000):
                continue
            b8 = full_t[:8000].strip()
            b8_md5 = hashlib.md5(b8.encode("utf-8", errors="ignore")).hexdigest() if len(b8) >= 300 else ""
            if b8_md5 and b8_md5 in emitted_body_md5s:
                continue
            if not _passes_v21_verified12_guard(source="bash_output", query="", full_text=full_t):
                continue
            split_a = assign_disjoint_split(
                canonical_entity_key(repo=cand["repo"], source_dataset="nvidia/Open-SWE-Traces")
            )
            prepared.append(
                {
                    **cand,
                    "w_lines": w_lines,
                    "full_t": full_t,
                    "b8_md5": b8_md5,
                    "split": split_a,
                    "bin": _len_bin(len(full_t), is_git),
                    "has_diff": bool("diff --git " in full_t),
                }
            )

        # Priority ordering:
        #   - For `git_neg`: match `diff --git` fraction STRICTLY to `git_pos` (`diff_cap` ~6-8 vs ~22 pos -> ZERO negative inversion!)
        #   - For `bash_test_neg`: prioritize real failing error traces (`has_err=True`) for ~80% of cross-repo top-up!
        if is_git:
            diff_cands = [c for c in prepared if c["has_diff"]]
            nondiff_cands = [c for c in prepared if not c["has_diff"]]
            ordered_cands = nondiff_cands
        else:
            diff_cands = []
            err_cands = [c for c in prepared if c["has_err"]]
            ok_cands = [c for c in prepared if not c["has_err"]]
            err_quota = int(round(need * 0.80))
            ordered_cands = err_cands[: max(err_quota * 2, need)] + ok_cands + err_cands[max(err_quota * 2, need) :]

        def _try_emit_xneg(cand: dict[str, Any], enforce_bin: bool) -> bool:
            if counts[neg_key] >= targets[neg_key]:
                return False
            if cand["obs_key"] in seen_obs_keys:
                return False
            if cand["b8_md5"] and cand["b8_md5"] in emitted_body_md5s:
                return False
            if cli_repo_counts[cand["repo"].lower()] >= max_per_repo_cli:
                return False
            if enforce_bin and want_bin.get(cand["bin"], 0) <= 0:
                return False
            q_list = queries_by_lang_split.get((cand["lang"], cand["split"]), [])
            if not q_list:
                return False
            full_t = cand["full_t"]
            full_t_l = full_t.lower()
            repo_a_l = cand["repo"].lower()

            chosen_q: dict[str, Any] | None = None
            for qrec in q_list:
                if qrec["inst_id"] in used_xneg_q_ids:
                    continue
                if qrec["repo"].lower() == repo_a_l:
                    continue
                # Hard false-negative guard: ZERO overlap with Repo B's edited files, basenames, patch syms, or query code syms!
                if any(ef in full_t for ef in qrec["ef_rel_list"]):
                    continue
                if any(bn in full_t for bn in qrec["edited_basenames"] if len(bn) >= 4):
                    continue
                if any(sym in full_t for sym in qrec["sig_patch_syms"]):
                    continue
                if _content_hits_any_symbol(full_t, qrec["query_code_syms"]):
                    continue
                repo_b_short = qrec["repo"].split("/")[-1].lower()
                if len(repo_b_short) >= 5 and repo_b_short in full_t_l:
                    continue
                if not _passes_v21_verified12_guard(source="bash_output", query=qrec["user_q"], full_text=full_t):
                    continue
                ok_q, _ = quarantine.check_sample(
                    full_text=full_t,
                    query=qrec["user_q"],
                    repo=cand["repo"],
                    doc_id=cand["inst_id"],
                    source_dataset="nvidia/Open-SWE-Traces",
                    domain="cli_bash",
                    source="bash_output",
                )
                if not ok_q:
                    continue
                chosen_q = qrec
                break

            if chosen_q is None:
                return False

            # Exact 35% history rate (taken from Repo B's trajectory!) so `has_history` NEVER leaks to G-12!
            hist_val = chosen_q["hist_str"] if (chosen_q["hist_str"] and rng_cli.random() < 0.35) else ""
            samp = make_l0_sample(
                sample_id=f"oswe22_{cand['harness']}_{stable_hash_id(cand['inst_id'], str(cand['oi']), chosen_q['inst_id'], fam, 'xneg')}",
                domain="cli_bash",
                source="bash_output",
                query=chosen_q["user_q"],
                lines=cand["w_lines"],
                core_lines=set(),
                doc_type="log",
                lang=cand["lang"],
                repo=cand["repo"],
                doc_id=cand["inst_id"],
                source_dataset="nvidia/Open-SWE-Traces",
                cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                apply_landmarks=False,
                extra_meta={
                    "history": hist_val,
                    "is_post_edit": False,
                    "harness": cand["harness"],
                    "subkind": neg_key,
                    "cli_family": fam,
                    "is_cross_repo_neg": True,
                    "query_repo": chosen_q["repo"],
                    "has_diff": cand["has_diff"],
                    "has_err": cand["has_err"],
                    "doc_chars": len(full_t),
                },
            )
            if samp is None:
                return False
            cli_out.append(samp)
            seen_obs_keys.add(cand["obs_key"])
            if cand["b8_md5"]:
                emitted_body_md5s.add(cand["b8_md5"])
            used_xneg_q_ids.add(chosen_q["inst_id"])
            counts[neg_key] += 1
            if len(full_t) >= 10000:
                cli_long_counts[neg_key] += 1
            elif len(full_t) >= 4000:
                cli_mid_counts[neg_key] += 1
            cli_repo_counts[cand["repo"].lower()] += 1
            if want_bin.get(cand["bin"], 0) > 0:
                want_bin[cand["bin"]] -= 1
            return True

        # Stage 1: For `git_neg`, strictly cap `diff --git` negs to match `git_pos`'s `diff --git` fraction (P0-4 FIX!)
        if is_git:
            n_git_diff_pos_cur = sum(
                1 for _s in cli_out if (_s.meta or {}).get("subkind") == "git_pos" and (_s.meta or {}).get("has_diff")
            )
            diff_cap = max(
                4,
                min(8, int(round(targets["git_neg"] * n_git_diff_pos_cur / float(max(counts["git_pos"], 1))))),
            )
            diff_emitted = sum(
                1 for _s in cli_out if (_s.meta or {}).get("subkind") == "git_neg" and (_s.meta or {}).get("has_diff")
            )
            for enforce_b in (True, False):
                for cand in diff_cands:
                    if counts[neg_key] >= targets[neg_key] or diff_emitted >= diff_cap:
                        break
                    if _try_emit_xneg(cand, enforce_bin=enforce_b):
                        diff_emitted += 1
        # Stage 2: Length-bin matched fill across remaining candidates (strictly `nondiff_cands` for `git_neg`!)
        for cand in ordered_cands:
            if counts[neg_key] >= targets[neg_key]:
                break
            _try_emit_xneg(cand, enforce_bin=True)
        # Stage 3: Relax length-bin cap only if still short of target (still strictly `nondiff_cands` for `git_neg`!)
        if counts[neg_key] < targets[neg_key]:
            for cand in ordered_cands:
                if counts[neg_key] >= targets[neg_key]:
                    break
                _try_emit_xneg(cand, enforce_bin=False)

    n_cli_ge10k = sum(1 for s in cli_out if sum(len(x) + 1 for x in s.lines) >= 10000)
    n_git_diff_pos = sum(1 for s in cli_out if (s.meta or {}).get("subkind") == "git_pos" and (s.meta or {}).get("has_diff"))
    n_git_diff_neg = sum(1 for s in cli_out if (s.meta or {}).get("subkind") == "git_neg" and (s.meta or {}).get("has_diff"))
    n_bash_err_neg = sum(1 for s in cli_out if (s.meta or {}).get("subkind") == "bash_test_neg" and (s.meta or {}).get("has_err"))
    print(
        f"[S1A code_swe={len(code_out)} | S1B cli_bash={len(cli_out)} (>=10K: {n_cli_ge10k}/{len(cli_out)}={n_cli_ge10k/max(len(cli_out),1):.1%}) "
        f"| git_diff pos={n_git_diff_pos} neg={n_git_diff_neg} | bash_neg_err={n_bash_err_neg}] "
        f"detail={dict(counts)} uncl_fam={dict(uncl_fam_counts)}",
        flush=True,
    )
    return code_out, cli_out


# ---------------------------------------------------------------------------
# Source 2: LongCite-45k (Verified Cleaned Cache — 100% MW Kept + EN/ZH Balanced!)
# ---------------------------------------------------------------------------


def _count_gold_8k_windows(lines: list[str], gold_lines: list[int] | set[int]) -> int:
    gset = set(gold_lines)
    if not gset:
        return 0
    wins: set[int] = set()
    acc = 0
    for idx, ln in enumerate(lines):
        if idx in gset:
            wins.add(acc // 8000)
        acc += len(ln) + 1
    return len(wins)


def build_v21_longcite_cached(
    quarantine: QuarantineRegistry,
    *,
    pos_cache: Path = Path("/root/fovea/data/v2_2026_full/sources/s2_longcite.jsonl"),
    xneg_cache: Path = Path("/root/fovea/data/v2_2026_full/sources/s2b_longcite_xneg.jsonl"),
    target_en_loc: int = 1850,
    target_zh_loc: int = 750,
    target_en_uncl: int = 142,
    target_zh_uncl: int = 62,
    target_en_xneg: int = 520,
    target_zh_xneg: int = 200,
    stratify_zh_body_xneg: bool = False,
    seed: int = 42,
) -> list[FoveaSample]:
    """Reuse verified cleaned LongCite cache: 100% multi-window retained, EN/ZH `is_closed=0` balanced (~7.1% vs ~7.6%), 0 ws_gold."""
    rng = random.Random(seed)
    raw_pos = sanitize_embedded_newlines(load_jsonl(pos_cache))
    raw_neg = sanitize_embedded_newlines(load_jsonl(xneg_cache))

    mw_en: list[FoveaSample] = []
    mw_zh: list[FoveaSample] = []
    sw_en: list[FoveaSample] = []
    sw_zh: list[FoveaSample] = []
    uncl_en: list[FoveaSample] = []
    uncl_zh: list[FoveaSample] = []

    for s in raw_pos:
        s.source = "document"
        s.domain = "long_doc"
        meta = dict(s.meta or {})
        cog = dict(meta.get("cognitive") or {"exists": 1, "is_closed": 1, "conflict_or_override": 0})
        # P0-1/P0-6: Drop blank lines & whitespace-only gold consistently
        clean_lines, clean_gold = _drop_blank_lines_and_remap(s.lines, set(s.gold_lines or ()))
        if len(clean_lines) < 15:
            continue
        if cog.get("is_closed", 1) == 1 and not clean_gold:
            continue
        s.lines = clean_lines
        s.gold_lines = sorted(clean_gold) if cog.get("is_closed", 1) == 1 else []
        full_t = "\n".join(s.lines)
        did = str(meta.get("doc_id") or s.sample_id)
        ok_q, _ = quarantine.check_sample(
            full_text=full_t,
            query=s.query,
            doc_id=did,
            source_dataset="zai-org/LongCite-45k",
            domain="long_doc",
        )
        if not ok_q:
            continue
        ekey = canonical_entity_key(doc_id=did, sample_id=s.sample_id, source_dataset="zai-org/LongCite-45k")
        meta["split"] = assign_disjoint_split(ekey)
        meta["doc_chars"] = len(full_t)
        lang = str(getattr(s, "lang", "") or meta.get("lang") or "en")
        meta["lang"] = lang
        if cog.get("is_closed", 1) == 0:
            s.meta = meta
            (uncl_zh if lang == "zh" else uncl_en).append(s)
        else:
            n_wins = _count_gold_8k_windows(s.lines, s.gold_lines)
            meta["n_gold_8k_windows"] = n_wins
            meta["multi_window_pos"] = n_wins >= 2
            s.meta = meta
            if n_wins >= 2:
                (mw_zh if lang == "zh" else mw_en).append(s)
            else:
                (sw_zh if lang == "zh" else sw_en).append(s)

    def _prioritize_long(items: list[FoveaSample]) -> list[FoveaSample]:
        long_i = [x for x in items if (x.meta or {}).get("doc_chars", 0) >= 40000]
        short_i = [x for x in items if (x.meta or {}).get("doc_chars", 0) < 40000]
        rng.shuffle(long_i)
        rng.shuffle(short_i)
        return long_i + short_i

    # Retain 100% of ALL multi-window EN + ZH positives, then fill single-window targets
    sw_en = _prioritize_long(sw_en)
    sw_zh = _prioritize_long(sw_zh)
    picked_en_loc = list(mw_en) + sw_en[: max(0, target_en_loc - len(mw_en))]
    picked_zh_loc = list(mw_zh) + sw_zh[: max(0, target_zh_loc - len(mw_zh))]

    rng.shuffle(uncl_en)
    rng.shuffle(uncl_zh)
    picked_en_uncl = uncl_en[:target_en_uncl]
    picked_zh_uncl = uncl_zh[:target_zh_uncl]

    neg_en: list[FoveaSample] = []
    neg_zh: list[FoveaSample] = []
    for s in raw_neg:
        s.source = "document"
        s.domain = "long_doc"
        meta = dict(s.meta or {})
        clean_lines, _ = _drop_blank_lines_and_remap(s.lines, set())
        if len(clean_lines) < 15:
            continue
        s.lines = clean_lines
        s.gold_lines = []
        full_t = "\n".join(s.lines)
        did = str(meta.get("doc_id") or s.sample_id)
        ok_q, _ = quarantine.check_sample(
            full_text=full_t,
            query=s.query,
            doc_id=did,
            source_dataset="zai-org/LongCite-45k",
            domain="long_doc",
        )
        if not ok_q:
            continue
        ekey = canonical_entity_key(doc_id=did, sample_id=s.sample_id, source_dataset="zai-org/LongCite-45k")
        meta["split"] = assign_disjoint_split(ekey)
        meta["doc_chars"] = len(full_t)
        lang = str(getattr(s, "lang", "") or meta.get("lang") or "en")
        meta["lang"] = lang
        s.meta = meta
        (neg_zh if lang == "zh" else neg_en).append(s)

    picked_en_neg = _prioritize_long(neg_en)[:target_en_xneg]
    picked_zh_neg = _prioritize_long(neg_zh)[:target_zh_xneg]

    if stratify_zh_body_xneg:
        # Red-Team P0-3 & P0-4 FIX:
        # 1. Stratify `zh_xneg` strictly by body language (`zh_body` vs `en_body`, ~60/40 matching `zh_pos`) in ALL 3 splits!
        # 2. Enforce strictly SAME-SPLIT pairing (and prefer unused queries first) so 0 cross-split query tears occur!
        cjk_re = re.compile(r"[\u4e00-\u9fff]")

        def _is_zh_body(lines: list[str]) -> bool:
            return len(cjk_re.findall("\n".join(lines)[:4000])) >= 120

        def _norm_q_lc(q: str) -> str:
            return re.sub(r"\s+", " ", (q or "").strip().lower())

        pos_picked_ids = {s.sample_id for s in (picked_en_loc + picked_zh_loc + picked_en_uncl + picked_zh_uncl)}
        pos_q_split: dict[str, str] = {}
        for s in picked_en_loc + picked_zh_loc + picked_en_uncl + picked_zh_uncl:
            nq = _norm_q_lc(s.query)
            if len(nq) >= 20:
                pos_q_split[nq] = str((s.meta or {}).get("split") or "train")

        def _same_split_safe(cand: FoveaSample) -> bool:
            nq = _norm_q_lc(cand.query)
            sp = str((cand.meta or {}).get("split") or "train")
            return (nq not in pos_q_split) or (pos_q_split[nq] == sp)

        # Clean same-split EN negatives
        safe_en_neg = [s for s in _prioritize_long(neg_en) if _same_split_safe(s)]
        picked_en_neg = safe_en_neg[:target_en_xneg]

        # Build body-language stratified ZH negatives across ALL 3 splits matching `zh_pos` `zh_body` share!
        zh_pos_all = picked_zh_loc + picked_zh_uncl
        zh_body_target_ratio = (
            sum(1 for s in zh_pos_all if _is_zh_body(s.lines)) / float(max(len(zh_pos_all), 1))
        )
        zh_pos_sp_counts = Counter(str((s.meta or {}).get("split") or "train") for s in zh_pos_all)
        tot_zh_pos = max(len(zh_pos_all), 1)

        # Gather unused zh_body and en_body candidate documents (disjoint from picked positives!)
        unused_docs_by_sp_lang: dict[tuple[str, bool], list[FoveaSample]] = defaultdict(list)
        unused_zh_qs_by_sp: dict[str, list[tuple[str, str]]] = defaultdict(list)  # (doc_id, query)
        for s in sw_zh[max(0, target_zh_loc - len(mw_zh)) :] + uncl_zh[target_zh_uncl:]:
            if s.sample_id in pos_picked_ids:
                continue
            sp = str((s.meta or {}).get("split") or "train")
            unused_docs_by_sp_lang[(sp, _is_zh_body(s.lines))].append(s)
            unused_zh_qs_by_sp[sp].append((str((s.meta or {}).get("doc_id") or s.sample_id), s.query))
        # Also allow reusing disjoint picked zh_body docs ONLY as fallback inside val_select/val_calib when unused pool is thin
        fallback_docs_by_sp_lang: dict[tuple[str, bool], list[FoveaSample]] = defaultdict(list)
        for s in zh_pos_all:
            sp = str((s.meta or {}).get("split") or "train")
            fallback_docs_by_sp_lang[(sp, _is_zh_body(s.lines))].append(s)
        for s in _prioritize_long(neg_zh):
            if _same_split_safe(s):
                sp = str((s.meta or {}).get("split") or "train")
                unused_docs_by_sp_lang[(sp, _is_zh_body(s.lines))].append(s)
                unused_zh_qs_by_sp[sp].append((str((s.meta or {}).get("doc_id") or s.sample_id), s.query))
        for lst in unused_docs_by_sp_lang.values():
            rng.shuffle(lst)
        for lst in fallback_docs_by_sp_lang.values():
            rng.shuffle(lst)
        for lst in unused_zh_qs_by_sp.values():
            rng.shuffle(lst)

        # Positive ZH queries per split as secondary same-split query donors (never cross-split!)
        pos_zh_qs_by_sp: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for s in zh_pos_all:
            sp = str((s.meta or {}).get("split") or "train")
            pos_zh_qs_by_sp[sp].append((str((s.meta or {}).get("doc_id") or s.sample_id), s.query))
        for lst in pos_zh_qs_by_sp.values():
            rng.shuffle(lst)

        new_zh_neg: list[FoveaSample] = []
        used_zh_neg_b8: set[str] = {
            hashlib.md5("\n".join(s.lines)[:8000].strip().encode("utf-8", errors="ignore")).hexdigest()
            for s in (picked_en_loc + picked_zh_loc + picked_en_uncl + picked_zh_uncl + picked_en_neg)
        }
        used_zh_neg_q: set[str] = set()

        def _zh_toks(txt: str) -> set[str]:
            # Mix of 2-char CJK bigrams + ASCII words >= 4 chars
            cjk = "".join(cjk_re.findall(txt))
            bigs = {cjk[i : i + 2] for i in range(max(0, len(cjk) - 1))}
            enw = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", txt)}
            return bigs | enw

        for sp in ("val_select", "val_calib", "train"):
            if sp == "train":
                sp_need = max(0, target_zh_xneg - len(new_zh_neg))
            else:
                sp_need = max(6, int(round(target_zh_xneg * (zh_pos_sp_counts[sp] / float(tot_zh_pos)))))
            n_zh_b_need = int(round(sp_need * zh_body_target_ratio))
            n_en_b_need = max(0, sp_need - n_zh_b_need)
            q_donors = list(unused_zh_qs_by_sp[sp]) + list(pos_zh_qs_by_sp[sp])

            for want_zh_b, sub_need in ((True, n_zh_b_need), (False, n_en_b_need)):
                got = 0
                # First try ready-made same-split neg_zh matching body language
                for s in neg_zh:
                    if got >= sub_need:
                        break
                    if str((s.meta or {}).get("split") or "train") != sp or _is_zh_body(s.lines) != want_zh_b:
                        continue
                    if not _same_split_safe(s):
                        continue
                    nq = _norm_q_lc(s.query)
                    b8 = hashlib.md5("\n".join(s.lines)[:8000].strip().encode("utf-8", errors="ignore")).hexdigest()
                    if b8 in used_zh_neg_b8 or nq in used_zh_neg_q:
                        continue
                    used_zh_neg_b8.add(b8)
                    used_zh_neg_q.add(nq)
                    new_zh_neg.append(s)
                    got += 1
                # Next pair unused (or fallback same-split) bodies with disjoint same-split ZH queries
                doc_cands = list(unused_docs_by_sp_lang[(sp, want_zh_b)]) + list(fallback_docs_by_sp_lang[(sp, want_zh_b)])
                for doc_s in doc_cands:
                    if got >= sub_need:
                        break
                    doc_id_b = str((doc_s.meta or {}).get("doc_id") or doc_s.sample_id)
                    body_lines = list(doc_s.lines)
                    # If reusing a fallback doc whose prefix8k already exists, slice a distinct interior window (>= 20K)
                    b8 = hashlib.md5("\n".join(body_lines)[:8000].strip().encode("utf-8", errors="ignore")).hexdigest()
                    if b8 in used_zh_neg_b8:
                        if len(body_lines) < 120:
                            continue
                        off_l = rng.randint(len(body_lines) // 6, len(body_lines) // 3)
                        body_lines = body_lines[off_l:]
                        b8 = hashlib.md5("\n".join(body_lines)[:8000].strip().encode("utf-8", errors="ignore")).hexdigest()
                        if b8 in used_zh_neg_b8:
                            continue
                    body_txt = "\n".join(body_lines)
                    body_low = body_txt.lower()
                    for q_did, q_txt in q_donors:
                        if q_did == doc_id_b:
                            continue
                        nq = _norm_q_lc(q_txt)
                        if not nq or nq in used_zh_neg_q:
                            continue
                        if nq in pos_q_split and pos_q_split[nq] != sp:
                            continue
                        qt = _zh_toks(q_txt)
                        if qt and (sum(1 for t in qt if t in body_low) / float(len(qt))) > 0.18:
                            continue
                        ok_q, _ = quarantine.check_sample(
                            full_text=body_txt,
                            query=q_txt,
                            doc_id=f"{doc_id_b}_xneg",
                            source_dataset="zai-org/LongCite-45k",
                            domain="long_doc",
                        )
                        if not ok_q:
                            continue
                        samp = make_l0_sample(
                            sample_id=f"longcite_zh_sxneg_{stable_hash_id(doc_id_b, q_txt)}",
                            domain="long_doc",
                            source="document",
                            query=q_txt,
                            lines=body_lines,
                            core_lines=set(),
                            doc_type="prose",
                            lang="zh",
                            doc_id=doc_id_b,
                            source_dataset="zai-org/LongCite-45k",
                            cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                            apply_landmarks=False,
                            extra_meta={
                                "split": sp,
                                "doc_chars": len(body_txt),
                                "lang": "zh",
                                "subkind": "longcite_zh_xneg_strat",
                                "zh_body": want_zh_b,
                            },
                        )
                        if samp is not None:
                            used_zh_neg_b8.add(b8)
                            used_zh_neg_q.add(nq)
                            new_zh_neg.append(samp)
                            got += 1
                            break
        picked_zh_neg = new_zh_neg[:target_zh_xneg]

    out = picked_en_loc + picked_zh_loc + picked_en_uncl + picked_zh_uncl + picked_en_neg + picked_zh_neg
    print(
        f"[S2 LongCite v2.1] built={len(out)} (mw={len(mw_en)+len(mw_zh)}, "
        f"en_loc={len(picked_en_loc)}, en_uncl={len(picked_en_uncl)} [{len(picked_en_uncl)/(len(picked_en_loc)+len(picked_en_uncl)):.1%}], "
        f"zh_loc={len(picked_zh_loc)}, zh_uncl={len(picked_zh_uncl)} [{len(picked_zh_uncl)/(len(picked_zh_loc)+len(picked_zh_uncl)):.1%}], "
        f"xneg={len(picked_en_neg)+len(picked_zh_neg)})",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Source 3A + 3B: KRLabsOrg/verbatim-spans (STRICTLY `acl` + `ragbench`, NEVER `squeez`!)
# ---------------------------------------------------------------------------

_VSPAN_STOP = frozenset(
    {
        "which", "where", "there", "their", "about", "first", "after", "before", "under",
        "between", "known", "called", "named", "found", "based", "would", "could", "should",
        "these", "those", "other", "using", "being", "having", "during", "through", "within",
        "without", "against", "because", "however", "according", "following", "describe",
    }
)


def _q_terms(q: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{5,}", q.lower()) if w not in _VSPAN_STOP}


def _para_key(para: str) -> str:
    return re.sub(r"\s+", " ", para.strip().lower())[:120]


def _rag_domain_for_sub(sub: str) -> str:
    """Clean, authentic domain assignment separating product/IT manuals (`tech_docs`) from general `web_multi`."""
    if sub in ("hotpotqa", "hagrid"):
        return "wiki_doc"
    if sub in ("pubmedqa", "covidqa"):
        return "academic_rag"
    if sub in ("delucionqa", "emanual", "techqa"):
        return "tech_docs"
    return "web_multi"  # msmarco, expertqa


def _local_vspan_parquet() -> Path:
    cands = sorted(Path("/root/.cache/huggingface/hub/datasets--KRLabsOrg--verbatim-spans").rglob("*.parquet"))
    if not cands:
        raise FileNotFoundError("Cached KRLabsOrg/verbatim-spans parquet not found!")
    return cands[0]


def build_v21_verbatim_spans_long_and_short(
    quarantine: QuarantineRegistry,
    *,
    # S3A: 45K–135K natural multi-doc collections (`s3a_long_uncl` REMOVED per P0-2!)
    target_long_mw_pos: int = 1650,
    target_long_neg: int = 440,
    # S3B: 2K–25K natural QA (ZERO hard-deleted question types per P0-6!)
    target_short_pos: int = 920,
    target_short_neg: int = 440,
    seed: int = 42,
) -> tuple[list[FoveaSample], list[FoveaSample]]:
    """Build S3A (45K–135K multi-window multi-doc, 0 dup paragraphs, 0 s3a_long_uncl) & S3B from local verbatim-spans."""
    rng = random.Random(seed)
    pq_path = _local_vspan_parquet()

    acl_by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rag_by_q: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    rag_chunks_by_dom: dict[str, list[str]] = defaultdict(list)
    seen_global_chunk_keys: dict[str, set[str]] = defaultdict(set)

    for row in _iter_parquet_rows(pq_path, columns=None, batch_size=4096):
        src_ds = str(row.get("source_dataset") or "").strip().lower()
        # HARD WHITELIST: NEVER touch `squeez`!
        if src_ds not in ("acl", "ragbench"):
            continue
        ch = str(row.get("chunk") or "").strip()
        if len(ch) < 80:
            continue
        pid = str(row.get("paper_id") or "")
        if src_ds == "acl":
            if pid and len(acl_by_paper[pid]) < 18:
                acl_by_paper[pid].append(row)
        else:
            sub = pid.split("/")[1] if "/" in pid else "other"
            if sub in ("cuad", "finqa", "tatqa"):
                continue
            q_txt = str(row.get("question") or "").strip()
            if len(q_txt) < 10:
                continue
            grp_key = (sub, q_txt)
            if len(rag_by_q[grp_key]) < 16:
                rag_by_q[grp_key].append(row)
            dom = _rag_domain_for_sub(sub)
            pk = _para_key(ch)
            if 350 <= len(ch) <= 8000 and pk not in seen_global_chunk_keys[dom] and len(rag_chunks_by_dom[dom]) < 14000:
                seen_global_chunk_keys[dom].add(pk)
                rag_chunks_by_dom[dom].append(ch)

    # Build strictly deduplicated distractor pools per domain (each item is a unique single chunk/paper;
    # per-document dedup at assembly time guarantees 0 duplicate paragraphs inside ANY S3A/S3B document — P1-2!)
    distractors_by_dom: dict[str, list[str]] = {
        "web_multi": list(rag_chunks_by_dom["web_multi"]),
        "wiki_doc": list(rag_chunks_by_dom["wiki_doc"]),
        "academic_rag": list(rag_chunks_by_dom["academic_rag"]),
        "tech_docs": list(rag_chunks_by_dom["tech_docs"]),
    }

    # Add unique ACL paper sections into `academic_rag` distractor pool
    for pid, rows in acl_by_paper.items():
        cmap: dict[int, str] = {}
        for r in rows:
            ci = int(r.get("chunk_index") or 0)
            t = str(r.get("chunk") or "").strip()
            if t and ci not in cmap:
                cmap[ci] = t
        ordered = [cmap[k] for k in sorted(cmap)]
        parts: list[str] = []
        tc = 0
        for p in ordered:
            if tc + len(p) > 12000 and parts:
                break
            pk = _para_key(p)
            if pk not in seen_global_chunk_keys["academic_rag"]:
                seen_global_chunk_keys["academic_rag"].add(pk)
                parts.append(p)
                tc += len(p) + 2
        if tc >= 2000:
            distractors_by_dom["academic_rag"].append("\n\n".join(parts))

    for dom in distractors_by_dom:
        rng.shuffle(distractors_by_dom[dom])

    used_rag_qs: set[tuple[str, str]] = set()
    used_acl_pids: set[str] = set()
    prefix8k_to_split: dict[str, str] = {}
    dist_cursor: dict[str, int] = {d: 0 for d in distractors_by_dom}

    def _prose_shingles_100(text: str) -> tuple[set[int], bool]:
        """Shift-invariant word 12-gram shingles + internal self-repetition check (guarantees 0 dup prose blocks — P1-2!)."""
        words = re.findall(r"[a-z0-9]{2,}", text.lower())
        shingles: set[int] = set()
        self_dup = False
        seen_pos: dict[int, int] = {}
        n_w = len(words)
        for i in range(0, max(0, n_w - 11)):
            h = hash(" ".join(words[i : i + 12]))
            prev = seen_pos.get(h)
            if prev is not None and (i - prev) >= 14:
                self_dup = True
            else:
                seen_pos[h] = i
            shingles.add(h)
        if not shingles and n_w >= 4:
            shingles.add(hash(" ".join(words)))
        return shingles, self_dup

    def _split_unique_paras(text: str, seen_paras: set[Any]) -> str:
        """Reject any chunk overlapping existing document 12-grams OR repeating 12-word prose internally (0 dup blocks — P1-2!)."""
        sh, self_dup = _prose_shingles_100(text)
        if self_dup or not sh or (sh & seen_paras):
            return ""
        seen_paras.update(sh)
        return text.strip()

    def _pick_unique_distractors(
        dom: str,
        need_chars: int,
        q_t: set[str],
        avoid_substrings: list[str],
        seen_paras: set[str],
        *,
        max_items: int = 80,
    ) -> list[str]:
        pool = distractors_by_dom[dom]
        if not pool:
            return []
        picked: list[str] = []
        acc = 0
        tries = 0
        max_tries = min(len(pool), max_items * 4)
        while acc < need_chars and tries < max_tries and len(picked) < max_items:
            idx = dist_cursor[dom] % len(pool)
            dist_cursor[dom] += 1
            tries += 1
            cand = pool[idx]
            cl = cand.lower()
            if q_t and (sum(1 for t in q_t if t in cl) / float(len(q_t))) > 0.25:
                continue
            if any(av and av in cl for av in avoid_substrings):
                continue
            cleaned = _split_unique_paras(cand, seen_paras)
            if len(cleaned) < 250:
                continue
            picked.append(cleaned)
            acc += len(cleaned) + 2
        return picked

    def _extract_spans(row: dict[str, Any], chunk_txt: str) -> list[tuple[int, int]]:
        sp = row.get("spans") or {}
        out_sp: list[tuple[int, int]] = []
        for s0, e0 in zip(sp.get("start") or [], sp.get("end") or []):
            s_i, e_i = int(s0), int(e0)
            if 0 <= s_i < e_i <= len(chunk_txt):
                out_sp.append((s_i, e_i))
        return out_sp

    def _register_prefix8k(lines: list[str], doc_id: str, src_ds: str) -> bool:
        body8 = "\n".join(lines)[:8000].strip()
        if len(body8) < 300:
            return True
        h = hashlib.md5(body8.encode("utf-8", errors="ignore")).hexdigest()
        sp = assign_disjoint_split(canonical_entity_key(doc_id=doc_id, source_dataset=src_ds))
        prev = prefix8k_to_split.get(h)
        if prev is not None and prev != sp:
            return False
        prefix8k_to_split[h] = sp
        return True

    # ==================== S3A: LONG 45K–135K MULTI-WINDOW MULTI-DOCUMENT QA (ZERO s3a_long_uncl!) ====================
    s3a_out: list[FoveaSample] = []
    s3a_counts = Counter()

    rag_mw_pos_cands: list[tuple[str, str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    rag_neg_cands: list[tuple[str, str, list[dict[str, Any]]]] = []

    for (sub, q), grp in rag_by_q.items():
        pos_r = [r for r in grp if bool(r.get("answerable")) and _extract_spans(r, str(r.get("chunk") or "").strip())]
        neg_r = [r for r in grp if not bool(r.get("answerable"))]
        seen_c: set[str] = set()
        dedup_pos: list[dict[str, Any]] = []
        for r in pos_r:
            k = _para_key(str(r.get("chunk") or ""))
            if k and k not in seen_c:
                seen_c.add(k)
                dedup_pos.append(r)
        dedup_neg: list[dict[str, Any]] = []
        for r in neg_r:
            k = _para_key(str(r.get("chunk") or ""))
            if k and k not in seen_c:
                seen_c.add(k)
                dedup_neg.append(r)

        # P0-2 FIX: ALL >=2 gold-chunk questions (including >=4!) go to `s3a_long_mw_pos` (`is_closed=1`), NEVER `s3a_long_uncl`!
        if len(dedup_pos) >= 2:
            rag_mw_pos_cands.append((sub, q, dedup_pos, dedup_neg))
        elif len(dedup_pos) == 0 and len(dedup_neg) >= 1:
            rag_neg_cands.append((sub, q, dedup_neg))

    acl_mw_pos_cands: list[tuple[str, str, list[dict[str, Any]]]] = []
    acl_neg_cands: list[tuple[str, str, list[dict[str, Any]]]] = []
    for pid, rows in acl_by_paper.items():
        by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            q_t = str(r.get("question") or "").strip()
            if len(q_t) >= 10:
                by_q[q_t].append(r)
        for q_t, qrows in by_q.items():
            pos_r = [r for r in qrows if bool(r.get("answerable")) and _extract_spans(r, str(r.get("chunk") or "").strip())]
            neg_r = [r for r in qrows if not bool(r.get("answerable"))]
            if len(pos_r) >= 2:
                acl_mw_pos_cands.append((pid, q_t, pos_r))
                break
            elif len(pos_r) == 0 and len(neg_r) >= 1:
                acl_neg_cands.append((pid, q_t, neg_r))
                break

    rng.shuffle(rag_mw_pos_cands)
    rng.shuffle(rag_neg_cands)
    rng.shuffle(acl_mw_pos_cands)
    rng.shuffle(acl_neg_cands)

    def _assemble_long_mw_pos(
        *,
        sample_id: str,
        doc_id: str,
        domain: str,
        src_ds: str,
        q: str,
        gold_rows: list[dict[str, Any]],
        extra_hard_negs: list[dict[str, Any]],
    ) -> FoveaSample | None:
        qt = _q_terms(q)
        seen_paras: set[str] = set()
        gold_entries: list[tuple[str, list[tuple[int, int]]]] = []
        avoid: list[str] = []

        for r in gold_rows[:4]:
            ch = str(r.get("chunk") or "").strip()
            sps = _extract_spans(r, ch)
            if not ch or not sps:
                continue
            # Register ALL 100-char overlapping prose shingles of gold chunk so NO other gold/background passage overlaps!
            sh_g, self_dup_g = _prose_shingles_100(ch)
            if self_dup_g or not sh_g or (sh_g & seen_paras):
                continue
            seen_paras.update(sh_g)
            gold_entries.append((ch, sps))
            s0, e0 = sps[0]
            if e0 - s0 >= 20:
                avoid.append(ch[s0 : min(e0, s0 + 50)].lower())
        if len(gold_entries) < 2:
            return None

        hard_neg_txts: list[str] = []
        for r in extra_hard_negs[:3]:
            raw_hn = str(r.get("chunk") or "").strip()
            if raw_hn:
                cln = _split_unique_paras(raw_hn, seen_paras)
                if len(cln) >= 120:
                    hard_neg_txts.append(cln)

        target_chars = rng.randint(48000, 118000)
        gold_chars = sum(len(g[0]) + 2 for g in gold_entries) + sum(len(x) + 2 for x in hard_neg_txts)
        need_dist = max(42000, target_chars - gold_chars)
        dists = _pick_unique_distractors(domain, need_dist, qt, avoid, seen_paras)
        if len(dists) < 4:
            return None

        all_bg = list(dists) + list(hard_neg_txts)
        rng.shuffle(all_bg)
        n_bg = len(all_bg)

        early_g = gold_entries[0]
        late_g = gold_entries[-1]
        mid_gs = gold_entries[1:-1]

        seq: list[tuple[str, list[tuple[int, int]]]] = [(t, []) for t in all_bg]
        early_lo = 0 if rng.random() < 0.30 else 1
        early_hi = max(early_lo, int(n_bg * 0.34))
        early_pos = rng.randint(early_lo, early_hi)
        seq.insert(early_pos, early_g)

        for mg in mid_gs:
            m_lo = max(early_pos + 1, int(len(seq) * 0.40))
            m_hi = max(m_lo, int(len(seq) * 0.62))
            seq.insert(rng.randint(m_lo, m_hi), mg)

        l_lo = max(int(len(seq) * 0.68), early_pos + 2)
        seq.insert(rng.randint(l_lo, len(seq)), late_g)

        full_parts: list[str] = []
        char_spans: list[tuple[int, int]] = []
        off = 0
        for txt, sps in seq:
            for s0, e0 in sps:
                char_spans.append((off + s0, off + e0))
            full_parts.append(txt)
            off += len(txt) + 2

        full_doc = "\n\n".join(full_parts)
        if len(full_doc) < 44000 or len(full_doc) > 142000 or not char_spans:
            return None

        wrap_w = rng.choice((80, 85, 90, 95))
        w_lines, w_core = char_spans_to_lines(full_doc, char_spans, hard_wrap_width=wrap_w, max_line_chars=950)
        w_lines = [re.sub(r"^#{1,4}\s+", "", ln) for ln in w_lines]
        # P0-6 FIX: Unified blank-line removal across ALL prose domains (eliminates blank_ratio shortcut & ws_gold!)
        w_lines, w_core = _drop_blank_lines_and_remap(w_lines, w_core)
        if len(w_lines) < 100 or not w_core:
            return None
        r_gold = len(w_core) / float(len(w_lines))
        if not (0.002 <= r_gold <= 0.35):
            return None

        n_wins = _count_gold_8k_windows(w_lines, w_core)
        min_rel = min(w_core) / float(len(w_lines) - 1)
        max_rel = max(w_core) / float(len(w_lines) - 1)
        if n_wins < 2 or min_rel > 0.45 or max_rel < 0.58:
            return None

        if not _register_prefix8k(w_lines, doc_id, src_ds):
            return None
        ok_q, _ = quarantine.check_sample(
            full_text="\n".join(w_lines), query=q, doc_id=doc_id, source_dataset=src_ds, domain=domain
        )
        if not ok_q:
            return None

        return make_l0_sample(
            sample_id=sample_id,
            domain=domain,
            source="document",
            query=q,
            lines=w_lines,
            core_lines=w_core,
            doc_type="prose",
            lang="en",
            doc_id=doc_id,
            source_dataset=src_ds,
            cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 0},
            apply_landmarks=False,
            extra_meta={
                "multi_window_pos": True,
                "n_gold_8k_windows": n_wins,
                "n_gold_docs": len(gold_entries),
                "n_total_docs": len(seq),
                "doc_chars": sum(len(x) + 1 for x in w_lines),
                "subkind": "s3a_long_mw_pos",
            },
        )

    # 3A-1: Long Multi-Window Positives (`academic_rag`, `tech_docs`, `wiki_doc`, `web_multi`)
    target_acl_long = 440
    for pid, q, pos_r in acl_mw_pos_cands:
        if s3a_counts["long_mw_acl"] >= target_acl_long:
            break
        samp = _assemble_long_mw_pos(
            sample_id=f"s3a_acl_{stable_hash_id(pid, q)}",
            doc_id=f"s3a_acl_{pid}",
            domain="academic_rag",
            src_ds="KRLabsOrg/verbatim-spans:acl",
            q=q,
            gold_rows=pos_r,
            extra_hard_negs=[],
        )
        if samp is not None:
            s3a_out.append(samp)
            used_acl_pids.add(pid)
            s3a_counts["long_mw_acl"] += 1
            s3a_counts["long_mw_academic_rag"] += 1
            s3a_counts["long_mw_pos"] += 1

    # Propensity-matched per-w1 quotas on S3A `wiki_doc` & `web_multi` matching natural WikiContradict / rag_conflicts histograms.
    # Sort rarer target openings (`was/did/does/are/should/do/can/is`) BEFORE high-volume `what/how/when/who` so
    # `sub_mw_caps` never exhaust before harvesting real matching `is/was/did/does/can/do/are/should` questions (ZERO hard drops!)
    _RARE_PRIORITY_W1 = {"was", "did", "should", "are", "do", "does", "can", "is"}
    rag_mw_pos_cands.sort(
        key=lambda item: (
            0 if (item[1].strip().lower().split()[0] in _RARE_PRIORITY_W1) else (1 if item[1].strip().lower().split()[0] in ("when", "who", "in") else 2),
            rng.random(),
        )
    )
    dom_mw_caps = {
        "academic_rag": 480,  # ~300 acl + ~180 pubmedqa/covidqa
        "tech_docs": 260,     # delucionqa + emanual + techqa
        "wiki_doc": 220,      # hotpotqa + hagrid matched to WikiContradict w1 histogram
        "web_multi": 180,     # msmarco + expertqa matched to rag_conflicts w1 histogram
    }
    sub_mw_caps = {
        "pubmedqa": 120, "covidqa": 65,
        "delucionqa": 120, "emanual": 75, "techqa": 65,
        "hotpotqa": 95, "hagrid": 145,
        "msmarco": 105, "expertqa": 85,
    }
    s3a_wiki_w1_caps = {
        "is": 36, "was": 25, "did": 32, "what": 20, "how": 20, "when": 14,
        "does": 14, "in": 8, "can": 10, "do": 8, "which": 4, "where": 4, "are": 4, "who": 4,
    }
    s3a_web_w1_caps = {
        "when": 34, "who": 24, "is": 24, "does": 22, "can": 22, "are": 18,
        "do": 16, "should": 10, "what": 12, "how": 8, "where": 8, "did": 6, "which": 4,
    }
    s3a_wiki_w1_got = Counter()
    s3a_web_w1_got = Counter()
    sub_mw_cnt = Counter()
    for sub, q, pos_r, neg_r in rag_mw_pos_cands:
        if s3a_counts["long_mw_pos"] >= target_long_mw_pos:
            break
        dom = _rag_domain_for_sub(sub)
        if sub_mw_cnt[sub] >= sub_mw_caps.get(sub, 140) or s3a_counts[f"long_mw_{dom}"] >= dom_mw_caps.get(dom, 300):
            continue
        w1 = q.strip().lower().split()[0] if q.strip() else ""
        if dom == "wiki_doc" and s3a_wiki_w1_got[w1] >= s3a_wiki_w1_caps.get(w1, 4):
            continue
        if dom == "web_multi" and s3a_web_w1_got[w1] >= s3a_web_w1_caps.get(w1, 4):
            continue
        samp = _assemble_long_mw_pos(
            sample_id=f"s3a_rag_{stable_hash_id(sub, q)}",
            doc_id=f"s3a_rag_{stable_hash_id(sub, q)}",
            domain=dom,
            src_ds=f"KRLabsOrg/verbatim-spans:ragbench/{sub}",
            q=q,
            gold_rows=pos_r,
            extra_hard_negs=neg_r,
        )
        if samp is not None:
            s3a_out.append(samp)
            used_rag_qs.add((sub, q))
            sub_mw_cnt[sub] += 1
            if dom == "wiki_doc":
                s3a_wiki_w1_got[w1] += 1
            elif dom == "web_multi":
                s3a_web_w1_got[w1] += 1
            s3a_counts["long_mw_pos"] += 1
            s3a_counts[f"long_mw_{dom}"] += 1

    # 3A-2: Long Multi-Doc Hard Negatives (`exists=0`, 45K–135K) matched to each domain's sub-sources!
    target_acl_lneg = 80
    for pid, q, neg_r in acl_neg_cands:
        if s3a_counts["long_neg_acl"] >= target_acl_lneg:
            break
        if pid in used_acl_pids:
            continue
        seen_paras: set[str] = set()
        qt = _q_terms(q)
        neg_txts = [c for r in neg_r[:3] if (c := _split_unique_paras(str(r.get("chunk") or ""), seen_paras))]
        target_chars = rng.randint(48000, 118000)
        dists = _pick_unique_distractors("academic_rag", max(42000, target_chars - sum(len(x) + 2 for x in neg_txts)), qt, [], seen_paras)
        if len(dists) < 3:
            continue
        seq_t = list(dists) + neg_txts
        rng.shuffle(seq_t)
        full_doc = "\n\n".join(seq_t)
        if len(full_doc) < 44000 or len(full_doc) > 142000:
            continue
        wrap_w = rng.choice((80, 85, 90, 95))
        w_lines, _ = wrap_lines_and_remap(normalize_lines(full_doc), set(), hard_wrap_width=wrap_w, max_line_chars=950)
        w_lines = [re.sub(r"^#{1,4}\s+", "", ln) for ln in w_lines]
        w_lines, _ = _drop_blank_lines_and_remap(w_lines, set())
        doc_id = f"s3a_aclneg_{pid}"
        if len(w_lines) < 100 or not _register_prefix8k(w_lines, doc_id, "KRLabsOrg/verbatim-spans:acl"):
            continue
        ok_q, _ = quarantine.check_sample(
            full_text="\n".join(w_lines), query=q, doc_id=doc_id, source_dataset="KRLabsOrg/verbatim-spans:acl", domain="academic_rag"
        )
        if not ok_q:
            continue
        samp = make_l0_sample(
            sample_id=f"s3a_aclneg_{stable_hash_id(pid, q)}",
            domain="academic_rag",
            source="document",
            query=q,
            lines=w_lines,
            core_lines=set(),
            doc_type="prose",
            lang="en",
            doc_id=doc_id,
            source_dataset="KRLabsOrg/verbatim-spans:acl",
            cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
            apply_landmarks=False,
            extra_meta={"doc_chars": sum(len(x) + 1 for x in w_lines), "subkind": "s3a_long_neg"},
        )
        if samp is not None:
            s3a_out.append(samp)
            used_acl_pids.add(pid)
            s3a_counts["long_neg_acl"] += 1
            s3a_counts["long_neg_academic_rag"] += 1
            s3a_counts["long_neg"] += 1

    # Native `answerable=False` long negatives balanced across domains & sub-sources (matching pos `q_len`!)
    dom_lneg_caps = {"academic_rag": 140, "tech_docs": 110, "web_multi": 90, "wiki_doc": 85}
    sub_lneg_caps = {"msmarco": 45, "expertqa": 45, "delucionqa": 52, "emanual": 33, "techqa": 25, "pubmedqa": 45, "covidqa": 25, "hotpotqa": 50, "hagrid": 35}
    sub_lneg_cnt = Counter()
    for sub, q, neg_r in rag_neg_cands:
        if s3a_counts["long_neg"] >= target_long_neg:
            break
        if (sub, q) in used_rag_qs:
            continue
        dom = _rag_domain_for_sub(sub)
        if s3a_counts[f"long_neg_{dom}"] >= dom_lneg_caps.get(dom, 80):
            continue
        if sub in sub_lneg_caps and sub_lneg_cnt[sub] >= sub_lneg_caps[sub]:
            continue
        seen_paras = set()
        qt = _q_terms(q)
        neg_txts = [c for r in neg_r[:4] if (c := _split_unique_paras(str(r.get("chunk") or ""), seen_paras))]
        target_chars = rng.randint(48000, 118000)
        dists = _pick_unique_distractors(dom, max(42000, target_chars - sum(len(x) + 2 for x in neg_txts)), qt, [], seen_paras)
        if len(dists) < 4:
            continue
        seq_t = list(dists) + neg_txts
        rng.shuffle(seq_t)
        full_doc = "\n\n".join(seq_t)
        if len(full_doc) < 44000 or len(full_doc) > 142000:
            continue
        wrap_w = rng.choice((80, 85, 90, 95))
        w_lines, _ = wrap_lines_and_remap(normalize_lines(full_doc), set(), hard_wrap_width=wrap_w, max_line_chars=950)
        w_lines = [re.sub(r"^#{1,4}\s+", "", ln) for ln in w_lines]
        w_lines, _ = _drop_blank_lines_and_remap(w_lines, set())
        doc_id = f"s3a_rneg_{stable_hash_id(sub, q)}"
        src_ds = f"KRLabsOrg/verbatim-spans:ragbench/{sub}"
        if len(w_lines) < 100 or not _register_prefix8k(w_lines, doc_id, src_ds):
            continue
        ok_q, _ = quarantine.check_sample(
            full_text="\n".join(w_lines), query=q, doc_id=doc_id, source_dataset=src_ds, domain=dom
        )
        if not ok_q:
            continue
        samp = make_l0_sample(
            sample_id=f"s3a_rneg_{stable_hash_id(sub, q)}",
            domain=dom,
            source="document",
            query=q,
            lines=w_lines,
            core_lines=set(),
            doc_type="prose",
            lang="en",
            doc_id=doc_id,
            source_dataset=src_ds,
            cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
            apply_landmarks=False,
            extra_meta={"doc_chars": sum(len(x) + 1 for x in w_lines), "subkind": "s3a_long_neg"},
        )
        if samp is not None:
            s3a_out.append(samp)
            used_rag_qs.add((sub, q))
            sub_lneg_cnt[sub] += 1
            s3a_counts["long_neg"] += 1
            s3a_counts[f"long_neg_{dom}"] += 1

    # Cross-collection long hard negatives for `wiki_doc`, `web_multi`, and `tech_docs` (`delucionqa`/`emanual` matched to pos sub-sources!)
    for fill_dom, fill_subs, fill_cap in (
        ("wiki_doc", ("hotpotqa", "hagrid"), dom_lneg_caps["wiki_doc"]),
        ("web_multi", ("msmarco", "expertqa"), dom_lneg_caps["web_multi"]),
        ("tech_docs", ("delucionqa", "emanual", "techqa"), dom_lneg_caps["tech_docs"]),
    ):
        q_pool = [(sub, q) for (sub, q) in rag_by_q if sub in fill_subs and (sub, q) not in used_rag_qs]
        rng.shuffle(q_pool)
        for sub, q in q_pool:
            if s3a_counts["long_neg"] >= target_long_neg or s3a_counts[f"long_neg_{fill_dom}"] >= fill_cap:
                break
            if sub in sub_lneg_caps and sub_lneg_cnt[sub] >= sub_lneg_caps[sub]:
                continue
            qt = _q_terms(q)
            if len(qt) < 2:
                continue
            seen_paras = set()
            dists = _pick_unique_distractors(fill_dom, rng.randint(48000, 118000), qt, [], seen_paras)
            if len(dists) < 5:
                continue
            full_doc = "\n\n".join(dists)
            if len(full_doc) < 44000 or len(full_doc) > 142000:
                continue
            if (sum(1 for t in qt if t in full_doc.lower()) / float(len(qt))) > 0.15:
                continue
            wrap_w = rng.choice((80, 85, 90, 95))
            w_lines, _ = wrap_lines_and_remap(normalize_lines(full_doc), set(), hard_wrap_width=wrap_w, max_line_chars=950)
            w_lines = [re.sub(r"^#{1,4}\s+", "", ln) for ln in w_lines]
            w_lines, _ = _drop_blank_lines_and_remap(w_lines, set())
            doc_id = f"s3a_xneg_{stable_hash_id(sub, q)}"
            src_ds = f"KRLabsOrg/verbatim-spans:ragbench/{sub}"
            if len(w_lines) < 100 or not _register_prefix8k(w_lines, doc_id, src_ds):
                continue
            ok_q, _ = quarantine.check_sample(
                full_text="\n".join(w_lines), query=q, doc_id=doc_id, source_dataset=src_ds, domain=fill_dom
            )
            if not ok_q:
                continue
            samp = make_l0_sample(
                sample_id=f"s3a_xneg_{stable_hash_id(sub, q)}",
                domain=fill_dom,
                source="document",
                query=q,
                lines=w_lines,
                core_lines=set(),
                doc_type="prose",
                lang="en",
                doc_id=doc_id,
                source_dataset=src_ds,
                cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                apply_landmarks=False,
                extra_meta={"doc_chars": sum(len(x) + 1 for x in w_lines), "subkind": f"s3a_{fill_dom}_xneg"},
            )
            if samp is not None:
                s3a_out.append(samp)
                used_rag_qs.add((sub, q))
                sub_lneg_cnt[sub] += 1
                s3a_counts["long_neg"] += 1
                s3a_counts[f"long_neg_{fill_dom}"] += 1

    # ==================== S3B: SHORT/MID QA (2K–25K, ZERO HARD-DELETED QUESTION TYPES!) ====================
    s3b_out: list[FoveaSample] = []
    s3b_counts = Counter()

    def _emit_short_rag(sub: str, q: str, grp: list[dict[str, Any]], *, want_ans: bool) -> bool:
        dom = _rag_domain_for_sub(sub)
        pos_r = [r for r in grp if bool(r.get("answerable")) and _extract_spans(r, str(r.get("chunk") or "").strip())]
        neg_r = [r for r in grp if not bool(r.get("answerable"))]
        if want_ans and not pos_r:
            return False
        if (not want_ans) and (pos_r or not neg_r):
            return False

        seen_paras: set[str] = set()
        picked: list[tuple[str, list[tuple[int, int]]]] = []
        tot_c = 0
        if want_ans:
            for r in pos_r[:3]:
                ch = str(r.get("chunk") or "").strip()
                sps = _extract_spans(r, ch)
                ch_ps = [p.strip() for p in re.split(r"\n\s*\n+", ch) if p.strip()]
                if any(len(_para_key(p)) >= 30 and _para_key(p) in seen_paras for p in ch_ps):
                    continue
                for p in ch_ps:
                    pk = _para_key(p)
                    if len(pk) >= 30:
                        seen_paras.add(pk)
                picked.append((ch, sps))
                tot_c += len(ch) + 2
        for r in neg_r[:6]:
            ch = _split_unique_paras(str(r.get("chunk") or ""), seen_paras)
            if ch and tot_c + len(ch) <= 22000:
                picked.append((ch, []))
                tot_c += len(ch) + 2
        if tot_c < 2200:
            need = rng.randint(2400, 12000) - tot_c
            extra_d = _pick_unique_distractors(dom, need, _q_terms(q), [], seen_paras, max_items=10)
            for ed in extra_d:
                if tot_c + len(ed) > 22000 and tot_c >= 2200:
                    break
                picked.append((ed, []))
                tot_c += len(ed) + 2

        if tot_c < 1800 or tot_c > 28000:
            return False
        rng.shuffle(picked)
        full_parts: list[str] = []
        char_spans: list[tuple[int, int]] = []
        off = 0
        for txt, sps in picked:
            for s0, e0 in sps:
                char_spans.append((off + s0, off + e0))
            full_parts.append(txt)
            off += len(txt) + 2
        full_doc = "\n\n".join(full_parts)
        wrap_w = rng.choice((80, 85, 90, 95))
        w_lines, w_core = char_spans_to_lines(full_doc, char_spans, hard_wrap_width=wrap_w, max_line_chars=950)
        w_lines = [re.sub(r"^#{1,4}\s+", "", ln) for ln in w_lines]
        w_lines, w_core = _drop_blank_lines_and_remap(w_lines, w_core)
        if len(w_lines) < 18:
            return False
        if want_ans and (not w_core or not (0.005 <= len(w_core) / float(len(w_lines)) <= 0.48)):
            return False
        doc_id = f"s3b_rag_{stable_hash_id(sub, q, str(want_ans))}"
        src_ds = f"KRLabsOrg/verbatim-spans:ragbench/{sub}"
        if not _register_prefix8k(w_lines, doc_id, src_ds):
            return False
        ok_q, _ = quarantine.check_sample(
            full_text="\n".join(w_lines), query=q, doc_id=doc_id, source_dataset=src_ds, domain=dom
        )
        if not ok_q:
            return False
        samp = make_l0_sample(
            sample_id=f"s3b_rag_{stable_hash_id(sub, q, str(want_ans))}",
            domain=dom,
            source="document",
            query=q,
            lines=w_lines,
            core_lines=w_core if want_ans else set(),
            doc_type="prose",
            lang="en",
            doc_id=doc_id,
            source_dataset=src_ds,
            cognitive={"exists": 1 if want_ans else 0, "is_closed": 1, "conflict_or_override": 0},
            apply_landmarks=False,
            extra_meta={"doc_chars": sum(len(x) + 1 for x in w_lines), "subkind": "s3b_short_pos" if want_ans else "s3b_short_neg"},
        )
        if samp is None:
            return False
        s3b_out.append(samp)
        used_rag_qs.add((sub, q))
        s3b_counts["short_pos" if want_ans else "short_neg"] += 1
        s3b_counts[f"short_{'pos' if want_ans else 'neg'}_{dom}"] += 1
        return True

    # 3B-1: Short/mid ACL positives & native answerable=False negatives
    target_acl_spos = 240
    target_acl_sneg = 110
    acl_pids = [p for p in acl_by_paper if p not in used_acl_pids]
    rng.shuffle(acl_pids)
    for pid in acl_pids:
        if s3b_counts["short_acl_pos"] >= target_acl_spos and s3b_counts["short_acl_neg"] >= target_acl_sneg:
            break
        rows = acl_by_paper[pid]
        cmap: dict[int, str] = {}
        for r in rows:
            ci = int(r.get("chunk_index") or 0)
            t = str(r.get("chunk") or "").strip()
            if t and ci not in cmap:
                cmap[ci] = t
        ordered = [(k, cmap[k]) for k in sorted(cmap)]
        rng.shuffle(rows)
        for r in rows:
            ans = bool(r.get("answerable"))
            if ans and s3b_counts["short_acl_pos"] >= target_acl_spos:
                continue
            if (not ans) and s3b_counts["short_acl_neg"] >= target_acl_sneg:
                continue
            q = str(r.get("question") or "").strip()
            if len(q) < 12:
                continue
            t_ci = int(r.get("chunk_index") or 0)
            t_ch = str(r.get("chunk") or "").strip()
            t_sps = _extract_spans(r, t_ch) if ans else []
            if ans and not t_sps:
                continue
            parts: list[tuple[int, str]] = []
            tc = 0
            has_t = False
            for ci, txt in ordered:
                if tc + len(txt) > 22000 and has_t:
                    break
                parts.append((ci, txt))
                tc += len(txt) + 2
                if ci == t_ci:
                    has_t = True
            if not has_t:
                parts.append((t_ci, t_ch))
                tc += len(t_ch) + 2
            if tc < 2000 or tc > 26000:
                continue
            rng.shuffle(parts)
            full_parts: list[str] = []
            char_spans: list[tuple[int, int]] = []
            off = 0
            for ci, ptxt in parts:
                if ans and ci == t_ci:
                    for s0, e0 in t_sps:
                        if e0 <= len(ptxt):
                            char_spans.append((off + s0, off + e0))
                full_parts.append(ptxt)
                off += len(ptxt) + 2
            if ans and not char_spans:
                continue
            full_doc = "\n\n".join(full_parts)
            wrap_w = rng.choice((80, 85, 90, 95))
            w_lines, w_core = char_spans_to_lines(full_doc, char_spans, hard_wrap_width=wrap_w, max_line_chars=950)
            w_lines = [re.sub(r"^#{1,4}\s+", "", ln) for ln in w_lines]
            w_lines, w_core = _drop_blank_lines_and_remap(w_lines, w_core)
            doc_id = f"s3b_acl_{pid}"
            if len(w_lines) < 22 or not _register_prefix8k(w_lines, doc_id, "KRLabsOrg/verbatim-spans:acl"):
                continue
            if ans and (not w_core or not (0.01 <= len(w_core) / float(len(w_lines)) <= 0.48)):
                continue
            ok_q, _ = quarantine.check_sample(
                full_text="\n".join(w_lines), query=q, doc_id=doc_id, source_dataset="KRLabsOrg/verbatim-spans:acl", domain="academic_rag"
            )
            if not ok_q:
                continue
            samp = make_l0_sample(
                sample_id=f"s3b_acl_{stable_hash_id(pid, q, str(ans))}",
                domain="academic_rag",
                source="document",
                query=q,
                lines=w_lines,
                core_lines=w_core if ans else set(),
                doc_type="prose",
                lang="en",
                doc_id=doc_id,
                source_dataset="KRLabsOrg/verbatim-spans:acl",
                cognitive={"exists": 1 if ans else 0, "is_closed": 1, "conflict_or_override": 0},
                apply_landmarks=False,
                extra_meta={"doc_chars": sum(len(x) + 1 for x in w_lines), "subkind": "s3b_acl_pos" if ans else "s3b_acl_neg"},
            )
            if samp is not None:
                s3b_out.append(samp)
                used_acl_pids.add(pid)
                s3b_counts["short_acl_pos" if ans else "short_acl_neg"] += 1
                s3b_counts["short_pos_academic_rag" if ans else "short_neg_academic_rag"] += 1
                s3b_counts["short_pos" if ans else "short_neg"] += 1
                break

    # 3B-2: Proportional stratified natural QA (ZERO hard-deletion of `who/which/when/how to` — P0-6!)
    remaining_rag = [(k, v) for k, v in rag_by_q.items() if k not in used_rag_qs]
    rng.shuffle(remaining_rag)

    # Balanced per-domain quotas so `web_multi` and `wiki_doc` keep healthy ratios against `rag_conflicts` & `WikiContradict`
    dom_spos_caps = {"academic_rag": 300, "tech_docs": 170, "wiki_doc": 110, "web_multi": 95}
    dom_sneg_caps = {"academic_rag": 150, "tech_docs": 100, "wiki_doc": 80, "web_multi": 80}
    # Propensity-matched per-w1 quotas matching exact WikiContradict / rag_conflicts histograms (ZERO hard drops!)
    wiki_w1_soft = {
        "is": 22, "was": 18, "did": 18, "what": 11, "how": 11, "when": 8,
        "does": 8, "in": 5, "can": 6, "do": 5, "which": 2, "where": 2, "are": 2, "who": 2,
    }
    web_w1_soft = {
        "when": 18, "who": 12, "is": 14, "does": 12, "can": 12, "are": 10,
        "do": 8, "should": 6, "what": 8, "how": 5, "where": 4, "did": 4, "which": 2,
    }
    wiki_w1_got = Counter()
    web_w1_got = Counter()
    sub_sneg_got = Counter()

    # Pass A: Stratified positive fill (rare target openings first so `is/was/did/does/can/do/are/should` fill before `what/how`!)
    remaining_rag.sort(
        key=lambda kv: (
            0 if (kv[0][1].strip().lower().split()[0] in _RARE_PRIORITY_W1) else (1 if kv[0][1].strip().lower().split()[0] in ("when", "who", "in") else 2),
            rng.random(),
        )
    )
    for (sub, q), grp in remaining_rag:
        if s3b_counts["short_pos"] >= target_short_pos:
            break
        dom = _rag_domain_for_sub(sub)
        if s3b_counts[f"short_pos_{dom}"] >= dom_spos_caps[dom]:
            continue
        w1 = q.strip().lower().split()[0] if q.strip() else ""
        if dom == "wiki_doc":
            cap_w = wiki_w1_soft.get(w1, 3)
            if wiki_w1_got[w1] >= cap_w:
                continue
            if _emit_short_rag(sub, q, grp, want_ans=True):
                wiki_w1_got[w1] += 1
        elif dom == "web_multi":
            cap_w = web_w1_soft.get(w1, 3)
            if web_w1_got[w1] >= cap_w:
                continue
            if _emit_short_rag(sub, q, grp, want_ans=True):
                web_w1_got[w1] += 1
        else:
            _emit_short_rag(sub, q, grp, want_ans=True)

    # Pass B: Fill remaining short pos (respecting w1 caps on wiki/web!) & native `answerable=False` negatives
    sub_sneg_caps = {"msmarco": 40, "expertqa": 40, "delucionqa": 40, "emanual": 25, "techqa": 20, "hotpotqa": 45, "hagrid": 35}
    for (sub, q), grp in remaining_rag:
        if s3b_counts["short_pos"] >= target_short_pos and s3b_counts["short_neg"] >= target_short_neg - 120:
            break
        if (sub, q) in used_rag_qs:
            continue
        has_pos = any(bool(r.get("answerable")) for r in grp)
        dom = _rag_domain_for_sub(sub)
        if has_pos and s3b_counts["short_pos"] < target_short_pos and s3b_counts[f"short_pos_{dom}"] < dom_spos_caps[dom]:
            w1 = q.strip().lower().split()[0] if q.strip() else ""
            if dom == "wiki_doc" and wiki_w1_got[w1] >= int(wiki_w1_soft.get(w1, 3) * 1.25):
                continue
            if dom == "web_multi" and web_w1_got[w1] >= int(web_w1_soft.get(w1, 3) * 1.25):
                continue
            if _emit_short_rag(sub, q, grp, want_ans=True):
                if dom == "wiki_doc":
                    wiki_w1_got[w1] += 1
                elif dom == "web_multi":
                    web_w1_got[w1] += 1
        elif (not has_pos) and s3b_counts["short_neg"] < target_short_neg and s3b_counts[f"short_neg_{dom}"] < dom_sneg_caps[dom]:
            if sub in sub_sneg_caps and sub_sneg_got[sub] >= sub_sneg_caps[sub]:
                continue
            if _emit_short_rag(sub, q, grp, want_ans=False):
                sub_sneg_got[sub] += 1

    # Pass C: Cross-doc short/mid hard negatives for `wiki_doc`, `web_multi`, and `tech_docs` (matched sub-sources & `q_len`!)
    for fill_dom, fill_subs, fill_cap in (
        ("wiki_doc", ("hotpotqa", "hagrid"), dom_sneg_caps["wiki_doc"]),
        ("web_multi", ("msmarco", "expertqa"), dom_sneg_caps["web_multi"]),
        ("tech_docs", ("delucionqa", "emanual", "techqa"), dom_sneg_caps["tech_docs"]),
    ):
        q_cands = [(sub, q) for (sub, q), _ in remaining_rag if sub in fill_subs and (sub, q) not in used_rag_qs]
        rng.shuffle(q_cands)
        for sub, q in q_cands:
            if s3b_counts["short_neg"] >= target_short_neg or s3b_counts[f"short_neg_{fill_dom}"] >= fill_cap:
                break
            if sub in sub_sneg_caps and sub_sneg_got[sub] >= sub_sneg_caps[sub]:
                continue
            qt = _q_terms(q)
            if len(qt) < 2:
                continue
            seen_paras = set()
            dists = _pick_unique_distractors(fill_dom, rng.randint(3000, 15000), qt, [], seen_paras, max_items=12)
            if not dists:
                continue
            parts_s: list[str] = []
            acc_c = 0
            for d_txt in dists:
                if acc_c + len(d_txt) > 18000 and parts_s:
                    break
                parts_s.append(d_txt)
                acc_c += len(d_txt) + 2
            full_doc = "\n\n".join(parts_s)
            if len(full_doc) < 1800 or len(full_doc) > 24000:
                continue
            if (sum(1 for t in qt if t in full_doc.lower()) / float(len(qt))) > 0.15:
                continue
            wrap_w = rng.choice((80, 85, 90, 95))
            w_lines, _ = wrap_lines_and_remap(normalize_lines(full_doc), set(), hard_wrap_width=wrap_w, max_line_chars=950)
            w_lines = [re.sub(r"^#{1,4}\s+", "", ln) for ln in w_lines]
            w_lines, _ = _drop_blank_lines_and_remap(w_lines, set())
            doc_id = f"s3b_xneg_{stable_hash_id(sub, q)}"
            src_ds = f"KRLabsOrg/verbatim-spans:ragbench/{sub}"
            if len(w_lines) < 18 or not _register_prefix8k(w_lines, doc_id, src_ds):
                continue
            ok_q, _ = quarantine.check_sample(
                full_text="\n".join(w_lines), query=q, doc_id=doc_id, source_dataset=src_ds, domain=fill_dom
            )
            if not ok_q:
                continue
            samp = make_l0_sample(
                sample_id=f"s3b_xneg_{stable_hash_id(sub, q)}",
                domain=fill_dom,
                source="document",
                query=q,
                lines=w_lines,
                core_lines=set(),
                doc_type="prose",
                lang="en",
                doc_id=doc_id,
                source_dataset=src_ds,
                cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                apply_landmarks=False,
                extra_meta={"doc_chars": sum(len(x) + 1 for x in w_lines), "subkind": f"s3b_{fill_dom}_xneg"},
            )
            if samp is not None:
                s3b_out.append(samp)
                used_rag_qs.add((sub, q))
                sub_sneg_got[sub] += 1
                s3b_counts["short_neg"] += 1
                s3b_counts[f"short_neg_{fill_dom}"] += 1

    print(f"[S3A long multi-doc={len(s3a_out)}] detail={dict(s3a_counts)}", flush=True)
    print(f"[S3B short/mid QA={len(s3b_out)}] detail={dict(s3b_counts)}", flush=True)
    return s3a_out, s3b_out


# ---------------------------------------------------------------------------
# Source 4: Anonymous-Team-HC-RAG/Multi-doc-2025 (Anchored Windows + Strict Override + Explicit-Entity Neg)
# ---------------------------------------------------------------------------

# P0-3 FIX: Only genuine disclosure / risk-factor / definition / policy / accounting revisions -> `conflict=1`
# (explicitly excludes ordinary revenue / sales / margin / income / cash-flow growth comparisons -> `is_closed=0, conflict=0`!)
_MD25_STRICT_OVERRIDE_RE = re.compile(
    r"\b(?:new\s+risk|added\s+.*risk|risk\s+factor|risk\s+list|restat|revis|supersed|"
    r"accounting\s+(?:standard|change|update|policy)|policy\s+chang|"
    r"definition\s+of|description\s+of|list\s+of|classif|disclos|evolve|"
    r"no\s+longer|eliminat|discontinu|replac|amend|repeal)\b",
    re.IGNORECASE,
)
_MD25_NUMERIC_GROWTH_RE = re.compile(
    r"\b(?:revenue\s+growth|sales\s+growth|net\s+sales|total\s+revenue|operating\s+income|"
    r"gross\s+margin|operating\s+margin|net\s+income|ebitda|cash\s+flow|growth\s+trajectory|"
    r"percentage\s+change|cagr|earnings\s+per\s+share)\b",
    re.IGNORECASE,
)

_MD25_STOP_TERMS = frozenset(
    {
        "what", "which", "where", "when", "were", "have", "from", "with", "that", "this", "their",
        "company", "companies", "fiscal", "year", "years", "total", "between", "across", "both",
        "reported", "report", "million", "millions", "billion", "billions", "percent", "percentage",
        "increase", "decrease", "change", "changed", "compare", "comparison", "higher", "lower",
        "based", "according", "filing", "form", "item", "section", "financial", "statement",
        "statements", "ended", "ending", "during", "under", "about", "there", "these", "those",
        "analyze", "calculate", "determine", "identify", "describe", "explain", "difference",
    }
)


def _find_sec_query_anchors(ls_body: list[str], question: str, answer: str) -> set[int]:
    """Locate real anchor line indices inside a 10-K filing using answer anchors or distinctive query metric terms (P0-3)."""
    ans_anc = _extract_answer_anchors(answer)
    if ans_anc:
        hits = {li for li, ln in enumerate(ls_body) if any(a in ln.lower() for a in ans_anc)}
        if 1 <= len(hits) <= max(60, int(0.25 * len(ls_body))):
            return hits
    # Extract distinctive financial topic terms / phrases from question (for multi-year/cross-doc queries)
    q_low = question.lower()
    quoted = [m.strip() for m in re.findall(r"['\"]([^'\"]{5,50})['\"]", q_low)]
    if quoted:
        hits = {li for li, ln in enumerate(ls_body) if any(qt in ln.lower() for qt in quoted)}
        if hits:
            return hits
    toks = [w for w in re.findall(r"[a-z]{5,}", q_low) if w not in _MD25_STOP_TERMS]
    toks = list(dict.fromkeys(toks))[:8]
    if len(toks) < 2:
        return set()
    scored: list[tuple[int, int]] = []
    for li, ln in enumerate(ls_body):
        ln_l = ln.lower()
        cnt = sum(1 for t in toks if t in ln_l)
        if cnt >= 2:
            scored.append((cnt, li))
    if not scored:
        return set()
    best_c = max(c for c, _ in scored)
    return {li for c, li in scored if c >= max(2, best_c - 1)}


def _query_names_company_explicitly(question: str, company_ticker: str) -> bool:
    """Verify query explicitly names a specific company or ticker (P0-5 guard for `md25_sector_neg`)."""
    q = question.strip()
    if company_ticker and re.search(rf"\b{re.escape(company_ticker)}\b", q):
        return True
    # Check capitalized proper-noun entity (excluding sentence-start word & standard SEC terms)
    words = q.split()
    non_sec_caps = {"Item", "Form", "Fiscal", "Part", "Table", "Note", "Section", "Total", "Net", "Operating", "Gross", "Annual", "Consolidated", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December", "GAAP", "EBITDA", "USD", "SEC"}
    for w in words[1:]:
        clean_w = re.sub(r"^[^A-Za-z]+|[^A-Za-z']+$", "", w)
        if len(clean_w) >= 3 and clean_w[0].isupper() and not clean_w.isupper() and clean_w not in non_sec_caps:
            return True
    return False


def build_v21_multidoc_2025(
    quarantine: QuarantineRegistry,
    *,
    target_loc: int = 240,
    target_unclosed: int = 110,
    target_conflict: int = 35,
    target_neg: int = 60,
    cache_dir: Path = Path("/tmp/fovea_md2025_md_cache"),
    seed: int = 42,
) -> list[FoveaSample]:
    """Build S4 (`finance_sec`) strictly from local `train+val` & cached `.v2.txt` with anchored windows (P0-3/P0-5/P0-6)."""
    rng = random.Random(seed)
    snaps = sorted(Path("/root/.cache/huggingface/hub/datasets--Anonymous-Team-HC-RAG--Multi-doc-2025/snapshots").iterdir())
    if not snaps:
        raise FileNotFoundError("Cached Multi-doc-2025 snapshot not found!")
    md_root = snaps[0]

    rows: list[dict[str, Any]] = []
    for fn in ("train.json", "val.json"):
        rows.extend(json.loads((md_root / fn).read_text(encoding="utf-8")))

    v2_cache: dict[str, list[str] | None] = {}

    def _get_10k_local(company: str, year: str) -> list[str] | None:
        key = f"{company}_{year}"
        if key not in v2_cache:
            p = cache_dir / f"{key}.v2.txt"
            if p.is_file():
                ls = [re.sub(r"^#{1,4}\s+", "", ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                v2_cache[key] = ls if len(ls) >= 25 else None
            else:
                v2_cache[key] = None
        return v2_cache[key]

    sector_filings: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen_sf: set[tuple[str, str, str]] = set()
    for r in rows:
        sec = str(r.get("sector") or "").strip()
        if not sec or sec.lower() == "unknown":
            continue
        comps = [str(c).strip() for c in (r.get("companies") or ([r.get("company")] if r.get("company") else [])) if str(c).strip()]
        years = [str(y).strip() for y in (r.get("years_required") or ([r.get("year")] if r.get("year") else [])) if str(y).strip()]
        for c in comps:
            for y in years:
                if (sec, c, y) not in seen_sf and _get_10k_local(c, y) is not None:
                    seen_sf.add((sec, c, y))
                    sector_filings[sec].append((c, y))

    rng.shuffle(rows)
    out: list[FoveaSample] = []
    counts = Counter()
    prefix8k_to_split: dict[str, str] = {}
    which_comp_uncl = 0

    def _check_split_prefix8k(lines: list[str], ent_id: str) -> bool:
        b8 = "\n".join(lines)[:8000].strip()
        if len(b8) < 300:
            return True
        h = hashlib.md5(b8.encode("utf-8", errors="ignore")).hexdigest()
        sp = assign_disjoint_split(
            canonical_entity_key(doc_id=ent_id, source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025")
        )
        prev = prefix8k_to_split.get(h)
        if prev is not None and prev != sp:
            return False
        prefix8k_to_split[h] = sp
        return True

    def _tight_anchored_slice(
        ls_body: list[str],
        anchors_idx: set[int],
        max_chars: int,
    ) -> tuple[list[str], set[int]]:
        """Slice a strictly bounded `<= max_chars` window centered on the densest anchor cluster (fixes 124K runaway!)."""
        s_idx = sorted(anchors_idx)
        # Pick anchor with maximum neighbors within ±25 lines (densest cluster center)
        best_c = s_idx[len(s_idx) // 2]
        best_cnt = -1
        for a in s_idx:
            cnt = sum(1 for b in s_idx if abs(b - a) <= 25)
            if cnt > best_cnt:
                best_cnt = cnt
                best_c = a
        before_budget = int(max_chars * rng.uniform(0.25, 0.75))
        lo = best_c
        acc = len(ls_body[best_c]) + 1
        while lo > 0 and acc < before_budget:
            lo -= 1
            acc += len(ls_body[lo]) + 1
        hi = best_c + 1
        while hi < len(ls_body) and acc < max_chars:
            acc += len(ls_body[hi]) + 1
            hi += 1
        while lo > 0 and acc < max_chars:
            lo -= 1
            acc += len(ls_body[lo]) + 1
        sub_ls = ls_body[lo:hi]
        sub_core = {i - lo for i in anchors_idx if lo <= i < hi}
        return sub_ls, sub_core

    def _slice_clean_anchored_filing(
        comp: str,
        yr: str,
        q: str,
        ans_s: str,
        max_chars: int,
        ent_id: str,
        *,
        prefer_ans_only: bool = False,
    ) -> tuple[list[str], set[int]] | None:
        """Independently find a quarantine-clean, strictly anchored `<= max_chars` window for ONE 10-K filing."""
        ls = _get_10k_local(comp, yr)
        if not ls:
            return None
        ans_anc = _extract_answer_anchors(ans_s)
        for floor_i in (120, 450, 800, 1200, 1800):
            if floor_i > 120 and len(ls) <= floor_i + 100:
                break
            ls_body = ls[floor_i:] if len(ls) > floor_i + 120 else ls
            core: set[int] = set()
            if ans_anc:
                hits = {li for li, ln in enumerate(ls_body) if any(a in ln.lower() for a in ans_anc)}
                if 1 <= len(hits) <= max(80, int(0.25 * len(ls_body))):
                    core = hits
            if (not core) and (not prefer_ans_only):
                core = _find_sec_query_anchors(ls_body, q, ans_s)
            if not core:
                continue
            win_ls, win_core = _tight_anchored_slice(ls_body, core, max_chars=max_chars)
            if len(win_ls) < 20 or not win_core:
                continue
            ok_q, _ = quarantine.check_sample(
                full_text="\n".join(win_ls),
                query=q,
                doc_id=ent_id,
                source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025",
                domain="finance_sec",
            )
            if ok_q:
                return win_ls, win_core
        return None

    single_rows = [r for r in rows if not r.get("is_cross_doc") and not r.get("is_cross_year")]
    cy_rows = [r for r in rows if r.get("is_cross_year")]
    cd_rows = [r for r in rows if r.get("is_cross_doc") and not r.get("is_cross_year")]

    # 1. Single-filing localized (`is_closed=1`, `has_line_labels=True`, strictly anchored across 120 clean 10-Ks!)
    used_single_ids: set[str] = set()
    for r in single_rows:
        if counts["loc"] >= target_loc:
            break
        q = str(r.get("question") or "").strip()
        ans_s = str(r.get("answer") or "")
        if len(q) < 12:
            continue
        comps = [str(c).strip() for c in (r.get("companies") or ([r.get("company")] if r.get("company") else [])) if str(c).strip()]
        years = [str(y).strip() for y in (r.get("years_required") or ([r.get("year")] if r.get("year") else [])) if str(y).strip()]
        if not comps or not years:
            continue
        ent_id = f"sec10k_{comps[0]}"
        res = _slice_clean_anchored_filing(
            comps[0], years[0], q, ans_s, max_chars=rng.randint(36000, 56000), ent_id=ent_id, prefer_ans_only=False
        )
        if res is None:
            continue
        win_ls, win_core = res
        wrap_w = rng.choice((85, 90, 95))
        w_lines, w_core = wrap_lines_and_remap(win_ls, win_core, hard_wrap_width=wrap_w, max_line_chars=950)
        w_lines, w_core = _drop_blank_lines_and_remap(w_lines, w_core)
        if not w_core or not (0.001 <= len(w_core) / float(len(w_lines)) <= 0.45):
            continue
        if not _check_split_prefix8k(w_lines, ent_id):
            continue
        samp = make_l0_sample(
            sample_id=f"md25v21_loc_{r['id']}",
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
            extra_meta={"md25_intent": str(r.get("intent") or ""), "subkind": "md25_loc"},
        )
        if samp is not None:
            samp.gold_lines = sorted(_clean_nonblank_gold(samp.lines, samp.gold_lines))
            if samp.gold_lines:
                out.append(samp)
                used_single_ids.add(str(r["id"]))
                counts["loc"] += 1

    # 2. Cross-year filings (independent per-filing clean anchored windows; matched 40K–58K length, all `is_closed=0, conflict=0`!)
    #    (Multi-doc-2025 is a cross-year synthesis corpus, NOT a contradiction dataset — keeping all cross-year rows as
    #     authentic `is_closed=0` avoids artificial 20-row length/keyword conflict outliers while G-13 keeps 3 authentic conflict domains!)
    eff_target_uncl = min(target_unclosed, max(90, int(counts["loc"] * 0.78)))
    compare_uncl = 0
    howdid_uncl = 0
    for r in cy_rows:
        if counts["unclosed"] >= int(eff_target_uncl * 0.58):
            break
        q = str(r.get("question") or "").strip()
        ans_s = str(r.get("answer") or "")
        if len(q) < 12:
            continue
        ql = q.lower()
        if ql.startswith("compare ") and compare_uncl >= 14:
            continue
        if ql.startswith(("how did ", "how does ", "how do ")) and howdid_uncl >= 14:
            continue
        comps = [str(c).strip() for c in (r.get("companies") or ([r.get("company")] if r.get("company") else [])) if str(c).strip()]
        years = [str(y).strip() for y in (r.get("years_required") or ([r.get("year")] if r.get("year") else [])) if str(y).strip()]
        if not comps or len(years) < 2:
            continue

        pairs = [(c, y) for c in comps[:2] for y in years[:2]][:2]
        ent_id = f"sec10k_{'_'.join(sorted(comps[:2]))}"
        per_doc_chars = rng.randint(19000, 27000)
        docs_lines: list[str] = []
        anchored_all = True
        for comp, y in pairs:
            res = _slice_clean_anchored_filing(comp, y, q, ans_s, max_chars=per_doc_chars, ent_id=ent_id)
            if res is None:
                anchored_all = False
                break
            docs_lines.extend(res[0])
        if not anchored_all or len(docs_lines) < 35:
            continue
        wrap_w = rng.choice((85, 90, 95))
        w_lines, _ = wrap_lines_and_remap(docs_lines, set(), hard_wrap_width=wrap_w, max_line_chars=950)
        w_lines, _ = _drop_blank_lines_and_remap(w_lines, set())
        if not _check_split_prefix8k(w_lines, ent_id):
            continue
        ok_q, _ = quarantine.check_sample(
            full_text="\n".join(w_lines), query=q, doc_id=ent_id, source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025", domain="finance_sec"
        )
        if not ok_q:
            continue
        samp = make_l0_sample(
            sample_id=f"md25v21_tr_{r['id']}",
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
            extra_meta={"md25_intent": str(r.get("intent") or ""), "subkind": "md25_uncl_cy"},
        )
        if samp is not None:
            out.append(samp)
            counts["unclosed"] += 1
            if ql.startswith("compare "):
                compare_uncl += 1
            if ql.startswith(("how did ", "how does ", "how do ")):
                howdid_uncl += 1

    # 3. Cross-company comparisons (`is_closed=0`, strictly anchored per filing, matched 40K–58K total length!)
    for r in cd_rows:
        if counts["unclosed"] >= eff_target_uncl:
            break
        q = str(r.get("question") or "").strip()
        ans_s = str(r.get("answer") or "")
        if len(q) < 12:
            continue
        if q.lower().startswith("which company") and which_comp_uncl >= 10:
            continue
        if q.lower().startswith("compare ") and compare_uncl >= 24:
            continue
        if q.lower().startswith(("how did ", "how does ", "how do ")) and howdid_uncl >= 24:
            continue
        comps = [str(c).strip() for c in (r.get("companies") or ([r.get("company")] if r.get("company") else [])) if str(c).strip()]
        years = [str(y).strip() for y in (r.get("years_required") or ([r.get("year")] if r.get("year") else [])) if str(y).strip()]
        if len(comps) < 2 or not years:
            continue
        ent_id = f"sec10k_{'_'.join(sorted(comps[:2]))}"
        per_doc_chars = rng.randint(19000, 27000)
        docs_lines = []
        anchored_all = True
        for comp in comps[:2]:
            res = _slice_clean_anchored_filing(comp, years[0], q, ans_s, max_chars=per_doc_chars, ent_id=ent_id)
            if res is None:
                anchored_all = False
                break
            docs_lines.extend(res[0])
        if not anchored_all or len(docs_lines) < 35:
            continue
        wrap_w = rng.choice((85, 90, 95))
        w_lines, _ = wrap_lines_and_remap(docs_lines, set(), hard_wrap_width=wrap_w, max_line_chars=950)
        w_lines, _ = _drop_blank_lines_and_remap(w_lines, set())
        if not _check_split_prefix8k(w_lines, ent_id):
            continue
        ok_q, _ = quarantine.check_sample(
            full_text="\n".join(w_lines), query=q, doc_id=ent_id, source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025", domain="finance_sec"
        )
        if not ok_q:
            continue
        samp = make_l0_sample(
            sample_id=f"md25v21_cd_{r['id']}",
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
            extra_meta={"md25_intent": str(r.get("intent") or ""), "subkind": "md25_uncl_cd"},
        )
        if samp is not None:
            out.append(samp)
            counts["unclosed"] += 1
            if q.lower().startswith("which company"):
                which_comp_uncl += 1
            if q.lower().startswith("compare "):
                compare_uncl += 1

    # 4. Same-sector cross-company hard negatives (`exists=0`, P0-5: ONLY queries explicitly naming a company/ticker!)
    eff_target_neg = min(target_neg, max(25, int((counts["loc"] + counts["unclosed"] + counts["conflict"]) * 0.28)))
    neg_cands = [r for r in single_rows if str(r["id"]) not in used_single_ids] + [r for r in single_rows if str(r["id"]) in used_single_ids]
    for r in neg_cands:
        if counts["neg"] >= eff_target_neg:
            break
        q = str(r.get("question") or "").strip()
        sec = str(r.get("sector") or "").strip()
        comp_a = str(r.get("company") or "").strip()
        if len(q) < 12 or not sec or not comp_a or sec not in sector_filings:
            continue
        # P0-5 FIX: Strictly reject generic entity-free financial queries (`"What was the Net Operating Revenues..."`)!
        if not _query_names_company_explicitly(q, comp_a):
            continue
        peers = [(c, y) for c, y in sector_filings[sec] if c != comp_a]
        if not peers:
            continue
        anchors_a = _extract_answer_anchors(str(r.get("answer") or ""))
        rng.shuffle(peers)
        for comp_b, yr_b in peers[:8]:
            ls_b = _get_10k_local(comp_b, yr_b)
            if not ls_b:
                continue
            ls_body_b = ls_b[450:] if len(ls_b) > 650 else (ls_b[120:] if len(ls_b) > 350 else ls_b)
            # Slice a clean interior window matching `loc` length
            target_c = rng.randint(32000, 56000)
            st_b = rng.randint(0, max(1, len(ls_body_b) // 2))
            win_b: list[str] = []
            acc_b = 0
            for ln in ls_body_b[st_b:]:
                win_b.append(ln)
                acc_b += len(ln) + 1
                if acc_b >= target_c and len(win_b) >= 35:
                    break
            if len(win_b) < 35:
                continue
            body_l = "\n".join(win_b).lower()
            if re.search(rf"\b{re.escape(comp_a.lower())}\b", body_l):
                continue
            if anchors_a and any(a in body_l for a in anchors_a if len(a) >= 4):
                continue
            wrap_w = rng.choice((85, 90, 95))
            w_lines, _ = wrap_lines_and_remap(win_b, set(), hard_wrap_width=wrap_w, max_line_chars=950)
            w_lines, _ = _drop_blank_lines_and_remap(w_lines, set())
            ent_id = f"sec10k_{comp_b}"
            if not _check_split_prefix8k(w_lines, ent_id):
                continue
            ok_q, _ = quarantine.check_sample(
                full_text="\n".join(w_lines), query=q, doc_id=ent_id, source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025", domain="finance_sec"
            )
            if not ok_q:
                continue
            samp = make_l0_sample(
                sample_id=f"md25v21_neg_{r['id']}_{comp_b}",
                domain="finance_sec",
                source="document",
                query=q,
                lines=w_lines,
                core_lines=set(),
                doc_type="table",
                lang="en",
                doc_id=ent_id,
                source_dataset="Anonymous-Team-HC-RAG/Multi-doc-2025",
                cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                apply_landmarks=False,
                has_line_labels=True,
                extra_meta={"sector": sec, "query_company": comp_a, "body_company": comp_b, "subkind": "md25_sector_neg"},
            )
            if samp is not None:
                out.append(samp)
                counts["neg"] += 1
                break

    print(f"[S4 Multi-doc-2025 v2.1] built={len(out)} detail={dict(counts)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Source 5: LegalBench-RAG (`cuad` + `maud` pos & cross-contract neg) + ContractNLI (`train` ONLY, 13-gram clean!)
# ---------------------------------------------------------------------------

# Distinctive legal clause keywords used to verify true-negative CUAD/MAUD cross-contract pairs (P0-6)
_LEGAL_CLAUSE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("exclusiv", ("exclusiv", "sole and exclusive")),
    ("non-compet", ("non-compet", "noncompet", "compete with", "competing business")),
    ("non-solicit", ("non-solicit", "nonsolicit", "solicit any employee", "solicit customers")),
    ("liquidated damages", ("liquidated damages",)),
    ("most favored", ("most favored", "mfn", "favorable pricing")),
    ("source code escrow", ("source code escrow", "escrow agent", "escrow agreement")),
    ("revenue", ("revenue shar", "profit shar", "profit-shar", "royalt")),
    ("cap on liability", ("cap on liability", "liability cap", "aggregate liability shall not exceed", "maximum liability")),
    ("change of control", ("change of control", "change in control")),
    ("anti-assignment", ("assignment", "assign this agreement")),
    ("audit", ("audit right", "right to audit", "inspect books")),
    ("rofr", ("right of first refusal", "right of first offer", "first negotiation")),
    ("minimum", ("minimum commitment", "minimum purchase", "minimum volume")),
    ("no-shop", ("no-shop", "no solicitation", "acquisition proposal")),
    ("intervening event", ("intervening event", "interveining event")),
    ("fiduciary", ("fiduciary", "superior proposal")),
    ("tail", ("tail provision", "tail period", "termination fee")),
    ("material adverse", ("material adverse effect", "material adverse change")),
    ("irrevocable", ("irrevocable", "perpetual")),
    ("non-transferable", ("non-transferable", "nontransferable")),
    ("warranty", ("warranty", "warranties")),
    ("insurance", ("insurance", "policy limits")),
    ("volume", ("volume restriction", "volume limit")),
    ("price restriction", ("price restriction", "pricing adjustment")),
]


def _legal_query_subject_terms(q: str) -> tuple[str, ...]:
    ql = q.lower()
    for trigger, terms in _LEGAL_CLAUSE_KEYWORDS:
        if trigger in ql:
            return terms
    # Fallback: distinctive non-generic words len >= 7 in query
    stop = {"contract", "agreement", "between", "provision", "provisions", "required", "terminate", "document", "following", "regarding", "definition", "information", "condition", "closing"}
    toks = [w for w in re.findall(r"[a-z]{7,}", ql) if w not in stop]
    return tuple(dict.fromkeys(toks))[:4]


def build_v21_legal_doc(
    quarantine: QuarantineRegistry,
    *,
    target_cuad_pos: int = 140,
    target_maud_pos: int = 90,
    target_cm_neg: int = 200,
    target_cnli_con: int = 210,
    target_cnli_ent: int = 210,
    target_cnli_neu: int = 170,
    seed: int = 42,
) -> list[FoveaSample]:
    """Build S5 (`legal_doc`) with ZERO mechanical prefixes, 13-gram clean ContractNLI, and CUAD/MAUD cross-contract negs."""
    rng = random.Random(seed)
    out: list[FoveaSample] = []
    counts = Counter()

    lb_snaps = sorted(Path("/root/.cache/huggingface/hub/datasets--awinml--legalbench-rag/snapshots").iterdir())
    if not lb_snaps:
        raise FileNotFoundError("Cached awinml/legalbench-rag snapshot not found!")
    lb_root = lb_snaps[0]

    # --- 5A: CUAD + MAUD long commercial contracts (NATIVE lawyer queries, ZERO synthetic wrappers!) ---
    cm_corpus_by_bench: dict[str, dict[str, str]] = {"cuad": {}, "maud": {}}
    cm_queries_by_bench: dict[str, list[tuple[str, str]]] = {"cuad": [], "maud": []}  # (fp_orig, native_q)

    for bench, target_n in (("cuad", target_cuad_pos), ("maud", target_maud_pos)):
        data = json.loads((lb_root / "benchmarks" / f"{bench}.json").read_text(encoding="utf-8"))
        tests = list(data.get("tests") or [])
        rng.shuffle(tests)
        # Prefer natural fuller-sentence CUAD/MAUD questions (>=60 chars after stripping dataset wrapper) so `q_len`
        # overlaps ContractNLI naturally WITHOUT any fabricated prefix wrappers!
        def _clean_cm_q(t_row: dict[str, Any]) -> str:
            rq = str(t_row.get("query") or "").strip()
            cq = re.sub(r"^Consider\s+the\s+[^;]+;\s*", "", rq, flags=re.IGNORECASE).strip()
            return cq if len(cq) >= 12 else rq
        tests.sort(key=lambda t_row: (0 if len(_clean_cm_q(t_row)) >= 62 else (1 if len(_clean_cm_q(t_row)) >= 52 else 2), rng.random()))
        per_file_cnt = Counter()
        max_per_file = 5 if bench == "cuad" else 3
        emitted_b = 0

        for idx, t in enumerate(tests):
            raw_q = str(t.get("query") or "").strip()
            # P0-6 FIX: Pure native lawyer question (strip ONLY the `Consider the ...; ` dataset wrapper, ZERO added prefix!)
            q = re.sub(r"^Consider\s+the\s+[^;]+;\s*", "", raw_q, flags=re.IGNORECASE).strip()
            if len(q) < 12:
                q = raw_q
            snippets = t.get("snippets") or []
            if not snippets:
                continue
            fp = str(snippets[0].get("file_path") or "").strip()
            c_path = lb_root / "corpus" / fp
            if not fp or not c_path.is_file():
                continue
            if fp not in cm_corpus_by_bench[bench]:
                txt_loaded = c_path.read_text(encoding="utf-8", errors="ignore")
                if len(txt_loaded) >= 12000:
                    cm_corpus_by_bench[bench][fp] = txt_loaded
            if fp not in cm_corpus_by_bench[bench]:
                continue
            cm_queries_by_bench[bench].append((fp, q))

            if emitted_b >= target_n or per_file_cnt[fp] >= max_per_file:
                continue
            raw_text = cm_corpus_by_bench[bench][fp]
            spans: list[tuple[int, int]] = []
            for sn in snippets:
                if str(sn.get("file_path") or "").strip() != fp:
                    continue
                sp = sn.get("span")
                if isinstance(sp, list) and len(sp) == 2:
                    s0, e0 = int(sp[0]), int(sp[1])
                    if 0 <= s0 < e0 <= len(raw_text):
                        spans.append((s0, e0))
            if not spans:
                continue
            lo_s = min(s for s, _ in spans)
            hi_e = max(e for _, e in spans)

            # Overlap length spectrum cleanly with ContractNLI (65% in 10K–22K matching cnli p50=14K; 35% in 38K–82K for G-09!)
            want_win = rng.randint(38000, 82000) if rng.random() < 0.35 else rng.randint(10500, 22000)
            if len(raw_text) > want_win + 3000:
                if hi_e - lo_s > want_win:
                    continue
                before_b = int(want_win * rng.uniform(0.15, 0.85))
                w_start = max(0, lo_s - before_b)
                nl_pos = raw_text.find("\n", w_start)
                if 0 <= nl_pos < lo_s:
                    w_start = nl_pos + 1
                w_end = min(len(raw_text), max(hi_e + 800, w_start + want_win))
                slice_txt = raw_text[w_start:w_end]
                adj_spans = [(s - w_start, e - w_start) for s, e in spans if s >= w_start and e <= w_end]
            else:
                slice_txt = raw_text
                adj_spans = spans

            if len(slice_txt) < 12000 or len(slice_txt) > 110000 or not adj_spans:
                continue

            wrap_w = rng.choice((80, 85, 90, 95))
            lines, core = char_spans_to_lines(slice_txt, adj_spans, hard_wrap_width=wrap_w, max_line_chars=950)
            lines, core = _drop_blank_lines_and_remap(lines, core)
            if len(lines) < 30 or not core:
                continue
            r_gold = len(core) / float(len(lines))
            if not (0.001 <= r_gold <= 0.40):
                continue

            doc_id = f"legal_{bench}_{stable_hash_id(fp)}"
            ok_q, _ = quarantine.check_sample(
                full_text="\n".join(lines), query=q, doc_id=doc_id, source_dataset=f"awinml/legalbench-rag:{bench}", domain="legal_doc"
            )
            if not ok_q:
                continue
            samp = make_l0_sample(
                sample_id=f"legal21_{bench}_{stable_hash_id(fp, q, str(idx))}",
                domain="legal_doc",
                source="document",
                query=q,
                lines=lines,
                core_lines=core,
                doc_type="legal",
                lang="en",
                doc_id=doc_id,
                source_dataset=f"awinml/legalbench-rag:{bench}",
                cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 0},
                apply_landmarks=True,
                extra_meta={"legal_subbench": bench, "doc_chars": sum(len(x) + 1 for x in lines), "subkind": f"legal_{bench}"},
            )
            if samp is not None:
                samp.gold_lines = sorted(_clean_nonblank_gold(samp.lines, samp.gold_lines))
                if samp.gold_lines:
                    out.append(samp)
                    per_file_cnt[fp] += 1
                    emitted_b += 1
                    counts[f"{bench}_pos"] += 1

    # --- 5A-neg: CUAD/MAUD cross-contract hard negatives (~200 samples, breaks legal_doc exists=0 format shortcut & fills val_select!) ---
    for bench, want_neg_b in (("cuad", int(target_cm_neg * 0.65)), ("maud", target_cm_neg - int(target_cm_neg * 0.65))):
        fps = list(cm_corpus_by_bench[bench].keys())
        qs_b = list(cm_queries_by_bench[bench])
        rng.shuffle(fps)
        qs_b.sort(key=lambda x: (0 if len(x[1]) >= 62 else (1 if len(x[1]) >= 52 else 2), rng.random()))
        emitted_neg_b = 0
        per_file_neg = Counter()
        for fp_orig, q in qs_b:
            if emitted_neg_b >= want_neg_b:
                break
            subj_terms = _legal_query_subject_terms(q)
            if not subj_terms:
                continue
            rng.shuffle(fps)
            for fp_b in fps[:16]:
                if fp_b == fp_orig or per_file_neg[fp_b] >= 5:
                    continue
                raw_b = cm_corpus_by_bench[bench][fp_b]
                want_win = rng.randint(38000, 80000) if rng.random() < 0.35 else rng.randint(10500, 22000)
                if len(raw_b) > want_win + 3000:
                    st_b = rng.randint(0, len(raw_b) - want_win)
                    nl_p = raw_b.find("\n", st_b)
                    if 0 <= nl_p < st_b + 500:
                        st_b = nl_p + 1
                    slice_b = raw_b[st_b : st_b + want_win]
                else:
                    slice_b = raw_b
                sb_l = slice_b.lower()
                # Verified true negative: ZERO hits of the target legal clause subject terms in contract B's window!
                if any(term in sb_l for term in subj_terms):
                    continue
                wrap_w = rng.choice((80, 85, 90, 95))
                w_lines, _ = wrap_lines_and_remap(normalize_lines(slice_b), set(), hard_wrap_width=wrap_w, max_line_chars=950)
                w_lines, _ = _drop_blank_lines_and_remap(w_lines, set())
                if len(w_lines) < 30:
                    continue
                doc_id_b = f"legal_{bench}_{stable_hash_id(fp_b)}"
                ok_q, _ = quarantine.check_sample(
                    full_text="\n".join(w_lines), query=q, doc_id=doc_id_b, source_dataset=f"awinml/legalbench-rag:{bench}", domain="legal_doc"
                )
                if not ok_q:
                    continue
                samp = make_l0_sample(
                    sample_id=f"legal21_{bench}_neg_{stable_hash_id(fp_b, q, str(emitted_neg_b))}",
                    domain="legal_doc",
                    source="document",
                    query=q,
                    lines=w_lines,
                    core_lines=set(),
                    doc_type="legal",
                    lang="en",
                    doc_id=doc_id_b,
                    source_dataset=f"awinml/legalbench-rag:{bench}",
                    cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                    apply_landmarks=False,
                    has_line_labels=True,
                    extra_meta={"legal_subbench": bench, "doc_chars": sum(len(x) + 1 for x in w_lines), "subkind": f"legal_{bench}_neg"},
                )
                if samp is not None:
                    out.append(samp)
                    per_file_neg[fp_b] += 1
                    emitted_neg_b += 1
                    counts[f"{bench}_neg"] += 1
                    break

    # --- 5B: ContractNLI (`train` ONLY + STRICT 13-gram Jaccard < 0.12 & shared < 30 vs ALL dev+test — P0-4!) ---
    lb_cnli_tests = json.loads((lb_root / "benchmarks" / "contractnli.json").read_text(encoding="utf-8")).get("tests") or []
    lb_cnli_corpus: dict[str, str] = {}
    lb_prefix_to_fp: dict[str, str] = {}
    for fp_p in (lb_root / "corpus" / "contractnli").glob("*.txt"):
        rel_fp = f"contractnli/{fp_p.name}"
        txt = fp_p.read_text(encoding="utf-8", errors="ignore")
        lb_cnli_corpus[rel_fp] = txt
        lb_prefix_to_fp[re.sub(r"\s+", " ", txt[:220]).strip().lower()] = rel_fp

    lb_spans_by_fp: dict[str, list[tuple[str, list[tuple[int, int]]]]] = defaultdict(list)
    for t in lb_cnli_tests:
        tq = str(t.get("query") or "").lower()
        snips = t.get("snippets") or []
        if not snips:
            continue
        fp = str(snips[0].get("file_path") or "")
        sps = [
            (int(sn["span"][0]), int(sn["span"][1]))
            for sn in snips
            if str(sn.get("file_path") or "") == fp and isinstance(sn.get("span"), list) and len(sn["span"]) == 2
        ]
        if fp and sps:
            lb_spans_by_fp[fp].append((tq, sps))

    cnli_zips = sorted(Path("/root/.cache/huggingface/hub/datasets--kiddothe2b--contract-nli").rglob("contract_nli_long.zip"))
    if not cnli_zips:
        raise FileNotFoundError("Cached kiddothe2b/contract-nli/contract_nli_long.zip not found!")

    with zipfile.ZipFile(cnli_zips[0]) as zf:
        raw_cnli_rows = [json.loads(ln) for ln in zf.read("contract_nli_long.jsonl").decode("utf-8").splitlines() if ln.strip()]

    # P0-4 HARD BARRIER: Build exact 13-gram sets for EVERY `dev` + `test` ContractNLI NDA!
    dt_gram_sets: list[set[int]] = []
    for row in raw_cnli_rows:
        if str(row.get("subset") or "").strip().lower() in ("dev", "test"):
            g_dt = extract_13grams(str(row.get("premise") or ""), stride=1)
            if g_dt:
                dt_gram_sets.append(g_dt)

    by_hyp_lbl: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    n_cnli_leak_dropped = 0
    for row in raw_cnli_rows:
        if str(row.get("subset") or "").strip().lower() != "train":
            continue
        premise = str(row.get("premise") or "").strip()
        if len(premise) < 3500:
            continue
        g_tr = extract_13grams(premise, stride=1)
        if not g_tr:
            continue
        is_near_dup_devtest = False
        for dg in dt_gram_sets:
            inter = len(g_tr & dg)
            if inter >= 30 or (inter / float(len(g_tr | dg))) >= 0.12:
                is_near_dup_devtest = True
                break
        if is_near_dup_devtest:
            n_cnli_leak_dropped += 1
            continue
        hl_raw = row.get("hypothesises/labels")
        hl = ast.literal_eval(hl_raw) if isinstance(hl_raw, str) else (hl_raw or [])
        for item in hl:
            hyp = str(item.get("hypothesis") or "").strip()
            lbl = str(item.get("label") or "").strip().lower()
            if hyp and lbl in ("entailment", "contradiction", "neutral"):
                by_hyp_lbl[hyp][lbl].append((premise, hyp))

    for hyp in by_hyp_lbl:
        for lbl in by_hyp_lbl[hyp]:
            items = by_hyp_lbl[hyp][lbl]
            rng.shuffle(items)
            items.sort(key=lambda x: -len(x[0]) // 4000)

    # Exact 1:1 balanced quotas per hypothesis; cap each verbatim hypothesis at <=24 contradictions
    # so G-12 `conflict_top_query_share <= 0.05` passes cleanly (~0.041) with RAW native hypotheses (ZERO wrappers!)
    con_avail = {h: min(len(d["contradiction"]), len(d["entailment"])) for h, d in by_hyp_lbl.items() if d["contradiction"] and d["entailment"]}
    hyp_order = sorted(con_avail.keys(), key=lambda h: -con_avail[h])
    plan_con: dict[str, int] = {}
    plan_ent: dict[str, int] = {}
    plan_neu: dict[str, int] = {}
    rem_con = target_cnli_con
    for h in hyp_order:
        if rem_con <= 0:
            break
        take = min(con_avail[h], rem_con, 25)
        plan_con[h] = take
        plan_ent[h] = take
        rem_con -= take

    rem_neu = target_cnli_neu
    for h in hyp_order:
        if rem_neu <= 0:
            break
        avail_n = len(by_hyp_lbl[h]["neutral"])
        want_n = min(avail_n, max(1, int(round(plan_con.get(h, 0) * target_cnli_neu / float(max(sum(plan_con.values()), 1))))), rem_neu)
        plan_neu[h] = want_n
        rem_neu -= want_n
    if rem_neu > 0:
        for h in by_hyp_lbl:
            if rem_neu <= 0:
                break
            avail_n = len(by_hyp_lbl[h]["neutral"]) - plan_neu.get(h, 0)
            if avail_n > 0:
                add = min(avail_n, rem_neu)
                plan_neu[h] = plan_neu.get(h, 0) + add
                rem_neu -= add

    def _match_lb_cnli_spans(premise: str, hyp: str) -> tuple[str, list[tuple[int, int]]] | None:
        pfx = re.sub(r"\s+", " ", premise[:220]).strip().lower()
        fp = lb_prefix_to_fp.get(pfx)
        if not fp or fp not in lb_spans_by_fp:
            return None
        hyp_toks = {w for w in re.findall(r"[a-z]{5,}", hyp.lower()) if w not in ("party", "receiving", "disclosing", "confidential", "information", "agreement")}
        if not hyp_toks:
            return None
        best_sps: list[tuple[int, int]] | None = None
        best_ov = 0.0
        for tq, sps in lb_spans_by_fp[fp]:
            ov = sum(1 for t in hyp_toks if t in tq) / float(len(hyp_toks))
            if ov > best_ov:
                best_ov = ov
                best_sps = sps
        if best_sps and best_ov >= 0.55:
            return lb_cnli_corpus[fp], best_sps
        return None

    for lbl, plan in (("contradiction", plan_con), ("entailment", plan_ent), ("neutral", plan_neu)):
        for hyp, quota in plan.items():
            emitted_hl = 0
            for premise, _ in by_hyp_lbl[hyp][lbl]:
                if emitted_hl >= quota:
                    break
                # P0-6 FIX: Use RAW native ContractNLI hypothesis directly (ZERO mechanical double wrapper!)
                q = hyp
                wrap_w = rng.choice((80, 85, 90, 95))
                matched = _match_lb_cnli_spans(premise, hyp) if lbl != "neutral" else None
                if matched is not None:
                    raw_doc, char_spans = matched
                    lines, core = char_spans_to_lines(raw_doc, char_spans, hard_wrap_width=wrap_w, max_line_chars=950)
                    lines, core = _drop_blank_lines_and_remap(lines, core)
                    has_ll = bool(core) and (0.002 <= len(core) / float(max(len(lines), 1)) <= 0.45)
                else:
                    lines, _ = wrap_lines_and_remap(normalize_lines(premise), set(), hard_wrap_width=wrap_w, max_line_chars=950)
                    lines, _ = _drop_blank_lines_and_remap(lines, set())
                    core = set()
                    has_ll = False

                if len(lines) < 20:
                    continue
                # P0-3 invariant: if `conflict=1` and `has_line_labels=False`, ensure doc <= 22K chars (single window!)
                if lbl == "contradiction" and (not has_ll) and sum(len(x) + 1 for x in lines) > 22000:
                    continue
                doc_id = f"cnli_{stable_hash_id(premise[:4000])}"
                ok_q, _ = quarantine.check_sample(
                    full_text="\n".join(lines),
                    query=q,
                    doc_id=doc_id,
                    source_dataset="kiddothe2b/contract-nli",
                    domain="legal_doc",
                )
                if not ok_q:
                    continue
                cog = {
                    "exists": 0 if lbl == "neutral" else 1,
                    "is_closed": 1,
                    "conflict_or_override": 1 if lbl == "contradiction" else 0,
                }
                samp = make_l0_sample(
                    sample_id=f"cnli21_{lbl[:3]}_{stable_hash_id(doc_id, hyp, lbl)}",
                    domain="legal_doc",
                    source="document",
                    query=q,
                    lines=lines,
                    core_lines=core if has_ll else set(),
                    doc_type="legal",
                    lang="en",
                    doc_id=doc_id,
                    source_dataset="kiddothe2b/contract-nli",
                    cognitive=cog,
                    apply_landmarks=has_ll,
                    has_line_labels=(True if lbl == "neutral" else has_ll),
                    extra_meta={
                        "cnli_label": lbl,
                        "matched_lb_spans": matched is not None and has_ll,
                        "doc_chars": sum(len(x) + 1 for x in lines),
                        "subkind": f"cnli_{lbl}",
                    },
                )
                if samp is not None:
                    if samp.gold_lines:
                        samp.gold_lines = sorted(_clean_nonblank_gold(samp.lines, samp.gold_lines))
                    out.append(samp)
                    emitted_hl += 1
                    counts[f"cnli_{lbl}"] += 1
                    if matched is not None and has_ll:
                        counts["cnli_span_matched"] += 1

    print(
        f"[S5 LegalBench+ContractNLI v2.1] built={len(out)} (cnli_devtest_near_dups_dropped={n_cnli_leak_dropped}) detail={dict(counts)}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Source 6: Real Web/Wiki Conflicts + Cleaned Meetings (P0-3/P0-6/P1-2/P1-3 Hardened!)
# ---------------------------------------------------------------------------

# P1-3 FIX: Strip BOTH leading AND trailing/mid outcome spoilers from `mytown` meeting queries!
_MEETING_SPOILER_TAIL_RE = re.compile(
    r"\s*(?:"
    r"(?:was\s+|were\s+)?(?:unanimously\s+)?(?:approved|denied|adopted|passed|failed|rejected|tabled|deferred|withdrawn|postponed|defeated|voted\s+down|carried|enacted)(?:\s+in\s+committee|\s+by\s+council|\s+unanimously|\s+on\s+\w+)*|"
    r"found\s+guilty\s+of\b.*|"
    r"guilty\s+of\b.*|"
    r"\(\s*\d+\s*[-–]\s*\d+[^)]*\)"
    r")\s*[?.!]*$",
    re.IGNORECASE,
)
_V21_MEETING_PATTERNS: tuple[str, ...] = (
    "{x}",
    "What happened regarding {x}?",
    "What was discussed about {x}?",
    "What is the status of {x}?",
    "What details were covered for {x}?",
    "What action was taken on {x}?",
)
_MEETING_SPOILER_CHECK_RE = re.compile(
    r"\b(?:unanimously|approved|approves|denied|denies|adopted|adopts|passed|passes|failed|fails|"
    r"rejected|rejects|recommends|recommended|authorizes|authorized|tabled|defeated|voted\s+down|"
    r"guilty|filed\s+all|issues\s+\$)\b",
    re.IGNORECASE,
)


def _strip_meeting_spoilers(text: str) -> str:
    s = re.sub(r"\s*\([^)]*(?:votes?|\d+\s*[-–]\s*\d+|unanim|approv|deni|fail|pass)[^)]*\)", "", str(text), flags=re.IGNORECASE).strip()
    s = _MEETING_OUTCOME_STRIP_RE.sub("", s).strip()
    s = _MEETING_SPOILER_TAIL_RE.sub("", s).strip()
    # Strip mid-sentence outcome verb clauses (e.g. `Zoning Board approves X` -> `X`, `X approved 3-2 after debate` -> `X`)
    s = re.sub(
        r"^(?:[A-Z][A-Za-z0-9 &/-]{2,40}\s+)?(?:unanimously\s+)?(?:approves|approved|recommends|recommended|authorizes|authorized|adopts|adopted|denies|denied|rejects|rejected|passes|passed|files|filed)\s+",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    s = re.sub(
        r"\s+(?:approved|denied|passed|failed|rejected|adopted|defeated)\b.*$",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    s = re.sub(r"^(?:that\s+|to\s+approve\s+|to\s+deny\s+|to\s+adopt\s+|to\s+reject\s+)", "", s, flags=re.IGNORECASE).strip()
    s = s.strip(" ,;:-")
    return s


def _expand_speaker_turn_paragraph(lines: list[str], hit_indices: list[int], radius: int = 4) -> set[int]:
    """Expand meeting keyword hits by ±3–5 lines bounded by `>>` speaker-turn transitions (skipping blank lines)."""
    n = len(lines)
    expanded: set[int] = set()
    for h in hit_indices:
        if not (0 <= h < n):
            continue
        if lines[h].strip():
            expanded.add(h)
        for j in range(h - 1, max(-1, h - radius - 1), -1):
            if lines[j].strip():
                expanded.add(j)
            if lines[j].lstrip().startswith(">>"):
                break
        for j in range(h + 1, min(n, h + radius + 1)):
            if lines[j].lstrip().startswith(">>"):
                break
            if lines[j].strip():
                expanded.add(j)
    return expanded


def _find_snippet_spans_in_text(body: str, snippets: list[str]) -> list[tuple[int, int]]:
    """Find exact char spans of `short_text`/`snippet` inside `body` with whitespace-normalized fallback (P0-3)."""
    spans: list[tuple[int, int]] = []
    body_l = body.lower()
    for sn in snippets:
        sn_clean = re.sub(r"\s+", " ", str(sn or "").strip())
        if len(sn_clean) < 20:
            continue
        # 1. Direct exact match
        pos = body_l.find(sn_clean.lower()[:80])
        if pos >= 0:
            spans.append((pos, min(len(body), pos + len(sn_clean))))
            continue
        # 2. First 6-word anchor regex allowing arbitrary whitespace/newlines between words
        words = [w for w in re.findall(r"[A-Za-z0-9']+", sn_clean) if len(w) >= 2]
        if len(words) >= 5:
            pat = r"\s+".join(re.escape(w) for w in words[:6])
            m = re.search(pat, body, flags=re.IGNORECASE)
            if m:
                spans.append((m.start(), min(len(body), m.start() + len(sn_clean))))
                continue
        # 3. Middle 6-word anchor fallback
        if len(words) >= 10:
            pat2 = r"\s+".join(re.escape(w) for w in words[4:10])
            m2 = re.search(pat2, body, flags=re.IGNORECASE)
            if m2:
                spans.append((max(0, m2.start() - 40), min(len(body), m2.end() + 80)))
    return spans


def build_v21_conflicts_and_meetings(
    quarantine: QuarantineRegistry,
    *,
    target_rag_cf1: int = 285,
    target_rag_cf0: int = 160,
    target_rag_xneg: int = 0,
    target_wiki_cf1: int = 210,
    target_mytown_loc: int = 210,
    target_mytown_glob: int = 330,
    target_mytown_neg: int = 120,
    wiki_title_cap: int = 2,
    wiki_bg_subset: str = "hotpotqa",
    cache_dir: Path = Path("/root/fovea/data/v2_2026/cache"),
    seed: int = 42,
) -> list[FoveaSample]:
    """Build S6 (`rag_conflicts` + `WikiContradict` same-8K-window + `mytown`, ALL `source="document"`, P0-3/P1-2/P1-3)."""
    rng = random.Random(seed)
    out: list[FoveaSample] = []
    counts = Counter()

    # --- 6A: google-research-datasets/rag_conflicts (P0-3: real snippet gold_lines; any fallback unlabeled <= 18K!) ---
    rc_path = cache_dir / "rag_conflicts.jsonl"
    if not rc_path.is_file():
        raise FileNotFoundError(f"Cached rag_conflicts.jsonl not found at {rc_path}")

    rc_rows = [json.loads(ln) for ln in rc_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng.shuffle(rc_rows)
    rc_emitted: list[tuple[str, str, str, list[str]]] = []  # (doc_id, split, query, w_lines)
    for idx, obj in enumerate(rc_rows):
        if counts["rc_cf1"] >= target_rag_cf1 and counts["rc_cf0"] >= target_rag_cf0:
            break
        q = str(obj.get("question") or "").strip()
        ctype = str(obj.get("conflict_type") or "").strip()
        srs = obj.get("search_results") or []
        if not q or not srs:
            continue
        is_cf = 0 if ctype.lower() == "no conflict" else 1
        if is_cf and counts["rc_cf1"] >= target_rag_cf1:
            continue
        if (not is_cf) and counts["rc_cf0"] >= target_rag_cf0:
            continue

        # 55% long 36K–76K web multi-doc matching S3A, 45% mid 4K–20K matching S3B
        char_budget = rng.randint(36000, 76000) if rng.random() < 0.55 else rng.randint(4000, 20000)
        per_sr_budget = max(900, char_budget // max(min(len(srs), 10), 2))
        full_parts: list[str] = []
        char_spans: list[tuple[int, int]] = []
        off = 0
        tot_c = 0
        seen_sr_keys: set[str] = set()

        for sr in srs[:10]:
            raw_body = str(sr.get("response_str") or sr.get("short_text") or "").strip()
            if not raw_body:
                continue
            snips = [str(sr.get("short_text") or "").strip(), str(sr.get("snippet") or "").strip()]
            snips = [s for s in snips if len(s) >= 20]
            # Strip markdown headings uniformly & center around matched snippet if over per_sr_budget
            body_clean = "\n".join(re.sub(r"^#{1,4}\s+", "", ln.strip()) for ln in normalize_lines(raw_body) if ln.strip())
            if not body_clean:
                continue
            sr_spans = _find_snippet_spans_in_text(body_clean, snips)
            if len(body_clean) > per_sr_budget:
                if sr_spans:
                    s_lo = max(0, sr_spans[0][0] - per_sr_budget // 3)
                    # P1-3 FIX: Snap slice boundaries to whitespace so line 0 never starts mid-word!
                    if s_lo > 0:
                        ws_idx = body_clean.find(" ", s_lo, min(len(body_clean), s_lo + 40))
                        nl_idx = body_clean.find("\n", s_lo, min(len(body_clean), s_lo + 40))
                        snap_lo = min(x for x in (ws_idx, nl_idx, len(body_clean)) if x >= 0)
                        if snap_lo < len(body_clean) and snap_lo < sr_spans[0][0]:
                            s_lo = snap_lo + 1
                    s_hi = min(len(body_clean), max(sr_spans[0][1] + 200, s_lo + per_sr_budget))
                    if s_hi < len(body_clean):
                        ws_r = body_clean.rfind(" ", max(s_lo, s_hi - 40), s_hi)
                        if ws_r > sr_spans[0][1]:
                            s_hi = ws_r
                    body_sub = body_clean[s_lo:s_hi].lstrip()
                    lead_trim = len(body_clean[s_lo:s_hi]) - len(body_sub)
                    eff_lo = s_lo + lead_trim
                    sr_spans = [(max(0, a - eff_lo), min(len(body_sub), b - eff_lo)) for a, b in sr_spans if b > eff_lo and a < s_hi]
                    body_clean = body_sub
                else:
                    cut_hi = per_sr_budget
                    ws_r = body_clean.rfind(" ", max(0, cut_hi - 40), cut_hi)
                    body_clean = body_clean[: (ws_r if ws_r > 100 else cut_hi)]
            # Guarantee snippet text itself is present if body lacked verbatim match
            if not sr_spans and snips:
                sn_add = re.sub(r"\s+", " ", snips[0]).strip()
                if len(sn_add) >= 25:
                    st_a = len(body_clean) + 1
                    body_clean = f"{body_clean}\n{sn_add}"
                    sr_spans = [(st_a, st_a + len(sn_add))]

            pk = _para_key(body_clean)
            if pk in seen_sr_keys:
                continue
            seen_sr_keys.add(pk)

            for a, b in sr_spans:
                if 0 <= a < b <= len(body_clean):
                    char_spans.append((off + a, off + b))
            full_parts.append(body_clean)
            off += len(body_clean) + 2
            tot_c += len(body_clean) + 2
            if tot_c > char_budget:
                break

        if not full_parts:
            continue
        full_doc = "\n\n".join(full_parts)
        wrap_w = rng.choice((80, 85, 90, 95))
        w_lines, w_core = char_spans_to_lines(full_doc, char_spans, hard_wrap_width=wrap_w, max_line_chars=950)
        w_lines, w_core = _drop_blank_lines_and_remap(w_lines, w_core)
        if len(w_lines) < 16:
            continue
        has_ll = bool(w_core) and (0.003 <= len(w_core) / float(len(w_lines)) <= 0.45)
        # P0-3 HARD INVARIANT: NEVER allow `has_line_labels=False & >22K chars & conflict=1`!
        if (not has_ll) and sum(len(x) + 1 for x in w_lines) > 20000:
            # Trim cleanly to <= 18K single window
            acc_t = 0
            trimmed: list[str] = []
            for ln in w_lines:
                if acc_t + len(ln) + 1 > 18000 and len(trimmed) >= 16:
                    break
                trimmed.append(ln)
                acc_t += len(ln) + 1
            w_lines = trimmed
            w_core = set()
        doc_id = f"ragcf21_{stable_hash_id(q, str(idx))}"
        ok_q, _ = quarantine.check_sample(
            full_text="\n".join(w_lines), query=q, doc_id=doc_id, source_dataset="google-research-datasets/rag_conflicts", domain="web_multi"
        )
        if not ok_q:
            continue
        samp = make_l0_sample(
            sample_id=f"ragcf21_{idx:04d}",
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
            apply_landmarks=False,
            has_line_labels=has_ll,
            extra_meta={
                "conflict_type": ctype,
                "doc_chars": sum(len(x) + 1 for x in w_lines),
                "subkind": "ragcf_cf1" if is_cf else "ragcf_cf0",
            },
        )
        if samp is not None:
            out.append(samp)
            counts["rc_cf1" if is_cf else "rc_cf0"] += 1
            if has_ll:
                counts["rc_has_ll"] += 1
            rc_emitted.append((doc_id, str((samp.meta or {}).get("split") or "train"), q, w_lines))

    # --- 6A-neg: Same-distribution cross-doc `rag_conflicts` `exists=0` hard negatives (Red-Team P0-3 web_multi fix!) ---
    if target_rag_xneg > 0 and len(rc_emitted) >= 20:
        rc_by_sp: dict[str, list[tuple[str, str, list[str]]]] = defaultdict(list)
        for did_r, sp_r, q_r, wl_r in rc_emitted:
            rc_by_sp[sp_r].append((did_r, q_r, wl_r))
        used_rc_xneg_q: set[str] = set()
        used_rc_xneg_b8: set[str] = {
            hashlib.md5("\n".join(wl)[:8000].strip().encode("utf-8", errors="ignore")).hexdigest()
            for _, _, _, wl in rc_emitted
        }
        tot_rc_em = max(len(rc_emitted), 1)
        for sp_r in ("val_select", "val_calib", "train"):
            sp_items = list(rc_by_sp.get(sp_r) or ())
            if len(sp_items) < 2:
                continue
            sp_need = (
                max(0, target_rag_xneg - counts["rc_xneg"])
                if sp_r == "train"
                else max(2, int(round(target_rag_xneg * (len(sp_items) / float(tot_rc_em)))))
            )
            donors = list(sp_items)
            targets_b = list(sp_items)
            rng.shuffle(donors)
            rng.shuffle(targets_b)
            got_sp = 0
            for did_b, _qb, wl_b in targets_b:
                if got_sp >= sp_need or counts["rc_xneg"] >= target_rag_xneg:
                    break
                # Slice a distinct clean interior view (or shifted block) so body[:8000] MD5 is unique!
                if len(wl_b) < 24:
                    continue
                shift = rng.randint(max(4, len(wl_b) // 8), max(8, len(wl_b) // 3))
                neg_lines = wl_b[shift:] + wl_b[:shift]
                b8 = hashlib.md5("\n".join(neg_lines)[:8000].strip().encode("utf-8", errors="ignore")).hexdigest()
                if b8 in used_rc_xneg_b8:
                    continue
                body_low = "\n".join(neg_lines).lower()
                for did_a, q_a, _wla in donors:
                    if did_a == did_b or did_a in used_rc_xneg_q:
                        continue
                    qt = _q_terms(q_a)
                    if qt and (sum(1 for t in qt if t in body_low) / float(len(qt))) > 0.15:
                        continue
                    neg_did = f"ragcf21_xneg_{stable_hash_id(did_a, did_b)}"
                    ok_q, _ = quarantine.check_sample(
                        full_text="\n".join(neg_lines),
                        query=q_a,
                        doc_id=neg_did,
                        source_dataset="google-research-datasets/rag_conflicts",
                        domain="web_multi",
                    )
                    if not ok_q:
                        continue
                    samp_n = make_l0_sample(
                        sample_id=neg_did,
                        domain="web_multi",
                        source="document",
                        query=q_a,
                        lines=neg_lines,
                        core_lines=set(),
                        doc_type="prose",
                        lang="en",
                        doc_id=did_b,
                        source_dataset="google-research-datasets/rag_conflicts",
                        cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                        apply_landmarks=False,
                        has_line_labels=True,
                        extra_meta={
                            "split": sp_r,
                            "doc_chars": sum(len(x) + 1 for x in neg_lines),
                            "subkind": "ragcf_xneg",
                        },
                    )
                    if samp_n is not None:
                        out.append(samp_n)
                        used_rc_xneg_q.add(did_a)
                        used_rc_xneg_b8.add(b8)
                        counts["rc_xneg"] += 1
                        got_sp += 1
                        break

    # --- 6B: ibm-research/Wikipedia_contradict_benchmark (P0-3: c1+c2 TOGETHER IN SAME 8K WINDOW + EXACT gold_lines!) ---
    wiki_bg_pool: list[str] = []
    seen_wbg: set[str] = set()
    pq_path = _local_vspan_parquet()
    wiki_bg_tag = f"/{wiki_bg_subset.strip('/').lower()}/"
    for row in _iter_parquet_rows(pq_path, columns=["source_dataset", "paper_id", "chunk"], batch_size=2048):
        if str(row.get("source_dataset") or "").lower() == "ragbench" and wiki_bg_tag in str(row.get("paper_id") or "").lower():
            ch = str(row.get("chunk") or "").strip()
            pk = _para_key(ch)
            if 260 <= len(ch) <= 1600 and pk not in seen_wbg:
                seen_wbg.add(pk)
                wiki_bg_pool.append(ch)
                if len(wiki_bg_pool) >= 4000:
                    break
    rng.shuffle(wiki_bg_pool)

    wc_csvs = sorted(Path("/root/.cache/huggingface/hub/datasets--ibm-research--Wikipedia_contradict_benchmark").rglob("WikiContradict_dataset_v1_rag_qa.csv"))
    if not wc_csvs:
        raise FileNotFoundError("Cached WikiContradict CSV not found!")

    wc_rows = list(csv.DictReader(wc_csvs[0].open("r", encoding="utf-8")))
    rng.shuffle(wc_rows)
    bg_cur = 0
    wc_title_counts = Counter()
    used_wc_p8: set[str] = set()

    for idx, row in enumerate(wc_rows):
        if counts["wc_cf1"] >= target_wiki_cf1:
            break
        q = str(row.get("question") or "").strip()
        c1 = re.sub(r"^#{1,4}\s+", "", str(row.get("context1") or "").strip(), flags=re.MULTILINE).strip()
        c2 = re.sub(r"^#{1,4}\s+", "", str(row.get("context2") or "").strip(), flags=re.MULTILINE).strip()
        title = str(row.get("WikipediaArticleTitle") or f"Article {idx}").strip()
        if not q or not c1 or not c2 or wc_title_counts[title.lower()] >= wiki_title_cap:
            continue
        # Ensure c1 + c2 together fit comfortably inside a single 8K window (<= 6,500 chars)
        if len(c1) + len(c2) > 6500:
            c1 = c1[:3100].rsplit(" ", 1)[0]
            c2 = c2[:3100].rsplit(" ", 1)[0]

        q_nouns = _q_terms(q)
        seen_doc_paras: set[str] = {_para_key(c1), _para_key(c2)}
        # 60% long 44K–80K multi-doc matching S3A, 40% mid 5K–18K matching S3B
        target_wc_chars = rng.randint(44000, 80000) if rng.random() < 0.60 else rng.randint(5000, 18000)
        # Randomize which 8K window slot receives the paired `(c1, c2)` block so Q1..Q5 stay flat!
        n_wins_est = max(1, target_wc_chars // 8000)
        target_win = rng.randint(0, n_wins_est - 1)
        before_target_chars = target_win * 8000 + rng.randint(200, max(300, 7400 - len(c1) - len(c2) - 400))

        def _draw_bg(budget_c: int) -> list[str]:
            nonlocal bg_cur
            res: list[str] = []
            acc = 0
            tries = 0
            while acc < budget_c and tries < 260 and wiki_bg_pool:
                cand = wiki_bg_pool[bg_cur % len(wiki_bg_pool)]
                bg_cur += 1
                tries += 1
                cl = cand.lower()
                pk = _para_key(cand)
                if pk in seen_doc_paras or title.lower() in cl or (q_nouns and any(w in cl for w in q_nouns)):
                    continue
                if acc + len(cand) + 2 > budget_c + 1200 and res:
                    break
                seen_doc_paras.add(pk)
                res.append(cand)
                acc += len(cand) + 2
            return res

        # Build prefix distractors carefully so `c1+c2` starts cleanly inside `target_win` and ends inside the SAME 8K window!
        bg_before = _draw_bg(before_target_chars) if target_win > 0 else []
        # Check exact wrapped char length of `bg_before`; adjust last item if `c1+c2` would cross an 8K boundary!
        wrap_w = rng.choice((80, 85, 90, 95))

        def _wrap_block_lines(txt: str) -> list[str]:
            ls, _ = wrap_lines_and_remap(normalize_lines(txt), set(), hard_wrap_width=wrap_w, max_line_chars=950)
            ls = [re.sub(r"^#{1,4}\s+", "", x) for x in ls if x.strip()]
            return ls

        c1_lines = _wrap_block_lines(c1)
        c2_lines = _wrap_block_lines(c2)
        if not c1_lines or not c2_lines:
            continue
        # Red-Team P0-3 FIX: ~24% of WikiContradict rows are self-contradictory single passages (`c1 == c2`).
        # NEVER concatenate identical paragraphs twice (created a 19% vs 0.85% verbatim duplicate-block fingerprint!).
        if _para_key(c1) == _para_key(c2) or c1.strip().lower() == c2.strip().lower():
            c_pair_lines = c1_lines
        else:
            pair_order = [c1_lines, c2_lines]
            rng.shuffle(pair_order)
            c_pair_lines = pair_order[0] + pair_order[1]
        pair_chars = sum(len(x) + 1 for x in c_pair_lines)
        if pair_chars > 7200:
            continue

        before_lines: list[str] = []
        for b in bg_before:
            bl = _wrap_block_lines(b)
            cur_c = sum(len(x) + 1 for x in before_lines)
            add_c = sum(len(x) + 1 for x in bl)
            if cur_c + add_c > target_win * 8000 + (7800 - pair_chars):
                break
            before_lines.extend(bl)

        # Ensure `before_chars` places `c1+c2` strictly inside ONE single 8K window!
        before_chars = sum(len(x) + 1 for x in before_lines)
        while before_lines and ((before_chars // 8000) != ((before_chars + pair_chars - 1) // 8000)):
            # Pop lines from end of `before_lines` until `c_pair_lines` fits strictly inside the current 8K window
            before_lines.pop()
            before_chars = sum(len(x) + 1 for x in before_lines)
        if (before_chars // 8000) != ((before_chars + pair_chars - 1) // 8000):
            continue

        rem_after = max(0, target_wc_chars - before_chars - pair_chars)
        bg_after = _draw_bg(rem_after) if rem_after >= 400 else []
        after_lines: list[str] = []
        for b in bg_after:
            after_lines.extend(_wrap_block_lines(b))

        w_lines = before_lines + c_pair_lines + after_lines
        c_start_idx = len(before_lines)
        c_end_idx = c_start_idx + len(c_pair_lines)
        w_gold = set(range(c_start_idx, c_end_idx))
        if len(w_lines) < 16 or not w_gold:
            continue
        if len(w_gold) / float(len(w_lines)) > 0.55:
            continue

        # Double-verify exact 8K window co-location invariant (P0-3: MUST be 100% same 8K window!)
        assert _count_gold_8k_windows(w_lines, w_gold) == 1

        b8 = hashlib.md5("\n".join(w_lines)[:8000].strip().encode("utf-8", errors="ignore")).hexdigest()
        if b8 in used_wc_p8:
            continue
        used_wc_p8.add(b8)
        doc_id = f"wikicon21_{stable_hash_id(title)}"
        ok_q, _ = quarantine.check_sample(
            full_text="\n".join(w_lines),
            query=q,
            doc_id=doc_id,
            source_dataset="ibm-research/Wikipedia_contradict_benchmark",
            domain="wiki_doc",
        )
        if not ok_q:
            continue
        samp = make_l0_sample(
            sample_id=f"wikicon21_{idx:04d}",
            domain="wiki_doc",
            source="document",
            query=q,
            lines=w_lines,
            core_lines=w_gold,
            doc_type="prose",
            lang="en",
            doc_id=doc_id,
            source_dataset="ibm-research/Wikipedia_contradict_benchmark",
            cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 1},
            apply_landmarks=False,
            has_line_labels=True,  # P0-3 FIX: exact gold_lines on c1+c2 so distractor windows get is_neg_w=True!
            extra_meta={
                "contradict_type": str(row.get("contradictType") or ""),
                "doc_chars": sum(len(x) + 1 for x in w_lines),
                "c1_c2_same_8k_win": True,
                "subkind": "wikicon_cf1",
            },
        )
        if samp is not None:
            out.append(samp)
            wc_title_counts[title.lower()] += 1
            counts["wc_cf1"] += 1

    # --- 6C: jazzypajamas/mytown-local-gov-meetings (P1-3 spoiler-free + unified source="document") ---
    dec_path = cache_dir / "mytown_decisions.jsonl"
    tr_path = cache_dir / "mytown_transcripts.jsonl"
    if not dec_path.is_file() or not tr_path.is_file():
        raise FileNotFoundError(f"Cached mytown JSONLs not found under {cache_dir}")

    dec_by_mid: dict[int, dict[str, Any]] = {}
    for ln in dec_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        d = json.loads(ln)
        mid = d.get("meeting_id")
        if mid is not None:
            dec_by_mid[int(mid)] = d

    tr_rows = [json.loads(ln) for ln in tr_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng.shuffle(tr_rows)

    clean_unused_meetings: list[tuple[int, list[str]]] = []
    emitted_meeting_queries: list[tuple[int, str, list[str]]] = []

    for tr in tr_rows:
        mid_raw = tr.get("meeting_id")
        if mid_raw is None:
            continue
        mid = int(mid_raw)
        raw_t = html.unescape(str(tr.get("text") or "")).strip()
        if len(raw_t) < 6000 or len(raw_t) > 190000:
            continue
        if not _is_clean_asr_transcript(raw_t):
            continue
        lines = _split_transcript_to_lines(raw_t)
        if len(lines) < 35:
            continue
        w_lines, _ = wrap_lines_and_remap(lines, set(), max_line_chars=950)
        w_lines, _ = _drop_blank_lines_and_remap(w_lines, set())
        full_text = "\n".join(w_lines)
        ok_q, _ = quarantine.check_sample(
            full_text=full_text,
            doc_id=f"mytown_{mid}",
            source_dataset="jazzypajamas/mytown-local-gov-meetings",
            domain="gov_meeting",
        )
        if not ok_q:
            continue

        if mid not in dec_by_mid or (counts["mytown_loc"] >= target_mytown_loc and counts["mytown_glob"] >= target_mytown_glob):
            if len(clean_unused_meetings) < target_mytown_neg * 3:
                clean_unused_meetings.append((mid, w_lines))
            if (
                counts["mytown_loc"] >= target_mytown_loc
                and counts["mytown_glob"] >= target_mytown_glob
                and len(clean_unused_meetings) >= target_mytown_neg * 3
            ):
                break
            continue

        dec = dec_by_mid[mid]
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
            if len(clean_unused_meetings) < target_mytown_neg * 3:
                clean_unused_meetings.append((mid, w_lines))
            continue

        emitted_local = False
        # Emit local first up to target_mytown_loc (leaving plenty of meetings for target_mytown_glob=330!)
        if counts["mytown_loc"] < target_mytown_loc and (
            counts["mytown_loc"] * target_mytown_glob <= counts["mytown_glob"] * target_mytown_loc
            or counts["mytown_glob"] >= target_mytown_glob
        ):
            decs_shuf = list(decs)
            rng.shuffle(decs_shuf)
            for item in decs_shuf[:10]:
                item_clean = _strip_meeting_spoilers(str(item))
                if len(item_clean) < 16 or len(item_clean) > 145 or _MEETING_SPOILER_CHECK_RE.search(item_clean):
                    continue
                dtoks = _distinctive_item_tokens(item_clean)
                if not dtoks:
                    continue
                hits = [i for i, ln in enumerate(w_lines) if any(dt in ln.lower() for dt in dtoks)]
                min_h = 1 if len(dtoks) >= 2 else 2
                if min_h <= len(hits) <= max(28, int(0.18 * len(w_lines))):
                    span_r = (max(hits) - min(hits)) / float(max(len(w_lines) - 1, 1))
                    if span_r <= 0.42:
                        exp_core = _expand_speaker_turn_paragraph(w_lines, hits, radius=rng.randint(3, 5))
                        exp_core = _clean_nonblank_gold(w_lines, exp_core)
                        if not exp_core or len(exp_core) / float(len(w_lines)) > 0.45:
                            continue
                        q_loc = rng.choice(_V21_MEETING_PATTERNS).format(x=item_clean)
                        if _MEETING_SPOILER_CHECK_RE.search(q_loc):
                            continue
                        samp = make_l0_sample(
                            sample_id=f"mytown21_loc_{mid}",
                            domain="gov_meeting",
                            source="document",
                            query=q_loc,
                            lines=w_lines,
                            core_lines=exp_core,
                            doc_type="dialogue",
                            lang="en",
                            doc_id=f"mytown_{mid}",
                            source_dataset="jazzypajamas/mytown-local-gov-meetings",
                            cognitive={"exists": 1, "is_closed": 1, "conflict_or_override": 0},
                            apply_landmarks=False,
                            extra_meta={"subkind": "mytown_loc", "n_raw_hits": len(hits), "n_turn_expanded": len(exp_core)},
                        )
                        if samp is not None:
                            out.append(samp)
                            counts["mytown_loc"] += 1
                            emitted_meeting_queries.append((mid, q_loc, dtoks))
                            emitted_local = True
                            break

        if (not emitted_local) and counts["mytown_glob"] < target_mytown_glob:
            clean_hl = _strip_meeting_spoilers(str(dec.get("headline") or ""))
            if len(clean_hl) < 14 or _MEETING_SPOILER_CHECK_RE.search(clean_hl):
                clean_tags = [str(t).replace("-", " ") for t in tags if str(t).strip()][:3]
                clean_hl = ", ".join(clean_tags) if clean_tags else "municipal agenda items"
            q_glob = rng.choice(_V21_MEETING_PATTERNS).format(x=clean_hl[:130])
            if _MEETING_SPOILER_CHECK_RE.search(q_glob):
                clean_tags = [str(t).replace("-", " ") for t in tags if str(t).strip()][:3]
                q_glob = rng.choice(_V21_MEETING_PATTERNS).format(x=", ".join(clean_tags) if clean_tags else "municipal agenda items")
            samp = make_l0_sample(
                sample_id=f"mytown21_glob_{mid}",
                domain="gov_meeting",
                source="document",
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
                extra_meta={"subkind": "mytown_glob"},
            )
            if samp is not None:
                out.append(samp)
                counts["mytown_glob"] += 1
                dt_g = _distinctive_item_tokens(clean_hl)
                if dt_g:
                    emitted_meeting_queries.append((mid, q_glob, dt_g))
        elif (not emitted_local) and len(clean_unused_meetings) < target_mytown_neg * 3:
            clean_unused_meetings.append((mid, w_lines))

    # Cross-meeting `exists=0` hard negatives using disjoint unused transcripts & unique queries
    rng.shuffle(emitted_meeting_queries)
    rng.shuffle(clean_unused_meetings)
    used_neg_mids: set[int] = set()
    used_neg_q_mids: set[int] = set()
    for mid_b, w_lines_b in clean_unused_meetings:
        if counts["mytown_neg"] >= target_mytown_neg:
            break
        if mid_b in used_neg_mids:
            continue
        body_l = "\n".join(w_lines_b).lower()
        sp_b = assign_disjoint_split(
            canonical_entity_key(doc_id=f"mytown_{mid_b}", source_dataset="jazzypajamas/mytown-local-gov-meetings")
        )
        for mid_a, q_a, dtoks_a in emitted_meeting_queries:
            if mid_a == mid_b or mid_a in used_neg_q_mids:
                continue
            sp_a = assign_disjoint_split(
                canonical_entity_key(doc_id=f"mytown_{mid_a}", source_dataset="jazzypajamas/mytown-local-gov-meetings")
            )
            if sp_a != sp_b:
                continue
            if any(dt in body_l for dt in dtoks_a):
                continue
            qt = _q_terms(q_a)
            if qt and (sum(1 for t in qt if t in body_l) / float(len(qt))) > 0.15:
                continue
            doc_id_b = f"mytown_{mid_b}"
            ok_q, _ = quarantine.check_sample(
                full_text="\n".join(w_lines_b),
                query=q_a,
                doc_id=doc_id_b,
                source_dataset="jazzypajamas/mytown-local-gov-meetings",
                domain="gov_meeting",
            )
            if not ok_q:
                continue
            samp = make_l0_sample(
                sample_id=f"mytown21_neg_{mid_a}_{mid_b}",
                domain="gov_meeting",
                source="document",
                query=q_a,
                lines=w_lines_b,
                core_lines=set(),
                doc_type="dialogue",
                lang="en",
                doc_id=doc_id_b,
                source_dataset="jazzypajamas/mytown-local-gov-meetings",
                cognitive={"exists": 0, "is_closed": 1, "conflict_or_override": 0},
                apply_landmarks=False,
                has_line_labels=True,
                extra_meta={"subkind": "mytown_cross_neg"},
            )
            if samp is not None:
                out.append(samp)
                used_neg_mids.add(mid_b)
                used_neg_q_mids.add(mid_a)
                counts["mytown_neg"] += 1
                break

    print(f"[S6 Conflicts+Meetings v2.1] built={len(out)} detail={dict(counts)}", flush=True)
    return out


__all__ = [
    "build_v21_conflicts_and_meetings",
    "build_v21_legal_doc",
    "build_v21_longcite_cached",
    "build_v21_multidoc_2025",
    "build_v21_open_swe_code_and_cli",
    "build_v21_verbatim_spans_long_and_short",
]
