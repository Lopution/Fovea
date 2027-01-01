"""Gate 4: 100% Deterministic Structural Landmark Closure (Zero-LLM Hallucination).

Never rely on an LLM to remember enclosing braces, function/class signatures, Markdown heading stacks,
or CSV table headers/units. This module deterministically binds minimal enclosing landmarks around
verified `core_lines` (0-based line indices):
  - Multi-language code (`tree-sitter` via `tree-sitter-language-pack`): direct enclosing defs/classes/control-flow
    headers & matching closing braces + directly referenced top-level imports (bounded <= max_extra_per_cluster)
  - Prose / Markdown / Legal / Academic docs: active ancestor heading stack + figure/table captions
  - Tables (CSV / TSV / Markdown): CONDITIONAL header + unit row binding (ONLY when table contains a core line!)
  - Logs / Diffs / Dialogues: traceback frame heads, `diff --git` + `@@` hunk heads, speaker turn heads
"""
from __future__ import annotations

import re
from typing import Any

# Tree-sitter node types considered enclosing structural landmarks across Python/TS/JS/Go/Rust/Java/C/C++
_TS_ENCLOSING_TYPES: frozenset[str] = frozenset(
    {
        # Definitions
        "function_definition",
        "async_function_definition",
        "function_declaration",
        "function_item",
        "method_definition",
        "method_declaration",
        "class_definition",
        "class_declaration",
        "struct_item",
        "struct_specifier",
        "enum_item",
        "enum_declaration",
        "impl_item",
        "interface_declaration",
        "trait_item",
        "namespace_definition",
        # Control flow
        "if_statement",
        "elif_clause",
        "else_clause",
        "if_expression",
        "try_statement",
        "except_clause",
        "catch_clause",
        "finally_clause",
        "with_statement",
        "for_statement",
        "while_statement",
        "match_statement",
        "match_expression",
        "switch_statement",
    }
)

_TS_SKELETON_TYPES: frozenset[str] = frozenset(
    {
        "function_definition",
        "async_function_definition",
        "function_declaration",
        "function_item",
        "method_definition",
        "method_declaration",
        "class_definition",
        "class_declaration",
        "struct_item",
        "struct_specifier",
        "enum_item",
        "impl_item",
        "interface_declaration",
        "trait_item",
        "import_statement",
        "import_from_statement",
        "import_declaration",
        "use_declaration",
        "preproc_include",
    }
)

_LANG_MAP: dict[str, str] = {
    "py": "python",
    "python": "python",
    "ts": "typescript",
    "tsx": "tsx",
    "typescript": "typescript",
    "js": "javascript",
    "jsx": "javascript",
    "javascript": "javascript",
    "go": "go",
    "golang": "go",
    "rs": "rust",
    "rust": "rust",
    "java": "java",
    "c": "c",
    "cpp": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "hpp": "cpp",
}

_BRACE_LANGS: frozenset[str] = frozenset({"typescript", "tsx", "javascript", "go", "rust", "java", "c", "cpp"})
_MD_HEAD_RE = re.compile(r"^(#{1,6})\s+\S")
_LEGAL_HEAD_RE = re.compile(
    r"^(?:(?:ARTICLE|SECTION|CHAPTER|PART|CLAUSE|EXHIBIT|APPENDIX)\s+[0-9IVXLA-Z]+|\d+(?:\.\d+){0,3}\s+[A-Z])",
    re.IGNORECASE,
)
_LATEX_HEAD_RE = re.compile(r"^\\((?:sub){0,2}section|chapter)\*?\{")
_TABLE_UNIT_RE = re.compile(r"\b(?:in\s+(?:thousands|millions|billions)|usd|eur|cny|%|currency|table\s+\d+)\b", re.IGNORECASE)
_DIFF_FILE_RE = re.compile(r"^(?:diff --git |--- [ab]/|\+\+\+ [ab]/)")
_DIFF_HUNK_RE = re.compile(r"^@@\s+-\d+")
_TRACEBACK_RE = re.compile(r"^(?:Traceback \(most recent call last\):|Caused by:|goroutine \d+|panic:|thread ')")
_SPEAKER_RE = re.compile(r"^(?:[A-Z][A-Za-z0-9_ .-]{1,32}|Speaker\s+\d+|User|Assistant)\s*:")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")
_IMPORT_STOPWORDS: frozenset[str] = frozenset(
    {"import", "from", "as", "export", "use", "include", "require", "const", "let", "var", "default", "package", "type"}
)
_PARSER_CACHE: dict[str, Any] = {}


def _get_ts_parser(lang: str) -> Any | None:
    canon = _LANG_MAP.get((lang or "").strip().lower())
    if not canon:
        return None
    if canon in _PARSER_CACHE:
        return _PARSER_CACHE[canon]
    try:
        from tree_sitter import Parser
        from tree_sitter_language_pack import get_language

        p = Parser(get_language(canon))
        _PARSER_CACHE[canon] = p
        return p
    except Exception:
        return None


def _cluster_lines(core_lines: set[int], gap: int = 3) -> list[list[int]]:
    if not core_lines:
        return []
    s = sorted(core_lines)
    clusters: list[list[int]] = [[s[0]]]
    for li in s[1:]:
        if li - clusters[-1][-1] <= gap:
            clusters[-1].append(li)
        else:
            clusters.append([li])
    return clusters


def close_code_landmarks(
    lines: list[str],
    core_lines: set[int] | list[int],
    *,
    lang: str = "python",
    max_extra_per_cluster: int = 12,
) -> tuple[set[int], set[int]]:
    """Deterministically bind enclosing AST headers/braces & directly used imports around `core_lines`.

    Returns `(all_kept_lines, landmark_only_lines)` (0-based indices).
    """
    n = len(lines)
    core = {int(i) for i in core_lines if 0 <= int(i) < n}
    if not core or n == 0:
        return set(), set()

    canon = _LANG_MAP.get((lang or "python").strip().lower(), "python")
    parser = _get_ts_parser(canon)
    landmarks: set[int] = set()

    if parser is not None:
        src_bytes = "\n".join(lines).encode("utf-8", errors="replace")
        tree = parser.parse(src_bytes)
        root = tree.root_node

        # Collect enclosing nodes + top-level import lines once in O(AST)
        enclosing_nodes: list[tuple[int, int]] = []  # (start_row, end_row)
        import_rows: list[tuple[int, set[str]]] = []

        stack = [root]
        while stack:
            nd = stack.pop()
            ntype = nd.type
            s_row = int(nd.start_point[0])
            e_row = int(nd.end_point[0])
            if ntype in _TS_ENCLOSING_TYPES and s_row < n:
                enclosing_nodes.append((s_row, min(e_row, n - 1)))
            if ntype in ("import_statement", "import_from_statement", "import_declaration", "use_declaration", "preproc_include"):
                if s_row < n:
                    toks = set(_IDENT_RE.findall(lines[s_row])) - _IMPORT_STOPWORDS
                    if toks:
                        import_rows.append((s_row, toks))
            for ch in nd.children:
                stack.append(ch)

        for cluster in _cluster_lines(core):
            c_min, c_max = cluster[0], cluster[-1]
            c_extra: list[int] = []
            # Find tightest-to-outermost enclosing scopes covering any line in this cluster
            enclosing = [
                (sr, er)
                for sr, er in enclosing_nodes
                if sr <= c_min and er >= c_max and (sr < c_min or er > c_max)
            ]
            # Sort innermost first so tightest structural ancestors get priority under the <=12L cap
            enclosing.sort(key=lambda pair: (pair[1] - pair[0], -pair[0]))
            for sr, er in enclosing:
                if sr not in core and sr not in c_extra and len(c_extra) < max_extra_per_cluster:
                    c_extra.append(sr)
                # When AST start_row is a decorator/annotation (`@Test`, `@staticmethod`, `#[test]`),
                # also bind the actual signature line immediately following decorator lines!
                sig_row = sr
                while sig_row < min(er, n - 1) and lines[sig_row].lstrip().startswith(("@", "#[")):
                    sig_row += 1
                if sig_row != sr and sig_row not in core and sig_row not in c_extra and len(c_extra) < max_extra_per_cluster:
                    c_extra.append(sig_row)
                # For brace languages, preserve closing brace line of directly enclosing block
                if canon in _BRACE_LANGS and er not in core and er not in c_extra and len(c_extra) < max_extra_per_cluster:
                    if "}" in lines[er]:
                        c_extra.append(er)

            # Bind directly referenced top-level imports (exact identifier match against cluster body)
            cluster_idents: set[str] = set()
            for ci in cluster:
                cluster_idents.update(_IDENT_RE.findall(lines[ci]))
            for imp_row, imp_toks in import_rows:
                if len(c_extra) >= max_extra_per_cluster:
                    break
                if imp_row not in core and imp_row not in c_extra and (imp_toks & cluster_idents):
                    c_extra.append(imp_row)
            landmarks.update(c_extra)
    else:
        # Clean indentation-ancestor fallback for unsupported DSLs
        for cluster in _cluster_lines(core):
            c_min = cluster[0]
            cur_ind = len(lines[c_min]) - len(lines[c_min].lstrip(" \t"))
            added = 0
            for j in range(c_min - 1, -1, -1):
                if added >= max_extra_per_cluster:
                    break
                st = lines[j].lstrip(" \t")
                if not st or st.startswith(("#", "//")):
                    continue
                ind = len(lines[j]) - len(st)
                if ind < cur_ind:
                    landmarks.add(j)
                    cur_ind = ind
                    added += 1
                    if cur_ind == 0:
                        break

    landmarks -= core
    return core | landmarks, landmarks


def extract_code_skeleton(lines: list[str], *, lang: str = "python", max_lines: int = 80) -> set[int]:
    """Deterministic structural skeleton fallback (`label_mode='skeleton'`) using real tree-sitter AST."""
    n = len(lines)
    if n == 0:
        return set()
    canon = _LANG_MAP.get((lang or "python").strip().lower(), "python")
    parser = _get_ts_parser(canon)
    skel: set[int] = set()
    if parser is not None:
        tree = parser.parse("\n".join(lines).encode("utf-8", errors="replace"))
        stack = [tree.root_node]
        while stack:
            nd = stack.pop()
            if nd.type in _TS_SKELETON_TYPES:
                r = int(nd.start_point[0])
                if 0 <= r < n:
                    skel.add(r)
            for ch in nd.children:
                stack.append(ch)
    else:
        for i, ln in enumerate(lines):
            st = ln.lstrip(" \t")
            if st.startswith(("def ", "async def ", "class ", "fn ", "pub ", "func ", "function ", "struct ", "interface ", "import ", "from ")):
                skel.add(i)
    if len(skel) > max_lines:
        skel = set(sorted(skel)[:max_lines])
    return skel


def close_doc_landmarks(lines: list[str], core_lines: set[int] | list[int]) -> tuple[set[int], set[int]]:
    """Bind direct ancestor Markdown/LaTeX/Legal headings for every core line (0% LLM heading hallucination)."""
    n = len(lines)
    core = {int(i) for i in core_lines if 0 <= int(i) < n}
    if not core:
        return set(), set()

    # Maintain active heading stack `(level, line_idx)` as we sweep top-to-bottom
    stack: list[tuple[int, int]] = []
    landmarks: set[int] = set()
    for i, ln in enumerate(lines):
        st = ln.strip()
        lvl: int | None = None
        m_md = _MD_HEAD_RE.match(st)
        if m_md:
            lvl = len(m_md.group(1))
        else:
            m_tx = _LATEX_HEAD_RE.match(st)
            if m_tx:
                tag = m_tx.group(1)
                lvl = 1 if tag == "chapter" else (2 if tag == "section" else (3 if tag == "subsection" else 4))
            elif _LEGAL_HEAD_RE.match(st) and len(st) <= 120:
                lvl = 2
        if lvl is not None:
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, i))
        if i in core:
            for _, h_idx in stack:
                if h_idx != i:
                    landmarks.add(h_idx)

    landmarks -= core
    return core | landmarks, landmarks


def extract_doc_skeleton(lines: list[str], *, max_lines: int = 80) -> set[int]:
    """Deterministic heading skeleton fallback for prose/Markdown/legal documents."""
    skel: set[int] = set()
    for i, ln in enumerate(lines):
        st = ln.strip()
        if _MD_HEAD_RE.match(st) or _LATEX_HEAD_RE.match(st) or (_LEGAL_HEAD_RE.match(st) and len(st) <= 120):
            skel.add(i)
    if not skel and lines:
        skel.add(0)
    if len(skel) > max_lines:
        skel = set(sorted(skel)[:max_lines])
    return skel


def close_table_landmarks(lines: list[str], core_lines: set[int] | list[int]) -> tuple[set[int], set[int]]:
    """Conditional Table-Header & Unit Binder: ONLY binds headers of tables that actually contain a core line!

    Eliminates TAT-QA's 40.3% unconditional header-row shortcut poison!
    """
    n = len(lines)
    core = {int(i) for i in core_lines if 0 <= int(i) < n}
    if not core:
        return set(), set()

    def _is_table_row(s: str) -> bool:
        st = s.strip()
        if not st:
            return False
        if "|" in st and st.count("|") >= 2:
            return True
        if "\t" in s and s.count("\t") >= 2:
            return True
        if "," in st and st.count(",") >= 3 and not st.endswith("."):
            return True
        return False

    # Segment contiguous table blocks `[start, end)`
    tables: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if _is_table_row(lines[i]):
            j = i + 1
            while j < n and _is_table_row(lines[j]):
                j += 1
            if j - i >= 2:
                tables.append((i, j))
            i = j
        else:
            i += 1

    landmarks: set[int] = set()
    for t_start, t_end in tables:
        # STRICT CONDITION: ignore tables with zero core hits!
        if not any(t_start <= c < t_end for c in core):
            continue
        landmarks.add(t_start)
        # Markdown separator row right below header
        if t_start + 1 < t_end and set(lines[t_start + 1].strip()) <= set("|-: \t"):
            landmarks.add(t_start + 1)
        # Bind immediate preceding title/unit line (within 2 lines above table) if it carries table/unit metadata
        for prev in range(max(0, t_start - 2), t_start):
            st_p = lines[prev].strip()
            if st_p and (_TABLE_UNIT_RE.search(st_p) or _MD_HEAD_RE.match(st_p)):
                landmarks.add(prev)

    landmarks -= core
    return core | landmarks, landmarks


def close_log_diff_landmarks(
    lines: list[str],
    core_lines: set[int] | list[int],
    *,
    include_speakers: bool = False,
) -> tuple[set[int], set[int]]:
    """Bind traceback frame heads, `diff --git` + `@@` hunk heads, or (for dialogues) speaker headers."""
    n = len(lines)
    core = {int(i) for i in core_lines if 0 <= int(i) < n}
    if not core:
        return set(), set()

    landmarks: set[int] = set()
    last_diff_file: int | None = None
    last_diff_hunk: int | None = None
    last_tb: int | None = None
    last_speaker: int | None = None

    for i, ln in enumerate(lines):
        if ln.startswith("diff --git "):
            last_diff_file = i
            last_diff_hunk = None
        elif _DIFF_FILE_RE.match(ln):
            if last_diff_file is None or (i - last_diff_file) > 4:
                last_diff_file = i
                last_diff_hunk = None
        elif _DIFF_HUNK_RE.match(ln):
            last_diff_hunk = i
        elif _TRACEBACK_RE.match(ln.strip()):
            last_tb = i
        elif include_speakers and _SPEAKER_RE.match(ln.strip()) and len(ln.strip()) <= 160:
            last_speaker = i

        if i in core:
            if last_diff_file is not None:
                landmarks.add(last_diff_file)
            if last_diff_hunk is not None:
                landmarks.add(last_diff_hunk)
            if last_tb is not None and (i - last_tb) <= 40:
                landmarks.add(last_tb)
            if include_speakers and last_speaker is not None and (i - last_speaker) <= 25:
                landmarks.add(last_speaker)

    landmarks -= core
    return core | landmarks, landmarks


def apply_deterministic_landmarks(
    lines: list[str],
    core_lines: set[int] | list[int],
    *,
    doc_type: str = "code",
    lang: str = "python",
    max_extra_per_cluster: int = 12,
) -> tuple[set[int], set[int]]:
    """Unified Gate 4 deterministic landmark closure across code, prose, tables, logs, diffs, and dialogues."""
    dt = (doc_type or "code").strip().lower()
    if dt in ("code", "source", "repo"):
        return close_code_landmarks(lines, core_lines, lang=lang, max_extra_per_cluster=max_extra_per_cluster)
    if dt in ("table", "csv", "tsv", "financial", "structured"):
        kept_t, lm_t = close_table_landmarks(lines, core_lines)
        kept_d, lm_d = close_doc_landmarks(lines, core_lines)
        return kept_t | kept_d, lm_t | lm_d
    if dt in ("log", "cli", "diff"):
        return close_log_diff_landmarks(lines, core_lines, include_speakers=False)
    if dt in ("dialogue", "chat", "meeting"):
        return close_log_diff_landmarks(lines, core_lines, include_speakers=True)
    # Default prose / paper / legal / web / multi-doc: heading stack + conditional table headers
    kept_d, lm_d = close_doc_landmarks(lines, core_lines)
    kept_t, lm_t = close_table_landmarks(lines, core_lines)
    return kept_d | kept_t, lm_d | lm_t


__all__ = [
    "apply_deterministic_landmarks",
    "close_code_landmarks",
    "close_doc_landmarks",
    "close_log_diff_landmarks",
    "close_table_landmarks",
    "extract_code_skeleton",
    "extract_doc_skeleton",
]
