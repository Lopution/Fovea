"""2026 Four-layer zero-leakage quarantine registry (`xxhash` 13-gram + `rensa` Rust R-MinHash LSH).

Enforces strict separation from blind third-party evaluation suites:
  - SWE-bench Verified (12 core repos)
  - Contextbench/ContextBench (all 66 repos: 61 exact + 5 truncated prefixes)
  - KRLabsOrg/squeez 618 held-out test set (repos + full-text 13-gram + R-MinHash)
  - zai-org/LongBench-v2 (full-text 13-gram + R-MinHash)
  - heldout_31_eval.jsonl (full-text 13-gram + R-MinHash)
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import rensa
import xxhash

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")

# Explicitly blocked HF datasets confirmed to overlap blind test suites or contain synthetic/reward-hack fabrication
BLOCKED_HF_DATASETS: frozenset[str] = frozenset(
    {
        "yoonholee/terminalbench-trajectories",
        "cx-cmu/agent_trajectories",
        "contextbench/tracebench",
        "krlabsorg/tool-output-extraction-swebench",
        "few-sh/terminal-wrench-trajectories",
        "ai-hyz/memoryagentbench",
        "dwright37/sunset",
        "eric-xiang/faithfulrag-dataset",
        "motif-technologies/agenttracer-tooluse",
        "vtllms/sealqa",
        "caskcsg/longbench-pro",
    }
)

# Canonical SWE-bench Verified 12 core repositories
SWEBENCH_VERIFIED_REPOS: frozenset[str] = frozenset(
    {
        "astropy/astropy",
        "django/django",
        "matplotlib/matplotlib",
        "mwaskom/seaborn",
        "pallets/flask",
        "psf/requests",
        "pydata/xarray",
        "pylint-dev/pylint",
        "pytest-dev/pytest",
        "scikit-learn/scikit-learn",
        "sphinx-doc/sphinx",
        "sympy/sympy",
    }
)

# Historical org/repo aliases for ContextBench-66 & SWE-bench Verified-12 before org transfers/renames (Red-Team P0-1)
CONTEXTBENCH_RENAMED_REPOS: frozenset[str] = frozenset(
    {
        "jlongster/prettier",
        "vuejs/vue-next",
        "mui-org/material-ui",
        "stedolan/jq",
        "vector-im/element-web",
        "mitsuhiko/flask",
        "kennethreitz/requests",
        "pycqa/pylint",
        "cdr/code-server",
        "markphelps/flipt",
        "tal-tech/go-zero",
        "visionmedia/express",
        "mzabriskie/axios",
        "vitaut/fmt",
        "fchollet/keras",
        "hwchase17/langchain",
        "rich-harris/svelte",
        "huggingface/pytorch-transformers",
        "facebook/react-native",
        "palantir/blueprint",
    }
)

# All 61 exact repositories verified in `Contextbench/ContextBench` (`default/train/0.parquet`, 1,136 tasks, 8 languages)
# plus historical renamed/transferred org aliases above.
CONTEXTBENCH_REPOS: frozenset[str] = frozenset(
    SWEBENCH_VERIFIED_REPOS
    | CONTEXTBENCH_RENAMED_REPOS
    | {
        "burntsushi/ripgrep",
        "nodebb/nodebb",
        "significant-gravitas/autogpt",
        "alibaba/fastjson2",
        "angular/angular",
        "ansible/ansible",
        "axios/axios",
        "catchorg/catch2",
        "clap-rs/clap",
        "cli/cli",
        "coder/code-server",
        "darkreader/darkreader",
        "elastic/logstash",
        "element-hq/element-web",
        "expressjs/express",
        "facebook/zstd",
        "flipt-io/flipt",
        "fmtlib/fmt",
        "future-architect/vuls",
        "google/gson",
        "googlecontainertools/jib",
        "gravitational/teleport",
        "huggingface/transformers",
        "iamkun/dayjs",
        "internetarchive/openlibrary",
        "jqlang/jq",
        "keras-team/keras",
        "langchain-ai/langchain",
        "microsoft/vscode",
        "mockito/mockito",
        "mui/material-ui",
        "navidrome/navidrome",
        "nlohmann/json",
        "nushell/nushell",
        "ponylang/ponyc",
        "prettier/prettier",
        "qutebrowser/qutebrowser",
        "rayon-rs/rayon",
        "serverless/serverless",
        "sharkdp/bat",
        "sharkdp/fd",
        "simdjson/simdjson",
        "sveltejs/svelte",
        "tailwindlabs/tailwindcss",
        "tokio-rs/bytes",
        "tokio-rs/tokio",
        "tokio-rs/tracing",
        "vuejs/core",
        "yt-dlp/yt-dlp",
    }
)

# 5 truncated repository prefixes verified in `Contextbench/ContextBench` (`full.parquet`)
CONTEXTBENCH_REPO_PREFIXES: tuple[str, ...] = (
    "fasterxml/jackson",
    "grpc/grpc",
    "zeromicro/go",
    "mui/material",
    "anuraghazra/github",
)

# Catches SWE-bench Verified-12 source paths inside code/tool headers even without leading `/` (D-B3 fix)
_VERIFIED_CODE_PATH_RE = re.compile(
    r"(?:^|[\s'\"(/\[`])(?:astropy|django|matplotlib|seaborn|flask|requests|xarray|pylint|pytest|sklearn|sphinx|sympy)/[A-Za-z0-9_./-]+\.py\b",
    re.IGNORECASE,
)

# Secondary path/module/crate guard for ContextBench-66 (Go modules, Rust crates, owner/repo & owner__repo paths)
_CB66_PATH_ALTS = sorted(
    {
        *(re.escape(r) for r in CONTEXTBENCH_REPOS),
        *(re.escape(r.replace("/", "__")) for r in CONTEXTBENCH_REPOS),
        *(re.escape(p) for p in CONTEXTBENCH_REPO_PREFIXES),
        *(re.escape(p.replace("/", "__")) for p in CONTEXTBENCH_REPO_PREFIXES),
    },
    key=len,
    reverse=True,
)
_CONTEXTBENCH_CODE_HINT_RE = re.compile(
    r"(?:^|[\s'\"(/\[`:@])(?:" + "|".join(_CB66_PATH_ALTS) + r")(?:[A-Za-z0-9_./-]*)",
    re.IGNORECASE,
)

_STEP_SUFFIX_RE = re.compile(r":(?:step|turn|call|chunk|win)\d+.*$", re.IGNORECASE)
_CCBENCH_TASK_RE = re.compile(r"(ccbench[_-]?task[_-]?\d+)", re.IGNORECASE)

_RMINHASH_PERM = 128
_RMINHASH_SEED = 42
_RMINHASH_QUAR_BANDS = 64  # r=2 rows/band -> high recall even at jaccard=0.15


def _norm_tokens(text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(text)]


def extract_13grams(text: str, n: int = 13, *, stride: int = 1) -> set[int]:
    """Fast `xxhash.xxh3_64` 64-bit word n-grams over FULL text (auto-strides by 4 on >12K-word books)."""
    toks = _norm_tokens(text)
    if len(toks) < n:
        return set()
    eff_stride = stride if stride > 1 else (4 if len(toks) > 12000 else 1)
    hfn = xxhash.xxh3_64_intdigest
    return {hfn(" ".join(toks[i : i + n]).encode("utf-8")) for i in range(0, len(toks) - n + 1, eff_stride)}


def _rminhash_from_text(text: str) -> tuple[rensa.RMinHash, np.ndarray]:
    """Compiled-Rust R-MinHash digest directly from text (no slow Python string loop!)."""
    # For >60K-char books, sample head+mid+tail windows so Rust hashes in <1ms while keeping full-doc coverage
    if len(text) > 60000:
        mid = len(text) // 2
        sample = text[:20000] + "\n" + text[mid - 10000 : mid + 10000] + "\n" + text[-20000:]
    else:
        sample = text
    mat = rensa.RMinHash.digest_matrix_from_texts([sample], num_perm=_RMINHASH_PERM, seed=_RMINHASH_SEED)
    row = np.asarray(mat.to_rows()[0], dtype=np.uint32)
    mh = rensa.RMinHash(num_perm=_RMINHASH_PERM, seed=_RMINHASH_SEED)
    mh.update(_norm_tokens(sample))
    return mh, row


def _normalize_repo(raw: str) -> str:
    s = raw.strip().lower().rstrip("/")
    for pfx in ("https://github.com/", "http://github.com/", "github.com/"):
        if s.startswith(pfx):
            s = s[len(pfx) :]
    if s.endswith(".git"):
        s = s[:-4]
    if "/" not in s and "__" in s:
        org, rest = s.split("__", 1)
        org_c = org.split(":")[-1].strip()
        repo_c = re.sub(r"-\d+$", "", rest.strip())
        return f"{org_c}/{repo_c}"
    return s


def canonical_entity_key(
    *,
    repo: str = "",
    doc_id: str = "",
    sample_id: str = "",
    source_dataset: str = "",
) -> str:
    """Canonical coarse entity key for zero-tear split assignment & G-14 cross-split checks (D-B4 fix)."""
    r = _normalize_repo(repo)
    if r and "/" in r:
        return f"repo:{r}"
    raw_id = (doc_id or sample_id or "").strip().lower()
    m_cc = _CCBENCH_TASK_RE.search(raw_id)
    if m_cc:
        return f"ccbench:{m_cc.group(1).replace('-', '_')}"
    cleaned = _STEP_SUFFIX_RE.sub("", raw_id)
    if "__" in cleaned and "/" not in cleaned:
        guess = _normalize_repo(cleaned)
        if "/" in guess and not guess.startswith("/"):
            return f"repo:{guess}"
    ds = source_dataset.strip().lower()
    return f"{ds}:{cleaned}" if ds else cleaned


def assign_disjoint_split(
    entity_key: str,
    *,
    val_select_frac: float = 0.04,
    val_calib_frac: float = 0.06,
    salt: str = "fovea_v2_split",
) -> str:
    """Deterministic hash split by coarse entity (`repo_id`, `session_id`, `company`, `doc_id`)."""
    key = f"{salt}:{entity_key.strip().lower()}".encode("utf-8")
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") / float(2**32)
    if bucket < val_select_frac:
        return "val_select"
    if bucket < val_select_frac + val_calib_frac:
        return "val_calib"
    return "train"


class QuarantineRegistry:
    """Frozen red-list registry enforcing zero overlap with third-party blind test suites."""

    def __init__(
        self,
        *,
        blocked_repos: Iterable[str] = CONTEXTBENCH_REPOS,
        blocked_repo_prefixes: Iterable[str] = CONTEXTBENCH_REPO_PREFIXES,
        blocked_doc_ids: Iterable[str] = (),
        blocked_datasets: Iterable[str] = BLOCKED_HF_DATASETS,
    ) -> None:
        self.blocked_repos: set[str] = {_normalize_repo(r) for r in blocked_repos if r.strip()}
        self.blocked_repo_prefixes: tuple[str, ...] = tuple(
            sorted({_normalize_repo(p) for p in blocked_repo_prefixes if p.strip()})
        )
        self.blocked_doc_ids: set[str] = {d.strip().lower() for d in blocked_doc_ids if d.strip()}
        self.blocked_datasets: set[str] = {d.strip().lower() for d in blocked_datasets if d.strip()}
        self.red_13grams: set[int] = set()
        self._red_digests: list[np.ndarray] = []
        self._dig_matrix_np: np.ndarray | None = None
        self._lsh_synced: bool = True
        self._lsh = rensa.RMinHashLSH(threshold=0.15, num_perm=_RMINHASH_PERM, num_bands=_RMINHASH_QUAR_BANDS)

    def _repo_is_blocked(self, repo_norm: str) -> str | None:
        if not repo_norm:
            return None
        if repo_norm in self.blocked_repos:
            return repo_norm
        for pfx in self.blocked_repo_prefixes:
            if repo_norm == pfx or repo_norm.startswith(pfx):
                return f"{pfx}*"
        return None

    def register_red_text(self, text: str, *, doc_id: str | None = None, repo: str | None = None) -> None:
        if repo:
            rn = _normalize_repo(repo)
            if rn:
                self.blocked_repos.add(rn)
        if doc_id:
            dl = doc_id.strip().lower()
            self.blocked_doc_ids.add(dl)
            if "__" in dl:
                rn = _normalize_repo(dl)
                if "/" in rn:
                    self.blocked_repos.add(rn)
        grams = extract_13grams(text)
        if grams:
            self.red_13grams.update(grams)
        if text.strip():
            mh, row = _rminhash_from_text(text)
            idx = len(self._red_digests)
            self._red_digests.append(row)
            self._lsh.insert(idx, mh)

    def check_dataset_allowed(self, dataset_name: str) -> tuple[bool, str]:
        dn = dataset_name.strip().lower()
        if dn in self.blocked_datasets:
            return False, f"blocked_hf_dataset:{dn}"
        return True, "ok"

    def check_sample(
        self,
        *,
        full_text: str,
        query: str = "",
        repo: str = "",
        doc_id: str = "",
        source_dataset: str = "",
        domain: str = "",
        source: str = "",
        max_exact_13gram_hits: int = 2,
        max_jaccard: float = 0.12,
    ) -> tuple[bool, str]:
        """Return `(allowed, reason)` across all 4 hard quarantine barriers."""
        if source_dataset:
            ok, reason = self.check_dataset_allowed(source_dataset)
            if not ok:
                return False, reason

        r_norm = _normalize_repo(repo)
        hit_r = self._repo_is_blocked(r_norm)
        if hit_r:
            return False, f"blocked_repo:{hit_r}"

        d_low = doc_id.strip().lower()
        if d_low and d_low in self.blocked_doc_ids:
            return False, f"blocked_doc_id:{d_low}"
        if d_low and "__" in d_low:
            repo_guess = _normalize_repo(d_low)
            hit_d = self._repo_is_blocked(repo_guess)
            if hit_d:
                return False, f"blocked_repo_in_doc_id:{hit_d}"
            for br in self.blocked_repos:
                if br.replace("/", "__") in d_low:
                    return False, f"blocked_repo_in_doc_id:{br}"

        # Code/CLI path-hint sweep (catches SWE-bench Verified-12 & ContextBench-66 paths/Go modules/crates!)
        dom_l = domain.lower()
        if (not dom_l) or any(k in dom_l for k in ("code", "cli", "swe", "bash", "diff", "trace")):
            if source and _VERIFIED_CODE_PATH_RE.search(source):
                return False, f"blocked_verified_path_in_source:{source[:80]}"
            m_path = _VERIFIED_CODE_PATH_RE.search(full_text[:20000])
            if m_path:
                return False, f"blocked_verified_path_in_text:{m_path.group(0).strip()}"
            if source and _CONTEXTBENCH_CODE_HINT_RE.search(source):
                return False, f"blocked_cb66_path_in_source:{source[:80]}"
            m_cb = _CONTEXTBENCH_CODE_HINT_RE.search(full_text[:20000])
            if m_cb:
                return False, f"blocked_cb66_path_in_text:{m_cb.group(0).strip()}"

        if self.red_13grams or self._red_digests:
            full_q = f"{query}\n{full_text}"
            if self.red_13grams:
                # Use stride=1 on candidate so any >=16-word copy ALWAYS collides with stride<=4 red index!
                cand_grams = extract_13grams(full_q, stride=1)
                if cand_grams:
                    hits = len(cand_grams & self.red_13grams)
                    if hits > max_exact_13gram_hits:
                        return False, f"exact_13gram_overlap:{hits}"
            if self._red_digests and full_q.strip():
                mh, c_dig = _rminhash_from_text(full_q)
                if self._lsh_synced:
                    cands = self._lsh.query(mh)
                    for idx in cands:
                        jacc = float(np.mean(c_dig == self._red_digests[idx]))
                        if jacc >= max_jaccard:
                            return False, f"rminhash_jaccard:{jacc:.3f}"
                elif self._dig_matrix_np is not None and self._dig_matrix_np.shape[0] > 0:
                    max_j = float((self._dig_matrix_np == c_dig[None, :]).mean(axis=1).max())
                    if max_j >= max_jaccard:
                        return False, f"rminhash_jaccard:{max_j:.3f}"
        return True, "ok"

    def save(self, path: str | Path) -> None:
        """Persist metadata + exact uint64 13-grams + lossless R-MinHash digest matrix (fixes D-B3!)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        npz_path = p.with_suffix(".npz")
        grams_arr = np.fromiter(self.red_13grams, dtype=np.uint64, count=len(self.red_13grams))
        grams_arr.sort()
        dig_mat = (
            np.stack(self._red_digests, axis=0).astype(np.uint32)
            if self._red_digests
            else np.zeros((0, _RMINHASH_PERM), dtype=np.uint32)
        )
        np.savez_compressed(npz_path, red_13grams=grams_arr, red_digests=dig_mat)
        payload = {
            "schema_version": 2,
            "blocked_repos": sorted(self.blocked_repos),
            "blocked_repo_prefixes": list(self.blocked_repo_prefixes),
            "blocked_doc_ids": sorted(self.blocked_doc_ids),
            "blocked_datasets": sorted(self.blocked_datasets),
            "n_red_13grams": int(grams_arr.size),
            "n_red_docs": int(dig_mat.shape[0]),
            "npz_file": npz_path.name,
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "QuarantineRegistry":
        p = Path(path)
        d = json.loads(p.read_text(encoding="utf-8"))
        # Always union saved lists with current built-in lists so newly added renamed/alias repos take effect!
        reg = cls(
            blocked_repos=set(d.get("blocked_repos", ())) | set(CONTEXTBENCH_REPOS),
            blocked_repo_prefixes=set(d.get("blocked_repo_prefixes", ())) | set(CONTEXTBENCH_REPO_PREFIXES),
            blocked_doc_ids=d.get("blocked_doc_ids", ()),
            blocked_datasets=set(d.get("blocked_datasets", ())) | set(BLOCKED_HF_DATASETS),
        )
        npz_name = d.get("npz_file")
        if npz_name and (p.parent / npz_name).is_file():
            z = np.load(p.parent / npz_name)
            reg.red_13grams = {int(x) for x in z["red_13grams"].tolist()}
            dig_mat = z["red_digests"].astype(np.uint32)
            reg._red_digests = [dig_mat[i] for i in range(dig_mat.shape[0])]
            reg._dig_matrix_np = dig_mat if dig_mat.shape[0] > 0 else None
            reg._lsh_synced = False
        elif "red_13grams" in d:
            reg.red_13grams = {int(x) for x in d.get("red_13grams", ())}
        return reg


def deduplicate_samples_rensa(
    samples: list[Any],
    *,
    jaccard_threshold: float = 0.75,
    query_jaccard_threshold: float = 0.85,
    num_perm: int = 128,
    num_bands: int = 32,
) -> tuple[list[Any], int]:
    """Fast Rust `rensa` R-MinHash LSH near-duplicate QA-pair filter preserving first occurrence (<2s for 25K docs).

    Two samples are considered duplicates only when BOTH their document bodies are near-identical
    (`body_jaccard >= jaccard_threshold`) AND their queries substantially overlap
    (`query_jaccard >= query_jaccard_threshold`), so distinct questions on the same SEC 10-K or
    Wikipedia article pair are preserved while duplicate `(query, document)` pairs are eliminated.
    """
    if not samples:
        return [], 0
    lsh = rensa.RMinHashLSH(threshold=jaccard_threshold, num_perm=num_perm, num_bands=num_bands)
    kept: list[Any] = []
    kept_digests: list[np.ndarray] = []
    kept_qtoks: list[set[str]] = []
    for s in samples:
        txt = "\n".join(getattr(s, "lines", []) or [])[:40000]
        toks = _norm_tokens(txt)
        qtoks = set(_norm_tokens(str(getattr(s, "query", "") or "")))
        if not toks:
            kept.append(s)
            continue
        mh = rensa.RMinHash(num_perm=num_perm, seed=_RMINHASH_SEED)
        mh.update(toks)
        cands = lsh.query(mh)
        dig = np.asarray(mh.digest(), dtype=np.uint32)
        is_dup = False
        for idx in cands:
            if float(np.mean(dig == kept_digests[idx])) >= jaccard_threshold:
                qt_prev = kept_qtoks[idx]
                if not qtoks or not qt_prev:
                    is_dup = True
                    break
                qj = len(qtoks & qt_prev) / float(max(len(qtoks | qt_prev), 1))
                if qj >= query_jaccard_threshold:
                    is_dup = True
                    break
        if is_dup:
            continue
        lsh.insert(len(kept_digests), mh)
        kept_digests.append(dig)
        kept_qtoks.append(qtoks)
        kept.append(s)
    return kept, len(samples) - len(kept)


def build_default_quarantine(
    *,
    squeez_test_path: Path | None = None,
    heldout_path: Path | None = None,
    include_longbench_v2: bool = True,
) -> QuarantineRegistry:
    """Build the canonical frozen quarantine registry covering Verified-12, ContextBench-66, Squeez 618, heldout_31 & LongBench-v2."""
    reg = QuarantineRegistry()

    # 1. Squeez 618 canonical_test.jsonl (tool_output + instance_id repo extraction!)
    sq_p = squeez_test_path
    if sq_p is None:
        cands = sorted(
            Path("/root/.cache/huggingface/hub/datasets--KRLabsOrg--tool-output-extraction-swebench/snapshots").glob(
                "*/canonical_test.jsonl"
            )
        )
        sq_p = cands[0] if cands else None
    if sq_p is not None and sq_p.is_file():
        for ln in sq_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            iid = str(r.get("instance_id") or r.get("id") or "")
            reg.register_red_text(str(r.get("tool_output") or ""), doc_id=iid, repo=str(r.get("repo") or iid))

    # 2. Local heldout_31_eval.jsonl
    ho_p = heldout_path or Path("/root/fovea/data/v3/heldout_31_eval.jsonl")
    if ho_p.is_file():
        for ln in ho_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            reg.register_red_text("\n".join(r.get("lines") or []), doc_id=str(r.get("sample_id") or ""))

    # 3. Official zai-org/LongBench-v2 (13-gram decontamination against LongCite-45k & prose!)
    if include_longbench_v2:
        try:
            from datasets import load_dataset

            try:
                ds = load_dataset("zai-org/LongBench-v2", split="train")
            except Exception:
                ds = load_dataset("THUDM/LongBench-v2", split="train")
            for it in ds:
                reg.register_red_text(str(it.get("context") or ""), doc_id=str(it.get("_id") or ""))
        except Exception:
            pass

    return reg


__all__ = [
    "BLOCKED_HF_DATASETS",
    "CONTEXTBENCH_REPOS",
    "CONTEXTBENCH_REPO_PREFIXES",
    "QuarantineRegistry",
    "SWEBENCH_VERIFIED_REPOS",
    "assign_disjoint_split",
    "build_default_quarantine",
    "canonical_entity_key",
    "deduplicate_samples_rensa",
    "extract_13grams",
]
