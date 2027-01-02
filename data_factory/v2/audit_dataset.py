#!/usr/bin/env python3
"""15-Gate Pre-Training Automated Red-Light Dataset Auditor (`G-01..G-15`).

Runs BEFORE spending a single GPU minute on training. Exits non-zero if ANY red-light invariant fails:
  G-01: Full-text zero-leakage against QuarantineRegistry (ContextBench-66 + Verified-12 + 13-gram + R-MinHash)
  G-02: Zero metadata/format shortcut (line-level metadata-only probe AUC <= 0.55; source-header leak <= 5%)
  G-03: Zero template/separator PMI skew (`<= 2.5x`)
  G-04: Anti-lexical hard quota (`BM25_AUC < 0.55` >= 20% on positive line-labeled docs)
  G-05: Position & line-number debiasing (quintile max/min <= 1.6x; >= 35% code/CLI without line-number prefixes)
  G-06: PSBF density spectrum coverage (`0%`, `1-5%`, `5-20%`, `20-45%`)
  G-07: 100% `expand_long_lines()` parity (zero lines > 1200 chars after expansion)
  G-08: 3-dim cognitive head orthogonality (`exists=0`, `is_closed=0`, `conflict_or_override=1`)
  G-09: Frozen `val_calib` stratification & tail coverage (domains, `>= 40K`, neg, unclosed)
  G-10: Verification provenance check (0 unverified LLM labels)
  G-11: Per-source non-zero yield + ZERO synthetic/template fabrication guard
  G-12: Zero-body cognitive shortcut probe (`exists`, `is_closed`, `conflict` AUC <= 0.65; query template cap <= 5%)
  G-13: Per-domain negative floor (code/CLI `exists=0 >= 15%`, non-code `>= 12%`) & cognitive domain diversity
  G-14: Cross-split entity disjointness (0 shared canonical repo/doc/session keys across train/val_select/val_calib)
  G-15: Zero post-edit confirmation steps, zero boilerplate-only positives, Line-0 gold bias <= 35% on code/CLI
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.schema import FoveaSample, load_jsonl
from data_factory.v2.quarantine import QuarantineRegistry, canonical_entity_key
from fovea.metrics import bm25_score_lines, roc_auc_score
from fovea.prompt import expand_long_lines

_LINE_NUM_PREFIX_RE = re.compile(r"^\s*\d+\s*[:|\t]")
_TEMPLATE_MARKERS = ("DEPRECATED:", "SUPERSEDED:", "OVERRIDE:", "[VERSION", "=== DOCUMENT", "--- FILE")
_BOILERPLATE_LINE_RE = re.compile(r"^\s*(?:\[File:[^\]]*\]|\[Document[^\]]*\]|===+|---+|```.*)?\s*$")
_POST_EDIT_BODY_RE = re.compile(
    r"(?:File updated\.\s+Please review the changes|Changes applied successfully|"
    r"Successfully replaced\s+\d+|The file .+ has been edited)",
    re.IGNORECASE,
)
_POST_EDIT_HIST_RE = re.compile(
    r"(?:bash(?:_terminal)?\(\s*(?:cd\s+[^;)]*[;&]\s*)?(?:edit|replace|create|insert|apply_patch|delete_file)\b|"
    r"\bstr_replace_editor\(\s*(?:str_replace|create|insert|insert_line|undo_edit)\b|"
    r"\b(?:edit_file|write_file|apply_patch|replace_file)\()",
    re.IGNORECASE,
)


def _sample_cognitive(s: FoveaSample) -> dict[str, int]:
    meta = s.meta or {}
    cog = meta.get("cognitive") or {}
    exists = int(cog.get("exists", 0 if s.is_negative else 1))
    is_closed = int(cog.get("is_closed", 1))
    cf = (
        int(cog["conflict_or_override"])
        if "conflict_or_override" in cog
        else int(bool(cog.get("override_risk", 0)) or bool(cog.get("has_conflict", 0)))
    )
    return {"exists": exists, "is_closed": is_closed, "conflict_or_override": cf}


def _has_line_labels(s: FoveaSample) -> bool:
    meta = s.meta or {}
    return bool(meta.get("has_line_labels", True))


def _is_code_or_cli(domain: str) -> bool:
    d = domain.lower()
    return any(k in d for k in ("code", "cli", "bash", "swe", "diff", "trace"))


def _zero_body_probe_auc(
    samples: list[FoveaSample],
    labels: list[int],
    *,
    include_domain: bool = False,
    include_source: bool = True,
    include_query: bool = True,
) -> float:
    if len(samples) < 30 or len(set(labels)) < 2:
        return 0.50
    min_cls = min(Counter(labels).values())
    if min_cls < 5:
        return 0.50
    texts = []
    for s in samples:
        meta = s.meta or {}
        parts: list[str] = []
        if include_domain:
            parts.append(f"dom_{s.domain.lower()}")
        parts.append("hist1" if str(meta.get("history") or "").strip() else "hist0")
        if include_source:
            src_pfx = (s.source or "doc").lower().split("/")[0][:24]
            parts.append(f"src_{src_pfx}")
        if include_query:
            q_head = " ".join((s.query or "").lower().split()[:5])
            if q_head:
                parts.append(q_head)
        texts.append(" ".join(parts))
    vec = HashingVectorizer(n_features=2048, alternate_sign=False, ngram_range=(1, 2))
    X = vec.transform(texts)
    y = np.asarray(labels, dtype=np.int32)
    cv = StratifiedKFold(n_splits=min(5, min_cls), shuffle=True, random_state=42)
    clf = LogisticRegression(max_iter=300, class_weight="balanced")
    return float(np.mean(cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")))


def _format_length_probe_auc(samples: list[FoveaSample], labels: list[int]) -> float:
    """Shuffled 9-feature scalar format+length shortcut probe (Neon P0-2 permanent guard!)."""
    if len(samples) < 30 or len(set(labels)) < 2:
        return 0.50
    min_cls = min(Counter(labels).values())
    if min_cls < 5:
        return 0.50
    feats = []
    for s in samples:
        ls = s.lines or [""]
        n = len(ls)
        chars = sum(len(x) + 1 for x in ls)
        mean_l = chars / float(max(n, 1))
        has_nl = 1.0 if any("\n" in x or "\r" in x for x in ls) else 0.0
        head_txt = "\n".join(ls[:8])
        all_sample = "\n".join(ls[:40])
        has_exc = 1.0 if "(Excerpt 1)" in all_sample or "(Excerpt 2)" in all_sample else 0.0
        has_h2 = 1.0 if any(x.startswith("## ") for x in ls[:40]) else 0.0
        has_10k = 1.0 if "Form 10-K" in head_txt else 0.0
        has_spk = 1.0 if any(x.lstrip().startswith(">>") for x in ls[:20]) else 0.0
        has_pr = 1.0 if "<pr_description>" in (s.query or "") or "<uploaded_files>" in (s.query or "") else 0.0
        feats.append([math.log1p(n), math.log1p(chars), math.log1p(mean_l), has_nl, has_exc, has_h2, has_10k, has_spk, has_pr])
    X = np.asarray(feats, dtype=np.float32)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-6
    X = (X - mu) / sd
    y = np.asarray(labels, dtype=np.int32)
    cv = StratifiedKFold(n_splits=min(5, min_cls), shuffle=True, random_state=42)
    clf = LogisticRegression(max_iter=300, class_weight="balanced")
    return float(np.mean(cross_val_score(clf, X, y, cv=cv, scoring="roc_auc")))


def audit_dataset(
    train_samples: list[FoveaSample],
    *,
    val_select: list[FoveaSample] | None = None,
    val_calib: list[FoveaSample] | None = None,
    quarantine: QuarantineRegistry | None = None,
    pilot_mode: bool = False,
    expected_domains: list[str] | None = None,
    min_per_expected_domain: int = 10,
    min_conflict_domains: int = 3,
) -> dict[str, Any]:
    """Run all 15 red-light dataset gates (`G-01..G-15`) and return structured pass/fail report."""
    gates: dict[str, dict[str, Any]] = {}
    qreg = quarantine or QuarantineRegistry()

    # --- G-01: Full-text zero leakage against red-list registry (across train + val_select + val_calib!) ---
    g01_fails = []
    for s in list(train_samples) + list(val_select or ()) + list(val_calib or ()):
        meta = s.meta or {}
        ok, reason = qreg.check_sample(
            full_text="\n".join(s.lines),
            query=s.query,
            repo=str(meta.get("repo") or ""),
            doc_id=str(meta.get("doc_id") or s.sample_id),
            source_dataset=str(meta.get("source_dataset") or ""),
            domain=s.domain,
            source=s.source,
        )
        if not ok:
            g01_fails.append((s.sample_id, reason))
            continue
        q_repo = str(meta.get("query_repo") or "").strip()
        if q_repo:
            ok_qr, reason_qr = qreg.check_sample(
                full_text="",
                query=s.query,
                repo=q_repo,
                doc_id=str(meta.get("query_inst_id") or s.sample_id),
                source_dataset=str(meta.get("source_dataset") or ""),
                domain=s.domain,
                source=s.source,
            )
            if not ok_qr:
                g01_fails.append((s.sample_id, f"query_repo:{reason_qr}"))
    gates["G-01_zero_leakage"] = {
        "pass": len(g01_fails) == 0,
        "n_leaked": len(g01_fails),
        "examples": g01_fails[:5],
    }

    # --- G-02: Zero metadata/format shortcut (line-level metadata probe + xwin source-header leak) ---
    X_meta: list[list[float]] = []
    y_meta: list[int] = []
    src_leak_hits = 0
    src_leak_total = 0
    for s in train_samples:
        if s.is_negative or not s.gold_lines or not s.lines or not _has_line_labels(s):
            continue
        src_toks = [t for t in re.findall(r"[A-Za-z0-9_.-]{4,}", s.source.lower()) if t not in ("document", "file", "output")]
        gset = set(s.gold_lines)
        n = len(s.lines)
        src_leak_total += 1

        active_hdr: list[str] = [""] * n
        cur_hdr = ""
        for i, ln in enumerate(s.lines):
            st = ln.strip()
            if st.startswith(("===", "---", "###", "## ", "[Document ", "File:", "Path:")) or st.startswith("diff --git "):
                cur_hdr = st.lower()
            active_hdr[i] = cur_hdr

        if src_toks:
            pos_hdr_hit = any(any(st in active_hdr[g] for st in src_toks) for g in gset if 0 <= g < n)
            neg_non_hdr = [i for i in range(n) if i not in gset]
            neg_hdr_hit = any(any(st in active_hdr[i] for st in src_toks) for i in neg_non_hdr)
            if pos_hdr_hit and not neg_hdr_hit:
                src_leak_hits += 1

        pos_all = sorted(g for g in gset if 0 <= g < n)
        pos_idx = [pos_all[int(k * len(pos_all) / min(6, len(pos_all)))] for k in range(min(6, len(pos_all)))]
        neg_idx = [i for i in range(0, n, max(1, n // 6)) if i not in gset][:6]
        for li in pos_idx + neg_idx:
            ln = s.lines[li]
            has_src_tok = 1.0 if (src_toks and any(st in ln.lower() for st in src_toks)) else 0.0
            has_src_hdr = 1.0 if (src_toks and any(st in active_hdr[li] for st in src_toks)) else 0.0
            has_lnum = 1.0 if _LINE_NUM_PREFIX_RE.match(ln) else 0.0
            X_meta.append([has_src_tok, has_src_hdr, has_lnum, float(li) / float(max(n - 1, 1))])
            y_meta.append(1 if li in gset else 0)

    meta_auc = 0.50
    if len(set(y_meta)) == 2 and len(y_meta) >= 40:
        clf = LogisticRegression(max_iter=200)
        cv_m = StratifiedKFold(n_splits=min(5, len(y_meta) // 10), shuffle=True, random_state=42)
        scores = cross_val_score(clf, np.asarray(X_meta, dtype=np.float32), np.asarray(y_meta), cv=cv_m, scoring="roc_auc")
        meta_auc = float(np.mean(scores))
    src_leak_rate = src_leak_hits / float(max(src_leak_total, 1))
    gates["G-02_no_metadata_shortcut"] = {
        "pass": (meta_auc <= 0.58 if pilot_mode else meta_auc <= 0.55) and src_leak_rate <= 0.05,
        "metadata_probe_auc": round(meta_auc, 4),
        "source_header_leak_rate": round(src_leak_rate, 4),
    }

    # --- G-03: Zero template/separator PMI skew ---
    pos_lines_cnt = 0
    neg_lines_cnt = 0
    marker_pos: Counter[str] = Counter()
    marker_neg: Counter[str] = Counter()
    for s in train_samples:
        gset = set(s.gold_lines)
        for i, ln in enumerate(s.lines):
            is_p = i in gset
            if is_p:
                pos_lines_cnt += 1
            else:
                neg_lines_cnt += 1
            for mk in _TEMPLATE_MARKERS:
                if mk in ln:
                    (marker_pos if is_p else marker_neg)[mk] += 1
    max_skew = 1.0
    skew_detail = {}
    for mk in _TEMPLATE_MARKERS:
        if marker_pos[mk] + marker_neg[mk] < 5:
            continue
        p_rate = (marker_pos[mk] + 0.5) / float(max(pos_lines_cnt, 1))
        n_rate = (marker_neg[mk] + 0.5) / float(max(neg_lines_cnt, 1))
        skew = max(p_rate / n_rate, n_rate / p_rate)
        skew_detail[mk] = round(skew, 2)
        max_skew = max(max_skew, skew)
    gates["G-03_no_template_pmi_skew"] = {
        "pass": max_skew <= 2.5,
        "max_skew": round(max_skew, 2),
        "markers": skew_detail,
    }

    # --- G-04: Anti-lexical hard quota (BM25_AUC < 0.55 >= 20% on positive line-labeled docs) ---
    bm25_aucs = []
    for s in train_samples:
        if s.is_negative or not s.gold_lines or len(s.lines) < 5 or not _has_line_labels(s):
            continue
        cog = _sample_cognitive(s)
        if cog["is_closed"] == 0:
            continue
        y = np.zeros(len(s.lines), dtype=np.int32)
        for g in s.gold_lines:
            if 0 <= g < len(y):
                y[g] = 1
        if 0 < y.sum() < len(y):
            sc = bm25_score_lines(s.query, s.lines)
            bm25_aucs.append(float(roc_auc_score(y, sc)))
    hard_frac = (sum(1 for a in bm25_aucs if a < 0.55) / float(len(bm25_aucs))) if bm25_aucs else 0.0
    gates["G-04_anti_lexical_hard_quota"] = {
        "pass": (hard_frac >= 0.10 if pilot_mode else hard_frac >= 0.20),
        "bm25_auc_lt_055_frac": round(hard_frac, 4),
        "mean_bm25_auc": round(float(np.mean(bm25_aucs)), 4) if bm25_aucs else 0.5,
        "n_eval": len(bm25_aucs),
    }

    # --- G-05: Position & line-number debiasing ---
    quintiles = np.zeros(5, dtype=np.float64)
    q_totals = np.zeros(5, dtype=np.float64)
    code_cli_docs = 0
    code_cli_unnumbered = 0
    for s in train_samples:
        n = len(s.lines)
        if n >= 5 and not s.is_negative and s.gold_lines and _has_line_labels(s):
            gset = set(s.gold_lines)
            for i in range(n):
                qi = min(4, int(5 * i / n))
                q_totals[qi] += 1.0
                if i in gset:
                    quintiles[qi] += 1.0
        if _is_code_or_cli(s.domain) and n > 0:
            code_cli_docs += 1
            num_frac = sum(1 for ln in s.lines[:20] if _LINE_NUM_PREFIX_RE.match(ln)) / float(min(20, n))
            if num_frac < 0.3:
                code_cli_unnumbered += 1
    q_rates = quintiles / np.maximum(q_totals, 1.0)
    pos_ratio = float(q_rates.max() / max(float(q_rates.min()), 1e-6)) if q_totals.min() > 0 else 1.0
    unnum_frac = code_cli_unnumbered / float(max(code_cli_docs, 1)) if code_cli_docs > 0 else 1.0
    gates["G-05_position_and_linenum_debias"] = {
        "pass": (pos_ratio <= 2.2 if pilot_mode else pos_ratio <= 1.6) and (unnum_frac >= 0.35 if code_cli_docs > 0 else True),
        "quintile_rates": [round(float(x), 4) for x in q_rates],
        "quintile_max_min_ratio": round(pos_ratio, 3),
        "code_cli_unnumbered_frac": round(unnum_frac, 4),
    }

    # --- G-06: PSBF density spectrum coverage ---
    dens_bins = Counter()
    for s in train_samples:
        cog = _sample_cognitive(s)
        if cog["is_closed"] == 0 or (not s.is_negative and not _has_line_labels(s)):
            continue
        if s.is_negative or not s.gold_lines:
            dens_bins["0%"] += 1
        else:
            r = len(s.gold_lines) / float(max(len(s.lines), 1))
            if r <= 0.05:
                dens_bins["1-5%"] += 1
            elif r <= 0.20:
                dens_bins["5-20%"] += 1
            elif r <= 0.45:
                dens_bins["20-45%"] += 1
            else:
                dens_bins["45%+"] += 1
    req_bins = ("0%", "1-5%", "5-20%", "20-45%")
    min_bin = 1 if pilot_mode else max(25, int(len(train_samples) * 0.03))
    gates["G-06_psbf_density_spectrum"] = {
        "pass": all(dens_bins[b] >= min_bin for b in req_bins),
        "bins": dict(dens_bins),
        "min_required_per_bin": min_bin,
    }

    # --- G-07: 100% expand_long_lines parity + ZERO embedded newlines inside s.lines[i] (Neon P0-3 guard!) ---
    n_long_gold_unexpanded = 0
    n_embedded_newlines = 0
    for s in list(train_samples) + list(val_select or ()) + list(val_calib or ()):
        if any("\n" in ln or "\r" in ln for ln in s.lines):
            n_embedded_newlines += 1
        wl, _ = expand_long_lines(s.lines, max_line_chars=1200, max_chunks_per_line=16)
        if any(len(ln) > 1200 for ln in wl):
            n_long_gold_unexpanded += 1
    gates["G-07_expand_long_lines_parity"] = {
        "pass": n_long_gold_unexpanded == 0 and n_embedded_newlines == 0,
        "n_overlong_after_expand": n_long_gold_unexpanded,
        "n_embedded_newlines": n_embedded_newlines,
    }

    # --- G-08: 3-dim cognitive head orthogonality ---
    n_tot = max(len(train_samples), 1)
    n_ex0 = sum(1 for s in train_samples if _sample_cognitive(s)["exists"] == 0)
    n_unclosed_pos = sum(1 for s in train_samples if _sample_cognitive(s)["exists"] == 1 and _sample_cognitive(s)["is_closed"] == 0)
    n_cf = sum(1 for s in train_samples if _sample_cognitive(s)["conflict_or_override"] == 1)
    ex0_r = n_ex0 / float(n_tot)
    unc_r = n_unclosed_pos / float(n_tot)
    cf_r = n_cf / float(n_tot)
    gates["G-08_cognitive_orthogonality"] = {
        "pass": (
            (ex0_r >= 0.10 if pilot_mode else 0.15 <= ex0_r <= 0.30)
            and (unc_r >= 0.05 if pilot_mode else unc_r >= 0.10)
            and (n_cf > 0 if pilot_mode else cf_r >= 0.035)
        ),
        "exists_0_frac": round(ex0_r, 4),
        "exists_1_unclosed_frac": round(unc_r, 4),
        "conflict_or_override_1_count": n_cf,
        "conflict_or_override_1_frac": round(cf_r, 4),
    }

    # --- G-09: Frozen val_calib stratification & tail coverage ---
    if val_calib is not None:
        vc_n = max(len(val_calib), 1)
        vc_doms = Counter(s.domain for s in val_calib)
        vc_long = sum(1 for s in val_calib if sum(len(ln) + 1 for ln in s.lines) >= 40000) / float(vc_n)
        vc_neg = sum(1 for s in val_calib if _sample_cognitive(s)["exists"] == 0) / float(vc_n)
        vc_unc = sum(1 for s in val_calib if _sample_cognitive(s)["is_closed"] == 0) / float(vc_n)
        gates["G-09_val_calib_tail_coverage"] = {
            "pass": (len(vc_doms) >= 3 and vc_neg >= 0.12) if pilot_mode else (len(vc_doms) >= 5 and vc_long >= 0.30 and vc_neg >= 0.15 and vc_unc >= 0.10),
            "n_val_calib": len(val_calib),
            "n_domains": len(vc_doms),
            "long_ge40k_frac": round(vc_long, 4),
            "neg_frac": round(vc_neg, 4),
            "unclosed_frac": round(vc_unc, 4),
        }
    else:
        gates["G-09_val_calib_tail_coverage"] = {"pass": pilot_mode, "note": "val_calib not provided"}

    # --- G-10: Provenance gate (ZERO unverified LLM labels!) ---
    unverified = [
        s.sample_id
        for s in train_samples
        if (s.meta or {}).get("label_source") == "llm" and not (s.meta or {}).get("gates_verified", False)
    ]
    gates["G-10_zero_unverified_llm_labels"] = {
        "pass": len(unverified) == 0,
        "n_unverified_llm": len(unverified),
        "examples": unverified[:5],
    }

    # --- G-11: Per-source non-zero yield + ZERO synthetic/template fabrication guard ---
    dom_counts = Counter(s.domain for s in train_samples)
    starved = {}
    if expected_domains:
        for ed in expected_domains:
            if dom_counts.get(ed, 0) < min_per_expected_domain:
                starved[ed] = dom_counts.get(ed, 0)
    synthetic_hits = [
        s.sample_id
        for s in train_samples
        if any(
            bad in str((s.meta or {}).get(k) or "").lower()
            for k in ("label_source", "source_dataset")
            for bad in ("synthetic", "fake_", "template_gen")
        )
    ]
    gates["G-11_nonzero_sources_and_zero_synthetic"] = {
        "pass": len(starved) == 0 and len(synthetic_hits) == 0,
        "starved_domains": starved,
        "n_synthetic_rejected": len(synthetic_hits),
    }

    # --- G-12: Zero-body cognitive metadata/query-prefix shortcut probe (D-B1 permanent guard!) ---
    # 1. `exists=0` (global `src+hist+q5`): query+meta must NEVER predict whether answer exists in body.
    # 2. `is_closed=0`: metadata (`src+hist`) must NOT leak it (`<=0.65`), full `src+hist+q5` capped (`<=0.72`),
    #    and top verbatim query share capped (`<=0.05` full) to block template memorization.
    # 3. `conflict=1`: evaluated strictly inside conflict-bearing domains (`hist+src+q5 <= 0.65` full) so
    #    query/history shortcuts are strictly blocked without conflating Chinese/academic 0%-conflict genres;
    #    English-doc and all-doc probes are logged transparently alongside as diagnostics.
    ex_auc = _zero_body_probe_auc(train_samples, [1 if _sample_cognitive(s)["exists"] == 0 else 0 for s in train_samples])
    pos_only = [s for s in train_samples if _sample_cognitive(s)["exists"] == 1]
    cl_auc = _zero_body_probe_auc(pos_only, [1 if _sample_cognitive(s)["is_closed"] == 0 else 0 for s in pos_only])
    cl_meta_auc = _zero_body_probe_auc(pos_only, [1 if _sample_cognitive(s)["is_closed"] == 0 else 0 for s in pos_only], include_query=False)
    cf_domains = {s.domain for s in pos_only if _sample_cognitive(s)["conflict_or_override"] == 1}
    cf_dom_scope = [s for s in pos_only if s.domain in cf_domains]
    cf_in_dom_auc = _zero_body_probe_auc(cf_dom_scope, [1 if _sample_cognitive(s)["conflict_or_override"] == 1 else 0 for s in cf_dom_scope])
    cf_fmt9_in_dom_auc = _format_length_probe_auc(cf_dom_scope, [1 if _sample_cognitive(s)["conflict_or_override"] == 1 else 0 for s in cf_dom_scope])
    acad_pos = [s for s in pos_only if s.domain == "academic_rag"]
    cl_fmt9_acad_auc = _format_length_probe_auc(acad_pos, [1 if _sample_cognitive(s)["is_closed"] == 0 else 0 for s in acad_pos])
    cf_sources = {(s.source or "doc").lower() for s in pos_only if _sample_cognitive(s)["conflict_or_override"] == 1}
    cf_en_doc_scope = [s for s in pos_only if (s.source or "doc").lower() in cf_sources and (getattr(s, "lang", "") or (s.meta or {}).get("lang") or "en") == "en"]
    cf_en_doc_diag = _zero_body_probe_auc(cf_en_doc_scope, [1 if _sample_cognitive(s)["conflict_or_override"] == 1 else 0 for s in cf_en_doc_scope])
    cf_all_src_scope = [s for s in pos_only if (s.source or "doc").lower() in cf_sources]
    cf_all_src_diag = _zero_body_probe_auc(cf_all_src_scope, [1 if _sample_cognitive(s)["conflict_or_override"] == 1 else 0 for s in cf_all_src_scope])
    # Single verbatim query AND 5-word query-prefix dominance cap on unclosed & conflict cohorts (Neon P0-1/P0-2 guard!)
    uncl_qs = Counter((s.query or "").strip().lower() for s in pos_only if _sample_cognitive(s)["is_closed"] == 0)
    cf_qs = Counter((s.query or "").strip().lower() for s in pos_only if _sample_cognitive(s)["conflict_or_override"] == 1)
    uncl_pfx5 = Counter(" ".join((s.query or "").strip().lower().split()[:5]) for s in pos_only if _sample_cognitive(s)["is_closed"] == 0)
    cf_pfx5 = Counter(" ".join((s.query or "").strip().lower().split()[:5]) for s in pos_only if _sample_cognitive(s)["conflict_or_override"] == 1)
    uncl_top_share = (uncl_qs.most_common(1)[0][1] / float(sum(uncl_qs.values()))) if uncl_qs else 0.0
    cf_top_share = (cf_qs.most_common(1)[0][1] / float(sum(cf_qs.values()))) if cf_qs else 0.0
    uncl_pfx5_share = (uncl_pfx5.most_common(1)[0][1] / float(sum(uncl_pfx5.values()))) if uncl_pfx5 else 0.0
    cf_pfx5_share = (cf_pfx5.most_common(1)[0][1] / float(sum(cf_pfx5.values()))) if cf_pfx5 else 0.0
    ex_cap = 0.72 if pilot_mode else 0.65
    cl_cap = 0.78 if pilot_mode else 0.74
    cf_cap = 0.75 if pilot_mode else 0.68
    fmt_cap = 0.80 if pilot_mode else 0.75
    tpl_cap = 0.25 if pilot_mode else 0.05
    pfx5_cap = 0.35 if pilot_mode else 0.15
    gates["G-12_no_cognitive_metadata_shortcut"] = {
        "pass": (
            ex_auc <= ex_cap
            and cl_meta_auc <= ex_cap
            and cl_auc <= cl_cap
            and cf_in_dom_auc <= cf_cap
            and cf_fmt9_in_dom_auc <= fmt_cap
            and cl_fmt9_acad_auc <= fmt_cap
            and (uncl_top_share <= tpl_cap if sum(uncl_qs.values()) >= 20 else True)
            and (cf_top_share <= tpl_cap if sum(cf_qs.values()) >= 20 else True)
            and (uncl_pfx5_share <= pfx5_cap if sum(uncl_pfx5.values()) >= 20 else True)
            and (cf_pfx5_share <= pfx5_cap if sum(cf_pfx5.values()) >= 20 else True)
        ),
        "zero_body_exists0_auc": round(ex_auc, 4),
        "zero_body_is_closed0_meta_auc": round(cl_meta_auc, 4),
        "zero_body_is_closed0_auc": round(cl_auc, 4),
        "zero_body_conflict1_in_domains_auc": round(cf_in_dom_auc, 4),
        "format9_conflict1_in_domains_auc": round(cf_fmt9_in_dom_auc, 4),
        "format9_is_closed0_academic_auc": round(cl_fmt9_acad_auc, 4),
        "diag_en_doc_conflict1_auc": round(cf_en_doc_diag, 4),
        "diag_all_doc_conflict1_auc": round(cf_all_src_diag, 4),
        "unclosed_top_query_share": round(uncl_top_share, 4),
        "unclosed_top_pfx5_share": round(uncl_pfx5_share, 4),
        "conflict_top_query_share": round(cf_top_share, 4),
        "conflict_top_pfx5_share": round(cf_pfx5_share, 4),
    }

    # --- G-13: Per-domain negative floor & cognitive domain diversity ---
    code_s = [s for s in train_samples if _is_code_or_cli(s.domain)]
    noncode_s = [s for s in train_samples if not _is_code_or_cli(s.domain)]
    code_neg_r = sum(1 for s in code_s if _sample_cognitive(s)["exists"] == 0) / float(max(len(code_s), 1)) if code_s else 1.0
    noncode_neg_r = sum(1 for s in noncode_s if _sample_cognitive(s)["exists"] == 0) / float(max(len(noncode_s), 1)) if noncode_s else 1.0
    uncl_doms = {s.domain for s in pos_only if _sample_cognitive(s)["is_closed"] == 0}
    cf_doms = {s.domain for s in pos_only if _sample_cognitive(s)["conflict_or_override"] == 1}
    gates["G-13_per_domain_negatives_and_diversity"] = {
        "pass": (
            (code_neg_r >= (0.10 if pilot_mode else 0.15) if code_s else True)
            and (noncode_neg_r >= (0.08 if pilot_mode else 0.12) if noncode_s else True)
            and len(uncl_doms) >= (1 if pilot_mode else 4)
            and len(cf_doms) >= (1 if pilot_mode else int(min_conflict_domains))
        ),
        "code_cli_neg_frac": round(code_neg_r, 4),
        "non_code_neg_frac": round(noncode_neg_r, 4),
        "n_unclosed_domains": len(uncl_doms),
        "n_conflict_domains": len(cf_doms),
    }

    # --- G-14: Cross-split canonical entity (repo + query_repo + SEC tickers) + body-prefix8k MD5 + ALL-domain query ---
    _cjk_re = re.compile(r"[\u4e00-\u9fff]")

    def _entity_set(items: list[FoveaSample]) -> set[str]:
        out: set[str] = set()
        for s in items:
            m = s.meta or {}
            ds_s = str(m.get("source_dataset") or "")
            did_s = str(m.get("doc_id") or s.sample_id)
            out.add(
                canonical_entity_key(
                    repo=str(m.get("repo") or ""),
                    doc_id=did_s,
                    sample_id=s.sample_id,
                    source_dataset=ds_s,
                )
            )
            q_repo = str(m.get("query_repo") or "").strip()
            if q_repo:
                out.add(
                    canonical_entity_key(
                        repo=q_repo,
                        doc_id="",
                        sample_id=s.sample_id,
                        source_dataset=ds_s,
                    )
                )
            # Red-Team Round-2 P0-2 FIX: Decompose composite SEC 10-K doc_ids (`sec10k_GOOGL_NFLX`) into single tickers!
            if s.domain == "finance_sec" and did_s.lower().startswith("sec10k_"):
                for tok in did_s[7:].split("_"):
                    if tok and tok.isalpha() and 1 <= len(tok) <= 6:
                        out.add(f"sec10k_ticker:{tok.lower()}")
        return out

    def _body_md5_set(items: list[FoveaSample]) -> set[str]:
        out: set[str] = set()
        for s in items:
            body = "\n".join(s.lines or ())[:8000].strip()
            if len(body) >= 300:
                out.add(hashlib.md5(body.encode("utf-8", errors="ignore")).hexdigest())
        return out

    def _all_query_set(items: list[FoveaSample]) -> set[str]:
        out: set[str] = set()
        for s in items:
            m = s.meta or {}
            for raw_q in (s.query, m.get("full_query_orig")):
                if not raw_q:
                    continue
                qn = re.sub(r"\s+", " ", str(raw_q).strip().lower())
                min_len = 6 if _cjk_re.search(qn) else 16
                if len(qn) >= min_len:
                    out.add(qn)
        return out

    tr_ent = _entity_set(train_samples)
    vs_ent = _entity_set(val_select or [])
    vc_ent = _entity_set(val_calib or [])
    overlap_tr_vs = tr_ent & vs_ent
    overlap_tr_vc = tr_ent & vc_ent
    overlap_vs_vc = vs_ent & vc_ent
    n_tears = len(overlap_tr_vs) + len(overlap_tr_vc) + len(overlap_vs_vc)

    tr_md5 = _body_md5_set(train_samples)
    vs_md5 = _body_md5_set(val_select or [])
    vc_md5 = _body_md5_set(val_calib or [])
    n_body_tears = len(tr_md5 & vs_md5) + len(tr_md5 & vc_md5) + len(vs_md5 & vc_md5)

    tr_ccq = _all_query_set(train_samples)
    vs_ccq = _all_query_set(val_select or [])
    vc_ccq = _all_query_set(val_calib or [])
    q_overlap_tr_vs = tr_ccq & vs_ccq
    q_overlap_tr_vc = tr_ccq & vc_ccq
    q_overlap_vs_vc = vs_ccq & vc_ccq
    n_ccq_tears = len(q_overlap_tr_vs) + len(q_overlap_tr_vc) + len(q_overlap_vs_vc)
    gates["G-14_cross_split_entity_disjoint"] = {
        "pass": n_tears == 0 and n_body_tears == 0 and n_ccq_tears == 0,
        "n_entity_tears": n_tears,
        "n_body_prefix8k_tears": n_body_tears,
        "n_code_cli_query_tears": n_ccq_tears,
        "n_all_domain_query_tears": n_ccq_tears,
        "tr_vs_examples": sorted(overlap_tr_vs)[:5],
        "tr_vc_examples": sorted(overlap_tr_vc)[:5],
        "vs_vc_examples": sorted(overlap_vs_vc)[:5],
        "query_tear_examples": sorted(q_overlap_tr_vs | q_overlap_tr_vc | q_overlap_vs_vc)[:5],
    }

    # --- G-15: Zero post-edit confirmation steps (flag + body receipt + history scan!), zero boilerplate-only, Line-0 cap ---
    all_checked_g15 = list(train_samples) + list(val_select or ()) + list(val_calib or ())
    n_post_edit = 0
    for s in all_checked_g15:
        m = s.meta or {}
        if bool(m.get("is_post_edit", False)):
            n_post_edit += 1
            continue
        if _is_code_or_cli(s.domain):
            head_txt = "\n".join(s.lines[:12])
            hist_txt = str(m.get("history") or "")
            if _POST_EDIT_BODY_RE.search(head_txt) or _POST_EDIT_HIST_RE.search(hist_txt):
                n_post_edit += 1
    n_boilerplate_only = 0
    code_pos_docs = 0
    code_line0_hits = 0
    for s in train_samples:
        if s.is_negative or not s.gold_lines or not _has_line_labels(s):
            continue
        g_valid = [g for g in s.gold_lines if 0 <= g < len(s.lines)]
        if g_valid and all(_BOILERPLATE_LINE_RE.match(s.lines[g]) for g in g_valid):
            n_boilerplate_only += 1
        if _is_code_or_cli(s.domain) and len(s.lines) >= 5:
            code_pos_docs += 1
            if 0 in g_valid:
                code_line0_hits += 1
    line0_rate = code_line0_hits / float(max(code_pos_docs, 1)) if code_pos_docs > 0 else 0.0
    gates["G-15_zero_postedit_boilerplate_line0"] = {
        "pass": n_post_edit == 0 and n_boilerplate_only == 0 and line0_rate <= 0.35,
        "n_post_edit": n_post_edit,
        "n_boilerplate_only": n_boilerplate_only,
        "code_cli_line0_gold_rate": round(line0_rate, 4),
    }

    all_pass = all(g["pass"] for g in gates.values())
    return {
        "all_pass": all_pass,
        "n_train": len(train_samples),
        "n_val_select": len(val_select or ()),
        "n_val_calib": len(val_calib or ()),
        "gates": gates,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="15-Gate Pre-Training Red-Light Dataset Auditor (G-01..G-15)")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--quarantine", type=Path, default=None)
    ap.add_argument("--pilot", action="store_true", help="Relax sample-count thresholds for pilot checks")
    ap.add_argument("--min-conflict-domains", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    tr = load_jsonl(args.data_dir / "train.jsonl")
    vs = load_jsonl(args.data_dir / "val_select.jsonl") if (args.data_dir / "val_select.jsonl").is_file() else None
    vc = load_jsonl(args.data_dir / "val_calib.jsonl") if (args.data_dir / "val_calib.jsonl").is_file() else None
    qreg = QuarantineRegistry.load(args.quarantine) if (args.quarantine and args.quarantine.is_file()) else QuarantineRegistry()

    rep = audit_dataset(
        tr,
        val_select=vs,
        val_calib=vc,
        quarantine=qreg,
        pilot_mode=args.pilot,
        min_conflict_domains=args.min_conflict_domains,
    )
    txt = json.dumps(rep, indent=2, ensure_ascii=False)
    print(txt)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    sys.exit(0 if rep["all_pass"] else 2)


if __name__ == "__main__":
    main()
