"""Exact tie-aware evaluation & calibration metrics (zero sklearn dependency)."""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_BM25_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    rank_sum_pos = float(np.sum(ranks[y_sorted == 1]))
    return (rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg)


def recall_at_frac(scores: np.ndarray, gold: set[int], frac: float) -> float:
    if not gold or len(scores) == 0:
        return 0.0
    k = max(1, int(math.ceil(len(scores) * frac)))
    top = set(np.argsort(-scores)[:k].tolist())
    return len(top & gold) / len(gold)


def abstain_auroc(is_negative: list[bool], abstain_scores: list[float]) -> float:
    y = np.array([1 if neg else 0 for neg in is_negative], dtype=np.int64)
    s = np.asarray(abstain_scores, dtype=np.float64)
    return roc_auc_score(y, s)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over [0, 1]."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y[mask]))
        conf = float(np.mean(p[mask]))
        ece += (float(np.sum(mask)) / len(p)) * abs(acc - conf)
    return float(ece)


_CAMEL_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\b)|\d+")


def _tokenize_bm25(text: str) -> list[str]:
    out: list[str] = []
    for tok in _BM25_TOKEN_RE.findall(text):
        tl = tok.lower()
        out.append(tl)
        if "_" in tok:
            for part in tok.split("_"):
                pl = part.lower()
                if len(pl) >= 2 and pl != tl:
                    out.append(pl)
                if any(c.isupper() for c in part) and any(c.islower() for c in part):
                    for cp in _CAMEL_SPLIT_RE.findall(part):
                        cpl = cp.lower()
                        if len(cpl) >= 2 and cpl != pl:
                            out.append(cpl)
        elif any(c.isupper() for c in tok) and any(c.islower() for c in tok):
            for cp in _CAMEL_SPLIT_RE.findall(tok):
                cpl = cp.lower()
                if len(cpl) >= 2 and cpl != tl:
                    out.append(cpl)
    return out


def bm25_score_lines(query: str, lines: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Standard Okapi BM25 line scorer (zero external deps, identifier + sub-token support)."""
    n = len(lines)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    q_toks = _tokenize_bm25(query)
    if not q_toks:
        return np.zeros(n, dtype=np.float32)

    docs = [_tokenize_bm25(ln) for ln in lines]
    df: Counter[str] = Counter()
    lens = np.array([len(d) for d in docs], dtype=np.float64)
    avgdl = max(float(lens.mean()), 1.0)
    tfs = [Counter(d) for d in docs]
    for tf in tfs:
        for t in tf:
            df[t] += 1

    scores = np.zeros(n, dtype=np.float64)
    for t in set(q_toks):
        dft = df.get(t, 0)
        if dft == 0:
            continue
        idf = math.log(1.0 + (n - dft + 0.5) / (dft + 0.5))
        for i, tf in enumerate(tfs):
            f = tf.get(t, 0)
            if f > 0:
                denom = f + k1 * (1.0 - b + b * (lens[i] / avgdl))
                scores[i] += idf * (f * (k1 + 1.0)) / denom
    return scores.astype(np.float32)
