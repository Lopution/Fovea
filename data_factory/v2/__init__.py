"""Fovea v2 Zero-Unverified-Hallucination Data Factory & 10-Gate Pre-Training Auditor."""
from __future__ import annotations

import hashlib
import re

_LINE_SEP_RE = re.compile(r"\r\n|\r|\u0085|\u2028|\u2029")


def normalize_lines(text: str) -> list[str]:
    """Single canonical line coordinate system shared across labeling, verification, training, and inference.

    Normalizes CRLF/CR/Unicode line separators strictly once and splits on `\\n` (never mixes `splitlines()`,
    `splitlines(keepends=True)`, and `strip().splitlines()` which caused +-1..N drift in competitor scripts!).
    """
    if not text:
        return []
    return _LINE_SEP_RE.sub("\n", text).split("\n")


def stable_hash_id(text: str, prefix: str = "s") -> str:
    return f"{prefix}_{hashlib.sha256(text.encode('utf-8', errors='replace')).hexdigest()[:16]}"


__all__ = ["normalize_lines", "stable_hash_id"]
