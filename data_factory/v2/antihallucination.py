"""Gates 1, 2, 3, 5: Zero-Unverified-LLM-Label Anti-Hallucination Verification Pipeline.

Every LLM-annotated sample MUST pass ALL programmatic gates before entering training:
  - Gate 1 (0 cost): Strict JSON Schema + truncation block + dual-end 24-char quote anchor alignment (+-5 unique snap or REJECT)
  - Gate 2 (0 cost): Objective ground-truth anchor preservation (same-file patch / str_replace / known answer atoms)
  - Gate 3 (0 cost): Anti-laziness keep-ratio bounds, blank/comment bloat filter, lazy fake-negative check
  - Gate 4 (0 cost): Deterministic structural landmark closure (`landmarks.py` — LLM NEVER counts braces/headers!)
  - Gate 5 (cross-family blind verifier): Blind sufficiency test on pruned view ONLY (`D~`, zero CoT / raw doc leak!)
            + leave-one-cluster-out necessity drop + deterministic `skeleton` fallback on exploratory ambiguity
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Callable, Protocol

from data_factory.v2.landmarks import apply_deterministic_landmarks, extract_code_skeleton, extract_doc_skeleton
from fovea.v1 import render_pruned_skeleton

_WS_RE = re.compile(r"\s+")
_COMMENT_PREFIXES = ("#", "//", "/*", "*", "<!--", "--")


def _norm_quote(s: str) -> str:
    return _WS_RE.sub("", s).lower()


def _quote_match_score(quote: str, line_text: str) -> float:
    """Normalized similarity `[0, 1]` between quoted 24-char prefix and actual source line."""
    nq = _norm_quote(quote)
    nl = _norm_quote(line_text)
    if not nq:
        return 0.0
    if not nl:
        return 0.0
    # Prefix check first (handles quotes taken from the first ~24 non-space chars of a long line)
    if nl.startswith(nq) or nq in nl:
        return 1.0
    head = nl[: max(len(nq), 1) + 4]
    return float(SequenceMatcher(None, nq, head).ratio())


@dataclass
class VerifiedAnnotation:
    status: str  # "PASS" | "FALLBACK_SKELETON" | "REJECT_*"
    reason: str
    label_mode: str = "confident"
    core_lines: set[int] = field(default_factory=set)
    landmark_lines: set[int] = field(default_factory=set)
    kept_lines: set[int] = field(default_factory=set)
    cognitive: dict[str, int] = field(default_factory=lambda: {"exists": 0, "is_closed": 1, "conflict_or_override": 0})
    snapped_count: int = 0
    needs_necessity_audit: bool = False
    blind_feedback: str = ""


# ---------------------------------------------------------------------------
# Gate 1: Strict Schema + Dual-End Text Anchor Verification (+-5 Unique Snap)
# ---------------------------------------------------------------------------

def gate1_parse_and_align_anchors(
    raw_json: str,
    lines: list[str],
    *,
    finish_reason: str = "stop",
    snap_radius: int = 5,
    min_quote_sim: float = 0.85,
) -> VerifiedAnnotation:
    """Parse strict structured JSON and verify every span's dual-end quotes against `lines`."""
    if finish_reason == "length":
        return VerifiedAnnotation(status="REJECT_TRUNCATED", reason="llm_output_truncated_by_max_tokens")

    txt = raw_json.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\n?", "", txt)
        txt = re.sub(r"\n?```$", "", txt).strip()
    try:
        obj = json.loads(txt)
    except Exception as exc:
        return VerifiedAnnotation(status="REJECT_PARSE", reason=f"invalid_json:{exc}")
    if not isinstance(obj, dict):
        return VerifiedAnnotation(status="REJECT_PARSE", reason="json_root_not_object")

    label_mode = str(obj.get("label_mode") or "").strip().lower()
    if label_mode not in ("confident", "skeleton", "uncompressible", "no_match"):
        return VerifiedAnnotation(status="REJECT_SCHEMA", reason=f"invalid_label_mode:{label_mode}")

    cog_raw = obj.get("cognitive")
    if not isinstance(cog_raw, dict):
        return VerifiedAnnotation(status="REJECT_SCHEMA", reason="missing_cognitive_object")
    cognitive: dict[str, int] = {}
    for k in ("exists", "is_closed"):
        v = cog_raw.get(k)
        if v not in (0, 1, False, True):
            return VerifiedAnnotation(status="REJECT_SCHEMA", reason=f"invalid_cognitive_{k}:{v}")
        cognitive[k] = int(bool(v))
    if "conflict_or_override" in cog_raw:
        v_cf = cog_raw.get("conflict_or_override")
        if v_cf not in (0, 1, False, True):
            return VerifiedAnnotation(status="REJECT_SCHEMA", reason=f"invalid_cognitive_conflict_or_override:{v_cf}")
        cognitive["conflict_or_override"] = int(bool(v_cf))
    elif "override_risk" in cog_raw or "has_conflict" in cog_raw:
        v_ov = cog_raw.get("override_risk", 0)
        v_hc = cog_raw.get("has_conflict", 0)
        if v_ov not in (0, 1, False, True) or v_hc not in (0, 1, False, True):
            return VerifiedAnnotation(status="REJECT_SCHEMA", reason="invalid_legacy_conflict_flags")
        cognitive["conflict_or_override"] = int(bool(v_ov) or bool(v_hc))
    else:
        return VerifiedAnnotation(status="REJECT_SCHEMA", reason="missing_cognitive_conflict_or_override")

    if label_mode == "no_match" or cognitive["exists"] == 0:
        cognitive["exists"] = 0
        cognitive["is_closed"] = 1
        cognitive["conflict_or_override"] = 0

    spans_raw = obj.get("core_spans")
    if not isinstance(spans_raw, list):
        return VerifiedAnnotation(status="REJECT_SCHEMA", reason="missing_core_spans_list")

    n = len(lines)
    core: set[int] = set()
    snapped = 0

    def _align_endpoint(line_1based: int, quote: str) -> tuple[int | None, bool, str]:
        idx0 = line_1based - 1
        if not (0 <= idx0 < n):
            return None, False, f"out_of_bounds:{line_1based}/{n}"
        if not quote or len(_norm_quote(quote)) < 3:
            # Allow very short non-empty lines (e.g. `}`, `]`, `pass`) only on exact match
            if _norm_quote(quote) and _norm_quote(quote) == _norm_quote(lines[idx0]):
                return idx0, False, "ok"
            return None, False, f"missing_or_short_quote_at_L{line_1based}"
        if _quote_match_score(quote, lines[idx0]) >= min_quote_sim:
            return idx0, False, "ok"
        # Search unique snap inside [idx0 - snap_radius, idx0 + snap_radius]
        lo, hi = max(0, idx0 - snap_radius), min(n - 1, idx0 + snap_radius)
        matches = [j for j in range(lo, hi + 1) if _quote_match_score(quote, lines[j]) >= min_quote_sim]
        if len(matches) == 1:
            return matches[0], True, "snapped"
        if len(matches) > 1:
            return None, False, f"ambiguous_snap_L{line_1based}:{len(matches)}_candidates"
        return None, False, f"hallucinated_anchor_L{line_1based}"

    for sp in spans_raw:
        if not isinstance(sp, dict):
            return VerifiedAnnotation(status="REJECT_SCHEMA", reason="span_item_not_dict")
        try:
            s_ln = int(sp["start_line"])
            e_ln = int(sp["end_line"])
        except Exception:
            return VerifiedAnnotation(status="REJECT_SCHEMA", reason="non_integer_span_bounds")
        if s_ln > e_ln:
            return VerifiedAnnotation(status="REJECT_SCHEMA", reason=f"inverted_span:{s_ln}>{e_ln}")

        sq = str(sp.get("start_quote") or "")
        eq = str(sp.get("end_quote") or (sq if s_ln == e_ln else ""))
        a0, snap_a, err_a = _align_endpoint(s_ln, sq)
        if a0 is None:
            return VerifiedAnnotation(status="REJECT_ANCHOR", reason=f"start:{err_a}")
        b0, snap_b, err_b = _align_endpoint(e_ln, eq)
        if b0 is None:
            return VerifiedAnnotation(status="REJECT_ANCHOR", reason=f"end:{err_b}")
        if a0 > b0:
            return VerifiedAnnotation(status="REJECT_ANCHOR", reason=f"snapped_inverted:{a0}>{b0}")
        if snap_a:
            snapped += 1
        if snap_b:
            snapped += 1
        for li in range(a0, b0 + 1):
            core.add(li)

    return VerifiedAnnotation(
        status="PASS",
        reason="gate1_ok",
        label_mode=label_mode,
        core_lines=core,
        kept_lines=set(core),
        cognitive=cognitive,
        snapped_count=snapped,
    )


# ---------------------------------------------------------------------------
# Gate 2: Objective Programmatic Sufficiency Anchor Check (0 Cost)
# ---------------------------------------------------------------------------

def gate2_objective_anchor_check(
    ann: VerifiedAnnotation,
    lines: list[str],
    *,
    required_lines: set[int] | None = None,
    answer_atoms: list[str] | None = None,
) -> VerifiedAnnotation:
    """Reject immediately if any objectively known ground-truth edit line or answer atom was pruned away."""
    if ann.status != "PASS":
        return ann

    if ann.label_mode == "uncompressible" or ann.cognitive.get("is_closed") == 0:
        return ann

    # 1. Exact required lines (e.g., verified same-file git patch or next_turn `str_replace` lines)
    if required_lines:
        req = {int(i) for i in required_lines if 0 <= int(i) < len(lines) and lines[int(i)].strip()}
        if req:
            if ann.label_mode == "no_match" or ann.cognitive.get("exists") == 0:
                ann.status = "REJECT_LAZY_NEGATIVE"
                ann.reason = f"claimed_no_match_despite_{len(req)}_objective_required_lines"
                return ann
            missing = req - ann.kept_lines
            if missing:
                ann.status = "REJECT_OBJECTIVE_MISS"
                ann.reason = f"missed_{len(missing)}_of_{len(req)}_required_lines:{sorted(missing)[:5]}"
                return ann

    # 2. Known answer atoms (numbers, dates, exact entities from ground-truth A* present in raw D)
    if answer_atoms:
        raw_full = "\n".join(lines).lower()
        pruned_txt = "\n".join(lines[i] for i in sorted(ann.kept_lines) if 0 <= i < len(lines)).lower()
        present_in_raw = [a for a in answer_atoms if a and a.lower() in raw_full]
        if present_in_raw:
            if ann.label_mode == "no_match" or ann.cognitive.get("exists") == 0:
                ann.status = "REJECT_LAZY_NEGATIVE"
                ann.reason = f"claimed_no_match_despite_answer_atoms:{present_in_raw[:3]}"
                return ann
            lost = [a for a in present_in_raw if a.lower() not in pruned_txt]
            if lost:
                ann.status = "REJECT_OBJECTIVE_MISS"
                ann.reason = f"pruned_away_answer_atoms:{lost[:4]}"
                return ann

    return ann


# ---------------------------------------------------------------------------
# Gate 3: Anti-Laziness, Bloat & Shape Consistency Check (0 Cost)
# ---------------------------------------------------------------------------

def gate3_anti_laziness_check(
    ann: VerifiedAnnotation,
    lines: list[str],
    *,
    max_keep_ratio_ge40: float = 0.70,
    audit_keep_ratio_ge150: float = 0.40,
    max_blank_comment_frac: float = 0.25,
) -> VerifiedAnnotation:
    """Reject lazy full-doc retention, comment/blank bloat, and inconsistent empty confident labels."""
    if ann.status != "PASS":
        return ann

    n = len(lines)
    if ann.label_mode == "uncompressible" or ann.cognitive.get("is_closed") == 0:
        return ann
    if ann.label_mode == "no_match" or ann.cognitive.get("exists") == 0:
        if ann.core_lines:
            ann.status = "REJECT_INCONSISTENT"
            ann.reason = "exists=0_but_nonempty_core_spans"
        return ann

    # Positive confident/skeleton sample MUST keep real non-empty content
    if not ann.core_lines:
        ann.status = "REJECT_EMPTY_POSITIVE"
        ann.reason = "exists=1_but_empty_core_spans"
        return ann

    non_ws_chars = sum(len(lines[i].strip()) for i in ann.core_lines if 0 <= i < n)
    if ann.label_mode == "confident" and non_ws_chars < 15:
        ann.status = "REJECT_TRIVIAL_SPAN"
        ann.reason = f"confident_kept_only_{non_ws_chars}_non_ws_chars"
        return ann

    keep_ratio = len(ann.core_lines) / float(max(n, 1))
    if ann.label_mode == "confident" and n >= 40 and keep_ratio > max_keep_ratio_ge40:
        ann.status = "REJECT_LAZY_OVERKEEP"
        ann.reason = f"keep_ratio={keep_ratio:.3f}>{max_keep_ratio_ge40:.2f}_on_{n}_lines"
        return ann
    if n >= 150 and keep_ratio > audit_keep_ratio_ge150:
        ann.needs_necessity_audit = True

    n_bloat = sum(
        1
        for i in ann.core_lines
        if 0 <= i < n and (not lines[i].strip() or lines[i].lstrip().startswith(_COMMENT_PREFIXES))
    )
    if len(ann.core_lines) >= 8 and (n_bloat / float(len(ann.core_lines))) > max_blank_comment_frac:
        ann.status = "REJECT_COMMENT_BLOAT"
        ann.reason = f"blank_or_comment_frac={n_bloat/len(ann.core_lines):.2f}>{max_blank_comment_frac:.2f}"
        return ann

    return ann


# ---------------------------------------------------------------------------
# Gate 5: Cross-Family Blind Sufficiency & Leave-One-Cluster-Out Necessity
# ---------------------------------------------------------------------------

class BlindVerifier(Protocol):
    """Cross-family verifier seeing ONLY pruned view `pruned_text` (NEVER raw doc or annotator CoT)."""

    def verify_sufficiency(
        self,
        *,
        query: str,
        pruned_text: str,
        gold_answer: str | None = None,
        next_turn_summary: str | None = None,
    ) -> tuple[bool, str]:
        """Return `(sufficient, feedback_reason)` strictly from `pruned_text` alone."""
        ...


def run_six_gate_verification(
    raw_llm_json: str,
    lines: list[str],
    *,
    query: str,
    doc_type: str = "code",
    lang: str = "python",
    finish_reason: str = "stop",
    required_lines: set[int] | None = None,
    answer_atoms: list[str] | None = None,
    gold_answer: str | None = None,
    next_turn_summary: str | None = None,
    blind_verifier: BlindVerifier | None = None,
    allow_skeleton_fallback: bool = False,
    run_necessity_drop: bool = False,
) -> VerifiedAnnotation:
    """Execute Gates 1 -> 2 -> 3 -> 4 -> 5 deterministically on one LLM annotation."""
    # Gate 1: strict JSON + dual-end 24-char quote anchor alignment
    ann = gate1_parse_and_align_anchors(raw_llm_json, lines, finish_reason=finish_reason)
    if ann.status != "PASS":
        return ann

    # Gate 2: 0-cost objective ground-truth anchor check
    ann = gate2_objective_anchor_check(ann, lines, required_lines=required_lines, answer_atoms=answer_atoms)
    if ann.status != "PASS":
        return ann

    # Gate 3: 0-cost anti-laziness & consistency check
    ann = gate3_anti_laziness_check(ann, lines)
    if ann.status != "PASS":
        return ann

    # Gate 4: 0-cost deterministic structural landmark closure
    if ann.core_lines and ann.label_mode in ("confident", "skeleton"):
        all_kept, lms = apply_deterministic_landmarks(lines, ann.core_lines, doc_type=doc_type, lang=lang)
        ann.kept_lines = all_kept
        ann.landmark_lines = lms

    # Gate 5: Cross-family blind sufficiency check (and optional leave-one-cluster-out necessity check)
    if blind_verifier is not None and ann.kept_lines and ann.label_mode == "confident":
        pruned_view = render_pruned_skeleton(lines, ann.kept_lines, number_lines=True)
        ok, fb = blind_verifier.verify_sufficiency(
            query=query,
            pruned_text=pruned_view,
            gold_answer=gold_answer,
            next_turn_summary=next_turn_summary,
        )
        ann.blind_feedback = fb
        if not ok:
            if allow_skeleton_fallback:
                skel = (
                    extract_code_skeleton(lines, lang=lang)
                    if doc_type in ("code", "source", "repo")
                    else extract_doc_skeleton(lines)
                )
                if len(skel) >= 3:
                    return VerifiedAnnotation(
                        status="FALLBACK_SKELETON",
                        reason=f"blind_insufficient_fallback_skeleton:{fb}",
                        label_mode="skeleton",
                        core_lines=skel,
                        landmark_lines=set(),
                        kept_lines=skel,
                        cognitive={"exists": 1, "is_closed": 0, "conflict_or_override": 0},
                        blind_feedback=fb,
                    )
            ann.status = "REJECT_BLIND_INSUFFICIENT"
            ann.reason = f"blind_verifier_failed:{fb}"
            return ann

        # Gate 5C: Leave-one-cluster-out necessity audit for high-keep or sampled docs
        if run_necessity_drop or ann.needs_necessity_audit:
            # Group non-landmark core lines into contiguous clusters
            s_core = sorted(ann.core_lines)
            clusters: list[set[int]] = []
            for li in s_core:
                if clusters and li <= max(clusters[-1]) + 2:
                    clusters[-1].add(li)
                else:
                    clusters.append({li})
            if len(clusters) >= 2:
                redundant = 0
                for cl in clusters:
                    reduced = ann.kept_lines - cl
                    if not reduced:
                        continue
                    red_view = render_pruned_skeleton(lines, reduced, number_lines=True)
                    still_ok, _ = blind_verifier.verify_sufficiency(
                        query=query,
                        pruned_text=red_view,
                        gold_answer=gold_answer,
                        next_turn_summary=next_turn_summary,
                    )
                    if still_ok:
                        redundant += 1
                if redundant / float(len(clusters)) > 0.50:
                    ann.status = "REJECT_UNNECESSARY_OVERKEEP"
                    ann.reason = f"necessity_drop:{redundant}/{len(clusters)}_clusters_redundant"
                    return ann

    return ann


def make_annotator_prompt(
    *,
    query: str,
    lines: list[str],
    doc_type: str = "code",
    history: str = "",
    future_window: str = "",
) -> str:
    """Build strict zero-line-drift structured prompt (LLM marks ONLY `core_spans` + 24-char dual quotes)."""
    numbered = "\n".join(f"[L{i + 1:04d}] {ln}" for i, ln in enumerate(lines))
    hist_blk = f"\n### PRIOR_HISTORY\n{history.strip()}\n" if history.strip() else ""
    fut_blk = f"\n### GROUND_TRUTH_NEXT_TURNS_FOR_COUNTERFACTUAL_CHECK\n{future_window.strip()}\n" if future_window.strip() else ""
    return (
        "You are a strict evidence-span annotator for a universal context compiler.\n"
        "RULES:\n"
        "1. Mark ONLY the minimal semantic `core_spans` necessary and sufficient to answer the query or support the next action.\n"
        "2. Do NOT manually list outer enclosing braces, distant class/section headers, or unrelated table headers — a deterministic AST/heading/table post-processor adds structural landmarks automatically.\n"
        "3. Every span MUST include exact `start_quote` and `end_quote` (first ~24 non-space characters copied verbatim from `start_line` and `end_line` without the `[Lxxxx]` prefix).\n"
        "4. Set `label_mode='uncompressible'` and `cognitive.is_closed=0` ONLY when this observation is physically UNCOMPRESSIBLE (e.g., full-document summary, exhaustive counting/aggregation across most lines). If a subset of lines cleanly supports the next agent step (even an intermediate search or directory listing), set `label_mode='confident'` and `cognitive.is_closed=1`.\n"
        "5. If the document genuinely contains no relevant evidence, set `label_mode='no_match'`, `cognitive.exists=0`, `cognitive.is_closed=1`, and `core_spans=[]`.\n"
        "6. If two passages override or contradict each other, include BOTH in `core_spans` and set `conflict_or_override=1`.\n"
        "Return ONLY valid JSON matching:\n"
        '{"reasoning":"...","label_mode":"confident|skeleton|uncompressible|no_match",'
        '"cognitive":{"exists":0|1,"is_closed":0|1,"conflict_or_override":0|1},'
        '"core_spans":[{"start_line":1,"end_line":2,"start_quote":"...","end_quote":"...","role":"core_evidence"}]}\n'
        f"{hist_blk}"
        f"\n### QUERY ({doc_type})\n{query.strip()}\n"
        f"{fut_blk}"
        f"\n### DOCUMENT ({len(lines)} lines)\n{numbered}\n"
    )


__all__ = [
    "BlindVerifier",
    "VerifiedAnnotation",
    "gate1_parse_and_align_anchors",
    "gate2_objective_anchor_check",
    "gate3_anti_laziness_check",
    "make_annotator_prompt",
    "run_six_gate_verification",
]
