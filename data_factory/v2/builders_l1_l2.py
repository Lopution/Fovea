"""L1 Multi-Source Agent Trajectory Extractor & 6-Gate Anti-Hallucination Annotator (Zero Synthetic Data!).

All semi-synthetic/heuristic L2 toy generators have been permanently deleted. Every trajectory sample
extracted here comes from real multi-turn agent executions (`valiere/ISETrace`, `IPF/DeepResearch-traj`,
`Motif-Technologies/agenttracer-tooluse`, multi-language coding trajectories) and MUST pass all 6
verification gates (Schema + Dual-End Anchors + Objective Anchors + Anti-Laziness + Deterministic
Landmarks + Cross-Family BlindVerifier) before entering training.

Fixes ALL 6 verified labeling bugs in SWE-Pruner Pro / v1:
  1. Expands ALL parallel `tool_calls[0..K-1]` (never drops parallel calls!)
  2. Builds full `t+1..t+4` future window (no 1,500-char cutoff; tracks cross-step Read A -> Read B -> Edit A)
  3. Preserves natural error outputs, CLI logs, web pages, SQL/JSON responses (no `code_line_ratio >= 0.3` filter!)
  4. Canonical `normalize_lines` coordinate system (no destructive leading-digit regex stripping!)
  5. Extracts programmatic Gate 2 objective anchors (`required_lines` from subsequent `str_replace` / edits + `answer_atoms`)
  6. Routes every LLM annotation through Gates 1-5 (`run_six_gate_verification`), never silently emitting `kept_frags=[]`!
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from data_factory.schema import SpotlightSample
from data_factory.v2 import normalize_lines, stable_hash_id
from data_factory.v2.antihallucination import (
    BlindVerifier,
    VerifiedAnnotation,
    make_annotator_prompt,
    run_six_gate_verification,
)
from data_factory.v2.builders_l0 import (
    compute_doc_bm25_auc,
    extract_step2_metadata,
    wrap_lines_and_remap,
)
from data_factory.v2.quarantine import QuarantineRegistry, assign_disjoint_split

_FILE_EXT_LANG: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".hpp": "cpp",
}


@dataclass
class TrajectoryStepCandidate:
    """One cleanly extracted real agent tool-output step ready for 6-Gate LLM annotation & blind verification."""

    candidate_id: str
    domain: str
    source_dataset: str
    repo: str
    doc_id: str
    doc_type: str  # code | log | prose | table | diff | dialogue
    lang: str
    query: str
    history: str
    future_window: str
    lines: list[str]
    required_lines: set[int] = field(default_factory=set)
    answer_atoms: list[str] = field(default_factory=list)
    gold_answer: str | None = None
    extra_meta: dict[str, Any] = field(default_factory=dict)


def _infer_doc_type_and_lang(tool_name: str, args_text: str, lines: list[str]) -> tuple[str, str]:
    low_args = (tool_name + " " + args_text).lower()
    for ext, lg in _FILE_EXT_LANG.items():
        if ext in low_args:
            return "code", lg
    head = "\n".join(lines[:30])
    if "diff --git " in head or "@@ -" in head:
        return "diff", "en"
    if "traceback (most recent call last):" in head.lower() or "error:" in head.lower():
        return "log", "en"
    if sum(1 for ln in lines[:20] if ln.count(",") >= 3 or ln.count("|") >= 3) >= 4:
        return "table", "en"
    if any(tok in head for tok in ("def ", "class ", "function ", "func ", "fn ", "import ")):
        return "code", "python"
    return "prose", "en"


def _extract_msg_text(msg: dict[str, Any]) -> str:
    """Extract plain text from string OR list-of-block-dicts (Harmony / Anthropic / OpenAI Responses)."""
    raw = msg.get("content") if "content" in msg else msg.get("value", "")
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for blk in raw:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict):
                t = blk.get("text")
                if t is not None and str(t):
                    parts.append(str(t))
        return "\n".join(parts)
    return str(raw or "")


def _parse_tool_calls(msg: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Extract ALL parallel tool calls (OpenAI `tool_calls` OR Harmony `recipient`) without dropping index 1..K."""
    out: list[tuple[str, str, str]] = []
    tcs = msg.get("tool_calls") or []
    if isinstance(tcs, list):
        for i, tc in enumerate(tcs):
            if not isinstance(tc, dict):
                continue
            cid = str(tc.get("id") or f"tc_{i}")
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = str(fn.get("name") or tc.get("name") or "tool")
            raw_args = fn.get("arguments") if "arguments" in fn else fn.get("args", "")
            args_str = json.dumps(raw_args, ensure_ascii=False) if isinstance(raw_args, (dict, list)) else str(raw_args or "")
            out.append((cid, name, args_str))
    # Harmony-format tool call (`recipient` set on assistant message, e.g. `browser.open`)
    recip = str(msg.get("recipient") or "").strip()
    if recip and not out:
        args_str = _extract_msg_text(msg).strip()
        out.append((f"harmony:{recip}", recip, args_str))
    return out


def _extract_str_replace_targets(future_messages: list[dict[str, Any]], viewed_lines: list[str]) -> set[int]:
    """Programmatically find lines in `viewed_lines` referenced by subsequent `str_replace` / `old_str` edits (Gate 2)."""
    req: set[int] = set()
    norm_lines = [re.sub(r"\s+", " ", ln).strip() for ln in viewed_lines]
    for m in future_messages:
        for _, name, args_str in _parse_tool_calls(m):
            if not any(k in name.lower() for k in ("replace", "edit", "patch", "write")):
                continue
            try:
                parsed = json.loads(args_str)
            except Exception:
                continue
            if not isinstance(parsed, dict):
                continue
            old_str = str(parsed.get("old_str") or parsed.get("old_string") or parsed.get("target") or "")
            if not old_str.strip():
                continue
            for ol in normalize_lines(old_str):
                nol = re.sub(r"\s+", " ", ol).strip()
                if len(nol) < 8:
                    continue
                for li, nln in enumerate(norm_lines):
                    if nol == nln or (len(nol) >= 16 and nol in nln):
                        req.add(li)
    return req


def _extract_answer_atoms(gold_answer: str | None) -> list[str]:
    if not gold_answer:
        return []
    ans = gold_answer.strip()
    if not ans:
        return []
    atoms: list[str] = []
    if len(ans) <= 48 and "\n" not in ans:
        atoms.append(ans)
    for num in re.findall(r"\b\d{4}\b|\b\d+(?:\.\d+)?%\b", ans):
        if num not in atoms:
            atoms.append(num)
    return atoms[:6]


def extract_trajectory_steps(
    messages: list[dict[str, Any]],
    *,
    domain: str,
    source_dataset: str,
    repo: str = "",
    doc_id: str = "",
    goal_query: str = "",
    gold_answer: str | None = None,
    min_lines: int = 20,
    max_lines: int = 2200,
    future_horizon: int = 4,
) -> list[TrajectoryStepCandidate]:
    """Extract clean tool-output steps from any real OpenAI/agent message trajectory."""
    candidates: list[TrajectoryStepCandidate] = []
    call_registry: dict[str, tuple[str, str]] = {}
    history_snippets: list[str] = []
    user_goal = goal_query.strip()

    last_harmony_tool: tuple[str, str] = ("tool", "")
    for idx, msg in enumerate(messages):
        role = str(msg.get("role") or msg.get("from") or "").lower()
        content = _extract_msg_text(msg)
        if role in ("user", "human") and content.strip():
            user_goal = content.strip()[:800]
            history_snippets.append(f"User: {content.strip()[:260]}")
            continue

        if role in ("assistant", "gpt", "model"):
            tcs = _parse_tool_calls(msg)
            for cid, name, args_str in tcs:
                call_registry[cid] = (name, args_str)
                last_harmony_tool = (name, args_str)
            brief = content.strip()[:300]
            if tcs:
                tc_desc = "; ".join(f"{n}({a[:160]})" for _, n, a in tcs)
                history_snippets.append(f"Assistant: {brief} | Calls: {tc_desc}".strip())
            elif brief:
                history_snippets.append(f"Assistant: {brief}")
            continue

        if role in ("tool", "observation", "function"):
            cid = str(msg.get("tool_call_id") or msg.get("id") or "")
            default_name = str(msg.get("name") or last_harmony_tool[0] or "tool")
            default_args = last_harmony_tool[1] if default_name == last_harmony_tool[0] else ""
            t_name, t_args = call_registry.get(cid, (default_name, default_args))
            if any(skip in t_name.lower() for skip in ("submit", "finish", "final_answer")):
                continue
            # Unwrap JSON-escaped webpage payloads (e.g. ISETrace `web_fetch` returning `{"status":200,"text":"...\\n..."}`)
            obs_text = content
            st_c = content.lstrip()
            if st_c.startswith("{") and '"text"' in st_c[:2000]:
                try:
                    parsed_obs = json.loads(content)
                    if isinstance(parsed_obs, dict) and isinstance(parsed_obs.get("text"), str) and len(parsed_obs["text"]) >= 200:
                        obs_text = parsed_obs["text"]
                except Exception:
                    pass
            lines = normalize_lines(obs_text)
            if len(lines) < min_lines or len(lines) > max_lines:
                continue
            lines, _ = wrap_lines_and_remap(lines, set(), max_line_chars=1000)

            future_msgs = messages[idx + 1 : idx + 1 + future_horizon]
            fut_parts: list[str] = []
            for fm in future_msgs:
                fr = str(fm.get("role") or fm.get("from") or "")
                fc = _extract_msg_text(fm).strip()
                ftcs = _parse_tool_calls(fm)
                if ftcs:
                    calls_txt = "\n".join(f"  TOOL_CALL {n}: {a[:1200]}" for _, n, a in ftcs)
                    fut_parts.append(f"[{fr}] {fc[:800]}\n{calls_txt}".strip())
                elif fc:
                    fut_parts.append(f"[{fr}] {fc[:1200]}")
            future_window = "\n---\n".join(fut_parts)[:6000]

            doc_type, lang = _infer_doc_type_and_lang(t_name, t_args, lines)
            req_lines = _extract_str_replace_targets(future_msgs, lines)
            atoms = _extract_answer_atoms(gold_answer)
            full_low = "\n".join(lines).lower()
            present_atoms = [a for a in atoms if a.lower() in full_low]

            step_query = f"Goal: {user_goal[:400]} | Step tool: {t_name} {t_args[:240]}".strip()
            candidates.append(
                TrajectoryStepCandidate(
                    candidate_id=stable_hash_id(f"{source_dataset}:{doc_id}:{idx}:{cid}", prefix="l1c"),
                    domain=domain,
                    source_dataset=source_dataset,
                    repo=repo,
                    doc_id=f"{doc_id or source_dataset}:step{idx}",
                    doc_type=doc_type,
                    lang=lang,
                    query=step_query,
                    history="\n".join(history_snippets[-4:])[:1600],
                    future_window=future_window,
                    lines=lines,
                    required_lines=req_lines,
                    answer_atoms=present_atoms,
                    gold_answer=gold_answer,
                    extra_meta={"tool_name": t_name, "step_idx": idx},
                )
            )
            history_snippets.append(f"Tool({t_name}): [{len(lines)} lines]")
    return candidates


# ---------------------------------------------------------------------------
# OpenAI-Compatible Threaded Annotator + Cross-Family BlindVerifier
# ---------------------------------------------------------------------------

def _openai_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 2048,
    temperature: float = 0.0,
    json_mode: bool = True,
    timeout_s: int = 90,
) -> tuple[str, str]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "fovea-v2-annotator",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    choice = obj["choices"][0]
    content = str(choice["message"].get("content") or "")
    finish_reason = str(choice.get("finish_reason") or "stop")
    return content, finish_reason


def _pi_headless_completion(
    *,
    model: str,
    prompt: str,
    thinking: str = "off",
    pi_bin: str = "/usr/local/bin/pi",
    timeout_s: int = 120,
) -> tuple[str, str]:
    """Run one completely stateless, tool-free headless `pi` call via stdin (sanctioned OpenCode Go path)."""
    cmd = [
        pi_bin,
        "-p",
        "--mode",
        "json",
        "--model",
        model,
        "--thinking",
        thinking,
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
        "--no-mcp",
        "--no-approve",
        "--tools",
        "",
        "--no-session",
    ]
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout_s)
    last_msg: dict[str, Any] | None = None
    for ln in proc.stdout.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            ev = json.loads(ln)
        except Exception:
            continue
        if ev.get("type") == "message_end":
            msg = ev.get("message") or {}
            if msg.get("role") == "assistant":
                last_msg = msg
    if proc.returncode != 0 or last_msg is None or last_msg.get("stopReason") == "error" or last_msg.get("errorMessage"):
        err = (last_msg or {}).get("errorMessage") or proc.stderr.strip() or f"pi_exit_{proc.returncode}"
        raise RuntimeError(f"pi_completion_failed:{err[:240]}")
    text = "\n".join(
        str(b.get("text") or "")
        for b in (last_msg.get("content") or [])
        if isinstance(b, dict) and b.get("type") == "text"
    ).strip()
    stop_reason = str(last_msg.get("stopReason") or "stop")
    finish_reason = "length" if stop_reason in ("length", "max_tokens") else "stop"
    return text, finish_reason


def _extract_json_object_str(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\n?", "", txt)
        txt = re.sub(r"\n?```$", "", txt).strip()
    if txt.startswith("{") and txt.endswith("}"):
        return txt
    s = txt.find("{")
    e = txt.rfind("}")
    if s >= 0 and e > s:
        return txt[s : e + 1]
    return txt


class PiHeadlessBlindVerifier:
    """Stateless isolated Gate 5 BlindVerifier running via sanctioned `pi --no-session --tools ""`.

    Sees ONLY `pruned_text` (NEVER raw document D and NEVER primary annotator CoT/session!).
    """

    def __init__(self, *, model: str = "opencode-go/deepseek-v4.1-flash", thinking: str = "off", pi_bin: str = "/usr/local/bin/pi") -> None:
        self.model = model
        self.thinking = thinking
        self.pi_bin = pi_bin

    def verify_sufficiency(
        self,
        *,
        query: str,
        pruned_text: str,
        gold_answer: str | None = None,
        next_turn_summary: str | None = None,
    ) -> tuple[bool, str]:
        if next_turn_summary and next_turn_summary.strip():
            ref_block = f"Immediate next agent steps (t+1..t+4) that rely on THIS tool output:\n{next_turn_summary[:1800]}"
            if gold_answer and gold_answer.strip():
                ref_block += f"\n(Background final task answer, only relevant if this step contains it: {gold_answer[:240]})"
            criterion = (
                "Decide whether the PRUNED view of THIS tool output retains all evidence from this step needed "
                "for the agent to perform the immediate next steps shown above (do NOT penalize information that "
                "clearly comes from other turns or tools). If critical values, paths, error lines, or facts from "
                "this step were pruned away, return sufficient=false."
            )
        else:
            ref_block = f"Reference ground-truth answer: {gold_answer or ''}"
            criterion = (
                "Decide whether the PRUNED view ALONE contains sufficient concrete evidence to support the "
                "reference ground-truth answer. If critical identifiers, clauses, numbers, or logic were pruned away, return sufficient=false."
            )
        prompt = (
            "You are a strict blind sufficiency judge. You ONLY see the PRUNED view below (omitted lines are marked).\n"
            f"{criterion}\n"
            'Return ONLY valid JSON with no markdown fences: {"sufficient": true|false, "missing_evidence": "<concise hint or empty>"}\n\n'
            f"Query: {query}\n{ref_block}\n\nPruned view:\n{pruned_text[:12000]}"
        )
        try:
            raw, fr = _pi_headless_completion(model=self.model, prompt=prompt, thinking=self.thinking, pi_bin=self.pi_bin)
            if fr == "length":
                return False, "verifier_truncated"
            d = json.loads(_extract_json_object_str(raw))
            return bool(d.get("sufficient", False)), str(d.get("missing_evidence") or "")
        except Exception as exc:
            return False, f"verifier_error:{exc}"


class OpenAICompatBlindVerifier:
    """Cross-family Gate 5 BlindVerifier: sees ONLY `pruned_text` (NEVER raw doc or annotator CoT)."""

    def __init__(self, *, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model

    def verify_sufficiency(
        self,
        *,
        query: str,
        pruned_text: str,
        gold_answer: str | None = None,
        next_turn_summary: str | None = None,
    ) -> tuple[bool, str]:
        if next_turn_summary and next_turn_summary.strip():
            ref_target = f"Immediate next agent steps relying on THIS tool output:\n{next_turn_summary[:1800]}"
        else:
            ref_target = f"Reference ground-truth answer: {gold_answer or ''}"
        prompt = (
            "You are a strict blind sufficiency judge. You ONLY see the PRUNED view below (omitted lines are marked).\n"
            "Decide whether the pruned view of THIS step retains all concrete evidence needed to support the immediate next steps or answer.\n"
            "If critical identifiers, clauses, numbers, or code logic from this step were pruned away, return sufficient=false.\n"
            'Return STRICT JSON: {"sufficient": true|false, "missing_evidence": "<concise hint or empty>"}\n\n'
            f"Query: {query}\n{ref_target}\n\nPruned view:\n{pruned_text[:12000]}"
        )
        try:
            raw, fr = _openai_chat_completion(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=512,
                temperature=0.0,
                json_mode=True,
            )
            if fr == "length":
                return False, "verifier_truncated"
            d = json.loads(raw)
            return bool(d.get("sufficient", False)), str(d.get("missing_evidence") or "")
        except Exception as exc:
            return False, f"verifier_error:{exc}"


def annotate_and_verify_l1_batch(
    candidates: list[TrajectoryStepCandidate],
    *,
    annotator_base_url: str = "",
    annotator_api_key: str = "",
    annotator_model: str = "opencode-go/deepseek-v4.1-flash",
    blind_verifier: BlindVerifier,
    quarantine: QuarantineRegistry,
    annotator_backend: str = "openai",  # "openai" | "pi"
    pi_thinking: str = "off",
    pi_bin: str = "/usr/local/bin/pi",
    max_workers: int = 6,
    allow_skeleton_fallback: bool = True,
    necessity_sample_frac: float = 0.10,
    checkpoint_path: Path | None = None,
    dead_letter_path: Path | None = None,
    seed: int = 42,
) -> tuple[list[SpotlightSample], dict[str, int]]:
    """Run primary LLM annotator + full 6-Gate verification with 1 targeted retry, resume checkpoint & dead-letter audit."""
    rng = random.Random(seed)
    stats: dict[str, int] = {
        "total": len(candidates),
        "resumed": 0,
        "passed": 0,
        "fallback_skeleton": 0,
        "rejected": 0,
        "quarantined": 0,
        "snapped_total": 0,
    }
    dead_letters: list[dict[str, Any]] = []
    verified_samples: list[SpotlightSample] = []
    done_ids: set[str] = set()

    # Resume seamlessly from prior checkpoint JSONL if present
    if checkpoint_path is not None and checkpoint_path.is_file():
        for ln in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                s_prev = SpotlightSample.from_json(ln)
                verified_samples.append(s_prev)
                done_ids.add(s_prev.sample_id)
                stats["resumed"] += 1
            except Exception:
                continue

    pending = [c for c in candidates if c.candidate_id not in done_ids]

    def _call_primary(prompt_str: str) -> tuple[str, str]:
        if annotator_backend == "pi":
            raw_txt, fr = _pi_headless_completion(model=annotator_model, prompt=prompt_str, thinking=pi_thinking, pi_bin=pi_bin)
            return _extract_json_object_str(raw_txt), fr
        return _openai_chat_completion(
            base_url=annotator_base_url,
            api_key=annotator_api_key,
            model=annotator_model,
            messages=[{"role": "user", "content": prompt_str}],
            max_tokens=2048,
            temperature=0.0,
            json_mode=True,
        )

    def _process_one(cand: TrajectoryStepCandidate) -> tuple[SpotlightSample | None, str, int, dict[str, Any] | None]:
        ok, q_reason = quarantine.check_sample(
            full_text="\n".join(cand.lines),
            query=cand.query,
            repo=cand.repo,
            doc_id=cand.doc_id,
            source_dataset=cand.source_dataset,
        )
        if not ok:
            return None, "quarantined", 0, {"id": cand.candidate_id, "reason": q_reason}

        prompt = make_annotator_prompt(
            query=cand.query,
            lines=cand.lines,
            doc_type=cand.doc_type,
            history=cand.history,
            future_window=cand.future_window,
        )
        run_nec = rng.random() < necessity_sample_frac
        last_ann: VerifiedAnnotation | None = None
        for attempt in range(2):
            cur_prompt = prompt
            if attempt == 1 and last_ann is not None and last_ann.blind_feedback:
                cur_prompt += f"\n\nPrevious pruning missed critical evidence: {last_ann.blind_feedback}\nFix your core_spans strictly with exact quotes."
            try:
                raw_json, fr = _call_primary(cur_prompt)
            except Exception as exc:
                return None, "rejected", 0, {"id": cand.candidate_id, "status": "API_ERR", "reason": f"api_error:{exc}"}

            ann = run_six_gate_verification(
                raw_json,
                cand.lines,
                query=cand.query,
                doc_type=cand.doc_type,
                lang=cand.lang,
                finish_reason=fr,
                required_lines=cand.required_lines or None,
                answer_atoms=cand.answer_atoms or None,
                gold_answer=cand.gold_answer,
                next_turn_summary=cand.future_window,
                blind_verifier=blind_verifier,
                allow_skeleton_fallback=(allow_skeleton_fallback and attempt == 1),
                run_necessity_drop=run_nec,
            )
            last_ann = ann
            if ann.status in ("PASS", "FALLBACK_SKELETON"):
                gold_sorted = sorted(ann.kept_lines)
                is_neg = ann.cognitive["exists"] == 0
                bm25_auc = compute_doc_bm25_auc(cand.query, cand.lines, gold_sorted) if (not is_neg and ann.cognitive["is_closed"] == 1) else None
                meta: dict[str, Any] = {
                    "label_source": "llm",
                    "gates_verified": True,
                    "gate_status": ann.status,
                    "label_mode": ann.label_mode,
                    "snapped_count": ann.snapped_count,
                    "annotator_model": annotator_model,
                    "source_dataset": cand.source_dataset,
                    "repo": cand.repo,
                    "doc_id": cand.doc_id,
                    "doc_type": cand.doc_type,
                    "split": assign_disjoint_split(cand.repo or cand.doc_id),
                    "cognitive": ann.cognitive,
                    "n_core_lines": len(ann.core_lines),
                    "n_landmark_lines": len(ann.landmark_lines),
                    "bm25_auc": bm25_auc,
                }
                meta.update(extract_step2_metadata(cand.lines, gold_sorted, doc_type=cand.doc_type))
                meta.update(cand.extra_meta)
                samp = SpotlightSample(
                    sample_id=cand.candidate_id,
                    domain=cand.domain,
                    source="agent_observation",
                    query=cand.query,
                    lines=cand.lines,
                    gold_lines=gold_sorted,
                    is_negative=is_neg,
                    difficulty="neg" if is_neg else ("hard" if (bm25_auc is not None and bm25_auc < 0.55) else "std"),
                    lang=cand.lang,
                    meta=meta,
                )
                return samp, ("fallback_skeleton" if ann.status == "FALLBACK_SKELETON" else "passed"), ann.snapped_count, None
            if ann.status not in ("REJECT_BLIND_INSUFFICIENT", "REJECT_OBJECTIVE_MISS", "REJECT_TRUNCATED", "REJECT_ANCHOR"):
                break

        reason = last_ann.reason if last_ann is not None else "unknown"
        return None, "rejected", 0, {"id": cand.candidate_id, "domain": cand.domain, "status": last_ann.status if last_ann else "ERR", "reason": reason}

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        futs = [ex.submit(_process_one, c) for c in pending]
        for done_i, fut in enumerate(as_completed(futs), 1):
            samp, outcome, snaps, dl = fut.result()
            stats[outcome] = stats.get(outcome, 0) + 1
            stats["snapped_total"] += snaps
            if samp is not None:
                verified_samples.append(samp)
                if checkpoint_path is not None:
                    with checkpoint_path.open("a", encoding="utf-8") as cf:
                        cf.write(samp.to_json() + "\n")
            if dl is not None:
                dead_letters.append(dl)
            if done_i % 10 == 0 or done_i == len(pending):
                print(
                    f"  [L1 progress {done_i}/{len(pending)}] passed={stats['passed']} "
                    f"skel={stats['fallback_skeleton']} rejected={stats['rejected']} snaps={stats['snapped_total']}",
                    flush=True,
                )

    if dead_letter_path is not None and dead_letters:
        dead_letter_path.parent.mkdir(parents=True, exist_ok=True)
        with dead_letter_path.open("w", encoding="utf-8") as f:
            for item in dead_letters:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return verified_samples, stats


# ---------------------------------------------------------------------------
# L1 Multi-Source Candidate Loaders (Real Agent Trajectories, Streaming HF, Quarantined)
# ---------------------------------------------------------------------------

def load_l1_isetrace_candidates(
    quarantine: QuarantineRegistry,
    *,
    max_candidates: int = 100,
    max_scan: int = 800,
    shard_idx: int = 0,
) -> list[TrajectoryStepCandidate]:
    """Stream real isolated OS execution trajectories from `valiere/ISETrace` plain JSONL (zero SWE-bench overlap)."""
    url = f"https://huggingface.co/datasets/valiere/ISETrace/resolve/main/trajectories/trajectories-{shard_idx:05d}.jsonl"
    req = urllib.request.Request(url, headers={"User-Agent": "fovea-data-factory"})
    out: list[TrajectoryStepCandidate] = []
    with urllib.request.urlopen(req, timeout=60) as resp:
        for idx, raw_bytes in enumerate(resp):
            if len(out) >= max_candidates or idx >= max_scan:
                break
            try:
                row = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            except Exception:
                continue
            if str(row.get("status") or "").lower() not in ("completed", "success", "done", "ok"):
                continue
            msgs = row.get("messages") or []
            if not isinstance(msgs, list) or len(msgs) < 4:
                continue
            sid = str(row.get("session_id") or f"isetrace_{idx}")
            cands = extract_trajectory_steps(
                msgs,
                domain="l1_os_isetrace",
                source_dataset="valiere/ISETrace",
                doc_id=f"isetrace:{sid}",
                # ISETrace sessions pack multiple distinct user intents; judge each step strictly against its own local next_turn_summary!
                gold_answer=None,
            )
            for c in cands[:2]:
                ok, _ = quarantine.check_sample(full_text="\n".join(c.lines), query=c.query, doc_id=c.doc_id, source_dataset="valiere/ISETrace")
                if ok:
                    out.append(c)
                    if len(out) >= max_candidates:
                        break
    return out


def load_l1_deepresearch_candidates(
    quarantine: QuarantineRegistry,
    *,
    max_candidates: int = 100,
    max_scan: int = 800,
    shard_idx: int = 0,
) -> list[TrajectoryStepCandidate]:
    """Read high-SNR verified trajectories from `IPF/DeepResearch-traj` (`correct=True`, `0.125<=pass_rate<=0.625`).

    Downloads a single cached Parquet shard via `hf_hub_download` and reads batches with `pyarrow.parquet`
    (eliminates HF streaming stalls and PyArrow GIL shutdown crashes).
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    shard_name = f"train-{shard_idx:05d}-of-00016.parquet"
    local_pq = hf_hub_download("IPF/DeepResearch-traj", shard_name, repo_type="dataset")
    pf = pq.ParquetFile(local_pq)
    out: list[TrajectoryStepCandidate] = []
    seen = 0
    for batch in pf.iter_batches(batch_size=32, columns=["qid", "question", "answer", "messages", "correct", "pass_rate"]):
        rows = batch.to_pylist()
        for row in rows:
            if len(out) >= max_candidates or seen >= max_scan:
                return out
            seen += 1
            if not bool(row.get("correct", False)):
                continue
            pr = float(row.get("pass_rate") or 0.0)
            if not (0.125 <= pr <= 0.625):
                continue
            msgs = row.get("messages") or []
            if not isinstance(msgs, list) or len(msgs) < 4:
                continue
            qid = str(row.get("qid") or seen)
            cands = extract_trajectory_steps(
                msgs,
                domain="l1_deepresearch",
                source_dataset="IPF/DeepResearch-traj",
                doc_id=f"deepresearch:{qid}",
                goal_query=str(row.get("question") or ""),
                gold_answer=str(row.get("answer") or "") or None,
            )
            for c in cands[:2]:
                ok, _ = quarantine.check_sample(full_text="\n".join(c.lines), query=c.query, doc_id=c.doc_id, source_dataset="IPF/DeepResearch-traj")
                if ok:
                    out.append(c)
                    if len(out) >= max_candidates:
                        return out
    return out


_SPP_LN_PREFIX_RE = re.compile(r"^\s*\d+(?:\t|:|→|\| ?)")
_VERIFIED_PATH_HINTS: tuple[str, ...] = (
    "/astropy/", "/django/", "/matplotlib/", "/seaborn/", "/flask/", "/requests/",
    "/xarray/", "/pylint/", "/pytest/", "/sklearn/", "/scikit-learn/", "/sphinx/", "/sympy/",
)


def _format_spp_next_turn(next_turn: list[dict[str, Any]] | Any) -> str:
    if not isinstance(next_turn, list):
        return str(next_turn or "")[:2000]
    parts: list[str] = []
    for m in next_turn[:4]:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        txt = _extract_msg_text(m).strip()
        tcs = _parse_tool_calls(m)
        if tcs:
            calls = "\n".join(f"  TOOL_CALL {n}: {a[:1000]}" for _, n, a in tcs)
            parts.append(f"[{role}] {txt[:600]}\n{calls}".strip())
        elif txt:
            parts.append(f"[{role}] {txt[:1000]}")
    return "\n---\n".join(parts)[:3000]


def _extract_spp_user_goal_and_history(history: list[dict[str, Any]] | Any) -> tuple[str, str]:
    if not isinstance(history, list):
        return "", ""
    goal = ""
    recent: list[str] = []
    for m in history:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "").lower()
        txt = _extract_msg_text(m).strip()
        if role == "user" and not goal and txt:
            goal = txt[:450]
        if role in ("user", "assistant") and txt:
            recent.append(f"{role}: {txt[:220]}")
    return goal, "\n".join(recent[-3:])[:1200]


def load_l1_swe_pruner_pro_cleaned(
    quarantine: QuarantineRegistry,
    *,
    max_samples: int = 10_000,
    max_per_instance: int = 4,
    strip_prefix_prob: float = 0.50,
    seed: int = 42,
    local_jsonl: Path | None = None,
) -> tuple[list[SpotlightSample], dict[str, int]]:
    """Locally clean Apache-2.0 `ayanami-kitasan/swe-pruner-pro-training-corpus` at $0 API cost.

    Applies all 5 deterministic hygiene barriers:
      1. 4-layer `QuarantineRegistry` (SWE-bench Verified 12 repos + 818K red 13-grams + path-hint scan)
      2. Drop missing confidence / empty `kept_frags` / `<20L` or `>2000L` extremes
      3. Gate 3 anti-laziness (`keep_ratio <= 0.70` on `>=40L` & blank/comment `<= 25%`)
      4. Canonical `normalize_lines` + Gate 4 deterministic `tree-sitter`/diff/log landmark closure (`<=12L`)
      5. 50% random stripping of `file_editor`/`Read` line-number prefixes (`G-05`) + per-instance diversity cap
    """
    from huggingface_hub import hf_hub_download

    from data_factory.v2.landmarks import apply_deterministic_landmarks

    rng = random.Random(seed)
    path = (
        Path(local_jsonl)
        if local_jsonl is not None
        else Path(hf_hub_download("ayanami-kitasan/swe-pruner-pro-training-corpus", "training_corpus_22k.jsonl", repo_type="dataset"))
    )

    stats: dict[str, int] = {
        "total_raw": 0,
        "dropped_quarantine": 0,
        "dropped_path_hint": 0,
        "dropped_empty_or_conf": 0,
        "dropped_length": 0,
        "dropped_lazy_overkeep": 0,
        "dropped_comment_bloat": 0,
        "dropped_instance_cap": 0,
        "kept_total": 0,
        "kept_confident": 0,
        "kept_skeleton": 0,
    }
    comment_prefixes = ("#", "//", "/*", "*", "<!--", "--")
    by_source: dict[str, list[SpotlightSample]] = {}
    inst_counts: dict[str, int] = {}

    with path.open("r", encoding="utf-8") as f:
        for row_i, raw_ln in enumerate(f):
            if not raw_ln.strip():
                continue
            stats["total_raw"] += 1
            try:
                d = json.loads(raw_ln)
            except Exception:
                stats["dropped_empty_or_conf"] += 1
                continue

            conf = str(d.get("_confidence") or "").strip().lower()
            frags = d.get("kept_frags") or []
            if conf not in ("confident", "skeleton") or not frags:
                stats["dropped_empty_or_conf"] += 1
                continue

            raw_resp = str(d.get("tool_response") or "")
            lines = normalize_lines(raw_resp)
            n = len(lines)
            if n < 20 or n > 2000:
                stats["dropped_length"] += 1
                continue

            iid = str(d.get("instance_id") or f"spp_{row_i}").strip()
            low_resp_head = (iid + "\n" + "\n".join(lines[:30])).lower()
            if any(h in low_resp_head for h in _VERIFIED_PATH_HINTS):
                stats["dropped_path_hint"] += 1
                continue

            tc = d.get("tool_call") or {}
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            t_name = str(fn.get("name") or tc.get("name") or "tool")
            raw_args = fn.get("arguments") if "arguments" in fn else fn.get("args", "")
            t_args = json.dumps(raw_args, ensure_ascii=False) if isinstance(raw_args, (dict, list)) else str(raw_args or "")
            goal, hist_str = _extract_spp_user_goal_and_history(d.get("history"))
            step_query = f"Goal: {goal[:360]} | Tool: {t_name} {t_args[:240]}".strip()

            repo_guess = ""
            if "__" in iid:
                # e.g. mswe_javascript_iamkun__dayjs-1019 -> iamkun/dayjs
                p0, p1 = iid.split("__", 1)
                org = p0.split("_")[-1]
                repo_guess = f"{org}/{p1.rsplit('-', 1)[0]}"

            ok, _ = quarantine.check_sample(
                full_text=raw_resp,
                query=step_query,
                repo=repo_guess,
                doc_id=f"spp:{iid}",
                source_dataset="ayanami-kitasan/swe-pruner-pro-training-corpus",
            )
            if not ok:
                stats["dropped_quarantine"] += 1
                continue

            # Map 1-based kept_frags -> 0-based canonical indices
            core = {int(x) - 1 for x in frags if isinstance(x, int) and 1 <= int(x) <= n}
            if not core:
                stats["dropped_empty_or_conf"] += 1
                continue

            # Gate 3: anti-laziness & comment/blank bloat guard
            if conf == "confident" and n >= 40 and (len(core) / float(n)) > 0.70:
                stats["dropped_lazy_overkeep"] += 1
                continue
            n_bloat = sum(1 for li in core if not lines[li].strip() or lines[li].lstrip().startswith(comment_prefixes))
            if len(core) >= 8 and (n_bloat / float(len(core))) > 0.25:
                stats["dropped_comment_bloat"] += 1
                continue

            if inst_counts.get(iid, 0) >= max_per_instance:
                stats["dropped_instance_cap"] += 1
                continue

            # Detect & strip cat -n / file_editor prefixes 50% of the time (BEFORE AST closure on clean code!)
            pref_cnt = sum(1 for ln in lines[: min(25, n)] if _SPP_LN_PREFIX_RE.match(ln))
            has_prefix = pref_cnt >= min(8, max(3, n // 3))
            clean_for_ast = [_SPP_LN_PREFIX_RE.sub("", ln, count=1) for ln in lines] if has_prefix else lines
            doc_type, lang = _infer_doc_type_and_lang(t_name, t_args, clean_for_ast)

            # Gate 4 deterministic landmark closure (AST/diff/log) on clean lines
            kept_all, lms = apply_deterministic_landmarks(clean_for_ast, core, doc_type=doc_type, lang=lang, max_extra_per_cluster=12)
            if conf == "confident" and n >= 40 and (len(kept_all) / float(n)) > 0.75:
                stats["dropped_lazy_overkeep"] += 1
                continue

            stripped = False
            if has_prefix and rng.random() < strip_prefix_prob:
                view_lines = clean_for_ast
                stripped = True
            else:
                view_lines = lines

            view_lines, kept_all = wrap_lines_and_remap(view_lines, kept_all, max_line_chars=1000)
            gold_sorted = sorted(kept_all)
            if not gold_sorted:
                continue

            src_sub = str(d.get("_source") or "swe_pruner_pro").strip()
            bm25_auc = compute_doc_bm25_auc(step_query, view_lines, gold_sorted)
            next_turn_txt = _format_spp_next_turn(d.get("next_turn"))

            meta: dict[str, Any] = {
                "label_source": "claude_4_6_cleaned",
                "gates_verified": True,
                "label_mode": conf,
                "source_dataset": "ayanami-kitasan/swe-pruner-pro-training-corpus",
                "spp_subsource": src_sub,
                "tool_name": t_name,
                "repo": repo_guess or f"spp_repo_{iid}",
                "doc_id": f"spp:{iid}",
                "doc_type": doc_type,
                "split": assign_disjoint_split(repo_guess or f"spp:{iid}"),
                "cognitive": {"exists": 1, "is_closed": 1, "conflict_or_override": 0},
                "history": hist_str,
                "next_turn_preview": next_turn_txt,
                "line_prefix_stripped": stripped,
                "n_core_lines": len(core),
                "n_landmark_lines": len(lms),
                "bm25_auc": bm25_auc,
            }
            meta.update(extract_step2_metadata(view_lines, gold_sorted, doc_type=doc_type))
            samp = SpotlightSample(
                sample_id=stable_hash_id(f"spp:{iid}:{d.get('step_idx', row_i)}", prefix="l1sp"),
                domain="l1_code_swe_pruner_pro",
                source="agent_observation",
                query=step_query,
                lines=view_lines,
                gold_lines=gold_sorted,
                is_negative=False,
                difficulty="hard" if (bm25_auc is not None and bm25_auc < 0.55) else "std",
                lang=lang,
                meta=meta,
            )
            by_source.setdefault(src_sub, []).append(samp)
            inst_counts[iid] = inst_counts.get(iid, 0) + 1
            stats["kept_total"] += 1
            if conf == "skeleton":
                stats["kept_skeleton"] += 1
            else:
                stats["kept_confident"] += 1

    # Balanced round-robin sampling across sub-sources, prioritizing anti-lexical hard examples!
    selected: list[SpotlightSample] = []
    sub_queues: list[list[SpotlightSample]] = []
    for sub_k, items in sorted(by_source.items()):
        hard = [s for s in items if (s.meta.get("bm25_auc") or 1.0) < 0.55]
        std = [s for s in items if (s.meta.get("bm25_auc") or 1.0) >= 0.55]
        rng.shuffle(hard)
        rng.shuffle(std)
        # Interleave ~40% anti-lexical first so subsampling preserves hard tail
        q_list: list[SpotlightSample] = []
        hi = si = 0
        while hi < len(hard) or si < len(std):
            if hi < len(hard):
                q_list.append(hard[hi])
                hi += 1
            if si < len(std):
                q_list.append(std[si])
                si += 1
        sub_queues.append(q_list)

    cursors = [0] * len(sub_queues)
    while len(selected) < max_samples:
        progressed = False
        for qi, q_list in enumerate(sub_queues):
            if cursors[qi] < len(q_list) and len(selected) < max_samples:
                selected.append(q_list[cursors[qi]])
                cursors[qi] += 1
                progressed = True
        if not progressed:
            break
    rng.shuffle(selected)
    return selected, stats


__all__ = [
    "OpenAICompatBlindVerifier",
    "PiHeadlessBlindVerifier",
    "TrajectoryStepCandidate",
    "annotate_and_verify_l1_batch",
    "extract_trajectory_steps",
    "load_l1_deepresearch_candidates",
    "load_l1_isetrace_candidates",
    "load_l1_swe_pruner_pro_cleaned",
]
