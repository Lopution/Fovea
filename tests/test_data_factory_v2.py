"""Unit tests for Fovea v2 Zero-Unverified-Hallucination Data Factory & 10-Gate Red-Light Auditor."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_factory.schema import SpotlightSample
from data_factory.v2 import normalize_lines
from data_factory.v2.antihallucination import (
    gate1_parse_and_align_anchors,
    gate2_objective_anchor_check,
    gate3_anti_laziness_check,
    run_six_gate_verification,
)
from data_factory.v2.audit_dataset import audit_dataset
from data_factory.v2.builders_l0 import make_l0_sample
from data_factory.v2.builders_l1_l2 import extract_trajectory_steps
from data_factory.v2.landmarks import (
    close_code_landmarks,
    close_doc_landmarks,
    close_log_diff_landmarks,
    close_table_landmarks,
)
from data_factory.v2.quarantine import QuarantineRegistry, assign_disjoint_split


def test_normalize_lines_canonical_coordinates() -> None:
    text = "a\r\nb\rc\u2028d\u2029e\n"
    assert normalize_lines(text) == ["a", "b", "c", "d", "e", ""]


def test_quarantine_blocks_contaminated_datasets_repos_and_deep_13grams() -> None:
    q = QuarantineRegistry()
    # 1. Blocked contaminated HF datasets (including Squeez SWE-bench!)
    for bad_ds in (
        "yoonholee/terminalbench-trajectories",
        "cx-cmu/agent_trajectories",
        "Contextbench/Tracebench",
        "KRLabsOrg/tool-output-extraction-swebench",
    ):
        ok, reason = q.check_sample(full_text="clean code", source_dataset=bad_ds)
        assert not ok and "blocked_hf_dataset" in reason

    # 2. Blocked SWE-bench Verified repos (both slash AND double-underscore instance_id encoding!)
    ok, reason = q.check_sample(full_text="clean code", repo="django/django")
    assert not ok and "blocked_repo" in reason
    ok2, reason2 = q.check_sample(full_text="clean code", doc_id="astropy__astropy-12544")
    assert not ok2 and "blocked_repo_in_doc_id" in reason2

    # 3. Full-text 13-gram penetration well PAST line 40 (fixes old 40-line leak hole!)
    leaked_sentence = (
        "the secret benchmark token verification circuit rejects mismatched cryptographic signatures "
        "inside middleware handler pipeline before returning unauthorized status"
    )
    red_doc = "\n".join(
        [f"filler line {i} unrelated content alpha beta" for i in range(120)]
        + [leaked_sentence]
    )
    q.register_red_text(red_doc, doc_id="bench_01")

    cand_doc = "\n".join(
        [f"completely different top header line {i}" for i in range(150)]
        + [leaked_sentence]
    )
    ok, reason = q.check_sample(full_text=cand_doc)
    assert not ok and "13gram" in reason, f"Expected deep 13-gram leak catch, got {(ok, reason)}"

    # 4. Deterministic coarse entity split
    s1 = assign_disjoint_split("org/repo_alpha")
    s2 = assign_disjoint_split("org/repo_alpha")
    assert s1 == s2 and s1 in ("train", "val_select", "val_calib")


def test_tree_sitter_multilang_ast_landmarks_and_unused_import_exclusion() -> None:
    # Python: enclosing class + def + used import bound, unused import strictly excluded!
    py_lines = [
        "import os",
        "import hmac",
        "import unused_module_xyz",
        "",
        "class TokenAuth:",
        "    def __init__(self, key):",
        "        self.key = key",
        "",
        "    def verify(self, payload, sig):",
        "        expected = hmac.new(self.key, payload, 'sha256').hexdigest()",
        "        return expected == sig",
    ]
    kept, landmarks = close_code_landmarks(py_lines, {9, 10}, lang="python")
    assert 4 in kept, "class TokenAuth must be bound"
    assert 8 in kept, "def verify must be bound"
    assert 1 in kept, "used import hmac must be bound"
    assert 2 not in kept, "unused import must NOT be blindly bound!"
    assert 5 not in kept, "unrelated sibling method __init__ must NOT be bound!"

    # TypeScript: enclosing function + closing brace bound
    ts_lines = [
        "import { timingSafeEqual } from 'crypto';",
        "import { unrelatedHelper } from './unused';",
        "",
        "export function verifySig(a: Buffer, b: Buffer): boolean {",
        "  if (a.length !== b.length) {",
        "    return false;",
        "  }",
        "  return timingSafeEqual(a, b);",
        "}",
    ]
    kept_ts, _ = close_code_landmarks(ts_lines, {7}, lang="typescript")
    assert 3 in kept_ts and 8 in kept_ts and 0 in kept_ts
    assert 1 not in kept_ts

    # Go & Rust enclosing signatures + closing braces
    go_lines = [
        "package auth",
        "func Check(a, b string) bool {",
        "    return a == b",
        "}",
    ]
    kept_go, _ = close_code_landmarks(go_lines, {2}, lang="go")
    assert {1, 2, 3}.issubset(kept_go)

    # Java annotation decorator (@Test) MUST also bind the method signature line immediately below!
    java_lines = [
        "import com.example.ValidRule;",
        "public class RuleTest {",
        "    @Test",
        "    public void testRuleExecution() {",
        "        validate(new ValidRule());",
        "    }",
        "}",
    ]
    kept_java, _ = close_code_landmarks(java_lines, {4}, lang="java")
    assert {0, 1, 2, 3, 4, 5, 6}.issubset(kept_java), f"Java @Test + method signature must both bind: {kept_java}"

    rs_lines = [
        "fn check_token(a: &str, b: &str) -> bool {",
        "    a == b",
        "}",
    ]
    kept_rs, _ = close_code_landmarks(rs_lines, {1}, lang="rust")
    assert {0, 1, 2}.issubset(kept_rs)


def test_conditional_table_header_and_doc_heading_landmarks() -> None:
    # Two separate Markdown tables: core line is ONLY in Table 2! Table 1 header MUST remain 0!
    lines = [
        "# Annual Report",
        "## Revenue Breakdown",
        "Table 1 (in thousands USD)",
        "| Region | Q1 | Q2 |",
        "| --- | --- | --- |",
        "| EMEA | 10 | 12 |",
        "",
        "## Operating Expenses",
        "Table 2 (in millions USD)",
        "| Department | FY2025 | FY2026 |",
        "| --- | --- | --- |",
        "| R&D | 42.1 | 58.9 |",
        "| Sales | 19.0 | 21.3 |",
    ]
    kept_tbl, _ = close_table_landmarks(lines, {11})
    assert {8, 9, 10, 11}.issubset(kept_tbl), f"Table 2 unit+header must bind: {kept_tbl}"
    assert 2 not in kept_tbl and 3 not in kept_tbl, "Unrelated Table 1 header must NOT be bound!"

    kept_doc, _ = close_doc_landmarks(lines, {11})
    assert 0 in kept_doc and 7 in kept_doc, "Active ancestor heading stack (# -> ## Operating Expenses) must bind"
    assert 1 not in kept_doc, "Non-ancestor sibling heading (## Revenue Breakdown) must NOT bind!"

    # Diff & traceback frame headers
    diff_lines = [
        "diff --git a/auth.py b/auth.py",
        "--- a/auth.py",
        "+++ b/auth.py",
        "@@ -10,4 +10,4 @@ def check():",
        "-    return a == b",
        "+    return hmac.compare_digest(a, b)",
    ]
    kept_diff, _ = close_log_diff_landmarks(diff_lines, {5})
    assert {0, 3, 5}.issubset(kept_diff)


def test_six_gate_antihallucination_pipeline() -> None:
    lines = [
        "import hmac",
        "def helper_one():",
        "    return 1",
        "def verify_token(secret, token):",
        "    expected = hmac.digest(secret, b'msg', 'sha256')",
        "    return expected == token",
        "",
        "",
        "",
        "def unrelated_mid():",
        "    return 42",
        "",
        "",
        "",
        "def unrelated_tail():",
        "    return 99",
    ] + [f"# filler comment {i}" for i in range(40)]

    # 1. Gate 1 rejects truncated output (NEVER silent empty!)
    r_trunc = gate1_parse_and_align_anchors("{}", lines, finish_reason="length")
    assert r_trunc.status == "REJECT_TRUNCATED"

    # 2. Gate 1 rejects hallucinated quote
    bad_json = json.dumps({
        "label_mode": "confident",
        "cognitive": {"exists": 1, "is_closed": 1, "override_risk": 0, "has_conflict": 0},
        "core_spans": [{"start_line": 5, "end_line": 6, "start_quote": "completely hallucinated text", "end_quote": "return expected == token"}],
    })
    assert gate1_parse_and_align_anchors(bad_json, lines).status == "REJECT_ANCHOR"

    # 3. Gate 1 auto-snaps unique +-5 drift deterministically!
    drifted_json = json.dumps({
        "label_mode": "confident",
        "cognitive": {"exists": 1, "is_closed": 1, "override_risk": 0, "has_conflict": 0},
        "core_spans": [{"start_line": 7, "end_line": 8, "start_quote": "expected = hmac.digest", "end_quote": "return expected == token"}],
    })
    r_snap = gate1_parse_and_align_anchors(drifted_json, lines)
    assert r_snap.status == "PASS" and r_snap.core_lines == {4, 5} and r_snap.snapped_count == 2

    # 4. Gate 2 rejects missing objective required line / answer atom
    r_g2 = gate2_objective_anchor_check(r_snap, lines, required_lines={4, 5, 1})
    assert r_g2.status == "REJECT_OBJECTIVE_MISS"

    # 5. Gate 3 rejects lazy >70% full-doc retention
    lazy_ann = gate1_parse_and_align_anchors(
        json.dumps({
            "label_mode": "confident",
            "cognitive": {"exists": 1, "is_closed": 1, "override_risk": 0, "has_conflict": 0},
            "core_spans": [{"start_line": 1, "end_line": 44, "start_quote": "import hmac", "end_quote": "# filler comment 35"}],
        }),
        lines,
    )
    assert lazy_ann.status == "PASS"
    assert gate3_anti_laziness_check(lazy_ann, lines).status == "REJECT_LAZY_OVERKEEP"

    # 6. Gate 5 cross-family blind verifier pass & fail/fallback + necessity drop
    class _MockVerifier:
        def __init__(self, need_substr: str):
            self.need_substr = need_substr

        def verify_sufficiency(self, *, query, pruned_text, gold_answer=None, next_turn_summary=None):
            ok = self.need_substr in pruned_text
            return ok, ("" if ok else f"missing {self.need_substr}")

    good_json = json.dumps({
        "label_mode": "confident",
        "cognitive": {"exists": 1, "is_closed": 1, "override_risk": 0, "has_conflict": 0},
        "core_spans": [{"start_line": 5, "end_line": 6, "start_quote": "expected = hmac.digest", "end_quote": "return expected == token"}],
    })
    r_ok = run_six_gate_verification(
        good_json, lines, query="Find timing leak", doc_type="code", lang="python",
        required_lines={5}, blind_verifier=_MockVerifier("expected == token"),
    )
    assert r_ok.status == "PASS" and 3 in r_ok.kept_lines and 0 in r_ok.kept_lines

    # When blind verifier fails and skeleton fallback is allowed -> FALLBACK_SKELETON (deterministic AST skeleton!)
    r_fb = run_six_gate_verification(
        good_json, lines, query="Find timing leak", doc_type="code", lang="python",
        blind_verifier=_MockVerifier("impossible_missing_clause"), allow_skeleton_fallback=True,
    )
    assert r_fb.status == "FALLBACK_SKELETON" and r_fb.label_mode == "skeleton" and 3 in r_fb.kept_lines

    # Leave-one-cluster-out necessity drop: if 2 extra distant useless clusters are kept, verifier still passes without them -> REJECT_UNNECESSARY_OVERKEEP!
    overkeep_json = json.dumps({
        "label_mode": "confident",
        "cognitive": {"exists": 1, "is_closed": 1, "override_risk": 0, "has_conflict": 0},
        "core_spans": [
            {"start_line": 5, "end_line": 6, "start_quote": "expected = hmac.digest", "end_quote": "return expected == token"},
            {"start_line": 10, "end_line": 11, "start_quote": "def unrelated_mid():", "end_quote": "return 42"},
            {"start_line": 15, "end_line": 16, "start_quote": "def unrelated_tail():", "end_quote": "return 99"},
        ],
    })
    r_nec = run_six_gate_verification(
        overkeep_json, lines, query="Find timing leak", doc_type="code", lang="python",
        blind_verifier=_MockVerifier("expected == token"), run_necessity_drop=True,
    )
    assert r_nec.status == "REJECT_UNNECESSARY_OVERKEEP"


def test_l1_trajectory_extractor_parallel_calls_and_long_future_window() -> None:
    obs_code = "\n".join([f"line_{i} = {i}" for i in range(25)] + ["    return expected == provided_sig"])
    long_thought = "x" * 2200 + " crucial_future_edit_signal"
    msgs = [
        {"role": "user", "content": "Fix constant-time verification in auth.py"},
        {
            "role": "assistant",
            "content": "Let me inspect both files in parallel.",
            "tool_calls": [
                {"id": "c1", "function": {"name": "read_file", "arguments": json.dumps({"path": "other.py"})}},
                {"id": "c2", "function": {"name": "read_file", "arguments": json.dumps({"path": "auth.py"})}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "\n".join([f"other_{i}" for i in range(25)])},
        {"role": "tool", "tool_call_id": "c2", "content": obs_code},
        {
            "role": "assistant",
            "content": long_thought,
            "tool_calls": [
                {
                    "id": "c3",
                    "function": {
                        "name": "str_replace_editor",
                        "arguments": json.dumps({"path": "auth.py", "old_str": "return expected == provided_sig", "new_str": "return hmac.compare_digest(expected, provided_sig)"}),
                    },
                }
            ],
        },
    ]
    cands = extract_trajectory_steps(msgs, domain="l1_code", source_dataset="test_traj", doc_id="t1")
    # BOTH parallel tool calls c1 and c2 must be extracted (never drop c2!)
    assert len(cands) == 2
    c_auth = [c for c in cands if '"path": "auth.py"' in c.query][0]
    assert c_auth.doc_type == "code" and c_auth.lang == "python"
    assert 25 in c_auth.required_lines, "Gate 2 must programmatically extract subsequent str_replace old_str line!"
    assert "str_replace_editor" in c_auth.future_window

    # Harmony list-of-block-dicts format (IPF/DeepResearch-traj) with `recipient` tool calls!
    harmony_msgs = [
        {"role": "user", "content": [{"text": "What year was project Z founded?"}]},
        {"role": "assistant", "recipient": "browser.open", "content": [{"text": '{"url":"https://example.org/z"}'}]},
        {"role": "tool", "name": "browser.open", "content": [{"text": "\n".join([f"Paragraph {i} text" for i in range(25)] + ["Project Z was founded in 2019 in Zurich."])}]},
        {"role": "assistant", "content": [{"text": "Project Z was founded in 2019."}]},
    ]
    h_cands = extract_trajectory_steps(harmony_msgs, domain="l1_deepresearch", source_dataset="IPF/DeepResearch-traj", doc_id="h1", gold_answer="2019")
    assert len(h_cands) == 1 and len(h_cands[0].lines) == 26 and "2019" in h_cands[0].answer_atoms


def test_11gate_auditor_catches_leaks_starvation_and_synthetic_data() -> None:
    # Build clean balanced pure-natural-style test fixture covering all cognitive modes
    clean_all: list[SpotlightSample] = []
    for i in range(42):
        n_ln = 60
        lines = [f"clause {j} details for party alpha beta term {j * 3} days" for j in range(n_ln)]
        pos = (i % 5) * 10 + 3
        lines[pos] = f"The recipient shall maintain confidentiality for {30 + i} days under section {i}."
        lines[pos + 1] = "Failure to comply triggers immediate termination remedies."
        is_neg = (i % 6 == 0)
        is_uncl = (i % 7 == 0) and not is_neg
        is_cf = (i % 11 == 0) and not is_neg and not is_uncl
        q = "What obligation governs non-disclosure duration?" if (i % 2 == 0) else f"Find confidentiality {30 + i} days clause"
        s = make_l0_sample(
            sample_id=f"clean_{i}",
            domain="l0_meeting_qmsum_global" if is_uncl else "l0_contract_nli_native",
            source="meeting_transcript" if is_uncl else "legal_contract",
            query=q,
            lines=lines,
            core_lines=set() if (is_neg or is_uncl) else {pos, pos + 1},
            doc_type="dialogue" if is_uncl else "legal",
            doc_id=f"doc_{i}",
            source_dataset="stanfordnlp/contract-nli",
            cognitive={"exists": 0 if is_neg else 1, "is_closed": 0 if is_uncl else 1, "override_risk": 0, "has_conflict": 1 if is_cf else 0},
        )
        assert s is not None
        clean_all.append(s)

    rep_ok = audit_dataset(
        clean_all,
        expected_domains=["l0_contract_nli_native", "l0_meeting_qmsum_global"],
        min_per_expected_domain=4,
        pilot_mode=True,
    )
    for gk in (
        "G-01_zero_leakage",
        "G-02_no_metadata_shortcut",
        "G-03_no_template_pmi_skew",
        "G-07_expand_long_lines_parity",
        "G-08_cognitive_orthogonality",
        "G-10_zero_unverified_llm_labels",
        "G-11_nonzero_sources_and_zero_synthetic",
    ):
        assert rep_ok["gates"][gk]["pass"], f"{gk} failed on clean fixture: {rep_ok['gates'][gk]}"

    # Negative tests: auditor MUST loudly fail on every planted poison class!
    # A. G-01 poisoned with SWE-bench Verified repo
    poison_g01 = SpotlightSample(
        sample_id="p_g01", domain="code", source="file", query="q", lines=["x"] * 20, gold_lines=[2],
        meta={"repo": "django/django", "label_source": "l0_ground_truth", "gates_verified": True},
    )
    assert not audit_dataset(clean_all + [poison_g01], pilot_mode=True)["gates"]["G-01_zero_leakage"]["pass"]

    # B. G-02 poisoned with xwin-style unique source-header leak
    leaked_xwin = []
    for k in range(30):
        ls = ["filler line abc"] * 30
        ls[12] = f"=== File: secret_target_{k}.py ==="
        ls[13] = "def leaked_bug(): return 0"
        leaked_xwin.append(
            SpotlightSample(
                sample_id=f"lx_{k}", domain="xwin", source=f"secret_target_{k}.py", query="bug",
                lines=ls, gold_lines=[13], meta={"label_source": "l0_ground_truth", "gates_verified": True},
            )
        )
    rep_g02 = audit_dataset(leaked_xwin, pilot_mode=True)
    assert not rep_g02["gates"]["G-02_no_metadata_shortcut"]["pass"], f"G-02 failed to catch xwin leak: {rep_g02['gates']['G-02_no_metadata_shortcut']}"

    # C. G-03 poisoned with DEPRECATED: template banner exclusively on positive lines
    dep_samples = []
    for k in range(15):
        ls = ["normal policy line"] * 25
        ls[10] = "DEPRECATED: old timeout is 30s"
        dep_samples.append(
            SpotlightSample(
                sample_id=f"dep_{k}", domain="conflict", source="doc", query="timeout",
                lines=ls, gold_lines=[10], meta={"label_source": "l0_ground_truth", "gates_verified": True},
            )
        )
    rep_g03 = audit_dataset(dep_samples, pilot_mode=True)
    assert not rep_g03["gates"]["G-03_no_template_pmi_skew"]["pass"], f"G-03 failed to catch DEPRECATED banner: {rep_g03['gates']['G-03_no_template_pmi_skew']}"

    # D. G-10 poisoned with unverified raw LLM label
    unver = SpotlightSample(
        sample_id="p_g10", domain="l1", source="obs", query="q", lines=["x"] * 20, gold_lines=[2],
        meta={"label_source": "llm", "gates_verified": False},
    )
    assert not audit_dataset(clean_all + [unver], pilot_mode=True)["gates"]["G-10_zero_unverified_llm_labels"]["pass"]

    # E. G-11 catches starved/0-yield expected source AND synthetic label_source!
    rep_starved = audit_dataset(clean_all, expected_domains=["l0_code_patch_ast"], min_per_expected_domain=5, pilot_mode=True)
    assert not rep_starved["gates"]["G-11_nonzero_sources_and_zero_synthetic"]["pass"]
    synth_bad = SpotlightSample(
        sample_id="p_g11", domain="l0_contract_nli_native", source="doc", query="q", lines=["x"] * 20, gold_lines=[2],
        meta={"label_source": "synthetic_csv_gen", "gates_verified": True},
    )
    assert not audit_dataset(clean_all + [synth_bad], pilot_mode=True)["gates"]["G-11_nonzero_sources_and_zero_synthetic"]["pass"]


def test_2026_quarantine_contextbench66_persistence_and_gates_12_to_15(tmp_path: Path) -> None:
    """Verify ContextBench-66 exact+prefix blocking, lossless save/load R-MinHash, rensa dedup, and G-12..G-15."""
    from data_factory.v2.quarantine import canonical_entity_key, deduplicate_samples_rensa

    q = QuarantineRegistry()
    # ContextBench-66 exact + 5 truncated prefixes + Verified path without leading slash
    assert not q.check_sample(full_text="ok", repo="tokio-rs/tokio")[0]
    assert not q.check_sample(full_text="ok", repo="fasterxml/jackson-databind")[0]
    assert not q.check_sample(full_text="ok", repo="zeromicro/go-zero")[0]
    assert not q.check_sample(full_text="ok", repo="grpc/grpc-go")[0]
    assert not q.check_sample(full_text="File sphinx/builders/html.py line 10", domain="code")[0]
    assert not q.check_sample(full_text="ok", source_dataset="few-sh/terminal-wrench-trajectories")[0]
    assert q.check_sample(full_text="def clean_fn(x): return x + 1", repo="someorg/clean-repo", domain="code")[0]

    # Lossless save -> load preserves both exact 13-grams AND R-MinHash digest matrix
    doc_red = " ".join(f"tok{i}" for i in range(60))
    q.register_red_text(doc_red, doc_id="red_01")
    q_file = tmp_path / "quarantine.json"
    q.save(q_file)
    q2 = QuarantineRegistry.load(q_file)
    assert not q2.check_sample(full_text=doc_red)[0]
    # Slightly mutated doc (every 10th token changed -> breaks 13-grams, caught by persisted R-MinHash!)
    mut_toks = [f"tok{i}" if (i % 10 != 0) else f"alt{i}" for i in range(60)]
    ok_mut, reason_mut = q2.check_sample(full_text=" ".join(mut_toks), max_jaccard=0.12)
    assert not ok_mut and "rminhash" in reason_mut, f"Expected persisted R-MinHash catch, got {(ok_mut, reason_mut)}"

    # rensa fast QA-pair deduplication (drops identical doc+query, preserves distinct query on same doc)
    dup_a = SpotlightSample(sample_id="d1", domain="code", source="a.py", query="find auth token parser", lines=[f"word_{i} alpha beta gamma delta" for i in range(30)], gold_lines=[2])
    dup_a2 = SpotlightSample(sample_id="d1b", domain="code", source="a.py", query="find auth token parser", lines=[f"word_{i} alpha beta gamma delta" for i in range(30)], gold_lines=[2])
    dup_b = SpotlightSample(sample_id="d2", domain="code", source="a.py", query="check database retry timeout", lines=[f"word_{i} alpha beta gamma delta" for i in range(30)], gold_lines=[2])
    uniq_c = SpotlightSample(sample_id="d3", domain="code", source="b.py", query="locate yaml loader bug", lines=[f"other_{i} zeta eta theta iota" for i in range(30)], gold_lines=[2])
    kept, n_drop = deduplicate_samples_rensa([dup_a, dup_a2, dup_b, uniq_c], jaccard_threshold=0.70)
    assert len(kept) == 3 and n_drop == 1

    # G-14 catches `:stepN` trajectory tear across train & val_select!
    assert canonical_entity_key(doc_id="sess_99:step12", source_dataset="iset") == canonical_entity_key(doc_id="sess_99:step3", source_dataset="iset")
    tr_s = [SpotlightSample(sample_id="s1", domain="code", source="a.py", query="q", lines=["x"] * 20, gold_lines=[2], meta={"doc_id": "sess_99:step1", "source_dataset": "s"})]
    vs_s = [SpotlightSample(sample_id="s2", domain="code", source="a.py", query="q", lines=["x"] * 20, gold_lines=[2], meta={"doc_id": "sess_99:step7", "source_dataset": "s"})]
    rep_14 = audit_dataset(tr_s, val_select=vs_s, pilot_mode=True)
    assert not rep_14["gates"]["G-14_cross_split_entity_disjoint"]["pass"]

    # G-15 catches post-edit steps, boilerplate-only positives, and Line-0 gold bias!
    pe_s = [SpotlightSample(sample_id="pe1", domain="code", source="a.py", query="q", lines=["[File: a.py]"] + ["x"] * 19, gold_lines=[0], meta={"is_post_edit": True})]
    rep_15 = audit_dataset(pe_s, pilot_mode=True)
    assert not rep_15["gates"]["G-15_zero_postedit_boilerplate_line0"]["pass"]
    assert rep_15["gates"]["G-15_zero_postedit_boilerplate_line0"]["n_post_edit"] == 1
    assert rep_15["gates"]["G-15_zero_postedit_boilerplate_line0"]["n_boilerplate_only"] == 1


def test_v22_cli_family_and_contiguous_git_diff_labeling() -> None:
    """Verify v2.2 CLI family widening (git flags, compilers, show rev:file exclusion) & contiguous git diff/log labeling."""
    from data_factory.v2.builders_v21 import _classify_cli_family, _label_git_output

    # 1. Widened CLI family classification
    assert _classify_cli_family("bash", "git -C /testbed --no-pager show abc1234", "") == "git"
    assert _classify_cli_family("bash", "cd /repo && git -c core.pager=cat diff HEAD~1", "") == "git"
    assert _classify_cli_family("bash", "git -C /testbed show HEAD:src/foo.py", "") is None
    assert _classify_cli_family("bash", "git -C /testbed grep foo src/", "") == "grep_rg"
    assert _classify_cli_family("bash", "g++ -std=c++17 main.cpp -o app", "") == "bash_test"
    assert _classify_cli_family("bash", "npx tsc --noEmit", "") == "bash_test"
    assert _classify_cli_family("bash", "uv run python3 scripts/check.py", "") == "bash_test"
    assert _classify_cli_family("bash", 'python3 -c "print(open(\'a.py\').read())"', "") is None
    assert _classify_cli_family("bash", "cat src/foo.py", "Traceback (most recent call last):\nValueError: x") is None

    # 2. Case A multi-file git show: entire matched file section contiguous (0 holes!), commit+subject bound, NO Author/Date!
    diff_lines = [
        "commit 1234567890abcdef1234567890abcdef12345678",
        "Author: Alice <alice@example.com>",
        "Date:   Mon Jan 1 12:00:00 2025 +0000",
        "",
        "    Fix auth token parsing",
        "",
        " src/auth.py  | 4 ++--",
        " src/other.py | 20 ++++++++++++++++++++",
        " 2 files changed, 22 insertions(+), 2 deletions(-)",
        "",
        "diff --git a/src/auth.py b/src/auth.py",
        "index 1111111..2222222 100644",
        "--- a/src/auth.py",
        "+++ b/src/auth.py",
        "@@ -10,4 +10,4 @@ def verify_token(tok):",
        "     if not tok:",
        "-        return None",
        "+        return False",
        "     return True",
        "diff --git a/src/other.py b/src/other.py",
        "index 3333333..4444444 100644",
        "--- a/src/other.py",
        "+++ b/src/other.py",
        "@@ -1,3 +1,20 @@",
    ] + [f"+line_{i} = {i}" for i in range(25)]

    core, info = _label_git_output(
        diff_lines,
        cmd_str="git show 1234567",
        edited_files={"src/auth.py": {11}},
        removed_texts={"src/auth.py": ["return None"]},
        ef_rel_list=["src/auth.py"],
        edited_code_basenames={"auth.py"},
        long_patch_syms=["verify_token"],
    )
    assert info["is_git_diff"] and not info["skip_pos"] and info["git_diff_mode"] == "multi_whole"
    # Commit line (0), subject (4), stat line (6), and ENTIRE src/auth.py section (10..18) must be contiguous!
    assert {0, 4, 6} <= core
    assert set(range(10, 19)) <= core
    # Author (1) and Date (2) MUST NEVER be gold; unrelated src/other.py MUST NOT be gold!
    assert 1 not in core and 2 not in core
    assert not any(g >= 19 for g in core)

    # 3. Case A single-file diff: hunk granularity ONLY (binds diff --git + ---/+++ + full matched hunk, 0 holes!)
    single_diff = [
        "diff --git a/src/auth.py b/src/auth.py",
        "index 1111111..2222222 100644",
        "--- a/src/auth.py",
        "+++ b/src/auth.py",
        "@@ -10,4 +10,4 @@ def verify_token(tok):",
        "     ctx_a()",
        "-    old_verify_call()",
        "+    new_verify_call()",
        "     ctx_b()",
        "@@ -200,4 +200,4 @@ def unrelated_helper():",
    ] + [f"     unrelated_{i}()" for i in range(25)]
    core_s, info_s = _label_git_output(
        single_diff,
        cmd_str="git diff",
        edited_files={"src/auth.py": {11}},
        removed_texts={"src/auth.py": ["old_verify_call()"]},
        ef_rel_list=["src/auth.py"],
        edited_code_basenames={"auth.py"},
        long_patch_syms=["verify_token"],
    )
    assert info_s["is_git_diff"] and not info_s["skip_pos"] and info_s["git_diff_mode"] == "hunk"
    assert {0, 2, 3, 4, 5, 6, 7, 8} == core_s

    # 4. Case B git log without diff --git: binds commit + subject + hit lines, NEVER Author:/Date:
    log_lines = [
        "commit aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "Author: Bob <bob@example.com>",
        "Date:   Tue Jan 2 10:00:00 2025 +0000",
        "",
        "    Refactor auth middleware",
        "",
        "    Touches src/auth.py verify_token",
        "",
        "commit bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "Author: Eve <eve@example.com>",
        "Date:   Wed Jan 3 10:00:00 2025 +0000",
        "",
        "    Update README",
        "",
    ] + [f"    filler log line {i}" for i in range(20)]
    core_b, info_b = _label_git_output(
        log_lines,
        cmd_str="git log -n 5",
        edited_files={"src/auth.py": {11}},
        removed_texts={"src/auth.py": []},
        ef_rel_list=["src/auth.py"],
        edited_code_basenames={"auth.py"},
        long_patch_syms=["verify_token"],
    )
    assert not info_b["is_git_diff"] and {0, 4, 6} == core_b
    assert 1 not in core_b and 2 not in core_b

    # 5. Exclude non-code changelog/manifest sections when real code files exist in reference patch + strip harness footers
    from data_factory.v2.builders_v21 import _strip_cli_trailing_footers

    cfg_diff = [
        "diff --git a/CHANGELOG.md b/CHANGELOG.md",
        "--- a/CHANGELOG.md",
        "+++ b/CHANGELOG.md",
        "@@ -1,2 +1,4 @@",
        "+## 1.2.3",
        "diff --git a/pyproject.toml b/pyproject.toml",
        "--- a/pyproject.toml",
        "+++ b/pyproject.toml",
        "@@ -1,2 +1,2 @@",
        '-version = "1.2.2"',
        '+version = "1.2.3"',
    ] + [f" filler {i}" for i in range(20)]
    core_cfg, info_cfg = _label_git_output(
        cfg_diff,
        cmd_str="git show 1234567",
        edited_files={"src/auth.py": {11}, "CHANGELOG.md": {1}, "pyproject.toml": {2}},
        removed_texts={},
        ef_rel_list=["src/auth.py", "CHANGELOG.md", "pyproject.toml"],
        edited_code_basenames={"auth.py"},
        long_patch_syms=["verify_token"],
    )
    assert info_cfg["skip_pos"] and not core_cfg
    stripped = _strip_cli_trailing_footers([
        "abc1234 real commit line",
        "[Current working directory: /workspace/repo]",
        "[Python interpreter: /opt/venv/bin/python]",
        "[Command finished with exit code 0]",
    ])
    assert stripped == ["abc1234 real commit line"]

    # 6. P1-1: log_oneline word-boundary matching, boilerplate commit skip, and repo-slug exclusion
    oneline_logs = [
        "1111111 Merge pull request #99 fixing verify_token",
        "2222222 chore(deps): bump verify_token_pkg from 1.0 to 2.0",
        "3333333 Release v2.1.0 with acmewidget updates",
        "4444444 feat: acmewidget CLI help banner",
        "5555555 fix: super_verify_token_extra should not substring-match",
        "6666666 fix: handle expired verify_token cleanly",
    ] + [f"{7000000 + i} unrelated commit {i}" for i in range(15)]
    core_ol, info_ol = _label_git_output(
        oneline_logs,
        cmd_str="git log --oneline -n 20",
        edited_files={"src/auth.py": {11}},
        removed_texts={},
        ef_rel_list=["src/auth.py"],
        edited_code_basenames={"auth.py"},
        long_patch_syms=["verify_token", "acmewidget"],
        repo="org/acmewidget",
    )
    assert info_ol["git_diff_mode"] == "log_oneline"
    assert core_ol == {5}, f"Expected ONLY exact word-boundary non-boilerplate line 5, got {core_ol}"

    # Truncated unified diff (missing `diff --git` header) MUST be skipped from Case B (no sparse `+` holes!)
    trunc_diff = [
        "@@ -10,4 +10,12 @@ def verify_token():",
        "+    x = verify_token(1)",
        "+    y = verify_token(2)",
        "+    z = 3",
        "+    w = 4",
        "+    q = 5",
        "-    old = 0",
    ] + [f"+    pad_{i} = {i}" for i in range(12)]
    core_tr, info_tr = _label_git_output(
        trunc_diff,
        cmd_str="git show abc1234 | tail -n 20",
        edited_files={"src/auth.py": {11}},
        removed_texts={},
        ef_rel_list=["src/auth.py"],
        edited_code_basenames={"auth.py"},
        long_patch_syms=["verify_token"],
        repo="org/acmewidget",
    )
    assert info_tr["skip_pos"] and not core_tr

    # 7. P0-3: Strengthened G-14 catches BOTH `query_repo` cross-split tears AND `code_swe`/`cli_bash` exact query tears!
    from data_factory.v2.audit_dataset import audit_dataset as _audit_ds

    tr_qrepo = [
        SpotlightSample(
            sample_id="qr1",
            domain="cli_bash",
            source="bash_output",
            query="Fix rare cache invalidation issue in widget_store",
            lines=[f"alpha line {i}" for i in range(20)],
            gold_lines=[],
            meta={"repo": "org/repo_a", "query_repo": "org/repo_b", "source_dataset": "nvidia/Open-SWE-Traces"},
        )
    ]
    vs_qrepo = [
        SpotlightSample(
            sample_id="qr2",
            domain="code_swe",
            source="code_file",
            query="Completely different issue on another subsystem",
            lines=[f"beta line {i}" for i in range(20)],
            gold_lines=[2],
            meta={"repo": "org/repo_b", "source_dataset": "nvidia/Open-SWE-Traces"},
        )
    ]
    rep_qr = _audit_ds(tr_qrepo, val_select=vs_qrepo, pilot_mode=True)
    assert not rep_qr["gates"]["G-14_cross_split_entity_disjoint"]["pass"]
    assert rep_qr["gates"]["G-14_cross_split_entity_disjoint"]["n_entity_tears"] >= 1

    vs_exact_q = [
        SpotlightSample(
            sample_id="qr3",
            domain="code_swe",
            source="code_file",
            query="Fix rare cache invalidation issue in widget_store",
            lines=[f"gamma line {i}" for i in range(20)],
            gold_lines=[2],
            meta={"repo": "org/repo_c", "source_dataset": "nvidia/Open-SWE-Traces"},
        )
    ]
    rep_eq = _audit_ds(tr_qrepo, val_select=vs_exact_q, pilot_mode=True)
    assert not rep_eq["gates"]["G-14_cross_split_entity_disjoint"]["pass"]
    assert rep_eq["gates"]["G-14_cross_split_entity_disjoint"]["n_code_cli_query_tears"] == 1


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)} DATA FACTORY V2 TESTS PASSED")
