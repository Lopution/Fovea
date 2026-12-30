# Fovea v0.5 Development Progress, Controlled Ablations & Technical Post-Mortem (WIP)

> **Status (2026-12-30):**
> - **Completed & Verified:** Phase-0 `v0.2` baseline on Squeez 618, 9 data-factory forensic fixes, 2 P0 production hang/ReDoS fixes, 6-gate pre-flight verification suite, Loop-2 (`L44`) probe, 7 controlled LoRA ablation arms (`A0` → `A3` → `A4a/A4b/A4c`), lossless BF16 training acceleration parity, and **`Fovea-3B-v0.5` Epoch 1** external BF16 evaluation (`v4_OOD`, `Utility_OOD`, `Squeez 618`).
> - **In Flight (Blackwell G4):** **`Fovea-3B-v0.5` Epoch 2** warm-started from `epoch_1_lora` (`VAL_OOD L22 AUC = 0.9555`, anchored at Step 0) with step-level evaluation & rolling checkpoints every **170 optimizer steps** (`Ep 1.00 / 1.20 / 1.40 / 1.60 / 1.80 / 2.00`), auto-chained into HF merge, NF4 packing, Squeez 618 (`--global-rerank` + expanded sweep up to `p=0.90` & `StructViterbi t=+1.6`), ContextBench, and RULER 32K–64K.
> - **Raw Verified JSON Reports:** All 10 primary JSON artifacts are committed under [`docs/reports/v05/`](reports/v05/) so every claim below can be audited directly.
> - **Public Weights:** HuggingFace remains on `Fovea-3B-v0.2` until Epoch 2 + NF4 parity + full benchmarks pass.

---

## 0. Executive Summary: From `v0.2` to `v0.5` (Epoch 1)

Originally planned as sequential `v0.3 → v0.4 → v0.5` releases, we evaluated every major architectural hypothesis (`Loop-2 L44`, `Q_probe @ K^T` attention fusion, `L12+L16+L22` multi-layer hidden fusion, multi-granularity pooling, cross-window margin loss, 4-bin token-budget risk head, 2026 real coding-agent utility trajectories, and $O(N)$ Structure-Aware Viterbi decoding) under controlled ablation gates, **cut every addition that failed to beat pure single-layer hidden states**, and unified the winning upgrades directly into **`Fovea-3B-v0.5`**.

Headline jump already measured on **`Fovea-3B-v0.5` Epoch 1 alone (BF16)**:
- **`v4_OOD (n=744)`:** L22 AUC **`0.9454`** (`+2.52pp` over 3.2K ablation winner `A3`), `R@15% = 87.9%` (`+5.7pp`), `R@25% = 92.5%`, `Abstain AUROC = 0.9420`.
- **`Utility_OOD (n=448, 2026 SWE-rebench v2.1 + SWE-smith real agent turns)`:** L22 AUC **`0.7891`** (`+8.79pp` over zero-shot `A4c` and **`+1.39pp` above `A4a` even though `v0.5` uses half the agent share!**).
- **`Squeez 618` (official held-out tool-output benchmark):**
  - L22 AUC **`0.9779`** (`v0.2 = 0.9564`; even fast exit **L16 = `0.9775`** beats `A3 L22 = 0.9747`).
  - Fixed token-budget recall: **`85.8% @ 10%`**, **`93.3% @ 20%`**, **`95.7% @ 30%`**, **`98.0% @ 50%`** (`v0.2 = 80.1% / 89.9%`).
  - Full-evidence retention: **`84.3% @ 20%`**, **`89.6% @ 30%`**, **`94.9% @ 50%`** token budget.
  - **`NegEmpty = 100.0% (51/51)`** across every threshold (`p>=0.30..0.70`) and every Viterbi setting (`Abstain AUROC = 0.9960`).
  - **Long contiguous blocks (`>=30` lines):** Recall **`78.3%–84.8%`**, F1 **`0.7641`** (`v0.2` was `34.5% / 0.3667` — **more than 2.2×**!).
  - **`Span F1 = 0.7378+`** (`Exact = 33.7%+`, `Fuzzy F1 = 0.7421+`) at `p>=0.70` — where **Recall is still `85.2%`** and F1 was still climbing steeply because the old sweep stopped at `0.70` (now expanded to `0.90` for Epoch 2).
- **Risk Calibration (`VAL_OOD n=964`, calibration-set in-sample):** `Safe Fold Rate` doubled from `31.0%` (`A3`) / `36.1%` (`A4c`) to **`63.3%` at `99.92%` conditional `R@25%`** (L16: `63.4% @ 99.97%`). *(Note: these numbers are measured in-sample on the `VAL_OOD` calibration split also used for checkpoint selection; independent frozen held-out verification is required prior to v0.5 release.)*

---

## 1. Phase-0 Diagnosis & Engineering / Data-Factory Forensics

Before scaling training, we ran a Phase-0 audit of `Fovea-3B-v0.2` on Squeez 618 and audited every line of the data factory, shaper, and training loop.

### 1.1 Why `v0.2` Trailed `Squeez-2B` on Squeez 618 (`0.615` vs `0.80` F1)
Inspecting `v0.2`'s worst failures on Squeez 618 exposed **four concrete causes**:
1. **Training distribution mismatch & aggressive gold-density cap:** `v0.2` had zero Squeez-style 27-tool CLI/DevOps outputs (`kubectl`, `docker_logs`, `terraform`, `cargo_build`, `tsc`, `eslint`, etc.), and `_passes_clean_check` previously capped gold density at `<=45%` — **silently dropping almost all legitimate long contiguous blocks** (`>=30` lines), causing `v0.2` `Long>=30L Recall` to collapse to `34.5%`.
2. **Over-aggressive BCE positive weighting (`pos_weight_cap=12.0, mult=2.0`):** Inflated line probabilities toward recall at the expense of span precision and blurred threshold separation.
3. **Line-end-only pooling (`pooling_mode="end"`):** Compressing an entire 200–800 char log/SQL/code line into only its last token lost mid-line identifiers and error tokens.
4. **No cross-window calibration during training:** `v0.2` trained on a single sampled window per long document while inference merges scores across multiple 8K windows.

### 1.2 Nine Data-Factory Bugs Caught & Fixed (`data_factory/build_dataset_{v4_hf,v5_hf,v6_utility}.py`)

| # | Defect Found in Forensic Audit | Concrete Fix | Verified Impact |
| :-: | :--- | :--- | :--- |
| 1 | `SWE-smith` stored `msg["content"]` as a Python-repr stringified list (`"[{'type': 'text', ...}]"`), causing JSON parsing to silently return 0 turns | Added `ast.literal_eval` fallback + preserved `str_replace_editor` `command + path` metadata | Real `SWE-smith` trajectory yield jumped **`0 → 1,707`** |
| 2 | Post-edit agent turns (`submit`, `str_replace`, `create`, `insert`, `git diff`, `<<SUBMISSION||`) leaked final patch solutions into observation inputs | Hard-filtered post-edit / submission turns before mining | Eliminated future-answer leakage |
| 3 | Parallel tool calls in `SWE-rebench v2.1` mismatched `tool_call` to `tool_response` by position | Switched to exact `tool_call_id` dictionary alignment | `24/24` live multi-tool call verification passed |
| 4 | Direct file reads (`cat`, `nl`, `sed`, `view`) without subsequent edits were mislabeled as hard negatives | Guarded direct-read negative mining so unseen edits never create false negatives | Prevented silent positive-to-negative corruption |
| 5 | `_load_heldout_6grams(heldout_path)` crashed in `v6` `main()` when invoked with no path arg | Added default path resolution (`data/v3/heldout_31_eval.jsonl`) | Unblocked reproducible `v6` builds |
| 6 | `_passes_clean_check` `45%` gold-density cap deleted long contiguous Squeez blocks | Raised cap to `max(90 lines, 78% density)` | Rescued **`601/602`** legitimate long blocks; `Long>=30L Recall` doubled `34.5% → 78–85%` |
| 7 | Naive Squeez sampling over-weighted short `read_file` (`2,182` rows) while starving rare CLI tools | Stratified across **all 27 CLI/DevOps tool types**; capped `squeez_read_file` to `574` | Balanced coverage across 112 domains (top domain `7.0%`) |
| 8 | Cross-window bundles (`build_cross_window_bundles`) sometimes fit inside `<8K` tokens (single window!) and used `(part 1)/(part 2)` headers (lexical shortcut) | Enforced `>=36K` chars (`>=28K` mid distractors), randomized positions, neutral headers | Verified with Nanbeige tokenizer: **`40/40 (100%) >= 2` windows**, **`12/12 (100%)`** dual-pos scattered across `>=2` distinct positive windows |
| 9 | Trivial/vague commits (`bump version`, `merge`, `lint`) polluted `v4_hf` commit supervision | Tightened `TRIVIAL_COMMIT_RE` + expanded 7 non-code & Chinese domains by `+30%` | Cleaner general OOD & Chinese (`cmrc2018_zh` `593` rows) |

### 1.3 Production & Boundary Hardening Fixed (2 P0 Hang Bombs + 4 External-Review Boundary Fixes)
1. **Minified-line window explosion ([`src/fovea/prompt.py`](../src/fovea/prompt.py)):** Fixed `window_overlap_lines=16` caused Squeez row 89 (a single 607 KB minified line) to explode into **51 × 8K sliding windows**. Capping overlap to `<=20%` of window line count cut it to **8 windows (`6.4×` speedup)**.
2. **Catastrophic ReDoS hang ([`src/fovea/omp_shaper.py`](../src/fovea/omp_shaper.py)):** `r"[a-z0-9_]+(?:[:./-][a-z0-9_]+)+"` in `extract_words` + unguarded `LINE_PREFIX_RE` hung for **`>100s`** on a 620 KB minified line. Replaced with strictly linear $O(L)$ scanning (**`>100s → 0.05s`**).
3. **Global Rerank candidate truncation & exit telemetry ([`src/fovea/nf4_engine.py`](../src/fovea/nf4_engine.py)):** Fixed position-biased `sorted(cand_set)` truncation that could drop middle/tail top anchors before L22 rerank, fixed single-window docs bypassing L22 while still reporting `exit_layer="L22"`, and preserved relative L16 ordering for non-reranked lines. Now packs top anchors in strict descending L16 score order + spatial segment quotas before adaptive neighborhood expansion, runs L22 directly on single-window docs, and records `requested_exit_layer`, actual `exit_layer`, `rerank_applied`, and `windows_scored`.
4. **Uncertain-mode budget shrinkage ([`src/fovea/server.py`](../src/fovea/server.py)):** Fixed both `uncertain` branches (`min(..., 9000)`) that could shrink caller budgets of `12K–24K` down to `9K`; now strictly guarantees `effective_budget >= requested_budget` while keeping `no_match` compression intact.
5. **Strict vs soft token-budget accounting ([`scripts/eval_squeez_618.py`](../scripts/eval_squeez_618.py)):** Fixed the first-line overflow loophole (`if kept_t and ...`) so primary `token_budget_recall` enforces **0% budget overflow**, while companion `token_budget_soft_*` fields explicitly report at-least-1 recall, overflow rate, and real token fraction.
6. **Mega-line full-scan support ([`src/fovea/prompt.py`](../src/fovea/prompt.py)):** Added `max_chunks_per_line=0` (`full_line_scan=True`) for 100% single-line coverage with zero middle blind spots, plus `unscanned_long_line_spans()` for explicit skipped-range reporting in bounded fast mode.

### 1.4 Six-Gate Hard Verification Suite ([`scripts/preflight_gate.py`](../scripts/preflight_gate.py))
Every training and release change must pass all 6 gates:
1. `static+cli`: `py_compile` across 29 Python files + `--help` smoke on 13 CLIs.
2. `stress`: 5 pathological torture inputs (620 KB minified line, null bytes, adversarial punctuation, deep nesting, empty doc) bounded in `0.05s`.
3. `parity`: 3-way numerical parity (`Train == HF max_diff = 0.00e+00 | NF4(inline Q@K + aux + AUTO) max_q_diff = 0.0086`).
4. `unit`: 9/9 unit tests covering multi-layer, inline Q@K, AUTO early-exit, Hysteresis, Structure-Aware Viterbi, and v6 trajectory miner.
5. `hygiene`: Zero forbidden local paths or third-party demo copy.
6. `dataset` / `hf-canary`: Live upstream HF dataset schema checks + strict zero-leakage quarantine against `Squeez canonical_test.jsonl`, `SWE-bench Verified` / `ContextBench` repos, and `heldout_31` 6-grams.

---

## 2. Controlled Ablation Ladder (All Primary-Source Verified)

### 2.1 Lossless Training Acceleration Parity ([`docs/reports/v05/lossless_parity_report.json`](reports/v05/lossless_parity_report.json))
Before running ablations, we benchmarked lossless speedups on Blackwell G4 (`16` variable-length windows `842–8189` tokens) against legacy `B=1`:

| Config | Micro-Batches | Time (s) | Peak VRAM (Res) | Loss Rel Diff | L22 Mean Logit Diff | Grad Cos Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy `B=1` | 16 | 9.678 | 51.49 GB | ref | ref | ref |
| `batch12k + cudnn SDPA` | 8 | 9.652 | 69.05 GB | `2.3e-5` | `0.00016` | `0.999997` |
| **`batch12k + cudnn + Liger-Kernel`** | 8 | **8.772 (1.10×)** | **60.09 GB (−9 GB)** | `7.8e-5` | `0.00085` | **`0.999992`** |

Combined with selective gradient checkpointing (`--grad-ckpt-layers 4` instead of all 22 layers), training throughput stayed at `~0.60s/sample` with exact gradient parity (`cos = 0.999992`).

### 2.2 Loop-2 (`L44` Recurrence) Probe — **VERDICT: NO-GO** ([`docs/reports/v05/loop2_probe_report.json`](reports/v05/loop2_probe_report.json))
Tested Nanbeige4.3-3B's native 2nd recurrence loop (`44` effective layers vs `22` Loop-1) via frozen representation linear probe (`n_train=400`, `n_ood=250`, 30 domains, `174.2s` on G4):

| Depth | Zero-Shot Cosine AUC | Linear Probe AUC | Probe R@15% | Probe R@25% | Key Domain Examples (Probe L22 → L44) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **L22 (Loop-1)** | **0.5384** | 0.7692 | 0.4910 | 0.6083 | `cmrc2018_zh` `0.994→0.977`, `hotpot` `0.979→0.938`, `utility_rebench` `0.714→0.699` |
| **L44 (Loop-2)** | 0.4840 | 0.7788 | 0.4971 | 0.6437 | `commit_code_loc` `0.624→0.693`, `musique` `0.845→0.884`, `utility_swesmith` `0.686→0.719` |
| **Delta** | **−0.0544** | `+0.0096` | `+0.0061` | `+0.0354` | **2× latency for `<+1pp` AUC → REJECTED** |

### 2.3 Full 7-Arm Controlled LoRA Ablation Matrix (`3,200 samples × 1 epoch`, `seed=42`, `grad_accum=16`, BF16)

All arms use `Nanbeige4.3-3B` (22L Loop-1), `LoRA r=32, alpha=64` on all 7 attention/MLP projections (`47.9M` trainable params = `1.29%`), `lr_lora=8e-5`, `lr_heads=4e-4`, `logit_reg=1e-3`, 5% warmup + cosine decay to `0.05×`, and dual-exit loss `0.45*L16 + 0.55*L22`.

| Arm & Raw JSON | Dataset & Architectural Delta | `v4_OOD` L22 / L16 AUC | `v4_OOD` R15 / Abs | `Utility_OOD` L22 *(n=448)* | `Squeez 618` L22 / L16 AUC | `TokR @10/20%` | `Span F1` *(P / R / Ex)* | `NegE` *(51)* | `Lng>=30L` R / F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0.2` baseline** ([json](reports/v05/v03_ablation_a0_a2_verified.json)) | Old `v4_hf` + line-end pooling + `pos_w_cap=12` | — | — | — | 0.9564 / — | 80.1 / 89.9 | 0.620 *(0.634/0.749)* | 86.3% | 34.5% / 0.367 |
| **`A0_v5_data_only`** ([json](reports/v05/v03_ablation_a0_a2_verified.json)) | `v5_hf` data only (`pooling=end`, `pos_w_cap=12`) | 0.9059 / — | 79.2% / 0.9131 | — | 0.9714 / — | 84.5 / 92.6 | 0.717 *(0.682/0.879)* | 94.1% | 69.4% / — |
| **`A1_calib_risk`** ([json](reports/v05/v03_ablation_a0_a2_verified.json)) | + `pos_w_cap=2.5, mult=1.0` + 4-bin budget risk | 0.9055 / — | 79.3% / 0.8999 | — | 0.9734 / — | 84.6 / 92.6 | 0.732 *(0.728/0.838)* | 94.1% | 65.0% / — |
| **`A2_multi_pool`** ([json](reports/v05/v03_ablation_a0_a2_verified.json)) | + 3-branch multi-granularity pooling (`end + mean + query-attn`) | **0.9202** / — | **82.5%** / 0.9110 | — | **0.9751** / — | 84.9 / **92.9** | 0.731 *(0.731/0.834)* | 96.1% | 66.1% / — |
| **`A3_plus_xwin`** ([json](reports/v05/ablation_A3_plus_xwin.json)) | **+ Cross-Window Margin Loss (`xwin=0.5`) — WINNER** | **0.9202 / 0.9179** | 82.2% / 0.9180 | — | 0.9747 / 0.9739 | **85.0 / 92.6** | **0.736** *(0.752/0.816/31.1%)* | **98.0%** | 63.8% / 0.678 |
| **`A4a_v6_multilayer`** ([json](reports/v05/ablation_A4a_v6_multilayer.json)) | `v6_agent_hf` (25% coarse 48L Agent) + `L12+L16+L22` + `boundary=0.20` | 0.9026 / 0.9037 | 79.6% / 0.9236 | **0.7752** | 0.9716 / 0.9714 | 83.9 / 91.9 | 0.695 *(0.691/0.822/25.9%)* | 96.1% | 66.2% / 0.693 |
| **`A4b_plus_qk_probe`** ([json](reports/v05/ablation_A4b_plus_qk_probe.json)) | `A4a` + inline $O(L)$ `Q_probe @ K^T` + 50% Branch Dropout | 0.9034 / 0.9036 | 79.3% / 0.9166 | 0.7721 | 0.9709 / 0.9703 | 83.8 / 91.6 | 0.701 *(0.701/0.826/25.9%)* | 96.1% | 67.4% / 0.697 |
| **`A4c_clean_v5_ml`** ([json](reports/v05/ablation_A4c_clean_v5_multilayer.json)) | Clean `v5_hf` + `boundary=0.0` + `L12+L16+L22` only | 0.9107 / 0.9174 | 80.2% / **0.9363** | 0.7012 *(0-shot)* | 0.9724 / 0.9728 | 84.5 / 92.8 | 0.722 *(0.729/0.814/30.7%)* | **98.0%** | 67.5% / 0.689 |

### 2.4 Zero-Leakage `heldout_31` Breakdown (`A4a` vs `A4b` vs `A4c`, L22 / L16)

| Arm | Overall L22 (L16) AUC | **`hard` (9 hidden bugs) L22 AUC / R15 / R25** | `std` (6) | `multilang` (5) | `diff` (2) | `chinese` (3) | `compact` (2) | `NEG` (2) Abstain AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A4a` (v6 25% Agent)** | **0.9717** (0.9705) | **0.9486 / 88.7% / 94.7%** | 0.9907 | 0.9792 | 1.0000 | 0.9997 | 0.9080 | 1.0000 |
| **`A4b` (+ Q@K probe)** | 0.9661 (0.9725) | 0.9474 / **90.6%** / 94.7% | 0.9902 | 0.9766 | 1.0000 | 0.9997 | 0.8333 | 1.0000 |
| **`A4c` (clean v5, no Agent)** | 0.9707 (0.9630) | 0.9208 / 78.1% / 88.7% | **0.9990** | **0.9834** | 1.0000 | **1.0000** | **0.9770** | 1.0000 |

### 2.5 Four Decisive Architectural Conclusions

1. **`Q_probe @ K^T` Attention Fusion (`A4b` vs `A4a`) — REJECTED WITH DOUBLE PROOF:**
   - 50% Branch Dropout **did cure** the catastrophic `-16pp / -39pp` OOD collapse seen earlier on frozen backbones (`0.9034` vs `0.9026`).
   - **However, on joint-LoRA L22 it yielded zero net gain** (`v4_OOD +0.08pp`, `Utility_OOD −0.31pp`, `Squeez AUC −0.07pp`, `heldout_31 −0.56pp`).
   - **Fallback caution (`a_line=None`, unpaired diagnostic):** Running `A4b` with `Q@K` disabled on the first 200 `v4_OOD` rows (`ood_rows[:200]`) scored `0.8462` L22 AUC (`R@15% = 69.0%`) vs `0.9034` on all 744 rows with `Q@K` active. *(Because `[:200]` vs `744` is unpaired, the exact drop magnitude is an unverified diagnostic rather than a paired delta; the primary reason for dropping `Q@K` is zero net lift on full `A4b` vs `A4a` combined with cross-backend simplicity.)*
2. **Multi-Layer Residual Fusion `L12+L16+L22` (`A4c` vs `A3`) — REJECTED:**
   - Holding data and loss identical (`v5_hf`, `boundary=0.0`), adding `L12+L16` auxiliary projections **inverted L16 vs L22** (`v4_OOD L16=0.9174 > L22=0.9107`; `VAL_OOD L16=0.9296 > L22=0.9247`) and trailed pure single-layer `A3` (`0.9202`) by `-0.95pp`.
3. **Why Broad 48L Agent Trajectories Hurt `v4_OOD` While Helping Hidden Bugs (`A4a` vs `A4c`):**
   - `A4a` jumped **`+2.78pp` AUC / `+10.6pp` R15** on `heldout_31 HARD` (9 subtle bugs) and **`+7.40pp`** on `Utility_OOD`, proving real 2026 coding-agent trajectories teach genuine causal utility.
   - Its regression on `v4_OOD` (`-0.81pp`) and `Squeez Precision` (`-3.8pp`) came from **class-level 48-line positive flooding** at 25% share plus `boundary_weight=0.20`.
4. **Structure-Aware Viterbi Span Decoder (`src/fovea/runtime.py`) — Operating-Point Finding:**
   - On `v0.2`'s cached Squeez 618 logits (pure CPU, 6.5s), `decode_viterbi_spans` gave **`Span F1 +3.20pp (0.6148 → 0.6468)`, `Recall +5.92pp`, `Long>=30L F1 +7.25pp (0.3667 → 0.4392)`, `NegEmpty +3.92pp (88.2% → 92.2%)`** for `0.1 ms` runtime.
   - On `v0.5 Ep 1`, however, because `v0.5`'s logits are far sharper (`AUC 0.9779`), sweeping Viterbi only around `tau = -0.3..+0.3` (`p=0.42..0.57`) over-predicted spans; we expanded the sweep to `tau = +0.8, +1.2, +1.6` for Epoch 2.

---

## 3. Flagship `Fovea-3B-v0.5` Recipe & Verified Epoch 1 Results

### 3.1 Final Dataset Recipe (`v6_flagship_clean`, [`docs/reports/v05/v6_flagship_clean_dataset_stats.json`](reports/v05/v6_flagship_clean_dataset_stats.json))
- **Train (`13,553`):** `11,953` balanced `v5_hf` + **`1,600` tight-span (`1 <= len(gold_lines) <= 32`) Level-4 hard verified-patch Agent turns** (`950` `SWE-rebench v2.1` + `650` `SWE-smith`; `11.8%` share, zero coarse 48L class flood).
- **Balance & Quarantine:** `112` domains, top domain `utility_rebench_v21 = 7.0%`, `neg_ratio = 14.27%`, `long_ge30 = 881 (6.5%)`, `val = 629`, `val_ood = 964` (passed Gate 6 zero-leakage check).
- **Top 15 domains:** `utility_rebench_v21 (950)`, `hotpot_multihop (888)`, `commit_code_loc (734)`, `musique_multihop (702)`, `utility_swesmith (650)`, `squad_v2_long (637)`, `codesearchnet (611)`, `cmrc2018_zh (593)`, `squeez_read_file (574)`, `tatqa_table (552)`, `qasper_paper (552)`, `multilang_explore (490)`, `dialogsum_hist (457)`, `commit_diff_review (423)`, `commit_multifile (335)` + all remaining 26 Squeez CLI/DevOps tool types.

### 3.2 Training Hyperparameters
- **Architecture:** Exact `A3` pure hidden-state winner (`pooling=multi`, `multi_layer=False`, `qk_probe=False`, `budget_risk=True`, `cross_window=True`, `xwin_weight=0.5`, `pos_weight_cap=2.5`, `pos_weight_mult=1.0`, `smooth_weight=0.05`, `boundary_weight=0.0`).
- **Epoch 1 (completed, `138.9m` on Blackwell G4):** `13,553` samples, `grad_accum=16` (`848` steps), `lr_lora=8e-5`, `lr_heads=4e-4`, `seed=42`, `grad_ckpt_layers=4`, `liger=True`, `sdpa_backend=cudnn`. Train loss converged `4.1091 → 2.0709`.
- **Epoch 2 (actively running on Blackwell G4):** Warm-started from `epoch_1_lora` (`--init-from-lora`), `lr_lora=4.5e-5`, `lr_heads=2.25e-4` (continuing the 2nd half of the 2-epoch cosine schedule with 42-step AdamW warmup), `seed=43`, **`--eval-every-steps 170 --save-every-steps 170 --keep-last-ckpts 6`** (evaluating `VAL + VAL_OOD` and saving atomic `latest_resume.pt` + rolling LoRA checkpoints at **Ep `1.00 / 1.20 / 1.40 / 1.60 / 1.80 / 2.00`**), anchored at Step-0 (`comp=0.93808`) so `best_dual_lora` can never regress below Epoch 1.

### 3.3 Training-Internal `VAL` & `VAL_OOD` (Strict Same Split as `A4c`; Safe Fold = Calibration In-Sample)

| Model | `VAL (629)` L16 / L22 AUC | `VAL_OOD (964)` L16 / L22 AUC | `VAL_OOD` L22 R15 / R25 | `VAL_OOD` Abs AUROC | `Safe Fold` @ `Safe R25` (L22) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0.2` Ep 1 *(easier old `v4_hf` OOD)* | 0.9612 / 0.9609 | 0.9357 / 0.9357 | 86.0% / 90.8% | 0.9411 | 51.1% @ 99.86% |
| `A4c` (3.2K, +L12, exact same split) | 0.9453 / 0.9443 | 0.9296 / 0.9247 | 81.7% / 88.2% | 0.9455 | 36.1% @ 99.81% |
| `A3` (3.2K, old v5 `n=965`) | 0.9484 / 0.9508 | 0.9319 / 0.9344 | 83.7% / 89.8% | 0.9322 | 31.0% @ 99.47% |
| **`Fovea-3B-v0.5` Ep 1 (exact same split)** | **0.9648 / 0.9674** | **0.9536 / 0.9555** | **88.2% / 92.9%** | **0.9516** | **63.3% @ 99.92%** *(L16 63.4%)* |

Notice: **`L22` cleanly beats `L16`** on both `VAL` (`0.9674 > 0.9648`) and `VAL_OOD` (`0.9555 > 0.9536`), reversing the inversion caused by `--multi-layer` in `A4c`.

### 3.4 Standalone Epoch 1 External BF16 Evaluation ([`docs/reports/v05/flagship_v05_ep1_bf16_ablation.json`](reports/v05/flagship_v05_ep1_bf16_ablation.json))

#### A. OOD & Utility Summary

| Slice | `A4c` (no Agent) | `A4a` (25% coarse Agent) | `A3` (3.2K pure hidden) | **`Fovea-3B-v0.5` Ep 1** |
| :--- | :---: | :---: | :---: | :---: |
| **`v4_OOD` (`n=744`) L22 / L16 AUC** | 0.9107 / 0.9174 | 0.9026 / 0.9037 | 0.9202 / 0.9179 | **0.9454 / 0.9449** |
| **`v4_OOD` L22 R@15% / R@25% / Abs** | 80.2% / 86.8% / 0.9363 | 79.6% / 86.1% / 0.9236 | 82.2% / — / 0.9180 | **87.9% / 92.5% / 0.9420** |
| **`Utility_OOD` (`n=448`) L22 / L16 AUC** | 0.7012 / 0.7146 | 0.7752 / 0.7689 | — | **0.7891 / 0.7820** |
| **`Utility_OOD` L22 R@15% / R@25%** | 37.2% / 49.4% | 41.3% / 54.0% | — | **42.5% / 56.1%** |

#### B. Full `Squeez 618` Operating Curve (Epoch 1 BF16 — L22 AUC `0.9779`, L16 AUC `0.9775`, Abstain AUROC `0.9960`)

- **Fixed Token-Budget Recall (`L22`):** `10%: 85.75%` | `20%: 93.27%` | `30%: 95.74%` | `50%: 97.96%`
- **Full Evidence Retention (`L22`):** `10%: 67.90%` | `20%: 84.30%` | `30%: 89.59%` | `50%: 94.89%`

| Threshold / Decoder | Precision | Recall | **Span F1** | Exact | Fuzzy F1 | EmptyAcc | NegEmpty (51) | PosFullRet | Comp | `Long>=30L` R / F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p>=0.30` | 0.5978 | 0.9341 | 0.6726 | 0.2006 | 0.6728 | 0.9741 | **1.000** | 85.2% | 0.885 | 84.8% / 0.754 |
| `p>=0.40` | 0.6416 | 0.9174 | 0.7007 | 0.2282 | 0.7036 | 0.9725 | **1.000** | 80.3% | 0.900 | 83.3% / 0.759 |
| `p>=0.50` | 0.6725 | 0.8987 | 0.7187 | 0.2832 | 0.7218 | 0.9595 | **1.000** | 77.4% | 0.911 | 82.0% / 0.763 |
| `p>=0.60` | 0.6968 | 0.8776 | 0.7297 | 0.3091 | 0.7332 | 0.9498 | **1.000** | 72.5% | 0.919 | 80.2% / 0.764 |
| **`p>=0.70` *(old cap)*** | **0.7237** | **0.8523** | **0.7378+** | **0.3366** | **0.7421** | 0.9417 | **1.000** | 66.8% | **0.926** | 78.3% / **0.764** |
| `Hyst(0.70/0.40/g2)` | 0.6473 | 0.8866 | 0.6979 | 0.2540 | 0.7018 | 0.9417 | **1.000** | 77.6% | 0.910 | 82.2% / 0.759 |
| `StructVit(t=+0.0/l=0.9)` | 0.6548 | 0.8678 | 0.6993 | 0.2880 | 0.7034 | 0.9256 | **1.000** | 75.3% | 0.914 | 81.9% / 0.759 |

#### C. External Comparison on `Squeez 618`

| Model | Paradigm & Runtime Cost | Precision | Recall | **F1** | Comp | NegEmpty | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Squeez-2B`** *(official)* | **Generative** Qwen3.5-2B *(autoregressive rewrite)* | **0.80** | **0.86** | **0.80** | 0.92 | ~0.80 | 100% Squeez-specialized; outputs hundreds of tokens |
| **`Fovea-3B-v0.5` (Ep 1)** | **Single-pass 0 output tokens** *(1.58 GB NF4)* | 0.724* | **0.852–0.878** | **0.738+*** | **0.926** | **1.000** | *Old sweep capped at `p=0.70`; Epoch 2 in progress* |
| **`Qwen 3.5 35B A3B`** *(official)* | Generative **35B** *(11× params, zero-shot)* | 0.74 | 0.75 | 0.73 | 0.92 | — | Surpassed by Fovea Ep 1 on both F1 and Recall |
| **`Kimi K2`** *(official)* | Large MoE generative *(zero-shot)* | 0.61 | 0.53 | 0.68 | 0.94 | — | Fovea Ep 1 leads `+5.8pp` F1 / `+32pp` Recall |
| **`Fovea-3B-v0.2`** *(prior)* | Single-pass 0 output tokens | 0.680 | 0.684 | 0.615 | 0.954 | 0.882 | `+12.3pp` F1 jump in v0.5 Ep 1 |
| **`BM25 (Top-10%)`** | Lexical | 0.13–0.24 | 0.22–0.45 | 0.23–0.25 | 0.90 | 0.00 | — |

*Other public non-generative extractors (from `KRLabsOrg/verbatim-rag-modern-bert-v2` card on Squeez, looser **Word-F1** metric):* `verbatim-rag-modern-bert-v2` (150M, trained on Squeez) = **`0.588`** (`P=0.506, R=0.700`); `Zilliz Semantic-Highlight` = **`0.242`**; `Provence` = **`0.180`**.

---

## 4. Open Engineering & Research Questions for Discussion

1. **Closing the Precision Gap vs Generative `Squeez-2B` (`0.724+` vs `0.80`) Without Sacrificing Recall:**
   - With `AUC = 0.9779` and `NegEmpty = 100%`, ranking and abstention are already near ceiling. The gap is operating-point sharpness on dense logs/stack traces.
   - Epoch 2 will first measure the true peak across `p = 0.75..0.90` and `StructViterbi(t = +0.8..+1.6)`. If Precision still caps around `0.75–0.77`, should `v0.6` focus on (a) lower `pos_weight_cap` (`2.5 → 1.5`) or mild Focal/ASL loss on near-boundary distractor lines, (b) learned per-document threshold calibration (dynamic `tau` conditioned on document length / risk head), or (c) structured span-boundary supervision on dense CLI logs only?
2. **Real Agent Utility Scaling (`Utility_OOD 0.7012 → 0.7891` from just 1,600 tight turns):**
   - Tight `<=32L` Level-4 verified-patch turns gave huge `Utility_OOD` lift with zero `v4_OOD` degradation (and even beat `A4a` which had 2× more coarse agent turns!).
   - What is the optimal share & mining filter (`<=24L` vs `<=32L`, adding negative turns from *unmodified* read files in verified trajectories) to push `Utility_OOD` past `0.85+` in `v0.6`?
3. **Production Default Decoding Policy for Coding Agents vs Benchmarks:**
   - In live coding agents, missing 1 critical line is far worse than keeping 5 extra context lines, whereas Squeez Span F1 weights Precision and Recall symmetrically.
   - Should `Fovea-3B-v0.5` ship with explicit presets (`strict` / high-precision `p>=0.80` for CLI pipe compression vs `agent` / high-recall `StructViterbi + Risk Gate` for coding-agent hooks)?
4. **End-to-End Agent Validation After `v0.5` NF4 Packing:**
   - Once `v0.5` completes Squeez 618, ContextBench, RULER 32K–64K, and LongBench-v2, what is the highest-signal reproducible agent benchmark (e.g., Terminal-Bench / SWE-bench Lite subset) to prove end-to-end token savings + pass rate parity?
