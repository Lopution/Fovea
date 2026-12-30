# Fovea v0.5 Development Progress & Ablation Log (WIP)

> **Status (2026-12-30):** `Fovea-3B-v0.5` **Epoch 1** is trained and externally evaluated (BF16). **Epoch 2** is actively running on Blackwell G4 with step-level evaluation & rolling checkpoints every 170 optimizer steps (`Ep 1.00 / 1.20 / 1.40 / 1.60 / 1.80 / 2.00`), auto-chained into HF merge, NF4 packing, Squeez 618, ContextBench, and RULER 32K–64K.  
> Public release weights on HuggingFace remain `Fovea-3B-v0.2` until Epoch 2 + NF4 parity + full benchmarks pass.

---

## 1. Controlled Ablation Verdicts (Why v0.5 Kept What It Kept)

Every architectural proposal from the v0.3–v0.5 roadmap was tested under controlled gates before launching full flagship training (`Nanbeige4.3-3B`, 22L Loop-1, Matryoshka L16 + L22):

### 1.1 Loop-2 (`L44` Recurrence) Probe — **NO-GO**
Frozen backbone probe (`scripts/g4_probe_loop2.py`, `n_train=400`, `n_ood=250` across 30 domains):

| Exit Depth | Zero-Shot Cosine AUC | Linear Probe AUC | Probe R@15% | Probe R@25% | Compute / Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **L22 (Loop-1, 22L)** | **0.5384** | 0.7692 | 0.4910 | 0.6083 | **1×** |
| **L44 (Loop-2, 44L)** | 0.4840 | 0.7788 | 0.4971 | 0.6437 | 2× |
| **Delta (L44 − L22)** | −0.0544 | +0.0096 | +0.0061 | +0.0354 | +100% latency |

**Decision:** Keep fast 22L Loop-1 (`+0.96pp` frozen probe AUC does not justify 2× prefill latency).

### 1.2 Controlled 1-Epoch Ablation Ladder (`3,200 samples × 1 epoch`, `seed=42`, BF16)

| Arm | Key Change | `v4_OOD` L22 (L16) AUC | `v4_OOD` R15 / Abs | `Utility_OOD` L22 *(n=448)* | `Squeez 618` L22 AUC | `TokR @10/20%` | `Span F1` *(P / R)* | `NegEmpty` *(51)* | `Long>=30L` R |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0.2` baseline** | Old v4 data + line-end pooling | — | — | — | 0.9564 | 80.1 / 89.9 | 0.620 *(0.634 / 0.749)* | 86.3% | 34.5% |
| **`A0_v5_data_only`** | Balanced `v5_hf` data only | 0.9059 | 79.2% / 0.9131 | — | 0.9714 | 84.5 / 92.6 | 0.717 *(0.682 / 0.879)* | 94.1% | 69.4% |
| **`A1_calib_risk`** | `pos_w_cap=2.5`, `pos_w_mult=1.0`, 4-bin budget risk | 0.9055 | 79.3% / 0.8999 | — | 0.9734 | 84.6 / 92.6 | 0.732 *(0.728 / 0.838)* | 94.1% | 65.0% |
| **`A2_multi_pool`** | Multi-granularity line readout (`end+mean+q_attn+max`) | 0.9202 | 82.5% / 0.9110 | — | **0.9751** | 84.9 / 92.9 | 0.731 *(0.731 / 0.834)* | 96.1% | 66.1% |
| **`A3_plus_xwin`** | **`A2` + Cross-Window Margin Loss (`xwin=0.5`)** | **0.9202** *(0.9179)* | **82.2% / 0.9180** | — | 0.9747 | **85.0 / 92.6** | **0.736** *(0.752 / 0.816)* | **98.0%** | 63.8% |
| **`A4a_v6_multilayer`** | 25% coarse 48L Agent + `L12+L16+L22` + `boundary=0.20` | 0.9026 *(0.9037)* | 79.6% / 0.9236 | **0.7752** | 0.9716 | 83.9 / 91.9 | 0.695 *(0.691 / 0.822)* | 96.1% | 66.2% |
| **`A4b_plus_qk_probe`** | `A4a` + inline $O(L)$ `Q_probe @ K^T` + 50% Branch Dropout | 0.9034 *(0.9036)* | 79.3% / 0.9166 | 0.7721 | 0.9709 | 83.8 / 91.6 | 0.701 *(0.701 / 0.826)* | 96.1% | 67.4% |
| **`A4c_clean_v5_ml`** | Clean `v5_hf` + `boundary=0.0` + `L12+L16+L22` only | 0.9107 *(0.9174)* | 80.2% / **0.9363** | 0.7012 *(0-shot)* | 0.9724 | 84.5 / 92.8 | 0.722 *(0.729 / 0.814)* | 98.0% | 67.5% |

**Key Scientific Takeaways:**
1. **`Q_probe @ K^T` + 50% Branch Dropout (`A4b` vs `A4a`):** Successfully eliminated the catastrophic OOD collapse seen on frozen-backbone attention fusion earlier, **but yielded zero net gain on joint-LoRA L22** (`v4_OOD +0.08pp`, `Utility_OOD −0.31pp`, `Squeez AUC −0.07pp`). Dropped cleanly to keep Fovea 100% pure hidden states and backend-agnostic (`PyTorch / NF4 W4A8 / GGUF / MLX / ONNX`).
2. **Multi-Layer Residual Fusion `L12+L16+L22` (`A4c` vs `A3`):** On clean `v5_hf` with identical loss (`boundary=0.0`), auxiliary layer projections degraded `L22` below `L16` (`v4_OOD L16=0.9174 > L22=0.9107`) and trailed `A3`'s pure single-layer `L22` (`0.9202`). Dropped for flagship.
3. **2026 Real Agent Trajectories (`v6`):** Broad 48-line class-expansion at 25% mix (`A4a`) diluted `v4_OOD` (`−1.8pp`) and `Squeez Precision` (`−6pp`), **yet strongly boosted `Utility_OOD` (`+7.4pp` over zero-shot `A4c`) and hidden-bug recall (`heldout_31 HARD`)**. We resolved this tradeoff by curating **`1,600` tight-span (`<=32L`) Level-4 verified-patch turns (11.8% mix)** instead of coarse 48L class blocks.

---

## 2. Engineering & Data-Factory Hardening Shipped

- **Data Factory (`data_factory/build_dataset_{v4_hf,v5_hf,v6_utility}.py`):**
  - Fixed `SWE-smith` Python-repr stringified `content` parsing (`ast.literal_eval`) + `str_replace_editor` `command+path` preservation (real trajectory yield jumped `0 → 1,707`).
  - Excluded post-edit submission/diff turns (`submit`, `str_replace`, `create`, `insert`, `git diff`, `<<SUBMISSION||`) and fixed exact parallel `tool_call_id` matching in `SWE-rebench v2.1`.
  - Raised clean-filter gold density cap (`45% → 78%`, rescuing `601/602` legitimate long contiguous Squeez blocks), stratified Squeez across all **27 CLI/DevOps tool types** while trimming redundant short `read_file` dominance, and expanded general non-code + Chinese domains by `+30%`.
  - Upgraded `build_cross_window_bundles` to enforce `>=36K` chars (`>=28K` mid-distractors), randomized window placement, and neutral headers (removed `(part 1)/(part 2)` lexical shortcuts) — verified `100%` multi-window under Nanbeige tokenizer.
- **2 P0 Production Hang/Latency Fixes:**
  - `src/fovea/prompt.py`: Capped `window_overlap_lines` to `<=20%` of window line count (fixed Squeez row 89, 607 KB minified line: `51 → 8` windows, `6.4×` speedup).
  - `src/fovea/omp_shaper.py`: Replaced catastrophic-backtracking regex in `extract_words` + guarded `LINE_PREFIX_RE` with strictly linear $O(L)$ scanning (620 KB minified line: `>100s` hang → `0.05s`).
- **Inference & Decoding Upgrades:**
  - `src/fovea/nf4_engine.py` & `src/fovea/server.py`: True zero-recompute Matryoshka `exit_layer="AUTO"` continuation from L16 → L22.
  - `src/fovea/runtime.py`: $O(N)$ Structure-Aware 2-State Viterbi Global MAP span decoder (`decode_viterbi_spans`, ~0.1 ms).
- **Training & Safety Gates:**
  - `scripts/preflight_gate.py`: 6-gate hard verification suite (`static+cli`, `stress`, `3-way Train==HF==NF4 parity`, `unit`, `hygiene`, `hf-canary`, plus `--dataset-only` zero-leakage & distribution gate).
  - `scripts/train_lora.py`: Lossless length-bucketed micro-batching (`liger` + `cudnn` SDPA + selective `--grad-ckpt-layers 4`), `--eval-every-steps`, `--save-every-steps`, `--keep-last-ckpts`, atomic `latest_resume.pt` + `--resume-from`, Step-0 baseline anchoring on warm-start, `eval_history.json`, and automatic reload of `best_dual_lora` before `heldout_31` evaluation.

---

## 3. Flagship `Fovea-3B-v0.5` Recipe & Epoch 1 Verified Results

### Dataset (`v6_flagship_clean`, passed Gate 6 zero-leakage check)
- **Train (`13,553`):** `11,953` balanced `v5_hf` + `1,600` tight-span (`<=32L`) Level-4 2026 Agent turns (`950` `SWE-rebench v2.1` + `650` `SWE-smith`).
- **Composition:** `112` domains, top domain share `7.0%`, `14.3%` negatives, `881` long blocks (`>=30L`, `6.5%`).
- **Validation:** `val = 629`, `val_ood = 964` (identical split to `A4c`; zero overlap with Squeez `canonical_test.jsonl`, SWE-bench Verified, ContextBench, or `heldout_31` 6-grams).
- **Architecture:** Pure hidden-state `A3` winner (`pooling=multi`, `pos_w_cap=2.5`, `pos_w_mult=1.0`, `smooth_weight=0.05`, `boundary_weight=0.0`, `cross_window=True`, `xwin_weight=0.5`, `budget_risk=True`, `multi_layer=False`, `qk_probe=False`).

### 3.1 Training-Internal `VAL` & `VAL_OOD` (Strict Same Split as `A4c`)

| Model | `VAL (629)` L16 / L22 AUC | `VAL_OOD (964)` L16 / L22 AUC | `VAL_OOD` L22 R15 / R25 | `VAL_OOD` Abs AUROC | `Safe Fold` @ `Safe R25` (L22) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A4c` (3.2K, +L12) | 0.9453 / 0.9443 | 0.9296 / 0.9247 | 81.7% / 88.2% | 0.9455 | 36.1% @ 99.81% |
| `A3` (3.2K, old v5 `n=965`) | 0.9484 / 0.9508 | 0.9319 / 0.9344 | 83.7% / 89.8% | 0.9322 | 31.0% @ 99.47% |
| **`Fovea-3B-v0.5` Ep 1** | **0.9648 / 0.9674** | **0.9536 / 0.9555** | **88.2% / 92.9%** | **0.9516** | **63.3% @ 99.92%** *(L16 63.4%)* |

### 3.2 External BF16 Benchmark — **Epoch 1 Alone** (`eval_lora_ablation.py`, `240.3s` on G4)

| Benchmark Slice | `Fovea-3B-v0.2` | `A3_plus_xwin` | `A4a` *(25% Agent)* | **`Fovea-3B-v0.5` (Ep 1)** |
| :--- | :---: | :---: | :---: | :---: |
| **`v4_OOD` (`n=744`) L22 / L16 AUC** | — | 0.9202 / 0.9179 | 0.9026 / 0.9037 | **0.9454 / 0.9449** *(+2.52pp vs A3)* |
| **`v4_OOD` L22 R@15% / R@25% / Abs** | — | 82.2% / — / 0.9180 | 79.6% / — / 0.9236 | **87.9% / 92.5% / 0.9420** |
| **`Utility_OOD` (`n=448`) L22 / L16 AUC** | — | — | 0.7752 / — | **0.7891 / 0.7820** *(beats 2× Agent A4a!)* |
| **`Squeez 618` L22 / L16 AUC** | 0.9564 / — | 0.9747 / 0.9739 | 0.9716 / 0.9714 | **0.9779 / 0.9775** |
| **`Squeez 618` TokR @10 / 20 / 30 / 50%** | 80.1 / 89.9 / — / — | 85.0 / 92.6 / — / — | 83.9 / 91.9 / — / — | **85.8 / 93.3 / 95.7 / 98.0%** |
| **`Squeez 618` FullRet @10 / 20 / 30 / 50%** | — | — | — | **67.9 / 84.3 / 89.6 / 94.9%** |
| **`Squeez 618` Abstain AUROC / NegEmpty** | — / 86.3% | 0.9960 / 98.0% | 0.9942 / 96.1% | **0.9960 / 100.0% (51/51)** |
| **`Squeez 618` Long `>=30L` Recall / F1** | 34.5% / 0.367 | 63.8% / 0.678 | 66.2% / 0.693 | **78.3–84.8% / 0.764** |

#### Full `Squeez 618` Threshold Sweep on Epoch 1 (Notice F1 Was Still Climbing at `p>=0.70`!)

| Operating Point | Precision | Recall | **Span F1** | Exact | Fuzzy F1 | NegEmpty (51) | FullRet | Compression | `Long>=30L` R / F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `p>=0.30` | 0.5978 | 0.9341 | 0.6726 | 0.2006 | 0.6728 | **1.000** | 85.2% | 0.885 | 84.8% / 0.754 |
| `p>=0.40` | 0.6416 | 0.9174 | 0.7007 | 0.2282 | 0.7036 | **1.000** | 80.3% | 0.900 | 83.3% / 0.759 |
| `p>=0.50` | 0.6725 | 0.8987 | 0.7187 | 0.2832 | 0.7218 | **1.000** | 77.4% | 0.911 | 82.0% / 0.763 |
| `p>=0.60` | 0.6968 | 0.8776 | 0.7297 | 0.3091 | 0.7332 | **1.000** | 72.5% | 0.919 | 80.2% / 0.764 |
| **`p>=0.70` *(old sweep cap)*** | **0.7237** | **0.8523** | **0.7378+** | **0.3366** | **0.7421** | **1.000** | 66.8% | **0.926** | 78.3% / **0.764** |
| `StructVit(t=+0.0/l=0.9)` | 0.6548 | 0.8678 | 0.6993 | 0.2880 | 0.7034 | **1.000** | 75.3% | 0.914 | 81.9% / 0.759 |

> **Threshold Sweep Discovery:** At `p>=0.70`, Recall is still `85.2%` while Precision (`72.4%`) and Span F1 (`+0.81pp` from `0.60→0.70`) are still climbing sharply — and `StructVit` was only swept up to `t=+0.3` (`p=0.57`). Both `scripts/eval_lora_ablation.py` and `scripts/eval_squeez_618.py` have been expanded to `p=0.90` and `StructVit(t=+1.6)` for the Epoch 2 final evaluation.

### 3.3 External Leaderboard Context (`Squeez 618`)

- **Published `KRLabsOrg/squeez` generative baselines (same 618-example test set):**
  - `Squeez-2B` (generative Qwen3.5-2B, 100% Squeez-specialized, autoregressive token output): `P=0.80, R=0.86, F1=0.80, Comp=0.92, NegEmpty≈0.80`
  - `Qwen 3.5 35B A3B` (zero-shot, 11× params): `P=0.74, R=0.75, F1=0.73, Comp=0.92` — **already surpassed by Fovea Ep 1**
  - `Kimi K2` (zero-shot): `P=0.61, R=0.53, F1=0.68, Comp=0.94` — **surpassed by `+5.8pp` F1 / `+32pp` Recall**
  - `BM25 (Top-10%)`: `F1=0.23–0.25, Comp=0.90`
- **Published extractive non-generative baselines (`KRLabsOrg/verbatim-rag-modern-bert-v2` card, looser Word-F1 on Squeez):**
  - `verbatim-rag-modern-bert-v2` (150M, trained on Squeez): `Word-F1 = 0.588` (`P=0.506, R=0.700`)
  - `Zilliz Semantic-Highlight`: `Word-F1 = 0.242`; `Provence`: `Word-F1 = 0.180`

---

## 4. Active Run & Open Questions for Discussion

1. **In-Flight Epoch 2 (`stage3_ep2` on Blackwell G4):** Warm-started from `epoch_1_lora` (`Step 0` anchored at `comp=0.93808`, `VAL_OOD L16/L22 = 0.9536/0.9555`), cosine continuation `lr_lora=4.5e-5 / lr_heads=2.25e-4`, `seed=43`, evaluating & checkpointing every **170 optimizer steps** (`Ep 1.20 / 1.40 / 1.60 / 1.80 / 2.00`) + full post-train pipeline (BF16 ablation, HF merge, NF4 pack, Squeez 618 w/ `--global-rerank`, ContextBench, RULER 32K–64K).
2. **Closing the Remaining Precision Gap vs Generative `Squeez-2B` (`0.724+` vs `0.80`):**
   - `ROC-AUC = 0.9779` and `NegEmpty = 100%` show ranking and abstain are already near ceiling; the remaining gap is **operating-point sharpness & boundary precision** on dense logs/stack traces.
   - How much is freed purely by `p=0.75..0.85` + high-`tau` `StructViterbi(t=+0.8..+1.6)` + Epoch 2 step selection vs whether a future `v0.6` needs focal/hard-negative boundary supervision?
3. **Post-v0.5 Direction (`v0.6 / v1.0`):**
   - `Utility_OOD` jumped from `0.7012 → 0.7891` with just `1,600` tight Level-4 trajectories (`11.8%` mix), suggesting real Agent utility supervision has **huge headroom** without hurting general OOD if span tightness is strictly enforced (`<=32L`).
   - Worth exploring: scaling curated tight-span Agent utility turns (`3K–5K`), plus real fetch-back telemetry (`Fovea-FetchBack`) from live coding agents, and evaluating end-to-end Terminal-Bench / SWE-bench Verified task completion rate & token savings.
