# Fovea Engineering & Experiment Playbook (v2 / 3B)

Project-level conventions, pre-training gates, and hard-won guardrails for `Fovea-Lite-1B` and `Fovea-3B`.

---

## 1. Official Zero-Overlap Benchmark Suite & Anti-Drift Rules

1. **Third-Party Blind Benchmarks Only**:
   - All promotion, ablation, and release decisions use **only** zero-overlap third-party blind benchmarks:
     1. **`KRLabsOrg/squeez` (618 rows)**: Line AUC, Abs AUROC, TokR@10/20/30/50, Span F1@0.50 & threshold curve.
     2. **`Contextbench/ContextBench` (Verified)**: Stage-2 Oracle Line AUC & R@15/20/25 (for 3B, prefer >=100 instances or full Verified split over 40 to reduce variance).
     3. **`THUDM/LongBench-v2` (n=120 stratified, 40K–310K chars, bare question)**: `FOVEA_16K` (~2.2×) and `FOVEA_AUTO` graded by one fixed downstream LLM (reuse MD5-keyed grading cache for `RAW`/unchanged contexts).
     4. **`RULER 16K` (`eval_ruler_stress.py`, 4K budget)**: `NIAH_MK3`, `NIAH_MV`, `VT_4hop`.
   - **Never** evaluate or train against legacy self-authored benchmarks (`RepoOOD`, `TaskOOD`, `heldout_31`, `v4_OOD`).
2. **Never Hand-Rewrite Benchmark Scorers**:
   - Even for quick screens, **always import canonical repo functions** (`_eval_4k_budget_hit`, `compile_by_scores`, `extract_gold_indices_and_lines`, `compute_span_metrics`, `abstain_auroc(is_negative, abstain_scores)`). Never inline ad-hoc padding (`±1` on RULER) or custom metric wrappers.
3. **Pure Neural vs. Shaper Separation**:
   - All core benchmark tables report **pure neural `line_logits` scores** with zero `omp_shaper` mixing. Any `Fovea + omp_shaper` evaluation must be reported on a separate labeled row alongside a rules-only baseline.
4. **Ignore Micro-Slice Noise**:
   - Do not tune hyperparameters on tiny subsets (`git_diff n=4`, `LB120 Struct n=5`, `Code Repo n=8`); optimize on large, stable slices (`Squeez n=618`, `ContextBench Verified`, `LB120 overall / Multi-Doc n=35 / Single-Doc n=34`).

---

## 2. Data Integrity, 15-Gate Audit & Anti-Shortcut Rules

1. **Natural Ground Truth Only**:
   - Use natural execution/structural supervision (real git hunks, compiler/test error blocks, natural QA evidence spans) with strict repo/6-gram quarantine against all 4 benchmark suites. Never use blind LLM pseudo-labeling.
2. **Mandatory 15-Gate Audit + Shortcut Probe**:
   - Before any GPU training on a new or modified dataset, run `data_factory/v2/audit_dataset.py` (all 15/15 gates must PASS) **and** inspect raw `query + gold_lines` samples from every new/modified slice.
   - Verify **single-feature & 6-scalar shortcut AUC stays near `0.50 ± 0.05`** on every new slice (e.g. `has_diff`, `has_err`, line length, relative position — watch specifically for negative-class inversion where a format marker appears more often in negatives than positives).
   - Verify **`G-14` enforces zero cross-split tears** across `repo`, `query_repo`, and normalized code/CLI queries.

---

## 3. Training Discipline, Selection, Calibration & Model Soup

1. **Mandatory `--check-manifest` Hyperparameter Drift Guard**:
   - Never hand-type full training CLIs from memory. Every follow-up run must pass `--check-manifest <prev_run/fovea_manifest.json>` (plus explicit `--allow-diff field1,field2` for intentional changes). `scripts/train_v1.py` fails immediately before touching GPU if any unlisted architectural or training hyperparameter drifts (prevents silent mismatches such as `--d-model 256 -> 512`).
2. **Threshold-Free Selection & Early-Epoch Retention**:
   - Select checkpoints strictly on threshold-free ranking metrics (`AUC`, `R@15`, `Abs AUROC`, cognitive AUCs), logging `sw` (single-window) and `mw` (multi-window) separately. Never mix uncalibrated fixed-threshold `f1` or `neg_empty` into model selection.
   - Generalization peaks typically occur around **Ep 1.0–2.0**, not final step; always retain `Ep 1` and `Ep 2` checkpoints explicitly.
3. **Cross-Window Negative-Suppression Trade-Off**:
   - Stronger multi-window negative suppression (`3-window [pos_a, pos_b, neg_c]`, `xwin_weight`, and inference `bounded_xwin_penalty`) improves `Abs AUROC` and `Multi-Document QA`, but overly aggressive `sp_w` suppresses non-keyword supporting windows below positive-window background lines (hurting single-pass `VT_4hop` and multi-file chains). Always track `Multi-Doc / Abs` **together with** `VT_4hop / Code Repo` whenever changing multi-window loss or calibration.
4. **Scale-Invariant Quantization Parity**:
   - Validate quantized exports with scale-invariant metrics (`top1_parity`, `Pearson >= 0.995`, `prob_diff < 0.05`, `rel_diff < 0.06`, `exists_prob_diff < 0.05`) on both short and 8K probes, resetting `exists_temp=1.0, exists_bias=0.0` before the raw reference forward. Never gate on raw unscaled `max_logit_diff`.
5. **Uniform Model Soup**:
   - Keep backbone + `head_config` (`d_model`, `aux_layers`, `head_layers`) strictly identical across sibling runs so uniform `0.5/0.5` merged-weight Model Soup (`0.5*W_a + 0.5*W_b` after merging LoRA into dense BF16, never averaging raw `A`/`B` factors) + fresh frozen `val_calib` calibration is always available as a zero-training promotion step.

---

## 4. `Fovea-3B` Preflight & Scaling Guardrails (`~1.5 GB` VRAM Target)

`Fovea-3B` targets the same local-first desktop envelope as `Fovea-3B-v0.2` (**~1.5 GB static VRAM, <2 GB peak on 11 GB consumer GPUs, idle offload to 0 MB**). Do **not** blindly copy `Lite-1B` settings onto 3B:

1. **Mandatory 4-Bit Quantization Health Gate (BEFORE Training)**:
   - On 3B, `bnb_int8` is ~3.0–3.5 GB VRAM and cannot offload to CPU — **too large for the ~1.5 GB target**.
   - 3B must ship in **4-bit (`NF4` / `W4A8`) + `embed_int8.safetensors` mmap CPU offload** (mandatory for large vocabularies, e.g. 151K × 2560 BF16 = ~773 MB embedding alone) + idle GPU offload to `0 MB`.
   - Before running multi-hour 3B training, run a **2-minute T1 base-model 4-bit probe**: measure static VRAM (`<= 1.6 GB`), detect activation outlier layers (`fp16_down_layers`), and verify base-model 4-bit hidden-state/logit parity (`Pearson >= 0.995`).
2. **Base-Model Architecture & `aux_layers` Verification**:
   - Check layer count, GQA ratio, RoPE base, `qk_norm` (e.g. Qwen3), and `Liger-Kernel` compatibility explicitly — do not force non-Llama architectures through `LlamaModel` blindly.
   - Choose `aux_layers` by **relative depth (~1/3 and ~2/3 of `num_hidden_layers`)**, not hardcoded `8,16`.
3. **Training VRAM Budget (No Blind Copy of 1B's 24K No-Ckpt)**:
   - 3B activations are ~1.8×–2.3× larger than 1B; omitting `--grad-ckpt` at `--pack-tokens 24576` will likely OOM an 80 GB A100. Run a 5-minute micro-benchmark first to pick the fastest safe setting (e.g. selective layer checkpointing + `--pack-tokens 16384`). Keep `--use-liger` and `--fast-lora-cast` (even higher payoff at larger `hidden_size`).
4. **3B Overfitting Control & Data Scale**:
   - Keep a **compact head (`--d-model 256`)** — never widen the head on 3B.
   - Start with lower LoRA LR (`6e-5`–`1.0e-4`, not 1B's `1.5e-4`) and evaluate/save every ~0.4–0.5 epoch.
   - Evaluate expanding clean zero-leakage training data from `10K` to `20K–30K` (prioritizing real multi-file repos and multi-document natural supervision) so 3B is not data-bottlenecked.
5. **3B Promotion Focus**:
   - `Lite-1B` already nears saturation on `Squeez 618` (`0.9482 / Abs 0.9632`). Judge 3B primarily on breaking ceilings in **`ContextBench Verified` (`>0.82 AUC / >65% R@20`)**, **`LongBench-v2 16K` (`>=85/120`, matching/beating RAW)**, and **native 16K / multi-hop chains**.

---

## 5. Independent Red-Team Reviews & Cloud/Host Ops

### Independent Subagent Red-Team Gates
Dispatch a **fresh independent subagent** (never the implementer context) before:
1. **Data / Architecture Plan** (leakage, shortcut inversion, conflicting losses, unfair eval framing).
2. **Pre-Launch Code & CLI Audit** (manifest drift, `NaN`/`inf` traps, dtype/device mismatches, resume completeness, VM reclamation safety).
3. **Release / Benchmark Audit** (every reported number traced verbatim to primary JSONs; regressions stated plainly).

### High-VRAM Lossless Speedup Playbook (Verified on `MiniCPM5-1B`, A100-SXM4-80GB)
Verified **2.01× lossless speedup** (`2083.5 ms -> 1036.1 ms/3W`, `max_gdiff = 2.14e-04`, identical `loss = 1.9293`, peak ~49–62 GB / 80 GB, `grad_accum=16`, FP32 LoRA master weights):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TOKENIZERS_PARALLELISM=false \
python -u scripts/train_v1.py \
  --use-liger \
  --fast-lora-cast \
  --micro-batch-tokens 24576 \
  --pack-tokens 24576 \
  --max-pack-wins 16 \
  --pretokenize-workers 10 \
  ... # omit --grad-ckpt on 1B with 80–96 GB VRAM; re-benchmark on 3B!
```

### Operational Pitfalls to Avoid
1. **No `--compile-backbone` on dynamic-shape training**: Varying `bsz` (`1` vs `>1`) and `train`/`eval` switches trigger 24-layer recompilation storms.
2. **Package code with `git archive`**, never hand-listed `tar` paths (avoids missing `__init__.py` / `schema.py`).
3. **Colab resilience**: Clear IPython kernel GPU memory first (`nvidia-smi --query-compute-apps=pid,used_memory` = `0 MiB` or `colab restart-kernel`), launch detached (`start_new_session=True`), and mirror checkpoints to Google Drive every 250 steps (`--save-every-steps 250 --drive-backup-dir ...`).
4. **Local host limits**: `/tmp` on WSL2 is a `7.9 GB` `tmpfs` — never stage `>500 MB` checkpoints or tarballs in `/tmp`; always use ext4 (`/root/...`). Always pass `--quota_project_id mika-backup-516508` with `gdrive`. Do not run `SWE-Pruner-0.6B` uncapped on an 11 GB desktop GPU (`need_weights=True` spikes to ~10.4 GB).
