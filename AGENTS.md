# Fovea Engineering & Experiment Playbook

Project-level conventions, pre-training gates, and operational guardrails for `Fovea` (model-size and hardware agnostic).

---

## 1. Official Zero-Overlap Benchmarks & Evaluation Hygiene

1. **Third-Party Blind Benchmarks Only**:
   - All promotion, ablation, and release decisions rely strictly on zero-overlap third-party blind benchmarks:
     1. **`KRLabsOrg/squeez` (618 rows)**: Line AUC, Abs AUROC, TokR@10/20/30/50, Span F1@0.50 & threshold curve.
     2. **`Contextbench/ContextBench` (Verified)**: Stage-2 Oracle Line AUC & R@15/20/25 (prefer larger stable subsets or full Verified split when evaluating higher-capacity models).
     3. **`THUDM/LongBench-v2` (n=120 stratified, 40K–310K chars, bare question)**: `FOVEA_16K` (~2.2×) and `FOVEA_AUTO` graded by one fixed downstream LLM (reuse MD5-keyed grading cache for unchanged contexts).
     4. **`RULER 16K` (`eval_ruler_stress.py`, 4K budget)**: `NIAH_MK3`, `NIAH_MV`, `VT_4hop`.
   - **Never** evaluate or train against legacy self-authored benchmark sets (`RepoOOD`, `TaskOOD`, `heldout_31`, `v4_OOD`).
2. **Canonical Scorers Only (No Ad-Hoc Rewrites)**:
   - Even for quick screens, always import canonical repo functions (`_eval_4k_budget_hit`, `compile_by_scores`, `extract_gold_indices_and_lines`, `compute_span_metrics`, `abstain_auroc(is_negative, abstain_scores)`). Never inline custom padding or re-implement metric formulas.
3. **Pure Neural vs. Shaper Separation**:
   - All core benchmark tables report **pure neural `line_logits` scores** with zero `omp_shaper` mixing. Any `Fovea + omp_shaper` result must be reported on a separate labeled row alongside a rules-only baseline.
4. **Ignore Micro-Slice Noise**:
   - Do not tune hyperparameters on tiny subsets (`n <= 10`, e.g. `git_diff n=4`, `LB120 Struct n=5`, `Code Repo n=8`); judge progress on large, stable slices.

---

## 2. Data Integrity, 15-Gate Audit & Anti-Shortcut Rules

1. **Natural Ground Truth Only**:
   - Use natural execution/structural supervision (real git hunks, compiler/test error blocks, natural QA evidence spans) with strict repo/6-gram quarantine against all 4 benchmark suites. Never use blind LLM pseudo-labeling.
2. **Mandatory 15-Gate Audit + Shortcut Probe**:
   - Before any GPU training on a new or modified dataset, run `data_factory/v2/audit_dataset.py` (15/15 gates PASS) **and** visually inspect raw `query + gold_lines` samples from every new/modified slice.
   - Verify **single-feature & multi-scalar shortcut AUC stays near `0.50 ± 0.05`** on every new slice (`has_diff`, `has_err`, line length, relative position — check specifically for negative-class inversion).
   - Verify **`G-14` enforces zero cross-split tears** across `repo`, `query_repo`, and normalized code/CLI queries.

---

## 3. Training Control, Selection, Calibration & Model Soup

1. **Mandatory `--check-manifest` Hyperparameter Drift Guard**:
   - Never hand-type full training CLIs from memory. Every follow-up run must pass `--check-manifest <prev_run/fovea_manifest.json>` (plus explicit `--allow-diff field1,field2` for intentional changes). `scripts/train_v1.py` fails immediately before touching GPU if any unlisted architectural or training hyperparameter drifts.
2. **Backbone & Capacity Hygiene**:
   - Keep the task head compact (`--d-model 256` default) so training generalizes across domains and stays fast.
   - Pick `--aux-layers` by **relative depth (`~1/3` and `~2/3` of `num_hidden_layers`)**, never hardcoded layer indices from another backbone.
   - Verify backbone architecture compatibility explicitly (layer count, GQA ratio, RoPE base, `qk_norm`, `Liger-Kernel` patch compatibility) — never force incompatible model classes through `LlamaModel`.
   - As backbone capacity increases relative to dataset size, lower LoRA LR, evaluate/save more frequently, and check whether dataset size is bottlenecking generalization.
3. **Threshold-Free Selection & Early-Epoch Retention**:
   - Select checkpoints strictly on threshold-free ranking metrics (`AUC`, `R@15`, `Abs AUROC`, cognitive AUCs), logging `sw` (single-window) and `mw` (multi-window) separately. Never mix uncalibrated fixed-threshold `f1` or `neg_empty` into model selection.
   - Generalization peaks often occur before the final step; always retain intermediate epoch checkpoints (`Ep 1`, `Ep 2`).
4. **Cross-Window Negative-Suppression Trade-Off**:
   - Stronger multi-window negative suppression (`3-window [pos_a, pos_b, neg_c]`, `xwin_weight`, and inference `bounded_xwin_penalty`) improves `Abs AUROC` and `Multi-Document QA`, but overly aggressive `sp_w` suppresses non-keyword supporting windows below positive-window background lines. Always co-monitor **`Multi-Doc / Abs`** alongside **`VT_4hop / Code Repo`** when changing multi-window loss or calibration.
5. **Uniform Model Soup**:
   - Keep backbone and `head_config` (`d_model`, `aux_layers`, `head_layers`) identical across sibling runs so uniform `0.5/0.5` merged-weight Model Soup (`0.5*W_a + 0.5*W_b` after merging LoRA into dense BF16, never averaging raw `A`/`B` factors) + fresh frozen `val_calib` calibration remains available at zero training cost.

---

## 4. Open-Weights Quantization & Cross-Platform Preflight Gate

Fovea weights are open-weights and target broad cross-hardware adoption (NVIDIA Ampere/Ada/Blackwell + Turing baseline, Apple Silicon MPS/MLX, AMD ROCm, Intel XPU, CPU). The hard product constraint is **memory footprint**, never a single GPU architecture's quirks.

1. **Master + Hardware-Agnostic Distribution**:
   - Always release the **HF BF16 master** (`+ fovea_heads.safetensors + fovea_policy.safetensors`) as the single source of truth so any downstream runtime (MLX, GGUF, FP4, TensorRT, vLLM, PyTorch) can convert cleanly.
   - For quantized open-weights bundles, avoid persisting hardware-specific memory tile layouts (e.g. backend-dependent 4D tiles) as the sole artifact. Store canonical hardware-agnostic quantized tensors (`qweight + scales [+ zeros]`, plus `embed_int8.safetensors` CPU mmap when vocabulary embeddings dominate VRAM) and dispatch/repack at load time to the active backend's fastest kernel, with a pure-PyTorch fallback.
2. **Pre-Training Quantization Health Gate (2-min T1 Probe)**:
   - Before launching multi-hour training on any new backbone or target bit-width, run a bare-backbone quantization probe to measure:
     1. Actual static & peak VRAM against the target budget (plus idle CPU offload behavior if required by the deployment tier; note `bitsandbytes` `Int8Params` cannot be naively offloaded via `.to("cpu")`).
     2. Activation outlier layers (`fp16_down_layers`) and scale-invariant parity (`top1_parity`, `Pearson >= 0.995`, `prob_diff < 0.05`, `rel_diff < 0.06`, `exists_prob_diff < 0.05`, resetting `exists_temp=1.0, exists_bias=0.0` before the raw reference forward — never gate on raw unscaled `max_logit_diff`).
     3. Algorithm choice by evidence, not assumption: benchmark calibrated/smoothed 4-bit (`AWQ` offline channel scaling + `GPTQ` Hessian compensation, or data-free `HQQ`) vs RTN (`bitsandbytes` NF4/INT8); reserve short tail `torchao` QAT for cases where PTQ misses parity, and avoid online runtime transforms (such as `SpinQuant`/`QuaRot` online Hadamard `R4` before `down_proj`) unless zero-overhead offline methods fail.
   - Note on W4A8 (`torch._int_mm`): per-row INT8 matmul cannot consume per-group scales directly; unpacking group-wise 4-bit to per-row INT8 adds requantization error on outlier rows, so outlier `down_proj` layers must stay in FP16/BF16 `F.linear`.

---

## 5. Independent Red-Team Reviews, Lossless Speedup & Ops

### Independent Subagent Red-Team Gates
Dispatch a **fresh independent subagent** (never the implementer context) before:
1. **Plan & Data Recipe Review**: audit for leakage, shortcut inversion, conflicting losses, and unfair evaluation framing.
2. **Pre-Launch Pipeline Audit**: line-by-line review of CLI flags (`--check-manifest`), `NaN`/`inf` traps, dtype/device mismatches, resume completeness, and VM reclamation safety.
3. **Release & Benchmark Audit**: verify every reported number traces verbatim to primary JSONs, pure-neural vs. Shaper rows stay separated, and regressions are stated plainly.

### Lossless High-VRAM Training Throughput
- Core lossless levers (zero change to effective batch `grad_accum`, LR, or FP32 LoRA master weights): `--use-liger`, `--fast-lora-cast`, `--pretokenize-workers`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `TOKENIZERS_PARALLELISM=false`.
- **Always run a 5-minute VRAM/throughput micro-benchmark** on the target backbone + GPU before full training to choose `--grad-ckpt` (off / selective / full) and `--pack-tokens` (`16384` vs `24576` vs `32768`) — never blindly copy memory settings from a different model size.

### Operational Pitfalls to Avoid
1. **No `--compile-backbone` on dynamic-shape training**: varying `bsz` (`1` vs `>1`) and `train`/`eval` switches trigger multi-layer cascading recompilation storms.
2. **Package code with `git archive`**, never hand-listed `tar` paths (prevents missing `__init__.py` / `schema.py`).
3. **Cloud VM resilience**: clear IPython kernel GPU memory first (`nvidia-smi --query-compute-apps=pid,used_memory` = `0 MiB` or `colab restart-kernel`), launch detached (`start_new_session=True`), and mirror checkpoints to Google Drive every 250 steps (`--save-every-steps 250 --drive-backup-dir ...`).
4. **Host hygiene**: WSL2 `/tmp` is a `7.9 GB` `tmpfs` — never stage `>500 MB` checkpoints or archives in `/tmp` (use ext4 under `/root/...`). Always pass `--quota_project_id mika-backup-516508` with `gdrive`.
