# Fovea Engineering & Experiment Playbook

Project-level conventions for training, ablation, data curation, and evaluation in `Fovea`.

## 1. 4-Tier Fast-Validation Funnel

Do **not** default to 50-minute 3,200-sample / 8K runs for every hypothesis. Screen ideas through the cheapest tier that can falsify them:

| Tier | Budget | Best For | Protocol |
| :--- | :---: | :--- | :--- |
| **T1: Zero-Train / Frozen-Feature Probe** | **1–3 min** | Decoders (`RelPeak`, `CalibratedTau`, `Hysteresis`, `Viterbi`), `ΔU` thresholds, context extrapolation (e.g. 16K), multi-hop inference strategies, new head architectures or side-heads (`L8` retriever) | Reuse converged weights or cache backbone hidden states to disk once; sweep heads/decoders without touching the backbone. |
| **T2: Warm-Start Delta Probe** | **6–8 min** | New data slices, mixture ratios, label cleaning (e.g. counterfactual `L3` pruning), loss-weight tweaks | Start from a converged LoRA anchor (`--init-from-lora`), continue for **50 steps (800 samples)** at low LR (`2.5e-5 / 1.2e-4`), and compare `control +50 steps` vs `treatment +50 steps` head-to-head on identical seed. |
| **T3: Fast From-Scratch Screen (`FAST_BASE`)** | **8–12 min** | Backbone/attention topology changes (e.g. `bidir_from_layer`, pooling, layer count) that require from-scratch LoRA | Maintain one fixed `FAST_BASE` anchor at **`1,600` samples, `--max-tokens 4096`, no `--grad-ckpt`** (~4.5 s/step on 96 GB GPU -> ~7.5 min train + ~2 min eval on `Squeez 618 + RepoOOD + heldout_31`, skipping duplicate `val_ood`). Only clear winners over `FAST_BASE` advance. |
| **T4: Full-Length 8K Promotion Gate** | **~50 min** | Only the final 1–2 winning candidates before committing to full-dataset training | Standard **`3,200` samples, `--max-tokens 8192`, `seed=42`**, single-variable isolation against the existing 3,200-sample matrix to confirm zero long-window (4K–8K) regression. |

**Promotion Rule**: Never bundle an unvalidated data change with an unvalidated architecture change in the same promotion run; isolate one major axis at a time.

## 2. Mandatory Pre-Training & Evaluation Gates

1. **Pure Neural vs. Shaper Separation**:
   - All core benchmark tables (`VAL_OOD`, `v4_OOD`, `RepoOOD`, `TaskOOD`, `heldout_31`, `Squeez 618` `AUC / TokR@K / Single / RelPeak / CalibratedTau`, `LongBench-v2`, `RULER`, `ContextBench`) must report **pure neural `line_logits` scores** with zero `omp_shaper` mixing.
   - Any `Fovea + omp_shaper` evaluation must be reported in a clearly labeled separate row alongside a pure-neural row (and, for end-to-end agent tests, alongside a rules-only `omp_shaper` baseline).
2. **Pre-Flight Gate & Visual Data Spot-Check**:
   - Before any GPU training on a new or modified dataset, run `scripts/preflight_gate.py` (parity + unit tests + hygiene + dataset zero-overlap/quarantine checks) **and** inspect raw `query + gold_lines` samples from every new slice.
   - For teacher/counterfactual relabeling on agent trajectories (`utility_*`), **never allow a teacher without access to the final git diff to delete genuine non-boilerplate ground-truth `level4_lines`**. Use teachers to prune noisy lexical `level3_lines` and rescue missed causal clues while preserving verified `L4` patch anchors.
3. **Tiered OOD Diagnosis**:
   - Whenever `RepoOOD` or `TaskOOD` moves, break it down into **`CLEAN_L4` (real git-patch lines)** vs **`NOISY_L3` (lexical symbol matches)** and compare `L16` vs `L22` separately before concluding root cause.
4. **Official External Benchmarks Only**:
   - Never use hand-rolled regex approximations for external benchmarks. Evaluate strictly with official harnesses/datasets (`KRLabsOrg/squeez` 618, `THUDM/LongBench-v2`, `EuniAI/ContextBench` via `python -m contextbench.evaluate`, `NVIDIA/RULER` official scripts) and enforce strict repo/6-gram quarantine against all evaluation sets.
5. **Long-Run Crash & Reclamation Resilience**:
   - Full-dataset training runs must enable `--save-every-steps 200 --eval-every-steps 250` (atomic `latest_resume.pt` + rolling checkpoints) and mirror checkpoints / final packed exports off ephemeral cloud VMs immediately.

## 3. Independent Subagent Red-Team Reviews

At high-leverage gates where catching a hidden defect saves hours of GPU time or avoids misleading conclusions, dispatch a **fresh independent native subagent** (never the author/implementer context, and no external DeepSeek runner required) to red-team before proceeding:

1. **Plan & Data Recipe Review** (before launching new architectures, distillation pipelines, or dataset mixes): audit for train/eval leakage, label corruption (e.g. `L4` deletion or negative-ratio shift), conflicting loss objectives, and unfair evaluation framing.
2. **Pre-Launch Pipeline Red-Team Audit** (before launching multi-hour GPU runs or multi-stage export/packing scripts): line-by-line review of the launch script and changed code for `NaN`/`inf` traps (e.g. `0 * -inf`), dtype/device mismatches, `bidir_from_layer` parity, resume-state completeness, file path/flag drift, and VM reclamation deadline safety.
3. **Release & Benchmark Audit** (before tagging a release or publishing benchmark tables): verify every reported number traces directly to primary JSON outputs, pure-neural vs. Shaper rows remain strictly separated, and regressions or unverified platforms are stated plainly.

Resolve or explicitly document every finding from the independent reviewer before presenting the final decision to the user.

## 4. High-VRAM GPU Lossless Training Speedup Playbook (80–96 GB: A100-SXM4 / G4 / H100)

For `openbmb/MiniCPM5-1B` (`scripts/train_v1.py`, pure-causal `bidir_from_layer=0`, LoRA `r=32`, `max_tokens=8192`), **never** default to `--grad-ckpt` + `--pack-tokens 12288` on 80–96 GB GPUs — that combination wastes ~50% of wall time on activation recomputation and 2-pass GradCache double-forwards.

### Verified Lossless Recipe (**2.01× speedup** on A100-SXM4-80GB, `max_gdiff = 2.14e-04`, identical loss `1.9293`)

Pass these flags verbatim (zero change to effective batch size `grad_accum=16`, LR, `lora_dropout=0.05`, or FP32 LoRA master weights):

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
  ... # omit --grad-ckpt!
```

| Lever | Effect (measured on A100-SXM4-80GB, 3×8K = 23,366 tokens) | Why it is 100% lossless |
| :--- | :--- | :--- |
| **Omit `--grad-ckpt`** | `2083.5 ms -> 1664.1 ms` (**1.25×**) | Drops backward activation recomputation; peak VRAM ~14 GB (GC) / ~55–62 GB (24K joint) out of 80–96 GB. |
| **`--micro-batch-tokens 24576 --pack-tokens 24576 --max-pack-wins 16`** | `1664.1 ms -> 1201.3 ms` (**1.73×**) | Runs 2-window (16K) and 3-window `[pos_a, pos_b, neg_c]` (24K) docs in a single joint forward+backward (zero GradCache double-forward) and packs up to 16 short windows (`~3.4%` pad overhead); `grad_accum=16` & IID shuffle stay identical. |
| **`--use-liger`** | Fused Triton RMSNorm / RoPE / SwiGLU | Cuts HBM bandwidth traffic & activation memory in BF16. |
| **`--fast-lora-cast`** | `1201.3 ms -> 1036.1 ms` (**2.01× total**) | Skips PEFT's redundant `[B, S, 4608]` `BF16 -> FP32 -> BF16` input bounce under `torch.autocast("cuda", bf16)` (which otherwise burned ~35% GPU time across 670 copies/step) while keeping **100% FP32 LoRA master weights**. |
| **`--pretokenize-workers 10` + `expandable_segments:True`** | Pre-tokenizes 10K docs once on CPU; eliminates allocator fragmentation | Pure host/allocator efficiency. |

*Note on VRAM scaling*: On 80 GB GPUs with `lora_dropout=0.05`, keep `--pack-tokens 24576` (~55–62 GB peak, ~20 GB headroom; `32768` fits at ~62.5 GB on an empty 80 GB GPU or ~70 GB headroom on 96 GB G4). On 40 GB GPUs (e.g. A100-40GB), keep `--grad-ckpt` and `--pack-tokens 16384`.

### Verified Pitfalls to Avoid
1. **Do NOT use `--compile-backbone` on dynamic-shape 24-layer training**: Per-layer `torch.compile(dynamic=True)` saves only ~12% on static shapes (`1088 -> 956 ms`) but triggers 24-layer cascading recompilation storms across varying `bsz` (`1` vs `>1`) and `train`/`eval` switches.
2. **Always launch Colab training detached (`start_new_session=True`)**: Blocking `subprocess.run` inside Colab's single-threaded IPython kernel deadlocks subsequent `colab exec` heartbeats if a WebSocket disconnects.
3. **Clear IPython kernel VRAM before launching**: Prior in-kernel benchmarks or OOM tracebacks (`sys.last_traceback`) can silently pin 15–30 GB on GPU; verify `nvidia-smi --query-compute-apps=pid,used_memory` shows `0 MiB` (or run `colab restart-kernel` before GPU allocation) so the training subprocess owns the full 80–96 GB.
