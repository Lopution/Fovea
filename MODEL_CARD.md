---
license: apache-2.0
language:
  - en
  - zh
  - code
base_model: Nanbeige/Nanbeige4.3-3B
pipeline_tag: text-ranking
tags:
  - attention-model
  - context-compression
  - coding-agents
  - long-context
  - matryoshka
  - spotlight
  - nf4
  - llama
---

# Fovea-3B-v0.2

![Fovea-3B-v0.2 Benchmark Overview](docs/assets/fovea_benchmark_card.png)

**Fovea-3B-v0.2** is a single-pass, zero-output-token **Attention / Context-Compiler Model** designed to sit in front of frontier coding and reasoning LLMs. Given a task/intent and a long document or tool output (source code, unified diffs, logs, Markdown specs, structured dumps), it runs one forward pass over the full window and outputs:

1. **Per-line calibrated relevance logits** for structural outlining, section folding, and window selection.
2. **Three-way risk routing** — `SAFE_FOLD` (target absent, collapse aggressively), `FOCUS_MAP` (target localized, keep top lines), or `ABSTAIN` (uncertain / out-of-distribution, widen or stay lossless) — governed by a calibrated conservative Expectile policy ($\tau = 0.88$) so critical code is never silently dropped.

## Model Architecture

- **Backbone**: `LlamaModel` (22 layers, `hidden_size=3072`, `intermediate_size=10752`, `48` Q heads / `8` KV heads, `max_position_embeddings=524288`, `lm_head` removed — **2.97B parameters**, standard `transformers` architecture with zero `trust_remote_code`).
- **Base model**: [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (Apache-2.0).
- **Matryoshka Dual-Exit Heads (`SpotlightHeads`)**:
  - `heads_l16` (Layer 16 early exit, ~2.15B active params): fast coarse/path ranking and large-doc screening.
  - `heads_l22` (Layer 22 full exit, 2.97B active params): default high-accuracy line scoring and calibrated risk estimation.
  - Each exit attaches a lightweight pure hidden-state head (`Conv1d(k=5)` + 2-layer 4-head cross-line Transformer + bilinear query-line scorer + calibrated abstain/safe-fold risk head, with no attention-matrix hooks — 100% compatible with SDPA, FlashAttention, Triton W4A8, MPS, and CPU).
- **Optional Multi-Hop Expansion**: Default mode is single-pass (`max_hops=1`); deep mode (`max_hops=4`) iteratively expands unseen frontier anchors across 8K window boundaries for multi-hop chains.

## Training Data & Zero-Leakage Hygiene

`Fovea-3B-v0.2` was trained exclusively on **public HuggingFace datasets** (`data_factory/build_dataset_v4_hf.py`, ~6,400 train / ~600 official-validation OOD samples across 13 balanced domains — 52% code/agent, 48% general long-context, multi-hop QA, financial tables, Chinese QA, and multi-dialogue history):

- **Code & Agent (52%)**: `bigcode/commitpackft` (8 languages: Python, Go, Rust, TypeScript, Dart, C++, Java, Shell — single-file localization, unified PR diffs, multi-file repo bundles, whole-file structural exploration, file-tree path ranking) and `sentence-transformers/codesearchnet`.
- **General Long-Context & Multi-Hop (48%)**: `hotpotqa/hotpot_qa`, `dgslibisey/MuSiQue` (2–4 hop + unanswerables), `allenai/qasper`, `rajpurkar/squad_v2` (adversarial unanswerables), `hfl/cmrc2018` (Chinese), `next-tat/TAT-QA` (Markdown tables), and `knkarthick/dialogsum`.
- **Zero-Leakage Contract**: No local repositories, no LongBench-v2 samples, and no RULER synthetic templates appear in training data.

## Reproducible Public Benchmarks

### 1. `THUDM/LongBench-v2` (Stratified `n=40`, 40K–310K chars, 0-shot MCQ)

Evaluated with `scripts/eval_longbench_v2.py` using a fixed downstream reader (`DeepSeek V4.1 Flash`, temperature 0) across all 5 domains (`Code Repo`, `Structured Data`, `Single-Doc QA`, `Multi-Doc QA`, `Long Dialogue`):

![THUDM/LongBench-v2 Accuracy vs. Compression Frontier](docs/assets/longbench_v2_frontier.png)

| Method | Overall Acc | Non-Dialogue Acc | Code Repo (`n=8`) | Structured Data (`n=5`) | Single-Doc (`n=10`) | Multi-Doc (`n=10`) | Dialogue (`n=7`) | Mean Compression |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RAW (No Compression)** | `67.5%` | `63.6%` | `87.5%` | `60.0%` | `30.0%` | `80.0%` | `85.7%` | `1.00×` |
| **Fovea-3B-v0.2 (`AUTO`)** | **`65.0%`** | `60.6%` | `75.0%` | `60.0%` | **`40.0%`** | `70.0%` | **`85.7%`** | `2.11×` |
| **Fovea-3B-v0.2 (`16K`)** | **`65.0%`** | **`63.6%`** | **`87.5%`** | **`60.0%`** | **`40.0%`** | `70.0%` | `71.4%` | **`2.38×`** |
| **Fovea-3B-v0.2 (`4K`)** | `60.0%` | `57.6%` | **`87.5%`** | `40.0%` | **`40.0%`** | `60.0%` | `71.4%` | **`8.83×`** |
| BM25 (`16K`) | `50.0%` | `54.5%` | `87.5%` | `20.0%` | `30.0%` | `70.0%` | `28.6%` | `2.29×` |
| BM25 (`8K`) | `50.0%` | `51.5%` | `75.0%` | `20.0%` | `20.0%` | `80.0%` | `42.9%` | `4.29×` |

At virtually identical compression (`2.38×` vs `2.29×`), `Fovea 16K` outperforms `BM25 16K` by **+15.0 percentage points** overall and ties uncompressed `RAW` on non-dialogue tasks (`63.6%`). Even at **`8.83×` compression (`4K`)**, Fovea still beats `BM25 16K` by **+10.0 points** and ties `RAW` on Code Repository Understanding (`87.5%`).

### 2. RULER-Protocol Long-Context Stress Test (32K–64K tokens → 4K budget, `8×–16×` compression)

Evaluated with `scripts/eval_ruler_stress.py` (`Fovea-3B-v0.2-NF4-Packed`, `L22`, 8K sliding windows, strict 4K compiled budget):

| Task Family (`n=8` each, 32K & 64K) | BM25 @ 4K (Exact) | Fovea 1-Pass @ 4K (Exact / Link Recall) | Fovea 4-Hop @ 4K (Exact / Link Recall) |
|---|---:|---:|---:|
| **NIAH-MK3** (1 target UUID among 40+ UUID distractors) | `100.0%` | **`100.0%`** / `100.0%` | — |
| **NIAH-MV** (4 distinct values scattered across 32K–64K) | `100.0%` | **`100.0%`** / `100.0%` | — |
| **VT-4hop** (4-hop variable chain across 8K window boundaries) | `0.0%` | `0.0%` / `28.1%` *(1 pass can't cross 8K windows)* | **`50.0%`** / **`75.0%`** *(avg 3.75 hops)* |

### 3. End-to-End Coding Agent A/B Case Study (Dual Harnesses, `52/52` Blind Gold Parity)

![Turn-by-Turn Coding Agent Context Window Trajectory](docs/assets/agent_context_trajectory.png)

Across two independent coding-agent harnesses (**Pi `1.10` + `DeepSeek V4.1 Flash`** and **Antigravity + `Gemini Neon (XHigh)`**) solving 7 concurrent bugs on a 165K-LoC production Flutter/Dart repository (graded against 52 blind gold behavioral tests), transparent Fovea shaping preserved `52/52` parity while cutting tool output by `-48.0% / -48.7%`, cache-normalized uncached input by `-38.8% / -38.8%`, assistant output tokens by `-16.1% / -19.5%`, wall clock by `-4.9% / -15.6%`, Pi API cost by `-27.5%`, and eliminating Antigravity's mid-session 512K forced context compaction (`1 → 0`). Full methodology and fairness footnotes are in the [GitHub repository README](https://github.com/Lopution/Fovea#part-b--end-to-end-coding-agent-ab-case-study-closed-production-repo).

## Checkpoint Variants & Hardware Footprints

| Artifact | Disk Size | Active Memory | Supported Hardware / OS |
|---|---:|---:|---|
| **`Fovea-3B-v0.2-NF4-Packed`** | `~2.0 GB` | `~1.58 GB` VRAM (`0 MB` when idle-offloaded, `~0.5s` wake) | NVIDIA CUDA SM≥7.5 (`triton_w4a8_int_mm`, zero `bitsandbytes`), Windows CUDA / AMD ROCm / Apple Silicon MPS / Intel XPU / CPU (`torch_nf4_*`, zero Triton & zero `bitsandbytes`) |
| **`Fovea-3B-v0.2` (Standard HF BF16)** | `~5.9 GB` | `~6.0 GB` VRAM/RAM | Standard `transformers.AutoModel` on CUDA, ROCm, MPS, XPU, and CPU |

## Quick Usage

```bash
git clone https://github.com/Lopution/Fovea.git && cd Fovea
pip install -e ".[server]"              # universal (CUDA / ROCm / Apple MPS / CPU)
pip install -e ".[server,cuda-fast]"    # optional Triton W4A8 fast path on NVIDIA SM>=7.5

# Start local resident HTTP + MCP server (auto-selects hardware & kernel)
fovea serve --model Lopution/Fovea --port 8787
```

```python
from fovea import load_fovea_engine

engine = load_fovea_engine("Lopution/Fovea", device="auto")
res = engine.score_document(
    query="Find where exponential backoff is configured",
    lines=open("src/client.py").read().splitlines(),
    source="read src/client.py",
)
print(res.mode, res.abstain_prob, res.kept_indices[:10])
```

Full code, coding-agent adapters (Pi, Antigravity, MCP, `oh-my-pi`), and reproducible evaluation scripts: [github.com/Lopution/Fovea](https://github.com/Lopution/Fovea).

## Limitations

- Single-pass inference uses sliding windows (default 8K tokens). Multi-hop chains whose intermediate hops cross separate windows require `max_hops > 1` (e.g. `max_hops=4`, or `thinking="max"` via MCP).
- `Fovea-3B` scores and routes existing text; it does not generate prose summaries (`lm_head` is intentionally stripped).
- For coding agents, best end-to-end results come from pairing `Fovea-3B` with structural outlining, deterministic test-log folding, and verbatim fold-recovery exemptions (all included in `fovea serve` and `adapters/`).

## License

Apache-2.0 (inherited from and compatible with `Nanbeige/Nanbeige4.3-3B`).
