# Fovea

**English** | [简体中文](README.zh-CN.md)

> **v0.5 Development Progress (WIP):** Full controlled ablations (Loop-2 NO-GO, `Q@K` vs pure hidden states, multi-layer, 2026 agent trajectories), data-factory forensics, Epoch 1 verified results (`Squeez 618 AUC 0.9779`, `NegEmpty 100%`, `v4_OOD 0.9454`, `Utility_OOD 0.7891`), and raw JSON reports are tracked in [`docs/V05_PROGRESS.md`](docs/V05_PROGRESS.md) and [`docs/reports/v05/`](docs/reports/v05/). Public HF weights remain `Fovea-3B-v0.2` until Epoch 2 finishes.

**Cut coding-agent tool-output bloat in half — while finishing real multi-bug tasks faster and avoiding mid-session context compaction.**

Fovea is a local, single-pass **Attention / Context-Compiler Model (`Fovea-3B-v0.2`)** paired with a deterministic structural shaper and drop-in coding-agent adapters (**Pi**, **Antigravity**, **`oh-my-pi`**, and **MCP**).

- **Zero output tokens, zero cloud API cost**: runs locally (~1.58 GB VRAM in packed NF4, auto-offloads to `0 MB` VRAM when idle, wakes in `~0.5s`).
- **Runs anywhere**: auto-selects **Triton W4A8** on NVIDIA Turing/Ampere/Ada/Hopper/Blackwell (`SM >= 7.5`, zero `bitsandbytes`), and falls back seamlessly to **zero-dependency pure-PyTorch NF4** or standard **HuggingFace BF16/FP16** on **Windows, macOS Apple Silicon (MPS), AMD ROCm, Intel XPU, and CPU**.
- **Safety-first shaping for coding agents**: scores each line and automatically widens or stays lossless whenever uncertain (never silently dropping critical code); pairs neural scoring with structural source outlines, heading-preserving Markdown folding, 0 ms test-log filtering, compact JSON/CSV dumps, cross-turn `↺` dedup, and **100% verbatim recovery** whenever an agent reads back a folded `… [lines A-B]` range.

![Fovea-3B-v0.2 Benchmark Overview](docs/assets/fovea_benchmark_card.png)

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/Lopution/Fovea.git && cd Fovea
pip install -e ".[server]"              # Universal: CUDA / ROCm / Apple MPS / CPU
# Optional fast path on Linux NVIDIA SM>=7.5 (Turing / Ampere / Ada / Hopper / Blackwell):
pip install -e ".[server,cuda-fast]"
```

Check your detected hardware & kernel eligibility:

```bash
fovea doctor
```

### 2. Start the Local Server

Pass either a local checkpoint directory (`Fovea-3B-v0.2-NF4-Packed` or standard HF `BF16`) or a HuggingFace repo ID:

```bash
fovea serve --model Lopution/Fovea --port 8787
# Or point at a local directory:
# fovea serve --model /path/to/Fovea-3B-v0.2-NF4-Packed --port 8787
# Override device/dtype explicitly if needed:
# fovea serve --model Lopution/Fovea --device mps --dtype fp16
# fovea serve --model Lopution/Fovea --device cpu --dtype fp32
```

This exposes one resident daemon with:
- `POST /v1/shape` — calibrated neural + structural shaper (used by Pi & Antigravity adapters)
- `GET/POST /v1/spotlight` — wire-compatible with [`oh-my-pi`](https://github.com/can1357/oh-my-pi)
- `POST /mcp` — Streamable HTTP MCP tools (`spotlight_read`, `spotlight_find`, `spotlight_search`, `spotlight_rank`)
- `POST /v1/offload` & `GET /health` — manual/automatic VRAM lifecycle & diagnostics

### 3. Connect Your Coding Agent

- **Pi (`1.10+`)**: `pi -e adapters/pi/fovea-pi-ext.ts ...`
- **Antigravity**: add `adapters/antigravity/fovea-shaper.py` as a `PostToolUse` hook
- **MCP clients / `oh-my-pi`**: point at `http://127.0.0.1:8787/mcp` or `http://127.0.0.1:8787/v1/spotlight`
- **CLI pipe**: `fovea shape -i "Find retry backoff bug" src/client.py`

See [`adapters/README.md`](adapters/README.md) for copy-paste configs and [`examples/`](examples/) for standalone Python usage.

---

## How It Works

Fovea never blindly truncates tool output. Every call goes through a category-aware pipeline:

| Tool Output Type | Strategy | Model Sees |
|---|---|---|
| Whole source file (`>200L` & `>4.5K`) | **Structural `outline`** (`Fovea-3B` selects hot bodies + conversation-named symbols) | Full class/function signatures + hot bodies; cold bodies fold to `… [lines A-B]` |
| Long Markdown doc (`>80L` & `>6K`) | **Heading-preserving `docs` fold** | 100% of `#..######` headings + relevant sections; low-relevance bodies fold to `… [lines A-B]` |
| Test / lint output (`>=40L`) | **Deterministic 0 ms CPU `tests` shaper** | Lossless `\r` progress collapse + all failures, assertions, stack traces, diffs, summaries, tail |
| Large JSON / CSV / tables | **Lossless `dump` compaction** | Compacted 1-line records / pipe tables without dropping fields |
| Search / logs / other (`>2.6K`–`3.9K`) | **Calibrated `window` + cross-turn `seen`** | High-scoring passages + rare intent hits; repeated lines collapse to `↺ [A-B]` |
| Targeted range reads, fold expansions, diffs (`<=12K`), saved log reads | **100% verbatim exemption** | Untouched (only collapsing noisy `\r` progress bars on saved terminal logs) |

All adapters track per-session state (folded spans, previously shown lines, symbols mentioned in chat) and automatically reset after context compaction or file edits — preventing stale `↺` dedup markers or repeated re-read loops.

---

## Benchmarks

We separate **100% reproducible public benchmarks** (scripts included in `scripts/`) from our **end-to-end coding-agent case study** (real multi-bug production Flutter/Dart repo) and report raw numbers transparently alongside confounding system effects (such as forced compaction and backend prompt-cache misses).

### Part A — Public Reproducible Benchmarks

#### 1. `THUDM/LongBench-v2` (Stratified `n=40`, 40K–310K chars, 0-shot MCQ)

Reproduce with [`scripts/eval_longbench_v2.py`](scripts/eval_longbench_v2.py) (fixed reader: `DeepSeek V4.1 Flash`, temperature 0):

![THUDM/LongBench-v2 Accuracy vs. Compression Frontier](docs/assets/longbench_v2_frontier.png)

| Method | Overall | Non-Dialogue | Code Repo (`n=8`) | Structured Data (`n=5`) | Single-Doc (`n=10`) | Multi-Doc (`n=10`) | Dialogue (`n=7`) | Mean Compression |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RAW (Uncompressed)** | `67.5%` | `63.6%` | `87.5%` | `60.0%` | `30.0%` | `80.0%` | `85.7%` | `1.00×` |
| **Fovea-3B-v0.2 (`AUTO`)** | **`65.0%`** | `60.6%` | `75.0%` | `60.0%` | **`40.0%`** | `70.0%` | **`85.7%`** | `2.11×` |
| **Fovea-3B-v0.2 (`16K`)** | **`65.0%`** | **`63.6%`** | **`87.5%`** | **`60.0%`** | **`40.0%`** | `70.0%` | `71.4%` | **`2.38×`** |
| **Fovea-3B-v0.2 (`4K`)** | `60.0%` | `57.6%` | **`87.5%`** | `40.0%` | **`40.0%`** | `60.0%` | `71.4%` | **`8.83×`** |
| BM25 (`16K`) | `50.0%` | `54.5%` | `87.5%` | `20.0%` | `30.0%` | `70.0%` | `28.6%` | `2.29×` |
| BM25 (`8K`) | `50.0%` | `51.5%` | `75.0%` | `20.0%` | `20.0%` | `80.0%` | `42.9%` | `4.29×` |

- At matching `~2.3×` compression, `Fovea 16K` beats `BM25 16K` by **+15.0 pts** and ties uncompressed `RAW` on non-dialogue accuracy (`63.6%`).
- At **`8.83×` compression (`4K`)**, Fovea ties `RAW` on Code Repository Understanding (`87.5%`) and still beats `BM25 16K` by **+10.0 pts**.

#### 2. RULER-Protocol Long-Context Stress Test (32K–64K tokens → strict 4K budget)

Reproduce with [`scripts/eval_ruler_stress.py`](scripts/eval_ruler_stress.py) (`Fovea-3B-v0.2-NF4-Packed`, `L22`, `8×–16×` compression):

| Family (`n=8` each, 32K & 64K) | BM25 @ 4K (Exact) | Fovea 1-Pass @ 4K (Exact / Link Recall) | Fovea 4-Hop @ 4K (Exact / Link Recall) |
|---|---:|---:|---:|
| **NIAH-MK3** (UUID in 40+ distractors) | `100.0%` | **`100.0%`** / `100.0%` | — |
| **NIAH-MV** (4 scattered values) | `100.0%` | **`100.0%`** / `100.0%` | — |
| **VT-4hop** (4-hop chain across 8K windows) | `0.0%` | `0.0%` / `28.1%` *(1 pass can't cross 8K windows)* | **`50.0%`** / **`75.0%`** *(avg 3.75 hops)* |

---

### Part B — End-to-End Coding Agent A/B Case Study (Closed Production Repo)

> **Methodology note**: Evaluated on an internal production Flutter/Dart codebase (~165K LoC) with 7 concurrent real bugs (state invalidation, debounce/worker fallback, atomic disk writes, remote-sync mirroring, exception handling, masonry-grid scroll-to-top performance, and 120Hz blur-atlas throttling), graded against **52 blind gold behavioral tests** + repo invariants + static analysis. Both arms received identical prompts and baselines; the sole variable was whether transparent Fovea shaping was enabled.

![Turn-by-Turn Coding Agent Context Window Trajectory](docs/assets/agent_context_trajectory.png)

#### Harness 1: Pi `1.10` + `DeepSeek V4.1 Flash` (`--thinking max`)

| Metric | Raw Baseline | **Fovea-3B-v0.2** | Delta |
|---|---:|---:|---:|
| Blind Gold Tests | `52 / 52` | **`52 / 52`** | Parity |
| Wall Clock | `23m 54s` | **`22m 44s`** *(incl. 2 API retries)* | **`-4.9%` (-70s)** |
| Peak / Avg Context | `524.9K` / `338.7K` | **`330.5K` / `183.4K`** | **`-37.0%` / `-45.9%`** |
| Total Prompt Tokens | `30.14M` | **`20.90M`** | **`-30.7%`** |
| Uncached Input Tokens | `418.8K` | **`256.5K`** | **`-38.8%`** |
| Output Tokens | `142.9K` | **`119.9K`** | **`-16.1%`** |
| API Cost | `$0.2377` | **`$0.1723`** | **`-27.5%`** |
| Tool Output Injected | `1,506.9K` chars | **`782.9K` chars** | **`-48.0%`** |
| Max Single Tool Output / `>=12K` Outputs | `51.2K` / `49` | **`11.9K` / `0`** | **Zero large leaks** |

#### Harness 2: Antigravity + `Gemini Neon (XHigh)`

| Metric | Raw Baseline | **Fovea-3B-v0.2** | Delta |
|---|---:|---:|---:|
| Blind Gold Tests | `52 / 52` | **`52 / 52`** | Parity |
| Wall Clock | `27m 23s` | **`23m 07s`** | **`-15.6%` (-4m 16s)** |
| Turns / Tool Calls (`TC/turn`) | `81` / `193` (`2.38`) | **`61` / `200` (`3.28`)** | **`-24.7%` turns** |
| **Forced Context Compactions** | **`1`** *(hit 512K wall at T44)* | **`0`** *(never compacted)* | **Zero context loss** |
| Peak Context | `512.0K` | **`391.4K`** | **`-23.6%`** |
| Matched Pre-Compaction Context (`T10` / `T30` / `T40`) | `247K` / `452K` / `489K` | **`110K` / `281K` / `312K`** | **`-55.5%` / `-37.8%` / `-36.3%`** |
| Total Prompt Tokens *(see note 1)* | `17.63M` *(post-T44 reset)* | **`15.26M`** | **`-13.4%`** *(~`-55%` uncompacted eq.)* |
| Uncached Input *(ideal prefix-cache eq., note 2)* | `639.9K` | **`391.4K`** | **`-38.8%`** |
| Output Tokens | `176.2K` | **`141.9K`** | **`-19.5%`** |
| Tool Output Injected | `1,215.4K` chars | **`623.5K` chars** | **`-48.7%`** |
| Total Session Chars (incl. `edit_file` args) | `1,378.4K` chars | **`760.1K` chars** | **`-44.9%`** |

> **Fairness footnotes on Harness 2**:
> 1. **Forced compaction artifact**: Raw hit Antigravity's 512K limit at Turn 44, wiping history back to `24K` and running its last 37 turns on a compacted summary (`24K–128K`). That artificially lowered Raw's billed `TotalPrompt` (`17.63M`; without compaction, 81 turns would total `~33.9M`) at the cost of 20 extra turns and +4m 16s wall clock.
> 2. **Cache-normalized uncached input**: Computed identically for both arms under ideal prefix caching (`Σ max(0, ctx[t] - ctx[t-1])`, treating post-compaction T45 as a fresh prefix: `512.0K + 127.9K = 639.9K` for Raw vs `391.4K` for Fovea, `-38.8%`). This normalizes out 3 non-compaction server-side prompt-cache expirations (`T15`, `T30`, `T35` dropping `290.7K → 0`) in raw billing (`978.7K` vs `685.4K`).
> 3. **Where remaining tokens go**: Fovea cut whole-file reads by `-74.7%` (`798.5K → 201.9K`) and shell outputs by `-65.1%` (`188.9K → 65.9K`). The remaining second-half growth is irreducible task work: verbatim ranged reads before edits (`298.5K`, 39.3%) and the model's own edit payloads/reasoning (`103.5K` edit args + `141.9K` output tokens).

---

## Hardware Support Matrix

| Platform / Accelerator | Packed NF4 (`~2.0 GB`) | Standard HF BF16 (`~5.9 GB`) | Notes |
|---|---|---|---|
| **Linux + NVIDIA SM ≥ 7.5** (RTX 20/30/40/50, L4, A100, H100) | **`triton_w4a8_int_mm`** (fastest, `~1.58 GB` VRAM) | `hf_bf16` / `hf_fp16` | Zero `bitsandbytes`; idle offload to `0 MB` VRAM (`~0.5s` wake) |
| **Windows + NVIDIA CUDA** | `torch_nf4_fp16` / `bf16` | `hf_bf16` / `hf_fp16` | Zero Triton & zero `bitsandbytes` needed |
| **Linux + AMD ROCm** | `torch_nf4_bf16` | `hf_bf16` | Auto-detected via PyTorch HIP |
| **macOS Apple Silicon (M1–M4)** | `torch_nf4_fp16` (MPS) | `hf_fp16` (MPS) | Unified memory, zero extra native extensions |
| **Intel XPU / CPU** | `torch_nf4_bf16` / `fp32` | `hf_bf16` / `fp32` | Works on any laptop with `torch + safetensors + transformers` |

---

## Repository Layout

```text
fovea/
├── src/fovea/
│   ├── nf4_engine.py       # Universal engine: Packed NF4 (Triton W4A8 + pure PyTorch) & HF AutoModel
│   ├── triton_w4a8.py      # Optional Triton W4A8 & NF4->FP16 accelerator (NVIDIA SM>=7.5)
│   ├── omp_shaper.py       # Structural outline, Markdown fold, 0ms test shaper, lossless dumps, seen dedup
│   ├── server.py           # Resident HTTP + MCP + /v1/spotlight daemon
│   ├── cli.py              # `fovea serve | shape | doctor`
│   ├── heads.py            # Matryoshka SpotlightHeads & calibrated loss
│   ├── prompt.py           # Sandwich windowing with exact line-end tracking
│   ├── runtime.py          # Multi-hop anchor selection & checkpoint I/O
│   └── metrics.py          # Tie-aware ROC-AUC, Recall@frac, ECE, Okapi BM25
├── adapters/
│   ├── pi/fovea-pi-ext.ts          # Pi 1.10+ extension
│   ├── antigravity/fovea-shaper.py # Antigravity PostToolUse hook
│   └── README.md
├── examples/               # Original standalone pre-LLM, middleware & server demos
├── scripts/                # Training (`train_lora.py`), export, NF4 packing, LongBench-v2 & RULER evals
├── data_factory/           # 100% public HF multi-domain dataset builder (`build_dataset_v4_hf.py`)
├── tests/                  # Core & cross-platform unit tests
├── MODEL_CARD.md           # HuggingFace model card for Fovea-3B-v0.2
└── LICENSE                 # Apache-2.0
```

## License & Acknowledgments

Released under the [Apache-2.0 License](LICENSE). Built on [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B); shaping invariants and `/v1/spotlight` protocol compatibility are inspired by [`can1357/oh-my-pi`](https://github.com/can1357/oh-my-pi).
