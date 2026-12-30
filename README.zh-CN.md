# Fovea

[English](README.md) | **简体中文**

> **v0.5 研发进展（训练中）：** 完整受控消融结论（Loop-2 NO-GO、`Q@K` 与纯隐状态对照、多层融合、2026 真实 Agent 轨迹）、数据工厂排障、Epoch 1 实测成绩（`Squeez 618 AUC 0.9779`、`NegEmpty 100%`、`v4_OOD 0.9454`、`Utility_OOD 0.7891`）及原始 JSON 报告均已更新至 [`docs/V05_PROGRESS.md`](docs/V05_PROGRESS.md) 与 [`docs/reports/v05/`](docs/reports/v05/)；Epoch 2 跑完验收前 HuggingFace 仍维持 `Fovea-3B-v0.2`。

**将 Coding Agent 的工具输出上下文直接砍半——同时在真实多缺陷工程任务中更快收尾，避免中途触发上下文强压失忆。**

Fovea 是一套本地化、单次前向的 **注意力 / 上下文编译器模型（`Fovea-3B-v0.2`）**，配套确定性结构裁剪器与即插即用的 Coding Agent 适配器（**Pi**、**Antigravity**、**`oh-my-pi`** 与 **MCP**）。

- **0 输出 token、0 云端 API 费用**：本地常驻运行（打包 NF4 仅占 ~1.58 GB 显存，空闲自动卸载至 `0 MB` 显存，唤醒仅需 `~0.5s`）。
- **全硬件 / 全系统开箱即用**：Linux NVIDIA Turing/Ampere/Ada/Hopper/Blackwell（`SM >= 7.5`）自动走 **Triton W4A8**（无需 `bitsandbytes`）；**Windows、macOS Apple Silicon (MPS)、AMD ROCm、Intel XPU 与 CPU** 自动无感回退到 **零依赖纯 PyTorch NF4** 或标准 **HuggingFace BF16/FP16**。
- **面向 Agent 的安全优先裁剪**：为每行计算相关性，拿不准时自动放宽范围或原样保留（绝不静默丢代码）；结合源码结构大纲、保留标题的 Markdown 折叠、0 ms 测试日志提炼、紧凑 JSON/CSV 展示、跨轮 `↺` 去重，以及当 Agent 展开任意 `… [lines A-B]` 折叠区间时的 **100% 原样返回**。

![Fovea-3B-v0.2 基准性能总览](docs/assets/zh/fovea_benchmark_card.png)

---

## 快速开始

### 1. 安装

```bash
git clone https://github.com/Lopution/Fovea.git && cd Fovea
pip install -e ".[server]"              # 通用安装：CUDA / ROCm / Apple MPS / CPU
# 可选：Linux NVIDIA SM>=7.5 开启 Triton W4A8 极速内核
pip install -e ".[server,cuda-fast]"
```

检查当前机器自动探测到的硬件与可用加速核：

```bash
fovea doctor
```

### 2. 启动本地常驻服务

支持直接传入 HuggingFace 模型仓 ID，或本地目录（打包 NF4 或标准 HF `BF16`）：

```bash
fovea serve --model Lopution/Fovea --port 8787
# 或指向本地下载目录：
# fovea serve --model /path/to/Fovea-3B-v0.2-NF4-Packed --port 8787
# 如需手动指定设备与精度：
# fovea serve --model Lopution/Fovea --device mps --dtype fp16
# fovea serve --model Lopution/Fovea --device cpu --dtype fp32
```

单个常驻进程同时提供四类接口：
- `POST /v1/shape` — 神经打分 + 结构化裁剪接口（Pi 与 Antigravity 适配器接入）
- `GET/POST /v1/spotlight` — 100% 协议兼容 [`oh-my-pi`](https://github.com/can1357/oh-my-pi)
- `POST /mcp` — Streamable HTTP MCP 工具（`spotlight_read`、`spotlight_find`、`spotlight_search`、`spotlight_rank`）
- `POST /v1/offload` 与 `GET /health` — 手动/自动显存卸载与健康诊断

### 3. 接入 Coding Agent

- **Pi (`1.10+`)**：`pi -e adapters/pi/fovea-pi-ext.ts ...`
- **Antigravity**：在 `hooks.json` 的 `PostToolUse` 中挂载 `adapters/antigravity/fovea-shaper.py`
- **MCP 客户端 / `oh-my-pi`**：指向 `http://127.0.0.1:8787/mcp` 或 `http://127.0.0.1:8787/v1/spotlight`
- **命令行管道**：`fovea shape -i "排查重试退避配置" src/client.py`

完整配置片段见 [`adapters/README.md`](adapters/README.md)，独立 Python 调用样例见 [`examples/`](examples/)。

---

## 工作原理

Fovea 不会粗暴截断工具输出，而是按输出类型分流处理：

| 工具输出类型 | 裁剪策略 | 模型看到的内容 |
|---|---|---|
| 整文件源码读（`>200L` 且 `>4.5K`） | **结构大纲 `outline`**（`Fovea-3B` 挑出高分函数体 + 对话提及符号） | 完整类/函数签名 + 关键函数体；其余冷函数体折叠为 `… [lines A-B]` |
| 长 Markdown 文档（`>80L` 且 `>6K`） | **保标题折叠 `docs`** | 100% 保留 `#..######` 标题 + 高相关章节；低相关正文折为 `… [lines A-B]` |
| 测试 / Lint 输出（`>=40L`） | **0 ms 纯 CPU 确定性规则 `tests`** | 无损 `\r` 进度条折叠 + 完整保留失败用例、断言、堆栈、diff、摘要与尾行 |
| 大体积 JSON / CSV / 对齐表格 | **无损压紧 `dump`** | 单行紧凑记录 / 管道符表格，零字段丢失 |
| 搜索结果 / 日志 / 其他（`>2.6K`–`3.9K`） | **校准窗口 `window` + 跨轮 `seen` 去重** | 高分片段 + 稀有意图词命中；前文已展示片段折叠为 `↺ [A-B]` |
| 定向行范围读取、展开折叠区间、Diff（`<=12K`）、落盘日志回读 | **100% 原样返回** | 原封不动返回（超长落盘日志仅折叠刷屏的 `\r` 进度条，不删内容） |

双端适配器均会记录当前会话的裁剪状态（已折叠区间、前文已展示内容、对话中提到的代码符号），并在上下文压缩或修改文件后自动重置，避免压缩后仍把已遗忘内容标成 `↺`（已看过）导致 Agent 反复重读。

---

## 基准评测

我们将 **100% 公开可复现的学术/标准基准**（脚本全部内置于 `scripts/`）与 **真实生产仓库端到端 Agent 对照案例** 分开呈现，并如实披露原始数据与底层机制影响（如强制上下文压缩与缓存波动）。

### A. 公开可复现基准

#### 1. `THUDM/LongBench-v2`（分层抽样 `n=40`，40K–310K 字符，0-shot MCQ）

![THUDM/LongBench-v2 准确率与压缩率前沿及五领域分解](docs/assets/zh/longbench_v2_frontier.png)

复现脚本：[`scripts/eval_longbench_v2.py`](scripts/eval_longbench_v2.py)（固定下游模型：`DeepSeek V4.1 Flash`，`temperature=0`）：

| 方法 | 总准确率 | 非对话准确率 | 代码仓库 (`n=8`) | 长结构化数据 (`n=5`) | 单文档问答 (`n=10`) | 多文档问答 (`n=10`) | 长对话历史 (`n=7`) | 平均压缩率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RAW（无压缩）** | `67.5%` | `63.6%` | `87.5%` | `60.0%` | `30.0%` | `80.0%` | `85.7%` | `1.00×` |
| **Fovea-3B-v0.2 (`AUTO`)** | **`65.0%`** | `60.6%` | `75.0%` | `60.0%` | **`40.0%`** | `70.0%` | **`85.7%`** | `2.11×` |
| **Fovea-3B-v0.2 (`16K`)** | **`65.0%`** | **`63.6%`** | **`87.5%`** | **`60.0%`** | **`40.0%`** | `70.0%` | `71.4%` | **`2.38×`** |
| **Fovea-3B-v0.2 (`4K`)** | `60.0%` | `57.6%` | **`87.5%`** | `40.0%` | **`40.0%`** | `60.0%` | `71.4%` | **`8.83×`** |
| BM25 (`16K`) | `50.0%` | `54.5%` | `87.5%` | `20.0%` | `30.0%` | `70.0%` | `28.6%` | `2.29×` |
| BM25 (`8K`) | `50.0%` | `51.5%` | `75.0%` | `20.0%` | `20.0%` | `80.0%` | `42.9%` | `4.29×` |

- 在近乎一致的压缩率下（`2.38×` vs `2.29×`），`Fovea 16K` 整体领先 `BM25 16K` **+15.0 个百分点**，且在非对话子项上以 `63.6%` 直接追平无压缩 `RAW`。
- 在 **`8.83×` 极限压缩（`4K`）** 下，Fovea 在代码仓库理解子项依然保持 **`87.5%`（追平 RAW）**，总分仍高于 `BM25 16K` **+10.0 个百分点**。

#### 2. RULER 协议 32K–64K 长上下文压力基准（压至 4K 预算，8×–16× 压缩）

复现脚本：[`scripts/eval_ruler_stress.py`](scripts/eval_ruler_stress.py)（`Fovea-3B-v0.2-NF4-Packed`，`L22`，8K 滑窗）：

| 任务族（每族 `n=8`，含 32K 与 64K） | BM25 @ 4K（完整命中） | Fovea 单跳 @ 4K（完整命中 / 链路召回） | Fovea 4 跳 @ 4K（完整命中 / 链路召回） |
|---|---:|---:|---:|
| **NIAH-MK3**（40+ UUID 干扰针） | `100.0%` | **`100.0%`** / `100.0%` | — |
| **NIAH-MV**（4 个分散值全召回） | `100.0%` | **`100.0%`** / `100.0%` | — |
| **VT-4hop**（跨 8K 窗 4 跳变量追踪） | `0.0%` | `0.0%` / `28.1%` *（单次滑窗无法跨 8K 边界追链）* | **`50.0%`** / **`75.0%`** *（平均 3.75 跳）* |

---

### B. 端到端 Coding Agent 真实工程 A/B 案例研究（闭源生产仓库）

> **评测说明**：在一个约 165K 行代码的真实 Flutter/Dart 生产仓库上并发排查并修复 7 个真实缺陷（缓存失效链路、防抖与 worker 异常兜底、原子落盘保护、远端同步镜像、异常收口、瀑布流深滑回顶重建卡顿、120Hz 毛玻璃图集节流），最终由 **52 条盲测金标行为测试** + 仓库架构不变量 + 静态分析验收。双组使用完全一致的初始快照与 Prompt，唯一变量为是否开启透明 Fovea 裁剪。

![双平台 Coding Agent 逐轮上下文轨迹对比](docs/assets/zh/agent_context_trajectory.png)

#### 平台 1：Pi `1.10` + `DeepSeek V4.1 Flash`（`--thinking max`）

| 指标 | 纯裸基线（Raw） | **Fovea-3B-v0.2** | 变化 |
|---|---:|---:|---:|
| 盲测金标通过率 | `52 / 52` | **`52 / 52`** | 持平 |
| 总耗时（Wall Clock） | `23m 54s` | **`22m 44s`** *（含 2 次 API 瞬时重试）* | **`-4.9%`（快 70s）** |
| 峰值 / 平均上下文 | `524.9K` / `338.7K` | **`330.5K` / `183.4K`** | **`-37.0%` / `-45.9%`** |
| 累计 Prompt Tokens | `30.14M` | **`20.90M`** | **`-30.7%`** |
| Uncached Input Tokens | `418.8K` | **`256.5K`** | **`-38.8%`** |
| Output Tokens | `142.9K` | **`119.9K`** | **`-16.1%`** |
| API 总费用 | `$0.2377` | **`$0.1723`** | **`-27.5%`** |
| 工具回传总字符 | `1,506.9K` chars | **`782.9K` chars** | **`-48.0%`** |
| 单次最大工具输出 / `>=12K` 次数 | `51.2K` / `49` | **`11.9K` / `0`** | **零大体积泄漏** |

#### 平台 2：Antigravity + `Gemini Neon (XHigh)`

| 指标 | 纯裸基线（Raw） | **Fovea-3B-v0.2** | 变化 |
|---|---:|---:|---:|
| 盲测金标通过率 | `52 / 52` | **`52 / 52`** | 持平 |
| 总耗时（Wall Clock） | `27m 23s` | **`23m 07s`** | **`-15.6%`（快 4 分 16 秒）** |
| 轮次 / 工具调用（`TC/turn`） | `81` / `193` (`2.38`) | **`61` / `200` (`3.28`)** | **`-24.7%` 轮次** |
| **强制上下文压缩次数** | **`1`** *（T44 撞 512K 墙）* | **`0`** *（全程不断链）* | **彻底避免失忆** |
| 峰值上下文 | `512.0K` | **`391.4K`** | **`-23.6%`** |
| 压缩前同轮次上下文（`T10` / `T30` / `T40`） | `247K` / `452K` / `489K` | **`110K` / `281K` / `312K`** | **`-55.5%` / `-37.8%` / `-36.3%`** |
| 累计 Prompt Tokens *（见注 1）* | `17.63M` *（T44 后清零复位）* | **`15.26M`** | **`-13.4%`** *（等价未压约 `-55%`）* |
| 新增未缓存输入 *（理想缓存口径，注 2）* | `639.9K` | **`391.4K`** | **`-38.8%`** |
| Output Tokens | `176.2K` | **`141.9K`** | **`-19.5%`** |
| 工具回传总字符 | `1,215.4K` chars | **`623.5K` chars** | **`-48.7%`** |
| 全会话注入总字符（含编辑参数） | `1,378.4K` chars | **`760.1K` chars** | **`-44.9%`** |

> **平台 2 公平性注释**：
> 1. **强制压缩复位效应**：Raw 组在第 44 轮撞上 Antigravity 512K 上限，被迫清空历史回到 `24K`，后 37 轮运行在 `24K–128K` 的压缩摘要上。这在账面上拉低了 Raw 组的累计 Prompt Tokens（`17.63M`；若未触发强压，81 轮等价输入约 `~33.9M`），代价是多花 20 轮与 +4 分 16 秒耗时。
> 2. **前缀缓存归一化口径**：双组按同一套理想前缀缓存全命中公式计算（`Σ max(0, ctx[t] - ctx[t-1])`，压后 T45 计新前缀：Raw `512.0K + 127.9K = 639.9K` vs Fovea `391.4K`，`-38.8%`），剔除了 Fovea 原始账单中 3 次非压缩服务端缓存过期波动（`T15`/`T30`/`T35`，其中 T35 `290.7K → 0` 全量重预填充；原始账单为 `978.7K` vs `685.4K`）。
> 3. **后半段剩余体积构成**：Fovea 将整文件读压低 `-74.7%`（`798.5K → 201.9K`）、命令输出压低 `-65.1%`（`188.9K → 65.9K`）；后半段剩余增长均为任务刚性开销：修改前的定向窄区间原样读（`298.5K`，占 39.3%）与模型自身的代码编辑参数/推理输出（`103.5K` 编辑参数 + `141.9K` 输出 token）。

---

## 硬件与系统兼容矩阵

| 平台 / 加速器 | 打包 NF4（`~2.0 GB`） | 标准 HF BF16（`~5.9 GB`） | 说明 |
|---|---|---|---|
| **Linux + NVIDIA SM ≥ 7.5**（RTX 20/30/40/50、L4、A100、H100） | **`triton_w4a8_int_mm`**（最快，约 `1.58 GB` 显存） | `hf_bf16` / `hf_fp16` | 零 `bitsandbytes` 依赖；空闲卸载至 `0 MB` 显存（约 `0.5s` 唤醒） |
| **Windows + NVIDIA CUDA** | `torch_nf4_fp16` / `bf16` | `hf_bf16` / `hf_fp16` | 无需 Triton 与 `bitsandbytes` |
| **Linux + AMD ROCm** | `torch_nf4_bf16` | `hf_bf16` | 通过 PyTorch HIP 自动识别 |
| **macOS Apple Silicon（M1–M4）** | `torch_nf4_fp16`（MPS） | `hf_fp16`（MPS） | 统一内存直跑，无需额外原生编译扩展 |
| **Intel XPU / 纯 CPU** | `torch_nf4_bf16` / `fp32` | `hf_bf16` / `fp32` | 仅需 `torch + safetensors + transformers` |

---

## 仓库结构

```text
Fovea/
├── src/fovea/
│   ├── nf4_engine.py       # 通用推理引擎：打包 NF4（Triton W4A8 + 纯 PyTorch）与标准 HF AutoModel
│   ├── triton_w4a8.py      # 可选 Triton W4A8 与 NF4->FP16 加速核（NVIDIA SM>=7.5）
│   ├── omp_shaper.py       # 源码大纲、Markdown 折叠、0ms 测试规则、无损转储压紧、跨轮 seen 去重
│   ├── server.py           # 常驻 HTTP + MCP + /v1/spotlight 服务
│   ├── cli.py              # `fovea serve | shape | doctor`
│   ├── heads.py            # Matryoshka SpotlightHeads 与校准损失
│   ├── prompt.py           # 精确行尾对齐的三明治滑窗构造
│   ├── runtime.py          # 多跳前沿锚点扩展与 Checkpoint 读写
│   └── metrics.py          # 精确平局处理 ROC-AUC、Recall@frac、ECE 与 Okapi BM25
├── adapters/
│   ├── pi/fovea-pi-ext.ts          # Pi 1.10+ 扩展
│   ├── antigravity/fovea-shaper.py # Antigravity PostToolUse Hook
│   └── README.md
├── examples/               # 原创独立演示（前置压缩、Agent 中间件、本地服务客户端）
├── scripts/                # LoRA 训练（`train_lora.py`）、合并校验、NF4 打包、LongBench-v2 与 RULER 评测
├── data_factory/           # 100% 公开 HF 多领域数据集构造器（`build_dataset_v4_hf.py`）
├── tests/                  # 核心与跨平台单元测试
├── MODEL_CARD.md           # HuggingFace Model Card（Fovea-3B-v0.2）
└── LICENSE                 # Apache-2.0
```

## 许可证与致谢

本项目基于 [Apache-2.0 协议](LICENSE) 开源。模型基于 [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) 微调；工具输出安全不变量与 `/v1/spotlight` 协议兼容设计受 [`can1357/oh-my-pi`](https://github.com/can1357/oh-my-pi) 启发。
