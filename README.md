<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img alt="RAGDoctor — 中文复杂文档 RAG 评测与管线选型工具" src="docs/assets/banner-light.svg" width="100%">
  </picture>

  <p>
    面向中文复杂 PDF（多栏报表、盖章扫描件、工程公式）的 RAG 对比测试、批量评测与生产接入工具。
  </p>

  <p>
    <a href="https://github.com/BenHarden13/ragdoctor/actions/workflows/ci.yml"><img src="https://github.com/BenHarden13/ragdoctor/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+"></a>
    <a href="tests/"><img src="https://img.shields.io/badge/Tests-Passed-1a7f37?logo=pytest&logoColor=white" alt="Tests Passed"></a>
    <a href="datasets/cdocrag-mini/README.md"><img src="https://img.shields.io/badge/Dataset-CDocRAG--mini_(CC--BY--4.0)-0969da" alt="CDocRAG-mini"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-57606a" alt="License: MIT"></a>
    <a href="https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html"><img src="https://img.shields.io/badge/在线预览-体检报告样例_↗-24292f" alt="Live Demo Report"></a>
  </p>

  <p>
    <b>简体中文</b> ·
    <a href="README_EN.md">English</a> ·
    <a href="https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html">在线查看报告样例 ↗</a> ·
    <a href="docs/GUIDE.md">方法论与设计说明</a> ·
    <a href="datasets/cdocrag-mini/README.md">测试数据集说明</a> ·
    <a href="SPEC.md">技术规格书</a>
  </p>
</div>

---

## 目录

- [快速上手：日常使用三步流程](#快速上手日常使用三步流程)
- [界面与报告实拍](#界面与报告实拍)
- [解决的核心问题](#解决的核心问题)
- [四条内置管线与实测数据](#四条内置管线与实测数据)
- [命令行工作流（批量自动化与 CI）](#命令行工作流批量自动化与-ci)
- [核心指标与工程细节](#核心指标与工程细节)
- [目录结构与开源协议](#目录结构与开源协议)

---

## 快速上手：日常使用三步流程

环境要求：Python `3.11+` 与 [`uv`](https://docs.astral.sh/uv/)（或直接使用仓库内的 [`Dockerfile`](Dockerfile)）。

```bash
git clone https://github.com/BenHarden13/ragdoctor.git
cd ragdoctor
uv sync
```

### 第 1 步：打开本地 Web 工作台

- **Windows 同事**：直接双击仓库根目录下的 [`start_studio.bat`](start_studio.bat)（首次运行会自动检查并安装依赖，随后自动打开浏览器）。
- **macOS / Linux 或命令行**：运行 `./start_studio.sh` 或：

```bash
uv run ragdoctor studio
```

### 第 2 步：导入文档与配置模型（全程网页操作，无需手改配置文件）

1. **配置 API Key（可选）**：若要测真实云端模型，在左侧点击 **「设置与环境」**，填入 `SILICONFLOW_API_KEY`（或 `DEEPSEEK_API_KEY`）点保存并测试连通；若暂未申请 Key，保持默认的 **「离线引擎」** 即可直接测试本地解析与检索链路。
2. **载入业务 PDF**：在 **「问答对比」** 页面，既可以直接**拖拽上传多份 PDF**（支持单文件随时删除），也可以点击 **「挂载本地目录」** 直接填入本机文件夹路径（例如 `D:\业务合同\2025`），无需拷贝大体积文档。

### 第 3 步：单题并排验证、批量跑分或接入接口

- **单题对比查证**：输入业务问题点击 **「运行对比」**，横向对比 `baseline`、`strong`、`visual`、`smart` 四条管线的回答、耗时与单问成本；点击卡片下方的页面缩略图可直接放大核对 **PDF 物理原页**，或一键复制对比 Markdown 发到讨论群。
- **自定义批量评测**：切到 **「批量评测」**，选择你的文档库，在文本框直接粘贴测试问题（每行一题，或按 `问题 | 参考答案 | 文件名.pdf#页码` 格式填写），即可生成完整体检报告并支持 **导出 Excel 可直接打开的 CSV 明细表**。
- **业务系统 HTTP 调用**：工作台运行时默认开放 `POST http://127.0.0.1:7860/api/v1/ask` 标准 JSON 接口，可直接从业务后端发起调用（请求示例见网页内 **「成本与接口」** 页）。

---

## 界面与报告实拍

### 1. 本地 Web 工作台（问答对比、文档挂载与原页核验）

<p align="center">
  <img src="docs/assets/studio-arena.png" width="99%" alt="RAGDoctor Studio 工作台界面">
</p>

### 2. 单文件体检报告（支持导出 CSV 明细、打印 PDF 与深浅色切换）

可离线双击打开（[点此在线预览完整报告样例 ↗](https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html)）：

<p align="center">
  <img src="docs/assets/report-dashboard.png" width="99%" alt="分域体检报告总览与能力雷达图">
</p>

<p align="center">
  <img src="docs/assets/report-tco-pareto.png" width="99%" alt="失败三分解、帕累托分布与生产成本测算">
</p>

<p align="center">
  <img src="docs/assets/report-badcase.png" width="99%" alt="按题多管线横向对比与错题归因">
</p>

### 3. 测试语料物理页形态示例

配套基准 [`datasets/cdocrag-mini/`](datasets/cdocrag-mini/README.md) 覆盖实际业务中最常见的三类复杂版面（多栏跨列报表、无文本层红头扫描件、含图像框工程公式）：

<p align="center">
  <img src="docs/assets/corpus-challenges.png" width="99%" alt="CDocRAG-mini 物理页样本对比">
</p>

---

## 解决的核心问题

企业落地中文 PDF 问答时，效果差通常不在聊天模型本身，而在上游文档处理链路：

- **多栏报表串行**：普通流式文本提取会把跨列财报的「产品名」与「金额」拆到相隔十几行，模型拿到错位上下文必然答错或拒答。
- **盖章扫描件漏检**：扫描批文和特种设备证书没有内嵌文字层，纯文本解析产出为空（`parse_loss = 100%`），怎么调向量模型或重排参数都无效。
- **全量上多模态太贵**：把几万页普通电子合同全部转图片喂给视觉大模型（VLM），建库与单问开销会暴涨数十倍。

> [!IMPORTANT]
> 常见评测库（RAGAS、DeepEval 等）只评估「已经检索出来的文本片段」，无法比较 PDF 解析器、切块器与跨模态视觉检索。RAGDoctor 直接以原始 `docs/*.pdf` 为输入，按统一物理页 `(doc, page)` 口径对不同管线做同场实测、失败分层归因与生产成本核算。

| 对比维度 | RAGAS / DeepEval | AutoRAG | RAGDoctor |
| :--- | :--- | :--- | :--- |
| **评测起点** | 已检索好的纯文本片段 | 纯文本块语料为主 | **原始 PDF 目录**（含跨列表格、无字扫描件、公式图） |
| **跨模态对齐** | 不支持图像页与文本块同场对比 | 仅限文本 | **1-Based 页级 `MaxP` 对齐**（文本块与页面 PNG 共用一套 `trec_eval` 指标） |
| **失败归因** | 仅输出总分 | 模块网格调参 | **严格恒等式拆解**：`1 − 正确率 = 解析丢失 + 排序丢失 + 命中仍答错` |
| **中文细节处理** | 英文优先，缺中文量纲规则 | 默认分词在中文 BM25 易失效 | **`jieba + CJK bigram` 分词** + **六条中文数值判分规则**（区分百分比与百分点） |
| **成本与统计检验** | 无人民币账本、无多重比较校正 | 仅记 Token 数 | **`list / billed / if_paid` 三口径成本** + **配对置换检验与 Holm 校正** |
| **团队使用方式** | 需写 Python 脚本且强依赖付费 Key | 命令行配置繁琐 | **自带本地 Web 工作台、支持无 Key 离线验证与 CSV 明细导出** |

---

## 四条内置管线与实测数据

<p align="center">
  <img src="docs/assets/architecture.svg" width="99%" alt="RAGDoctor 系统架构图">
</p>

系统采用可插拔注册表结构：`Pipeline = Parser → Chunker → (Embedder) + Retriever → (Reranker) → Generator`，所有预设配置位于 [`ragdoctor/configs/`](ragdoctor/configs/)：

| 管线名称 | 解析与切块 | 检索与重排 | 生成器 | 定位与适用文档 |
| :--- | :--- | :--- | :--- | :--- |
| **`baseline` (P1)** | `pymupdf` 纯文本 + `512` Token 滑窗 | `bge-m3` 稠密检索 (`faiss`) | `DeepSeek-V4-Flash` | 基础对照线，适合纯文字规章制度 |
| **`strong` (P2)** | `mineru`（未装自动回退免 GPU 几何表格 `pymupdf_struct`）+ 章节切块 | `bge-m3` + 中文 `BM25` (`hybrid_rrf`) + Rerank | `DeepSeek-V4-Flash` | 电子版多栏财务报表、采购台账、合同条款 |
| **`visual` (P3)** | `page_image` (`150 dpi` 整页 PNG) + 单页单元 | `vlm_page_embed` 或本地 `ColQwen2.5` (`maxsim`) | `Qwen3-VL-32B-Instruct` | 纯扫描历史档案、密集公式图纸 |
| **`smart` (P4)** | `smart_hybrid`（按页字符密度与光栅图尺寸自动分流） | 有字块直走文本向量，**仅无字扫描页按需调 VLM 摘要** + 混合重排 | `smart_router`（命中无图走文本模型，含图自动切 VLM） | **混合业务文档库默认推荐方案（兼顾准确率与成本）** |

### `CDocRAG-mini`（8 份 PDF · 39 页 · 40 题）实测对比

表中格式为 `nDCG@10 / 正确率`，`▲` 表示经桶内 Holm 多重比较校正后相对 `baseline` 统计显著领先（`p < 0.05`）：

| 参评管线 | 纯文本 (`n=10`) | 多栏表格 (`n=10`) | 盖章扫描件 (`n=10`) | 数学公式 (`n=10`) | 总体正确率 (`n=40`) | 出处引用 F1 | 单问标准成本 (`list`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline` (P1)** | 80 / **95%** | 59 / 0% | 0 / 0% | 66 / 60% | 39% | 18% | ¥0.0034 |
| **`strong` (P2)** | 100 / **95%** | **100 ▲** / **100%** | 0 / 0% | **100 ▲** / 60% | 64% | 75% | **¥0.0019** |
| **`visual` (P3)** | 100 / **95%** | **100 ▲** / **100%** | **100 ▲** / **80%** | **100 ▲** / **100%** | **94%** | **100%** | ¥0.0060 |
| **`smart` (P4)** | 100 / **95%** | **100 ▲** / **100%** | **100 ▲** / **80%** | **100 ▲** / **100%** | **94%** | **100%** | **¥0.0032** |

- **纯电子表格文档库**：直接选 `strong`（表格正确率 `100%`，且因 Rerank 缩减了上下文长度，单问成本仅 `¥0.0019`）。
- **含扫描件的混合文档库**：选 `smart`，在维持 `94%` 总体正确率与 `100%` 页码引用 F1 的同时，建库成本比全量 `visual` 低约 `74%`，单问成本低 `47%`。

---

## 命令行工作流（批量自动化与 CI）

除了使用 Web 工作台外，所有能力均可通过命令行在脚本或 CI 中自动化运行：

```bash
# 1. 环境依赖与 API 连通性自检
uv run ragdoctor doctor --ping

# 2. 从 PDF 目录自动合成带页码出处的测试集（含逐字引文页码反推 + Critic + Round-Trip 盲答质控）
uv run ragdoctor genqa --docs ./my_pdfs --out my_qa.jsonl

# 3. 批量运行多管线评测（内置内容哈希磁盘缓存、单题异常隔离与断点续跑）
uv run ragdoctor run --docs ./my_pdfs --qa my_qa.jsonl --pipelines baseline,strong,visual,smart --out runs/exp1

# 4. 生成终端报告、单文件 HTML 报告与 GitHub Markdown 汇总表
uv run ragdoctor report runs/exp1 --html runs/exp1/report.html --md runs/exp1/summary.md

# 5. 按业务文档规模与日问量测算首年预算，并导出推荐管线 YAML
uv run ragdoctor tco runs/exp1 --pages 50000 --daily-queries 1000 --export-yaml prod_pipeline.yaml
```

<details>
<summary><b>展开查看：全部 CLI 子命令列表与 Docker 运行方式</b></summary>

| 子命令 | 说明 | 示例 |
| :--- | :--- | :--- |
| `studio` | 启动本地 Web 工作台与 `POST /api/v1/ask` 接口服务 | `uv run ragdoctor studio --port 7860` |
| `demo` | 免 API Key 离线运行 `CDocRAG-mini` 四管线演示并生成报告 | `uv run ragdoctor demo --open` |
| `tco` | 测算存量/增量文档与日均问答量下的年度成本并导出配置 | `uv run ragdoctor tco --pages 50000 --daily-queries 1000` |
| `chat` | 终端交互问答（支持 `/switch` 实时切换管线重跑同一题） | `uv run ragdoctor chat --docs ./my_pdfs --pipeline smart` |
| `ask` | 单次命令行提问并输出命中页码、Token 与耗时 | `uv run ragdoctor ask "问题" --docs examples --pipeline strong` |
| `genqa` | 从 PDF 自动合成并质控页级出处测试集 | `uv run ragdoctor genqa --docs ./my_pdfs --out qa.jsonl` |
| `run` | 执行多管线批量评测并归档 `manifest.json` | `uv run ragdoctor run --docs ./my_pdfs --qa qa.jsonl` |
| `report` | 输出终端报表、单文件 HTML 报告与 Markdown 摘要 | `uv run ragdoctor report runs/exp1 --html report.html` |
| `rejudge` | 免重跑管线索引，更换 Judge 模型重新对已有结果打分 | `uv run ragdoctor rejudge runs/exp1 --judge-config judge.yaml` |
| `compare` | 对比两次实验（如改切块参数前后）的配对统计显著性与成本变化 | `uv run ragdoctor compare runs/exp_v1 runs/exp_v2 --metric correctness` |
| `recost` | 离线切换 `list / billed / if_paid` 口径重算成本 | `uv run ragdoctor recost runs/exp1 --basis if_paid` |
| `agree` | 导出盲标表并计算人工与 Judge 的加权一致率 QWK κ | `uv run ragdoctor agree runs/exp1 --sample 30 --out ann.jsonl` |
| `doctor` | 检查本地依赖、分词器缓存与 API Key 状态 | `uv run ragdoctor doctor --ping` |

使用 Docker 运行：

```bash
docker build -t ragdoctor:latest .
docker run --rm -p 7860:7860 -v "${PWD}/runs:/app/runs" ragdoctor:latest studio --host 0.0.0.0 --no-open
```

</details>

---

## 核心指标与工程细节

详细定义与推导见 **[docs/GUIDE.md](docs/GUIDE.md)**：

1. **物理页 `(doc, page)` 对齐**：文本块按 `MaxP` 首次出现次序映射为页序列，截断 `@k` 严格按页计数（避免调大 `chunk_size` 人为虚增召回率），检索指标与 `pytrec_eval` 逐位对齐。
2. **出处页码引用准确率（`Citation F1`）与幻觉页码拦截**：自动解析回答末尾引用的文档名与页码，对照标准证据页计算精确率、召回率与 F1，并检测指向不存在页码的幻觉引用。
3. **跨家族独立裁判（SPEC J12）与不可回答题校准**：默认裁判模型 `zai-org/GLM-5.3` 与生成模型（DeepSeek / Qwen-VL）严格跨厂商跨家族，避免同族模型以相同方式读串跨页表格；支持无依据拒答题零成本规则判定。
4. **全链路缓存与可复算账本**：PDF 结构化解析结果、Embedding 与生成响应均按内容哈希落盘缓存；缓存命中时自动回填冷启动 Token 用量，确保标准成本始终反映真实投产单价。

运行全套离线测试（无需联网与 API Key）：

```bash
uv run pytest -q
```

---

## 目录结构与开源协议

```text
ragdoctor/
├── start_studio.bat / .sh   # Windows 双击启动脚本 / macOS & Linux 一键启动脚本
├── ragdoctor/
│   ├── studio.py            # 本地 Web 工作台（文档挂载、密钥配置、对比测试、批量评测、/api/v1/ask 接口）
│   ├── cli.py               # 命令行入口
│   ├── pipeline.py          # 组件注册表与索引/问答编排
│   ├── configs/             # baseline / strong / visual / smart 管线预设、judge 配置与价格表
│   ├── parsers/             # pymupdf / pymupdf_struct / mineru / page_image / smart_hybrid
│   ├── chunkers/            # fixed_window / by_heading / by_page / smart_hybrid
│   ├── embedders/           # api_embed / local_ngram / colqwen / vlm_page_embed / hybrid_multimodal
│   ├── retrievers/          # dense (FAISS) / bm25 (jieba + CJK bigram) / hybrid_rrf / maxsim
│   ├── rerankers/           # api_rerank / llm_rerank
│   ├── generators/          # deepseek / vlm / smart_router
│   ├── eval/                # 检索指标、出处引用 F1、Judge 与忠实度、成本核算、TCO 测算与配对检验
│   ├── genqa/               # 测试集自动合成与多级过滤质控
│   └── report/              # 终端报告、Markdown 导出与单文件 HTML 报告（支持导出 CSV 明细）
├── datasets/cdocrag-mini/   # 8 份多页复杂中文 PDF（39 页）+ 40 道分域标注题
├── examples/                # 轻量示例 PDF 与单聊天接口混合管线配置示例
├── docs/                    # 设计说明文档与界面截图
└── tests/                   # 全离线单元与端到端契约测试
```

代码基于 [MIT License](LICENSE) 开源；配套数据集 [`datasets/cdocrag-mini/`](datasets/cdocrag-mini/README.md) 基于 **CC-BY-4.0** 协议公开。
