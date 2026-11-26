<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img alt="RAGDoctor — 面向中文复杂文档的端到端 RAG 评测基准与管线选型系统" src="docs/assets/banner-light.svg" width="100%">
  </picture>

  <p>
    <em>把原始复杂 PDF 与问题丢进来，自动跑通多条异构 RAG 管线，用统计检验与三层失败归因输出可复算的「管线体检报告」。</em>
  </p>

  <p>
    <a href="https://github.com/BenHarden13/ragdoctor/actions/workflows/ci.yml"><img src="https://github.com/BenHarden13/ragdoctor/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+"></a>
    <a href="tests/"><img src="https://img.shields.io/badge/Offline_Tests-625_Passed-15803d?logo=pytest&logoColor=white" alt="625 Offline Tests Passed"></a>
    <a href="datasets/cdocrag-mini/README.md"><img src="https://img.shields.io/badge/Dataset-CDocRAG--mini_(CC--BY--4.0)-7c3aed" alt="CDocRAG-mini"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-f59e0b" alt="License: MIT"></a>
    <a href="https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html"><img src="https://img.shields.io/badge/Live_Demo-在线交互看板_↗-0f6ea8" alt="Live Demo Report"></a>
  </p>

  <p>
    <b>简体中文</b> ·
    <a href="README_EN.md">English</a> ·
    <a href="https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html">在线体检报告预览 ↗</a> ·
    <a href="docs/GUIDE.md">方法论与设计指南</a> ·
    <a href="datasets/cdocrag-mini/README.md">CDocRAG-mini 数据集</a> ·
    <a href="SPEC.md">系统规格书</a>
  </p>
</div>

---

## 📑 目录

- [效果实拍：一眼看懂 RAGDoctor](#-效果实拍一眼看懂-ragdoctor)
- [为什么需要 RAGDoctor？](#-为什么需要-ragdoctor)
- [30 秒零门槛上手（免 API Key / 免 GPU）](#-30-秒零门槛上手免-api-key--免-gpu)
- [CDocRAG-mini 四域微基准实测榜单](#-cdocrag-mini-四域微基准实测榜单)
- [系统架构与四条内置管线](#-系统架构与四条内置管线)
- [用你自己的 PDF 跑真实选型](#-用你自己的-pdf-跑真实选型)
- [核心方法论与工程纪律](#-核心方法论与工程纪律)
- [仓库结构与开源协议](#-仓库结构与开源协议)

---

## 🎬 效果实拍：一眼看懂 RAGDoctor

### 1. 本地可视化产品工作台与生产级 API（`ragdoctor studio`）

一行 `uv run ragdoctor studio` 即刻在浏览器打开零外部 CDN 依赖的 **RAGDoctor Studio**——支持拖拽上传自有 PDF、一键勾选 `P1~P4` 四条管线同台竞技、实时渲染 **PDF 物理原页缩略图与放大灯箱核验**、企业 TCO 投产精算，并同时挂载标准 `POST /api/v1/ask` 生产问答微服务：

<p align="center">
  <img src="docs/assets/studio-arena.png" width="99%" alt="RAGDoctor Studio 本地可视化产品工作台与多管线实时竞技场">
</p>

### 2. 旗舰级单文件诊断看板（五维能力雷达 / 帕累托甜点区 / 企业 TCO 滑块 / Badcase 诊断台）

每次评测自动产出支持**深浅色无缝切换**的单文件交互式看板（👉 **[点击直接在线体验 `runs/demo_report.html` ↗](https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html)**），不仅完成「病因归因」，还直接开出最优落地处方与首月预算测算：

<p align="center">
  <img src="docs/assets/report-dashboard.png" width="99%" alt="RAGDoctor 旗舰交互式诊断看板与五维能力雷达图">
</p>

<p align="center">
  <img src="docs/assets/report-tco-pareto.png" width="99%" alt="失败三分解处方签、帕累托前沿甜点区与企业 TCO 预算测算器">
</p>

<p align="center">
  <img src="docs/assets/report-badcase.png" width="99%" alt="四管线按题横向对比与页码引用胶囊高亮诊断台">
</p>

### 3. 真实复杂中文 PDF 物理页实拍与终端热切换演示

配套微基准 [`datasets/cdocrag-mini/`](datasets/cdocrag-mini/README.md) 覆盖企业知识库最易翻车的四类真实物理页面，配合 CLI 一键跑分与 `/switch` 热切换问答：

<p align="center">
  <img src="docs/assets/corpus-challenges.png" width="99%" alt="CDocRAG-mini 复杂中文 PDF 物理页实拍与管线对比">
</p>

<p align="center">
  <img src="docs/assets/terminal-demo.svg" width="99%" alt="RAGDoctor CLI 动态评测与热切换问答演示">
</p>

---

## 💡 为什么需要 RAGDoctor？

做企业中文文档 RAG 时，团队最常争论的往往不是「换哪个聊天大模型」，而是上游管线选型：

- 多栏财务报表和采购台账，直接抽文本还是上结构化解析（`MinerU` / 几何表格）？
- 中文专业编号与条款检索，纯稠密向量够不够，加 `jieba + CJK bigram BM25` 和 Rerank 到底提升多少点？
- 档案室里的无文本层红头盖章扫描件和论文里的光栅公式框，调检索参数有用吗，还是必须切视觉看图管线？

> [!IMPORTANT]
> 主流评测框架（如 RAGAS、DeepEval、TruLens）的输入是**「已经跑出来的检索片段与答案」**——PDF 解析器、切块策略与跨模态页面检索全部在它们的评测边界之外。**RAGDoctor 不是又一个问答套壳框架，而是从原始 `docs/*.pdf` 出发的端到端对照实验室。**

| 对比维度 | RAGAS / DeepEval | AutoRAG | RAGDoctor（本项目） |
| :--- | :--- | :--- | :--- |
| **评测起点** | 已检索好的纯文本片段 | 以纯文本块语料为主 | **原始复杂 PDF 目录**（含跨列表格、无字层扫描件、公式框） |
| **跨模态统一指标** | 不支持图像页与文本块同场可比 | 不支持视觉管线对齐 | **1-Based 页级 `MaxP` 对齐**（文本块与整页 PNG 共用一套 `trec_eval` 指标） |
| **失败归因深度** | 仅给最终总分，难以定位改哪层 | 网格搜索调参 | **互斥完备三分解**：`1 − 正确率 ≡ 解析丢失 + 排序丢失 + 命中仍答错` |
| **中文垂直适配** | 英文优先，缺中文量纲校验 | 默认分词在中文 BM25 易失效 | **中文 `jieba + CJK bigram` 分词** + **Judge 六条中文数值规则**（百分比 ≠ 百分点） |
| **成本与统计纪律** | 无生产账本、无多重比较校正 | 仅统计 Token 数量 | **`list / billed / if_paid` 三口径人民币账本** + **配对置换检验与 Holm 校正** |
| **开箱体验门槛** | 必须先配齐付费 API Key | 依赖重、配置繁琐 | **`ragdoctor demo` 零 Key 5 秒跑通三管线完整看板** |

---

## 🚀 30 秒零门槛上手（免 API Key / 免 GPU）

> [!TIP]
> 即使手头**没有任何大模型 API Key 或账户余额为 0**，也能在本地 CPU 上 5 秒跑完真实 PDF 解析、切块、向量/BM25/MaxSim 检索、置换检验并打开交互式网页看板。

### 安装依赖

环境要求：Python `3.11+` 与 [`uv`](https://docs.astral.sh/uv/)（或使用仓库根目录提供的 [`Dockerfile`](Dockerfile)）。

```bash
git clone https://github.com/BenHarden13/ragdoctor.git
cd ragdoctor
uv sync
```

### 四种即刻体验方式

```bash
# 方式 1（产品级交互工作台 · 最推荐）：启动本地可视化 Web Studio（含多管线竞技场、拖拽传 PDF、原页灯箱与 API 服务）
uv run ragdoctor studio

# 方式 2：5 秒跑通 CDocRAG-mini 四域 40 题四管线基准，并自动打开旗舰版单文件体检看板
uv run ragdoctor demo --open

# 方式 3：企业投产 TCO 预算测算与最优管线配置一键导出（支持自定义页数与日问量）
uv run ragdoctor tco --pages 50000 --daily-queries 1000 --export-yaml prod_smart.yaml

# 方式 4：进入终端连续问答台或新手数字向导
uv run ragdoctor chat --offline
uv run ragdoctor quickstart
```

<details>
<summary><b>📋 点击展开：查看 <code>uv run ragdoctor demo</code> 真实终端体检表输出</b></summary>

```text
RAGDoctor 分域体检报告 · runs/demo

nDCG@10 ★
 指标        管线       纯文本 n=10   表格 n=10     扫描件 n=10    公式 n=10     总体 n=40
 ─────────────────────────────────────────────────────────────────────────────────────────
 nDCG@10 ★   baseline            80          59               0          66            51
 nDCG@10 ★   strong        100 ≈+20    100 ▲+41          0 ≈+0     100 ▲+34       75 ▲+24
 nDCG@10 ★   visual        100 ≈+20    100 ▲+41       100 ▲+100    100 ▲+34      100 ▲+49

失败归因三分解（总体）
 管线       正确率   解析丢失   排序丢失   命中答错   可执行诊断建议
 ─────────────────────────────────────────────────────────────────────────────
 baseline     39%        25%        0%        36%   优先：改 Prompt/升级生成模型
 strong       64%        25%        0%        11%   优先：换结构化/视觉解析
 visual       94%         0%        0%         6%   优先：改 Prompt/升级生成模型

【结论】
· [纯文本] 各管线未见显著差异（n=10，当前样本量只能检出 12 个点以上的差距）
· [表格] strong 领先 baseline 41 个点（ndcg@10，n=10，p=0.002）
· [扫描件] visual 领先 baseline 100 个点（ndcg@10，n=10，p=0.002）
· [公式] strong 领先 baseline 34 个点（ndcg@10，n=10，p=0.008）
```

</details>

---

## 📊 CDocRAG-mini 四域微基准实测榜单

配套数据集 [`datasets/cdocrag-mini/`](datasets/cdocrag-mini/README.md) 含 **8 份多页中文复杂 PDF（39 页）+ 40 道人工校验页级出处题**，四个文档分域各 10 题（均满足 `MIN_BUCKET_N = 10` 显著性检验门槛）。表中格式为 `nDCG@10 / 正确率`，`▲` 表示经桶内 Holm 多重比较校正后相对 `baseline` 统计显著领先（`p < 0.05`）：

| 参评管线 | 纯文本 (`n=10`) | 多栏表格 (`n=10`) | 盖章扫描件 (`n=10`) | 数学公式 (`n=10`) | 总体正确率 (`n=40`) | 出处引用 F1 | 单问成本 (`list`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline` (P1)** | 80 / **95%** | 59 / 0% | 0 / 0% | 66 / 60% | 39% | 18% | ¥0.0034 |
| **`strong` (P2)** | 100 / **95%** | **100 ▲** / **100%** | 0 / 0% | **100 ▲** / 60% | 64% | 75% | **¥0.0019** |
| **`visual` (P3)** | 100 / **95%** | **100 ▲** / **100%** | **100 ▲** / **80%** | **100 ▲** / **100%** | **94%** | **100%** | ¥0.0060 |
| **`smart` (P4 · 推荐处方)** | 100 / **95%** | **100 ▲** / **100%** | **100 ▲** / **80%** | **100 ▲** / **100%** | **94%** | **100%** | **¥0.0032** |

### 从「诊断病因」到「开药落地」的四条生产结论

1. **纯文本规章制度**：四条管线正确率同为 `95%`，但 `baseline` 的 512 Token 滑窗跨页导致页码引用漂移（出处引用 F1 仅 `50%`），按标题切块的 `strong` / `smart` 引用准确率达 **`100%`**。
2. **多栏财报与采购台账**：P1 流式抽文本将产品名与金额拆散导致 `0%`；**P2 `strong`** 还原 `列 | 值` 同行结构并经 Rerank 浓缩上下文，正确率 **`100%`** 且单问成本低至 **`¥0.0019`**（纯电子报表库首选）。
3. **无文本层盖章扫描件与光栅公式**：纯文本与结构化管线在无字扫描页上 `parse_loss = 100%`；全量视觉管线 **P3 `visual`** 虽能取得 `94%` 总体正确率，但把所有普通文本页也送去跑 VLM，建库成本高达 `¥1.84/千页`。
4. **混合企业文档库的终极落地方案（P4 `smart` 自适应路由）**：逐页检测字符密度与嵌入图像信号，电子文本/表格页走零 GPU 结构化快路，**仅对扫描页与光栅公式页按需触发视觉渲染与 VLM 作答**——在保持 **`94%` 总体正确率、`100%` 引用 F1、`0%` 解析丢失**的同时，**建库成本直降 74%，单问成本比全量视觉省 47%（甚至比 `baseline` 还便宜）**。

---

## 🧩 系统架构与四条内置管线

<p align="center">
  <img src="docs/assets/architecture.svg" width="99%" alt="RAGDoctor 端到端评测架构图">
</p>

全系统基于可插拔组件注册表构建：`Pipeline = Parser → Chunker → (Embedder) + Retriever → (Reranker) → Generator`。每条管线均由一份声明式 YAML 定义（见 [`ragdoctor/configs/`](ragdoctor/configs/)）：

| 内置管线 | 解析器 `Parser` | 切块器 `Chunker` | 检索与重排 `Retriever + Reranker` | 生成器 `Generator` | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P1 `baseline`** | `pymupdf` 纯文本流 | `fixed_window` (`512` Token) | `bge-m3` 稠密向量 (`faiss`) | `DeepSeek-V4-Flash` | 低成本对照组，检验纯文本下限 |
| **P2 `strong`** | `mineru`（未安装时自动回退免 GPU 几何表格 `pymupdf_struct`） | `by_heading` 章节切块（续块重复标题锚点） | `bge-m3` + 中文 `jieba / bigram BM25` (`hybrid_rrf`) + `bge-reranker-v2-m3` | `DeepSeek-V4-Flash` | 纯电子版多栏跨列财报、合同条款 |
| **P3 `visual`** | `page_image` (`150 dpi` PNG 缓存) | `by_page` 单页图像单元 | 云端视觉页索引 `vlm_page_embed` 或本地 GPU `ColQwen2.5` (`maxsim`) | `Qwen3-VL-32B-Instruct` 看原图作答 | 纯扫描档案室历史卷宗、复杂公式集 |
| **P4 `smart` ★** | `smart_hybrid`（按页字符密度与光栅图尺寸自动分流） | `smart_hybrid`（文本章节块 + 扫描单页块） | `hybrid_multimodal`（仅扫描页按需 VLM 转写）+ `hybrid_rrf` + Rerank | `smart_router`（无图走 Flash，含图自动升级 VLM） | **真实企业混合文档库生产主力（兼顾高效果与低 TCO）** |

> [!NOTE]
> **跨家族独立裁判铁律（SPEC J12）**：默认裁判模型配置为智谱系 `zai-org/GLM-5.3`（[`ragdoctor/configs/judge.yaml`](ragdoctor/configs/judge.yaml)），与 P1/P2 的 DeepSeek 系及 P3 的 Qwen-VL 系**严格跨厂商、跨模型家族**，从根源上避免同族模型以相同方式读串同一张跨页表格而系统性虚高得分。CLI 在开跑前强制做机器校验，同名直接拒跑、同家族显式告警。

<details>
<summary><b>🧩 点击展开：查看如何用 20 行 YAML 自定义一条新管线（无需改代码）</b></summary>

下面示例（[`examples/opencode-hybrid.yaml`](examples/opencode-hybrid.yaml)）展示了在**只有一个 Chat 接口 Key（无 `/embeddings` 与 `/rerank` 端点）**时，如何组合本地 CPU 特征哈希向量 + 中文 BM25 RRF + Chat Listwise 重排：

```yaml
name: opencode-hybrid
parser:
  type: pymupdf_struct
chunker:
  type: by_heading
  params: {max_tokens: 800}
embedder:
  type: local_ngram
  params: {dim: 512}
retriever:
  type: hybrid_rrf
  params: {top_k: 15, rrf_k: 60}
reranker:
  type: llm_rerank
  params:
    model: glm-5
    base_url: https://opencode.ai/zen/go/v1
    api_key_env: OPENCODE_API_KEY
    top_n: 5
generator:
  type: deepseek
  params:
    model: glm-5
    base_url: https://opencode.ai/zen/go/v1
    api_key_env: OPENCODE_API_KEY
```

</details>

---

## 🔧 用你自己的 PDF 跑真实选型

### 第 1 步：配置环境变量并执行连通性体检

将 `.env.example` 复制为 `.env`，填入 [SiliconFlow](https://cloud.siliconflow.cn) 的 API Key（一个 Key 即可同时驱动向量、重排、生成、视觉与跨家族裁判）：

```ini
SILICONFLOW_API_KEY=sk-your-api-key
```

运行内置医生命令实测依赖、本地 Tokenizer 缓存、密钥有效性及账户余额状态（可自动识别 `HTTP 401` 失效或 `HTTP 402` 零余额）：

```bash
uv run ragdoctor doctor --ping
```

> [!TIP]
> 如果你只有 DeepSeek 官方或 OpenCode 等**纯对话接口 Key**（不提供向量与重排端点），直接传 `--pipeline examples/opencode-hybrid.yaml` 即可零 Embedding Key 跑通完整混合检索管线。

### 第 2 步：四条命令完成业务文档评测闭环

```bash
# ① 还没有测试集？从 PDF 目录自动合成带页码出处的 QA（含逐字引文反推页码 + Critic + Round-Trip 盲答质控）
uv run ragdoctor genqa --docs ./my_pdfs --out my_qa.jsonl

# ② 同一批文档跑多管线对照实验（内置内容哈希磁盘缓存 + 单题失败隔离 + Ctrl-C 断点续跑）
uv run ragdoctor run --docs ./my_pdfs --qa my_qa.jsonl --pipelines baseline,strong,visual --out runs/exp1

# ③ 渲染终端体检表并导出零 CDN 单文件交互式 HTML 与 GitHub Markdown 报告
uv run ragdoctor report runs/exp1 --html runs/exp1/report.html --md runs/exp1/summary.md

# ④ 选定最优管线后，直接进入连续问答台或执行单次溯源提问
uv run ragdoctor chat --docs ./my_pdfs --pipeline strong
uv run ragdoctor ask "2024 年公司研发费用同比增长多少？" --docs examples --pipeline strong
```

<details>
<summary><b>🧰 点击展开：完整 CLI 子命令速查表与 Docker 容器运行方式</b></summary>

| 子命令 | 核心用途 | 示例命令 |
| :--- | :--- | :--- |
| `studio` | **启动本地交互式 Web Studio 工作台与 `/api/v1/ask` 生产服务** | `uv run ragdoctor studio` |
| `tco` | **企业生产投产 TCO 预算精算与最优管线 YAML 导出** | `uv run ragdoctor tco --pages 50000 --export-yaml prod.yaml` |
| `quickstart` | 交互式数字菜单向导（免记参数） | `uv run ragdoctor quickstart` |
| `demo` | 零 Key 跑通 `CDocRAG-mini` 四域 40 题三管线演示 | `uv run ragdoctor demo --open` |
| `doctor` | 环境依赖、缓存资产与 API 连通性诊断 | `uv run ragdoctor doctor --ping` |
| `chat` | 索引一次、支持 `/switch` 热切换管线的交互问答台 | `uv run ragdoctor chat --docs ./my_pdfs` |
| `ask` | 单次文档问答并打印命中页码、Token 与阶段耗时 | `uv run ragdoctor ask "问题" --docs examples` |
| `genqa` | 从 PDF 目录合成并质控页级出处测试集 | `uv run ragdoctor genqa --docs ./my_pdfs --out qa.jsonl` |
| `run` | 执行多管线端到端评测并归档 `manifest.json` | `uv run ragdoctor run --docs ./my_pdfs --qa qa.jsonl` |
| `report` | 输出终端体检表、单文件 HTML 与 GFM Markdown 报告 | `uv run ragdoctor report runs/exp1 --html report.html --md summary.md` |
| `rejudge` | **免重跑管线与索引**，换新 Judge 离线重评已有实验 | `uv run ragdoctor rejudge runs/exp1 --judge-config my_judge.yaml` |
| `compare` | **跨实验配对回归检验**（对比改参数前后的显著性与成本差） | `uv run ragdoctor compare runs/exp_v1 runs/exp_v2 --metric correctness` |
| `recost` | 离线切换 `list / billed / if_paid` 三种口径复算成本 | `uv run ragdoctor recost runs/exp1 --basis if_paid` |
| `agree` | 导出无锚定盲标表并计算人机一致率 QWK κ 与置信区间 | `uv run ragdoctor agree runs/exp1 --sample 30 --out ann.jsonl` |

使用 Docker 一键运行演示并导出报告到宿主机 `runs/` 目录：

```bash
docker build -t ragdoctor:1.0 .
docker run --rm -v "${PWD}/runs:/app/runs" ragdoctor:1.0 demo
```

</details>

---

## 🔬 核心方法论与工程纪律

完整数学推导、反例手算与文献依据详见 **[docs/GUIDE.md](docs/GUIDE.md)**：

1. **以物理页 `(doc, page)` 为唯一跨模态对齐单位**：文本块检索结果按 `MaxP`（首次出现排名）展开为有序页集合，且截断 `@k` 严格数页不数块——彻底堵死「把 `chunk_size` 调大就能让 Recall@5 机械虚涨」的消融漏洞，全部检索指标黄金值与 `pytrec_eval` 逐位钉死。
2. **互斥完备的失败三分解恒等式**：严格满足 `1 − Correctness ≡ parse_loss + rank_loss + prl`（单测逐桶校验浮点误差 `< 1e-9`），将笼统的准确率差距直接映射为「换解析器」「加混合重排」或「改生成 Prompt」。
3. **防幻觉与防锚定的中文 Judge + 零成本引用与拒答校准**：输出空间收敛为四档枚举（`CORRECT / PARTIAL / INCORRECT / ABSTAIN`），JSON 字段顺序强制 `reason → missing_points → label`；内置六条中文数值硬规则、不可回答题（Negative Rejection）零成本拒答校准，以及 ALCE 风格**出处页码引用准确率（`Citation Precision / Recall / F1` + 幽灵页码检测）**。
4. **诚实可复算的生产成本账本**：价格表键强制带平台前缀 `provider:model`；本地磁盘缓存命中时自动回填冷启动 Token 用量，确保 `list` 标准成本始终反映「真实上生产的单问与千页单价」，缺失定价显式报 `?` 绝不静默计 0 元。
5. **全链路内容哈希缓存与高性能工程实现**：缓存覆盖 PDF 结构化解析结果（`ParsedDocCache`）、Embedding 与 LLM/Judge 响应；并发问答共享 HTTP Keep-Alive 连接池，后期交互 `MaxSim` 采用 3D 连续张量单次 BLAS 矩阵检索，配对置换与 Bootstrap 置信区间全向量化计算。
6. **625 项全离线确定性测试**：基于 `httpx.MockTransport` 网络桩与 Prompt 冻结哈希契约测试，无需联网即可验证全部评测数学、续跑去重、`smart` 自适应路由、`studio` 微服务与异常隔离逻辑：

```bash
uv run pytest -q
```

---

## 📦 仓库结构与开源协议

```text
ragdoctor/
├── ragdoctor/
│   ├── cli.py               # Typer CLI（studio / tco / quickstart / demo / chat / doctor / ask / genqa / run / report / rejudge / compare / recost / agree）
│   ├── studio.py            # 零外部依赖本地 Web 产品工作台 SPA + 实时 PDF 原页渲染 + POST /api/v1/ask 生产微服务
│   ├── pipeline.py          # 可插拔组件注册表、解析结果缓存与跨模态索引/问答编排
│   ├── core/                # 1-Based 页对齐 Schema、YAML 配置校验、内容哈希 DiskCache、安全环境变量加载
│   ├── configs/             # baseline / strong / visual 管线预设、跨家族 judge 配置、阶梯价格表
│   ├── parsers/             # pymupdf / pymupdf_struct（免 GPU 几何表格）/ mineru（兼容 2.5–4.x）/ page_image
│   ├── chunkers/            # fixed_window（精确字符偏移）/ by_heading（章节续块标题锚点）/ by_page
│   ├── embedders/           # api_embed / local_ngram（零 Key 本地哈希向量）/ colqwen & vlm_page_embed
│   ├── retrievers/          # dense (FAISS) / bm25 (jieba + CJK bigram) / hybrid_rrf / 3D 向量化 maxsim
│   ├── rerankers/           # api_rerank (/rerank) / llm_rerank (Chat Listwise RankGPT)
│   ├── generators/          # deepseek (Keep-Alive 连接池复用) / vlm (内存图像哈希与 Base64 缓存)
│   ├── eval/                # 页级检索指标、出处引用 F1、跨家族 Judge 与忠实度、三口径成本、向量化置换检验
│   ├── genqa/               # 页窗口二维配额出题 + 规则过滤 + 引文反推页码 + Critic + Round-Trip 盲答质控
│   └── report/              # Rich 终端体检表 + GFM Markdown 导出 + 零 CDN 单文件交互式 HTML 看板
├── datasets/cdocrag-mini/   # 8 份多页中文复杂 PDF（39 页）+ 40 道四域标注 QA + 可复现生成脚本
├── examples/                # 5 份轻量示例 PDF + 单 Chat Key 混合检索自定义 YAML 示例
├── docs/                    # 方法论详解 GUIDE.md、M2 设计决策文档与实测展示资产
├── tests/                   # 625 项全离线单元与端到端契约测试
└── Dockerfile               # 开箱即跑容器镜像构建文件
```

### 引用格式（Citation）

如果本项目或 `CDocRAG-mini` 数据集对你的研究、技术选型或工程实践有帮助，欢迎引用或点亮 Star：

```bibtex
@software{ragdoctor2026,
  title   = {RAGDoctor: Page-Aligned Cross-Modal Benchmark and Pipeline Selector for Complex Chinese PDFs},
  author  = {RAGDoctor Contributors},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/BenHarden13/ragdoctor}
}
```

### 开源协议

本项目代码基于 [MIT License](LICENSE) 开源；配套数据集 [`datasets/cdocrag-mini/`](datasets/cdocrag-mini/README.md) 基于 **CC-BY-4.0** 协议公开。
