<div align="center">

# 🩺 RAGDoctor

**面向中文复杂文档（多栏表格 / 盖章扫描件 / 数学公式）的端到端 RAG 评测基准与管线选型系统**

*把你的 PDF 和问题丢进来，自动跑通多条异构 RAG 管线，输出一份交互式「体检报告」——用统计检验与三层归因告诉你：哪条管线最适合这批文档、输在哪个环节、上生产每千页和每问要花多少钱。*

[![CI](https://github.com/BenHarden13/ragdoctor/actions/workflows/ci.yml/badge.svg)](https://github.com/BenHarden13/ragdoctor/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Offline Tests](https://img.shields.io/badge/Offline%20Tests-610%20Passed-15803d)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b)](LICENSE)
[![Live Demo Report](https://img.shields.io/badge/在线交互看板-点击免装预览%20↗-0f6ea8)](https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html)

**简体中文 · [English](README_EN.md) · [在线点开体检报告 ↗](https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html) · [深度设计指南](docs/GUIDE.md) · [系统规格书](SPEC.md) · [CDocRAG-mini 数据集](datasets/cdocrag-mini/README.md)**

</div>

---

## ✨ 一眼看懂：RAGDoctor 解决什么痛点？

几乎所有做企业文档 RAG 的团队都在靠玄学拍脑袋：
> *「chunk 切 512 还是按章节切？上重型版面解析（MinerU）到底值不值？要不要加中文 BM25 混合检索和 Rerank？遇到不带文字层的盖章扫描件怎么办？」*

主流评测库（RAGAS / DeepEval / TruLens）只评**「已经跑出来的文本输出」**——解析器、切块器、混合检索与多模态看图全在它们的视野之外。**RAGDoctor 不是又一个套壳问答框架，而是从原始 `docs/*.pdf` 出发的端到端选型实验室**：

<p align="center">
  <img src="docs/assets/report-overview.svg" width="99%" alt="RAGDoctor 交互式体检看板总览"/>
</p>

<p align="center">
  <img src="docs/assets/report-sbs.svg" width="99%" alt="按题多管线横向对比与失败归因诊断台"/>
</p>

| 对比维度 | RAGAS / DeepEval | AutoRAG | **RAGDoctor（本项目）** |
|---|---|---|---|
| **评测起点** | 已检索好的文本片段 | 以纯文本语料为主 | **直接吃原始复杂 PDF**（含扫描页、跨列财报、公式框） |
| **跨模态统一指标** | 不支持图像页与文本块同场对比 | 不支持视觉管线对齐 | **1-Based 页级 MaxP 对齐**（chunk 与整页 PNG 共用一套 `trec_eval` 指标） |
| **失败归因深度** | 仅给最终总分，不知改哪一层 | 模块网格搜索 | **严格恒等式三分解**：`1 − 正确率 ≡ 解析丢失 + 排序丢失 + 命中仍答错` |
| **中文垂直痛点** | 英文优先，无中文量纲校验 | 通用分词，中文 BM25 易失效 | **中文 `jieba+CJK bigram` 分词** + **Judge 六条中文数值铁律**（百分比 ≠ 百分点） |
| **成本与统计纪律** | 无生产成本核算、无多重比较校正 | 仅记 Token 数 | **`list/billed/if_paid` 三口径人民币账本** + **配对置换检验 & Holm 校正** |
| **零门槛开箱体验** | 必须先配齐付费 API Key | 配置繁琐、依赖重 | **`ragdoctor demo` / `chat --offline` 零 Key 5 秒跑通三管线完整看板** |

---

## 🚀 30 秒零门槛体验（无需任何 API Key / 无需 GPU）

即使你手头**没有任何大模型 API Key 或账户余额为 0**，克隆仓库后也能在 30 秒内完整体验三条管线在 40 道中文复杂文档题上的真实解析、检索、统计检验与交互式诊断看板：

```bash
git clone https://github.com/BenHarden13/ragdoctor.git
cd ragdoctor
uv sync
```

任选以下 **3 种交互姿势**之一开玩：

### 方式 1：新手引导向导（免记任何参数 · 最推荐）
```bash
uv run ragdoctor quickstart
```
> 弹出交互式数字菜单：一键生成网页看板、进入多管线问答台、检测 API 密钥与账户余额、生成命令模板。

### 方式 2：5 秒跑通四域 40 题三管线基准并自动打开网页报告
```bash
uv run ragdoctor demo --open
```
> 自动在 `CDocRAG-mini`（8 份多页复杂 PDF、38 页、40 题）上真实执行 `baseline` / `strong` / `visual` 的解析、切块、索引与置换检验，在终端输出分域体检表并在浏览器打开单文件交互式报告 [`runs/demo_report.html`](runs/demo_report.html)（也可直接[在线点此免装预览 ↗](https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html)）。

### 方式 3：交互式连续问答台 REPL（索引一次，实时 `/switch` 热切换管线对比！）
```bash
uv run ragdoctor chat --offline
```
> 在终端内连续提问，随时输入 `/switch baseline`、`/switch strong`、`/switch visual` 切换管线并用 `/retry` 重跑同一道表格题或扫描件题，亲眼看到不同管线的命中页码（`/hits`）与提取差异！

---

## 🏗️ 系统架构与三条故事线管线

<p align="center">
  <img src="docs/assets/architecture.svg" width="99%" alt="RAGDoctor 系统架构图"/>
</p>

全系统遵循统一可插拔注册表契约：`Pipeline = Parser → Chunker → (Embedder) + Retriever → (Reranker) → Generator`。每条管线仅是一份声明式 YAML（位于 `ragdoctor/configs/`）：

| 内置管线 | 解析器 `Parser` | 切块器 `Chunker` | 检索与重排 `Retriever + Reranker` | 生成器 `Generator` | 核心定位 |
|---|---|---|---|---|---|
| **P1 `baseline`** | `pymupdf` 纯文本流 | `fixed_window` (512 token) | `bge-m3` 稠密向量 (`faiss`) | `DeepSeek-V4-Flash` | 便宜高速基线，检验普通纯文本下限 |
| **P2 `strong`** | `mineru`（未装时自动回退零依赖几何表格 `pymupdf_struct`） | `by_heading` 章节层级（超长续块自动重复表头节名） | `bge-m3` + 中文 `jieba/bigram BM25` (`hybrid_rrf`) → `bge-reranker-v2-m3` Top-5 | `DeepSeek-V4-Flash` | 专治多栏跨列财报表格、型号编码与条款精确召回 |
| **P3 `visual`** | `page_image` (150dpi PNG 缓存) | `by_page` 单页图像单元 | 云端视觉页索引 `vlm_page_embed` 或本地 GPU `ColQwen2.5` (`maxsim`) | `Qwen3-VL-32B-Instruct` 看原图作答 | 专治无文本层红头盖章扫描件与光栅化数学公式框 |

> **跨家族独立裁判铁律（J12）**：默认 Judge 配置为智谱系 `zai-org/GLM-5.3`（`configs/judge.yaml`），与 P1/P2（DeepSeek 系）及 P3（Qwen-VL 系）**严格跨厂商跨家族**——防止同族模型以完全相同的方式读串同一张跨页表格而系统性虚高分数；CLI 层内置机器校验，配成同名直接拒跑、同家族自动告警。

---

## 📈 `CDocRAG-mini` 四域微基准实测榜单

配套数据集 [`datasets/cdocrag-mini/`](datasets/cdocrag-mini/README.md) 包含 **8 份多页中文复杂 PDF（38 页）+ 40 道人工校验出处题**（`纯文本` / `多栏列流表格` / `无文本层盖章扫描件` / `工程数学公式` 各 10 题，每域均满足 `n ≥ 10` 的统计检验门槛）：

| 参评管线 | 纯文本 (`n=10`)<br>`nDCG@10` / 正确率 | 多栏表格 (`n=10`)<br>`nDCG@10` / 正确率 | 盖章扫描件 (`n=10`)<br>`nDCG@10` / 正确率 | 数学公式 (`n=10`)<br>`nDCG@10` / 正确率 | 总体正确率 | 解析丢失<br>`parse_loss` | 单问标准成本<br>(`list` 口径) |
|---|---|---|---|---|---|---|---|
| **`baseline` (P1)** | 80 / **95%** | 59 / 0% | 0 / 0% | 66 / 60% | 39% | 25% | ¥0.0035 |
| **`strong` (P2)** | 100 / **95%** | **100 ▲** / **100%** | 0 / 0% | **100 ▲** / 60% | 64% | 25% | **¥0.0021** |
| **`visual` (P3)** | 100 / **95%** | **100 ▲** / 90% | **100 ▲** / **85%** | **100 ▲** / **100%** | **92%** | **0%** | ¥0.0063 |

**这份体检表直接给出四条可落地的生产选型结论**：
1. **纯文本制度/规程**：三条管线无统计显著差异（95% 正确率），直接上最简单的 **P1 `baseline`** 即可；
2. **多栏财报/集采台账**：P1 的流式文本抽取把列名与数值拆散导致全军覆没；**P2 `strong`** 还原 `列 | 值` 同行结构并经 Rerank Top-5 浓缩上下文，不仅正确率拉满到 **100%**，生成输入 Token 更少反而让**单问成本比 P1 低 40%**（帕累托占优）；
3. **盖章扫描档案**：文本管线在无字层页面上 `parse_loss = 100%`，再调检索参数也是徒劳，唯有 **P3 `visual`** 能解；
4. **含图像框的论文公式**：P2 靠精确符号检索拉满召回，而遇到无 Unicode 映射的矢量/光栅公式框时 **P3 `visual`** 进一步把正确率推至 **100%**。

---

## 🛠️ 用你自己的 PDF 跑真实云端选型（完整工作流）

### 第 0 步：配置环境变量与连通性体检

复制 `.env.example` 为 `.env`，填入 [SiliconFlow](https://cloud.siliconflow.cn) 的 API Key（一套 Key 即可跑通向量、重排、DeepSeek 生成、Qwen3-VL 视觉与 GLM-5.3 裁判；注意账户需有正余额）：

```ini
SILICONFLOW_API_KEY=sk-你的密钥
```

> 💡 **只有单聊天接口 Key（如 DeepSeek 官方或 OpenCode Go，没有 `/embeddings` 和 `/rerank` 端点）？**
> 直接指定 `--pipeline examples/opencode-hybrid.yaml`——内置本地 CPU 特征哈希向量（`local_ngram`）+ 中文 BM25 混合检索 + Chat 接口 Listwise 重排（`llm_rerank`），单 Key 照样跑！

先做一次环境与额度实测体检（会自动检测 Key 是否有效、是否触发 `HTTP 402` 零余额限制）：

```bash
uv run ragdoctor doctor --ping
```

### 四步完成自定义文档选型

```bash
# ① 没有测试集？从你的 PDF 目录自动合成 QA（窗口配额出题 + 逐字引文反推页码 + Critic + Round-Trip 盲答质控）
uv run ragdoctor genqa --docs ./my_pdfs --out my_qa.jsonl

# ② 同一批文档跑多条管线评测（默认开启内容哈希磁盘缓存 + 题级失败隔离 + Ctrl-C 断点续跑）
uv run ragdoctor run --docs ./my_pdfs --qa my_qa.jsonl --pipelines baseline,strong,visual --out runs/exp1

# ③ 输出终端体检表 + 单文件零 CDN 交互式网页报告
uv run ragdoctor report runs/exp1 --html runs/exp1/report.html

# ④ 选出赢家管线后，直接进入交互式连续问答台或单次提问
uv run ragdoctor chat --docs ./my_pdfs --pipeline strong
uv run ragdoctor ask "2024 年公司研发费用同比增长多少？" --docs examples --pipeline strong
```

### 进阶工程命令（成本复算 & 人工一致率校准）

```bash
# 离线切换三种计价口径重算每一分钱（list=冷启动标准生产价 / billed=本次真实账单 / if_paid=免费模型影子价）
uv run ragdoctor recost runs/exp1 --basis if_paid

# Judge 可信度审计（SPEC §3.4）：导出屏蔽 Judge 理由的 30 条分层盲标表 → 人工填标 → 输出混淆矩阵与 QWK κ 置信区间
uv run ragdoctor agree runs/exp1 --sample 30 --out annotations.jsonl
uv run ragdoctor agree runs/exp1 --annotations annotations.jsonl
```

---

## 🔬 六大方法论与工程亮点（技术深聊速览）

详细数学定义、反例手算与文献出处见 **[docs/GUIDE.md](docs/GUIDE.md)**：

1. **以「页 `(doc, page)`」为跨模态唯一对齐单位**：块级检索按 `MaxP`（首次出现排名）展开为有序页集合，且 `@k` 严格数页不数块——彻底杜绝「把 chunk 调大就能让 Recall@5 虚涨」的消融实验漏洞，全部检索指标黄金值与 `pytrec_eval` 逐位钉死。
2. **失败归因三分解恒等式**：数学上互斥完备地拆解 `1 − Correctness ≡ parse_loss + rank_loss + prl`（单测逐桶校验误差 `< 1e-9`），把笼统的「准确率低」直接翻译成「换解析器」「加 Rerank」或「改生成 Prompt」。
3. **防幻觉与防锚定的 Judge 体系**：输出限制为四档离散标签（`CORRECT / PARTIAL / INCORRECT / ABSTAIN`），JSON 字段强制 `reason → missing_points → label`（自回归 CoT 先行）；忠实度采用两阶段断言拆解 + 程序化剥离出处尾巴，P3 视觉管线自动启用同页文本代理评估（F14），扫描页诚实标 `no_judgeable_context` 绝不冤枉记 0 分。
4. **诚实的生产成本账本**：价格表键强制带托管方前缀 `provider:model`（同名模型不同平台价差可达 4 倍）；本地缓存命中时自动校准回填冷启动 Token，确保选型表永远反映「上生产真实要花多少钱」，缺价格显式显示 `?` 绝不静默算 0 元。
5. **全链路内容哈希 `DiskCache` + `manifest.json` 溯源卡**：缓存键覆盖端点、模型、Prompt 版本号与请求载荷，改一行 Prompt 自动失效、重跑已测题零开销；缺溯源元数据的目录 `report` 直接拒绝渲染。
6. **610 项全离线确定性单测 + Docker 一键交付**：基于 `httpx.MockTransport` 封闭网络桩与冻结 Prompt 哈希测试，无需任何密钥即可在 CI 中 30 秒验证全部评测数学与异常隔离逻辑。

---

## 📦 仓库结构与自定义扩展

三行 YAML 即可接入任意 OpenAI 兼容模型或组合你自己的新管线（见 [`examples/opencode-hybrid.yaml`](examples/opencode-hybrid.yaml)）：

```text
ragdoctor/
├── ragdoctor/
│   ├── cli.py               # Typer CLI：quickstart / demo / chat / doctor / ask / genqa / run / report / recost / agree
│   ├── pipeline.py          # 可插拔组件注册表与统一跨模态索引/问答编排
│   ├── core/                # 1-Based 页对齐 Schema、YAML 配置校验、内容哈希 DiskCache、安全 .env 加载
│   ├── configs/             # baseline / strong / visual 预设、跨家族 judge/genqa 配置、v2 阶梯价格表
│   ├── parsers/             # pymupdf / pymupdf_struct (免GPU几何表格) / mineru (兼容2.5~4.x) / page_image
│   ├── chunkers/            # fixed_window (bge-m3 精确偏移) / by_heading (章节续块锚点) / by_page
│   ├── embedders/           # api_embed / local_ngram (零Key本地哈希向量) / colqwen & vlm_page_embed
│   ├── retrievers/          # dense (faiss) / bm25 (jieba+CJK bigram) / hybrid_rrf / maxsim (后期交互)
│   ├── rerankers/           # api_rerank (/rerank) / llm_rerank (Chat Listwise RankGPT)
│   ├── generators/          # deepseek (OpenAI 兼容文本) / vlm (Base64 多模态看图)
│   ├── eval/                # 页级检索指标、跨家族 Judge 与忠实度、三口径成本、配对置换检验与归因聚合
│   ├── genqa/               # 页窗口二维配额合成 + 规则过滤 + 引文页码反推 + Critic + Round-Trip 验证
│   └── report/              # Rich 终端体检表 + 零 CDN 单文件交互式 HTML 诊断看板
├── datasets/cdocrag-mini/   # 8 份多页中文复杂 PDF + 40 道四域题 + 可复现生成脚本
├── examples/                # 5 份轻量示例 PDF + 单 Key 混合管线自定义 YAML 示例
├── docs/                    # 深度方法论指南 GUIDE.md、M2 设计论证文档与架构/看板矢量图
├── tests/                   # 610 项全离线单元与端到端契约测试
└── Dockerfile               # 开箱即跑容器镜像
```

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。
