# RAGDoctor

**面向中文复杂文档的 RAG 评测基准与管线选型系统**
*Domain-Stratified RAG Benchmark & Pipeline Selection Toolkit for Complex Chinese PDFs*

> 把你的 PDF 和问题丢进来，自动跑通多条形态迥异的 RAG 管线（便宜纯文本 vs 结构化表格混合检索 vs 多模态看图），产出一份**单文件交互式「体检报告」**——用统计检验与三层失败归因告诉你：**在哪类文档上哪条管线赢、输在解析还是排序还是生成、上生产每千页和每道题要花多少钱。**

完整方法论与设计决策见 [docs/GUIDE.md](docs/GUIDE.md)，系统规格见 [SPEC.md](SPEC.md)，配套四域微基准说明见 [datasets/cdocrag-mini/README.md](datasets/cdocrag-mini/README.md)。

---

## 为什么做 RAGDoctor？（与现有工具的核心差异）

- **从原始 PDF 开始评，而非只评答案文本**：RAGAS / DeepEval 的输入是「已经检回的文本」，解析器、切块、混合检索、Rerank 与视觉多模态全在它们的抽象之外，回答不了「换结构化解析值不值」「扫描件上谁能活」。RAGDoctor 直接从 `docs/*.pdf` 端到端跑完整管线并落盘归档。
- **以「物理页 `(doc, page)`」为统一对齐单位**：文本管线检回跨页 chunk（MaxP 聚合映射为页序列），视觉管线检回整页 PNG 图像——三条形态完全不同的管线共享同一套 `trec_eval` 口径指标（`nDCG@10 ★`、`Page-Recall@k`、`Hit@k`、`MRR@10`）。
- **RAGChecker 式失败归因三分解 + 小样本统计诚实性**：严格恒等式 `1 − 正确率 = parse_loss(解析丢失) + rank_loss(排序丢失) + prl(命中仍答错)` 直接指向可执行修复动作；配对随机化检验 + Holm 校正控制多重比较，样本 `n < 10` 时强制灰显告警而不硬排名次。
- **开箱即跑（零 API Key 也可完整体验）**：内置 `ragdoctor demo` 与 `ragdoctor doctor`，无需本地 GPU、无需预充 API 余额即可在 `CDocRAG-mini`（8 份复杂中文 PDF、40 道四域题）上跑通三管线对比并打开交互式网页报告 [runs/demo_report.html](runs/demo_report.html)。

---

## 30 秒上手（无需 API Key）

```bash
uv sync

# 1. 环境、依赖与密钥就绪体检（加 --ping 可实测云端密钥有效性与账户余额）
uv run ragdoctor doctor

# 2. 零 API Key 一键跑通 P1/P2/P3 四域评测演示，生成并打开单文件交互式 HTML 报告
uv run ragdoctor demo --open

# 3. 离线运行全量单测套件（600+ 项测试，全部基于 MockTransport 零网络开销）
uv run pytest
```

直接双击仓库自带的 [runs/demo_report.html](runs/demo_report.html) 即可在浏览器体验：
- **分域选型结论卡**与 **Holm 显著性矩阵**（纯文本 / 表格 / 扫描件 / 公式）；
- **失败归因三分解堆叠图** + **Recall@k 曲线** + **成本–质量帕累托图**（纯内联 SVG，离线零 CDN）；
- **按题横向对比台（Side-by-Side）**：一键筛选「表格」「扫描件」或「仅看错题/管线分歧」，并排审阅三条管线的命中页、回答与归因标签。

---

## 三条内置管线与 `CDocRAG-mini` 四域实测表现

统一可插拔抽象：`Pipeline = Parser → Chunker → (Embedder) + Retriever → (Reranker) → Generator`。

| 管线 | 解析 | 切块 | 检索 & 重排 | 生成 | 适用场景 |
|---|---|---|---|---|---|
| P1 `baseline` | `PyMuPDF` 纯文本流 | 512 token 滑窗 | `bge-m3` 稠密检索 | `DeepSeek-V4-Flash` | 纯文本公文/制度，极致低成本基线 |
| P2 `strong` | `MinerU`（未装时自动回退内置几何表格 `pymupdf_struct`） | 标题层级切块 | `bge-m3` + 中文 `jieba/bigram BM25`（RRF 融合）+ `bge-reranker-v2-m3` | `DeepSeek-V4-Flash` | 多栏财报、采购台账、含编号/公式技术文档 |
| P3 `visual` | `page_image` 整页渲染 PNG | 单页图像单元 | 视觉页面索引 / `ColQwen2.5` 多向量 `MaxSim` | `Qwen3-VL-32B-Instruct` 看图作答 | 无文本层扫描件、盖章批文、图像化公式框 |

> **跨家族 Judge 铁律（J12）**：默认评测裁判采用智谱系 `zai-org/GLM-5.3`（`configs/judge.yaml`），与 P1/P2（DeepSeek 系）及 P3（Qwen-VL 系）均严格跨厂商跨家族，避免同族模型以相同方式读错跨列合并表格带来的系统性虚高。

在配套四域微基准 **`CDocRAG-mini`**（8 份复杂 PDF、38 页、40 题，每域 `n=10`）上的离线确定性基准结果：

| 管线 | 纯文本 `nDCG@10` / 正确率 | 表格 `nDCG@10` / 正确率 | 扫描件 `nDCG@10` / 正确率 | 公式 `nDCG@10` / 正确率 | 总体正确率 | 解析丢失 `parse_loss` | 标准单问成本 |
|---|---|---|---|---|---|---|---|
| `baseline` (P1) | 80 / **95%** | 59 / 0% | 0 / 0% | 66 / 60% | 39% | 25% | ¥0.0035 |
| `strong` (P2) | 100 / **95%** | **100 ▲** / **100%** | 0 / 0% | **100 ▲** / 60% | 64% | 25% | **¥0.0021** |
| `visual` (P3) | 100 / **95%** | **100 ▲** / 90% | **100 ▲** / **85%** | **100 ▲** / **100%** | **92%** | **0%** | ¥0.0063 |

- **纯文本**：三条管线无统计显著差异（95% 正确率），便宜基线 P1 足够；
- **多栏表格**：P1 纯文本流把列名与数值拆散导致全灭，P2 靠几何表格重建 + 混合检索 RRF + Rerank 浓缩上下文，正确率拉满且单问 token 更省；
- **扫描件与图像公式框**：P1/P2 在无文本层扫描页 `parse_loss = 100%`，唯有 P3 整页看图管线能稳定召回并作答。

---

## 连接真实云端大模型评测你自己的 PDF

在项目根目录复制 `.env.example` 为 `.env`，填入 [SiliconFlow](https://cloud.siliconflow.cn) 的 API Key（账户需有少量正余额以调用模型）：

```ini
SILICONFLOW_API_KEY=sk-你的key
```

> 若你只有单聊天接口密钥（如 DeepSeek 官方或 OpenCode Go，无 `/embeddings` 与 `/rerank` 端点），可直接使用内置本地特征哈希混合管线 `--pipeline examples/opencode-hybrid.yaml`。

```bash
# 自检密钥连通性与额度状态
uv run ragdoctor doctor --ping

# 1. 单问快速体验（支持 baseline / strong / visual 或自定义 YAML）
uv run ragdoctor ask "2024 年公司研发费用同比增长多少？" --docs examples --pipeline strong

# 2. 没有测试集？从你的 PDF 目录自动合成 QA（页窗口出题 + 引文反推页码 + critic + round-trip 验证）
uv run ragdoctor genqa --docs ./my_pdfs --out my_qa.jsonl

# 3. 同一批文档跑多条管线对比评测（支持断点续跑、单题失败隔离、冷启动/账单双成本口径）
uv run ragdoctor run --docs ./my_pdfs --qa my_qa.jsonl --pipelines baseline,strong,visual --out runs/exp1

# 4. 输出终端体检表 + 单文件交互式 HTML 报告
uv run ragdoctor report runs/exp1 --html runs/exp1/report.html

# 5. 离线按不同计价口径重算成本（list 标准价 / billed 真实账单 / if_paid 免费模型影子成本）
uv run ragdoctor recost runs/exp1 --basis if_paid

# 6. Judge 可信度校准：导出屏蔽 Judge 结论的分层抽样表 → 人工盲标 → 计算 QWK κ 与置信区间
uv run ragdoctor agree runs/exp1 --sample 30 --out annotations.jsonl
uv run ragdoctor agree runs/exp1 --annotations annotations.jsonl
```

---

## Docker 运行

```bash
docker build -t ragdoctor .
docker run --rm -v "$(pwd)/runs:/app/runs" ragdoctor
```

---

## English Overview

**RAGDoctor** is an end-to-end evaluation benchmark and pipeline selection system purpose-built for **complex Chinese PDFs** (multi-column financial tables, raster scans without text layers, and dense engineering formulas):

1. **Page-Aligned Cross-Modal Evaluation**: Maps chunk-level text hits (MaxP) and page-level visual hits onto unified 1-based `(doc, page)` sets, enabling fair `trec_eval`-verified comparisons (`nDCG@10`, `Page-Recall@k`, `MRR@10`) across text and vision-language RAG architectures.
2. **Actionable 3-Way Failure Attribution**: Decomposes `1 - Accuracy = ParseLoss + RankLoss + PostRetrievalLoss` with paired sign-flip randomization tests and Holm-Bonferroni correction.
3. **Zero-Key Turnkey Demo**: Run `uv run ragdoctor demo` to execute P1 (`baseline`), P2 (`strong`), and P3 (`visual`) on the bundled 40-question **CDocRAG-mini** benchmark and inspect the standalone, zero-CDN interactive HTML report (`runs/demo_report.html`).
