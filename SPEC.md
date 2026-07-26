# RAGDoctor（暂定名）· 项目规格 v1

> 一句话定位：把你的文档和问题丢进来，自动跑通多条 RAG 管线，输出一份「体检报告」——告诉你哪条管线最适合你这批文档、差在哪个环节、每千页要花多少钱。

- 命名候选：`ragdoctor` / `rag-compass` / `ragnostic`。动工前先去 GitHub 和 PyPI 搜一下有没有重名，选个没被占的。
- 简历定位话术：**面向中文复杂文档的 RAG 评测基准与管线选型系统**（覆盖关键词：RAG、检索、rerank、评测体系、数据合成、微调、工程化）。

---

## 0. 为什么做这个（写给自己，也写给面试官）

- 痛点：所有做 RAG 的人都在问同样的问题——chunk 切多大、用哪个 embedding、要不要 rerank、扫描件和表格怎么办。现在的答案全靠玄学和道听途说。
- 差异点：这**不是又一个 RAG 框架**，是评测与选型工具；且专注中文复杂文档（表格密集 / 扫描件 / 公式），这个生态位目前没人认真做。
- 两个产出物：① 工具本身（别人拿去测自己的文档）；② 用它跑出来的「中文复杂文档管线排行榜」（技术文章素材，负责拉流量和 star）。

## 1. v1 范围

### 1.1 核心用户流程（前三条跑通就是 v1）

```bash
# 没有测试集？从文档自动合成 QA（带出处页码）
ragdoctor genqa --docs ./docs --out qa.jsonl

# 跑评测：同一批文档 + 同一套问题，过多条管线
ragdoctor run --docs ./docs --qa qa.jsonl --pipelines baseline,strong,visual --out runs/exp1

# 出报告：终端表格 + 单文件 HTML 体检报告
ragdoctor report runs/exp1 --html report.html

# 测完直接用赢家管线问答——工具本身就是一个能用的 RAG（M3 之后加，成本约一天）
ragdoctor ask --docs ./docs --pipeline strong "2024 年公司研发费用同比增长多少？"
```

### 1.2 输入约定

- `docs/`：一个文件夹，**v1 只支持 PDF**。
- `qa.jsonl` 每行一条：

```json
{
  "qid": "q001",
  "question": "2024 年公司研发费用同比增长多少？",
  "reference_answer": "同比增长 18.3%",
  "evidence": [{"doc": "annual_report.pdf", "page": 47}],
  "meta": {"type": "table", "synthetic": true}
}
```

- `genqa` 生成时按页喂给 LLM，所以天然知道每道题出自哪一页 → `evidence` 字段免费获得；合成数据必须标 `synthetic: true`。
- `meta.type` 取值：`text` / `table` / `scan` / `formula`，用于分域出报告。

### 1.3 v1 明确不做（防烂尾清单，比做什么更重要）

- 不做 Web UI（只有 CLI + HTML 报告）
- 不做向量数据库（faiss-cpu 内存索引足够，文档量级根本用不上 Milvus）
- 不做 PDF 以外的格式；不做英文榜单
- 不做 agentic RAG / 多轮对话；不做在线服务、不谈 QPS
- 内置管线不超过 3 条

## 2. 内置管线（v1 = 3 条）

统一抽象：`Pipeline = Parser → Chunker → Embedder + Retriever → (Reranker) → Generator`。每条管线是一份 YAML 预设，组件通过注册表可插拔，方便 v2 扩展。

| 管线 | 解析 | 切块 | 检索 | rerank | 生成 |
|---|---|---|---|---|---|
| P1 `baseline` | PyMuPDF 纯文本 | 固定 512 token 滑窗 | bge-m3 向量 top-k | 无 | DeepSeek-V3 |
| P2 `strong` | MinerU（保留表格结构的 Markdown） | 按标题层级切块 | bge-m3 + BM25 混合，RRF 融合 | bge-reranker-v2-m3 | DeepSeek-V3 |
| P3 `visual` | 不解析，整页渲染成图 | 以页为单位 | ColQwen2 页面向量检索 | 无 | Qwen2.5-VL 看图回答 |

> 选型变更记录（2026-07，实现时）：DeepSeek 官方已把 `deepseek-chat` / `deepseek-reasoner` 别名于 2026-07-24 弃用，当前在售为 deepseek-v4-flash / v4-pro。上表中 P1/P2 的「DeepSeek-V3」实际落地为 **DeepSeek-V4-Flash**（默认走 SiliconFlow 托管，与 embedding 共用一个 key；切官方 API 改 `baseline.yaml` 三行）。§3.4 的 judge 侧同理，M2 接入时以当时在售模型为准。

- 三条管线正好构成故事线：**「便宜基线 vs 重解析 vs 视觉派，中文复杂文档上谁赢、在哪种文档上赢」**。
- v2 候选（写在 README 的 roadmap 里就行）：RAGFlow(DeepDoc) 作为外部管线接入、GraphRAG-lite、父子块检索、query 改写。

## 3. 评测设计（本项目的灵魂，面试 80% 时间聊这里）

### 3.1 关键设计决策：以「页」为对齐单位

文本管线检索的是 chunk，视觉管线检索的是页面图片，两者没法直接对比。统一做法：

- 每个 chunk 在解析时记录来源页码；
- 检索结果统一映射成「页集合」，与 gold `evidence` 里的页码对比；
- 于是三条形态完全不同的管线共享同一套检索指标。

这是整个项目最重要的一个方法论决定，README 里单独开一节讲清楚。

### 3.2 指标（三层）

- **检索层**：Page-Recall@5 / @10、MRR、nDCG@10
- **端到端**：
  - 答案正确性：LLM-as-judge 对照 `reference_answer` 打 0/1/2 三档（错 / 部分对 / 对）
  - 忠实度 faithfulness：把答案拆成断言，judge 逐条判断是否被检索到的上下文支持
- **成本与延迟**：单问 token 数与人民币成本（API 价格写在配置里）、索引阶段每千页成本、查询 P50/P95 延迟

### 3.3 分域体检报告（核心卖点）

所有指标按 `meta.type` 分桶输出：纯文本 / 表格 / 扫描 / 公式 各一列。报告的结论长这样：「纯文本上 P1 和 P2 打平，表格上 P2 领先 23 个点，扫描件上只有 P3 能用」——这种句子就是用户要的答案，也是文章传播的钩子。

### 3.4 Judge 规范（防止被面试官一句话问穿）

- judge 模型 ≠ 回答模型（避免自我偏好）：回答默认 DeepSeek-V3，judge 用 Qwen-Max 或 DeepSeek-R1
- judge prompt 固定版本号，随结果一起存档，保证可复现
- 抽 30 条人工标注，算一次「judge 与人工的一致率」写进 README——这一步是方法论上的显著加分项

## 4. 技术选型（全部拍板，别再纠结）

- 语言与工具链：Python 3.11+，`uv` 管环境和依赖，`typer` 写 CLI，`pydantic` + YAML 做配置
- 解析：PyMuPDF（P1）；MinerU（P2，注意 2.x 之后包名和 CLI 有变化，装的时候以官方 README 为准）
- Embedding / rerank：**默认走 API**（SiliconFlow 上有 bge-m3 和 bge-reranker-v2-m3，便宜且不需要 GPU）；本地 FlagEmbedding 作为可选项
- 生成与 judge：DeepSeek API + 阿里百炼(Qwen) API，模型名全部放配置文件，一行就能换
- 检索：`faiss-cpu` 内存索引 + `bm25s`，混合检索用 RRF 融合
- 视觉管线：`colpali-engine` 跑 ColQwen2，需要 GPU——本地没有就去 AutoDL 按小时租一张卡，一轮评测的租金是奶茶钱级别
- 缓存（必做）：以内容哈希为 key 的磁盘缓存，embedding 和 LLM 响应全部缓存——重跑不花钱、调试不心疼，也是面试里的工程化谈资
- 并发：asyncio + 信号量控制 API 并发数，带失败重试和退避
- 报告：Jinja2 模板 + ECharts，产出单文件 HTML，支持逐题 drill-down（badcase 分析的入口）

## 5. 仓库结构

```
ragdoctor/
├── ragdoctor/
│   ├── cli.py               # typer 入口：genqa / run / report
│   ├── core/                # schema：Document, Page, Chunk, Query, RetrievalResult, RunRecord
│   ├── configs/             # 三条管线的 YAML 预设 + API 价格表
│   ├── parsers/             # pymupdf.py, mineru.py, page_image.py
│   ├── chunkers/            # fixed_window.py, by_heading.py
│   ├── embedders/           # api_embed.py, colqwen.py
│   ├── retrievers/          # dense.py, bm25.py, hybrid_rrf.py
│   ├── rerankers/           # api_rerank.py
│   ├── generators/          # deepseek.py, qwen_vl.py
│   ├── eval/                # retrieval_metrics.py, judge.py, cost.py
│   ├── genqa/               # QA 合成
│   └── report/              # 模板 + 渲染
├── datasets/cdocrag-mini/   # 配套小基准（见下）
├── examples/                # 3 个示例 PDF + 示例 qa.jsonl，保证 clone 下来 5 分钟能跑
├── tests/
├── Dockerfile
└── README.md                # 双语，带对比表 + GIF
```

## 6. 配套数据集 CDocRAG-mini（内容营销弹药）

- 30–60 份**公开可再分发**的中文复杂文档：上市公司年报节选（表格密集）、政府白皮书 / 政策文件、含公式的学术 PDF、扫描件
- 150–300 个问题：genqa 初生成 → 人工逐条筛改 → 按 type 打标
- README 写清楚每份文档的来源和许可
- 用它跑出的那张总对比表 = 知乎/掘金文章的主图 = 涨 star 的核心素材

## 7. 里程碑（暑假全职节奏：6 周 + 2 周缓冲）

| 周 | 交付物 | 验收标准 |
|---|---|---|
| M1 | 骨架 + P1 端到端 | schema/配置/CLI/缓存就绪；P1 在 examples 的 3 个 PDF 上能出答案 |
| M2 | 评测层 | genqa 可用；页对齐检索指标 + judge + 成本统计跑通；终端能打印对比表 |
| M3 | P2 + HTML 报告 | MinerU/混合检索/rerank 接入；report.html 可看、可逐题下钻 |
| M4 | P3 + 数据集 | ColQwen2 管线在 AutoDL 上跑通；CDocRAG-mini 成型 |
| M5 | 实验周 | 全量评测；消融：chunk 大小 / top-k / rerank 开关；badcase 分析写成文档。加分项：用 genqa 挖难负例微调 bge-reranker，把最差的文档域拉高几个点 |
| M6 | 发布周 | 双语 README（对比表 + GIF + 结论）、Dockerfile、知乎/掘金技术文章、发到 V2EX / 即刻 / r/LocalLLaMA |
| +2 周缓冲 | 迭代 | 处理 issue；接入 RAGFlow 作为第 4 条管线，或给上游提 PR |

## 8. 用 Claude Code 开工的姿势

1. 新建空仓库，把本文件放在根目录（`SPEC.md`），`git init` 提交第一版。
2. 在仓库里运行 `claude`，先 `/init` 生成 CLAUDE.md，然后让它通读 SPEC.md。
3. 第一条指令只做 M1，例如：「读 SPEC.md。先搭出第 5 节的仓库结构和 core 里的 schema，然后实现 P1 管线，在 examples/ 的 3 个 PDF 上端到端跑通，关键模块配 pytest。」
4. 小步走：一个模块一个模块来，让它先写测试再写实现，跑绿了就 commit。不要说「把整个项目写完」。
5. **必须亲手写或逐行吃透的部分：检索指标实现、judge prompt、badcase 分析。** 这些是面试要深聊的内容——项目可以是 cc 帮你写的，但方法论必须长在你自己脑子里。
