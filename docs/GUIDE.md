# RAGDoctor 项目详解：使用指南、设计原理与亮点

> 面向中文复杂文档的 RAG 评测基准与管线选型系统。
> 一句话：把你的 PDF 和问题丢进来，自动跑通多条 RAG 管线，输出一份「体检报告」——告诉你**哪条管线最适合这批文档、差在哪个环节、每千页要花多少钱**。
>
> 本文是详细版介绍；速查见 [README](../README.md)，完整规格见 [SPEC](../SPEC.md)，逐条决策的论证过程见 `docs/M2-*-design.md` 两份设计文档（每条决策都带「推荐 / 理由 / 陷阱 / 来源」）。

---

## 目录

1. [为什么做这个项目](#1-为什么做这个项目)
2. [五分钟上手](#2-五分钟上手)
3. [完整使用流程](#3-完整使用流程)
4. [核心方法论：以「页」为对齐单位](#4-核心方法论以页为对齐单位)
5. [评测是怎么打的（Benchmark 详解）](#5-评测是怎么打的benchmark-详解)
6. [QA 测试集是怎么合成的（genqa）](#6-qa-测试集是怎么合成的genqa)
7. [工程亮点](#7-工程亮点)
8. [runs/ 结果目录说明](#8-runs-结果目录说明)
9. [已知局限与路线图](#9-已知局限与路线图)

---

## 1. 为什么做这个项目

所有做 RAG 的人都在问同样的问题：chunk 切多大？用哪个 embedding？要不要 rerank？扫描件和表格怎么办？现在的答案全靠玄学和道听途说。

RAGDoctor 的差异化在于三点：

- **它不是又一个 RAG 框架，是评测与选型工具**。RAGAS / DeepEval / TruLens 评的是「已经跑好的 RAG 的输出」——解析器、切块、embedding、rerank 全在它们的抽象之外，所以它们回答不了「换 MinerU 值不值」「chunk 切 512 还是 1024」，而后者才是真正卡住人的问题。RAGDoctor 自己跑管线，从 `docs/` 目录开始评。
- **专注中文复杂文档**（表格密集 / 扫描件 / 公式）。这个生态位没有成熟的评测工具：主流基准是英文的，中文数值口径（「百分比 ≠ 百分点」、万亿单位换算）、中文分词（BM25 在中文上默认配置整句变一个 token，恒 0 分）这些坑都没人认真处理。
- **结论是统计上诚实的**。每个数字带样本量和置信区间，n=6 的桶会如实告诉你「不足以得出结论」而不是硬排个名次——这在国内评测工具里几乎是独一份。

两条产出物：① 工具本身（拿去测你自己的文档）；② 用它跑出的「中文复杂文档管线排行榜」（技术文章素材）。

### 三条内置管线的故事线

| 管线 | 解析 | 切块 | 检索 | rerank | 生成 |
|---|---|---|---|---|---|
| P1 `baseline` | PyMuPDF 纯文本 | 固定 512 token 滑窗 | bge-m3 向量 top-k | 无 | DeepSeek-V4-Flash |
| P2 `strong` | MinerU / 内置 `pymupdf_struct` 几何表格 | 按标题层级 | bge-m3 + BM25 混合，RRF 融合 | bge-reranker-v2-m3 | DeepSeek-V4-Flash |
| P3 `visual` | 不解析，整页渲染成 150dpi PNG | 以页为单位 | VLM 页面向量 / ColQwen2.5 MaxSim | 无 | Qwen3-VL-32B-Instruct 看图回答 |

故事线就是卖点：**「便宜基线 vs 重解析 vs 视觉派，中文复杂文档上谁赢、在哪种文档上赢」**。

---

## 2. 五分钟上手

```bash
git clone https://github.com/BenHarden13/ragdoctor.git
cd ragdoctor
uv sync
uv run pytest        # 610 项测试全部离线，不需要任何 API key
```

想真正跑问答/评测，需要一个 [SiliconFlow](https://cloud.siliconflow.cn) 的 API key（向量、生成、judge 共用一个）。在项目根建 `.env`：

```ini
SILICONFLOW_API_KEY=sk-你的key
```

先拿自带的 5 个示例 PDF（3 个文本档 + 1 个扫描件样例 + 1 个公式页样例——四类分域桶都有数据来源）试一条问答：

```bash
uv run ragdoctor ask "2024 年公司研发费用同比增长多少？" --docs examples
```

输出答案、检索命中的出处页码、token 消耗与分阶段延迟。

---

## 3. 完整使用流程

核心是三条命令（SPEC §1.1 的 v1 主流程）：

```bash
# ① 没有测试集？从文档自动合成 QA（带出处页码）
uv run ragdoctor genqa --docs ./docs --out qa.jsonl

# ② 跑评测：同一批文档 + 同一套问题，过多条管线（逗号分隔）
uv run ragdoctor run --docs ./docs --qa qa.jsonl --pipelines baseline --out runs/exp1

# ③ 出报告：终端分域体检表 + 结论句
uv run ragdoctor report runs/exp1
```

外加三条辅助命令：

```bash
uv run ragdoctor recost runs/exp1          # 离线重算成本（不联网不花钱）
uv run ragdoctor ask "问题" --docs ./docs  # 测完直接用某条管线问答
uv run ragdoctor agree runs/exp1 --sample 30 --out annotations.jsonl   # 导出分层标注样本
uv run ragdoctor agree runs/exp1 --annotations annotations.jsonl       # 回填 → 一致率报告
```

`agree` 是 judge 可信度的落地（SPEC §3.4）：导出的标注表**刻意不含 judge 的判定与理由**
（锚定效应），只有 question / reference_answer / answer 和空的 human_label 列；回填后
一次报四样——3×3 混淆矩阵、accuracy 与相邻一致率、QWK 与 LWK、QWK 的 bootstrap CI，
并强制打印样本量告警（n=30 的 CI 宽度普遍超过 ±0.2，只够说明 judge 可用，不足以比较
judge 模型优劣）。

### 3.1 `genqa`：合成测试集

```bash
uv run ragdoctor genqa --docs examples --out qa.jsonl \
    [--k 3]                 # 每页出题数
    [--no-critic]           # 关掉 critic 质控层
    [--no-roundtrip]        # 关掉 round-trip 验证
    [--unanswerable-ratio 0.0]   # 不可回答题比例（M4 才开）
    [--no-resume]           # 不读已有 qa.jsonl，从零生成
    [--report-out report.json]   # 漏斗表落盘
```

产出 `qa.jsonl`，每行一条（SPEC §1.2 格式）：

```json
{
  "qid": "annual-report-p0003-01",
  "question": "华星智能 2024 年度营业收入是多少，同比变动如何？",
  "reference_answer": "营业收入 28.76 亿元，同比增长 12.4%",
  "evidence": [{"doc": "sample_annual_report.pdf", "page": 2}],
  "meta": {"type": "table", "synthetic": true}
}
```

要点：

- **`evidence` 页码是反推验证出来的，不是假定的**（详见 §6）；
- **qid 与题面解耦**（`doc_slug-页码-序号`）：你人工润色题面时 qid 不变，历史实验记录和 badcase 追踪不失效。默认 `--resume`，重跑只给新页出题；
- 生成完**务必人工筛改**（SPEC §6 的流程），`meta.synthetic=true` 标记合成数据；
- 终端会打印漏斗（每级过滤掉多少条、什么原因）和评测开销（这笔钱算 `eval_overhead`，绝不计入管线成本）。

### 3.2 `run`：跑评测

```bash
uv run ragdoctor run --docs ./docs --qa qa.jsonl \
    --pipelines baseline[,strong] --out runs/exp1 \
    [--no-judge]            # 只出检索指标与成本
    [--no-faithfulness]     # 不评忠实度
    [--limit N]             # 只跑前 N 题（调试）
    [--concurrency 8]       # 问题并发数（进 manifest，延迟只在相同并发度下可比）
    [--force]               # 丢弃已有结果目录重跑
    [--judge-config path]   # judge 配置（默认 configs/judge.yaml）
```

执行顺序（每一步都有明确语义）：

1. **gold 硬校验**——qa.jsonl 里的 evidence 页码必须存在于语料物理页中，否则在建索引**之前**报错（不然白付一轮 embedding 的钱才发现页码是错的）；
2. 逐管线（**串行**，保证延迟可比）建索引 → 逐题问答（并发、**单题失败隔离**：失败题落一行 `error` 记录继续跑）；
3. judge 阶段独立于管线循环（换 judge 只重写 judge 文件，不重跑昂贵的管线结果）；
4. 指标聚合 + 归档（见 §8）。

**续跑是默认行为**：中途 Ctrl-C / 断网，重新执行同一命令，只补没跑完的题（已花的钱不白费）。但如果 qa.jsonl 或文档内容变了（哈希对不上），会**拒绝续跑**并提示 `--force`——页码对不上的续跑是在批量制造静默错误。

### 3.3 `report`：终端体检报告

```bash
uv run ragdoctor report runs/exp1 [--main-metric ndcg@10]
```

输出长这样（示例数据）：

```text
RAGDoctor 分域体检报告 · runs/exp1

nDCG@10 ★
 指标        管线   纯文本 n=5   表格 n=1   总体 n=6
 nDCG@10 ★   p1              0         33          6
 nDCG@10 ★   p2          0 ≈+0     33 ≈+0      6 ≈+0

正确率(judge) ...
元/题 ...

【结论】
· [纯文本] 样本仅 5 题，不足以得出结论
· [表格] 样本仅 1 题，不足以得出结论

judge=zai-org/GLM-5.3 / prompt judge-correct-v1 · 价格表 2026-11-18 · 口径 metric-v1/cost-v1

【警告】
⚠ p1/text 桶 n=5 < 10，样本过少不下结论
```

读法：

- **桶做列、(指标 × 管线) 做行**——同一行内各格的符号分布直接就是「这条管线在哪种文档上赢」；
- `▲/▼/≈` = Holm 校正后显著领先 / 落后 / 未检出差异，差值单位是「个点」（百分点）不是相对提升；
- n<10 的桶灰显并打警告——这一行输出比多两个指标更能体现方法论水平；
- 结论句由**模板拼接生成，绝不调 LLM 写结论**：评测工具自己的输出不能有幻觉风险；
- manifest 缺任何必填项时 `report` 直接报错退出——不允许出「无出处的报告」。

### 3.4 `recost`：离线复算成本

```bash
uv run ragdoctor recost runs/exp1 [--prices new.yaml] [--basis list|billed|if_paid]
```

不联网、不花钱，用 run 时归档的价格快照重算每个成本数字。「你可以复算我榜单里的每一个成本数字」是评测工具可信度最强的一句话。

---

## 4. 核心方法论：以「页」为对齐单位

这是整个项目最重要的一个设计决定（SPEC §3.1）。

**问题**：P1 检索的是 chunk，P3 检索的是页面图片，形态完全不同，怎么用同一套指标比？

**做法**：

- 每个 chunk 在切块时记录来源页码；
- 检索结果统一映射成「页集合」（**MaxP 聚合**：一页的排名 = 它的最优 chunk 的排名，`rank(page) = min{rank(c) : page ∈ pages(c)}`，这是「检索单元比判定单位细」时的领域标准做法，Callan 1994 → BERT-MaxP → TREC DL document ranking 一脉）；
- 页集合与 gold `evidence` 里的页码对比 → 三条管线共享同一套检索指标。

**为什么页是唯一正确的单位**（面试高频，完整论证）：

1. **文档级**无区分度——200 页年报检回任意一页就算命中，三条管线全是 1.0；
2. **chunk 级**没法跨管线比——P3 根本没有 chunk，且 chunk 边界一变 gold 就得重标（gold 依赖被评测系统的配置，这是循环论证）；
3. **@k 必须数页不数 chunk**——单元截断下把 chunk 从 512 调到 1024 就能让「Page-Recall@5」机械上涨，直接毁掉 chunk 大小消融实验（M5 的头号实验）；而且 5 个 chunk 可能展开成 9 页，nDCG 会超过 1（实测 1.44），k 就彻底失去含义。

**附带纪律**：`rank` 是唯一权威顺序（score 只用于展示），指标层断言 `ranks == 1..N`——rerank/RRF 之后忘了重排 rank 的话，指标会静默不可复现，宁可抛错。

---

## 5. 评测是怎么打的（Benchmark 详解）

三层指标，全部按 `meta.type` 分桶（text / table / scan / formula）输出——分域报告是核心卖点：「纯文本上 P1 和 P2 打平，表格上 P2 领先 23 个点，扫描件上只有 P3 能用」这种句子才是用户要的答案。

### 5.1 检索层

| 指标 | 公式 | 说明 |
|---|---|---|
| **nDCG@10 ★** | `DCG/IDCG`，线性 gain + `log2(rank+1)` 折扣，IDCG 截断到 `min(\|G\|,k)` | **预注册唯一主指标**。对 rerank 有分辨力（Recall 是集合指标，top-k 内重排不变，结构性失明）；`\|G\|=1` 时是 rank 的平滑函数，小桶方差更小 |
| Hit@k（Success@k） | top-k 内有 gold 页为 1 | 唯一非 IR 读者秒懂的句子：「83% 的题前 5 页有出处」。**不叫 Recall@k**——那是 RAG 圈最常见的命名混乱 |
| Page-Recall@k | `\|R[:k] ∩ G\| / \|G\|` | 分母 uncapped，与 trec_eval `recall.k` 一致 |
| Ceiling@k | `min(\|G\|,k)/\|G\|` | 无条件多算一列：表格题 `\|gold\|>k` 时天花板 <1，跨桶横读必须先看它 |
| MRR@k | 首个命中页的倒数排名 | 名字带 @10：裸 MRR 在 IR 圈默认不截断，不截断会让页 run 更长的管线白捡深位分 |
| context_page_recall | 整条未截断页 run 的 recall | badcase 归因用：端到端错但它 =1 → 生成的锅；=0 → 检索的锅 |

实现口径全部对齐 trec_eval（线性 gain、IDCG 共用 cutoff、macro 聚合），黄金数值用 pytrec_eval 0.5.10 逐位钉死进测试。**不用 `sklearn.metrics.ndcg_score`**——它的 IDCG 从你传入的标签算，少传一个 gold 就虚高。

空值三分处理（trec_eval README 变更记录的口径）：

| 情形 | 处理 |
|---|---|
| `evidence == []`（无相关性判定） | 从检索层**排除**，但打印 `n_scored/n_total`——静默排除会让读者不知道这列只覆盖了 60% 的题 |
| 有 gold 但页 run 为空 | **保留并记 0**——「什么都不返回」的管线不该被奖励（BEIR 的 `/len(scores)` 正是这个 bug） |
| gold 指向不存在的页 | 加载期硬报错——页码 off-by-one 会让 recall 永久 <1 且看不出原因 |

### 5.2 端到端层：LLM-as-judge

**答案正确性**（judge 对照 reference_answer 打分）：

- **四档标签** `CORRECT / PARTIAL / INCORRECT / ABSTAIN`，分数由代码映射 2/1/0/0——SiliconFlow 没有 logprobs，G-Eval 那套概率加权做不了，只能缩小输出空间防分数聚集；
- 判定骨架 = **矛盾一票否决（最高优先级）+ 要点覆盖**，不靠形容词；
- **六条中文数值规则**：百分比↔小数等价、**百分点 ≠ 百分比**（18.3% 对「18.3 个百分点」判错）、单位换算、有效数字（「约 18%」对「18.3%」最高 PARTIAL）、方向词反转、多值逐个判；
- CoT-then-label：JSON 字段顺序强制 `reason → missing_points → label`——自回归下 label 之前生成的 token 才能影响它，把 label 放第一个键等于取消 CoT；
- **judge 输入故意只有 question + reference + answer**：塞了上下文，judge 会被上下文说服，correctness 与 faithfulness 就纠缠了（用类型签名固化这个决定）；
- **judge 模型与回答模型跨厂商跨家族**（`zai-org/GLM-5.3` vs `DeepSeek-V4-Flash` / `Qwen3-VL-32B`）——理由不只是自我偏好，更是**相关误差**：同族 judge 会以完全相同的方式读错同一张表；这条在 CLI 层做机器校验，配成同名直接拒跑；
- 解析失败 → `UNPARSABLE`、从分母剔除单列——记 0 分等于冤枉一条管线；
- `AbstainRate` 单列——拒答（保守）与胡说（幻觉）的工程含义相反。

**忠实度 faithfulness**（断言是否被检索上下文支持）：

- decompose-then-verify 两阶段，每题 **2 次** LLM 调用（批量判定 + 不截断上下文互相成立：5k token 上下文只发一次，「不截断」才便宜）；
- 出处标注（如「（《年报.pdf》第 3 页）」）**程序化剥离 + prompt 双写**——它是每条答案都有的常量尾巴，进了断言就是一个恒定的分数偏移；
- 三分类 `supported / contradicted / not_enough_info`，主分数按 RAGAS 严格口径 `F = n_supported / k`；三分类保留诊断性——`not_enough_info` 高 → 改生成 prompt，`contradicted` 高 → 改 parser/chunker；
- 判定上下文与生成器**字节一致**（共用 `render_context_blocks`），改 k 就是改被测对象；
- 拒答/空答案 → `score=None` **绝不写 0 或 1**——`None` 参与 `sum()/len()` 被当 0，一次疏忽就把高拒答率的管线打成幻觉最严重的；
- **绝不单独上排行榜**：它是无方向指标（原文复读机能拿 1.0），必须与正确性 + 检索同屏。

**judge 可信度**：抽 30 条分层抽样人工标注，报四件套——3×3 混淆矩阵 + acc/相邻一致率 + QWK 与 LWK + QWK 的 bootstrap CI。裸 accuracy 在不平衡分布下无信息量（「全判 CORRECT」也能拿 70%），κ 会一眼看穿。

### 5.3 成本与延迟

- **双口径**：`cost_rmb` = 标准成本（list 价 + 冷启动，回答「上生产每千页多少钱」）；`cost_billed_rmb` = 本次真实账单。把缓存红利算进卖点数字等于虚报；
- 价格表 key = `provider:model`——同名模型不同托管方价差 4 倍（DeepSeek-V4-Pro 官方 ¥3/¥6、SiliconFlow ¥12/¥24）；
- **缺价格绝不静默算 0**：报告那格显示 `?`（写错模型名 → 报告说「这条管线免费」是本层第一号 bug 源）；
- 免费模型（bge-m3）另报影子成本 `cost_if_paid`——免费是促销+限流档，生产跑量必被推到付费档；
- 每千页成本分母 = **物理页数**（含抽不出文本的扫描页）——用有效页数会让 P1 在扫描件上显示成「极便宜」，真相是它啥也没读到；
- P50/P95 用 **nearest-rank** 百分位（报出去的延迟必须是真实观测值；numpy 默认 linear 在 1200 个 (N,q) 组合里 83.5% 产出样本中不存在的值）；延迟分布剔除本地缓存命中样本（1ms 文件读 vs 真实调用几秒，污染可复现性）；
- **百分位不可加**：`P95(total) ≠ ΣP95(stage)`，要展示构成就用均值分解。

### 5.4 统计纪律（小样本下的诚实性）

- 全部指标 **macro**（先算每题再对题平均）——trec_eval / BEIR / MTEB 的统一口径，这样的数才能和别人比；「总体」列 = 对全部题 macro，**不是**桶均值的平均（两者能差 10 个点）；
- 比例型指标 Wilson 区间（n=15、p̂=1.0 时正态近似给 [1,1]，荒谬）；
- 管线两两比较用**配对** sign-flip 置换检验（Smucker+ CIKM'07：停用 Wilcoxon 与 sign test；统计量必须与表里报的差值一致）+ 桶内 Holm 校正（3 管线 4 桶 4 指标 = 48 次比较，不校正纯噪声也刷得出「显著」）；
- 显著性判据**只作用于主指标 nDCG@10**（X3 裁定），其余一律标 exploratory；
- 「打平」必须是等价性判断（CI 整条落在 ±5 点内），`p>0.05` 只是「没有证据证明有差异」，说成「打平」是评测工具最典型的过度声称；
- 只报**绝对百分点差**，禁止相对提升（算术均值下 `E(X·K) ≠ E(X)·E(K)`）；
- n<100 只印 2 位小数（多一个正观测最多只应影响展示的最后一位）。

### 5.5 失败三分解（可执行的结论）

把「答错」拆成互斥完备的三份（有单测钉死恒等式 `1 − 正确率 = parse_loss + rank_loss + prl`）：

| 层 | 含义 | 修复动作 |
|---|---|---|
| parse_loss | gold 页根本没进索引 | 换解析器（表格/扫描件抽不出文字） |
| rank_loss | 进了索引但没排进前 k | 调检索（换 embedding、加 rerank、调 top-k） |
| prl | 检索命中却答错 | 生成的锅（换模型或改 prompt） |

「表格桶 62% 的失败发生在解析层」直接指向换 parser，而不是笼统的「P1 在表格上不行」。

---

## 6. QA 测试集是怎么合成的（genqa）

数据流（每步可单测）：

```text
docs/*.pdf → 解析 → 页信号（跳过扫描页/太短页）
  → 页窗口规划（主页全文 + 邻页各 300 字只读参考区）+ 二维配额（类目×难度，最大余数法，无随机）
  → LLM 出 k=3 条候选
  → 规则层（0 元）：自足性黑名单 / 答案泄漏（数字差集）/ 抄写题
  → evidence 反推（幻觉过滤 + evidence 来源，同一步）
  → 数值 grounding（推算类豁免）
  → critic（判自足 + 原地重写 1 次，失败即丢）
  → round-trip（独立模型只看原文答题 → 三级短路等价判定）
  → 去重（同窗口 0.65 / 跨页 0.75 双阈值）
  → meta.type 打标（规则 + 模型自报融合，5 个审计字段）
  → qa.jsonl + 漏斗表
```

几个关键设计：

- **evidence 由 quote 反推并验证**。SPEC 原文说「按页喂 LLM 所以 evidence 免费获得」——那是假定，模型完全可能引用同窗口的邻页。实现是：模型必须输出逐字引文（10–80 字），归一化（NFKC → 去所有空白含 PDF 软换行 → 剔除中英标点）后回查窗口内各页，查不到整条丢弃。**这一步既是幻觉过滤也是 evidence 来源**——同一个信号的两个用途。实测把「公司研发费用为 4.56 亿元」正确归到第 3 页而非同窗口喂进去的第 2 页：反推真的在工作。
- **round-trip 一致性**（Alberti et al. 2019）：独立模型只看 (问题, 页原文) 答题，能还原原答案才保留。答题 prompt **只接受 `(question, page_text)`**——带上 reference_answer 验证就退化成「你同意吗」。RAGAS 现行版和 LlamaIndex 都没有这一步；实测成本是个位数人民币，没有任何成本理由不做。
- **过滤顺序按成本递增**：规则层（0 元）→ critic（1 次调用）→ round-trip（1–2 次）。便宜且高精度的在前，挡在花钱之前。
- **四角色至少三个模型且都 ≠ 被测生成模型**（Qwen 三尺寸 vs DeepSeek，跨家族）——同模型不同 prompt 只能查出「答案不在原文」，查不出「问题有歧义」。
- **qid 冻结**：`qid = doc_slug-p页码-序号`，绝不含题面哈希——人工筛改是官方流程，qid 随文本变会让历史记录全部对不上。

---

## 7. 工程亮点

1. **全链路磁盘缓存（必开）**：向量与 LLM 响应按内容哈希落盘 `.ragdoctor_cache/`，key 含 prompt 版本与完整请求体——换模型/改 prompt 自动失效。重跑同样的问题不花一分钱，调试不心疼。冷启动 token 数在缓存命中时也会回填归档值（置 `requests=0`），成本表不会因为缓存而变成一片 0。
2. **失败隔离分层**：genqa 窗口级、run 题级、judge 条级——任何单点失败只记档不中断整轮（一轮评测几百次调用，为一个失败扔掉全部已花的钱不可接受）；唯独建索引失败会中止该管线（后面所有题必然全失败，继续跑只是烧钱）。
3. **续跑语义**：`runs.jsonl` 边跑边 flush；resume 只补未完成的题；qa/文档哈希不一致拒续跑。「为什么内容缓存不能替代续跑」：缓存不覆盖 parse→chunk→faiss、不记「这题永久失败」、表达不了「跳过已完成 records 只重算 evals」。
4. **manifest = eval card**：每次 run 归档版本号（指标/judge prompt/成本口径）、git commit、价格快照、docs 哈希、种子、并发度……缺必填项 report 直接拒绝渲染。有测试断言 manifest **不含任何环境变量的值**。release 报告要能回答「这份结果是哪天、哪个 commit、哪版 prompt、按哪天的价跑出来的」。
5. **610 项测试全部离线**（`httpx.MockTransport` 测试缝范式），clone 下来不需要任何 key 就能验证整个评测层的正确性——指标黄金数值全部用 pytrec_eval 实测钉死。
6. **一切会漂移的口径都有版本号**：`PROMPT_VERSION`、`JUDGE_PROMPT_VERSION`、`FAITHFULNESS_PROMPT_VERSION`、`METRIC_SPEC_VERSION`、`COST_SPEC_VERSION`、`prices.snapshot.yaml`。judge prompt 还有冻结哈希测试——改 prompt 必须同时改哈希和版本号，code review 一定看得到。
7. **可复现的诚实口径**：temperature=0 但不吹「确定性」——README 主动承认服务端批处理导致的非批不变性，「可复现」承诺绑定缓存而不是绑定参数；judge 结果与 run 记录分文件，换 judge 只重写 judge 侧。
8. **API key 只从环境变量读**，不进任何配置文件；`.env` 只接受配置类变量名，代理与证书类变量被忽略。

---

## 8. runs/ 结果目录说明

```text
runs/exp1/
├── manifest.json               # 本次实验的 eval card（版本/哈希/种子/并发度）
├── index.json                  # IndexRecord（逐管线）：页数/chunk 数/embed token/分阶段延迟/成本
├── runs.jsonl                  # 每行一条 RunRecord（含 error 失败记录与 retrieval.hits）
├── retrieval_scores.jsonl      # 每行一条逐题检索指标（retrieval_metrics 的完整输出）
├── judge.jsonl                 # 每行一条 JudgeVerdict（含 raw 原文与 missing_points）
├── faithfulness.jsonl          # 每行一条 FaithfulnessResult（逐断言三分类）
├── summary.json                # 分桶聚合 + 配对比较 + 结论句 + 成本/延迟（HTML 渲染的数据源）
├── prices.snapshot.yaml        # 本次实际使用的价格表（recost 的依据）
└── configs/<管线>.yaml          # 管线配置快照（只有 api_key_env 名，绝无 key 值）
```

设计规则：**run 记录与 judge 结果分文件**——judge prompt 改版后要重算指标但不重跑管线，`runs.jsonl` 不动，只重写 judge 侧。格式选 JSONL：能 `git diff`、能 `tail -f`、坏一行不毁全文件。

---

## 9. 已知局限与路线图

诚实披露（README limitations 同款）：

- v1 只支持 PDF；不做英文榜单；不做多轮对话 / agentic RAG / 在线服务。
- 合成基准能排**检索侧**配置，不能排生成器（合成题的分布偏简单）——P1/P2/P3 恰好既换检索又换生成模型，结论句会说清这个边界。
- CI 只覆盖「换一批同分布的题」的不确定性，不覆盖换文档、LLM 采样波动、genqa 生成偏置；语料 30–60 份、题由 LLM 合成。
- 分域桶小（n<10）时只有警告没有结论——这是正确行为不是 bug。
- genqa 的过滤阈值是在 6–10 条样本上校准的，CDocRAG-mini 建 100+ 条时要重标（M4 计划内）。

里程碑：

| | 内容 | 状态 |
|---|---|---|
| M1 | 骨架 + P1 端到端 | ✅ |
| M2 | 评测层（genqa / 指标 / judge / 成本 / 终端报告 / CLI） | ✅ |
| M3 | P2 管线（MinerU + 内置 `pymupdf_struct` 自动回退 / 混合检索 / rerank）+ 交互式单文件 HTML 报告 | ✅ |
| M4 | P3 视觉管线（整页图像 + VLM/ColQwen2.5 MaxSim 检索 + 跨家族看图生成）+ `CDocRAG-mini` 四域数据集（8 PDF / 40 QA） | ✅ |
| M5 | 四域全量评测对比 + 失败归因三分解可视化 + 按题多管线横向 Badcase 诊断台 + `doctor`/`demo` 工具链 | ✅ |
| M6 | 中英双语 README / `Dockerfile` / 离线可复现归档 | ✅ |
