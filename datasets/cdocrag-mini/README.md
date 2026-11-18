# CDocRAG-mini：中文复杂文档 RAG 分域微基准

`CDocRAG-mini` 是面向 RAGDoctor 管线选型与方法论验证构建的配套中文复杂文档数据集（对应 `SPEC.md` §6）。所有企业、合同、证书与工程实验数据均为**面向评测设计的原创虚构材料**，采用 **CC-BY-4.0** 协议公开，可自由再分发与复算。

## 数据集构成（8 份多页 PDF · 39 个物理页 · 40 道分域标注 QA）

四个目标分域各含 **10 道**人工核对的页级出处问题（全部满足 `MIN_BUCKET_N = 10` 的统计检验门槛）：

| 文档文件名 | 页数 | 核心形态 | 对应分域 |
|---|---|---|---|
| `fin_report_2025.pdf` | 5 | 半导体装备年报节选，含 3 张多栏列流财务与研发预算表 | `text` / `table` |
| `supply_ledger_2025.pdf` | 4 | 智算中心集采制度与硬件单价/机房能效多栏台账 | `text` / `table` |
| `grid_regulation_2025.pdf` | 4 | 新型储能并网调度与消防管理细则 | `text` |
| `med_device_sop.pdf` | 4 | 全自动化学发光分析仪标准操作规程（SOP） | `text` |
| `scan_certificates_2025.pdf` | 6 | 第 2–6 页为无文本层纯光栅扫描证书（三坐标/特检/防爆/洁净室） | `scan` |
| `scan_archive_notices.pdf` | 6 | 第 2–6 页为无文本层红头盖章扫描批文与竣工交接单 | `scan` |
| `optics_control_formulas.pdf` | 5 | 双频激光干涉、陷波控制与深紫外焦深方程（含图像化公式框） | `formula` |
| `battery_reliability_math.pdf` | 5 | 电化学阿伦尼乌斯衰减、LCL 谐振与威布尔可靠度方程（含图像化公式框） | `formula` |

## 一键重新生成

```bash
uv run python datasets/cdocrag-mini/generate_dataset.py
```

## 快速跑分域评测

```bash
# 零 API Key 离线端到端演示（真实跑通解析/切块/向量+BM25+MaxSim检索/归因与 HTML 报告）
uv run ragdoctor demo

# 配置好 .env 后使用真实云端大模型评测三条内置管线
uv run ragdoctor run --docs datasets/cdocrag-mini --qa datasets/cdocrag-mini/qa.jsonl \
    --pipelines baseline,strong,visual --out runs/cdocrag_exp1
uv run ragdoctor report runs/cdocrag_exp1 --html runs/cdocrag_exp1/report.html
```
