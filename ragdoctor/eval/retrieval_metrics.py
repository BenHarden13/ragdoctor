"""页对齐检索指标（SPEC §3.1/§3.2 —— 本项目方法论的核心）。

统一判定单位是「(文档, 页)」：文本管线检索 chunk、视觉管线检索整页图，两者都先
经 RetrievalResult.page_hits() 映射成一条有序去重的**页 run**，此后共享同一套指标。

两个必须先说清的口径决定（面试会被追问）：

1. **@k 数页不数 chunk**。指标对 page_run[:k] 计算，而不是「前 k 个 chunk 展开的页」。
   cutoff 必须与判定单位一致：若按 chunk 截断，把 chunk_size 从 512 调到 1024 就能让
   Page-Recall@5 机械上涨（每个 chunk 覆盖更多页），M5 的 chunk 消融实验直接失效，
   而且 nDCG 会算出大于 1 的值。按 chunk 截断的那份信息仍然有用，但它叫
   context_page_recall，是归因列而非排序质量指标。

2. **页排名 = MaxP 聚合**：一页的排名取覆盖它的最靠前 chunk 的排名。page_hits() 的
   「按 rank 展开、首次出现即定序」在数学上就是 MaxP。

指标口径逐条对齐 trec_eval（线性 gain、log2(rank+1) 折扣、IDCG 与 DCG 共用 cutoff），
黄金数值在 tests/test_retrieval_metrics.py 里钉死。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from ragdoctor.core.schema import Evidence, Query, RetrievalResult

METRIC_SPEC_VERSION = "metric-v1"
DEFAULT_KS: tuple[int, ...] = (1, 3, 5, 10)

PageRun = list[Evidence]


class RetrievalScores(BaseModel):
    """单题单管线的检索得分，逐行落盘 runs/<exp>/retrieval_scores.jsonl。"""

    qid: str
    pipeline: str
    bucket: str = "unknown"
    n_gold: int
    n_pages: int = Field(description="页 run 深度，用于识别未填满的 run")
    hit_at: dict[int, float] = Field(default_factory=dict)
    recall_at: dict[int, float] = Field(default_factory=dict)
    recall_cap_at: dict[int, float] = Field(default_factory=dict)
    ndcg_at: dict[int, float] = Field(default_factory=dict)
    mrr_at: dict[int, float] = Field(default_factory=dict)
    ceiling_at: dict[int, float] = Field(default_factory=dict)
    precision_at: dict[int, float] = Field(default_factory=dict)
    recip_rank: float = Field(default=0.0, description="不截断（trec_eval 口径）")
    first_relevant_rank: int | None = None
    context_page_recall: float = Field(default=0.0, description="整条未截断页 run 的 recall")
    spec_version: str = METRIC_SPEC_VERSION


def normalize_doc_id(name: str) -> str:
    """文档标识归一化：只取文件名并折叠大小写。

    gold 侧来自人写的 qa.jsonl（可能写成 ./docs/Annual_Report.PDF），命中侧来自
    parser（annual_report.pdf）。两侧不过同一个函数，recall 会永久偏低且看不出原因。
    """
    return Path(name).name.casefold()


def _key(ev: Evidence) -> tuple[str, int]:
    return (normalize_doc_id(ev.doc), ev.page)


def page_run_of(result: RetrievalResult, *, strict: bool = True) -> PageRun:
    """取页 run，并校验 rank 是严格的 1..N。

    rank 是唯一权威顺序（score 只用于展示）。M3 接入 rerank / RRF 融合后若忘记重排
    rank，page_hits() 里的 sorted 是稳定排序，顺序会静默退化成插入顺序——指标照常
    算出一个数，只是不可复现。宁可抛错。
    """
    ranks = sorted(h.rank for h in result.hits)
    if strict and ranks != list(range(1, len(ranks) + 1)):
        raise ValueError(f"qid={result.qid} 的 rank 非法（期望 1..{len(ranks)}，得到 {ranks[:20]}）")
    return result.page_hits()


def hit_at_k(page_run: PageRun, gold: frozenset[tuple[str, int]], k: int) -> float:
    """前 k 页是否至少命中一个 gold 页。

    TREC 管这个叫 Success@k。**不要叫它 Recall@k**——RAG 圈很多库把 hit rate 写成
    recall，而当 |gold|=1 时两者恒等，这个 bug 在单页 evidence 的数据集上永远暴露不了。
    """
    return 1.0 if any(_key(p) in gold for p in page_run[:k]) else 0.0


def page_recall_at_k(
    page_run: PageRun, gold: frozenset[tuple[str, int]], k: int, *, capped: bool = False
) -> float:
    """Page-Recall@k。默认分母 |gold|（trec_eval recall.k 口径）。

    capped=True 时分母为 min(|gold|, k)，即 BEIR 的 recall_cap——|gold| > k 时
    uncapped 版的上限被测试集本身压住（见 ceiling_at_k），跨桶横比要先看天花板。
    """
    if not gold:
        raise ValueError("空 gold 不该进到这里——score_query 应已返回 None")
    hits = sum(1 for p in page_run[:k] if _key(p) in gold)
    return hits / (min(len(gold), k) if capped else len(gold))


def ceiling_at_k(gold: frozenset[tuple[str, int]], k: int) -> float:
    """Recall@k 在本题上的理论上限 min(|gold|,k)/|gold|。

    表格题的 evidence 常有 2~8 页，Recall@5 再完美也到不了 1。桶均值必须同屏打印，
    否则读者会把「测试集限制」误读成「管线不行」。
    """
    if not gold:
        raise ValueError("空 gold 不该进到这里")
    return min(len(gold), k) / len(gold)


def precision_at_k(page_run: PageRun, gold: frozenset[tuple[str, int]], k: int) -> float:
    """前 k 页里 gold 页的占比。分母恒为 k（trec_eval 用不相关补齐不足的位置）。

    注意这会系统性惩罚返回条数少的管线，所以报表必须同时给出各管线的实际页 run 深度。
    |gold| 常为 1~2，P@10 的上限只有 0.1~0.2，不适合上主表——它的实际用途是
    「上下文里有多少是噪声」，见 context_precision。
    """
    if k <= 0:
        raise ValueError(f"k 必须为正，得到 {k}")
    return sum(1 for p in page_run[:k] if _key(p) in gold) / k


def reciprocal_rank(
    page_run: PageRun, gold: frozenset[tuple[str, int]], k: int | None = None
) -> float:
    """第一个命中 gold 的页的倒数排名；k=None 为不截断版（trec_eval recip_rank）。

    多 gold 页时只认第一个命中——这是标准语义。绝不要对每个 gold 页各算一次再平均，
    那不是任何标准工具算的量；「所有 gold 页排得好不好」由 nDCG 负责。
    """
    window = page_run if k is None else page_run[:k]
    for i, p in enumerate(window):
        if _key(p) in gold:
            return 1.0 / (i + 1)
    return 0.0


def first_relevant_rank(page_run: PageRun, gold: frozenset[tuple[str, int]]) -> int | None:
    """第一个命中 gold 的页的排名（1-based），未命中返回 None。"""
    for i, p in enumerate(page_run):
        if _key(p) in gold:
            return i + 1
    return None


def ndcg_at_k(
    page_run: PageRun, gold_gains: Mapping[tuple[str, int], float], k: int
) -> float:
    """nDCG@k，与 trec_eval 的 ndcg_cut_k 位级一致。

    三条实现选择（都对着 trec_eval 的 m_ndcg_cut.c 核过）：
    1. 线性 gain（gain = 相关度本身），不是 LETOR 的 2^rel − 1；
    2. 折扣 log2(rank+1)，代码里 rank = i+1 故写作 log2(i+2)；
    3. IDCG 与 DCG 共用同一个 cutoff——|gold| < k 时 IDCG 只累到 |gold| 个位置
       （不补零），|gold| > k 时只累到 k 个位置。后者让 nDCG@k 的天花板恒为 1.0，
       这正是 nDCG 相对 Recall@k 的关键优势：跨桶横读不需要额外归一化。

    别用 sklearn.metrics.ndcg_score 对数：它的 IDCG 从传入的那批文档的标签算，
    而不是从完整 gold 算，少传一个 gold 文档分数就虚高，与 trec_eval 不是一个量。
    """
    dcg = 0.0
    for i, p in enumerate(page_run[:k]):
        gain = gold_gains.get(_key(p), 0.0)
        if gain > 0:
            dcg += gain / math.log2(i + 2)
    ideal = sorted(gold_gains.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(j + 2) for j, g in enumerate(ideal) if g > 0)
    return dcg / idcg if idcg > 0 else 0.0


def score_query(
    result: RetrievalResult,
    query: Query,
    *,
    ks: Sequence[int] = DEFAULT_KS,
    gains: Mapping[tuple[str, int], float] | None = None,
    pipeline: str = "",
    bucket: str | None = None,
) -> RetrievalScores | None:
    """给一道题打全部检索指标。gold 为空返回 None（该题不参与检索层）。

    两种「缺失」必须区分，混为一谈会污染整桶：
    - query.evidence 为空 = 没有相关性判定 → 排除（trec_eval 对无判定的 query 就是忽略）。
      这类题在端到端层仍然要评（考察是否正确拒答）。
    - 有 gold 但页 run 为空 = 检索什么都没找到 → 保留并全部记 0，计入分母。
      若把它也排除，一条「什么都不返回」的管线反而会得高分。
    """
    gold = frozenset(_key(ev) for ev in query.evidence)
    if not gold:
        return None

    page_run = page_run_of(result)
    gold_gains = dict(gains) if gains else {g: 1.0 for g in gold}
    bucket_name = bucket if bucket is not None else str(query.meta.get("type", "unknown"))

    return RetrievalScores(
        qid=query.qid,
        pipeline=pipeline,
        bucket=bucket_name,
        n_gold=len(gold),
        n_pages=len(page_run),
        hit_at={k: hit_at_k(page_run, gold, k) for k in ks},
        recall_at={k: page_recall_at_k(page_run, gold, k) for k in ks},
        recall_cap_at={k: page_recall_at_k(page_run, gold, k, capped=True) for k in ks},
        ndcg_at={k: ndcg_at_k(page_run, gold_gains, k) for k in ks},
        mrr_at={k: reciprocal_rank(page_run, gold, k) for k in ks},
        ceiling_at={k: ceiling_at_k(gold, k) for k in ks},
        precision_at={k: precision_at_k(page_run, gold, k) for k in ks},
        recip_rank=reciprocal_rank(page_run, gold),
        first_relevant_rank=first_relevant_rank(page_run, gold),
        context_page_recall=(
            sum(1 for p in page_run if _key(p) in gold) / len(gold) if page_run else 0.0
        ),
    )


def validate_gold(queries: Sequence[Query], corpus_pages: set[tuple[str, int]]) -> None:
    """校验所有 gold 页都存在于语料中，否则抛错并列出前 10 条。

    页码 off-by-one、语料被换过、Windows 上的文件名大小写差异，都会让 recall 永久
    低于 1 而毫无迹象。这类脏数据必须在评测开始前就炸掉，不能等看到结果再怀疑。
    """
    missing: list[str] = []
    for query in queries:
        for ev in query.evidence:
            if _key(ev) not in corpus_pages:
                missing.append(f"{query.qid}: 《{ev.doc}》第 {ev.page} 页")
    if missing:
        shown = "\n  ".join(missing[:10])
        more = f"\n  ...另有 {len(missing) - 10} 条" if len(missing) > 10 else ""
        raise ValueError(
            f"qa.jsonl 有 {len(missing)} 条 evidence 指向语料中不存在的页：\n  {shown}{more}\n"
            "请检查页码是否 1-based、文件名是否与 --docs 目录一致。"
        )


def corpus_pages_of(documents: Sequence) -> set[tuple[str, int]]:
    """从已解析的文档集合构造 (归一化doc_id, 页码) 全集，供 validate_gold 使用。"""
    return {
        (normalize_doc_id(doc.doc_id), page.page_no) for doc in documents for page in doc.pages
    }
