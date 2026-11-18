"""分域汇总与结论生成（SPEC §3.3 的核心卖点）。

报告要回答的不是「哪条管线分高」，而是「**在哪种文档上**、输在**哪一层**」。为此这里做两件事：

1. **按 meta.type 分桶**汇总检索/正确性/成本三层指标，每桶必须带样本量——
   n=15 的桶里「领先 5 个点」纯属噪声，表格不印 n 就是在鼓励读者过度解读。

2. **失败三分解**：把「答错」拆成解析层丢失、排序层丢失、命中却答错三份，
   三者互斥完备且恒等于 1 − 正确率（有单测钉死这条恒等式）。这才是可执行的结论——
   「表格桶 62% 的失败发生在解析层」直接指向换 parser，而不是笼统的「P1 在表格上不行」。

统计纪律（小样本下的诚实性）：比例型指标用 Wilson 区间，管线两两比较用配对
sign-flip 置换检验 + Holm 校正，差异小于配对区间半宽时不写进结论句。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

from pydantic import BaseModel, Field

from ragdoctor.core.schema import Evidence, Query, RunRecord
from ragdoctor.eval.citation import CitationScore
from ragdoctor.eval.judge import JudgeVerdict
from ragdoctor.eval.retrieval_metrics import (
    RetrievalScores,
    normalize_doc_id,
)
from ragdoctor.eval.stats import (
    bootstrap_ci,
    holm_bonferroni,
    paired_diff_ci,
    paired_randomization_p,
    wilson_ci,
)

AGGREGATE_SPEC_VERSION = "aggregate-v1"

UNKNOWN_BUCKET = "unknown"
# 样本量低于这个数的桶不参与排名、不加粗、不写进结论句。
# 依据：nDCG 的逐题标准差常在 0.35 左右，n=10 时 95% 区间半宽已超过 ±0.22。
MIN_BUCKET_N = 10


def bucket_of(obj: Query | RunRecord) -> str:
    """分桶的唯一入口。三层指标必须共用它，否则同一张表里的列会来自不同口径。

    Query 读 meta["type"]，RunRecord 读 meta["qa_type"]（run 时从 Query 复制过来）。
    """
    if isinstance(obj, Query):
        return str(obj.meta.get("type") or UNKNOWN_BUCKET)
    return str(obj.meta.get("qa_type") or UNKNOWN_BUCKET)


class MetricValue(BaseModel):
    """一个指标的桶级取值，永远带样本量与区间。"""

    mean: float | None = None
    n: int = 0
    ci_low: float | None = None
    ci_high: float | None = None

    @property
    def reliable(self) -> bool:
        return self.n >= MIN_BUCKET_N

    def format(self, digits: int = 2) -> str:
        """n<100 时只印 2 位小数：多一个正观测最多只应影响展示的最后一位。"""
        if self.mean is None:
            return "-"
        return f"{self.mean:.{digits}f}"


class FailureDecomposition(BaseModel):
    """把「答错」拆成三层，每层对应一个明确的修复动作。

    parse_loss 高 → 换解析器（表格/扫描件抽不出文字）
    rank_loss  高 → 调检索（换 embedding、加 rerank、调 top-k）
    prl        高 → 检索没问题，是生成或上下文组织的锅
    """

    answer_acc: float | None = None
    page_hit_rate: float | None = None
    cond_acc: float | None = Field(default=None, description="命中条件下的正确率")
    parse_loss: float | None = Field(default=None, description="gold 页根本没进索引")
    rank_loss: float | None = Field(default=None, description="进了索引但没排进前 k")
    prl: float | None = Field(default=None, description="检索命中却答错（Post-Retrieval Loss）")
    leakage: float | None = Field(default=None, description="没检索到却答对了：模型用了参数知识")
    n: int = 0
    k: int = 5

    def identity_holds(self, tol: float = 1e-9) -> bool:
        """1 − 正确率 == 解析层 + 排序层 + 命中却答错。三状态互斥完备，必然成立。"""
        if None in (self.answer_acc, self.parse_loss, self.rank_loss, self.prl):
            return True
        return abs((1 - self.answer_acc) - (self.parse_loss + self.rank_loss + self.prl)) < tol


class BucketReport(BaseModel):
    """一个 (管线, 分桶) 组合的完整体检结果。"""

    pipeline: str
    bucket: str
    n_total: int = Field(description="该桶全部题数")
    n_scored: int = Field(description="参与检索指标的题数（有 gold 的）")
    n_judged: int = Field(default=0, description="参与正确性指标的题数")
    n_failed: int = Field(default=0, description="judge 解析失败，已从分母剔除")
    retrieval: dict[str, MetricValue] = Field(default_factory=dict)
    correctness: MetricValue = Field(default_factory=MetricValue)
    exact_rate: MetricValue = Field(default_factory=MetricValue)
    abstain_rate: MetricValue = Field(default_factory=MetricValue)
    rejection_rate: MetricValue = Field(default_factory=MetricValue, description="不可回答题正确拒答率")
    citation_f1: MetricValue = Field(default_factory=MetricValue, description="出处页码引用 F1")
    citation_precision: MetricValue = Field(default_factory=MetricValue, description="出处页码引用精确率")
    citation_recall: MetricValue = Field(default_factory=MetricValue, description="出处页码引用召回率")
    phantom_citations: int = Field(default=0, description="指向不存在页码或无据题硬编出处的次数")
    failure: FailureDecomposition = Field(default_factory=FailureDecomposition)
    mean_cost_rmb: float | None = None
    cost_partial: bool = Field(default=False, description="有模型查不到价格，展示应为 ?")
    spec_version: str = AGGREGATE_SPEC_VERSION


class Comparison(BaseModel):
    """两条管线在某桶上的配对比较。"""

    bucket: str
    pipeline_a: str
    pipeline_b: str
    metric: str
    diff: float = Field(description="a - b，绝对百分点（不报相对提升）")
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool = Field(default=False, description="Holm 校正后是否显著")
    n: int = 0

    @property
    def verdict(self) -> str:
        """六档结论。区间跨 0 且很窄才叫「打平」——p>0.05 不等于等价。"""
        if self.n < MIN_BUCKET_N:
            return "样本不足"
        if not self.significant:
            half_width = (self.ci_high - self.ci_low) / 2
            return "打平" if half_width < 0.05 else "无定论"
        if abs(self.diff) >= 0.20:
            return "大幅领先" if self.diff > 0 else "大幅落后"
        return "领先" if self.diff > 0 else "落后"


def aggregate_retrieval(
    scores: Sequence[RetrievalScores], *, ks: Sequence[int] = (5, 10)
) -> dict[str, MetricValue]:
    """检索指标的 macro 聚合（先算每题再对题平均）。

    macro 是 trec_eval / BEIR / MTEB 的统一口径——选它的第一个理由就是这样的数才能和别人比。
    micro 会按 gold 页数加权，一道 evidence 有 8 页的表格题话语权等于 8 道单页题。
    """
    if not scores:
        return {}
    result: dict[str, MetricValue] = {}
    for name, attr in (("hit", "hit_at"), ("recall", "recall_at"), ("ndcg", "ndcg_at"), ("mrr", "mrr_at")):
        for k in ks:
            values = [getattr(s, attr).get(k) for s in scores]
            present = [v for v in values if v is not None]
            if not present:
                continue
            key = f"{name}@{k}"
            mean = sum(present) / len(present)
            metric = MetricValue(mean=mean, n=len(present))
            if name == "hit":  # 0/1 指标用 Wilson，避免全对时给出零宽区间
                low, high = wilson_ci(round(sum(present)), len(present))
                metric.ci_low, metric.ci_high = low, high
            elif len(present) >= 2:
                low, high = bootstrap_ci(present, n_boot=2_000, seed=0)
                metric.ci_low, metric.ci_high = low, high
            result[key] = metric
    # 天花板：|gold| > k 时 Recall@k 再完美也到不了 1，跨桶横读必须先看它
    for k in ks:
        ceilings = [s.ceiling_at.get(k) for s in scores if s.ceiling_at.get(k) is not None]
        if ceilings:
            result[f"ceiling@{k}"] = MetricValue(
                mean=sum(ceilings) / len(ceilings), n=len(ceilings)
            )
    return result


def decompose_failures(
    scores: Sequence[RetrievalScores],
    verdicts: Mapping[str, JudgeVerdict],
    indexed_pages: set[tuple[str, int]],
    queries: Mapping[str, Query],
    *,
    k: int = 5,
) -> FailureDecomposition:
    """失败三分解。indexed_pages 来自 IndexRecord 里「有文本」的页。

    没有 judge 分数的题不参与——正确率未知时无法归因，硬填 0 会把「没评」说成「答错」。
    """
    parse_miss: list[float] = []
    rank_miss: list[float] = []
    hit: list[float] = []

    for score in scores:
        verdict = verdicts.get(score.qid)
        if verdict is None or verdict.score is None:
            continue
        acc = verdict.score / 2.0
        query = queries.get(score.qid)
        gold = (
            {(normalize_doc_id(ev.doc), ev.page) for ev in query.evidence} if query else set()
        )
        if not gold:
            continue
        if score.hit_at.get(k, 0.0) > 0:
            hit.append(acc)
        elif not gold <= indexed_pages:
            parse_miss.append(acc)  # gold 页根本没进索引
        else:
            rank_miss.append(acc)  # 进了索引但没排进前 k

    n = len(parse_miss) + len(rank_miss) + len(hit)
    if n == 0:
        return FailureDecomposition(k=k)

    def share(group: list[float]) -> float:
        return len(group) / n

    def mean_acc(group: list[float]) -> float:
        return sum(group) / len(group) if group else 0.0

    answer_acc = (sum(parse_miss) + sum(rank_miss) + sum(hit)) / n
    missed = parse_miss + rank_miss
    return FailureDecomposition(
        answer_acc=answer_acc,
        page_hit_rate=share(hit),
        cond_acc=mean_acc(hit) if hit else None,
        parse_loss=share(parse_miss) * (1 - mean_acc(parse_miss)),
        rank_loss=share(rank_miss) * (1 - mean_acc(rank_miss)),
        prl=share(hit) * (1 - mean_acc(hit)),
        leakage=share(missed) * mean_acc(missed) if missed else 0.0,
        n=n,
        k=k,
    )


def aggregate_correctness(verdicts: Sequence[JudgeVerdict]) -> tuple[MetricValue, MetricValue, MetricValue, int]:
    """返回 (Correctness, ExactRate, AbstainRate, n_failed)。

    Correctness = Σscore / (2·n_judged)，对「部分对」有分辨力；
    ExactRate 防止靠部分对刷分；AbstainRate 单列——拒答（保守）与胡说（幻觉）
    的工程含义相反，混在一起看不出管线到底是谨慎还是在编。
    解析失败的判定从分母剔除并单列，记 0 分等于冤枉一条管线。
    """
    scored = [v for v in verdicts if v.score is not None]
    n_failed = len(verdicts) - len(scored)
    if not scored:
        return MetricValue(), MetricValue(), MetricValue(), n_failed

    n = len(scored)
    per_item_acc = [v.score / 2.0 for v in scored]
    correctness = sum(per_item_acc) / n
    corr_ci = bootstrap_ci(per_item_acc, n_boot=2_000, seed=0) if n >= 2 else (None, None)
    n_exact = sum(1 for v in scored if v.score == 2)
    n_abstain = sum(1 for v in scored if str(v.label).upper().endswith("ABSTAIN"))
    exact_low, exact_high = wilson_ci(n_exact, n)
    abstain_low, abstain_high = wilson_ci(n_abstain, n)
    return (
        MetricValue(mean=correctness, n=n, ci_low=corr_ci[0], ci_high=corr_ci[1]),
        MetricValue(mean=n_exact / n, n=n, ci_low=exact_low, ci_high=exact_high),
        MetricValue(mean=n_abstain / n, n=n, ci_low=abstain_low, ci_high=abstain_high),
        n_failed,
    )


def aggregate_citations(
    scores: Sequence[CitationScore],
) -> tuple[MetricValue, MetricValue, MetricValue, int]:
    """返回 (citation_f1, citation_precision, citation_recall, total_phantom_pages)。"""
    phantom = sum(s.phantom_pages for s in scores)
    ok = [s for s in scores if s.status == "ok" and s.f1 is not None]
    if not ok:
        return MetricValue(), MetricValue(), MetricValue(), phantom

    def _mv(vals: list[float]) -> MetricValue:
        m = sum(vals) / len(vals)
        lo, hi = bootstrap_ci(vals, n_boot=2_000, seed=0) if len(vals) >= 2 else (None, None)
        return MetricValue(mean=m, n=len(vals), ci_low=lo, ci_high=hi)

    return (
        _mv([float(s.f1) for s in ok]),
        _mv([float(s.precision) for s in ok if s.precision is not None]),
        _mv([float(s.recall) for s in ok if s.recall is not None]),
        phantom,
    )


def compare_pipelines(
    per_query: Mapping[str, Mapping[str, float]],
    *,
    bucket: str,
    metric: str,
    alpha: float = 0.05,
) -> list[Comparison]:
    """管线两两配对比较。per_query: {pipeline: {qid: value}}。

    同一批问题过多条管线是配对设计，用配对检验能拿回大量统计功效。只在两条管线
    都有值的 qid 上比较——用管线 A 的全集对管线 B 的子集是最常见的评测错误之一。
    """
    pipelines = sorted(per_query)
    comparisons: list[Comparison] = []
    for i, a in enumerate(pipelines):
        for b in pipelines[i + 1 :]:
            shared = sorted(set(per_query[a]) & set(per_query[b]))
            if not shared:
                continue
            values_a = [per_query[a][q] for q in shared]
            values_b = [per_query[b][q] for q in shared]
            low, high = paired_diff_ci(values_a, values_b)
            comparisons.append(
                Comparison(
                    bucket=bucket,
                    pipeline_a=a,
                    pipeline_b=b,
                    metric=metric,
                    diff=sum(values_a) / len(shared) - sum(values_b) / len(shared),
                    ci_low=low,
                    ci_high=high,
                    p_value=paired_randomization_p(values_a, values_b),
                    n=len(shared),
                )
            )

    # Holm 校正：桶内 3 条管线就是 3 次检验，不校正的话「至少一个 p<0.05」几乎必然发生
    if comparisons:
        flags = holm_bonferroni(
            {f"{c.pipeline_a}|{c.pipeline_b}": c.p_value for c in comparisons}, alpha=alpha
        )
        for c in comparisons:
            c.significant = flags.get(f"{c.pipeline_a}|{c.pipeline_b}", False)
    return comparisons


def conclusion_sentence(comparisons: Sequence[Comparison], bucket: str) -> str:
    """把一个桶的比较结果写成一句人话——报告的钩子句。

    「打平」必须是等价性判断（区间窄且跨 0），而不是「p 值不显著」；样本不足时如实
    写出所需效应量，不假装有结论。
    """
    relevant = [c for c in comparisons if c.bucket == bucket]
    if not relevant:
        return f"{bucket}：无数据"
    if all(c.n < MIN_BUCKET_N for c in relevant):
        n = max(c.n for c in relevant)
        return f"{bucket}：样本仅 {n} 题，不足以得出结论"

    significant = [c for c in relevant if c.significant]
    if not significant:
        widest = max((c.ci_high - c.ci_low) / 2 for c in relevant)
        return (
            f"{bucket}：各管线未见显著差异"
            f"（n={relevant[0].n}，当前样本量只能检出 {widest * 100:.0f} 个点以上的差距）"
        )

    best = max(significant, key=lambda c: abs(c.diff))
    winner, loser = (
        (best.pipeline_a, best.pipeline_b) if best.diff > 0 else (best.pipeline_b, best.pipeline_a)
    )
    return (
        f"{bucket}：{winner} 领先 {loser} {abs(best.diff) * 100:.0f} 个点"
        f"（{best.metric}，n={best.n}，p={best.p_value:.3f}）"
    )


def indexed_pages_of(index_records: Iterable) -> set[tuple[str, int]]:
    """从 IndexRecord 提取实际进入索引的 (doc_id, page_no) 集合，供失败三分解判断解析层丢失。

    优先使用 DocStat.indexed_pages（精确记录 chunk/图片块覆盖的页码，中间夹杂扫描页也不串位）；
    兼容早期未填 indexed_pages 的历史归档时回退到 1..pages_with_text 近似。
    """
    pages: set[tuple[str, int]] = set()
    for record in index_records:
        for doc in record.docs:
            doc_id = normalize_doc_id(doc.doc_id)
            explicit = getattr(doc, "indexed_pages", None)
            if explicit:
                pages.update((doc_id, int(p)) for p in explicit)
            else:
                pages.update((doc_id, p) for p in range(1, doc.pages_with_text + 1))
    return pages
