"""judge 与人工标注的一致率（SPEC §3.4 的 30 条标注在这里落地）。

**一次报四样，缺一不可**：3×3 混淆矩阵原始计数、accuracy 与 adjacent-accuracy、
QWK 与 LWK 两个都给、QWK 的 bootstrap 95% 百分位 CI。理由是三条：

- 裸 accuracy 在类别不平衡时虚高。好管线上 CORRECT 占 60~80%，一个「全判 CORRECT」的
  judge 也能拿 70% 的 accuracy，而 kappa 会接近 0，一眼看穿。
- k=3 + 二次权重下，QWK 对 (人工2, judge0) 这两个角落格极度敏感，n=30 时一条极端分歧
  就能拉低十几个点 —— 所以必须同时报 LWK 和矩阵原始计数，让读者自己看那一格。
- 忠实度侧的三个标签是**名义**的（supported / contradicted / not_enough_info 没有顺序），
  用加权 kappa 就等于凭空给它们排了个序，只能用普通 Cohen's κ，并且必须单报
  contradicted 这一类的 recall —— 真实数据里 supported 占 80%+，总体一致率会被多数类淹没。

样本量只有 30 时 CI 宽度普遍超过 ±0.2：这个数字只够说明「judge 达到可用水平」，不足以
支撑 judge 模型之间的优劣比较，更不足以支撑分域（table/scan）上的一致性结论。另外分层
抽样会让样本边缘分布偏离总体，而 κ 的 p_e 恰恰由边缘分布决定 → 分层样本上的 κ **不是**
总体 κ 的无偏估计，报告里必须写明「这是分层样本上的 κ」。
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, Field

from ragdoctor.core.schema import Query, RunRecord
from ragdoctor.eval.judge import JudgeVerdict
from ragdoctor.eval.prompts import LABEL_TO_SCORE
from ragdoctor.eval.stats import percentile, weighted_kappa

# 正确性侧：有序三档，下标 = LABEL_TO_SCORE 的分数。ABSTAIN 与 INCORRECT 同为 0 分，
# 在一致率矩阵里合并成一格；两者的区别由 AbstainRate 单独承担（那是另一个问题）。
CORRECTNESS_LEVELS: tuple[str, ...] = ("INCORRECT", "PARTIAL", "CORRECT")

# 忠实度侧：名义三类，顺序只是矩阵的行列次序，不代表大小。
FAITH_LEVELS: tuple[str, ...] = ("supported", "contradicted", "not_enough_info")

KappaWeight = Literal["linear", "quadratic", "nominal"]


class AgreementReport(BaseModel):
    """一份一致率报告。confusion 是原始计数（不是比例）——格子很小时百分比会骗人。"""

    n: int
    levels: list[str]
    confusion: list[list[int]] = Field(description="行 = 人工，列 = judge")
    accuracy: float
    adjacent_accuracy: float | None = Field(
        default=None, description="|h-j| <= 1；名义标签下无意义，为 None"
    )
    kappa: dict[str, float] = Field(default_factory=dict, description="退化时为 NaN，不是 1.0")
    kappa_ci: tuple[float, float] | None = None
    kappa_ci_weight: str = ""
    kappa_ci_degenerate_frac: float = Field(
        default=0.0, description="被丢弃的退化重抽比例，必须随 CI 一起写出来"
    )
    class_recall: dict[str, float | None] = Field(
        default_factory=dict, description="按人工标注分类的召回；该类人工一条都没有时为 None"
    )


def confusion_matrix(human: Sequence[int], judge: Sequence[int], *, k: int) -> list[list[int]]:
    """行 = 人工，列 = judge 的 k×k 计数矩阵。"""
    if len(human) != len(judge):
        raise ValueError(f"两侧标注数量不一致: {len(human)} vs {len(judge)}")
    matrix = [[0] * k for _ in range(k)]
    for h, j in zip(human, judge, strict=True):
        if not (0 <= h < k and 0 <= j < k):
            raise ValueError(f"标签下标必须在 [0, {k})，得到 human={h} judge={j}")
        matrix[h][j] += 1
    return matrix


def accuracy(matrix: Sequence[Sequence[int]]) -> float:
    total = sum(sum(row) for row in matrix)
    if total == 0:
        raise ValueError("矩阵为空，无法计算一致率")
    return sum(matrix[i][i] for i in range(len(matrix))) / total


def adjacent_accuracy(matrix: Sequence[Sequence[int]]) -> float:
    """|人工 - judge| <= 1 的比例。只对**有序**标签有意义。

    与 accuracy 一起看才有信息量：把一条 (人工2, judge0) 挪到 (人工2, judge1)，accuracy
    一点不变，QWK 却差 7.7 个点——adjacent-acc 正是那条差异的可读表述。
    """
    total = sum(sum(row) for row in matrix)
    if total == 0:
        raise ValueError("矩阵为空，无法计算一致率")
    close = sum(
        matrix[i][j] for i in range(len(matrix)) for j in range(len(matrix)) if abs(i - j) <= 1
    )
    return close / total


def class_recall(matrix: Sequence[Sequence[int]], index: int) -> float | None:
    """某一类在人工标注侧的召回：judge 找回了多少条人工标成该类的样本。"""
    row_total = sum(matrix[index])
    return matrix[index][index] / row_total if row_total else None


def kappa_from_matrix(
    matrix: Sequence[Sequence[int]], *, weight: KappaWeight = "quadratic"
) -> float:
    """由混淆矩阵算 kappa。

    linear / quadratic 直接展开成配对序列后交给 stats.weighted_kappa —— kappa 的公式在
    本仓库只有一份，绝不在这里复写第二遍。nominal（普通 Cohen's κ）不是加权 kappa 的
    特例（它的失配权重恒为 1，既非 |i-j| 也非 (i-j)²），只能单独算。
    """
    k = len(matrix)
    if weight != "nominal":
        human, judge = _expand(matrix)
        return weighted_kappa(human, judge, k=k, weight=weight)
    n = sum(sum(row) for row in matrix)
    if n == 0:
        raise ValueError("矩阵为空，无法计算一致率")
    rows = [sum(matrix[i]) for i in range(k)]
    cols = [sum(matrix[i][j] for i in range(k)) for j in range(k)]
    po = sum(matrix[i][i] for i in range(k)) / n
    pe = sum(rows[i] * cols[i] for i in range(k)) / (n * n)
    # 双方都只用一个类别时 pe == 1：「完全一致」是无信息的巧合，报 NaN 不报 1.0
    return float("nan") if math.isclose(pe, 1.0) else (po - pe) / (1 - pe)


def kappa_bootstrap_ci(
    human: Sequence[int],
    judge: Sequence[int],
    *,
    k: int,
    weight: KappaWeight = "quadratic",
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[tuple[float, float] | None, float]:
    """kappa 的 percentile bootstrap 区间，返回 (区间, 退化重抽比例)。

    重采样单位是「一条标注」。重抽样本可能退化（双方都只剩一个类别）→ kappa 为 NaN，
    这些重抽只能丢弃；丢弃比例必须跟着 CI 一起报出去，否则读者无从判断这个区间还剩多少
    有效信息。n=30 时退化比例通常很小，但一旦标签极度不平衡它会飙升，那时 CI 已不可信。
    """
    if len(human) != len(judge):
        raise ValueError(f"两侧标注数量不一致: {len(human)} vs {len(judge)}")
    n = len(human)
    if n == 0:
        raise ValueError("标注为空，无法 bootstrap")
    rng = random.Random(seed)
    values: list[float] = []
    degenerate = 0
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        matrix = confusion_matrix([human[i] for i in idx], [judge[i] for i in idx], k=k)
        value = kappa_from_matrix(matrix, weight=weight)
        if math.isnan(value):
            degenerate += 1
        else:
            values.append(value)
    if not values:
        return None, 1.0
    lo = percentile(values, 100 * alpha / 2)
    hi = percentile(values, 100 * (1 - alpha / 2))
    return (lo, hi), degenerate / n_boot


def correctness_agreement(
    human: Sequence[str | int],
    judge: Sequence[str | int],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
) -> AgreementReport:
    """正确性侧一致率：有序三档，QWK 与 LWK 都报，CI 挂在 QWK 上。

    标签可以传 "CORRECT" 这类枚举名，也可以直接传 0/1/2 分数。ABSTAIN 会与 INCORRECT
    并入 0 档——这是**有意**的：一致率衡量的是分数口径是否一致，拒答与胡说的区别由
    AbstainRate 单独报。
    """
    h = [_score_index(x) for x in human]
    j = [_score_index(x) for x in judge]
    matrix = confusion_matrix(h, j, k=len(CORRECTNESS_LEVELS))
    ci, degenerate = kappa_bootstrap_ci(
        h, j, k=len(CORRECTNESS_LEVELS), weight="quadratic", n_boot=n_boot, seed=seed
    )
    return AgreementReport(
        n=len(h),
        levels=list(CORRECTNESS_LEVELS),
        confusion=matrix,
        accuracy=accuracy(matrix),
        adjacent_accuracy=adjacent_accuracy(matrix),
        kappa={
            "quadratic": kappa_from_matrix(matrix, weight="quadratic"),
            "linear": kappa_from_matrix(matrix, weight="linear"),
        },
        kappa_ci=ci,
        kappa_ci_weight="quadratic",
        kappa_ci_degenerate_frac=degenerate,
        class_recall={
            name: class_recall(matrix, i) for i, name in enumerate(CORRECTNESS_LEVELS)
        },
    )


def faithfulness_agreement(
    human: Sequence[str],
    judge: Sequence[str],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
) -> AgreementReport:
    """忠实度侧一致率：**断言层**标注（30 题 × 3~4 条 ≈ 100~120 个三分类观测）。

    标签是名义的，所以只报普通 Cohen's κ，不报 adjacent-acc（相邻在这里没有定义）。
    contradicted 的 class_recall 必须看：它是稀有类，总体一致率发现不了 judge 把矛盾
    全判成 not_enough_info 这种失效。
    """
    h = [_level_index(x, FAITH_LEVELS) for x in human]
    j = [_level_index(x, FAITH_LEVELS) for x in judge]
    matrix = confusion_matrix(h, j, k=len(FAITH_LEVELS))
    ci, degenerate = kappa_bootstrap_ci(
        h, j, k=len(FAITH_LEVELS), weight="nominal", n_boot=n_boot, seed=seed
    )
    return AgreementReport(
        n=len(h),
        levels=list(FAITH_LEVELS),
        confusion=matrix,
        accuracy=accuracy(matrix),
        adjacent_accuracy=None,
        kappa={"nominal": kappa_from_matrix(matrix, weight="nominal")},
        kappa_ci=ci,
        kappa_ci_weight="nominal",
        kappa_ci_degenerate_frac=degenerate,
        class_recall={name: class_recall(matrix, i) for i, name in enumerate(FAITH_LEVELS)},
    )


def stratified_sample(
    verdicts: Sequence[JudgeVerdict],
    queries: Mapping[str, Query],
    *,
    n: int = 30,
    min_per_label: int = 5,
    seed: int = 0,
) -> list[str]:
    """先按 meta.type 分层、再在每层内按 judge 标签分层地抽 qid。

    保证每个标签档至少 min_per_label 条（尤其 PARTIAL：它是边界最模糊的一档，随机抽样
    很可能一条都抽不到，而一致率的争议全在那里）。可用样本不足时**返回更少的条数**，
    不重复抽也不放宽标签约束——凑数会让「30 条」这个说法失真。

    UNPARSABLE 不进抽样池：没有 judge 标签就无从比对。verdicts 必须来自同一条管线，
    否则同一个 qid 会以不同标签重复入池，分层比例失真。
    """
    pipelines = {v.pipeline for v in verdicts}
    if len(pipelines) > 1:
        raise ValueError(f"一次只能对一条管线抽样，收到 {sorted(pipelines)}")
    if n < 1 or min_per_label < 0:
        raise ValueError("n 必须为正，min_per_label 不能为负")

    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[str]] = {}
    for verdict in verdicts:
        if verdict.label == "UNPARSABLE":
            continue
        query = queries.get(verdict.qid)
        bucket = str(query.meta.get("type", "unknown")) if query else "unknown"
        strata.setdefault((bucket, verdict.label), []).append(verdict.qid)
    for qids in strata.values():
        rng.shuffle(qids)

    chosen: list[str] = []
    seen: set[str] = set()

    def take(keys: Sequence[tuple[str, str]], limit: int) -> None:
        """在给定层之间轮转取样，避免单一 type 或单一标签占满配额。"""
        cursors = dict.fromkeys(keys, 0)
        while len(chosen) < limit:
            progressed = False
            for key in keys:
                if len(chosen) >= limit:
                    break
                pool = strata.get(key, [])
                while cursors[key] < len(pool):
                    qid = pool[cursors[key]]
                    cursors[key] += 1
                    if qid not in seen:
                        seen.add(qid)
                        chosen.append(qid)
                        progressed = True
                        break
            if not progressed:
                return

    labels = sorted({label for _, label in strata})
    for label in labels:  # 第一轮：把每个标签档的下限先占住
        keys = sorted(key for key in strata if key[1] == label)
        take(keys, min(n, len(chosen) + min_per_label))
    take(sorted(strata), n)  # 第二轮：剩余配额在全部层之间轮转
    return chosen


def annotation_rows(
    records: Sequence[RunRecord], queries: Mapping[str, Query], qids: Sequence[str] | None = None
) -> list[dict[str, str]]:
    """导出人工标注表：只含 question / reference_answer / answer + 空的 human_label。

    **绝不导出 judge 的 label 与 reason**——锚定效应会让标注者顺着 judge 的判定写，一致率
    就成了自证。函数签名里根本拿不到 JudgeVerdict，用类型把这条纪律固化下来。
    """
    wanted = list(qids) if qids is not None else [r.qid for r in records]
    order = {qid: i for i, qid in enumerate(wanted)}
    rows = [
        {
            "qid": record.qid,
            "pipeline": record.pipeline,
            "question": record.question,
            "reference_answer": (queries[record.qid].reference_answer or "")
            if record.qid in queries
            else "",
            "answer": record.answer,
            "human_label": "",
        }
        for record in records
        if record.qid in order
    ]
    rows.sort(key=lambda row: order[row["qid"]])
    return rows


def _expand(matrix: Sequence[Sequence[int]]) -> tuple[list[int], list[int]]:
    """混淆矩阵 → 配对序列。kappa 只依赖计数，展开是精确的。"""
    human: list[int] = []
    judge: list[int] = []
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            human.extend([i] * count)
            judge.extend([j] * count)
    return human, judge


def _score_index(label: str | int) -> int:
    if isinstance(label, bool):  # bool 是 int 的子类，静默当成 0/1 会很难查
        raise ValueError("标签不能是 bool")
    if isinstance(label, int):
        if not 0 <= label < len(CORRECTNESS_LEVELS):
            raise ValueError(f"分数必须在 [0, {len(CORRECTNESS_LEVELS)})，得到 {label}")
        return label
    text = label.strip().upper()
    if text not in LABEL_TO_SCORE:
        raise ValueError(f"未知的正确性标签: {label!r}，可选 {sorted(LABEL_TO_SCORE)}")
    return LABEL_TO_SCORE[text]


def _level_index(label: str, levels: Sequence[str]) -> int:
    text = str(label).strip().lower()
    if text not in levels:
        raise ValueError(f"未知标签: {label!r}，可选 {list(levels)}")
    return levels.index(text)
