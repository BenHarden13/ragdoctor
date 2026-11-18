"""评测层共用的统计工具（纯 stdlib，不引 scipy）。

这里的每个函数都对应一条「小样本诚实性」纪律——分域报告每桶可能只有 10~30 题
（SPEC §3.3），在这个量级上用错统计量就会把噪声写成结论：

- 百分位用 nearest-rank 而非线性插值：报出去的延迟必须是真实观测到的值
- 比例型指标用 Wilson 区间：n=15 全对时正态近似给 [1,1]，是明显的假象
- 管线两两比较用配对 sign-flip 置换检验：同一批问题过多条管线是配对设计，
  用独立样本检验会白扔统计功效（Smucker et al., CIKM'07 比较了各种检验，
  randomization / bootstrap / t 实用等价，而 Wilcoxon 与 sign test 不推荐）
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np

# 95% 双侧正态分位数。只用于 Wilson 区间，写死避免为一个常数引入 scipy。
_Z_95 = 1.959963984540054


def percentile(samples: Sequence[float], q: float) -> float:
    """nearest-rank 百分位：返回一个**真实观测到**的样本值。

    n = ceil(q/100 × N)，取排序后第 n 个（1-based），等价于
    numpy.percentile(x, q, method="inverted_cdf")。

    不用 numpy 的默认线性插值：20 个延迟样本里只有 900 和 2000 时，默认插值给出
    955.0——一个从未发生过的延迟。SRE 侧的事实标准（HdrHistogram)也是 nearest-rank。
    代价是 P50 在偶数样本下取偏小的那个而不做平均，所以报表里一律叫 P50 不叫中位数。
    """
    if not samples:
        raise ValueError("样本为空，无法计算百分位")
    if not 0 <= q <= 100:
        raise ValueError(f"百分位 q 必须在 [0, 100]，得到 {q}")
    ordered = sorted(samples)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return float(ordered[rank - 1])


def wilson_ci(successes: int, n: int, *, z: float = _Z_95) -> tuple[float, float]:
    """比例的 Wilson 置信区间（Hit@k、ExactRate 这类 0/1 指标用它）。

    正态近似（p̂ ± z·√(p̂(1-p̂)/n)）在 p̂ 贴边时会退化成零宽区间——15 题全对就报
    「95% 置信区间 [1.00, 1.00]」，等于宣称不可能失败。Wilson 把区间往中心拉，
    边界情形仍给出合理宽度。
    """
    if n <= 0:
        raise ValueError("样本量必须为正")
    if not 0 <= successes <= n:
        raise ValueError(f"successes({successes}) 必须在 [0, {n}]")
    p = successes / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_ci(
    values: Sequence[float], *, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """均值的 percentile bootstrap 区间（向量化实现，分批控内存）。重采样的单位是**题**。"""
    if not values:
        raise ValueError("样本为空，无法 bootstrap")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    rng = np.random.default_rng(seed)
    batch = max(1, min(n_boot, 2_000_000 // n))
    parts: list[np.ndarray] = []
    done = 0
    while done < n_boot:
        cur = min(batch, n_boot - done)
        idx = rng.integers(0, n, size=(cur, n))
        parts.append(arr[idx].mean(axis=1))
        done += cur
    means = np.sort(np.concatenate(parts)).tolist()
    return _percentile_of_sorted(means, 100 * alpha / 2), _percentile_of_sorted(
        means, 100 * (1 - alpha / 2)
    )


def paired_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """配对差值（a - b）均值的 bootstrap 区间。a、b 必须按 qid 对齐。

    重采样题目索引后**同时**取 a[i] 与 b[i]，保住配对结构。判断差异是否显著要看
    这个区间是否跨 0——绝不能改看两条边际区间是否重叠，那个判据过于保守。
    """
    if len(a) != len(b):
        raise ValueError(f"配对样本长度不一致: {len(a)} vs {len(b)}")
    return bootstrap_ci(
        [x - y for x, y in zip(a, b, strict=True)], n_boot=n_boot, alpha=alpha, seed=seed
    )


def paired_randomization_p(
    a: Sequence[float], b: Sequence[float], *, n_perm: int = 10_000, seed: int = 0
) -> float:
    """配对 sign-flip 置换检验，双侧 p 值。

    零假设：A、B 在每道题上的差值符号可任意翻转（即两条管线无系统差异）。
    统计量取均值差，与报表里展示的差值口径一致——统计量和展示值不一致是
    显著性检验最常见的误用。

    n ≤ 18 时穷举全部 2ⁿ 种翻转得到精确 p；更大规模用蒙特卡洛，此时 p 的分辨率
    下限是 1/n_perm，别报出比它更小的数。
    """
    if len(a) != len(b):
        raise ValueError(f"配对样本长度不一致: {len(a)} vs {len(b)}")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    n = len(diffs)
    if n == 0:
        raise ValueError("样本为空，无法检验")
    diffs_arr = np.asarray(diffs, dtype=np.float64)
    observed = float(np.abs(diffs_arr.mean()))

    if n <= 18:  # 2^18 = 262144，位运算向量化穷举 < 4ms
        bits = (np.arange(1 << n, dtype=np.uint32)[:, None] & (1 << np.arange(n, dtype=np.uint32))) > 0
        signs = np.where(bits, 1.0, -1.0)
        means = np.abs(signs @ diffs_arr) / n
        extreme = int(np.sum(means >= observed - 1e-12))
        return extreme / float(1 << n)

    rng = np.random.default_rng(seed)
    batch = max(1, min(n_perm, 2_000_000 // n))
    extreme = 0
    done = 0
    while done < n_perm:
        cur = min(batch, n_perm - done)
        signs = np.where(rng.random((cur, n)) < 0.5, 1.0, -1.0)
        means = np.abs(signs @ diffs_arr) / n
        extreme += int(np.sum(means >= observed - 1e-12))
        done += cur
    return extreme / n_perm


def holm_bonferroni(pvalues: Mapping[str, float], *, alpha: float = 0.05) -> dict[str, bool]:
    """Holm-Bonferroni 校正，返回「该比较是否显著」。

    桶内 3 条管线两两比较就是 3 次检验，4 个桶就是 12 次——不校正的话
    「至少一个 p<0.05」几乎必然发生。Holm 比 Bonferroni 有更高的功效且同样严格。
    """
    if not pvalues:
        return {}
    ordered = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(ordered)
    result: dict[str, bool] = {}
    still_significant = True
    for i, (name, p) in enumerate(ordered):
        # 一旦某个假设未通过，其后（p 值更大的）全部判为不显著
        still_significant = still_significant and p <= alpha / (m - i)
        result[name] = still_significant
    return result


def weighted_kappa(
    human: Sequence[int],
    judge: Sequence[int],
    *,
    k: int = 3,
    weight: Literal["linear", "quadratic"] = "quadratic",
) -> float:
    """有序类别的加权 Cohen's kappa（SPEC §3.4 的 judge-人工一致率用它）。

    裸 accuracy 在类别不平衡时虚高（八成题都是「对」时，一个永远答「对」的
    judge 也有 0.8）；而 0/1/2 是**有序**类别——把「对」判成「部分对」比判成「错」
    错得轻，普通 kappa 一视同仁，所以用加权版（默认二次权重，对大偏差惩罚更重）。

    双方都只用了一个类别时期望一致度为 0，返回 NaN 而不是 1.0——那种情况下
    「完全一致」是无信息的巧合，打印成满分会误导。
    """
    if len(human) != len(judge):
        raise ValueError(f"两侧标注数量不一致: {len(human)} vs {len(judge)}")
    n = len(human)
    if n == 0:
        raise ValueError("标注为空，无法计算一致率")

    observed = [[0.0] * k for _ in range(k)]
    for h, j in zip(human, judge, strict=True):
        if not (0 <= h < k and 0 <= j < k):
            raise ValueError(f"标签必须在 [0, {k})，得到 human={h} judge={j}")
        observed[h][j] += 1.0

    row = [sum(observed[i]) for i in range(k)]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = abs(i - j) if weight == "linear" else (i - j) ** 2
            num += w * observed[i][j]
            den += w * row[i] * col[j] / n
    return float("nan") if den == 0 else 1.0 - num / den


def _percentile_of_sorted(ordered: list[float], q: float) -> float:
    """已排序序列的 nearest-rank 百分位（bootstrap 内部用，避免重复排序）。"""
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return float(ordered[rank - 1])
