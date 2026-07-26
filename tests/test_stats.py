"""eval/stats 测试。黄金数值来自 docs/M2-eval-design.md §5 的实测。"""

import math

import pytest

from ragdoctor.eval.stats import (
    bootstrap_ci,
    holm_bonferroni,
    paired_diff_ci,
    paired_randomization_p,
    percentile,
    weighted_kappa,
    wilson_ci,
)

# 20 个延迟样本，用于百分位口径测试
LATENCIES = [100, 120, 130, 150, 160, 180, 200, 220, 240, 260,
             280, 300, 320, 360, 400, 450, 520, 700, 900, 2000]


class TestPercentile:
    def test_nearest_rank_returns_observed_values(self):
        assert percentile(LATENCIES, 50) == 260  # ceil(0.5*20)=10 → 第 10 个
        assert percentile(LATENCIES, 95) == 900  # ceil(0.95*20)=19 → 倒数第二个
        assert percentile(LATENCIES, 100) == 2000

    def test_never_invents_a_value(self):
        """线性插值会给出 955.0——一个从未发生过的延迟。P95 必须是真实观测。"""
        for q in (50, 90, 95, 99):
            assert percentile(LATENCIES, q) in LATENCIES

    def test_single_sample(self):
        assert percentile([42.0], 95) == 42.0

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="样本为空"):
            percentile([], 50)

    def test_out_of_range_q(self):
        with pytest.raises(ValueError, match="百分位"):
            percentile([1.0], 101)


class TestWilsonCI:
    def test_all_success_not_degenerate(self):
        """15 题全对时正态近似给 [1,1]（宣称不可能失败），Wilson 给出合理下界。"""
        low, high = wilson_ci(15, 15)
        assert (low, high) == pytest.approx((0.7961, 1.0), abs=1e-4)

    def test_all_failure(self):
        assert wilson_ci(0, 15) == pytest.approx((0.0, 0.2039), abs=1e-4)

    def test_typical(self):
        assert wilson_ci(38, 40) == pytest.approx((0.8350, 0.9862), abs=1e-4)

    def test_bounds_clamped_to_unit_interval(self):
        for s, n in [(0, 1), (1, 1), (1, 2), (99, 100)]:
            low, high = wilson_ci(s, n)
            assert 0.0 <= low <= high <= 1.0

    def test_invalid_inputs(self):
        with pytest.raises(ValueError):
            wilson_ci(5, 0)
        with pytest.raises(ValueError):
            wilson_ci(6, 5)


class TestBootstrap:
    def test_deterministic_with_seed(self):
        values = [0.1, 0.5, 0.9, 0.3, 0.7]
        assert bootstrap_ci(values, n_boot=500, seed=7) == bootstrap_ci(
            values, n_boot=500, seed=7
        )

    def test_interval_brackets_mean(self):
        values = [0.2, 0.4, 0.6, 0.8, 0.5, 0.3, 0.7, 0.5]
        low, high = bootstrap_ci(values, n_boot=2000, seed=0)
        assert low <= sum(values) / len(values) <= high

    def test_constant_sample_gives_zero_width(self):
        assert bootstrap_ci([0.5] * 10, n_boot=200) == pytest.approx((0.5, 0.5))

    def test_single_value(self):
        assert bootstrap_ci([0.42]) == (0.42, 0.42)


class TestPairedComparison:
    def test_paired_diff_ci_excludes_zero_for_consistent_win(self):
        """A 每题都比 B 好 0.2：区间不该跨 0。"""
        a = [0.5, 0.6, 0.7, 0.8, 0.9, 0.55, 0.65, 0.75]
        b = [x - 0.2 for x in a]
        low, high = paired_diff_ci(a, b, n_boot=2000, seed=0)
        assert low > 0 and high == pytest.approx(0.2, abs=1e-9)

    def test_paired_diff_ci_spans_zero_for_noise(self):
        a = [0.5, 0.9, 0.2, 0.7, 0.4, 0.8]
        b = [0.6, 0.8, 0.3, 0.6, 0.5, 0.7]
        low, high = paired_diff_ci(a, b, n_boot=2000, seed=0)
        assert low < 0 < high

    def test_randomization_exhaustive_for_small_n(self):
        """n≤18 走穷举，结果精确且与种子无关。"""
        a = [1.0] * 6
        b = [0.0] * 6
        p1 = paired_randomization_p(a, b, seed=1)
        p2 = paired_randomization_p(a, b, seed=99)
        assert p1 == p2
        assert p1 == pytest.approx(2 / 2**6)  # 只有全正/全负两种翻转达到极值

    def test_randomization_no_difference_gives_p_one(self):
        vals = [0.3, 0.5, 0.7, 0.2]
        assert paired_randomization_p(vals, vals) == 1.0

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="长度不一致"):
            paired_randomization_p([1.0, 2.0], [1.0])


class TestHolmBonferroni:
    def test_smallest_p_survives_strictest_threshold(self):
        result = holm_bonferroni({"a_vs_b": 0.001, "a_vs_c": 0.03, "b_vs_c": 0.60})
        assert result == {"a_vs_b": True, "a_vs_c": False, "b_vs_c": False}

    def test_step_down_stops_at_first_failure(self):
        """0.02 > 0.05/3 → 后续即使 p 很小也全部判不显著（step-down 语义）。"""
        result = holm_bonferroni({"x": 0.02, "y": 0.021, "z": 0.022})
        assert not any(result.values())

    def test_all_significant(self):
        assert all(holm_bonferroni({"x": 0.001, "y": 0.002}).values())

    def test_empty(self):
        assert holm_bonferroni({}) == {}


class TestWeightedKappa:
    def test_perfect_agreement(self):
        assert weighted_kappa([0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2]) == pytest.approx(1.0)

    def test_ordered_categories_penalize_by_distance(self):
        """把「对」判成「部分对」应比判成「错」扣得少——普通 kappa 做不到这个区分。"""
        human = [2, 2, 2, 0, 0, 0]
        near = weighted_kappa(human, [2, 2, 1, 0, 0, 1])
        far = weighted_kappa(human, [2, 2, 0, 0, 0, 2])
        assert near > far

    def test_single_category_returns_nan_not_one(self):
        """双方都只用一个类别时「完全一致」是无信息的巧合，打成 1.0 会误导。"""
        assert math.isnan(weighted_kappa([1, 1, 1], [1, 1, 1]))

    def test_linear_vs_quadratic_weights_differ(self):
        human = [0, 1, 2, 0, 1, 2, 0, 2]
        judge = [0, 2, 2, 1, 1, 0, 0, 2]
        assert weighted_kappa(human, judge, weight="linear") != pytest.approx(
            weighted_kappa(human, judge, weight="quadratic")
        )

    def test_invalid_label_raises(self):
        with pytest.raises(ValueError, match="标签"):
            weighted_kappa([0, 3], [0, 1])

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="数量不一致"):
            weighted_kappa([0, 1], [0])
