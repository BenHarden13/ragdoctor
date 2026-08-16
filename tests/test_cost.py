"""eval/cost 测试：三个 basis 的钱公式、阶梯选档、缺价格传播、延迟剔除。

手算数值来自 docs/M2-eval-design.md §8.1（百炼/SiliconFlow 2026-07-26 实测价），
成本层是纯函数，全部测试不需要 MockTransport，也不发任何请求。

每个 class 对应一类**曾经踩过或最容易踩的坑**，而不是对应一个函数：
阶梯当累进税、cached 用加法、逐条 round、缺价格算 0、缓存命中的近零延迟混进 P95。
"""

import json

import pytest
import yaml
from pydantic import ValidationError

from ragdoctor.core.config import (
    ModelPrice,
    PriceTable,
    PriceTier,
    load_pipeline,
    load_prices,
)
from ragdoctor.core.schema import (
    Chunk,
    DocStat,
    IndexRecord,
    RetrievalResult,
    RunRecord,
    TokenUsage,
)
from ragdoctor.eval.cost import (
    ALL_GROUP,
    COST_SPEC_VERSION,
    PriceLookupError,
    aggregate_costs,
    aggregate_latency,
    calibrate_embed_tokens,
    compute_cost_rmb,
    cost_per_1k_pages_rmb,
    effective_embed_tokens,
    index_cost,
    latency_summary,
    load_records,
    record_cost,
    recost,
    resolve_tier,
    snapshot_prices,
    stage_cost_rmb,
)
from ragdoctor.eval.stats import percentile

RUN_SUBDIR = "exp1"

BUILTIN = load_prices()
FLASH = BUILTIN.lookup("qwen3.7-flash", "bailian")  # 三档 32K/256K/1M
SF_FLASH = BUILTIN.lookup("deepseek-ai/DeepSeek-V4-Flash", "siliconflow")  # 1.0/2.0，缓存 0.02
JUDGE = BUILTIN.lookup("Qwen/Qwen3.5-397B-A17B", "siliconflow")


def usage(**kwargs) -> TokenUsage:
    """默认是一次真实计费调用（requests=1）；测本地缓存命中时显式传 requests=0。"""
    kwargs.setdefault("model", "qwen3.7-flash")
    kwargs.setdefault("provider", "bailian")
    kwargs.setdefault("requests", 1)
    kwargs.setdefault("attempts", kwargs["requests"])
    return TokenUsage(**kwargs)


def make_record(qid: str = "q1", pipeline: str = "baseline", **kwargs) -> RunRecord:
    return RunRecord(
        qid=qid,
        pipeline=pipeline,
        question="年报里的净利润是多少？",
        answer="12 亿元（《annual.pdf》第 3 页）",
        retrieval=RetrievalResult(qid=qid),
        **kwargs,
    )


def table(models: dict[str, ModelPrice]) -> PriceTable:
    """构造临时价格表（key 必须是 provider:model 形式）。"""
    return PriceTable(version=2, models=models)


class TestResolveTier:
    """阶梯不是累进税——这一组是本层最贵的 bug 的防线。"""

    def test_boundary_is_inclusive(self):
        assert resolve_tier(FLASH, 32_000).max_input_tokens == 32_000
        assert resolve_tier(FLASH, 32_001).max_input_tokens == 256_000

    def test_manual_example_picks_second_tier(self):
        assert resolve_tier(FLASH, 100_000).max_input_tokens == 256_000

    def test_beyond_last_tier_raises(self):
        """超出最后一档不是「按最贵的算」，是价格表漏了一档——必须炸出来。"""
        with pytest.raises(PriceLookupError, match="超出全部档位"):
            resolve_tier(FLASH, 2_000_000)

    def test_empty_tiers_raises(self):
        with pytest.raises(PriceLookupError, match="没有任何档位"):
            resolve_tier(ModelPrice(), 100)

    def test_hour_billing_rejected(self):
        price = ModelPrice(billing="hour", hourly_rmb=2.0)
        with pytest.raises(ValueError, match="compute_cost_rmb"):
            resolve_tier(price, 100)

    def test_unsorted_tiers_rejected_at_load(self):
        """档位顺序错了会静默选中错误的档（价格差 3 倍），所以在校验层就拒绝。"""
        with pytest.raises(ValidationError, match="升序"):
            ModelPrice(
                tiers=[
                    PriceTier(max_input_tokens=256_000, input_per_mtok_rmb=0.6),
                    PriceTier(max_input_tokens=32_000, input_per_mtok_rmb=0.2),
                ]
            )

    def test_unbounded_tier_must_be_last(self):
        with pytest.raises(ValidationError, match="最后一档"):
            ModelPrice(
                tiers=[
                    PriceTier(max_input_tokens=None, input_per_mtok_rmb=0.6),
                    PriceTier(max_input_tokens=32_000, input_per_mtok_rmb=0.2),
                ]
            )


class TestStageCostList:
    """§8.1 的手算示例，逐条钉死。"""

    def test_second_tier_manual_example(self):
        u = usage(prompt_tokens=100_000, completion_tokens=1_000)
        assert stage_cost_rmb(u, FLASH) == pytest.approx(100_000 * 0.6 / 1e6 + 1_000 * 2.4 / 1e6)
        assert stage_cost_rmb(u, FLASH) == pytest.approx(0.0624)

    def test_not_progressive_tax(self):
        """反例断言：照个税思路分段累加会给出别的数（0.0472 而非 0.0624）。"""
        u = usage(prompt_tokens=100_000, completion_tokens=1_000)
        progressive = (32_000 * 0.2 + 68_000 * 0.6 + 1_000 * 2.4) / 1e6
        assert stage_cost_rmb(u, FLASH) != pytest.approx(progressive)
        assert stage_cost_rmb(u, FLASH) > progressive

    def test_first_tier_manual_example(self):
        u = usage(prompt_tokens=30_000, completion_tokens=1_000)
        assert stage_cost_rmb(u, FLASH) == pytest.approx(0.0068)

    def test_judge_single_correctness_call(self):
        """§8.1 的 judge 成本账：1100 in / 120 out → ¥0.00218 一条。"""
        u = usage(model="Qwen/Qwen3.5-397B-A17B", provider="siliconflow",
                  prompt_tokens=1_100, completion_tokens=120)
        assert stage_cost_rmb(u, JUDGE) == pytest.approx(1_100 * 1.2 / 1e6 + 120 * 7.2 / 1e6)

    def test_judge_faithfulness_two_calls(self):
        """faithfulness 每题两次调用（拆解 + 逐条判定）：¥0.01290/题/管线，是 judge 成本的大头。"""
        decompose = usage(model="Qwen/Qwen3.5-397B-A17B", provider="siliconflow",
                          prompt_tokens=550, completion_tokens=250)
        verify = usage(model="Qwen/Qwen3.5-397B-A17B", provider="siliconflow",
                       prompt_tokens=6_000, completion_tokens=450)
        total = stage_cost_rmb(decompose, JUDGE) + stage_cost_rmb(verify, JUDGE)
        assert total == pytest.approx(0.01290)

    def test_discount_applies(self):
        """限时折扣与原价分开存：算钱时才乘上去，改一个字段就能撤销活动。"""
        plus = BUILTIN.lookup("qwen3.7-plus", "bailian")
        u = usage(model="qwen3.7-plus", prompt_tokens=1_000, completion_tokens=100)
        assert plus.discount == 0.8
        assert stage_cost_rmb(u, plus) == pytest.approx((1_000 * 2.0 + 100 * 8.0) / 1e6 * 0.8)


class TestBasisSemantics:
    """list 是标准成本、billed 是本次账单，两者的差别必须在数字上看得见。"""

    def test_list_charges_cached_tokens_at_miss_price(self):
        """C1：cached 当 0 处理（即全部按未命中价），因为用户的生产环境没有我的缓存红利。"""
        u = usage(model="deepseek-ai/DeepSeek-V4-Flash", provider="siliconflow",
                  prompt_tokens=1_000, cached_tokens=800, completion_tokens=100)
        assert stage_cost_rmb(u, SF_FLASH, basis="list") == pytest.approx(
            (1_000 * 1.0 + 100 * 2.0) / 1e6
        )

    def test_billed_applies_cache_hit_price(self):
        u = usage(model="deepseek-ai/DeepSeek-V4-Flash", provider="siliconflow",
                  prompt_tokens=1_000, cached_tokens=800, completion_tokens=100)
        expected = (200 * 1.0 + 800 * 0.02 + 100 * 2.0) / 1e6
        assert stage_cost_rmb(u, SF_FLASH, basis="billed") == pytest.approx(expected)

    def test_billable_in_is_subtraction_not_addition(self):
        """C3：prompt_tokens 已含 cached，写成 prompt + cached 就是重复计费。"""
        u = usage(model="deepseek-ai/DeepSeek-V4-Flash", provider="siliconflow",
                  prompt_tokens=1_000, cached_tokens=800, completion_tokens=0)
        double_billed = (1_000 * 1.0 + 800 * 0.02) / 1e6
        assert stage_cost_rmb(u, SF_FLASH, basis="billed") != pytest.approx(double_billed)
        assert stage_cost_rmb(u, SF_FLASH, basis="billed") < double_billed

    def test_local_cache_hit_is_free_only_in_billed(self):
        """C2：本项目 DiskCache 命中一分不付，但标准成本照算——否则重跑一次卖点数字归零。"""
        u = usage(prompt_tokens=10_000, completion_tokens=500, requests=0, attempts=0)
        assert stage_cost_rmb(u, FLASH, basis="billed") == 0.0
        assert stage_cost_rmb(u, FLASH, basis="list") > 0

    def test_cache_write_can_be_more_expensive(self):
        """百炼显式缓存创建按 125%：只创建不命中就是净亏损，公式不能假设缓存一定省钱。"""
        plus = BUILTIN.lookup("qwen3.7-plus", "bailian")
        u = usage(model="qwen3.7-plus", prompt_tokens=1_000, cache_write_tokens=1_000)
        billed = stage_cost_rmb(u, plus, basis="billed")
        assert billed == pytest.approx(1_000 * 2.0 * 1.25 / 1e6 * 0.8)
        assert billed > stage_cost_rmb(u, plus, basis="list")

    def test_all_bases_pick_the_same_tier(self):
        """档位按含 cached 的 prompt_tokens 选：用 billable_in 选档会掉进便宜档，凭空少算钱。"""
        price = ModelPrice(
            tiers=[
                PriceTier(max_input_tokens=32_000, input_per_mtok_rmb=0.2),
                PriceTier(max_input_tokens=None, input_per_mtok_rmb=0.6, cache_hit_multiplier=0.2),
            ]
        )
        u = usage(prompt_tokens=100_000, cached_tokens=90_000)
        correct = (10_000 * 0.6 + 90_000 * 0.6 * 0.2) / 1e6
        wrong_tier = (10_000 * 0.2 + 90_000 * 0.2 * 0.2) / 1e6  # 按 billable_in=10000 选档
        assert stage_cost_rmb(u, price, basis="billed") == pytest.approx(correct)
        assert stage_cost_rmb(u, price, basis="billed") != pytest.approx(wrong_tier)

    def test_cached_over_prompt_is_clamped_with_warning(self):
        """某家 provider 语义相反时不夹紧就会算出负成本；夹紧但必须告警。"""
        u = usage(model="deepseek-ai/DeepSeek-V4-Flash", provider="siliconflow",
                  prompt_tokens=100, cached_tokens=900)
        with pytest.warns(UserWarning, match="cached_tokens"):
            billed = stage_cost_rmb(u, SF_FLASH, basis="billed")
        assert billed == pytest.approx(100 * 0.02 / 1e6)

    def test_unknown_cache_price_falls_back_to_full_input(self):
        """折扣未知时按原价算：宁可高估，绝不把「打折」当「免费」。"""
        price = ModelPrice(tiers=[PriceTier(max_input_tokens=None, input_per_mtok_rmb=1.0)])
        u = usage(prompt_tokens=1_000, cached_tokens=1_000)
        assert stage_cost_rmb(u, price, basis="billed") == pytest.approx(1_000 * 1.0 / 1e6)

    def test_billed_prompt_tokens_override(self):
        """批级部分命中（embedding）：真实计费 token 走 billed_prompt_tokens，标准成本仍用冷启动值。"""
        u = usage(prompt_tokens=10_000, billed_prompt_tokens=2_000)
        assert stage_cost_rmb(u, FLASH, basis="billed") == pytest.approx(2_000 * 0.2 / 1e6)
        assert stage_cost_rmb(u, FLASH, basis="list") == pytest.approx(10_000 * 0.2 / 1e6)


class TestComputeCost:
    def test_gpu_hours(self):
        price = ModelPrice(billing="hour", hourly_rmb=2.5)
        assert compute_cost_rmb({"gpu_hours": 0.7}, price) == pytest.approx(1.75)

    def test_setup_hours_excluded(self):
        """权重下载/环境安装的卡时不随文档规模变化，摊进每千页会失真。"""
        price = ModelPrice(billing="hour", hourly_rmb=2.5)
        assert compute_cost_rmb({"gpu_hours": 0.7, "setup_gpu_hours": 10}, price) == pytest.approx(1.75)

    def test_unknown_key_raises(self):
        price = ModelPrice(billing="hour", hourly_rmb=2.5)
        with pytest.raises(ValueError, match="未知的计价资源"):
            compute_cost_rmb({"tpu_hours": 1.0}, price)

    def test_missing_unit_price_raises_lookup_error(self):
        """GPU 卡时故意留空 → 缺价格，绝不当 0 元（否则报告会说「P3 不要钱」）。"""
        with pytest.raises(PriceLookupError, match="hourly_rmb"):
            compute_cost_rmb({"gpu_hours": 0.7}, BUILTIN.lookup("colqwen2", "local"))


class TestRecordCost:
    def test_stage_and_model_breakdown(self):
        record = make_record(
            usage={
                "embed_query": usage(model="BAAI/bge-m3", provider="siliconflow", prompt_tokens=20),
                "retrieve": TokenUsage(),  # 纯本地阶段：没有模型也没有 token
                "generate": usage(model="deepseek-ai/DeepSeek-V4-Flash", provider="siliconflow",
                                  prompt_tokens=5_000, completion_tokens=150),
            }
        )
        breakdown = record_cost(record, BUILTIN)
        assert breakdown.spec_version == COST_SPEC_VERSION
        assert set(breakdown.by_stage_rmb) == {"embed_query", "generate"}
        assert breakdown.by_model_rmb["siliconflow:deepseek-ai/DeepSeek-V4-Flash"] == pytest.approx(
            (5_000 * 1.0 + 150 * 2.0) / 1e6
        )
        assert breakdown.free_models == ["siliconflow:BAAI/bge-m3"]
        assert breakdown.partial is False

    def test_missing_price_strict_raises(self):
        record = make_record(usage={"generate": usage(model="没这个模型", provider="siliconflow")})
        with pytest.raises(PriceLookupError, match="siliconflow:没这个模型"):
            record_cost(record, BUILTIN, strict=True)

    def test_missing_price_non_strict_marks_partial(self):
        """报告路径：一个陌生模型名不该让整份报告渲染失败，但那一格必须是 "?" 而不是 0.00。"""
        record = make_record(
            usage={
                "generate": usage(model="没这个模型", provider="siliconflow", prompt_tokens=1_000),
                "embed_query": usage(model="BAAI/bge-m3", provider="siliconflow", prompt_tokens=20),
            }
        )
        breakdown = record_cost(record, BUILTIN, strict=False)
        assert breakdown.partial is True
        assert breakdown.missing_prices == ["siliconflow:没这个模型"]
        assert "generate" not in breakdown.by_stage_rmb

    def test_free_model_costs_zero_but_is_recorded(self):
        record = make_record(
            usage={"embed": usage(model="BAAI/bge-m3", provider="siliconflow", prompt_tokens=700_000)}
        )
        breakdown = record_cost(record, BUILTIN)
        assert breakdown.total_rmb == 0.0
        assert breakdown.free_models == ["siliconflow:BAAI/bge-m3"]
        assert breakdown.partial is False

    def test_if_paid_uses_paid_equivalent(self):
        """§8.3 的报告句式：本次 ¥0（免费档），按 Pro/BAAI/bge-m3 ¥0.07/M 折算约 ¥0.049。"""
        record = make_record(
            usage={"embed": usage(model="BAAI/bge-m3", provider="siliconflow", prompt_tokens=700_000)}
        )
        shadow = record_cost(record, BUILTIN, basis="if_paid")
        assert shadow.total_rmb == pytest.approx(0.049)
        assert shadow.free_models == ["siliconflow:BAAI/bge-m3"]

    def test_if_paid_without_paid_equivalent_is_missing_not_zero(self):
        prices = table({"sf:free-model": ModelPrice(free=True, tiers=[PriceTier()])})
        record = make_record(usage={"embed": usage(model="free-model", provider="sf", prompt_tokens=100)})
        breakdown = record_cost(record, prices, basis="if_paid", strict=False)
        assert breakdown.partial is True
        assert breakdown.missing_prices == ["sf:free-model#paid_equivalent"]

    def test_if_paid_equals_list_for_paid_models(self):
        """影子成本只对免费档起作用；付费模型的 if_paid 必须与 list 一模一样，否则两列会互相矛盾。"""
        record = make_record(
            usage={"generate": usage(prompt_tokens=5_000, completion_tokens=150)}
        )
        assert record_cost(record, BUILTIN, basis="if_paid").total_rmb == pytest.approx(
            record_cost(record, BUILTIN, basis="list").total_rmb
        )

    def test_currency_mismatch_rejected(self):
        """C5：不允许代码里做汇率折算，官方就是两种货币分别定价。"""
        prices = table(
            {
                "openai:gpt": ModelPrice(
                    currency="USD", tiers=[PriceTier(max_input_tokens=None, input_per_mtok_rmb=1.0)]
                )
            }
        )
        record = make_record(usage={"generate": usage(model="gpt", provider="openai", prompt_tokens=10)})
        with pytest.raises(ValueError, match="禁止汇率折算"):
            record_cost(record, prices)

    def test_tier_overflow_non_strict_marks_partial(self):
        record = make_record(usage={"generate": usage(prompt_tokens=5_000_000)})
        breakdown = record_cost(record, BUILTIN, strict=False)
        assert breakdown.partial is True
        assert breakdown.missing_prices == ["bailian:qwen3.7-flash#tier"]


class TestIndexCost:
    def make_index(self, **kwargs) -> IndexRecord:
        defaults = dict(
            pipeline="baseline",
            docs=[DocStat(doc_id="a.pdf", pages=1_200, pages_with_text=800)],
            total_pages=1_200,
            total_pages_with_text=800,
            usage={
                "embed": usage(model="Pro/BAAI/bge-m3", provider="siliconflow", prompt_tokens=700_000)
            },
        )
        defaults.update(kwargs)
        return IndexRecord(**defaults)

    def test_per_1k_pages_denominator_is_physical_pages(self):
        """C12：分母含扫描页。用「有文本的页数」会让只读得懂文本的管线显得极便宜。"""
        index = self.make_index()
        got = cost_per_1k_pages_rmb(index, BUILTIN)
        assert got == pytest.approx(0.049 / 1_200 * 1_000)
        assert got != pytest.approx(0.049 / 800 * 1_000)

    def test_partial_returns_none_not_zero(self):
        index = self.make_index(usage={"embed": usage(model="没这个", provider="x", prompt_tokens=1)})
        assert cost_per_1k_pages_rmb(index, BUILTIN, strict=False) is None

    def test_zero_pages_returns_none(self):
        index = self.make_index(total_pages=0)
        assert cost_per_1k_pages_rmb(index, BUILTIN) is None

    def test_gpu_hours_need_explicit_price_key(self):
        index = self.make_index(compute={"gpu_hours": 0.7})
        breakdown = index_cost(index, BUILTIN, strict=False)
        assert breakdown.partial is True
        assert breakdown.missing_prices == ["<compute:baseline>"]

    def test_gpu_hours_with_unfilled_price_is_missing(self):
        index = self.make_index(compute={"gpu_hours": 0.7}, meta={"compute_price_key": "local:colqwen2"})
        breakdown = index_cost(index, BUILTIN, strict=False)
        assert breakdown.missing_prices == ["local:colqwen2#unit_price"]

    def test_gpu_hours_counted_when_price_filled(self):
        prices = table({"local:gpu": ModelPrice(billing="hour", hourly_rmb=2.5)})
        index = self.make_index(
            usage={}, compute={"gpu_hours": 0.7}, meta={"compute_price_key": "local:gpu"}
        )
        breakdown = index_cost(index, prices)
        assert breakdown.by_stage_rmb == {"compute": pytest.approx(1.75)}
        assert cost_per_1k_pages_rmb(index, prices) == pytest.approx(1.75 / 1_200 * 1_000)


class TestRoundingTrap:
    def test_float_accumulation_beats_per_record_round(self):
        """逐条 round 会系统性低估：单问 0.00024 元，round 到 4 位一条就少 17%。"""
        records = [
            make_record(
                qid=f"q{i}",
                usage={
                    "generate": usage(
                        model="deepseek-ai/DeepSeek-V4-Flash",
                        provider="siliconflow",
                        prompt_tokens=240,
                    )
                },
            )
            for i in range(300)
        ]
        summary = aggregate_costs(records, BUILTIN)[ALL_GROUP]
        assert summary.total_rmb == pytest.approx(0.072)

        rounded = sum(round(record_cost(r, BUILTIN).total_rmb, 4) for r in records)
        assert rounded == pytest.approx(0.06)
        assert (summary.total_rmb - rounded) / summary.total_rmb > 0.16


class TestAggregate:
    def test_group_by_pipeline(self):
        records = [
            make_record("q1", "baseline", usage={"generate": usage(prompt_tokens=1_000)}),
            make_record("q2", "strong", usage={"generate": usage(prompt_tokens=2_000)}),
        ]
        summaries = aggregate_costs(records, BUILTIN, group_by=lambda r: r.pipeline)
        assert set(summaries) == {"baseline", "strong"}
        assert summaries["strong"].mean_rmb == pytest.approx(2_000 * 0.2 / 1e6)

    def test_cache_discount_ratio_and_local_hit_rate_are_different_things(self):
        """provider 缓存红利（打折）与本地缓存全命中（白拿）必须分开报。"""
        provider_cached = make_record(
            "q1",
            usage={
                "generate": usage(
                    model="deepseek-ai/DeepSeek-V4-Flash",
                    provider="siliconflow",
                    prompt_tokens=1_000,
                    cached_tokens=1_000,
                )
            },
        )
        local_hit = make_record(
            "q2",
            usage={
                "generate": usage(
                    model="deepseek-ai/DeepSeek-V4-Flash",
                    provider="siliconflow",
                    prompt_tokens=1_000,
                    requests=0,
                    attempts=0,
                )
            },
        )
        summary = aggregate_costs([provider_cached, local_hit], BUILTIN)[ALL_GROUP]
        assert summary.total_rmb == pytest.approx(2 * 1_000 * 1.0 / 1e6)
        assert summary.billed_total_rmb == pytest.approx(1_000 * 0.02 / 1e6)
        assert summary.cache_discount_ratio == pytest.approx(0.01)
        assert summary.local_cache_hit_rate == pytest.approx(0.5)

    def test_full_local_cache_rerun_gives_zero_ratio(self):
        """全缓存重跑时 billed 是 0，那是「这轮没花钱」而不是「省了 100%」。"""
        records = [
            make_record(f"q{i}", usage={"generate": usage(prompt_tokens=1_000, requests=0, attempts=0)})
            for i in range(3)
        ]
        summary = aggregate_costs(records, BUILTIN)[ALL_GROUP]
        assert summary.cache_discount_ratio == 0.0
        assert summary.local_cache_hit_rate == 1.0
        assert summary.total_rmb > 0

    def test_underestimated_counts_retries(self):
        """超时重复计费在客户端不可观测，只能记 attempts 并把不确定性显式暴露。"""
        records = [
            make_record("q1", usage={"generate": usage(prompt_tokens=100, requests=1, attempts=3)}),
            make_record("q2", usage={"generate": usage(prompt_tokens=100)}),
            make_record("q3", usage={"generate": usage(prompt_tokens=100)},
                        meta={"cost_underestimated": True}),
        ]
        summary = aggregate_costs(records, BUILTIN)[ALL_GROUP]
        assert summary.n_underestimated == 2

    def test_mean_tokens_and_stage_means(self):
        records = [
            make_record("q1", usage={"generate": usage(prompt_tokens=1_000, completion_tokens=100)}),
            make_record("q2", usage={"generate": usage(prompt_tokens=3_000, completion_tokens=300)}),
        ]
        summary = aggregate_costs(records, BUILTIN)[ALL_GROUP]
        assert summary.mean_prompt_tokens == 2_000
        assert summary.mean_completion_tokens == 200
        assert summary.by_stage_mean_rmb["generate"] == pytest.approx(summary.mean_rmb)

    def test_missing_prices_bubble_up_by_default(self):
        record = make_record(usage={"generate": usage(model="没这个", provider="x", prompt_tokens=1)})
        summary = aggregate_costs([record], BUILTIN)[ALL_GROUP]
        assert summary.missing_prices == ["x:没这个"]
        assert summary.mean_rmb == 0.0  # 已知部分为空；报告靠 missing_prices 印 "?"


class TestSnapshotAndRecost:
    def write_run_dir(self, tmp_path, records, prices=BUILTIN):
        path = tmp_path / RUN_SUBDIR
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "runs.jsonl", "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n")
        if prices is not None:
            snapshot_prices(prices, path)
        return path

    def test_snapshot_round_trips(self, tmp_path):
        path = snapshot_prices(BUILTIN, tmp_path / "runs" / "exp1")
        with open(path, encoding="utf-8") as f:
            reloaded = PriceTable.model_validate(yaml.safe_load(f))
        assert reloaded == BUILTIN

    def test_recost_is_offline_and_groups_by_pipeline(self, tmp_path):
        records = [
            make_record("q1", "baseline", usage={"generate": usage(prompt_tokens=1_000)}),
            make_record("q2", "baseline", usage={"generate": usage(prompt_tokens=1_000)}),
            make_record("q3", "strong", usage={"generate": usage(prompt_tokens=1_000)}),
        ]
        run_dir = self.write_run_dir(tmp_path, records)
        summaries = recost(run_dir)
        assert set(summaries) == {"baseline", "strong"}
        assert summaries["baseline"].n == 2
        assert summaries["baseline"].total_rmb == pytest.approx(2 * 1_000 * 0.2 / 1e6)

    def test_recost_with_new_prices_changes_nothing_else(self, tmp_path):
        record = make_record("q1", usage={"generate": usage(prompt_tokens=1_000)})
        run_dir = self.write_run_dir(tmp_path, [record])
        cheaper = table(
            {
                "bailian:qwen3.7-flash": ModelPrice(
                    tiers=[PriceTier(max_input_tokens=None, input_per_mtok_rmb=0.1)]
                )
            }
        )
        assert recost(run_dir, cheaper)["baseline"].total_rmb == pytest.approx(1_000 * 0.1 / 1e6)

    def test_recost_unknown_model_is_partial_not_crash(self, tmp_path):
        record = make_record("q1", usage={"generate": usage(model="陌生", provider="x", prompt_tokens=1)})
        run_dir = self.write_run_dir(tmp_path, [record])
        assert recost(run_dir)["baseline"].missing_prices == ["x:陌生"]

    def test_missing_snapshot_is_explicit_error(self, tmp_path):
        record = make_record("q1", usage={"generate": usage(prompt_tokens=1)})
        run_dir = self.write_run_dir(tmp_path, [record], prices=None)
        with pytest.raises(FileNotFoundError, match="prices.snapshot.yaml"):
            recost(run_dir)

    def test_missing_runs_file_is_explicit_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="runs.jsonl"):
            recost(tmp_path)

    def test_bad_line_reports_line_number(self, tmp_path):
        path = tmp_path / "runs.jsonl"
        path.write_text('{"qid": "q1"}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="第 1 行"):
            load_records(path)


class TestPriceTableSchema:
    def test_builtin_is_v2(self):
        assert BUILTIN.version == 2
        assert BUILTIN.unit == "per_mtok"
        assert BUILTIN.currency == "CNY"
        assert BUILTIN.fetched_at == "2026-07-26"

    def test_same_model_different_provider_differs_fourfold(self):
        """C4 的直接证据：DeepSeek-V4-Pro 官方 ¥3/¥6，SiliconFlow ¥12/¥24。"""
        official = BUILTIN.lookup("deepseek-v4-pro", "deepseek")
        hosted = BUILTIN.lookup("deepseek-ai/DeepSeek-V4-Pro", "siliconflow")
        assert hosted.tiers[0].input_per_mtok_rmb == 4 * official.tiers[0].input_per_mtok_rmb

    def test_lookup_returns_none_for_unknown(self):
        assert BUILTIN.lookup("不存在的模型", "siliconflow") is None

    def test_lookup_falls_back_to_bare_name(self):
        prices = table({"bare": ModelPrice(tiers=[PriceTier(input_per_mtok_rmb=1.0)])})
        assert prices.lookup("bare", "siliconflow") is not None

    def test_baseline_pipeline_models_are_all_priced(self):
        """价格表与 baseline.yaml 漂移 → 成本表静默变 0，这条测试是唯一防线。"""
        cfg = load_pipeline("baseline")
        for component in (cfg.embedder, cfg.generator):
            price = BUILTIN.lookup(component.params["model"], component.params.get("provider", ""))
            assert price is not None, component.params["model"]

    def test_free_flag_is_not_zero_price(self):
        free = BUILTIN.lookup("BAAI/bge-m3", "siliconflow")
        paid = BUILTIN.lookup(free.paid_equivalent)
        assert free.free is True
        assert paid.free is False and paid.tiers[0].input_per_mtok_rmb == 0.07

    def test_gpu_price_left_blank_on_purpose(self):
        assert BUILTIN.lookup("colqwen2", "local").hourly_rmb is None


class TestV1Compat:
    V1_YAML = """
models:
  deepseek-ai/DeepSeek-V4-Flash:
    input_per_mtok_rmb: 1.0
    output_per_mtok_rmb: 2.0
  BAAI/bge-m3:
    input_per_mtok_rmb: 0.0
    output_per_mtok_rmb: 0.0
"""

    def load_v1(self, tmp_path) -> PriceTable:
        path = tmp_path / "v1.yaml"
        path.write_text(self.V1_YAML, encoding="utf-8")
        return load_prices(path)

    def test_v1_two_field_yaml_still_loads(self, tmp_path):
        prices = self.load_v1(tmp_path)
        price = prices.lookup("deepseek-ai/DeepSeek-V4-Flash")
        assert price.tiers == [
            PriceTier(max_input_tokens=None, input_per_mtok_rmb=1.0, output_per_mtok_rmb=2.0)
        ]

    def test_v1_price_computes(self, tmp_path):
        prices = self.load_v1(tmp_path)
        u = usage(model="deepseek-ai/DeepSeek-V4-Flash", provider="",
                  prompt_tokens=5_000, completion_tokens=150)
        price = prices.lookup(u.model)
        assert stage_cost_rmb(u, price) == pytest.approx((5_000 * 1.0 + 150 * 2.0) / 1e6)

    def test_sugar_mirrors_first_tier(self):
        """老代码读 input_per_mtok_rmb 仍能拿到第一档单价（多档模型只反映第一档）。"""
        assert FLASH.input_per_mtok_rmb == 0.2
        assert FLASH.output_per_mtok_rmb == 0.8

    def test_conflicting_sugar_and_tiers_rejected(self):
        with pytest.raises(ValidationError, match="不一致"):
            ModelPrice(
                input_per_mtok_rmb=9.9,
                tiers=[PriceTier(max_input_tokens=None, input_per_mtok_rmb=1.0)],
            )


class TestEffectiveEmbedTokens:
    def chunk(self, cid: str, tokens: int | None) -> Chunk:
        return Chunk(chunk_id=cid, doc_id="a.pdf", text="正文", pages=[1], token_count=tokens)

    def test_adds_special_tokens_per_text(self):
        chunks = [self.chunk("c1", 500), self.chunk("c2", 300)]
        assert effective_embed_tokens(chunks) == 500 + 300 + 2 * 2

    def test_missing_token_count_raises(self):
        """静默当 0 等于把索引成本报成 0，而索引成本正是「每千页多少钱」的分子。"""
        with pytest.raises(ValueError, match="token_count"):
            effective_embed_tokens([self.chunk("c1", None)])

    def test_calibration_warns_outside_band(self):
        with pytest.warns(UserWarning, match="偏差"):
            ratio = calibrate_embed_tokens(1_300, 1_000)
        assert ratio == pytest.approx(1.3)

    def test_calibration_silent_inside_band(self, recwarn):
        assert calibrate_embed_tokens(1_020, 1_000) == pytest.approx(1.02)
        assert len(recwarn) == 0


def latency_record(qid: str, latency: dict[str, float], usage_map=None, pipeline="baseline"):
    return make_record(qid, pipeline, latency_ms=latency, usage=usage_map or {})


class TestLatency:
    def api_usage(self, requests: int = 1, attempts: int = 1) -> TokenUsage:
        return usage(prompt_tokens=100, requests=requests, attempts=attempts)

    def test_percentiles_are_nearest_rank(self):
        records = [
            latency_record(f"q{i}", {"generate": float(v)}, {"generate": self.api_usage()})
            for i, v in enumerate([900] * 19 + [2000])
        ]
        stats = latency_summary(records, stage="generate")
        assert stats.n == 20
        assert stats.p50 == percentile([900.0] * 19 + [2000.0], 50) == 900.0
        # 线性插值会给 955.0——一个从未发生过的延迟
        assert stats.p95 == 900.0

    def test_p95_none_below_min_n(self):
        records = [
            latency_record(f"q{i}", {"generate": float(i)}, {"generate": self.api_usage()})
            for i in range(19)
        ]
        stats = latency_summary(records, stage="generate")
        assert stats.n == 19 and stats.p95 is None and stats.p50 is not None

    def test_stage_exclusion_is_independent(self):
        """embed_query 命中缓存、generate 未命中 → retrieve 的样本不能被牵连丢掉。"""
        records = [
            latency_record(
                "q1",
                {"embed_query": 1.0, "retrieve": 5.0, "generate": 3000.0},
                {"embed_query": self.api_usage(requests=0, attempts=0), "generate": self.api_usage()},
            )
        ]
        embed = latency_summary(records, stage="embed_query")
        assert embed.n == 0 and embed.n_excluded_cached == 1 and embed.p50 is None
        assert latency_summary(records, stage="retrieve").n == 1
        assert latency_summary(records, stage="generate").n == 1

    def test_retry_samples_excluded(self):
        """429 退避的 asyncio.sleep 单次最多 60s，直接进 latency_ms。"""
        records = [
            latency_record("q1", {"generate": 60_000.0}, {"generate": self.api_usage(attempts=3)}),
            latency_record("q2", {"generate": 3_000.0}, {"generate": self.api_usage()}),
        ]
        stats = latency_summary(records, stage="generate")
        assert stats.n == 1 and stats.n_excluded_retry == 1 and stats.max == 3_000.0
        assert stats.n_total == 2

    def test_scope_all_keeps_everything(self):
        records = [
            latency_record("q1", {"generate": 1.0}, {"generate": self.api_usage(requests=0, attempts=0)}),
            latency_record("q2", {"generate": 3_000.0}, {"generate": self.api_usage()}),
        ]
        stats = latency_summary(records, stage="generate", scope="all")
        assert stats.n == 2 and stats.n_excluded_cached == 0 and stats.scope == "all"

    def test_missing_stage_returns_zero_not_keyerror(self):
        records = [latency_record("q1", {"generate": 3_000.0}, {"generate": self.api_usage()})]
        stats = latency_summary(records, stage="rerank")
        assert stats.n == 0 and stats.n_total == 0 and stats.p50 is None and stats.mean is None

    def test_wall_clock_excluded_when_any_stage_cached(self):
        """total 是墙钟：任一 API 阶段命中本地缓存，这条端到端延迟就已经不是真实值。"""
        records = [
            latency_record(
                "q1",
                {"total": 12.0, "generate": 3.0},
                {"generate": self.api_usage(requests=0, attempts=0)},
            ),
            latency_record("q2", {"total": 3_100.0, "generate": 3_000.0}, {"generate": self.api_usage()}),
        ]
        stats = latency_summary(records, stage="total")
        assert stats.n == 1 and stats.n_excluded_cached == 1 and stats.p50 == 3_100.0

    def test_aggregate_latency_by_pipeline(self):
        records = [
            latency_record("q1", {"generate": 1_000.0}, {"generate": self.api_usage()}, "baseline"),
            latency_record("q2", {"generate": 4_000.0}, {"generate": self.api_usage()}, "strong"),
        ]
        table_ = aggregate_latency(
            records, stages=["generate", "rerank"], group_by=lambda r: r.pipeline
        )
        assert set(table_) == {"baseline", "strong"}
        assert table_["strong"]["generate"].mean == 4_000.0
        assert table_["strong"]["rerank"].n == 0
