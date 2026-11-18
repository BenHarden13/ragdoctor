"""成本与延迟统计。纯函数层：只吃 RunRecord/IndexRecord + PriceTable，不碰网络。

口径版本化：COST_SPEC_VERSION 随结果归档（与 generators 的 PROMPT_VERSION 同一套思路），
公式一改就能在报告里看出新旧结果不可直接对比。

**一个钱公式，三个 basis**（唯一实现在 stage_cost_rmb，不允许出现第二份）：

- ``list``   标准成本，主指标。cached_tokens 一律按未命中价算，本地缓存命中也照算——用户拿
             本项目做**选型**，他的生产环境没有我的 .ragdoctor_cache，把缓存红利算进卖点数字
             等于虚报。
- ``billed`` 本次真实账单。requests == 0（本项目 DiskCache 命中）一分不付；provider 前缀缓存
             命中按 cache_hit 单价**打折**。两种「缓存」必须分清：打折仍要付钱，白拿才是 0。
- ``if_paid`` 免费档模型（free: true）按 paid_equivalent 折算的影子成本。报 ¥0 不诚实——免费是
             促销 + 限流档，生产跑量必被推到付费档，报 0 会让用户预算翻车。

三条会把数字算错一个数量级的红线：

1. **阶梯不是累进税**（resolve_tier）：按输入总量选一档，该档单价适用于该请求全部 token。
2. **billable_in 是减法**（_split_billed_input）：prompt_tokens 在 OpenAI 兼容语义下**含**
   cached_tokens，写成相加就是重复计费。
3. **缺价格绝不静默算 0**：missing_prices + partial 一路冒泡到报告，那一格显示 "?"。

浮点纪律：全程 float 累加，**只在序列化/展示时 round**。单问成本量级是 1e-3 元，
逐条 round(0.00024, 4) = 0.0002 一条就少 17%，300 题累计的系统性低估足以翻转成本结论。
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from ragdoctor.core.config import ModelPrice, PriceTable, PriceTier
from ragdoctor.core.schema import Chunk, IndexRecord, RunRecord, TokenUsage
from ragdoctor.eval.stats import percentile

COST_SPEC_VERSION = "cost-v1"

Basis = Literal["list", "billed", "if_paid"]

RUNS_FILENAME = "runs.jsonl"
PRICES_SNAPSHOT_NAME = "prices.snapshot.yaml"

ALL_GROUP = "__all__"

# 墙钟阶段：它覆盖整条记录，剔除规则也必须按整条记录判定（见 _exclusion_reason）
WALL_CLOCK_STAGE = "total"

# 非 token 计价资源 -> 对应的 ModelPrice 单价字段。白名单之外的 key 一律报错：
# IndexRecord.compute 是开放 dict，静默忽略未知 key 等于把一部分账单丢掉。
_COMPUTE_UNITS: dict[str, str] = {
    "gpu_hours": "hourly_rmb",
    "cpu_hours": "hourly_rmb",
    "pages": "per_page_rmb",
    "calls": "per_call_rmb",
}
# 权重下载 / 环境安装的卡时：认识但**不计入**索引成本（它不随文档规模变化，摊进每千页会失真）
_COMPUTE_IGNORED = frozenset({"setup_gpu_hours"})


class PriceLookupError(ValueError):
    """价格查不到、档位选不出、单价留空。

    单独一个异常类是为了让 strict=False 的报告路径只吞这一类错误：一个陌生模型名不该让整份
    报告渲染失败，但代码 bug（比如把 hour 计价的条目喂给 token 公式）必须照样炸出来。
    """


class CostBreakdown(BaseModel):
    """单条记录（或单次索引）的成本拆解。

    partial=True 时 total_rmb 只是**已知部分**的和，报告必须把那一格印成 "?" 而不是数字——
    「查不到价格所以算 0」是本层第一号 bug。
    """

    total_rmb: float = 0.0
    by_stage_rmb: dict[str, float] = Field(default_factory=dict)
    by_model_rmb: dict[str, float] = Field(default_factory=dict)
    missing_prices: list[str] = Field(default_factory=list)
    free_models: list[str] = Field(default_factory=list)
    partial: bool = False
    basis: Basis = "list"
    spec_version: str = COST_SPEC_VERSION


class CostSummary(BaseModel):
    """一组记录的成本汇总（一个分桶 / 一条管线一份）。"""

    n: int
    mean_rmb: float
    total_rmb: float
    mean_prompt_tokens: float
    mean_completion_tokens: float
    billed_total_rmb: float
    cache_discount_ratio: float | None = Field(
        default=None, description="billed_total / total；全本地缓存重跑时是 0，那不是「省了 100%」"
    )
    local_cache_hit_rate: float | None = Field(
        default=None, description="全部计费阶段都命中本项目 DiskCache 的记录占比，与上一条是两件事"
    )
    by_stage_mean_rmb: dict[str, float] = Field(default_factory=dict)
    missing_prices: list[str] = Field(default_factory=list)
    free_models: list[str] = Field(default_factory=list)
    n_underestimated: int = Field(
        default=0, description="attempts > requests 的记录数：超时重复计费在客户端不可观测"
    )
    basis: Basis = "list"
    spec_version: str = COST_SPEC_VERSION


class LatencyStats(BaseModel):
    """某个阶段的延迟分布。

    n == 0 时 p50/mean/max 全是 None（报告显示 "-"）：某条管线根本没有这个阶段（rerank 到 M3
    才有），或样本全被剔除——两种情况都不能用 0.0 冒充「快到测不出来」。
    """

    stage: str
    n: int = 0
    n_excluded_cached: int = 0
    n_excluded_retry: int = 0
    p50: float | None = None
    p95: float | None = Field(default=None, description="n < min_n_for_p95 时为 None")
    mean: float | None = None
    max: float | None = None
    scope: Literal["api", "all"] = "api"

    @property
    def n_total(self) -> int:
        """有该阶段计时的样本总数。P95 旁边必须印 (n=137/200)，否则读者无从判断可信度。"""
        return self.n + self.n_excluded_cached + self.n_excluded_retry


def resolve_tier(price: ModelPrice, input_tokens: int) -> PriceTier:
    """按输入 token 总量选一档；该档单价适用于该请求的**全部** token。

    阶梯不是累进税——最常见的实现 bug 是照个税思路分段累加（32K 以内按 0.2、超出部分按 0.6）。
    百炼原文：单价取决于单次请求的输入 Token 总量，该请求的所有 Token 均按对应阶梯的单价结算。
    """
    if price.billing != "token":
        raise ValueError(f"billing={price.billing} 不按 token 计价，请用 compute_cost_rmb")
    if not price.tiers:
        raise PriceLookupError("价格条目没有任何档位（tiers 为空），无法计价")
    for tier in price.tiers:
        if tier.max_input_tokens is None or input_tokens <= tier.max_input_tokens:
            return tier
    raise PriceLookupError(
        f"输入 {input_tokens} token 超出全部档位上限 {price.tiers[-1].max_input_tokens}，"
        "价格表可能漏了最后一档（max_input_tokens: null）"
    )


def _split_billed_input(usage: TokenUsage, billed_prompt: int) -> tuple[int, int, int]:
    """把账单口径的输入 token 拆成 (未命中, provider 缓存命中, 缓存写入)。

    **减法不是加法**：prompt_tokens 在 OpenAI 兼容语义下已经**含** cached_tokens
    （litellm 同样写成 max(prompt - cached - cache_creation, 0)），相加就是重复计费。
    cached 超过 prompt 说明某家 provider 的语义相反，夹紧并告警——不夹会算出负成本。
    """
    cached = usage.cached_tokens
    write = usage.cache_write_tokens
    if cached > billed_prompt:
        warnings.warn(
            f"模型 {usage.price_key} 的 cached_tokens({cached}) 超过计费输入 token"
            f"({billed_prompt})，已夹紧；请核对该 provider 的 usage 语义",
            stacklevel=3,
        )
        cached = billed_prompt
    if cached + write > billed_prompt:
        write = max(billed_prompt - cached, 0)
    return max(billed_prompt - cached - write, 0), cached, write


def stage_cost_rmb(
    usage: TokenUsage,
    price: ModelPrice,
    *,
    basis: Basis = "list",
    as_of: str | None = None,
) -> float:
    """单个阶段、单个模型的成本（元）。三个 basis 共用这一个公式。

    档位一律按 prompt_tokens（**含** cached_tokens）选：阶梯的自变量是「单次请求的输入 token
    总量」，与哪部分打折无关，所以三个 basis 选出的档必然相同，只有单价分摊不同。以后若有人
    「优化」成用 billable_in 去选档，缓存命中率高时就会掉进便宜档，凭空少算钱。

    basis="if_paid" 的公式与 list 完全相同；paid_equivalent 的替换发生在 record 级
    （只有那里拿得到 PriceTable），传进来的 price 必须已经是替换后的付费同款价格。
    """
    if price.billing != "token":
        raise ValueError(f"billing={price.billing} 不按 token 计价，请用 compute_cost_rmb")
    if basis == "billed" and usage.requests == 0:
        return 0.0  # 本项目 DiskCache 整段命中：一分不付（与 provider 缓存的「打折」不是一回事）

    tier = resolve_tier(price, usage.prompt_tokens)
    if basis == "billed":
        billed_prompt, completion = usage.billed_tokens()
        miss, cached, write = _split_billed_input(usage, billed_prompt)
    else:
        # 标准成本 = 冷启动：没有任何缓存存在，全部输入按未命中价，也就不存在缓存写入
        miss, cached, write = usage.prompt_tokens, 0, 0
        completion = usage.completion_tokens

    rmb = (
        miss * tier.input_per_mtok_rmb
        + cached * tier.cache_hit_input_rmb()
        + write * tier.cache_write_input_rmb()
        + completion * tier.output_per_mtok_rmb
    ) / 1e6
    return rmb * price.effective_discount(as_of)


def compute_cost_rmb(
    compute: Mapping[str, float], price: ModelPrice, *, as_of: str | None = None
) -> float:
    """非 token 计价：{"gpu_hours": 0.7} × hourly_rmb，或 {"pages": 1200} × per_page_rmb。

    白名单校验 key，未知 key **报错**而不是静默忽略（IndexRecord.compute 是开放 dict，
    忽略未知 key 等于把一部分账单丢掉）。单价留空（如 GPU 卡时按卡型浮动）抛
    PriceLookupError 让上层记 missing_prices——绝不当 0 元，否则报告会宣称「P3 不要钱」。
    """
    total = 0.0
    for key, amount in compute.items():
        if key in _COMPUTE_IGNORED:
            continue
        field = _COMPUTE_UNITS.get(key)
        if field is None:
            raise ValueError(
                f"未知的计价资源 '{key}'，可选 {sorted(_COMPUTE_UNITS)} "
                f"或不计费的 {sorted(_COMPUTE_IGNORED)}"
            )
        unit_price = getattr(price, field)
        if unit_price is None:
            raise PriceLookupError(f"计价资源 '{key}' 需要的单价 {field} 未配置（价格表里留空）")
        total += amount * unit_price
    return total * price.effective_discount(as_of)


def effective_embed_tokens(chunks: Sequence[Chunk], *, special_tokens_per_text: int = 2) -> int:
    """冷启动口径的 embedding 输入 token 数（embedding 缓存全命中时用它还原标准成本）。

    Chunk.token_count 由 FixedWindowChunker 用 embedding 模型自己的 tokenizer 数出
    （baseline.yaml 明确「token 计数口径 = embedding 模型自己的 tokenizer」），与 provider
    计数的差异只有每条文本的特殊 token（XLM-R 系为 <s>/</s> 各 1 个）。

    token_count 为 None（M3 的 by_heading chunker 可能不填）→ **抛错**，不能静默当 0：
    那等于把索引成本报成 0，而索引成本正是「每千页多少钱」这个卖点的分子。
    """
    total = 0
    for chunk in chunks:
        if chunk.token_count is None:
            raise ValueError(
                f"chunk {chunk.chunk_id} 没有 token_count，无法还原 embedding 成本："
                "请让 chunker 填 token_count，或明确按 partial 处理，不要当 0"
            )
        total += chunk.token_count + special_tokens_per_text
    return total


def calibrate_embed_tokens(
    provider_prompt_tokens: int, local_estimate: int, *, low: float = 0.95, high: float = 1.05
) -> float:
    """provider 计数 / 本地估计。偏出 [low, high] 就告警并返回比值供归档。

    能抓到两类真实故障：切块 tokenizer 与 embedding 模型不是同一个（比值系统性偏移），
    以及 provider 静默截断超长输入（比值明显小于 1）。比值本身要写进 IndexRecord.meta，
    因为「缓存命中时的成本是估出来的」这件事必须可追溯。
    """
    ratio = provider_prompt_tokens / max(local_estimate, 1)
    if not low <= ratio <= high:
        warnings.warn(
            f"embedding token 计数与本地 tokenizer 偏差 {ratio:.3f}（provider "
            f"{provider_prompt_tokens} / 本地 {local_estimate}），检查 tokenizer 配置或 provider 截断",
            stacklevel=2,
        )
    return ratio


def _price_for_basis(
    prices: PriceTable, model: str, provider: str, basis: Basis
) -> tuple[ModelPrice | None, str | None, str | None]:
    """返回 (实际计价用的 price, 缺失的价格 key, 免费档 key)。

    if_paid 下 free:true 的条目换成 paid_equivalent 的价格；paid_equivalent 没配或查不到时
    返回「缺失」而不是 0 元——「免费模型的影子成本是 0」正是这条口径要避免的结论。
    """
    key = f"{provider}:{model}" if provider else model
    price = prices.lookup(model, provider)
    if price is None:
        return None, key or "<未知模型>", None
    if price.currency is not None and price.currency != prices.currency:
        # C5：不允许代码里做汇率折算，官方就是两种货币分别定价
        raise ValueError(
            f"{key} 的币种 {price.currency} 与价格表 {prices.currency} 不一致；"
            "本项目禁止汇率折算，请为该币种单独出一份价格表"
        )

    free_key = key if price.free else None
    if basis == "if_paid" and price.free:
        if not price.paid_equivalent:
            return None, f"{key}#paid_equivalent", free_key
        shadow = prices.lookup(price.paid_equivalent)
        if shadow is None:
            return None, price.paid_equivalent, free_key
        return shadow, None, free_key
    return price, None, free_key


def _add(breakdown: CostBreakdown, stage: str, model_key: str, amount: float) -> None:
    """float 累加（绝不逐条 round）：单问成本 1e-3 量级，round 到 4 位一条就少 17%。"""
    breakdown.total_rmb += amount
    breakdown.by_stage_rmb[stage] = breakdown.by_stage_rmb.get(stage, 0.0) + amount
    breakdown.by_model_rmb[model_key] = breakdown.by_model_rmb.get(model_key, 0.0) + amount


def _mark_missing(breakdown: CostBreakdown, key: str, *, strict: bool) -> None:
    if key not in breakdown.missing_prices:
        breakdown.missing_prices.append(key)
    breakdown.partial = True
    if strict:
        raise PriceLookupError(
            f"价格表缺少 {key}；strict=True 下拒绝按 0 元计算（报告路径请用 strict=False）"
        )


def _accumulate_usage(
    breakdown: CostBreakdown,
    usages: Mapping[str, TokenUsage],
    prices: PriceTable,
    *,
    basis: Basis,
    strict: bool,
) -> None:
    for stage, usage in sorted(usages.items()):
        if not usage.model and usage.total_tokens == 0:
            continue  # 纯本地阶段（retrieve 走内存 faiss）没有模型也没有 token，不是缺价格
        price, missing, free_key = _price_for_basis(prices, usage.model, usage.provider, basis)
        if free_key is not None and free_key not in breakdown.free_models:
            breakdown.free_models.append(free_key)
        if price is None:
            _mark_missing(breakdown, missing or "<未知模型>", strict=strict)
            continue
        try:
            amount = stage_cost_rmb(usage, price, basis=basis)
        except PriceLookupError:
            # 档位选不出（输入超出最后一档）：数据异常而非代码 bug，报告路径标 partial 继续
            _mark_missing(breakdown, f"{usage.price_key}#tier", strict=strict)
            continue
        _add(breakdown, stage, usage.price_key, amount)


def record_cost(
    record: RunRecord, prices: PriceTable, *, basis: Basis = "list", strict: bool = True
) -> CostBreakdown:
    """单条问答记录的成本。judge 的开销**不在这里**——它是测量仪器不是被测系统。

    strict=True（默认，跑评测时用）缺价格直接抛错，避免带着一堆 0 元跑完整轮；
    报告与 recost 用 strict=False：一个陌生模型名不该让整份报告渲染失败。
    """
    breakdown = CostBreakdown(basis=basis)
    _accumulate_usage(breakdown, record.usage, prices, basis=basis, strict=strict)
    return breakdown


def index_cost(
    index: IndexRecord, prices: PriceTable, *, basis: Basis = "list", strict: bool = True
) -> CostBreakdown:
    """一次索引的成本 = token 计价的阶段 + 非 token 计价的算力（P3 的 GPU 卡时）。

    compute 用哪条价格由 ``IndexRecord.meta["compute_price_key"]`` 指定（如 "local:colqwen2"）：
    卡时不属于任何模型的 usage，没有 provider:model 可查，配错了必须显式 missing 而不是算 0。
    """
    breakdown = CostBreakdown(basis=basis)
    _accumulate_usage(breakdown, index.usage, prices, basis=basis, strict=strict)

    payable = {k: v for k, v in index.compute.items() if k not in _COMPUTE_IGNORED}
    if payable:
        key = str(index.meta.get("compute_price_key", "")).strip()
        if not key:
            _mark_missing(breakdown, f"<compute:{index.pipeline}>", strict=strict)
            return breakdown
        price = prices.lookup(key)
        if price is None:
            _mark_missing(breakdown, key, strict=strict)
            return breakdown
        try:
            amount = compute_cost_rmb(payable, price)
        except PriceLookupError:
            _mark_missing(breakdown, f"{key}#unit_price", strict=strict)
            return breakdown
        _add(breakdown, "compute", key, amount)
    return breakdown


def cost_per_1k_pages_rmb(
    index: IndexRecord, prices: PriceTable, *, basis: Basis = "list", strict: bool = True
) -> float | None:
    """索引成本 / 物理页数 × 1000。

    分母是**物理页数**（含解析不出文本的扫描页），不是「有文本的页数」：各管线用各自的有效
    页数当分母，P1 在扫描件上会显示成「极便宜」，真相是它啥也没读到。报告里这一列旁边必须
    配 text_coverage。

    缺价格（partial）或页数为 0 → 返回 None，报告显示 "?"；返回 0.0 会被读成「免费」。
    """
    breakdown = index_cost(index, prices, basis=basis, strict=strict)
    if breakdown.partial or index.total_pages <= 0:
        return None
    return breakdown.total_rmb / index.total_pages * 1000


def _is_billable(usage: TokenUsage) -> bool:
    """这条 usage 是否代表一次「本可以花钱」的 API 调用（纯本地阶段不算）。"""
    return bool(usage.model) or usage.total_tokens > 0


def aggregate_costs(
    records: Sequence[RunRecord],
    prices: PriceTable,
    *,
    basis: Basis = "list",
    group_by: Callable[[RunRecord], str] | None = None,
    strict: bool = False,
) -> dict[str, CostSummary]:
    """按分桶汇总成本。group_by 传 Callable 而不是字段名，是为了让检索/judge/成本三层共用
    同一个分桶器实现（口径一致是 SPEC §3.3 的硬要求）。

    strict 默认 False：聚合是报告路径，一个陌生模型名应该变成 missing_prices + "?"，
    而不是让整份报告渲染失败。
    """
    groups: dict[str, list[RunRecord]] = {}
    for record in records:
        groups.setdefault(group_by(record) if group_by else ALL_GROUP, []).append(record)
    return {
        name: _summarize(bucket, prices, basis=basis, strict=strict)
        for name, bucket in groups.items()
    }


def _summarize(
    records: Sequence[RunRecord], prices: PriceTable, *, basis: Basis, strict: bool
) -> CostSummary:
    n = len(records)
    total = billed_total = 0.0
    prompt_tokens = completion_tokens = 0
    by_stage: dict[str, float] = {}
    missing: list[str] = []
    free: list[str] = []
    local_hits = local_eligible = underestimated = 0

    for record in records:
        breakdown = record_cost(record, prices, basis=basis, strict=strict)
        total += breakdown.total_rmb
        for stage, amount in breakdown.by_stage_rmb.items():
            by_stage[stage] = by_stage.get(stage, 0.0) + amount
        for key in breakdown.missing_prices:
            if key not in missing:
                missing.append(key)
        for key in breakdown.free_models:
            if key not in free:
                free.append(key)
        # billed 永远算一份：billed/list 本身就是有价值的观测量（有效折扣率）
        billed_total += (
            breakdown.total_rmb
            if basis == "billed"
            else record_cost(record, prices, basis="billed", strict=False).total_rmb
        )

        billable = [u for u in record.usage.values() if _is_billable(u)]
        prompt_tokens += sum(u.prompt_tokens for u in billable)
        completion_tokens += sum(u.completion_tokens for u in billable)
        if billable:
            local_eligible += 1
            if all(u.requests == 0 for u in billable):
                local_hits += 1
        if any(u.attempts > u.requests for u in billable) or record.meta.get("cost_underestimated"):
            underestimated += 1

    return CostSummary(
        n=n,
        mean_rmb=total / n if n else 0.0,
        total_rmb=total,
        mean_prompt_tokens=prompt_tokens / n if n else 0.0,
        mean_completion_tokens=completion_tokens / n if n else 0.0,
        billed_total_rmb=billed_total,
        cache_discount_ratio=billed_total / total if total > 0 else None,
        local_cache_hit_rate=local_hits / local_eligible if local_eligible else None,
        by_stage_mean_rmb={s: v / n for s, v in sorted(by_stage.items())} if n else {},
        missing_prices=missing,
        free_models=free,
        n_underestimated=underestimated,
        basis=basis,
    )


def snapshot_prices(prices: PriceTable, out_dir: Path) -> Path:
    """把本次实际使用的价格表归档到 runs/<exp>/prices.snapshot.yaml。

    价格页随时会改；没有快照就没法回答「这份报告的成本是按哪天的价算的」，
    `ragdoctor recost` 也就无从复算。输出必须能被 PriceTable 原样读回。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / PRICES_SNAPSHOT_NAME
    payload = prices.model_dump(mode="json", exclude_none=True)
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path


def load_records(path: str | Path, *, dedupe: bool = True) -> list[RunRecord]:
    """读 runs.jsonl。坏行报错并带行号；默认遵守 manifest 声明的同 (pipeline, qid) 末行覆盖契约。"""
    records: list[RunRecord] = []
    with open(path, encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(RunRecord.model_validate(json.loads(line)))
            except Exception as e:
                raise ValueError(f"{path} 第 {lineno} 行不是合法的 RunRecord: {e}") from e
    if not dedupe or len(records) <= 1:
        return records
    by_key: dict[tuple[str, str], RunRecord] = {}
    for rec in records:
        key = (rec.pipeline, rec.qid)
        if key in by_key:
            del by_key[key]  # 保持最后一次写入的位置顺序
        by_key[key] = rec
    return list(by_key.values())


def recost(
    run_dir: str | Path,
    prices: PriceTable | None = None,
    *,
    basis: Basis = "list",
    group_by: Callable[[RunRecord], str] | None = None,
) -> dict[str, CostSummary]:
    """不联网、不花钱，从 runs.jsonl + prices.snapshot.yaml 重算全部成本。

    「你可以复算我榜单里的每一个成本数字」是可信度最强的一句话，所以这条路径必须离线可跑。
    默认按管线分组；strict=False（尽力算 + 标 partial），一个陌生模型名不该让复算整体失败。
    """
    run_dir = Path(run_dir)
    runs_path = run_dir / RUNS_FILENAME
    if not runs_path.is_file():
        raise FileNotFoundError(f"{runs_path} 不存在，无法重算成本")
    if prices is None:
        snapshot = run_dir / PRICES_SNAPSHOT_NAME
        if not snapshot.is_file():
            raise FileNotFoundError(
                f"{snapshot} 不存在：这轮结果没有归档价格表，请用 --prices 显式指定一份"
            )
        with open(snapshot, encoding="utf-8") as f:
            prices = PriceTable.model_validate(yaml.safe_load(f))

    records = load_records(runs_path)
    return aggregate_costs(
        records,
        prices,
        basis=basis,
        group_by=group_by or (lambda r: r.pipeline),
        strict=False,
    )


def _exclusion_reason(record: RunRecord, stage: str, scope: Literal["api", "all"]) -> str | None:
    """该样本是否要被剔出延迟分布，返回 "cached" / "retry" / None。

    **逐阶段独立判定**：embed_query 可能命中缓存（问题重复过）而 generate 未命中（top-k 上下文
    变了）——整条记录一起剔会把 retrieve 的样本无端丢掉。纯本地阶段（retrieve 走内存 faiss，
    永不缓存）没有 usage 条目，无条件计入。

    WALL_CLOCK_STAGE（total）例外：墙钟覆盖全部阶段，任一 API 阶段命中本地缓存或触发退避
    重试，这条墙钟就已经不是真实延迟了，所以按整条记录判定。
    """
    if scope == "all":
        return None
    if stage == WALL_CLOCK_STAGE:
        usages = [u for u in record.usage.values() if _is_billable(u)]
    else:
        usage = record.usage.get(stage)
        if usage is None or not _is_billable(usage):
            return None
        usages = [usage]
    if any(u.requests == 0 for u in usages):
        return "cached"  # 一次 JSON 文件读约 1ms，真实调用几秒——差一个数量级
    if any(u.attempts > 1 for u in usages):
        return "retry"  # 429 退避的 asyncio.sleep 单次最多 60s，直接进 latency_ms
    return None


def latency_summary(
    records: Sequence[RunRecord],
    *,
    stage: str,
    scope: Literal["api", "all"] = "api",
    min_n_for_p95: int = 20,
) -> LatencyStats:
    """某个阶段的延迟分布（毫秒）。

    默认 scope="api"（冷启动/生产口径）：剔除本地缓存命中与重试样本。用户做选型问的是
    「上生产后用户等多久」，他的生产环境没有我的磁盘缓存；缓存命中那条分布衡量的是磁盘速度，
    而且污染程度取决于「你之前跑过几次」——同一份配置在不同机器上跑出不同 P50，
    这是可复现性的直接破坏。scope="all" 留给「我这轮评测总共等了多久」这种工程问题。

    百分位用 stats.percentile（nearest-rank）：报出去的延迟必须是真实观测到的值。
    N < min_n_for_p95 时 p95 为 None——N=20 时 nearest-rank 的 P95 就是「第 2 大」，
    完全由一两个离群点决定。缺失阶段（rerank 到 M3 才有）返回 n=0 而不是 KeyError。
    """
    samples: list[float] = []
    excluded = {"cached": 0, "retry": 0}
    for record in records:
        elapsed = record.latency_ms.get(stage)
        if elapsed is None:
            continue  # 这条管线没有该阶段：不是样本，也不算剔除
        reason = _exclusion_reason(record, stage, scope)
        if reason is None:
            samples.append(float(elapsed))
        else:
            excluded[reason] += 1

    stats = LatencyStats(
        stage=stage,
        n=len(samples),
        n_excluded_cached=excluded["cached"],
        n_excluded_retry=excluded["retry"],
        scope=scope,
    )
    if not samples:
        return stats
    stats.p50 = percentile(samples, 50)
    stats.p95 = percentile(samples, 95) if len(samples) >= min_n_for_p95 else None
    stats.mean = sum(samples) / len(samples)
    stats.max = max(samples)
    return stats


def aggregate_latency(
    records: Sequence[RunRecord],
    *,
    stages: Iterable[str],
    scope: Literal["api", "all"] = "api",
    group_by: Callable[[RunRecord], str] | None = None,
    min_n_for_p95: int = 20,
) -> dict[str, dict[str, LatencyStats]]:
    """分桶 × 分阶段的延迟统计。

    报告纪律（调用方必须遵守）：百分位**不可加**，P95(total) ≠ ΣP95(stage)，要展示构成就用
    均值分解（均值可加）；阶段列按管线动态生成（P3 没有 embed_query，有 render_page）。
    """
    groups: dict[str, list[RunRecord]] = {}
    for record in records:
        groups.setdefault(group_by(record) if group_by else ALL_GROUP, []).append(record)
    return {
        name: {
            stage: latency_summary(
                bucket, stage=stage, scope=scope, min_n_for_p95=min_n_for_p95
            )
            for stage in stages
        }
        for name, bucket in groups.items()
    }
