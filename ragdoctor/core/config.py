"""YAML 配置加载（pydantic 校验）。

一条管线 = 一份 YAML 预设（SPEC §2）。组件用「注册表名 + 参数字典」描述，
配置层不 import 任何具体实现，组件实例化由注册表在运行时完成，保证可插拔。

API key 一律不进 YAML：配置里只写环境变量名（如 params.api_key_env），
由组件在运行时读取。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

BUILTIN_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


class ComponentConfig(BaseModel):
    """一个管线组件：注册表名 + 参数。"""

    model_config = ConfigDict(extra="forbid")

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    """一条管线的完整配置。extra=forbid：YAML 里写错字段名直接报错，不静默吞掉。"""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    parser: ComponentConfig
    chunker: ComponentConfig
    embedder: ComponentConfig | None = Field(
        default=None, description="向量化器；纯稀疏检索（如 bm25）可设为 null"
    )
    retriever: ComponentConfig
    reranker: ComponentConfig | None = None
    generator: ComponentConfig


class PriceTier(BaseModel):
    """一个阶梯价格档（人民币元 / 百万 token）。

    **阶梯不是累进税**：单价取决于单次请求的输入 token 总量，选中的档位单价适用于该请求的
    全部 token（百炼原文如此）。分档累加是本层最常见的实现 bug，见 eval.cost.resolve_tier。
    """

    model_config = ConfigDict(extra="forbid")

    max_input_tokens: int | None = Field(
        default=None, description="本档输入上限（含），None = 最后一档无上限；K 是十进制，128K = 128000"
    )
    input_per_mtok_rmb: float = 0.0
    output_per_mtok_rmb: float = 0.0
    cache_hit_input_per_mtok_rmb: float | None = Field(
        default=None, description="provider 前缀缓存命中的绝对单价（SiliconFlow/DeepSeek 有独立列）"
    )
    cache_hit_multiplier: float | None = Field(
        default=None, description="缓存命中相对系数（百炼隐式缓存 = 输入单价 20%）"
    )
    cache_write_multiplier: float | None = Field(
        default=None, description="显式缓存创建系数（百炼 125%，即用了缓存反而更贵）"
    )

    def cache_hit_input_rmb(self) -> float:
        """缓存命中的输入单价。绝对单价优先于相对系数。

        两者都没配 → 退回未命中原价：缓存命中是**打折**不是白拿，折扣未知时宁可高估，
        绝不能默认成 0（那就是把 provider 缓存和本项目 DiskCache 混为一谈）。
        """
        if self.cache_hit_input_per_mtok_rmb is not None:
            return self.cache_hit_input_per_mtok_rmb
        if self.cache_hit_multiplier is not None:
            return self.input_per_mtok_rmb * self.cache_hit_multiplier
        return self.input_per_mtok_rmb

    def cache_write_input_rmb(self) -> float:
        """显式缓存创建的输入单价。默认系数 1.0 而非 0——「只创建不命中」是净亏损。"""
        return self.input_per_mtok_rmb * (self.cache_write_multiplier or 1.0)


class ModelPrice(BaseModel):
    """某个 provider 上某个模型的价格条目。

    与 v1 的差别：单价从两个标量变成 tiers 列表，并区分「厂商声明免费」（free: true）
    与「单价是 0」（可能只是没填）。两个 v1 字段保留为**单档糖衣**：老 YAML 不改也能读，
    读出来的值等于第一档单价（多档模型下只反映第一档，成本计算一律走 tiers）。
    """

    model_config = ConfigDict(extra="forbid")

    provider: str = ""
    billing: Literal["token", "hour", "call", "page"] = "token"
    free: bool = Field(
        default=False, description="厂商声明的免费档；与单价 0.0 语义不同，后者可能只是没填"
    )
    paid_equivalent: str | None = Field(
        default=None, description="免费档的付费同款价格表 key，用于影子成本 cost_if_paid_rmb"
    )
    discount: float = Field(default=1.0, gt=0, description="限时折扣，与原价分开存")
    discount_until: str | None = None
    hourly_rmb: float | None = Field(default=None, description="billing=hour：卡时单价，未填为 None")
    per_page_rmb: float | None = None
    per_call_rmb: float | None = None
    currency: str | None = Field(
        default=None, description="覆写表级币种；本项目禁止汇率折算，不同币种直接报错"
    )
    source_url: str | None = None
    effective_from: str | None = None
    note: str | None = None
    context_window_tokens: int | None = Field(
        default=None, description="规格不是价格，但与阶梯计价强相关（按单次请求输入总量选档）"
    )
    max_output_tokens: int | None = None
    tier_basis: Literal["request_input_tokens"] = "request_input_tokens"
    tiers: list[PriceTier] = Field(default_factory=list)
    # v1 兼容语法糖：extra="forbid" 下必须显式声明这两个旧字段
    input_per_mtok_rmb: float | None = None
    output_per_mtok_rmb: float | None = None

    @model_validator(mode="after")
    def _normalize(self) -> ModelPrice:
        """把 v1 的两个标量字段归一成单元素 tiers，并校验档位顺序。

        档位必须按上限升序、None（无上限）只能在最后：resolve_tier 是「第一个能装下就返回」的
        线性扫描，顺序错了会静默选中错误的档——价格差 3 倍而没有任何报错。
        """
        sugar = (self.input_per_mtok_rmb, self.output_per_mtok_rmb)
        if not self.tiers:
            if any(v is not None for v in sugar):
                self.tiers = [
                    PriceTier(
                        input_per_mtok_rmb=self.input_per_mtok_rmb or 0.0,
                        output_per_mtok_rmb=self.output_per_mtok_rmb or 0.0,
                    )
                ]
        else:
            first = self.tiers[0]
            for name, value in zip(
                ("input_per_mtok_rmb", "output_per_mtok_rmb"), sugar, strict=True
            ):
                if value is not None and value != getattr(first, name):
                    raise ValueError(
                        f"{name} 与 tiers[0].{name} 不一致（{value} vs {getattr(first, name)}）："
                        "同时写两种语法时以 tiers 为准，请删掉旧字段"
                    )

        limits = [t.max_input_tokens for t in self.tiers]
        if any(limit is None for limit in limits[:-1]):
            raise ValueError("只有最后一档的 max_input_tokens 可以为 null（无上限）")
        finite = [limit for limit in limits if limit is not None]
        if finite != sorted(set(finite)):
            raise ValueError(f"档位上限必须严格升序，得到 {limits}")

        if self.tiers:  # 回填糖衣，让只认 v1 字段的老代码仍能读到第一档单价
            self.input_per_mtok_rmb = self.tiers[0].input_per_mtok_rmb
            self.output_per_mtok_rmb = self.tiers[0].output_per_mtok_rmb
        return self

    def effective_discount(self, as_of: str | None = None) -> float:
        """按可选的参考日期（YYYY-MM-DD）校验限时折扣是否过期。

        不传 as_of 时直接返回 discount（保持归档快照复算的确定性：recost 复算的是当时口径）；
        传入实验当日日期且已超过 discount_until 时，退回原价 1.0。
        """
        if as_of and self.discount_until and as_of > self.discount_until:
            return 1.0
        return self.discount


class PriceTable(BaseModel):
    """价格表。key = ``provider:model``（裸模型名仅作 v1 兼容的回退）。

    key 必须带 provider 前缀：同名模型在不同托管方价差可达 4 倍
    （DeepSeek-V4-Pro 官方 ¥3/¥6，SiliconFlow ¥12/¥24），裸模型名会给出差 4 倍的成本结论。
    """

    model_config = ConfigDict(extra="forbid")

    version: int = 1
    currency: str = "CNY"
    unit: Literal["per_mtok"] = Field(default="per_mtok", description="写死，避免「每千 token」误读")
    fetched_at: str | None = None
    models: dict[str, ModelPrice] = Field(default_factory=dict)

    def lookup(self, model: str, provider: str = "") -> ModelPrice | None:
        """先试 ``provider:model``，再试裸 model；都没有返回 **None**（不是 0 价）。

        返回 None 而不是零价条目是本层第一号 bug 的防线：写错一个模型名就静默算出
        「这条管线免费」，报告读者无从发现。调用方必须把 None 变成 missing_prices + "?"。
        """
        if provider:
            hit = self.models.get(f"{provider}:{model}")
            if hit is not None:
                return hit
        return self.models.get(model)


def _load_yaml(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        raise ValueError(f"配置文件为空: {path}")
    return data


def load_pipeline(name_or_path: str | Path) -> PipelineConfig:
    """加载管线配置。

    传内置管线名（如 ``baseline``）则从包内 configs/ 读取；
    传路径（含 / 或以 .yaml/.yml 结尾）则按用户自定义配置文件读取。
    """
    text = str(name_or_path)
    if text.endswith((".yaml", ".yml")) or "/" in text or "\\" in text:
        path = Path(name_or_path)
    else:
        path = BUILTIN_CONFIG_DIR / f"{text}.yaml"
        if not path.is_file() or not _is_pipeline_config(path):
            raise FileNotFoundError(f"没有内置管线 '{text}'，可选: {builtin_pipelines()}")
    return PipelineConfig.model_validate(_load_yaml(path))


def builtin_pipelines() -> list[str]:
    """内置管线名清单。

    configs/ 里还住着 prices.yaml、judge.yaml 这类非管线配置，靠「有没有 parser 键」
    区分而不是维护一份排除名单——后者每加一个新配置就得记得同步，忘了就会让用户
    在错误提示里看到一个根本不能用的「管线」。
    """
    return sorted(p.stem for p in BUILTIN_CONFIG_DIR.glob("*.yaml") if _is_pipeline_config(p))


def _is_pipeline_config(path: Path) -> bool:
    try:
        data = _load_yaml(path)
    except (ValueError, FileNotFoundError):
        return False
    return isinstance(data, dict) and "parser" in data


def load_prices(path: str | Path | None = None) -> PriceTable:
    """加载 API 价格表，默认读包内 configs/prices.yaml。"""
    if path is None:
        path = BUILTIN_CONFIG_DIR / "prices.yaml"
    return PriceTable.model_validate(_load_yaml(Path(path)))
