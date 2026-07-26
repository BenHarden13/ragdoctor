"""YAML 配置加载（pydantic 校验）。

一条管线 = 一份 YAML 预设（SPEC §2）。组件用「注册表名 + 参数字典」描述，
配置层不 import 任何具体实现，组件实例化由注册表在运行时完成，保证可插拔。

API key 一律不进 YAML：配置里只写环境变量名（如 params.api_key_env），
由组件在运行时读取。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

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
    embedder: ComponentConfig
    retriever: ComponentConfig
    reranker: ComponentConfig | None = None
    generator: ComponentConfig


class ModelPrice(BaseModel):
    """某个 API 模型的单价（人民币元 / 百万 token）。"""

    model_config = ConfigDict(extra="forbid")

    input_per_mtok_rmb: float = 0.0
    output_per_mtok_rmb: float = 0.0


class PriceTable(BaseModel):
    """模型名 -> 单价。M2 成本统计据此计算。"""

    model_config = ConfigDict(extra="forbid")

    models: dict[str, ModelPrice] = Field(default_factory=dict)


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
        if not path.is_file():
            builtin = sorted(p.stem for p in BUILTIN_CONFIG_DIR.glob("*.yaml") if p.stem != "prices")
            raise FileNotFoundError(f"没有内置管线 '{text}'，可选: {builtin}")
    return PipelineConfig.model_validate(_load_yaml(path))


def load_prices(path: str | Path | None = None) -> PriceTable:
    """加载 API 价格表，默认读包内 configs/prices.yaml。"""
    if path is None:
        path = BUILTIN_CONFIG_DIR / "prices.yaml"
    return PriceTable.model_validate(_load_yaml(Path(path)))
