"""core/config 测试：内置预设加载、字段校验、价格表。"""

import pytest
from pydantic import ValidationError

from ragdoctor.core.config import (
    PipelineConfig,
    load_pipeline,
    load_prices,
)


class TestLoadBaseline:
    def test_components_match_spec_p1(self):
        cfg = load_pipeline("baseline")
        assert cfg.name == "baseline"
        assert cfg.parser.name == "pymupdf"
        assert cfg.chunker.name == "fixed_window"
        assert cfg.chunker.params["chunk_size"] == 512
        assert cfg.embedder.name == "api_embed"
        assert cfg.embedder.params["model"] == "BAAI/bge-m3"
        assert cfg.retriever.name == "dense"
        assert cfg.reranker is None
        assert cfg.generator.name == "deepseek"
        # 官方别名 deepseek-chat 已于 2026-07-24 弃用，默认走 SiliconFlow 托管的 V4-Flash
        assert cfg.generator.params["model"] == "deepseek-ai/DeepSeek-V4-Flash"

    def test_api_keys_not_in_yaml(self):
        """安全约束：配置里只能有环境变量名，不能有 key 本体。"""
        cfg = load_pipeline("baseline")
        for component in (cfg.embedder, cfg.generator):
            assert "api_key" not in component.params
            assert component.params["api_key_env"].isupper()

    def test_unknown_builtin_lists_choices(self):
        with pytest.raises(FileNotFoundError, match="baseline"):
            load_pipeline("no_such_pipeline")

    def test_load_by_explicit_path(self, tmp_path):
        yaml_text = """
name: mini
parser: {name: pymupdf}
chunker: {name: fixed_window}
embedder: {name: api_embed}
retriever: {name: dense}
generator: {name: deepseek}
"""
        path = tmp_path / "mini.yaml"
        path.write_text(yaml_text, encoding="utf-8")
        cfg = load_pipeline(path)
        assert cfg.name == "mini"
        assert cfg.reranker is None

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_pipeline(tmp_path / "absent.yaml")


class TestValidation:
    def test_typo_field_rejected(self):
        """extra=forbid：写错字段名必须报错，不能静默吞掉。"""
        with pytest.raises(ValidationError, match="chunkr"):
            PipelineConfig.model_validate(
                {
                    "name": "x",
                    "parser": {"name": "pymupdf"},
                    "chunkr": {"name": "fixed_window"},
                    "embedder": {"name": "api_embed"},
                    "retriever": {"name": "dense"},
                    "generator": {"name": "deepseek"},
                }
            )

    def test_missing_required_component_rejected(self):
        with pytest.raises(ValidationError, match="generator"):
            PipelineConfig.model_validate({"name": "x", "parser": {"name": "pymupdf"}})


class TestPrices:
    def test_builtin_prices_cover_p1_models(self):
        """价格表必须覆盖 baseline 配置实际引用的模型。

        v2 起查询走 lookup(model, provider)：key 是 provider:model，因为同名模型在不同托管方
        价差可达 4 倍，裸模型名会给出差 4 倍的成本结论。
        """
        prices = load_prices()
        generator = load_pipeline("baseline").generator
        price = prices.lookup(generator.params["model"], generator.params["provider"])
        assert price is not None
        assert price.tiers[0].input_per_mtok_rmb > 0
        assert prices.lookup("BAAI/bge-m3", "siliconflow") is not None

    def test_unknown_model_returns_none_not_zero_price(self):
        """缺价格必须显式返回 None：静默算 0 会让报告宣称「这条管线免费」。"""
        assert load_prices().lookup("no-such-model", "siliconflow") is None
