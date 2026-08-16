"""pipeline 组装与编排测试。

注册表/组装错误全部离线；端到端用 examples 的真实 PDF + MockTransport
假网络——验证「解析→分块→嵌入→检索→生成」整条链路与 RunRecord 契约，
不花一分钱。
"""

import asyncio
from pathlib import Path

import httpx
import pytest

from tests.helpers import make_embedding_handler
from ragdoctor.core.config import ComponentConfig, PipelineConfig, load_pipeline
from ragdoctor.embedders.api_embed import ApiEmbedder
from ragdoctor.generators.deepseek import PROMPT_VERSION, DeepSeekGenerator
from ragdoctor.parsers.pymupdf import PyMuPDFParser
from ragdoctor.pipeline import Pipeline, build_pipeline
from ragdoctor.retrievers.dense import DenseRetriever
from ragdoctor.chunkers.fixed_window import FixedWindowChunker

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


class CharTokenizer:
    def encode_offsets(self, text):
        return [(i, i + 1) for i in range(len(text))]


def _config(**overrides) -> PipelineConfig:
    fields = dict(
        name="t",
        parser=ComponentConfig(name="pymupdf"),
        chunker=ComponentConfig(name="fixed_window"),
        embedder=ComponentConfig(
            name="api_embed",
            params={"provider": "p", "base_url": "https://x/v1", "model": "m", "api_key_env": "K"},
        ),
        retriever=ComponentConfig(name="dense"),
        generator=ComponentConfig(
            name="deepseek",
            params={"base_url": "https://x/v1", "model": "m", "api_key_env": "K"},
        ),
    )
    fields.update(overrides)
    return PipelineConfig(**fields)


class TestBuildPipeline:
    def test_unknown_component_lists_options(self, monkeypatch):
        cfg = _config(parser=ComponentConfig(name="不存在"))
        with pytest.raises(ValueError, match="pymupdf"):
            build_pipeline(cfg)

    def test_bad_param_name_reports_component(self):
        cfg = _config(retriever=ComponentConfig(name="dense", params={"topk": 5}))
        with pytest.raises(ValueError, match="dense"):
            build_pipeline(cfg)

    def test_reranker_not_implemented_yet(self):
        cfg = _config(reranker=ComponentConfig(name="api_rerank"))
        with pytest.raises(NotImplementedError, match="M3"):
            build_pipeline(cfg)

    def test_baseline_preset_builds_offline(self, monkeypatch):
        """内置 baseline 预设应能完整组装（tokenizer 打桩避免联网下载）。"""
        monkeypatch.setattr("ragdoctor.pipeline.load_tokenizer", lambda model: CharTokenizer())
        pipe = build_pipeline(load_pipeline("baseline"))
        assert isinstance(pipe.parser, PyMuPDFParser)
        assert isinstance(pipe.embedder, ApiEmbedder)
        assert isinstance(pipe.retriever, DenseRetriever)
        assert isinstance(pipe.generator, DeepSeekGenerator)


class TestEndToEndOffline:
    def _pipeline(self, tmp_path) -> Pipeline:
        cache = str(tmp_path / "cache")
        return Pipeline(
            config=_config(),
            parser=PyMuPDFParser(),
            chunker=FixedWindowChunker(CharTokenizer(), chunk_size=512, overlap=64),
            embedder=ApiEmbedder(
                provider="p",
                base_url="https://fake.test/v1",
                model="m",
                api_key_env="RAGD_E2E_KEY",
                cache_dir=cache,
                transport=httpx.MockTransport(make_embedding_handler()),
            ),
            retriever=DenseRetriever(top_k=4),
            generator=DeepSeekGenerator(
                base_url="https://fake.test/v1",
                model="m",
                api_key_env="RAGD_E2E_KEY",
                cache_dir=cache,
                transport=httpx.MockTransport(
                    lambda req: httpx.Response(
                        200,
                        json={
                            "choices": [{"message": {"content": "假答案（《x.pdf》第 1 页）"}}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                        },
                    )
                ),
            ),
        )

    def test_index_then_ask_on_example_pdfs(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAGD_E2E_KEY", "sk-test")
        pipe = self._pipeline(tmp_path)

        async def run():
            stats = await pipe.index(EXAMPLES_DIR)
            record = await pipe.ask("2024 年研发费用同比增长多少？", qid="q001")
            return stats, record

        index, record = asyncio.run(run())
        assert len(index.docs) == 3
        assert index.total_chunks >= 3
        # 页数是「每千页成本」的分母，必须从 Document 上留下来而不是切完块就丢
        assert index.total_pages == sum(d.pages for d in index.docs) > 0
        assert index.total_pages_with_text <= index.total_pages
        assert set(index.latency_ms) == {"parse", "chunk", "embed", "build", "total"}
        assert index.embedding_dim > 0
        assert all(d.sha256 for d in index.docs)
        assert index.model_dump_json()  # 必须能直接序列化落盘
        assert record.qid == "q001" and record.pipeline == "t"
        assert record.answer.startswith("假答案")
        assert 1 <= len(record.retrieval.hits) <= 4
        assert [h.rank for h in record.retrieval.hits] == list(range(1, len(record.retrieval.hits) + 1))
        assert record.retrieval.page_hits()  # 页对齐映射可用
        assert set(record.usage) == {"embed_query", "generate"}
        # total 是墙钟 t3-t0，不是三段之和：求和会漏掉编排开销
        assert set(record.latency_ms) == {"embed_query", "retrieve", "generate", "total"}
        assert record.latency_ms["total"] >= sum(
            record.latency_ms[s] for s in ("embed_query", "retrieve", "generate")
        )
        assert record.meta["prompt_version"] == PROMPT_VERSION
        # F11：生成器实际收到的上下文 id 现在就记，M3 reranker 接入后从 hits 反推必然错
        assert record.meta["generator_context_chunk_ids"] == [
            h.chunk.chunk_id for h in record.retrieval.hits
        ]
        assert record.created_at

    def test_empty_docs_dir_friendly_error(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAGD_E2E_KEY", "sk-test")
        pipe = self._pipeline(tmp_path)
        with pytest.raises(FileNotFoundError, match="PDF"):
            asyncio.run(pipe.index(tmp_path / "空目录不存在"))
