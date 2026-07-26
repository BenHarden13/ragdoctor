"""embedders/api_embed 测试（全离线，MockTransport）。"""

import asyncio

import httpx
import pytest

from tests.helpers import det_vector, make_embedding_handler
from ragdoctor.core import api as api_mod
from ragdoctor.core.api import ApiError
from ragdoctor.embedders.api_embed import ApiEmbedder


def _embedder(tmp_path, handler, **kwargs) -> ApiEmbedder:
    defaults = dict(
        provider="siliconflow",
        base_url="https://fake.test/v1",
        model="BAAI/bge-m3",
        api_key_env="RAGD_EMBED_KEY",
        cache_dir=str(tmp_path / "cache"),
        transport=httpx.MockTransport(handler),
    )
    defaults.update(kwargs)
    return ApiEmbedder(**defaults)


@pytest.fixture(autouse=True)
def _fake_key(monkeypatch):
    monkeypatch.setenv("RAGD_EMBED_KEY", "sk-test")


class TestBatchingAndAlignment:
    def test_batches_by_size_and_aligns_vectors(self, tmp_path):
        calls: list = []
        texts = [f"文本{i}" for i in range(7)]
        emb = _embedder(tmp_path, make_embedding_handler(calls=calls), batch_size=3)
        vectors, usage = asyncio.run(emb.embed_texts(texts))
        assert [len(c["input"]) for c in calls] == [3, 3, 1]
        assert vectors == [det_vector(t) for t in texts]  # 逐一对齐
        assert usage.model == "BAAI/bge-m3"
        assert usage.prompt_tokens == sum(len(t) for t in texts)

    def test_empty_text_rejected(self, tmp_path):
        emb = _embedder(tmp_path, make_embedding_handler())
        with pytest.raises(ValueError, match="为空"):
            asyncio.run(emb.embed_texts(["好的", "   "]))

    def test_invalid_batch_size(self, tmp_path):
        with pytest.raises(ValueError, match="batch_size"):
            _embedder(tmp_path, make_embedding_handler(), batch_size=0)


class TestCache:
    def test_second_call_hits_cache_without_requests(self, tmp_path):
        calls: list = []
        texts = ["甲", "乙", "丙"]
        emb = _embedder(tmp_path, make_embedding_handler(calls=calls))
        first, usage1 = asyncio.run(emb.embed_texts(texts))
        assert len(calls) == 1 and usage1.prompt_tokens > 0
        second, usage2 = asyncio.run(emb.embed_texts(texts))
        assert second == first
        assert len(calls) == 1  # 没有新请求
        assert usage2.prompt_tokens == 0  # 缓存命中不计费

    def test_partial_cache_only_fetches_missing(self, tmp_path):
        calls: list = []
        emb = _embedder(tmp_path, make_embedding_handler(calls=calls))
        asyncio.run(emb.embed_texts(["甲", "乙"]))
        asyncio.run(emb.embed_texts(["乙", "丙", "甲"]))
        assert len(calls) == 2
        assert calls[1]["input"] == ["丙"]  # 只补缺失的

    def test_different_base_url_does_not_share_cache(self, tmp_path):
        """同 provider/model 但换端点（自建 TEI、别家云）时向量不可互换——
        混入同一 faiss 索引会让余弦分数静默失真。"""
        cache = str(tmp_path / "cache")
        calls_a: list = []
        calls_b: list = []
        a = _embedder(
            tmp_path,
            make_embedding_handler(calls=calls_a),
            cache_dir=cache,
            base_url="https://a.test/v1",
        )
        b = _embedder(
            tmp_path,
            make_embedding_handler(calls=calls_b),
            cache_dir=cache,
            base_url="https://b.test/v1",
        )
        asyncio.run(a.embed_texts(["同一句"]))
        asyncio.run(b.embed_texts(["同一句"]))
        assert len(calls_a) == 1 and len(calls_b) == 1  # b 没有读到 a 的缓存

    def test_query_shares_cache_with_texts(self, tmp_path):
        calls: list = []
        emb = _embedder(tmp_path, make_embedding_handler(calls=calls))
        asyncio.run(emb.embed_texts(["同一句"]))
        vec, usage = asyncio.run(emb.embed_query("同一句"))
        assert vec == det_vector("同一句")
        assert len(calls) == 1 and usage.prompt_tokens == 0


class TestFailures:
    def test_429_retried_then_succeeds(self, tmp_path, monkeypatch):
        async def no_sleep(_):
            pass

        monkeypatch.setattr(api_mod.asyncio, "sleep", no_sleep)
        attempts: list[int] = []
        ok_handler = make_embedding_handler()

        def handler(request):
            attempts.append(1)
            if len(attempts) == 1:
                return httpx.Response(429, text="rate limited")
            return ok_handler(request)

        emb = _embedder(tmp_path, handler)
        vectors, _ = asyncio.run(emb.embed_texts(["重试"]))
        assert vectors == [det_vector("重试")]
        assert len(attempts) == 2

    def test_missing_api_key_raises_before_request(self, tmp_path, monkeypatch):
        monkeypatch.delenv("RAGD_EMBED_KEY")
        emb = _embedder(tmp_path, make_embedding_handler())
        with pytest.raises(ApiError, match="RAGD_EMBED_KEY"):
            asyncio.run(emb.embed_texts(["文"]))

    def test_response_count_mismatch_raises(self, tmp_path):
        def handler(request):
            return httpx.Response(
                200, json={"data": [], "usage": {"prompt_tokens": 0, "total_tokens": 0}}
            )

        emb = _embedder(tmp_path, handler)
        with pytest.raises(ApiError, match="不一致"):
            asyncio.run(emb.embed_texts(["文"]))

    def test_earlier_batches_cached_even_if_later_batch_fails(self, tmp_path, monkeypatch):
        """省钱契约：批次 A 成功后立刻落缓存，批次 B 失败不连坐。"""

        async def no_sleep(_):
            pass

        monkeypatch.setattr(api_mod.asyncio, "sleep", no_sleep)
        ok_handler = make_embedding_handler()

        def handler(request):
            import json

            if "坏" in json.loads(request.content)["input"]:
                return httpx.Response(400, text="bad")
            return ok_handler(request)

        emb = _embedder(tmp_path, handler, batch_size=1, concurrency=1)
        with pytest.raises(ApiError):
            asyncio.run(emb.embed_texts(["好句", "坏"]))
        calls: list = []
        emb2 = _embedder(tmp_path, make_embedding_handler(calls=calls))
        asyncio.run(emb2.embed_texts(["好句"]))
        assert calls == []  # 上一轮成功批次已在缓存里
