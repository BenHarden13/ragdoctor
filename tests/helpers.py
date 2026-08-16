"""共享测试工具：确定性的假 embeddings / chat API。

det_vector 只依赖文本内容——同文本必同向量（缓存/对齐断言的基础），
不同文本大概率不同。所有网络交互一律走 httpx.MockTransport，测试全离线。
"""

import json

import httpx


def det_vector(text: str, dim: int = 8) -> list[float]:
    seed = sum(ord(ch) for ch in text)
    return [float((seed * (i + 3)) % 101 + 1) for i in range(dim)]


def make_embedding_handler(dim: int = 8, calls: list | None = None):
    """返回 OpenAI 兼容 /embeddings 的 MockTransport handler。

    calls 传入 list 时记录每次请求体，用于断言分批与缓存行为。
    usage.prompt_tokens 按「字符数」模拟，方便测 usage 累计。
    """

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if calls is not None:
            calls.append(body)
        texts = body["input"]
        data = [
            {"object": "embedding", "index": i, "embedding": det_vector(t, dim)}
            for i, t in enumerate(texts)
        ]
        tokens = sum(len(t) for t in texts)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": data,
                "usage": {"prompt_tokens": tokens, "completion_tokens": 0, "total_tokens": tokens},
            },
        )

    return handler


def chat_response(content: str, *, finish_reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {"message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30},
        },
    )


class RoleChatHandler:
    """按 system prompt 分发的假 chat/completions 网络（judge / genqa 共用）。

    分发表是「system 片段 -> 返回值」，返回值可以是字符串、(正文, finish_reason)
    或 int 状态码（模拟 API 失败）。找不到匹配的 system 时抛 AssertionError——
    测试网络必须封闭，静默漏过的请求等于没测到。
    """

    def __init__(self, dispatch: dict[str, object]):
        self.dispatch = dispatch
        self.calls: list[dict] = []

    def content_for(self, system: str) -> object:
        for marker, value in self.dispatch.items():
            if marker in system:
                return value
        raise AssertionError(f"未知 system prompt：{system[:60]!r}")

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(body)
        system = body["messages"][0]["content"]
        item = self.content_for(system)
        if isinstance(item, int):
            return httpx.Response(item, json={"error": {"message": "boom"}})
        text, finish = item if isinstance(item, tuple) else (item, "stop")
        return chat_response(text, finish_reason=finish)


def fake_price_table() -> "PriceTable":
    """离线价格表：覆盖测试管线模型 m 与 judge 模型 judge-m，各 1 元/2 元每 Mtok。"""
    from ragdoctor.core.config import ModelPrice, PriceTable, PriceTier

    tier = PriceTier(input_per_mtok_rmb=1.0, output_per_mtok_rmb=2.0)
    return PriceTable(
        version=2,
        fetched_at="2026-01-01",
        models={
            "p:m": ModelPrice(provider="p", tiers=[tier]),
            "sf:judge-m": ModelPrice(provider="sf", tiers=[tier]),
        },
    )


def offline_pipeline(tmp_path, name: str = "t", *, generator_handler=None):
    """全离线 Pipeline：examples PDF + 假 embedding + 假生成（test_pipeline 同款）。"""
    import httpx

    from ragdoctor.chunkers.fixed_window import FixedWindowChunker
    from ragdoctor.core.config import ComponentConfig, PipelineConfig
    from ragdoctor.embedders.api_embed import ApiEmbedder
    from ragdoctor.generators.deepseek import DeepSeekGenerator
    from ragdoctor.parsers.pymupdf import PyMuPDFParser
    from ragdoctor.pipeline import Pipeline
    from ragdoctor.retrievers.dense import DenseRetriever

    class CharTokenizer:
        def encode_offsets(self, text):
            return [(i, i + 1) for i in range(len(text))]

    cache = str(tmp_path / "cache")
    if generator_handler is None:
        generator_handler = lambda req: chat_response("假答案（《x.pdf》第 1 页）")  # noqa: E731
    return Pipeline(
        config=PipelineConfig(
            name=name,
            parser=ComponentConfig(name="pymupdf"),
            chunker=ComponentConfig(name="fixed_window"),
            embedder=ComponentConfig(
                name="api_embed",
                params={"provider": "p", "base_url": "https://x/v1", "model": "m", "api_key_env": "K"},
            ),
            retriever=ComponentConfig(name="dense"),
            generator=ComponentConfig(
                name="deepseek",
                params={
                    "provider": "p",
                    "base_url": "https://x/v1",
                    "model": "m",
                    "api_key_env": "K",
                },
            ),
        ),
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
            provider="p",
            cache_dir=cache,
            transport=httpx.MockTransport(generator_handler),
        ),
    )
