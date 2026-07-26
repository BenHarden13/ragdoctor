"""OpenAI 兼容 embeddings API 客户端（P1 baseline 默认走 SiliconFlow bge-m3）。

缓存契约（SPEC §4 必做）：以「provider + 模型 + 单条文本」为 key 逐文本缓存，
批次只是传输单位——重跑评测时无论怎样重新分批，命中都不受影响。usage 只统计
真实发生的 API 调用，缓存命中不计 token（也确实没花钱）。

并发契约：按 batch_size 分批（SiliconFlow 的 input 数组上限是 32 条），
asyncio.Semaphore 控制在途请求数；单请求的重试退避在 core.api.post_json。
"""

from __future__ import annotations

import asyncio

import httpx

from ragdoctor.core.api import ApiError, post_json, require_api_key, usage_from_response
from ragdoctor.core.cache import DiskCache
from ragdoctor.core.schema import TokenUsage


class ApiEmbedder:
    def __init__(
        self,
        provider: str,
        base_url: str,
        model: str,
        api_key_env: str,
        batch_size: int = 32,
        concurrency: int = 8,
        cache_dir: str | None = None,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size 必须为正数，得到 {batch_size}")
        if concurrency < 1:
            raise ValueError(f"concurrency 必须为正数，得到 {concurrency}")
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.batch_size = batch_size
        self.concurrency = concurrency
        self.timeout = timeout
        self._cache = DiskCache(cache_dir)
        self._transport = transport  # 测试缝：注入 httpx.MockTransport

    async def embed_texts(self, texts: list[str]) -> tuple[list[list[float]], TokenUsage]:
        """批量向量化，返回与输入逐一对齐的向量列表 + 本次真实消耗。"""
        for i, text in enumerate(texts):
            if not text.strip():
                raise ValueError(f"第 {i} 条待嵌入文本为空——上游 chunker 不应产出空块")

        vectors: list[list[float] | None] = [None] * len(texts)
        usage = TokenUsage(model=self.model, provider=self.provider)
        missing: list[int] = []
        for i, text in enumerate(texts):
            cached = self._cache_get(text)
            if cached is not None:
                vectors[i] = cached
            else:
                missing.append(i)
        if missing:
            api_key = require_api_key(self.api_key_env)
            headers = {"Authorization": f"Bearer {api_key}"}
            url = f"{self.base_url}/embeddings"
            semaphore = asyncio.Semaphore(self.concurrency)
            batches = [
                [(i, texts[i]) for i in missing[offset : offset + self.batch_size]]
                for offset in range(0, len(missing), self.batch_size)
            ]
            async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
                # return_exceptions=True：让所有批次先落定再抛错——成功批次已经
                # 写入缓存（钱没白花），也避免兄弟任务在 client 关闭后还在后台跑
                results = await asyncio.gather(
                    *(self._embed_batch(client, url, headers, semaphore, b) for b in batches),
                    return_exceptions=True,
                )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
                pairs, batch_usage = result
                for i, vec in pairs:
                    vectors[i] = vec
                usage.prompt_tokens += batch_usage.prompt_tokens
                usage.cached_tokens += batch_usage.cached_tokens
                usage.requests += batch_usage.requests
                usage.attempts += batch_usage.attempts
        # 部分文本命中本地缓存时，prompt_tokens 只统计了真实调用的那部分——它同时就是
        # 计费口径。冷启动口径（全部文本都要嵌入）由 IndexRecord 的 calibration 侧处理。
        usage.billed_prompt_tokens = usage.prompt_tokens
        filled = [v for v in vectors if v is not None]
        if len(filled) != len(vectors):  # 理论不可达：缓存与批结果必覆盖全部下标
            raise ApiError("内部错误：部分文本未获得向量")
        return filled, usage

    async def embed_query(self, text: str) -> tuple[list[float], TokenUsage]:
        """单条查询向量化（同一套缓存：重复评测同一问题集不再花钱）。"""
        vectors, usage = await self.embed_texts([text])
        return vectors[0], usage

    async def _embed_batch(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        semaphore: asyncio.Semaphore,
        batch: list[tuple[int, str]],
    ) -> tuple[list[tuple[int, list[float]]], TokenUsage]:
        batch_texts = [t for _, t in batch]
        async with semaphore:
            data = await post_json(
                client,
                url,
                headers=headers,
                payload={"model": self.model, "input": batch_texts, "encoding_format": "float"},
            )
        items = data.get("data") or []
        if len(items) != len(batch):
            raise ApiError(f"embeddings 响应条数 {len(items)} 与请求条数 {len(batch)} 不一致")
        by_index: dict[int, list[float]] = {}
        for item in items:
            idx = item.get("index")
            vec = item.get("embedding")
            if not isinstance(idx, int) or not 0 <= idx < len(batch) or not isinstance(vec, list):
                raise ApiError(f"embeddings 响应格式异常：index={idx!r}")
            by_index[idx] = vec
        if len(by_index) != len(batch):
            raise ApiError("embeddings 响应的 index 有缺失或重复")
        pairs: list[tuple[int, list[float]]] = []
        for pos, (orig_i, text) in enumerate(batch):
            vec = by_index[pos]
            # 成功一批就立刻落缓存：后续批次即使失败，这批的钱也没白花
            self._cache.set("embedding", self._cache_key(text), vec)
            pairs.append((orig_i, vec))
        return pairs, usage_from_response(self.model, data, provider=self.provider)

    def _cache_get(self, text: str) -> list[float] | None:
        return self._cache.get("embedding", self._cache_key(text))

    def _cache_key(self, text: str) -> str:
        # base_url 必须进 key：provider 只是自由文本标签，同名模型在不同端点
        # （自建 TEI/vLLM、别家云）的量化与 pooling 可能不同，向量不可互换——
        # 混入同一索引会让余弦分数系统性失真且全程无报错。
        return DiskCache.make_key(
            {
                "kind": "embedding",
                "provider": self.provider,
                "base_url": self.base_url,
                "model": self.model,
                "text": text,
            }
        )
