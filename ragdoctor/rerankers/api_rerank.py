"""rerank API 客户端（P2 strong：bge-reranker-v2-m3，SiliconFlow 托管）。

接口走 Cohere 风格的 /rerank：query + documents 进，(index, relevance_score)
列表出。返回的 score 只用于定序与展示——**落盘前必须把 rank 重排为 1..N**
（R4：rank 是全项目唯一权威顺序，score 不可比）。截断到 top_n 发生在重排
之后：reranker 是 P2 唯一改变「送进生成器的上下文」的组件，截断语义必须
与检索侧的 top_k 分开配置。
"""

from __future__ import annotations

import asyncio

import httpx

from ragdoctor.core.api import cached_usage, post_json, require_api_key, usage_from_response
from ragdoctor.core.cache import DiskCache
from ragdoctor.core.schema import Chunk, RetrievedChunk, TokenUsage

RERANK_PROMPT_VERSION = "rerank-v1"


class ApiReranker:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        *,
        provider: str = "",
        top_n: int = 5,
        cache_dir: str | None = None,
        timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if top_n < 1:
            raise ValueError(f"top_n 必须为正数，得到 {top_n}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.provider = provider
        self.api_key_env = api_key_env
        self.top_n = top_n
        self.timeout = timeout
        self._cache = DiskCache(cache_dir)
        self._transport = transport  # 测试缝：注入 httpx.MockTransport
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._client_loop is not loop:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                transport=self._transport,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
            self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self._client_loop = None

    async def rerank(
        self, query: str, hits: list[RetrievedChunk], *, client: httpx.AsyncClient | None = None
    ) -> tuple[list[RetrievedChunk], TokenUsage]:
        """对检索命中重排并截断到 top_n。返回 (新命中列表, usage)。

        缓存 key 含查询与全部候选 chunk 的 id+文本哈希——文本变了一分钱不花
        也要重新排序，否则静默用过期顺序。
        """
        if not hits:
            return [], TokenUsage(model=self.model, provider=self.provider)
        payload = {
            "model": self.model,
            "query": query,
            "documents": [h.chunk.text for h in hits],
            "top_n": min(self.top_n, len(hits)),
        }
        cache_key = DiskCache.make_key(
            {
                "kind": "rerank",
                "prompt_version": RERANK_PROMPT_VERSION,
                "base_url": self.base_url,
                **payload,
            }
        )
        cached = self._cache.get("rerank", cache_key)
        if isinstance(cached, dict) and isinstance(cached.get("results"), list):
            return self._apply(hits, cached["results"]), cached_usage(
                cached.get("usage"), model=self.model, provider=self.provider
            )

        api_key = require_api_key(self.api_key_env)
        active_client = client or self._get_client()
        data = await post_json(
            active_client,
            f"{self.base_url}/rerank",
            headers={"Authorization": f"Bearer {api_key}"},
            payload=payload,
        )

        # rerank 接口的 usage 字段各家不一（total_tokens / prompt_tokens 混用），
        # 归一到 prompt_tokens：rerank 没有 completion，输入 token 就是全部计费量
        raw_usage = data.get("usage") or {}
        total = int(raw_usage.get("total_tokens") or raw_usage.get("prompt_tokens") or 0)
        usage = TokenUsage(
            model=self.model,
            provider=self.provider,
            prompt_tokens=total,
            requests=1,
        )
        results = data.get("results") or []
        self._cache.set(
            "rerank", cache_key, {"results": results, "usage": usage.model_dump()}
        )
        return self._apply(hits, results), usage

    def _apply(
        self, hits: list[RetrievedChunk], results: list[dict]
    ) -> list[RetrievedChunk]:
        """按服务端顺序重建命中列表并重排 rank 为 1..N、截断到 top_n。"""
        reranked: list[RetrievedChunk] = []
        for item in results:
            try:
                idx = int(item["index"])
            except (KeyError, TypeError, ValueError):
                continue  # 单条坏结果丢弃，其余照用——隔离粒度到条
            if not 0 <= idx < len(hits):
                continue
            score = item.get("relevance_score")
            reranked.append(
                RetrievedChunk(
                    chunk=hits[idx].chunk,
                    score=float(score) if isinstance(score, (int, float)) else 0.0,
                    rank=len(reranked) + 1,
                )
            )
            if len(reranked) >= self.top_n:
                break
        # 服务端漏回部分文档时，剩余按原顺序补齐——静默丢候选等于暗中缩上下文
        if len(reranked) < min(self.top_n, len(hits)):
            used = {h.chunk.chunk_id for h in reranked}
            for hit in hits:
                if hit.chunk.chunk_id in used:
                    continue
                reranked.append(
                    RetrievedChunk(
                        chunk=hit.chunk, score=hit.score, rank=len(reranked) + 1
                    )
                )
                if len(reranked) >= self.top_n:
                    break
        return reranked
