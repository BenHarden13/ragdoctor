"""Listwise LLM 重排器（受 AutoRAG RankGPT 启发，兼容无 /rerank 端点的网关）。

当用户使用的平台只有 ``/chat/completions``（如 DeepSeek 官方、OpenCode Go 订阅网关）而无独立
``/rerank`` 接口时，把候选块编号喂给轻量聊天模型做一次列表重排，输出 JSON 索引数组：
- 严格重排 ``rank = 1..top_n``（遵守 R4 权威顺序契约）；
- 模型漏报或输出异常时按原检索顺序自动补齐，绝不静默丢弃候选或中断问答。
"""

from __future__ import annotations

import asyncio
import json

import httpx

from ragdoctor.core.api import cached_usage, post_json, require_api_key, usage_from_response
from ragdoctor.core.cache import DiskCache
from ragdoctor.core.schema import RetrievedChunk, TokenUsage
from ragdoctor.eval.judge import extract_json_object

LLM_RERANK_PROMPT_VERSION = "llm-rerank-v1"

_SYSTEM = (
    "你是严谨的文档检索相关性排序器。根据用户问题，对候选段落按「包含问题直接答案依据」的程度"
    "从高到低排序。只输出 JSON 对象：{\"ranking\": [序号整数列表，从 0 开始]}，不要输出任何其他内容。"
)


class LLMReranker:
    """基于 OpenAI 兼容 Chat 接口的 Listwise 重排器。"""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        *,
        provider: str = "",
        top_n: int = 5,
        max_chars_per_doc: int = 600,
        cache_dir: str | None = None,
        timeout: float = 90.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if top_n < 1:
            raise ValueError(f"top_n 必须为正数，得到 {top_n}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.provider = provider
        self.api_key_env = api_key_env
        self.top_n = top_n
        self.max_chars_per_doc = max_chars_per_doc
        self.timeout = timeout
        self._cache = DiskCache(cache_dir)
        self._transport = transport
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
        if not hits:
            return [], TokenUsage(model=self.model, provider=self.provider)
        snippets = [h.chunk.text[: self.max_chars_per_doc] for h in hits]
        user_body = (
            f"问题：{query}\n\n候选段落：\n"
            + "\n\n".join(f"[{i}] {text}" for i, text in enumerate(snippets))
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": user_body},
            ],
            "temperature": 0.0,
            "max_tokens": 256,
        }
        cache_key = DiskCache.make_key(
            {
                "kind": "llm_rerank",
                "prompt_version": LLM_RERANK_PROMPT_VERSION,
                "base_url": self.base_url,
                **payload,
            }
        )
        cached = self._cache.get("rerank", cache_key)
        if isinstance(cached, dict) and isinstance(cached.get("order"), list):
            return self._apply(hits, cached["order"]), cached_usage(
                cached.get("usage"), model=self.model, provider=self.provider
            )

        api_key = require_api_key(self.api_key_env)
        active_client = client or self._get_client()
        data = await post_json(
            active_client,
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            payload=payload,
        )

        choices = data.get("choices") or []
        content = choices[0].get("message", {}).get("content", "") if choices else ""
        parsed = extract_json_object(str(content)) or {}
        raw_order = parsed.get("ranking") if isinstance(parsed.get("ranking"), list) else []
        order = [idx for idx in raw_order if isinstance(idx, int) and 0 <= idx < len(hits)]
        usage = usage_from_response(self.model, data, provider=self.provider)
        self._cache.set("rerank", cache_key, {"order": order, "usage": usage.model_dump()})
        return self._apply(hits, order), usage

    def _apply(self, hits: list[RetrievedChunk], order: list[int]) -> list[RetrievedChunk]:
        seen: set[int] = set()
        reranked: list[RetrievedChunk] = []
        for idx in order:
            if idx in seen or not 0 <= idx < len(hits):
                continue
            seen.add(idx)
            reranked.append(
                RetrievedChunk(
                    chunk=hits[idx].chunk,
                    score=float(len(hits) - len(reranked)),
                    rank=len(reranked) + 1,
                )
            )
            if len(reranked) >= self.top_n:
                return reranked
        for idx, hit in enumerate(hits):
            if idx in seen:
                continue
            reranked.append(
                RetrievedChunk(chunk=hit.chunk, score=hit.score, rank=len(reranked) + 1)
            )
            if len(reranked) >= self.top_n:
                break
        return reranked
