"""页面级按需多模态混合向量化器（P4 smart 处方管线）。

核心降本机制：
- 普通结构化文本/表格块与带正文的图文混合块（``c.text.strip()`` 非空且
  ``c.meta.get("route") != "scan_visual"``）：直接走 ``ApiEmbedder`` 批量嵌入，
  **零 VLM 索引调用**；
- 仅对无文本层扫描页（``route == "scan_visual"`` 或 ``not c.text.strip()``）：
  按需调用 VLM 生成结构化页面视觉描述（复用 ``DiskCache`` 图像哈希缓存），写入
  ``c.meta["visual_caption"]``，并同步回填 ``c.text = "[视觉页摘要]\\n" + caption``，
  使下游稠密检索、BM25 混合检索（``hybrid_rrf``）及重排器（``api_rerank``）均可无缝工作且无空串异常；
- VLM 索引阶段产生的额外 token 精确归入 ``self.extra_usage = {"vlm_index": vlm_usage}``
  （无扫描页时为空字典 ``{}``），100% 兼容 ``Pipeline.index()`` 与 ``eval.cost`` 成本核算契约。
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
from pathlib import Path
from typing import Any

import httpx

from ragdoctor.core.api import (
    ApiError,
    cached_usage,
    post_json,
    require_api_key,
    usage_from_response,
)
from ragdoctor.core.cache import DiskCache
from ragdoctor.core.schema import Chunk, TokenUsage
from ragdoctor.embedders.api_embed import ApiEmbedder
from ragdoctor.embedders.colqwen import VLM_CAPTION_PROMPT_VERSION, _CAPTION_PROMPT


def _image_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


class HybridMultimodalEmbedder:
    """按块模态自动分流的混合向量化器：有字块直走文本 Embedding，纯扫描块按需调 VLM 转写再向量化。"""

    def __init__(
        self,
        provider: str = "siliconflow",
        base_url: str = "https://api.siliconflow.cn/v1",
        embed_model: str = "Pro/BAAI/bge-m3",
        vlm_model: str = "Qwen/Qwen3-VL-32B-Instruct",
        api_key_env: str = "SILICONFLOW_API_KEY",
        concurrency: int = 8,
        cache_dir: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        batch_size: int = 32,
        embed_mode: str = "api",
        timeout: float = 120.0,
        vlm_provider: str | None = None,
        vlm_base_url: str | None = None,
        vlm_api_key_env: str | None = None,
        backfill_chunk_text: bool = True,
    ) -> None:
        if concurrency < 1:
            raise ValueError(f"concurrency 必须为正数，得到 {concurrency}")
        if batch_size < 1:
            raise ValueError(f"batch_size 必须为正数，得到 {batch_size}")
        self.provider = provider if embed_mode == "api" else "local"
        self.base_url = base_url.rstrip("/")
        self.embed_model = embed_model
        self.model = embed_model if embed_mode == "api" else "char_ngram"
        self.vlm_provider = vlm_provider or provider
        self.vlm_base_url = (vlm_base_url or base_url).rstrip("/")
        self.vlm_model = vlm_model
        self.api_key_env = api_key_env
        self.vlm_api_key_env = vlm_api_key_env or api_key_env
        self.concurrency = concurrency
        self.batch_size = batch_size
        self.embed_mode = embed_mode
        self.timeout = timeout
        self.backfill_chunk_text = backfill_chunk_text
        self._cache = DiskCache(cache_dir)
        self._transport = transport
        self.extra_usage: dict[str, TokenUsage] = {}
        self.last_compute: dict[str, float] = {}

        if embed_mode == "local":
            from ragdoctor.embedders.local_embed import LocalNGramEmbedder

            self._text_embedder: Any = LocalNGramEmbedder()
        else:
            self._text_embedder = ApiEmbedder(
                provider=provider,
                base_url=base_url,
                model=embed_model,
                api_key_env=api_key_env,
                batch_size=batch_size,
                concurrency=concurrency,
                cache_dir=cache_dir,
                timeout=timeout,
                transport=transport,
            )

    def _caption_cache_key(self, image_path: str) -> str:
        return DiskCache.make_key(
            {
                "kind": "vlm_page_caption",
                "prompt_version": VLM_CAPTION_PROMPT_VERSION,
                "base_url": self.vlm_base_url,
                "model": self.vlm_model,
                "image_sha256": _image_sha256(image_path),
            }
        )

    async def _describe_image(
        self,
        image_path: str,
        client: httpx.AsyncClient,
        api_key: str,
        semaphore: asyncio.Semaphore,
    ) -> tuple[str, TokenUsage]:
        cache_key = self._caption_cache_key(image_path)
        cached = self._cache.get("llm", cache_key)
        if isinstance(cached, dict) and isinstance(cached.get("caption"), str):
            return cached["caption"], cached_usage(
                cached.get("usage"), model=self.vlm_model, provider=self.vlm_provider
            )

        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        payload = {
            "model": self.vlm_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                        {"type": "text", "text": _CAPTION_PROMPT},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 1536,
        }
        async with semaphore:
            data = await post_json(
                client,
                f"{self.vlm_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                payload=payload,
            )
        choices = data.get("choices") or []
        content = choices[0].get("message", {}).get("content") if choices else None
        if not isinstance(content, str) or not content.strip():
            raise ApiError(f"VLM 页面转写返回空内容: {image_path}")
        usage = usage_from_response(self.vlm_model, data, provider=self.vlm_provider)
        self._cache.set("llm", cache_key, {"caption": content, "usage": usage.model_dump()})
        return content, usage

    @staticmethod
    def _needs_vlm_caption(chunk: Chunk) -> bool:
        if chunk.meta.get("route") == "scan_visual":
            return True
        return not chunk.text.strip()

    async def embed_chunks(self, chunks: list[Chunk]) -> tuple[list[list[float]], TokenUsage]:
        if not chunks:
            self.extra_usage = {}
            return [], TokenUsage(model=self.model, provider=self.provider)

        vlm_usage = TokenUsage(model=self.vlm_model, provider=self.vlm_provider)
        vlm_targets: list[int] = []
        texts_to_embed: list[str] = [""] * len(chunks)

        for idx, c in enumerate(chunks):
            if not self._needs_vlm_caption(c):
                texts_to_embed[idx] = c.text.strip()
                continue

            preset = str(c.meta.get("visual_caption") or "").strip()
            if preset:
                formatted = f"[视觉页摘要]\n{preset}"
                if self.backfill_chunk_text and not c.text.strip():
                    c.text = formatted
                texts_to_embed[idx] = formatted
            elif c.image_path and Path(c.image_path).is_file():
                vlm_targets.append(idx)
            else:
                fallback = (
                    str(c.meta.get("text_proxy") or "").strip()
                    or f"[扫描图像页 {c.doc_id} 第 {c.pages[0]} 页]"
                )
                if self.backfill_chunk_text and not c.text.strip():
                    c.text = fallback
                texts_to_embed[idx] = fallback

        if vlm_targets:
            uncached = any(
                self._cache.get("llm", self._caption_cache_key(str(chunks[i].image_path))) is None
                for i in vlm_targets
            )
            api_key = require_api_key(self.vlm_api_key_env) if uncached else ""
            semaphore = asyncio.Semaphore(self.concurrency)
            async with httpx.AsyncClient(
                timeout=self.timeout, transport=self._transport
            ) as client:
                tasks = [
                    self._describe_image(str(chunks[i].image_path), client, api_key, semaphore)
                    for i in vlm_targets
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)

            for idx, res in zip(vlm_targets, results, strict=True):
                if isinstance(res, BaseException):
                    raise res
                cap, u = res
                c = chunks[idx]
                c.meta["visual_caption"] = cap
                formatted = f"[视觉页摘要]\n{cap}"
                if self.backfill_chunk_text:
                    c.text = formatted
                    c.token_count = max(c.token_count or 0, len(cap))
                texts_to_embed[idx] = formatted
                vlm_usage.prompt_tokens += u.prompt_tokens
                vlm_usage.completion_tokens += u.completion_tokens
                vlm_usage.cached_tokens += u.cached_tokens
                vlm_usage.cache_write_tokens += u.cache_write_tokens
                vlm_usage.requests += u.requests
                vlm_usage.attempts += u.attempts

        # 最终防空保护：确保送入 ApiEmbedder / BM25 / Reranker 的每条文本均非空
        for idx, t in enumerate(texts_to_embed):
            if not t.strip():
                c = chunks[idx]
                safe_text = f"[文档块 {c.doc_id} 第 {c.pages[0]} 页]"
                texts_to_embed[idx] = safe_text
                if self.backfill_chunk_text and not c.text.strip():
                    c.text = safe_text

        vectors, emb_usage = await self._text_embedder.embed_texts(texts_to_embed)

        # 冷启动口径还原：部分/全部命中本地缓存时，保证 list 标准成本稳定可复现
        expected_reqs = (len(texts_to_embed) + self.batch_size - 1) // max(1, self.batch_size)
        if emb_usage.model and (emb_usage.requests == 0 or emb_usage.requests < expected_reqs):
            billed_in = (
                emb_usage.prompt_tokens
                if emb_usage.billed_prompt_tokens is None
                else emb_usage.billed_prompt_tokens
            )
            cold_est = sum(max(1, len(t)) + 2 for t in texts_to_embed)
            emb_usage = emb_usage.model_copy(
                update={
                    "billed_prompt_tokens": billed_in,
                    "prompt_tokens": max(emb_usage.prompt_tokens, cold_est),
                }
            )

        self.extra_usage = {"vlm_index": vlm_usage} if vlm_usage.total_tokens > 0 else {}
        return vectors, emb_usage

    async def embed_query(self, text: str) -> tuple[list[float], TokenUsage]:
        return await self._text_embedder.embed_query(text)

    async def aclose(self) -> None:
        close_fn = getattr(self._text_embedder, "aclose", None)
        if callable(close_fn):
            await close_fn()
