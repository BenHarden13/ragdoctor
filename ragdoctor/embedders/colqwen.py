"""P3 视觉向量化器：支持本地 GPU ColQwen2.5 多向量，以及零本地 GPU 的 VLM 视觉摘要嵌入。

两条路径覆盖不同硬件条件（把 P3 从「必须去租 GPU 才能试」变成「一个 API key 也能跑」）：

1. ``ColQwenEmbedder``（``colqwen``，SPEC §2 原生方案）：
   延迟导入 ``sentence-transformers``（>=6.0 原生支持 ``vidore/colqwen2.5-v0.2`` 多向量）或
   ``colpali-engine``，把 ``Chunk.image_path`` 编码为 ``(N_patches, D)`` 多向量并记录
   ``compute={"gpu_hours": ...}`` 供 ``eval.cost`` 核算卡时成本。
2. ``VLMPageEmbedder``（``vlm_page_embed``，零本地 GPU 云端方案）：
   索引期调一次轻量 VLM 把页面图片转写成结构化视觉描述（含扫描件印章文字、表格行列、公式符号），
   按图像内容哈希落 ``DiskCache``，再送 ``ApiEmbedder`` 或 ``LocalNGramEmbedder`` 向量化；
   问答期 ``VLMGenerator`` 仍直接读取原始 PNG 看图回答。
"""

from __future__ import annotations

import base64
import hashlib
import time
from collections.abc import Callable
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

VLM_CAPTION_PROMPT_VERSION = "p3-vlm-index-v1"

_CAPTION_PROMPT = (
    "请完整、逐字提取这张文档页面图片中的所有可见文字、标题、编号、表格（用 ` | ` 分隔列）"
    "以及数学公式（保留符号与参数值）。只输出提取内容，不要解释。"
)


def _image_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


class ColQwenEmbedder:
    """ColQwen2 / ColQwen2.5 多向量页面编码器（GPU 可选依赖 + 测试桩注入缝）。"""

    compute_price_key = "local:colqwen2"

    def __init__(
        self,
        model: str = "vidore/colqwen2.5-v0.2",
        *,
        device: str | None = None,
        batch_size: int = 4,
        cache_dir: str | None = None,
        encode_images_fn: Callable[[list[str]], list[list[list[float]]]] | None = None,
        encode_query_fn: Callable[[str], list[list[float]]] | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self._cache = DiskCache(cache_dir)
        self._encode_images_fn = encode_images_fn
        self._encode_query_fn = encode_query_fn
        self._backend: Any = None
        self.last_compute: dict[str, float] = {}

    def _ensure_backend(self) -> None:
        if self._backend is not None or self._encode_images_fn is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as e:
            raise RuntimeError(
                "未安装 ColQwen 运行时依赖。可选两种方式运行 P3 视觉管线：\n"
                "1) 本地/AutoDL GPU：uv pip install 'sentence-transformers[image]>=6.0' torch pillow\n"
                "2) 零本地 GPU（纯 API）：使用内置 configs/visual.yaml 默认的 vlm_page_embed 模式"
            ) from e
        kwargs: dict[str, Any] = {"trust_remote_code": True}
        if self.device:
            kwargs["device"] = self.device
        self._backend = SentenceTransformer(self.model, **kwargs)

    async def embed_chunks(self, chunks: list[Chunk]) -> tuple[list[Any], TokenUsage]:
        image_paths: list[str] = []
        for c in chunks:
            if not c.image_path:
                raise ValueError(f"ColQwen 需要 Chunk.image_path，块 {c.chunk_id} 缺失图片路径")
            image_paths.append(c.image_path)

        vectors: list[Any] = [None] * len(image_paths)
        missing: list[int] = []
        for i, p in enumerate(image_paths):
            key = DiskCache.make_key({"kind": "colqwen_img", "model": self.model, "sha": _image_sha256(p)})
            cached = self._cache.get("embedding", key)
            if cached is not None:
                vectors[i] = cached
            else:
                missing.append(i)

        t0 = time.perf_counter()
        if missing:
            self._ensure_backend()
            to_encode = [image_paths[i] for i in missing]
            if self._encode_images_fn is not None:
                encoded = self._encode_images_fn(to_encode)
            else:
                from PIL import Image  # type: ignore[import-not-found]

                imgs = [Image.open(p).convert("RGB") for p in to_encode]
                raw = self._backend.encode(imgs, batch_size=self.batch_size)
                encoded = [arr.tolist() if hasattr(arr, "tolist") else list(arr) for arr in raw]
            for pos, orig_idx in enumerate(missing):
                vec = encoded[pos]
                key = DiskCache.make_key(
                    {"kind": "colqwen_img", "model": self.model, "sha": _image_sha256(image_paths[orig_idx])}
                )
                self._cache.set("embedding", key, vec)
                vectors[orig_idx] = vec
        elapsed_hours = (time.perf_counter() - t0) / 3600.0 if missing else 0.0
        self.last_compute = {"gpu_hours": elapsed_hours} if elapsed_hours > 0 else {}
        # ColQwen 按 GPU 卡时计入 IndexRecord.compute（billing=hour），不走 token 计价通道
        return vectors, TokenUsage()

    async def embed_query(self, text: str) -> tuple[Any, TokenUsage]:
        key = DiskCache.make_key({"kind": "colqwen_q", "model": self.model, "text": text})
        cached = self._cache.get("embedding", key)
        if cached is not None:
            return cached, TokenUsage()
        self._ensure_backend()
        if self._encode_query_fn is not None:
            vec = self._encode_query_fn(text)
        else:
            raw = self._backend.encode([text], batch_size=1)[0]
            vec = raw.tolist() if hasattr(raw, "tolist") else list(raw)
        self._cache.set("embedding", key, vec)
        return vec, TokenUsage()


class VLMPageEmbedder:
    """零本地 GPU 的视觉页索引器：VLM 页面转写（按图缓存）+ 文本/本地嵌入。"""

    def __init__(
        self,
        *,
        vlm_provider: str = "siliconflow",
        vlm_base_url: str = "https://api.siliconflow.cn/v1",
        vlm_model: str = "THUDM/GLM-4.5V",
        vlm_api_key_env: str = "SILICONFLOW_API_KEY",
        embed_mode: str = "api",
        embed_provider: str = "siliconflow",
        embed_base_url: str = "https://api.siliconflow.cn/v1",
        embed_model: str = "BAAI/bge-m3",
        embed_api_key_env: str = "SILICONFLOW_API_KEY",
        cache_dir: str | None = None,
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.vlm_provider = vlm_provider
        self.vlm_base_url = vlm_base_url.rstrip("/")
        self.vlm_model = vlm_model
        self.vlm_api_key_env = vlm_api_key_env
        self.embed_mode = embed_mode
        self.model = embed_model if embed_mode == "api" else "char_ngram"
        self.provider = embed_provider if embed_mode == "api" else "local"
        self.timeout = timeout
        self._cache = DiskCache(cache_dir)
        self._transport = transport
        if embed_mode == "local":
            from ragdoctor.embedders.local_embed import LocalNGramEmbedder

            self._text_embedder: Any = LocalNGramEmbedder()
        else:
            from ragdoctor.embedders.api_embed import ApiEmbedder

            self._text_embedder = ApiEmbedder(
                provider=embed_provider,
                base_url=embed_base_url,
                model=embed_model,
                api_key_env=embed_api_key_env,
                cache_dir=cache_dir,
                transport=transport,
            )

    async def _describe_image(
        self, image_path: str, client: httpx.AsyncClient, api_key: str
    ) -> tuple[str, TokenUsage]:
        img_sha = _image_sha256(image_path)
        cache_key = DiskCache.make_key(
            {
                "kind": "vlm_page_caption",
                "prompt_version": VLM_CAPTION_PROMPT_VERSION,
                "base_url": self.vlm_base_url,
                "model": self.vlm_model,
                "image_sha256": img_sha,
            }
        )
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
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": _CAPTION_PROMPT},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 1536,
        }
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

    async def embed_chunks(self, chunks: list[Chunk]) -> tuple[list[list[float]], TokenUsage]:
        captions: list[str] = []
        vlm_usage = TokenUsage(model=self.vlm_model, provider=self.vlm_provider)
        need_api = any(
            c.image_path and not c.meta.get("visual_caption") for c in chunks
        )
        api_key = ""
        if need_api:
            # 先看是不是全部都在本地缓存里，避免全缓存重跑还要强制校验 key
            uncached = False
            for c in chunks:
                if c.image_path and not c.meta.get("visual_caption"):
                    ck = DiskCache.make_key(
                        {
                            "kind": "vlm_page_caption",
                            "prompt_version": VLM_CAPTION_PROMPT_VERSION,
                            "base_url": self.vlm_base_url,
                            "model": self.vlm_model,
                            "image_sha256": _image_sha256(c.image_path),
                        }
                    )
                    if self._cache.get("llm", ck) is None:
                        uncached = True
                        break
            if uncached:
                api_key = require_api_key(self.vlm_api_key_env)

        async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
            for c in chunks:
                preset_caption = str(c.meta.get("visual_caption") or "").strip()
                if preset_caption:
                    captions.append(preset_caption)
                elif c.image_path:
                    cap, u = await self._describe_image(c.image_path, client, api_key)
                    c.meta["visual_caption"] = cap
                    captions.append(cap)
                    vlm_usage.prompt_tokens += u.prompt_tokens
                    vlm_usage.completion_tokens += u.completion_tokens
                    vlm_usage.cached_tokens += u.cached_tokens
                    vlm_usage.requests += u.requests
                    vlm_usage.attempts += u.attempts
                else:
                    captions.append(c.text or c.chunk_id)

        vectors, emb_usage = await self._text_embedder.embed_texts(captions)
        self.extra_usage = {"vlm_index": vlm_usage} if vlm_usage.total_tokens > 0 else {}
        return vectors, emb_usage

    async def embed_query(self, text: str) -> tuple[list[float], TokenUsage]:
        return await self._text_embedder.embed_query(text)
