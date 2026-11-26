"""自适应多模态路由生成器（P4 smart 处方管线）。

在问答生成阶段按「检索命中的 Top 上下文是否包含页面图像块」动态路由：
- 若 ``contexts[:max_images]`` **不含** ``image_path``（纯文本条款、多栏结构化财务报表等）：
  直接委托轻量高速的 ``DeepSeekGenerator(model=text_model)`` 作答，单问成本与延迟对齐 P2 ``strong``；
- 若 ``contexts[:max_images]`` **包含** ``image_path``（命中无文本层盖章扫描件或含光栅公式框页面）：
  自动升级委托 ``VLMGenerator(model=vision_model)`` 同时读取页面 PNG 与文本上下文作答；
- 返回的 ``TokenUsage.model`` 忠实记录本次实际调用的模型（``text_model`` 或 ``vision_model``），
  使 ``eval.cost.record_cost`` 对每一道题按真实触发的模型单价精确计费。
"""

from __future__ import annotations

import httpx

from ragdoctor.core.schema import Chunk, TokenUsage
from ragdoctor.generators.deepseek import DeepSeekGenerator
from ragdoctor.generators.vlm import VLMGenerator

SMART_ROUTER_PROMPT_VERSION = "smart-router-v1"


class SmartRouterGenerator:
    """按检索命中块模态在文本 LLM 与视觉 VLM 之间自动切换的路由生成器。"""

    prompt_version = SMART_ROUTER_PROMPT_VERSION

    def __init__(
        self,
        provider: str = "siliconflow",
        base_url: str = "https://api.siliconflow.cn/v1",
        text_model: str = "deepseek-ai/DeepSeek-V4-Flash",
        vision_model: str = "Qwen/Qwen3-VL-32B-Instruct",
        api_key_env: str = "SILICONFLOW_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        max_images: int = 4,
        cache_dir: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        *,
        timeout: float = 180.0,
        vision_provider: str | None = None,
        vision_base_url: str | None = None,
        vision_api_key_env: str | None = None,
    ) -> None:
        if max_tokens < 1:
            raise ValueError(f"max_tokens 必须为正数，得到 {max_tokens}")
        if max_images < 1:
            raise ValueError(f"max_images 必须为正数，得到 {max_images}")

        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.text_model = text_model
        self.vision_model = vision_model
        self.model = f"{text_model}|{vision_model}"
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_images = max_images
        self.timeout = timeout
        self.last_route: str | None = None
        self.route_counts: dict[str, int] = {"text": 0, "vision": 0}

        self._text_generator = DeepSeekGenerator(
            base_url=self.base_url,
            model=self.text_model,
            api_key_env=self.api_key_env,
            provider=self.provider,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            cache_dir=cache_dir,
            timeout=timeout,
            transport=transport,
        )
        self._vision_generator = VLMGenerator(
            base_url=(vision_base_url or self.base_url).rstrip("/"),
            model=self.vision_model,
            api_key_env=vision_api_key_env or self.api_key_env,
            provider=vision_provider or self.provider,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            max_images=self.max_images,
            cache_dir=cache_dir,
            timeout=timeout,
            transport=transport,
        )

    def should_use_vision(self, contexts: list[Chunk]) -> bool:
        """检查前 max_images 个候选块中是否包含有效页面图像路径。"""
        return any(bool(c.image_path) for c in contexts[: self.max_images])

    async def generate(self, question: str, contexts: list[Chunk]) -> tuple[str, TokenUsage]:
        if not question.strip():
            raise ValueError("问题为空")
        if not contexts:
            raise ValueError("检索上下文为空——不应在无上下文时调用生成器")

        if self.should_use_vision(contexts):
            self.last_route = "vision"
            self.route_counts["vision"] += 1
            return await self._vision_generator.generate(question, contexts)

        self.last_route = "text"
        self.route_counts["text"] += 1
        return await self._text_generator.generate(question, contexts)

    async def aclose(self) -> None:
        await self._text_generator.aclose()
        await self._vision_generator.aclose()
