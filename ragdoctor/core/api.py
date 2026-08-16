"""API 组件共享基础设施：key 读取、带退避重试的 POST、usage 解析。

SPEC §4：并发由各组件用 asyncio + 信号量自行控制，这里只负责「单次请求
的可靠性」——429/5xx/网络错误指数退避重试，尊重 Retry-After，重试耗尽
抛 ApiError（关键路径必须有明确出口，不让原始异常直接炸穿评测循环）。
"""

from __future__ import annotations

import asyncio
import os
import warnings
from pathlib import Path
from typing import Any

import httpx

from ragdoctor.core.schema import TokenUsage

# 429 限流与 5xx 服务端错误值得重试；其余 4xx 是请求本身的问题，重试无意义
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_MAX_DELAY_SECONDS = 60.0

# 高频用户侧错误的中文解释——原始英文 JSON 让人一时反应不过来病因
_STATUS_HINTS = {
    401: "API key 无效或已失效",
    402: "账户余额不足，请充值后重试",
    403: "无权访问该模型（可能需要实名认证或开通权限）",
    404: "接口或模型名不存在，请检查配置里的 base_url 与 model",
}


class ApiError(RuntimeError):
    """API 调用失败（含重试耗尽），message 已带上下文可直接展示给用户。"""


def require_api_key(env_name: str) -> str:
    """读取 API key 环境变量；未设置或为空串都按缺失处理，给出配置指引。"""
    value = os.environ.get(env_name, "").strip()
    if not value:
        # 指出 .env 的实际查找位置（当前工作目录，见 core.env）——不然从别的
        # 目录运行时用户会对着项目根的 .env 百思不得其解
        raise ApiError(
            f"环境变量 {env_name} 未设置或为空。请在 shell 中导出，"
            f"或在 {Path('.env').resolve()} 中写入 {env_name}=<你的key>。"
        )
    return value


async def post_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_retries: int = 4,
    backoff_base: float = 1.0,
) -> dict[str, Any]:
    """POST JSON 并返回解析后的响应体，失败自动重试。

    退避策略：优先用响应的 Retry-After（秒数形式），否则 backoff_base * 2^attempt，
    单次等待封顶 60s。重试全部耗尽后抛 ApiError，message 含 URL 与最后一次错误。
    """
    last_error = "未知错误"
    attempts = 0
    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        retry_after: float | None = None
        try:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError as e:
                    # 200 但响应体不是 JSON：多为网关截断，按可重试处理
                    last_error = f"响应不是合法 JSON: {e}"
            else:
                hint = _STATUS_HINTS.get(resp.status_code)
                last_error = (
                    f"HTTP {resp.status_code}"
                    f"{'（' + hint + '）' if hint else ''}: {resp.text[:300]}"
                )
                if resp.status_code not in _RETRYABLE_STATUS:
                    break
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
        except (httpx.UnsupportedProtocol, httpx.InvalidURL) as e:
            # URL 本身不合法（如 base_url 漏写 https://）：重试多少次都一样，
            # 直接报成配置问题。InvalidURL 不是 HTTPError 子类，必须单独接。
            raise ApiError(f"base_url 配置不合法（{url}）: {e}") from e
        except httpx.HTTPError as e:
            last_error = f"网络错误 {type(e).__name__}: {e}"
        if attempt < max_retries:
            delay = retry_after if retry_after is not None else backoff_base * (2**attempt)
            await asyncio.sleep(min(delay, _MAX_DELAY_SECONDS))
    raise ApiError(f"POST {url} 在 {attempts} 次尝试后失败：{last_error}")


def _parse_retry_after(value: str | None) -> float | None:
    """解析 Retry-After 头的秒数形式；HTTP-date 形式少见，忽略之走默认退避。"""
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def cached_usage(archived: object, *, model: str, provider: str = "") -> TokenUsage:
    """把归档在缓存值里的 usage 还原成「冷启动 token 数 + requests=0」。

    所有带 LLM 缓存的组件（生成器、judge、genqa）共用这一份：三处各写一遍时，
    任何一处忘了置 requests=0，那一层的成本就会被算成真花了钱。

    旧缓存（M1 写入的）没有 provider/requests 字段，pydantic 用默认值填上，
    requests 默认 0 正好符合「本地缓存命中」的语义——无需迁移历史缓存。
    """
    base = TokenUsage(model=model, provider=provider)
    if isinstance(archived, dict):
        try:
            base = TokenUsage.model_validate(archived)
        except Exception:
            return base  # 归档结构异常：宁可少记 token，也不让评测中断
    return base.model_copy(update={"requests": 0, "attempts": 0})


def usage_from_response(
    model: str, data: dict[str, Any], *, provider: str = "", attempts: int = 1
) -> TokenUsage:
    """从 OpenAI 兼容响应的 usage 字段构造 TokenUsage；字段缺失按 0 计。

    provider 端前缀缓存命中的 token 各家字段名不同，三种都认：DeepSeek 官方用
    prompt_cache_hit_tokens，OpenAI 兼容/百炼/SiliconFlow 用
    prompt_tokens_details.cached_tokens。这部分 token 打折但仍要付钱，不能与本项目
    自己的磁盘缓存（一分不付）混为一谈。
    """
    usage = data.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    cached = int(usage.get("prompt_cache_hit_tokens") or details.get("cached_tokens") or 0)
    if cached > prompt:
        # 某家把语义写反时夹紧，否则 billable = prompt - cached 会算出负数成本
        warnings.warn(f"cached_tokens({cached}) > prompt_tokens({prompt})，已夹紧", stacklevel=2)
        cached = prompt
    return TokenUsage(
        model=model,
        provider=provider,
        prompt_tokens=prompt,
        completion_tokens=int(usage.get("completion_tokens") or 0),
        cached_tokens=cached,
        cache_write_tokens=int(details.get("cache_creation_input_tokens") or 0),
        requests=1,
        attempts=max(1, attempts),
    )
