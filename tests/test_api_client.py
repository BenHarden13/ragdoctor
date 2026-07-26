"""core/api 的重试退避与 key 读取测试（全离线，睡眠打桩）。"""

import asyncio

import httpx
import pytest

from ragdoctor.core import api as api_mod
from ragdoctor.core.api import ApiError, post_json, require_api_key, usage_from_response

URL = "https://fake.test/v1/x"
HEADERS = {"Authorization": "Bearer sk-test"}


@pytest.fixture()
def sleeps(monkeypatch):
    """把 core.api 里的 asyncio.sleep 换成记录器，测试不真等待。"""
    recorded: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        recorded.append(seconds)

    monkeypatch.setattr(api_mod.asyncio, "sleep", fake_sleep)
    return recorded


def _post(transport: httpx.MockTransport, **kwargs):
    async def run():
        async with httpx.AsyncClient(transport=transport) as client:
            return await post_json(client, URL, headers=HEADERS, payload={"q": 1}, **kwargs)

    return asyncio.run(run())


class TestPostJson:
    def test_success_first_try(self, sleeps):
        transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True}))
        assert _post(transport) == {"ok": True}
        assert sleeps == []

    def test_retries_on_500_with_exponential_backoff(self, sleeps):
        attempts: list[int] = []

        def handler(req):
            attempts.append(1)
            if len(attempts) <= 2:
                return httpx.Response(500, text="boom")
            return httpx.Response(200, json={"ok": True})

        assert _post(httpx.MockTransport(handler)) == {"ok": True}
        assert len(attempts) == 3
        assert sleeps == [1.0, 2.0]  # backoff_base * 2^attempt

    def test_respects_retry_after_header(self, sleeps):
        attempts: list[int] = []

        def handler(req):
            attempts.append(1)
            if len(attempts) == 1:
                return httpx.Response(429, text="limit", headers={"Retry-After": "7"})
            return httpx.Response(200, json={"ok": True})

        assert _post(httpx.MockTransport(handler)) == {"ok": True}
        assert sleeps == [7.0]

    def test_non_retryable_400_fails_immediately(self, sleeps):
        attempts: list[int] = []

        def handler(req):
            attempts.append(1)
            return httpx.Response(400, text="bad request")

        with pytest.raises(ApiError, match="HTTP 400") as ei:
            _post(httpx.MockTransport(handler))
        assert len(attempts) == 1
        assert sleeps == []
        assert "1 次尝试" in str(ei.value)  # 立即失败时不能谎报重试了 5 次

    def test_network_error_retried_then_raises_with_url(self, sleeps):
        def handler(req):
            raise httpx.ConnectError("模拟断网")

        with pytest.raises(ApiError, match="fake.test") as ei:
            _post(httpx.MockTransport(handler), max_retries=2)
        assert "网络错误" in str(ei.value)
        assert len(sleeps) == 2

    def test_common_4xx_carry_chinese_hint(self, sleeps):
        """余额不足/key 失效是最高频的用户侧错误，原始英文 JSON 不够直白。"""
        transport = httpx.MockTransport(
            lambda req: httpx.Response(402, text='{"message":"balance is insufficient"}')
        )
        with pytest.raises(ApiError, match="余额不足"):
            _post(transport)
        assert sleeps == []  # 402 不可重试

    def test_bad_base_url_fails_fast_as_config_error(self, sleeps):
        """base_url 漏写 https:// 时 httpx 抛 UnsupportedProtocol（HTTPError 子类）：
        重试多少次都一样，必须立刻报成配置问题而不是白等 15 秒说「网络错误」。"""

        async def run():
            async with httpx.AsyncClient() as client:
                return await post_json(
                    client, "api.siliconflow.cn/v1/embeddings", headers=HEADERS, payload={}
                )

        with pytest.raises(ApiError, match="base_url 配置不合法"):
            asyncio.run(run())
        assert sleeps == []

    def test_invalid_url_becomes_api_error(self, sleeps):
        """InvalidURL 不是 HTTPError 子类，若不单独捕获会裸抛穿过 CLI。"""

        async def run():
            async with httpx.AsyncClient() as client:
                return await post_json(
                    client, "https://host:443abc/v1/x", headers=HEADERS, payload={}
                )

        with pytest.raises(ApiError, match="base_url 配置不合法"):
            asyncio.run(run())
        assert sleeps == []

    def test_non_json_200_retried(self, sleeps):
        attempts: list[int] = []

        def handler(req):
            attempts.append(1)
            if len(attempts) == 1:
                return httpx.Response(200, text="<html>网关页</html>")
            return httpx.Response(200, json={"ok": True})

        assert _post(httpx.MockTransport(handler)) == {"ok": True}
        assert len(attempts) == 2


class TestRequireApiKey:
    def test_missing_raises_with_guidance(self, monkeypatch):
        monkeypatch.delenv("RAGD_NO_SUCH_KEY", raising=False)
        with pytest.raises(ApiError, match="RAGD_NO_SUCH_KEY"):
            require_api_key("RAGD_NO_SUCH_KEY")

    def test_empty_or_blank_treated_as_missing(self, monkeypatch):
        monkeypatch.setenv("RAGD_BLANK_KEY", "   ")
        with pytest.raises(ApiError, match=".env"):
            require_api_key("RAGD_BLANK_KEY")

    def test_value_stripped(self, monkeypatch):
        monkeypatch.setenv("RAGD_OK_KEY", " sk-abc \n")
        assert require_api_key("RAGD_OK_KEY") == "sk-abc"


class TestUsageFromResponse:
    def test_normal_and_missing_fields(self):
        u = usage_from_response("m", {"usage": {"prompt_tokens": 3, "completion_tokens": 5}})
        assert (u.model, u.prompt_tokens, u.completion_tokens, u.total_tokens) == ("m", 3, 5, 8)
        empty = usage_from_response("m", {})
        assert empty.total_tokens == 0
