"""共享测试工具：确定性的假 embeddings API。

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
