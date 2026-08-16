"""asyncio 并发的小工具。

`gather_limited` 是「信号量限流 + 保序 gather」的唯一实现：embedder、runner、
judge 各自需要限流并发，三处各写一遍必然有人忘记保序或漏掉信号量。参数用
**无参工厂**而不是协程对象——gather 会立刻创建全部协程，创建即进入事件循环
注册，一个都没跑就先占住内存，且失败时会产生一堆「coroutine was never awaited」
警告；工厂把创建推迟到拿到信号量之后。
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


async def gather_limited(
    factories: Callable[[], Awaitable[T]], *more: Callable[[], Awaitable[T]], limit: int = 8
) -> list[T]:
    """并发执行一批无参协程工厂，信号量限流，保持输入顺序返回结果。

    用法：``await gather_limited([lambda: work(x) for x in items], limit=8)``。
    单项失败**不隔离**——需要失败隔离的调用方在自己的工厂里 try/except
    （这是刻意的设计：隔离策略因场景而异，隔离错对象比不隔离更糟）。
    """
    callables = [factories, *more] if more else list(factories)
    if limit < 1:
        raise ValueError(f"limit 必须为正数，得到 {limit}")
    semaphore = asyncio.Semaphore(limit)

    async def run(factory: Callable[[], Awaitable[T]]) -> T:
        async with semaphore:
            return await factory()

    return await asyncio.gather(*(run(f) for f in callables))
