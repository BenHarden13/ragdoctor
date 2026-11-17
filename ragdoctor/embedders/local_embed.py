"""本地零 API Key 字符/词级特征哈希向量化器（离线可用 / 冒烟基线）。

存在的理由：
1. 用户只有生成侧 API Key（如 DeepSeek 官方、OpenCode Go 订阅网关——均无 ``/embeddings`` 端点）
   或处于零 Key 离线体验环境时，稠密检索与混合检索仍能直接工作；
2. 零 PyTorch、零模型下载：纯 ``numpy`` + ``jieba`` + CJK 2/3-gram 有符号特征哈希（Weinberger 2009）
   + 次线性词频 ``1 + log(tf)`` + L2 归一化，100 个中文块的嵌入耗时 < 30ms；
3. 与 ``ApiEmbedder`` 完全同签名，价格表里登记为 ``local:char_ngram``（``free: true``，
   影子成本对照 ``siliconflow:Pro/BAAI/bge-m3``）。
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter

import numpy as np

from ragdoctor.core.schema import Chunk, TokenUsage
from ragdoctor.retrievers.bm25 import cjk_bigrams

_ALNUM_RE = re.compile(r"[a-z0-9]+(?:[.\-_][a-z0-9]+)*%?")


def _cjk_trigrams(text: str) -> list[str]:
    grams: list[str] = []
    run: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
            run.append(ch)
        else:
            if len(run) >= 3:
                s = "".join(run)
                grams.extend(s[i : i + 3] for i in range(len(s) - 2))
            run.clear()
    if len(run) >= 3:
        s = "".join(run)
        grams.extend(s[i : i + 3] for i in range(len(s) - 2))
    return grams


def _extract_features(text: str) -> Counter[str]:
    norm = unicodedata.normalize("NFKC", text).lower()
    import jieba

    words = [w.strip() for w in jieba.cut(norm) if w.strip()]
    bigrams = cjk_bigrams(norm)
    trigrams = _cjk_trigrams(norm)
    alnums = _ALNUM_RE.findall(norm)
    counts: Counter[str] = Counter()
    for token in words:
        counts[f"w:{token}"] += 2
    for bg in bigrams:
        counts[f"b:{bg}"] += 1
    for tg in trigrams:
        counts[f"t:{tg}"] += 1
    for num in alnums:
        counts[f"n:{num}"] += 3  # 编号/金额/百分比在中文财报与政策题中区分度极高
    return counts


def _hash_project(features: Counter[str], dim: int) -> list[float]:
    vec = np.zeros(dim, dtype=np.float32)
    if not features:
        vec[0] = 1.0
        return vec.tolist()
    for feat, count in features.items():
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
        weight = 1.0 + math.log(count)
        vec[idx] += sign * float(weight)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    else:
        vec[0] = 1.0
    return vec.tolist()


class LocalNGramEmbedder:
    """纯本地 CPU 特征哈希嵌入器，与 ApiEmbedder 接口一致。"""

    def __init__(
        self,
        *,
        dim: int = 512,
        provider: str = "local",
        model: str = "char_ngram",
    ) -> None:
        if dim < 8:
            raise ValueError(f"dim 必须 >= 8，得到 {dim}")
        self.dim = dim
        self.provider = provider
        self.model = model

    async def embed_texts(self, texts: list[str]) -> tuple[list[list[float]], TokenUsage]:
        for i, text in enumerate(texts):
            if not text.strip():
                raise ValueError(f"第 {i} 条待嵌入文本为空——上游 chunker 不应产出空块")
        vectors = [_hash_project(_extract_features(t), self.dim) for t in texts]
        est_tokens = sum(max(1, len(t)) for t in texts)
        return vectors, TokenUsage(
            model=self.model,
            provider=self.provider,
            prompt_tokens=est_tokens,
            requests=0,
        )

    async def embed_chunks(self, chunks: list[Chunk]) -> tuple[list[list[float]], TokenUsage]:
        texts = [
            c.text
            if c.text.strip()
            else str(c.meta.get("visual_caption") or c.meta.get("text_proxy") or c.chunk_id)
            for c in chunks
        ]
        return await self.embed_texts(texts)

    async def embed_query(self, text: str) -> tuple[list[float], TokenUsage]:
        vectors, usage = await self.embed_texts([text])
        return vectors[0], usage
