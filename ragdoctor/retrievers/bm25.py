r"""BM25 稀疏检索器（P2 的字面匹配半边，SPEC §2 / M2-genqa 设计文档 §4.5）。

bm25s 的默认分词在中文上是**结构性失效**的：`token_pattern=r"(?u)\b\w\w+\b"`
在中文里没有词边界可用——整段连续 CJK 字符是一个 `\w` 串，一整句变成一个
token，查询与文档的 token 交集恒为空集 → BM25 恒 0 分。这不是配置问题，
所以分词器必须自带，不能用默认值。

自带分词 = jieba 词级 + CJK 字符二元组的**并集**：

- bigram 是 IR 领域对 CJK 的标准基线（Anserini/Lucene 的 CJKBigramFilter）：
  不依赖词典、对混合脚本稳健，补 jieba 分词错误导致的漏召；
- jieba 的独特价值是把「12.4%」「28.76」这类数字+符号串完整保留成单 token
  （jieba 的 re_han 模式包含 `.` `%`）——对财报数字检索是刚需，纯 bigram
  会把 12.4% 切碎丢掉百分号。

BM25 参数用 Anserini 默认 k1=0.9, b=0.4。停用词 v1 关闭：中文停用词表常含
「多少」「如何」这类疑问词，停掉会伤问句的检索信号（先关后消融）。
"""

from __future__ import annotations

import unicodedata
from typing import Callable

from ragdoctor.core.schema import Chunk, RetrievedChunk

# 进缓存 key / meta 的分词器版本：索引与查询的分词器一旦不一致（比如查询侧忘了
# NFKC），召回会静默变差且没有任何报错，版本号是唯一可靠的防线
BM25_TOKENIZER_VERSION = "zh-jieba+cjk2gram-v1"

_CJK_RANGES = (
    (0x4E00, 0x9FFF),    # CJK 统一表意
    (0x3400, 0x4DBF),    # 扩展 A
    (0xF900, 0xFAFF),    # 兼容表意
)


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return any(low <= code <= high for low, high in _CJK_RANGES)


def cjk_bigrams(text: str) -> list[str]:
    """连续 CJK 字符段的字符二元组（Lucene CJKBigramFilter 的口径）。"""
    grams: list[str] = []
    run = ""
    for ch in text:
        if _is_cjk(ch):
            run += ch
        else:
            grams.extend(run[i : i + 2] for i in range(len(run) - 1))
            run = ""
    grams.extend(run[i : i + 2] for i in range(len(run) - 1))
    return grams


def zh_splitter(text: str) -> list[str]:
    """jieba 词 + CJK bigram 的并集。NFKC + 小写必须做：BM25 是字面匹配。

    jieba 延迟导入：首次加载要建前缀词典（约 0.4 秒并写 jieba.cache），
    放在函数内让 `ragdoctor version` 这类轻路径不为它买单，也让单测可以
    用注入的 splitter stub 绕开（设计文档 §4.5 陷阱 3）。
    """
    normalized = unicodedata.normalize("NFKC", text).lower()
    import jieba

    tokens = [w for w in jieba.cut(normalized) if w.strip()]
    return tokens + cjk_bigrams(normalized)


class BM25Retriever:
    """检索接口与 DenseRetriever 对齐：build(chunks, vectors) 忽略向量。"""

    def __init__(
        self,
        top_k: int = 10,
        *,
        k1: float = 0.9,
        b: float = 0.4,
        splitter: Callable[[str], list[str]] | None = None,
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k 必须为正数，得到 {top_k}")
        self.top_k = top_k
        self.k1 = k1
        self.b = b
        self._split = splitter or zh_splitter
        self._chunks: list[Chunk] = []
        self._retriever = None

    @property
    def tokenizer_version(self) -> str:
        return BM25_TOKENIZER_VERSION if self._split is zh_splitter else "custom"

    def build(self, chunks: list[Chunk], vectors: list[list[float]] | None = None) -> None:
        """建 BM25 索引。volumes 参数只为与 DenseRetriever 接口对齐，忽略之。"""
        if not chunks:
            raise ValueError("没有可索引的 chunk——请检查文档是否解析出了文本")
        import bm25s

        self._chunks = list(chunks)
        corpus = [self._split(c.text) for c in chunks]
        retriever = bm25s.BM25(method="lucene", k1=self.k1, b=self.b)
        retriever.index(corpus, show_progress=False)
        self._retriever = retriever

    def search(
        self, query_vector: list[float] | None = None, top_k: int | None = None, *, query_text: str = ""
    ) -> list[RetrievedChunk]:
        """BM25 检索。query_vector 参数只为接口对齐（混合检索统一传两样）。"""
        if self._retriever is None:
            raise RuntimeError("索引尚未构建，请先调用 build()")
        if not query_text.strip():
            raise ValueError("BM25 检索需要查询文本（query_text 为空）")
        k = self.top_k if top_k is None else top_k
        if k < 1:
            raise ValueError(f"top_k 必须为正数，得到 {k}")
        results, scores = self._retriever.retrieve(
            [self._split(query_text)], k=min(k, len(self._chunks)), show_progress=False
        )
        hits: list[RetrievedChunk] = []
        for idx, score in zip(results[0], scores[0]):
            hits.append(
                RetrievedChunk(
                    chunk=self._chunks[int(idx)], score=float(score), rank=len(hits) + 1
                )
            )
        return hits
