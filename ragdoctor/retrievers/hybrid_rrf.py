"""混合检索：dense + BM25 的 RRF 融合（P2 strong，SPEC §2/§4）。

为什么是 RRF 而不是加权分数融合：两侧分数**天生不可比**——余弦相似度在
[-1,1]，BM25 是无界正数；而且 BM25 侧的分词器含 bigram 并集，IDF 分布被
bigram 拉低（bigram 数量远多于词）。RRF 只用**排名**不用分数，恰好绕开全部
尺度问题：

    score(d) = Σ_side 1 / (rrf_k + rank_side(d))，rrf_k = 60（Cornacchia 2009）

融合后 rank 重排为 1..N——rank 是全项目唯一权威顺序（R4），RRF 分数只用于
定序，不进任何展示（它与相似度不同量纲，印出来只会误导）。
"""

from __future__ import annotations

from ragdoctor.core.schema import Chunk, RetrievedChunk
from ragdoctor.retrievers.bm25 import BM25Retriever
from ragdoctor.retrievers.dense import DenseRetriever

DEFAULT_RRF_K = 60
# 每侧取回的候选深度 = top_k × multiplier：融合需要候选池有余量，两侧 top_k
# 完全不重叠时融合结果才有意义。3 倍是常用起点，文档量级下代价可忽略。
DEFAULT_FETCH_MULTIPLIER = 3


class HybridRRFRetriever:
    """dense + BM25 各自检索 → RRF 融合 → 重排 rank。

    build/search 的签名与 DenseRetriever 对齐（vectors 建 dense 索引，chunk
    文本建 BM25 索引；search 同时要向量与文本）——管线层用一个统一接口调三种
    检索器，不为混合检索单开一条代码路径。
    """

    def __init__(
        self,
        top_k: int = 10,
        *,
        rrf_k: int = DEFAULT_RRF_K,
        fetch_multiplier: int = DEFAULT_FETCH_MULTIPLIER,
        dense: DenseRetriever | None = None,
        sparse: BM25Retriever | None = None,
        splitter=None,
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k 必须为正数，得到 {top_k}")
        if rrf_k < 1:
            raise ValueError(f"rrf_k 必须为正数，得到 {rrf_k}")
        if fetch_multiplier < 1:
            raise ValueError(f"fetch_multiplier 必须为正数，得到 {fetch_multiplier}")
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.fetch_multiplier = fetch_multiplier
        pool = max(top_k * fetch_multiplier, top_k + 1)
        self.dense = dense or DenseRetriever(top_k=pool)
        self.sparse = sparse or (
            BM25Retriever(top_k=pool, splitter=splitter) if splitter else BM25Retriever(top_k=pool)
        )

    def build(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """两侧共用同一份 chunk 列表——顺序不一致会让融合的 chunk 对不上号。"""
        self.dense.build(chunks, vectors)
        self.sparse.build(chunks, vectors)

    def search(
        self, query_vector: list[float], top_k: int | None = None, *, query_text: str = ""
    ) -> list[RetrievedChunk]:
        if not query_text.strip():
            raise ValueError("混合检索需要查询文本（BM25 半边没有输入）")
        k = self.top_k if top_k is None else top_k
        if k < 1:
            raise ValueError(f"top_k 必须为正数，得到 {k}")
        # 显式传 pool 深度：两侧构造时的 top_k 是池深，检索时也要取满池
        dense_hits = self.dense.search(query_vector, top_k=self.dense.top_k)
        sparse_hits = self.sparse.search(top_k=self.sparse.top_k, query_text=query_text)
        return rrf_fuse(
            (dense_hits, sparse_hits), top_k=k, rrf_k=self.rrf_k
        )


def rrf_fuse(
    rankings: tuple[list[RetrievedChunk], ...],
    *,
    top_k: int,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[RetrievedChunk]:
    """多路排名的 RRF 融合（纯函数，可直接单测）。

    平票按 (首个出现的排名, chunk_id) 定序——确定性是可复现性的硬要求，
    dict 迭代顺序或排序稳定性都不许影响输出。
    """
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    first_rank: dict[str, tuple[int, int]] = {}
    for side, hits in enumerate(rankings):
        for hit in hits:
            cid = hit.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + hit.rank)
            chunks.setdefault(cid, hit.chunk)
            first_rank.setdefault(cid, (side, hit.rank))
    ordered = sorted(
        scores,
        key=lambda cid: (-scores[cid], first_rank[cid], cid),
    )[:top_k]
    return [
        RetrievedChunk(chunk=chunks[cid], score=scores[cid], rank=rank)
        for rank, cid in enumerate(ordered, start=1)
    ]
