"""faiss 稠密检索器（P1 baseline，SPEC §2/§4）。

余弦相似度 = 两侧 L2 归一化 + 内积（IndexFlatIP）。文档量级用内存平铺
索引足够（SPEC §1.3 明确不做向量数据库），精确检索无近似损失。
"""

from __future__ import annotations

import faiss
import numpy as np

from ragdoctor.core.schema import Chunk, RetrievedChunk


class DenseRetriever:
    def __init__(self, top_k: int = 10) -> None:
        if top_k < 1:
            raise ValueError(f"top_k 必须为正数，得到 {top_k}")
        self.top_k = top_k
        self._chunks: list[Chunk] = []
        self._index: faiss.IndexFlatIP | None = None

    def build(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """用 chunk 向量构建内存索引。chunks 与 vectors 必须逐一对齐。"""
        if len(chunks) != len(vectors):
            raise ValueError(f"chunks({len(chunks)}) 与 vectors({len(vectors)}) 数量不一致")
        if not chunks:
            raise ValueError("没有可索引的 chunk——请检查文档是否解析出了文本")
        try:
            matrix = np.asarray(vectors, dtype=np.float32)
        except ValueError as e:
            raise ValueError(f"向量维度不一致，无法构建索引: {e}") from e
        if matrix.ndim != 2:
            raise ValueError(f"期望二维向量矩阵，得到 shape={matrix.shape}")
        faiss.normalize_L2(matrix)  # 原地归一化，此后内积即余弦
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self._chunks = list(chunks)
        self._index = index

    def search(
        self,
        query_vector: list[float],
        top_k: int | None = None,
        *,
        query_text: str = "",
    ) -> list[RetrievedChunk]:
        """检索 top-k，返回按相似度降序、rank 从 1 起的命中列表。

        query_text 是三种检索器的统一接口参数（BM25/混合检索需要），dense 侧
        刻意忽略——向量检索用不上它，强行解析反而引入无谓的预处理差异。
        """
        if self._index is None:
            raise RuntimeError("索引尚未构建，请先调用 build()")
        k = self.top_k if top_k is None else top_k
        if k < 1:
            raise ValueError(f"top_k 必须为正数，得到 {k}")
        query = np.asarray([query_vector], dtype=np.float32)
        if query.ndim != 2 or query.shape[1] != self._index.d:
            raise ValueError(f"查询向量维度 {query.shape} 与索引维度 {self._index.d} 不匹配")
        faiss.normalize_L2(query)
        scores, ids = self._index.search(query, min(k, len(self._chunks)))
        hits: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:  # faiss 结果不足 k 个时用 -1 填充
                continue
            hits.append(
                RetrievedChunk(chunk=self._chunks[int(idx)], score=float(score), rank=len(hits) + 1)
            )
        return hits
