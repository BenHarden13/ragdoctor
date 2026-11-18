"""后期交互多向量检索器 MaxSim（P3 ColQwen2 / ColQwen2.5，SPEC §2/§4）。

ColBERT / ColPali / ColQwen 将每页图像编码为若干 patch 向量 ``D = {d_1..d_m}``、查询编码为
token 向量 ``Q = {q_1..q_n}``，相关性定义为后期交互（Late Interaction）MaxSim：

    score(Q, D) = Σ_{i=1..n} max_{j=1..m} <q_i, d_j>   （向量预先 L2 归一化）

本检索器同时兼容：
- 三维多向量 ``list[list[list[float]]]``（ColQwen 标准形态，每页 patch 数可不等长）；
- 二维单向量 ``list[list[float]]``（自动视作 ``m=1`` 的特例，方便云端多模态单向量无缝共用）。

检索返回的 ``RetrievedChunk.rank`` 严格按 1..k 连续编号（R4 权威顺序契约）。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ragdoctor.core.schema import Chunk, RetrievedChunk


def _as_2d_normed(item: Any) -> np.ndarray:
    arr = np.asarray(item, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"期望非空一维或二维向量，得到 shape={arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def maxsim_score(query_mat: np.ndarray, doc_mat: np.ndarray) -> float:
    """计算单对 (Q, D) 的归一化 MaxSim 分数（除以查询 token 数使尺度落在 [-1, 1]）。"""
    sim = query_mat @ doc_mat.T  # (n_q, n_d)
    return float(sim.max(axis=1).mean())


class MaxSimRetriever:
    """面向 ColQwen 多向量页面表示的内存精确检索器（预打包连续 3D 张量，单次 BLAS 批量检索）。"""

    def __init__(self, top_k: int = 5) -> None:
        if top_k < 1:
            raise ValueError(f"top_k 必须为正数，得到 {top_k}")
        self.top_k = top_k
        self._chunks: list[Chunk] = []
        self._doc_mats: list[np.ndarray] = []
        self._doc_flat: np.ndarray | None = None
        self._valid_mask: np.ndarray | None = None
        self._n_docs: int = 0
        self._max_patches: int = 0
        self._dim: int = 0

    def build(self, chunks: list[Chunk], vectors: Sequence[Any]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"chunks({len(chunks)}) 与 vectors({len(vectors)}) 数量不一致")
        if not chunks:
            raise ValueError("没有可索引的页面单元")
        mats = [_as_2d_normed(v) for v in vectors]
        dims = {m.shape[1] for m in mats}
        if len(dims) != 1:
            raise ValueError(f"多向量末维不一致: {sorted(dims)}")
        self._dim = next(iter(dims))
        self._chunks = list(chunks)
        self._doc_mats = mats
        self._n_docs = len(mats)
        lengths = [m.shape[0] for m in mats]
        self._max_patches = max(lengths)
        tensor = np.zeros((self._n_docs, self._max_patches, self._dim), dtype=np.float32)
        equal_len = len(set(lengths)) == 1
        mask = None if equal_len else np.zeros((self._n_docs, self._max_patches), dtype=bool)
        for i, m in enumerate(mats):
            cnt = m.shape[0]
            tensor[i, :cnt, :] = m
            if mask is not None:
                mask[i, :cnt] = True
        self._doc_flat = np.ascontiguousarray(tensor.reshape(self._n_docs * self._max_patches, self._dim))
        self._valid_mask = mask

    def search(
        self,
        query_vector: Any,
        top_k: int | None = None,
        *,
        query_text: str = "",
    ) -> list[RetrievedChunk]:
        if self._doc_flat is None or not self._doc_mats:
            raise RuntimeError("索引尚未构建，请先调用 build()")
        k = self.top_k if top_k is None else top_k
        if k < 1:
            raise ValueError(f"top_k 必须为正数，得到 {k}")
        q_mat = np.ascontiguousarray(_as_2d_normed(query_vector))
        if q_mat.shape[1] != self._dim:
            raise ValueError(f"查询向量维度 {q_mat.shape[1]} 与索引维度 {self._dim} 不匹配")

        # 单次 SGEMM 计算全部页面所有 patch 与全部查询 token 的内积: (N*M, D) @ (D, Q) -> (N, M, Q)
        sims = (self._doc_flat @ q_mat.T).reshape(self._n_docs, self._max_patches, q_mat.shape[0])
        if self._valid_mask is not None:
            sims = np.where(self._valid_mask[:, :, None], sims, -np.inf)
        scores_arr = sims.max(axis=1).mean(axis=1)

        order = np.argsort(-scores_arr, kind="mergesort")[: min(k, self._n_docs)]
        return [
            RetrievedChunk(chunk=self._chunks[int(idx)], score=float(scores_arr[int(idx)]), rank=rank)
            for rank, idx in enumerate(order, start=1)
        ]
