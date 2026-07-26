"""retrievers/dense 测试（faiss 本地内存索引，无网络）。"""

import pytest

from ragdoctor.core.schema import Chunk
from ragdoctor.retrievers.dense import DenseRetriever


def _chunk(i: int) -> Chunk:
    return Chunk(chunk_id=f"d.pdf::c{i:04d}", doc_id="d.pdf", text=f"块{i}", pages=[i + 1])


def _built(vectors: list[list[float]], top_k: int = 10) -> DenseRetriever:
    r = DenseRetriever(top_k=top_k)
    r.build([_chunk(i) for i in range(len(vectors))], vectors)
    return r


class TestSearch:
    def test_cosine_ranking_and_1based_rank(self):
        # 三个方向不同的向量；查询与 v0 同向
        r = _built([[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]], top_k=3)
        hits = r.search([1.0, 0.0])
        assert [h.chunk.chunk_id for h in hits] == ["d.pdf::c0000", "d.pdf::c0001", "d.pdf::c0002"]
        assert [h.rank for h in hits] == [1, 2, 3]
        assert hits[0].score == pytest.approx(1.0)
        assert hits[0].score > hits[1].score > hits[2].score

    def test_cosine_is_scale_invariant(self):
        """长向量不能凭模长赢——余弦只看方向。"""
        r = _built([[100.0, 0.0], [0.0, 0.1]], top_k=2)
        hits = r.search([0.0, 5.0])
        assert hits[0].chunk.chunk_id == "d.pdf::c0001"
        assert hits[0].score == pytest.approx(1.0)

    def test_top_k_larger_than_corpus(self):
        r = _built([[1.0, 0.0], [0.0, 1.0]], top_k=10)
        assert len(r.search([1.0, 1.0])) == 2

    def test_search_top_k_override(self):
        r = _built([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], top_k=10)
        assert len(r.search([1.0, 0.0], top_k=1)) == 1


class TestGuards:
    def test_search_before_build(self):
        with pytest.raises(RuntimeError, match="build"):
            DenseRetriever().search([1.0])

    def test_count_mismatch(self):
        with pytest.raises(ValueError, match="数量不一致"):
            DenseRetriever().build([_chunk(0)], [])

    def test_empty_corpus(self):
        with pytest.raises(ValueError, match="chunk"):
            DenseRetriever().build([], [])

    def test_ragged_vectors(self):
        with pytest.raises(ValueError, match="维度"):
            DenseRetriever().build([_chunk(0), _chunk(1)], [[1.0, 2.0], [1.0]])

    def test_query_dim_mismatch(self):
        r = _built([[1.0, 0.0]])
        with pytest.raises(ValueError, match="维度"):
            r.search([1.0, 0.0, 0.0])

    def test_invalid_top_k(self):
        with pytest.raises(ValueError, match="top_k"):
            DenseRetriever(top_k=0)
        r = _built([[1.0, 0.0]])
        with pytest.raises(ValueError, match="top_k"):
            r.search([1.0, 0.0], top_k=0)
