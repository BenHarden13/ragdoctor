"""eval/retrieval_metrics 测试。

黄金数值全部来自 docs/M2-eval-design.md §4.2（已用 pytrec_eval-terrier 0.5.10 实测），
改动任何一个指标实现都会在这里响亮失败。
"""

import math

import pytest

from ragdoctor.core.schema import (
    Chunk,
    Evidence,
    Query,
    RetrievalResult,
    RetrievedChunk,
)
from ragdoctor.eval.retrieval_metrics import (
    ceiling_at_k,
    corpus_pages_of,
    first_relevant_rank,
    hit_at_k,
    ndcg_at_k,
    normalize_doc_id,
    page_recall_at_k,
    page_run_of,
    precision_at_k,
    reciprocal_rank,
    score_query,
    validate_gold,
)


def run(*pages: tuple[str, int]) -> list[Evidence]:
    """构造一条页 run（有序去重的 Evidence 列表）。"""
    return [Evidence(doc=doc, page=page) for doc, page in pages]


def gold_of(*pages: tuple[str, int]) -> frozenset[tuple[str, int]]:
    return frozenset((normalize_doc_id(doc), page) for doc, page in pages)


def linear_run(doc: str, n: int) -> list[Evidence]:
    """doc 的第 1..n 页依次排列。"""
    return run(*[(doc, i) for i in range(1, n + 1)])


class TestHitAtK:
    def test_hit_and_miss(self):
        page_run = linear_run("a.pdf", 10)
        assert hit_at_k(page_run, gold_of(("a.pdf", 3)), 5) == 1.0
        assert hit_at_k(page_run, gold_of(("a.pdf", 8)), 5) == 0.0

    def test_boundary_k_equals_rank(self):
        page_run = linear_run("a.pdf", 10)
        assert hit_at_k(page_run, gold_of(("a.pdf", 5)), 5) == 1.0
        assert hit_at_k(page_run, gold_of(("a.pdf", 6)), 5) == 0.0

    def test_cross_document_page_number_not_confused(self):
        """gold 是 b.pdf 第 3 页，run 里是 a.pdf 第 3 页——不能算命中。"""
        assert hit_at_k(linear_run("a.pdf", 5), gold_of(("b.pdf", 3)), 5) == 0.0


class TestPageRecall:
    def test_uncapped_vs_capped_with_seven_gold(self):
        """|G|=7，前 5 页全命中：uncapped 5/7，capped 1.0，天花板同为 5/7。"""
        page_run = linear_run("a.pdf", 10)
        gold7 = gold_of(*[("a.pdf", i) for i in range(1, 8)])
        assert page_recall_at_k(page_run, gold7, 5) == pytest.approx(5 / 7, rel=1e-9)
        assert page_recall_at_k(page_run, gold7, 5, capped=True) == pytest.approx(1.0)
        assert ceiling_at_k(gold7, 5) == pytest.approx(5 / 7)
        assert precision_at_k(page_run, gold7, 5) == pytest.approx(1.0)

    def test_short_run_penalized_by_precision(self):
        """只检回 1 页且命中：recall 0.5（|G|=2），但 P@5 只有 0.2——
        trec_eval 用不相关补齐剩余位置，返回条数少的管线会被系统性惩罚。"""
        page_run = run(("a.pdf", 1))
        gold2 = gold_of(("a.pdf", 1), ("a.pdf", 2))
        assert page_recall_at_k(page_run, gold2, 5) == pytest.approx(0.5)
        assert precision_at_k(page_run, gold2, 5) == pytest.approx(0.2)

    def test_ceiling_is_one_when_gold_fits(self):
        assert ceiling_at_k(gold_of(("a.pdf", 1)), 5) == 1.0

    def test_empty_gold_raises_not_zero_division(self):
        """禁止 hit/max(1,|gold|) 这类防除零技巧——它会把不可回答题静默算成 0 分。"""
        with pytest.raises(ValueError, match="空 gold"):
            page_recall_at_k(linear_run("a.pdf", 3), frozenset(), 5)


class TestReciprocalRank:
    def test_first_hit_only(self):
        """多 gold 页时只认第一个命中（trec_eval 标准语义）。"""
        page_run = linear_run("a.pdf", 10)
        gold = gold_of(("a.pdf", 3), ("a.pdf", 7))
        assert reciprocal_rank(page_run, gold) == pytest.approx(1 / 3)

    def test_truncation_matters(self):
        """gold 在第 20 位：不截断版 0.05，MRR@10 为 0。"""
        page_run = linear_run("a.pdf", 25)
        gold = gold_of(("a.pdf", 20))
        assert reciprocal_rank(page_run, gold) == pytest.approx(0.05)
        assert reciprocal_rank(page_run, gold, 10) == 0.0

    def test_first_relevant_rank(self):
        page_run = linear_run("a.pdf", 10)
        assert first_relevant_rank(page_run, gold_of(("a.pdf", 4))) == 4
        assert first_relevant_rank(page_run, gold_of(("z.pdf", 1))) is None

    def test_hit_iff_positive_rr(self):
        """property：Hit@k == 1 ⟺ MRR@k > 0，故桶均值恒有 MRR@k ≤ Hit@k。"""
        page_run = linear_run("a.pdf", 10)
        for page in range(1, 13):
            gold = gold_of(("a.pdf", page))
            for k in (1, 3, 5, 10):
                assert (hit_at_k(page_run, gold, k) == 1.0) == (
                    reciprocal_rank(page_run, gold, k) > 0
                )


class TestNDCG:
    @pytest.mark.parametrize(
        "rank, expected",
        [(1, 1.0), (2, 0.6309298), (3, 0.5), (5, 0.3868528), (10, 0.2890648)],
    )
    def test_single_gold_equals_inverse_log(self, rank, expected):
        """|G|=1 时 nDCG@10 精确等于 1/log2(r+1)。"""
        page_run = linear_run("a.pdf", 10)
        gains = {(normalize_doc_id("a.pdf"), rank): 1.0}
        assert ndcg_at_k(page_run, gains, 10) == pytest.approx(expected, abs=1e-7)
        assert ndcg_at_k(page_run, gains, 10) == pytest.approx(1 / math.log2(rank + 1))

    def test_beyond_cutoff_is_zero(self):
        page_run = linear_run("a.pdf", 15)
        gains = {(normalize_doc_id("a.pdf"), 11): 1.0}
        assert ndcg_at_k(page_run, gains, 10) == 0.0

    def test_idcg_truncated_to_k_gives_ceiling_of_one(self):
        """|G|=7，前 5 位是 gold、第 6-10 位是噪声（另 2 个 gold 页没检回）。

        nDCG@5 = 1.0——IDCG@5 也截断到 5 个位置，所以天花板恒为 1，
        这正是 nDCG 相对 Recall@5（此处只有 5/7 ≈ 0.714）的关键优势。
        nDCG@10 = DCG@10(2.94846) / IDCG@10(3.63800) = 0.8104616，IDCG 累到 7 个位置。
        """
        page_run = run(*[("a.pdf", i) for i in range(1, 6)], *[("b.pdf", i) for i in range(1, 6)])
        gains = {(normalize_doc_id("a.pdf"), i): 1.0 for i in range(1, 8)}
        assert ndcg_at_k(page_run, gains, 5) == pytest.approx(1.0)
        assert ndcg_at_k(page_run, gains, 10) == pytest.approx(0.8104616, abs=1e-6)
        assert page_recall_at_k(page_run, frozenset(gains), 5) == pytest.approx(5 / 7)

    def test_linear_gain_not_exponential(self):
        """两个分级 gold（rel=2 与 rel=1）逆序检回：线性 gain 给 0.8597187。
        若有人改成 2**rel-1 会得到 0.7967076——这条测试专防那个改动。"""
        page_run = run(("a.pdf", 2), ("a.pdf", 1))
        gains = {(normalize_doc_id("a.pdf"), 1): 2.0, (normalize_doc_id("a.pdf"), 2): 1.0}
        assert ndcg_at_k(page_run, gains, 5) == pytest.approx(0.8597187, abs=1e-6)

    def test_partial_retrieval(self):
        """|G|=2，只检回 1 页且命中：IDCG@5 = 1 + 1/log2(3)。"""
        page_run = run(("a.pdf", 1))
        gains = {(normalize_doc_id("a.pdf"), 1): 1.0, (normalize_doc_id("a.pdf"), 2): 1.0}
        assert ndcg_at_k(page_run, gains, 5) == pytest.approx(0.6131472, abs=1e-6)

    def test_never_exceeds_one(self):
        """property：任意排列下 nDCG ≤ 1。按 chunk 截断的错误口径会破坏这一点。"""
        gains = {(normalize_doc_id("a.pdf"), i): 1.0 for i in (2, 4, 6)}
        for k in (1, 3, 5, 10):
            assert ndcg_at_k(linear_run("a.pdf", 10), gains, k) <= 1.0 + 1e-12


class TestNdcgVsMrrDivergence:
    """单题上两者排序一致，桶均值却能给出相反的系统排序——所以主指标只能有一个。"""

    def _mean(self, ranks: list[int | None], metric: str, k: int = 10) -> float:
        total = 0.0
        for r in ranks:
            page_run = linear_run("a.pdf", 12)
            gold_page = r if r is not None else 99
            gold = gold_of(("a.pdf", gold_page))
            if metric == "ndcg":
                total += ndcg_at_k(page_run, {(normalize_doc_id("a.pdf"), gold_page): 1.0}, k)
            else:
                total += reciprocal_rank(page_run, gold, k)
        return total / len(ranks)

    def test_ndcg_prefers_b_while_mrr_prefers_a(self):
        a_ranks = [1, 1, None, None]  # 2 题第 1 位，2 题未命中
        b_ranks = [2, 2, 4, 4]  # 2 题第 2 位，2 题第 4 位
        assert self._mean(a_ranks, "ndcg") == pytest.approx(0.5, abs=1e-6)
        assert self._mean(a_ranks, "mrr") == pytest.approx(0.5, abs=1e-6)
        assert self._mean(b_ranks, "ndcg") == pytest.approx(0.5308034, abs=1e-6)
        assert self._mean(b_ranks, "mrr") == pytest.approx(0.375, abs=1e-6)


class TestPageRunOf:
    def _result(self, ranks: list[int]) -> RetrievalResult:
        hits = [
            RetrievedChunk(
                chunk=Chunk(chunk_id=f"c{i}", doc_id="a.pdf", text="x", pages=[i + 1]),
                score=1.0 / (i + 1),
                rank=r,
            )
            for i, r in enumerate(ranks)
        ]
        return RetrievalResult(qid="q1", hits=hits)

    def test_valid_ranks_pass(self):
        assert len(page_run_of(self._result([1, 2, 3]))) == 3

    def test_duplicate_rank_raises(self):
        """rerank/RRF 忘记重排 rank 时，指标会静默变得不可复现——宁可抛错。"""
        with pytest.raises(ValueError, match="rank 非法"):
            page_run_of(self._result([1, 1, 2]))

    def test_rank_with_gap_raises(self):
        """rank 必须连续 1..N。schema 的 ge=1 挡住了 0，缺号要靠这里挡。"""
        with pytest.raises(ValueError, match="rank 非法"):
            page_run_of(self._result([1, 2, 4]))

    def test_rank_not_starting_at_one_raises(self):
        with pytest.raises(ValueError, match="rank 非法"):
            page_run_of(self._result([2, 3]))

    def test_maxp_aggregation_for_cross_page_chunk(self):
        """跨页 chunk 展开后，一页的排名取覆盖它的最靠前 chunk 的排名（MaxP）。"""
        hits = [
            RetrievedChunk(
                chunk=Chunk(chunk_id="c1", doc_id="a.pdf", text="x", pages=[3, 4]), score=0.9, rank=1
            ),
            RetrievedChunk(
                chunk=Chunk(chunk_id="c2", doc_id="a.pdf", text="y", pages=[4, 5]), score=0.8, rank=2
            ),
        ]
        pages = [(e.doc, e.page) for e in page_run_of(RetrievalResult(qid="q", hits=hits))]
        assert pages == [("a.pdf", 3), ("a.pdf", 4), ("a.pdf", 5)]  # 第 4 页只出现一次，在前


class TestScoreQuery:
    def _result(self, pages: list[int]) -> RetrievalResult:
        hits = [
            RetrievedChunk(
                chunk=Chunk(chunk_id=f"c{i}", doc_id="a.pdf", text="x", pages=[p]),
                score=1.0 - i * 0.01,
                rank=i + 1,
            )
            for i, p in enumerate(pages)
        ]
        return RetrievalResult(qid="q1", hits=hits)

    def test_empty_gold_returns_none(self):
        """没有相关性判定的题从检索层排除（端到端层仍要评是否正确拒答）。"""
        query = Query(qid="q1", question="无出处的问题", evidence=[])
        assert score_query(self._result([1, 2]), query) is None

    def test_empty_run_scores_zero_and_counts(self):
        """有 gold 但什么都没检回：全部记 0 并计入分母。
        若把这种题也排除，「什么都不返回」的管线反而会得高分。"""
        query = Query(qid="q1", question="q", evidence=[Evidence(doc="a.pdf", page=1)])
        scores = score_query(RetrievalResult(qid="q1", hits=[]), query)
        assert scores is not None
        assert scores.n_pages == 0
        assert scores.hit_at[5] == 0.0 and scores.ndcg_at[10] == 0.0
        assert scores.first_relevant_rank is None

    def test_bucket_from_meta_type(self):
        query = Query(
            qid="q1",
            question="q",
            evidence=[Evidence(doc="a.pdf", page=2)],
            meta={"type": "table"},
        )
        scores = score_query(self._result([1, 2, 3]), query, pipeline="baseline")
        assert scores is not None
        assert scores.bucket == "table" and scores.pipeline == "baseline"
        assert scores.n_gold == 1 and scores.n_pages == 3

    def test_context_page_recall_uses_full_run(self):
        """归因列用整条未截断页 run：端到端错但它 ==1 → 生成锅；==0 → 检索锅。"""
        query = Query(
            qid="q1",
            question="q",
            evidence=[Evidence(doc="a.pdf", page=9)],
        )
        scores = score_query(self._result(list(range(1, 11))), query, ks=(1, 3, 5))
        assert scores is not None
        assert scores.recall_at[5] == 0.0  # 第 9 页不在前 5
        assert scores.context_page_recall == 1.0  # 但在整条 run 里

    def test_json_roundtrip_preserves_int_keys(self):
        """dict[int, float] 落 JSON 后键变字符串，pydantic 反序列化要能转回来。"""
        query = Query(qid="q1", question="q", evidence=[Evidence(doc="a.pdf", page=1)])
        scores = score_query(self._result([1, 2]), query)
        assert scores is not None
        restored = type(scores).model_validate_json(scores.model_dump_json())
        assert restored.recall_at[5] == scores.recall_at[5]


class TestGoldValidation:
    def test_case_and_path_normalized(self):
        """qa.jsonl 里写 ./docs/Annual_Report.PDF，parser 给的是 annual_report.pdf——
        两侧不过同一个归一化函数，recall 会永久偏低且看不出原因。"""
        assert normalize_doc_id("./docs/Annual_Report.PDF") == "annual_report.pdf"
        assert normalize_doc_id("a.pdf") == normalize_doc_id("A.PDF")

    def test_validate_gold_passes(self):
        queries = [Query(qid="q1", question="q", evidence=[Evidence(doc="A.PDF", page=2)])]
        validate_gold(queries, {("a.pdf", 1), ("a.pdf", 2)})

    def test_validate_gold_reports_missing(self):
        queries = [
            Query(qid="q1", question="q", evidence=[Evidence(doc="a.pdf", page=99)]),
            Query(qid="q2", question="q", evidence=[Evidence(doc="ghost.pdf", page=1)]),
        ]
        with pytest.raises(ValueError, match="不存在的页") as ei:
            validate_gold(queries, {("a.pdf", 1)})
        assert "q1" in str(ei.value) and "q2" in str(ei.value)

    def test_corpus_pages_of(self):
        from ragdoctor.core.schema import Document, Page

        doc = Document(
            doc_id="A.PDF", source_path="A.PDF", pages=[Page(page_no=1), Page(page_no=2)]
        )
        assert corpus_pages_of([doc]) == {("a.pdf", 1), ("a.pdf", 2)}
