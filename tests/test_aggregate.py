"""eval/aggregate 测试：分域汇总、失败三分解、配对比较、结论句。"""

import pytest

from ragdoctor.core.schema import Evidence, Query, RunRecord, RetrievalResult
from ragdoctor.eval.aggregate import (
    MIN_BUCKET_N,
    Comparison,
    aggregate_correctness,
    aggregate_retrieval,
    bucket_of,
    compare_pipelines,
    conclusion_sentence,
    decompose_failures,
    indexed_pages_of,
)
from ragdoctor.eval.judge import JudgeVerdict
from ragdoctor.eval.retrieval_metrics import RetrievalScores


def scores_of(qid: str, *, hit: float, bucket: str = "table", **kw) -> RetrievalScores:
    return RetrievalScores(
        qid=qid,
        pipeline=kw.pop("pipeline", "p1"),
        bucket=bucket,
        n_gold=kw.pop("n_gold", 1),
        n_pages=kw.pop("n_pages", 5),
        hit_at={5: hit, 10: hit},
        recall_at=kw.pop("recall_at", {5: hit, 10: hit}),
        ndcg_at=kw.pop("ndcg_at", {5: hit, 10: hit}),
        mrr_at=kw.pop("mrr_at", {5: hit, 10: hit}),
        ceiling_at=kw.pop("ceiling_at", {5: 1.0, 10: 1.0}),
    )


def verdict_of(qid: str, score: int | None, *, label: str = "") -> JudgeVerdict:
    if not label:
        label = {2: "CORRECT", 1: "PARTIAL", 0: "INCORRECT", None: "UNPARSABLE"}[score]
    return JudgeVerdict(qid=qid, pipeline="p1", label=label, score=score)


class TestBucketOf:
    def test_single_entry_point_for_both_types(self):
        """三层指标必须共用同一个分桶器，否则同一张表的列来自不同口径。"""
        assert bucket_of(Query(qid="q", question="?", meta={"type": "table"})) == "table"
        assert (
            bucket_of(
                RunRecord(
                    qid="q",
                    pipeline="p",
                    question="?",
                    answer="a",
                    retrieval=RetrievalResult(qid="q"),
                    meta={"qa_type": "scan"},
                )
            )
            == "scan"
        )

    def test_missing_type_falls_back_to_unknown(self):
        assert bucket_of(Query(qid="q", question="?")) == "unknown"


class TestAggregateRetrieval:
    def test_macro_average(self):
        result = aggregate_retrieval([scores_of("q1", hit=1.0), scores_of("q2", hit=0.0)])
        assert result["hit@5"].mean == pytest.approx(0.5)
        assert result["hit@5"].n == 2

    def test_hit_gets_wilson_interval(self):
        """0/1 指标全对时正态近似给零宽区间，Wilson 给出合理下界。"""
        result = aggregate_retrieval([scores_of(f"q{i}", hit=1.0) for i in range(15)])
        assert result["hit@5"].mean == 1.0
        assert result["hit@5"].ci_low == pytest.approx(0.7961, abs=1e-3)
        assert result["hit@5"].ci_high == 1.0

    def test_ceiling_reported(self):
        """|gold|>k 时 Recall@k 到不了 1，天花板必须同屏。"""
        s = scores_of("q1", hit=0.5, ceiling_at={5: 5 / 7, 10: 1.0})
        assert aggregate_retrieval([s])["ceiling@5"].mean == pytest.approx(5 / 7)

    def test_empty_input(self):
        assert aggregate_retrieval([]) == {}


class TestAggregateCorrectness:
    def test_partial_credit_and_exact_rate(self):
        """Correctness 给部分对半分，ExactRate 防止靠部分对刷分。"""
        verdicts = [verdict_of("q1", 2), verdict_of("q2", 1), verdict_of("q3", 0)]
        correctness, exact, _, n_failed = aggregate_correctness(verdicts)
        assert correctness.mean == pytest.approx(3 / 6)  # (2+1+0)/(2*3)
        assert exact.mean == pytest.approx(1 / 3)
        assert n_failed == 0

    def test_unparsable_excluded_from_denominator(self):
        """解析失败记 0 分等于冤枉管线——必须从分母剔除并单列。"""
        verdicts = [verdict_of("q1", 2), verdict_of("q2", None)]
        correctness, _, _, n_failed = aggregate_correctness(verdicts)
        assert correctness.mean == 1.0 and correctness.n == 1
        assert n_failed == 1

    def test_abstain_separated_from_incorrect(self):
        """拒答（保守）与胡说（幻觉）的工程含义相反，不能混在一起。"""
        verdicts = [verdict_of("q1", 0, label="ABSTAIN"), verdict_of("q2", 0)]
        _, _, abstain, _ = aggregate_correctness(verdicts)
        assert abstain.mean == pytest.approx(0.5)

    def test_all_failed(self):
        correctness, _, _, n_failed = aggregate_correctness([verdict_of("q1", None)])
        assert correctness.mean is None and n_failed == 1


class TestFailureDecomposition:
    def _fixture(self):
        """3 题命中答对、1 题命中答错、1 题解析层丢失、1 题排序层丢失。"""
        scores, verdicts, queries = [], {}, {}
        spec = [("q1", 1.0, 2, 1), ("q2", 1.0, 2, 1), ("q3", 1.0, 2, 2),
                ("q4", 1.0, 0, 2), ("q5", 0.0, 0, 99), ("q6", 0.0, 0, 3)]
        for qid, hit, score, gold_page in spec:
            scores.append(scores_of(qid, hit=hit))
            verdicts[qid] = verdict_of(qid, score)
            queries[qid] = Query(
                qid=qid, question="q", evidence=[Evidence(doc="a.pdf", page=gold_page)]
            )
        indexed = {("a.pdf", p) for p in range(1, 6)}  # 第 99 页不在索引里
        return scores, verdicts, indexed, queries

    def test_identity_holds(self):
        """1 − 正确率 == 解析层 + 排序层 + 命中却答错。三状态互斥完备。"""
        d = decompose_failures(*self._fixture(), k=5)
        assert d.identity_holds()
        assert (1 - d.answer_acc) == pytest.approx(d.parse_loss + d.rank_loss + d.prl)

    def test_each_layer_attributed_correctly(self):
        d = decompose_failures(*self._fixture(), k=5)
        assert d.answer_acc == pytest.approx(0.5)  # 3 对 / 6 题
        assert d.page_hit_rate == pytest.approx(4 / 6)
        assert d.cond_acc == pytest.approx(0.75)  # 命中的 4 题里对 3 题
        assert d.parse_loss == pytest.approx(1 / 6)  # q5：gold 页没进索引
        assert d.rank_loss == pytest.approx(1 / 6)  # q6：进了索引没排进前 5
        assert d.prl == pytest.approx(1 / 6)  # q4：检索到了却答错

    def test_leakage_flags_parametric_knowledge(self):
        """没检索到却答对了：模型用的是参数知识，不是你的文档。"""
        scores = [scores_of("q1", hit=0.0)]
        verdicts = {"q1": verdict_of("q1", 2)}
        queries = {"q1": Query(qid="q1", question="q", evidence=[Evidence(doc="a.pdf", page=1)])}
        d = decompose_failures(scores, verdicts, {("a.pdf", 1)}, queries, k=5)
        assert d.leakage == pytest.approx(1.0)
        assert d.rank_loss == pytest.approx(0.0)  # 答对了就不算损失

    def test_unjudged_questions_excluded(self):
        """没有 judge 分数就无法归因，硬填 0 会把「没评」说成「答错」。"""
        scores = [scores_of("q1", hit=1.0), scores_of("q2", hit=1.0)]
        verdicts = {"q1": verdict_of("q1", 2), "q2": verdict_of("q2", None)}
        queries = {
            q: Query(qid=q, question="q", evidence=[Evidence(doc="a.pdf", page=1)])
            for q in ("q1", "q2")
        }
        d = decompose_failures(scores, verdicts, {("a.pdf", 1)}, queries, k=5)
        assert d.n == 1 and d.answer_acc == 1.0

    def test_empty_input(self):
        d = decompose_failures([], {}, set(), {}, k=5)
        assert d.n == 0 and d.answer_acc is None
        assert d.identity_holds()  # None 不该让恒等式检查崩掉


class TestComparePipelines:
    def test_consistent_winner_is_significant(self):
        per_query = {
            "p1": {f"q{i}": 1.0 for i in range(12)},
            "p2": {f"q{i}": 0.0 for i in range(12)},
        }
        comps = compare_pipelines(per_query, bucket="table", metric="ndcg@10")
        assert len(comps) == 1
        assert comps[0].diff == pytest.approx(1.0)
        assert comps[0].significant
        assert comps[0].verdict == "大幅领先"

    def test_noise_is_not_significant(self):
        per_query = {
            "p1": {"q1": 0.5, "q2": 0.6, "q3": 0.4, "q4": 0.7, "q5": 0.5},
            "p2": {"q1": 0.6, "q2": 0.5, "q3": 0.5, "q4": 0.6, "q5": 0.6},
        }
        comps = compare_pipelines(per_query, bucket="text", metric="ndcg@10")
        assert not comps[0].significant

    def test_only_shared_qids_compared(self):
        """用管线 A 的全集对 B 的子集是最常见的评测错误之一。"""
        per_query = {"p1": {"q1": 1.0, "q2": 1.0, "q3": 1.0}, "p2": {"q1": 0.0}}
        comps = compare_pipelines(per_query, bucket="text", metric="hit@5")
        assert comps[0].n == 1

    def test_holm_correction_applied(self):
        """3 条管线 = 3 次检验，不校正的话「至少一个显著」几乎必然发生。"""
        per_query = {
            "a": {f"q{i}": 1.0 for i in range(12)},
            "b": {f"q{i}": 0.9 for i in range(12)},
            "c": {f"q{i}": 0.85 for i in range(12)},
        }
        comps = compare_pipelines(per_query, bucket="text", metric="ndcg@10")
        assert len(comps) == 3
        assert all(isinstance(c.significant, bool) for c in comps)

    def test_small_sample_verdict(self):
        per_query = {"p1": {"q1": 1.0, "q2": 1.0}, "p2": {"q1": 0.0, "q2": 0.0}}
        assert compare_pipelines(per_query, bucket="scan", metric="hit@5")[0].verdict == "样本不足"


class TestConclusionSentence:
    def _comparison(self, **kw) -> Comparison:
        base = dict(
            bucket="table",
            pipeline_a="P2",
            pipeline_b="P1",
            metric="ndcg@10",
            diff=0.23,
            ci_low=0.15,
            ci_high=0.31,
            p_value=0.002,
            significant=True,
            n=30,
        )
        base.update(kw)
        return Comparison(**base)

    def test_winner_sentence(self):
        sentence = conclusion_sentence([self._comparison()], "table")
        assert "P2 领先 P1 23 个点" in sentence
        assert "n=30" in sentence

    def test_no_significant_difference_states_detectable_effect(self):
        """不能只说「无差异」——要说清当前样本量能检出多大的差距。"""
        sentence = conclusion_sentence(
            [self._comparison(significant=False, diff=0.02, ci_low=-0.1, ci_high=0.14)], "table"
        )
        assert "未见显著差异" in sentence and "个点以上" in sentence

    def test_small_sample_admits_it(self):
        sentence = conclusion_sentence([self._comparison(n=5, significant=False)], "table")
        assert "不足以得出结论" in sentence

    def test_no_data(self):
        assert "无数据" in conclusion_sentence([], "formula")


class TestIndexedPages:
    def test_expands_pages_with_text(self):
        from ragdoctor.core.schema import DocStat, IndexRecord

        record = IndexRecord(
            pipeline="p1",
            docs=[DocStat(doc_id="A.PDF", pages=5, pages_with_text=3)],
        )
        assert indexed_pages_of([record]) == {("a.pdf", 1), ("a.pdf", 2), ("a.pdf", 3)}
