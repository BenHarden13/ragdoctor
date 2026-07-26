"""core/schema 测试：SPEC 示例兼容性、页对齐映射、qa.jsonl 读取。"""

import json

import pytest
from pydantic import ValidationError

from ragdoctor.core.schema import (
    Chunk,
    Document,
    Evidence,
    Page,
    Query,
    RetrievalResult,
    RetrievedChunk,
    RunRecord,
    TokenUsage,
    load_qa,
)

# SPEC §1.2 中的原样示例，schema 必须能直接吃下
SPEC_QA_EXAMPLE = {
    "qid": "q001",
    "question": "2024 年公司研发费用同比增长多少？",
    "reference_answer": "同比增长 18.3%",
    "evidence": [{"doc": "annual_report.pdf", "page": 47}],
    "meta": {"type": "table", "synthetic": True},
}


def _chunk(doc_id: str, pages: list[int], cid: str = "c1") -> Chunk:
    return Chunk(chunk_id=cid, doc_id=doc_id, text="内容", pages=pages)


class TestQuery:
    def test_parses_spec_example(self):
        q = Query.model_validate(SPEC_QA_EXAMPLE)
        assert q.qid == "q001"
        assert q.evidence == [Evidence(doc="annual_report.pdf", page=47)]
        assert q.meta["type"] == "table"
        assert q.meta["synthetic"] is True

    def test_reference_answer_optional(self):
        q = Query(qid="q1", question="问题")
        assert q.reference_answer is None
        assert q.evidence == []


class TestEvidence:
    def test_frozen_and_hashable(self):
        a = Evidence(doc="a.pdf", page=1)
        b = Evidence(doc="a.pdf", page=1)
        assert a == b
        assert len({a, b}) == 1

    def test_rejects_page_zero(self):
        with pytest.raises(ValidationError):
            Evidence(doc="a.pdf", page=0)


class TestPageAlignment:
    """SPEC §3.1：chunk 命中 -> 有序去重页集合。"""

    def test_page_hits_dedup_keeps_rank_order(self):
        result = RetrievalResult(
            qid="q1",
            hits=[
                RetrievedChunk(chunk=_chunk("d.pdf", [3, 4], "c1"), score=0.9, rank=1),
                RetrievedChunk(chunk=_chunk("d.pdf", [4, 5], "c2"), score=0.8, rank=2),
                RetrievedChunk(chunk=_chunk("e.pdf", [1], "c3"), score=0.7, rank=3),
            ],
        )
        assert result.page_hits() == [
            Evidence(doc="d.pdf", page=3),
            Evidence(doc="d.pdf", page=4),
            Evidence(doc="d.pdf", page=5),
            Evidence(doc="e.pdf", page=1),
        ]

    def test_page_hits_sorts_by_rank_not_input_order(self):
        result = RetrievalResult(
            qid="q1",
            hits=[
                RetrievedChunk(chunk=_chunk("d.pdf", [9], "c2"), score=0.5, rank=2),
                RetrievedChunk(chunk=_chunk("d.pdf", [7], "c1"), score=0.9, rank=1),
            ],
        )
        assert [ev.page for ev in result.page_hits()] == [7, 9]

    def test_empty_hits(self):
        assert RetrievalResult(qid="q1").page_hits() == []


class TestDocumentChunk:
    def test_document_num_pages(self):
        doc = Document(
            doc_id="a.pdf",
            source_path="examples/a.pdf",
            pages=[Page(page_no=1, text="第一页"), Page(page_no=2, text="第二页")],
        )
        assert doc.num_pages == 2

    def test_page_rejects_zero_based(self):
        with pytest.raises(ValidationError):
            Page(page_no=0)

    def test_chunk_spans_pages(self):
        c = _chunk("a.pdf", [2, 3])
        assert c.pages == [2, 3]

    def test_chunk_rejects_zero_based_pages(self):
        """契约：0 页码在 chunker 产出处立即被拒，而不是延迟到 page_hits 爆炸。"""
        with pytest.raises(ValidationError):
            _chunk("a.pdf", [0, 1])

    def test_chunk_rejects_empty_pages(self):
        """无页归属的 chunk 会在页对齐中静默消失、拉低指标，必须在入口拒绝。"""
        with pytest.raises(ValidationError):
            _chunk("a.pdf", [])


class TestRunRecord:
    def test_json_roundtrip(self):
        record = RunRecord(
            qid="q1",
            pipeline="baseline",
            question="问",
            answer="答",
            retrieval=RetrievalResult(qid="q1"),
            usage={"generate": TokenUsage(model="deepseek-chat", prompt_tokens=100, completion_tokens=20)},
            cost_rmb=0.001,
            latency_ms={"generate": 1234.5},
            created_at="2026-07-26T12:00:00+08:00",
        )
        restored = RunRecord.model_validate_json(record.model_dump_json())
        assert restored == record
        assert restored.usage["generate"].total_tokens == 120


class TestLoadQa:
    def test_reads_jsonl_skips_blank_lines(self, tmp_path):
        path = tmp_path / "qa.jsonl"
        lines = [json.dumps(SPEC_QA_EXAMPLE, ensure_ascii=False), "", '{"qid": "q002", "question": "另一个问题"}']
        path.write_text("\n".join(lines), encoding="utf-8")
        queries = load_qa(path)
        assert [q.qid for q in queries] == ["q001", "q002"]
        assert queries[0].question == "2024 年公司研发费用同比增长多少？"

    def test_bad_line_reports_lineno(self, tmp_path):
        path = tmp_path / "qa.jsonl"
        path.write_text('{"qid": "q001", "question": "好的"}\n{broken', encoding="utf-8")
        with pytest.raises(ValueError, match="第 2 行"):
            load_qa(path)

    def test_valid_json_invalid_schema_reports_lineno(self, tmp_path):
        """合法 JSON 但缺必填字段（ValidationError 路径）也必须带行号报错。"""
        path = tmp_path / "qa.jsonl"
        path.write_text(
            '{"qid": "q001", "question": "好的"}\n{"question": "缺 qid"}', encoding="utf-8"
        )
        with pytest.raises(ValueError, match="第 2 行"):
            load_qa(path)

    def test_reads_utf8_bom_file(self, tmp_path):
        """中文 Windows 编辑器（记事本/WPS）另存常带 BOM，必须能读。"""
        path = tmp_path / "qa.jsonl"
        path.write_text(
            json.dumps(SPEC_QA_EXAMPLE, ensure_ascii=False), encoding="utf-8-sig"
        )
        assert load_qa(path)[0].qid == "q001"
