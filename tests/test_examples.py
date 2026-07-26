"""examples/ 示例数据完整性回归测试（clone 即跑的保证，SPEC §5）。

锁住三件事：示例 PDF 可解析；qa.jsonl 每条 evidence 页上真的有对应
事实；切块粒度足以让页对齐评测有区分度——若示例内容被改短到整个
文档被一个 512 token 窗口吞掉，Page-Recall 在示例上会恒为 1.0，
SPEC §3.1 的页对齐评测就退化为恒真。
"""

import re
from pathlib import Path

import pytest

from ragdoctor.chunkers.fixed_window import FixedWindowChunker
from ragdoctor.chunkers.tokenizer import load_tokenizer, tokenizer_asset_path
from ragdoctor.core.schema import load_qa
from ragdoctor.parsers.pymupdf import PyMuPDFParser

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"
CACHE_DIR = REPO_ROOT / ".ragdoctor_cache"

# qid -> 必须出现在 evidence 页上的关键事实（与 generate_examples.py 内容对应）
FACTS = {
    "q001": "同比增长 18.3%",
    "q002": "28.76 亿元",
    "q003": "1,240 人",
    "q004": "不超过 200 万元",
    "q005": "2025 年 9 月 30 日",
    "q006": "12,000 QPS",
}


def _norm(s: str) -> str:
    """PDF 提取会引入换行/空格差异，比对时忽略所有空白。"""
    return re.sub(r"\s+", "", s)


@pytest.fixture(scope="module")
def docs():
    parser = PyMuPDFParser()
    return {p.name: parser.parse(p) for p in sorted(EXAMPLES.glob("*.pdf"))}


@pytest.fixture(scope="module")
def qa():
    return load_qa(EXAMPLES / "qa.jsonl")


class TestExamplesIntegrity:
    def test_three_pdfs_present(self, docs):
        assert len(docs) == 3

    def test_qa_well_formed(self, qa):
        assert len(qa) == 6
        assert len({q.qid for q in qa}) == 6
        for q in qa:
            assert q.evidence, q.qid
            assert q.reference_answer, q.qid
            assert q.meta.get("type") in {"text", "table", "scan", "formula"}, q.qid
            assert q.meta.get("synthetic") is False, q.qid

    def test_evidence_pages_exist(self, qa, docs):
        for q in qa:
            for ev in q.evidence:
                assert ev.doc in docs, q.qid
                assert 1 <= ev.page <= docs[ev.doc].num_pages, q.qid

    def test_facts_on_claimed_pages(self, qa, docs):
        """页对齐的数据基础：每条 QA 的关键事实必须出现在 evidence 页上。"""
        for q in qa:
            ev = q.evidence[0]
            page_text = docs[ev.doc].pages[ev.page - 1].text
            assert _norm(FACTS[q.qid]) in _norm(page_text), q.qid


@pytest.mark.skipif(
    not tokenizer_asset_path("BAAI/bge-m3", CACHE_DIR).is_file(),
    reason="本地无 bge-m3 tokenizer 缓存（首次需联网下载）",
)
class TestChunkGranularity:
    def test_each_doc_yields_multiple_distinct_page_sets(self, docs):
        chunker = FixedWindowChunker(
            load_tokenizer("BAAI/bge-m3", CACHE_DIR), chunk_size=512, overlap=64
        )
        total = 0
        for name, doc in docs.items():
            chunks = chunker.chunk(doc)
            total += len(chunks)
            assert len(chunks) >= 3, f"{name} 只切出 {len(chunks)} 个 chunk，内容太短"
            page_sets = {tuple(c.pages) for c in chunks}
            assert len(page_sets) >= 2, f"{name} 所有 chunk 页集合相同，页对齐无区分度"
        # 必须超过 baseline 的 top_k=10，检索才有真实竞争，Recall@10 才不恒真
        assert total > 10, f"示例总 chunk 数 {total} <= 10，任何查询都会召回全部 chunk"
