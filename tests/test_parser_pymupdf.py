"""parsers/pymupdf 测试：页码 1-based 契约、中文提取、错误处理。"""

import pymupdf
import pytest

from ragdoctor.parsers.pymupdf import PyMuPDFParser

PAGE_TEXTS = [
    "第一页：华星智能科技公司简介。",
    "第二页：2024 年研发费用 4.56 亿元，同比增长 18.3%。",
    "第三页：风险提示与展望。",
]


@pytest.fixture
def sample_pdf(tmp_path):
    path = tmp_path / "样例文档.pdf"
    doc = pymupdf.open()
    for text in PAGE_TEXTS:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontname="china-s", fontsize=11)
    doc.save(path)
    doc.close()
    return path


class TestPyMuPDFParser:
    def test_pages_are_one_based(self, sample_pdf):
        doc = PyMuPDFParser().parse(sample_pdf)
        assert [p.page_no for p in doc.pages] == [1, 2, 3]

    def test_chinese_text_extracted_per_page(self, sample_pdf):
        doc = PyMuPDFParser().parse(sample_pdf)
        assert "18.3%" in doc.pages[1].text
        assert "研发费用" in doc.pages[1].text
        assert "18.3%" not in doc.pages[0].text

    def test_doc_id_is_filename_with_chinese(self, sample_pdf):
        doc = PyMuPDFParser().parse(sample_pdf)
        assert doc.doc_id == "样例文档.pdf"
        assert doc.num_pages == 3
        assert doc.meta["parser"] == "pymupdf"

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            PyMuPDFParser().parse(tmp_path / "不存在.pdf")
