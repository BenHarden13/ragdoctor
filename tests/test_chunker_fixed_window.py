"""chunkers/fixed_window 测试。

逻辑测试用「每字符一个 token」的测试桩，token 边界完全可控；
最后一条集成测试用真实 bge-m3 tokenizer（本地无缓存文件则跳过）。
"""

from pathlib import Path

import pytest

from ragdoctor.chunkers.fixed_window import FixedWindowChunker
from ragdoctor.chunkers.tokenizer import load_tokenizer, tokenizer_asset_path
from ragdoctor.core.schema import Document, Page

# 锚定仓库根，不依赖 pytest 的启动目录
CACHE_DIR = Path(__file__).resolve().parents[1] / ".ragdoctor_cache"


class CharTokenizer:
    """测试桩：每个字符恰好一个 token。"""

    def encode_offsets(self, text):
        return [(i, i + 1) for i in range(len(text))]


def _doc(pages: dict[int, str]) -> Document:
    return Document(
        doc_id="d.pdf",
        source_path="d.pdf",
        pages=[Page(page_no=no, text=text) for no, text in pages.items()],
    )


class TestFixedWindow:
    def test_short_doc_single_chunk(self):
        doc = _doc({1: "ABCDE"})
        chunks = FixedWindowChunker(CharTokenizer(), chunk_size=10, overlap=2).chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].text == "ABCDE"
        assert chunks[0].pages == [1]
        assert chunks[0].token_count == 5

    def test_sliding_windows_and_page_attribution(self):
        # 页1 十个 A（字符 0-10），分隔符（10），页2 十个 B（11-21）
        doc = _doc({1: "A" * 10, 2: "B" * 10})
        chunks = FixedWindowChunker(CharTokenizer(), chunk_size=10, overlap=2).chunk(doc)
        # 全文 21 字符，step=8：窗口 [0,10) [8,18) [16,21)
        assert len(chunks) == 3
        assert chunks[0].pages == [1]          # 纯页1
        assert chunks[1].pages == [1, 2]       # 跨页
        assert chunks[2].pages == [2]          # 纯页2
        assert [c.token_count for c in chunks] == [10, 10, 5]

    def test_chunk_text_matches_source_exactly(self):
        doc = _doc({1: "研发费用增长", 2: "同比 18.3%"})
        chunks = FixedWindowChunker(CharTokenizer(), chunk_size=6, overlap=1).chunk(doc)
        full = "研发费用增长\n同比 18.3%\n"
        for c in chunks:
            assert c.text in full  # 逐字来自原文，无重排/丢字

    def test_no_duplicate_tail_chunk(self):
        # 恰好等于 chunk_size：只出一个块，不再切纯重叠尾块
        doc = _doc({1: "A" * 10})
        chunks = FixedWindowChunker(CharTokenizer(), chunk_size=10, overlap=4).chunk(doc)
        assert len(chunks) == 1

    def test_chunk_ids_unique_and_deterministic(self):
        doc = _doc({1: "A" * 30})
        chunks = FixedWindowChunker(CharTokenizer(), chunk_size=10, overlap=2).chunk(doc)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))
        assert ids[0] == "d.pdf::c0000"
        assert chunks == FixedWindowChunker(CharTokenizer(), chunk_size=10, overlap=2).chunk(doc)

    def test_empty_and_whitespace_pages_skipped(self):
        doc = _doc({1: "", 2: "   \n", 3: "实际内容"})
        chunks = FixedWindowChunker(CharTokenizer(), chunk_size=10, overlap=2).chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].pages == [3]

    def test_fully_empty_doc(self):
        assert FixedWindowChunker(CharTokenizer()).chunk(_doc({1: "", 2: " "})) == []

    @pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, 11), (10, -1)])
    def test_invalid_params_rejected(self, size, overlap):
        with pytest.raises(ValueError):
            FixedWindowChunker(CharTokenizer(), chunk_size=size, overlap=overlap)


@pytest.mark.skipif(
    not tokenizer_asset_path("BAAI/bge-m3", CACHE_DIR).is_file(),
    reason="本地无 bge-m3 tokenizer 缓存（首次需联网下载）",
)
class TestWithRealTokenizer:
    def test_chunk_real_chinese_doc(self):
        tok = load_tokenizer("BAAI/bge-m3", CACHE_DIR)
        long_text = "工业软件业务实现收入 8.90 亿元，同比增长 21.7%。" * 80
        doc = _doc({1: long_text[: len(long_text) // 2], 2: long_text[len(long_text) // 2 :]})
        chunker = FixedWindowChunker(tok, chunk_size=512, overlap=64)
        chunks = chunker.chunk(doc)
        assert len(chunks) >= 2
        assert all(c.token_count <= 512 for c in chunks)
        assert all(c.pages and all(p >= 1 for p in c.pages) for c in chunks)
        # 重叠语义：每个块的尾部必须出现在下一块开头的重叠区里
        for prev, nxt in zip(chunks, chunks[1:]):
            assert prev.text[-10:] in nxt.text
        # 总覆盖：最后一块结束于全文结尾附近
        assert chunks[-1].pages[-1] == 2
