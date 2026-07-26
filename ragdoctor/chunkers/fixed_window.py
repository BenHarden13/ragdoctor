"""固定 token 数滑窗切块器（P1 baseline，SPEC §2）。

算法：把整篇文档各页文本拼成全文（记录每页的字符区间）→ 用 tokenizer
拿到每个 token 的字符偏移 → 在 token 序列上滑窗（步长 = chunk_size -
overlap）→ 每个窗口按字符偏移切回原文，保证 chunk 文本与原文逐字一致。

每个 chunk 记录它覆盖的来源页码（可跨页）——这是 SPEC §3.1 页对齐
评测的数据基础，也是本项目最重要的方法论决定。
"""

from __future__ import annotations

from typing import Protocol

from ragdoctor.core.schema import Chunk, Document

_PAGE_SEP = "\n"


class OffsetTokenizer(Protocol):
    """切块器对 tokenizer 的最小要求：给出每个 token 的字符区间。"""

    def encode_offsets(self, text: str) -> list[tuple[int, int]]: ...


class FixedWindowChunker:
    def __init__(self, tokenizer: OffsetTokenizer, chunk_size: int = 512, overlap: int = 64) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size 必须为正数，得到 {chunk_size}")
        if not 0 <= overlap < chunk_size:
            raise ValueError(f"overlap 必须满足 0 <= overlap < chunk_size，得到 {overlap}")
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, doc: Document) -> list[Chunk]:
        full_text, page_spans = self._concat_pages(doc)
        if not full_text:
            return []
        offsets = self.tokenizer.encode_offsets(full_text)
        if not offsets:
            return []

        step = self.chunk_size - self.overlap
        chunks: list[Chunk] = []
        for w_start in range(0, len(offsets), step):
            window = offsets[w_start : w_start + self.chunk_size]
            char_start, char_end = window[0][0], window[-1][1]
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::c{len(chunks):04d}",
                    doc_id=doc.doc_id,
                    text=full_text[char_start:char_end],
                    pages=self._pages_in_span(page_spans, char_start, char_end),
                    token_count=len(window),
                )
            )
            if w_start + self.chunk_size >= len(offsets):
                break  # 已覆盖到结尾，避免再切出只含重叠内容的尾块
        return chunks

    @staticmethod
    def _concat_pages(doc: Document) -> tuple[str, list[tuple[int, int, int]]]:
        """拼接非空页文本，返回 (全文, [(start_char, end_char, page_no), ...])。"""
        parts: list[str] = []
        spans: list[tuple[int, int, int]] = []
        pos = 0
        for page in doc.pages:
            if not page.text.strip():
                continue
            if parts:  # 分隔符只加在页与页之间，末尾不留尾巴
                parts.append(_PAGE_SEP)
                pos += len(_PAGE_SEP)
            start = pos
            parts.append(page.text)
            pos += len(page.text)
            spans.append((start, pos, page.page_no))
        return "".join(parts), spans

    @staticmethod
    def _pages_in_span(
        page_spans: list[tuple[int, int, int]], char_start: int, char_end: int
    ) -> list[int]:
        pages = [p for s, e, p in page_spans if s < char_end and e > char_start]
        if not pages:
            # 窗口恰好落在页间分隔符上（病态输入才会发生）：归属最近的前一页
            preceding = [p for s, _, p in page_spans if s < char_end]
            pages = [preceding[-1]] if preceding else [page_spans[0][2]]
        return pages
