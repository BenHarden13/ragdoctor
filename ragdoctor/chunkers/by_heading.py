"""按标题层级切块器（P2 strong，SPEC §2）。

与固定滑窗的差别：块边界对齐文档的语义结构（章节），跨表头的行不会被窗口
腰斩。输入是与 mineru.py 约定的「标题带 Markdown 井号前缀」的页文本。

规则：

- 一级~六级标题（``#`` 开头的行）开新节；首标题之前的内容算前言节；
- 一节一个 chunk；超过 ``max_tokens`` 的节按行切成续块，**每块重复节标题**
  （生成器拿到孤立的表格行没有任何「这是哪张表」的信息）；
- 每块记录覆盖的页码（页对齐评测的数据基础，与 fixed_window 同一契约）；
- token 计数走与切块 tokenizer 同一个实例——count 和切必须同一把尺子。
"""

from __future__ import annotations

import re

from ragdoctor.chunkers.fixed_window import OffsetTokenizer
from ragdoctor.core.schema import Chunk, Document

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")

class ByHeadingChunker:
    def __init__(
        self,
        tokenizer: OffsetTokenizer,
        *,
        max_tokens: int = 512,
        min_tokens: int = 32,
    ) -> None:
        if max_tokens < 1:
            raise ValueError(f"max_tokens 必须为正数，得到 {max_tokens}")
        if min_tokens < 1 or min_tokens > max_tokens:
            raise ValueError(f"min_tokens 必须满足 1 <= min_tokens <= max_tokens，得到 {min_tokens}")
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens

    def chunk(self, doc: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        current_title: str | None = None
        current_lines: list[tuple[str, int]] = []  # (行文本, 页码)

        def flush() -> None:
            nonlocal current_lines
            if not current_lines:
                return
            self._emit(doc, chunks, current_title, current_lines)
            current_lines = []

        for page in doc.pages:
            if not page.text.strip():
                continue
            for line in page.text.splitlines():
                if _HEADING_RE.match(line.strip()):
                    flush()
                    current_title = line.strip()
                    current_lines.append((line, page.page_no))
                else:
                    current_lines.append((line, page.page_no))
        flush()

        # 尾部合并：过短的块并进前一块（标题块除外——保留结构信号）
        return self._merge_tiny(chunks, doc)

    def _emit(
        self,
        doc: Document,
        out: list[Chunk],
        title: str | None,
        lines: list[tuple[str, int]],
    ) -> None:
        body_text = "\n".join(text for text, _ in lines).strip("\n")
        if not body_text.strip():
            return
        n_tokens = len(self.tokenizer.encode_offsets(body_text))
        if n_tokens <= self.max_tokens:
            out.append(self._make(doc, out, title, lines))
            return
        # 超长节：按行切成续块，每块重复节标题当上下文锚
        head = title.splitlines()[-1] if title else None
        head_tokens = len(self.tokenizer.encode_offsets(head)) or 1 if head else 0
        first_page = lines[0][1]
        batch: list[tuple[str, int]] = []
        batch_tokens = 0
        for line, page_no in lines:
            line_tokens = len(self.tokenizer.encode_offsets(line)) or 1
            if batch and batch_tokens + line_tokens > self.max_tokens:
                out.append(self._make(doc, out, head, batch))
                batch = []
                batch_tokens = 0
                if head is not None:
                    # 续块重复节标题：孤立的表格行没有任何「这是哪张表」的信息
                    batch.append((head, first_page))
                    batch_tokens = head_tokens
            batch.append((line, page_no))
            batch_tokens += line_tokens
        if batch:
            out.append(self._make(doc, out, head, batch))

    def _make(
        self, doc: Document, existing: list[Chunk], title: str | None, lines: list[tuple[str, int]]
    ) -> Chunk:
        text = "\n".join(part for part, _ in lines).strip("\n")
        pages = sorted({page for _, page in lines})
        return Chunk(
            chunk_id=f"{doc.doc_id}::c{len(existing):04d}",
            doc_id=doc.doc_id,
            text=text,
            pages=pages,
            token_count=len(self.tokenizer.encode_offsets(text)),
        )

    def _merge_tiny(self, chunks: list[Chunk], doc: Document) -> list[Chunk]:
        if len(chunks) < 2:
            return chunks
        merged: list[Chunk] = []
        for chunk in chunks:
            if (
                merged
                and chunk.token_count is not None
                and chunk.token_count < self.min_tokens
                and not chunk.text.lstrip().startswith("#")  # 标题块保留结构信号
                and merged[-1].token_count is not None
                and merged[-1].token_count + chunk.token_count <= self.max_tokens
            ):
                prev = merged[-1]
                merged[-1] = Chunk(
                    chunk_id=prev.chunk_id,
                    doc_id=prev.doc_id,
                    text=prev.text + "\n" + chunk.text,
                    pages=sorted(set(prev.pages) | set(chunk.pages)),
                    token_count=(prev.token_count or 0) + (chunk.token_count or 0),
                )
            else:
                merged.append(chunk)
        return merged
