"""按页切块器（P3 visual 管线，SPEC §2：一页即一个检索单元）。

每个物理页严格产出一个 ``Chunk``，``pages=[page.page_no]``：
- 与 ``PageImageParser`` 搭配时，``image_path`` 指向该页渲染出的 PNG，``text`` 为空；
- ``token_count`` 对纯图像页按固定视觉 patch 估算值（默认 768）填充，保证冷启动口径下
  不因 ``token_count is None`` 误伤日志统计；
- ``page.meta``（含 F14 忠实度所需的 ``text_proxy``）原样继承到 ``Chunk.meta``。
"""

from __future__ import annotations

from ragdoctor.core.schema import Chunk, Document


class ByPageChunker:
    """以单页为粒度的切块器。"""

    def __init__(self, *, image_tokens_estimate: int = 768, skip_empty: bool = False) -> None:
        if image_tokens_estimate < 1:
            raise ValueError(f"image_tokens_estimate 必须为正数，得到 {image_tokens_estimate}")
        self.image_tokens_estimate = image_tokens_estimate
        self.skip_empty = skip_empty

    def chunk(self, doc: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in doc.pages:
            has_text = bool(page.text.strip())
            has_image = bool(page.image_path)
            if self.skip_empty and not (has_text or has_image):
                continue
            if not (has_text or has_image):
                continue
            est_tokens = len(page.text) if has_text else self.image_tokens_estimate
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::p{page.page_no:04d}",
                    doc_id=doc.doc_id,
                    text=page.text,
                    pages=[page.page_no],
                    image_path=page.image_path,
                    token_count=est_tokens,
                    meta=dict(page.meta),
                )
            )
        return chunks
