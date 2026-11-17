"""PyMuPDF 纯文本解析器（P1 baseline，SPEC §2）。

页码契约：PyMuPDF 的页索引是 0-based，这里统一 +1 转成全项目约定的
1-based 页码（见 core.schema 模块 docstring）。
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

from ragdoctor.core.schema import Document, Page


class PyMuPDFParser:
    def parse(self, path: str | Path) -> Document:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF 不存在: {path}")
        pages: list[Page] = []
        with pymupdf.open(path) as pdf:
            for index, page in enumerate(pdf):
                pages.append(Page(page_no=index + 1, text=page.get_text("text").replace("\x00", "")))
        return Document(
            doc_id=path.name,
            source_path=str(path),
            pages=pages,
            meta={"parser": "pymupdf"},
        )
