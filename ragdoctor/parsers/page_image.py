"""整页图像渲染解析器（P3 visual 管线，SPEC §2/§4）。

视觉管线的核心假设：不做版面切分与 OCR，把每一页直接渲染成高分辨率 PNG，
交给多模态检索与 VLM 看图作答——从而彻底免疫扫描件无文本层、跨列合并单元格与
复杂排版公式的解析损失（parse_loss = 0）。

同时在 ``Page.meta["text_proxy"]`` 中附带 PyMuPDF 提取的原始文本：
- 检索与生成全程只用 ``image_path``，不读 ``text_proxy``；
- ``FaithfulnessJudge`` 按设计文档 F14 启用 ``context_mode="page_text_proxy"`` 时用它做
  跨管线同尺度蕴含判定，纯扫描页无文本则诚实标记 ``no_judgeable_context``。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import fitz  # PyMuPDF

from ragdoctor.core.cache import resolve_cache_dir
from ragdoctor.core.schema import Document, Page


def _file_sha16(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()[:16]


class PageImageParser:
    """把 PDF 逐页渲染成 PNG 图像并落盘缓存，页码 1-based。"""

    def __init__(self, *, dpi: int = 150, cache_dir: str | Path | None = None) -> None:
        if dpi < 36 or dpi > 600:
            raise ValueError(f"dpi 必须在 [36, 600] 范围内，得到 {dpi}")
        self.dpi = dpi
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def _image_dir(self, pdf_path: Path) -> Path:
        root = self.cache_dir or Path(resolve_cache_dir())
        return root / "page_images" / f"{_file_sha16(pdf_path)}_dpi{self.dpi}"

    def parse(self, path: str | Path) -> Document:
        path = Path(path)
        out_dir = self._image_dir(path)
        out_dir.mkdir(parents=True, exist_ok=True)

        pages: list[Page] = []
        with fitz.open(path) as pdf:
            for idx, page in enumerate(pdf):
                page_no = idx + 1
                img_path = out_dir / f"page_{page_no:04d}.png"
                if not img_path.is_file():
                    pix = page.get_pixmap(dpi=self.dpi, alpha=False)
                    pix.save(str(img_path))
                raw_text = (page.get_text("text") or "").replace("\x00", "")
                pages.append(
                    Page(
                        page_no=page_no,
                        text="",  # P3 不以解析文本作为主内容，保持视觉管线纯粹性
                        image_path=str(img_path),
                        meta={
                            "text_proxy": raw_text,
                            "dpi": self.dpi,
                        },
                    )
                )
        return Document(
            doc_id=path.name,
            source_path=str(path),
            pages=pages,
            meta={"parser_backend": "page_image", "dpi": self.dpi},
        )
