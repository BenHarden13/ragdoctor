"""页面级自适应多模态路由解析器与配套智能切块器（P4 smart 处方管线）。

设计动机（解决 P2 扫描件盲区与 P3 全量渲染高成本的两难）：
1. 真实企业文档库往往是「80% 原生电子文本/报表 + 20% 红头盖章扫描页/光栅公式页」的混合体；
2. ``SmartPageRouterParser`` 逐页检测物理信号：
   - 普通有字正文与多栏矢量表格页（``route="text_struct"``）：直接走零 GPU 成本的
     ``PyMuPDFStructParser`` 恢复 ``列 | 值`` 结构与章节标题，不渲染 PNG；
   - 无文本层扫描页（``non_ws_chars < min_text_chars``，``route="scan_visual"``）：按需渲染
     150dpi PNG 落盘缓存，进入视觉通道；
   - 图文混合/光栅公式框页（``non_ws_chars >= min_text_chars`` 且含显著嵌入光栅图，
     ``route="hybrid_visual"``）：同时保留 ``Page.text``（供零成本向量/BM25 召回）与
     ``Page.image_path``（命中后触发生成器自动升级 VLM 看图读公式）；
3. ``SmartHybridChunker`` 按页路由类型协同切块：
   - ``text_struct`` 连续页段委托 ``ByHeadingChunker`` 按标题层级切分，保住表头与章节锚点；
   - ``scan_visual`` / ``hybrid_visual`` 页面生成单页视觉 ``Chunk``，避免 ``ByHeadingChunker``
     因扫描页无文本而静默丢页（``parse_loss = 0``）。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from ragdoctor.chunkers.by_heading import ByHeadingChunker
from ragdoctor.core.cache import resolve_cache_dir
from ragdoctor.core.schema import Chunk, Document, Page
from ragdoctor.parsers.pymupdf_struct import PyMuPDFStructParser


def _file_sha16(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()[:16]


class _CharOffsetTokenizer:
    """离线兜底字符级分词计数器，避免无网络缓存环境下阻塞在远端下载。"""

    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        return [(i, i + 1) for i in range(len(text))]


def _resolve_tokenizer(tokenizer: Any) -> Any:
    if tokenizer is not None and hasattr(tokenizer, "encode_offsets"):
        return tokenizer
    model_name = tokenizer if isinstance(tokenizer, str) and tokenizer.strip() else None
    try:
        from ragdoctor.chunkers.tokenizer import (
            DEFAULT_TOKENIZER,
            load_tokenizer,
            tokenizer_asset_path,
        )

        target = model_name or DEFAULT_TOKENIZER
        if tokenizer_asset_path(target).is_file():
            return load_tokenizer(target)
    except Exception:
        pass
    return _CharOffsetTokenizer()


class SmartPageRouterParser:
    """按单页物理特征（有效字符数 + 嵌入光栅图像尺寸）自动分流结构化文本与页面视觉渲染。"""

    def __init__(
        self,
        *,
        dpi: int = 150,
        min_text_chars: int = 40,
        route_image_pages: bool = True,
        min_image_width: int = 120,
        min_image_height: int = 36,
        detect_tables: bool = True,
        detect_headings: bool = True,
        cache_dir: str | Path | None = None,
    ) -> None:
        if dpi < 36 or dpi > 600:
            raise ValueError(f"dpi 必须在 [36, 600] 范围内，得到 {dpi}")
        if min_text_chars < 0:
            raise ValueError(f"min_text_chars 不能为负数，得到 {min_text_chars}")
        if min_image_width < 1 or min_image_height < 1:
            raise ValueError(
                f"图像尺寸阈值必须为正数，得到 ({min_image_width}, {min_image_height})"
            )
        self.dpi = dpi
        self.min_text_chars = min_text_chars
        self.route_image_pages = route_image_pages
        self.min_image_width = min_image_width
        self.min_image_height = min_image_height
        self.detect_tables = detect_tables
        self.detect_headings = detect_headings
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._struct_parser = PyMuPDFStructParser(
            detect_tables=detect_tables,
            detect_headings=detect_headings,
        )

    def _image_dir(self, pdf_path: Path, sha16: str) -> Path:
        root = self.cache_dir or Path(resolve_cache_dir())
        return root / "page_images" / f"{sha16}_dpi{self.dpi}"

    def _has_significant_raster_image(self, pdf_page: fitz.Page) -> tuple[int, bool]:
        images = pdf_page.get_images(full=True)
        n_images = len(images)
        if not self.route_image_pages or n_images == 0:
            return n_images, False
        for img in images:
            width = int(img[2]) if len(img) > 2 and img[2] is not None else 0
            height = int(img[3]) if len(img) > 3 and img[3] is not None else 0
            if width >= self.min_image_width and height >= self.min_image_height:
                return n_images, True
        return n_images, False

    def parse(self, path: str | Path) -> Document:
        path = Path(path)
        struct_doc = self._struct_parser.parse(path)

        pages: list[Page] = []
        text_pages = 0
        visual_pages = 0
        scan_pages = 0
        hybrid_pages = 0
        out_dir: Path | None = None
        sha16: str | None = None

        with fitz.open(path) as pdf:
            for idx, pdf_page in enumerate(pdf):
                page_no = idx + 1
                struct_text = (
                    struct_doc.pages[idx].text if idx < len(struct_doc.pages) else ""
                )
                raw_text = (pdf_page.get_text("text") or "").replace("\x00", "").strip()
                non_ws_chars = len(re.sub(r"\s+", "", struct_text))
                n_images, has_sig_image = self._has_significant_raster_image(pdf_page)

                is_scan = non_ws_chars < self.min_text_chars
                needs_visual = is_scan or has_sig_image

                if needs_visual:
                    if out_dir is None:
                        sha16 = _file_sha16(path)
                        out_dir = self._image_dir(path, sha16)
                        out_dir.mkdir(parents=True, exist_ok=True)
                    img_path = out_dir / f"page_{page_no:04d}.png"
                    if not img_path.is_file():
                        pix = pdf_page.get_pixmap(dpi=self.dpi, alpha=False)
                        pix.save(str(img_path))

                    visual_pages += 1
                    if is_scan:
                        scan_pages += 1
                        pages.append(
                            Page(
                                page_no=page_no,
                                text="",
                                image_path=str(img_path),
                                meta={
                                    "route": "scan_visual",
                                    "text_proxy": raw_text,
                                    "dpi": self.dpi,
                                    "non_ws_chars": non_ws_chars,
                                    "n_images": n_images,
                                },
                            )
                        )
                    else:
                        hybrid_pages += 1
                        pages.append(
                            Page(
                                page_no=page_no,
                                text=struct_text,
                                image_path=str(img_path),
                                meta={
                                    "route": "hybrid_visual",
                                    "text_proxy": struct_text,
                                    "dpi": self.dpi,
                                    "non_ws_chars": non_ws_chars,
                                    "n_images": n_images,
                                },
                            )
                        )
                else:
                    text_pages += 1
                    pages.append(
                        Page(
                            page_no=page_no,
                            text=struct_text,
                            image_path=None,
                            meta={
                                "route": "text_struct",
                                "non_ws_chars": non_ws_chars,
                                "n_images": n_images,
                            },
                        )
                    )

        return Document(
            doc_id=path.name,
            source_path=str(path),
            pages=pages,
            meta={
                "parser_backend": "smart_hybrid",
                "dpi": self.dpi,
                "text_pages": text_pages,
                "visual_pages": visual_pages,
                "scan_pages": scan_pages,
                "hybrid_pages": hybrid_pages,
            },
        )


class SmartHybridChunker:
    """与 ``SmartPageRouterParser`` 配套的页面路由感知切块器。

    - 连续的 ``text_struct`` 页面通过 ``ByHeadingChunker`` 按章节与表格结构切分；
    - ``scan_visual`` 与 ``hybrid_visual`` 页面各自独立成单页视觉 ``Chunk``：
      * ``hybrid_visual`` 保留 ``struct_page.text`` 供稠密/BM25 双路检索直接命中（零 VLM 索引成本），
        同时携带 ``image_path`` 供生成阶段自动升级 VLM 看图识公式；
      * ``scan_visual`` 保持 ``Chunk.text = ""`` 并携带 ``image_path``，由下游
        ``HybridMultimodalEmbedder`` 按需转写视觉摘要并向量化。
    """

    def __init__(
        self,
        tokenizer: Any = None,
        *,
        max_tokens: int = 512,
        min_tokens: int = 32,
        image_tokens_estimate: int = 768,
    ) -> None:
        if max_tokens < 1:
            raise ValueError(f"max_tokens 必须为正数，得到 {max_tokens}")
        if min_tokens < 1 or min_tokens > max_tokens:
            raise ValueError(
                f"min_tokens 必须满足 1 <= min_tokens <= max_tokens，得到 {min_tokens}"
            )
        if image_tokens_estimate < 1:
            raise ValueError(
                f"image_tokens_estimate 必须为正数，得到 {image_tokens_estimate}"
            )
        self.tokenizer = _resolve_tokenizer(tokenizer)
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.image_tokens_estimate = image_tokens_estimate
        self._heading_chunker = ByHeadingChunker(
            tokenizer=self.tokenizer,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
        )

    def _infer_route(self, page: Page) -> str:
        explicit = str(page.meta.get("route") or "").strip()
        if explicit in ("text_struct", "scan_visual", "hybrid_visual"):
            return explicit
        if page.image_path:
            return "hybrid_visual" if page.text.strip() else "scan_visual"
        return "text_struct"

    def chunk(self, doc: Document) -> list[Chunk]:
        raw_chunks: list[Chunk] = []
        text_run: list[Page] = []

        def flush_text_run() -> None:
            nonlocal text_run
            if not text_run:
                return
            sub_doc = Document(
                doc_id=doc.doc_id,
                source_path=doc.source_path,
                pages=text_run,
                meta=dict(doc.meta),
            )
            for c in self._heading_chunker.chunk(sub_doc):
                c.meta = {**c.meta, "route": "text_struct"}
                raw_chunks.append(c)
            text_run = []

        for page in doc.pages:
            route = self._infer_route(page)
            if route == "text_struct":
                if page.text.strip():
                    text_run.append(page)
                continue

            flush_text_run()
            if not (page.image_path or page.text.strip()):
                continue

            chunk_text = page.text if route == "hybrid_visual" else ""
            raw_proxy = str(page.meta.get("text_proxy", page.text or ""))
            dpi = page.meta.get("dpi", doc.meta.get("dpi", 150))
            est_tokens = (
                max(1, len(self.tokenizer.encode_offsets(chunk_text)))
                if chunk_text.strip()
                else self.image_tokens_estimate
            )
            raw_chunks.append(
                Chunk(
                    chunk_id="",
                    doc_id=doc.doc_id,
                    text=chunk_text,
                    pages=[page.page_no],
                    image_path=page.image_path,
                    token_count=est_tokens,
                    meta={
                        **page.meta,
                        "route": route,
                        "text_proxy": raw_proxy,
                        "dpi": dpi,
                    },
                )
            )

        flush_text_run()

        final_chunks: list[Chunk] = []
        for idx, c in enumerate(raw_chunks):
            final_chunks.append(
                c.model_copy(update={"chunk_id": f"{doc.doc_id}::c{idx:04d}"})
            )
        return final_chunks
