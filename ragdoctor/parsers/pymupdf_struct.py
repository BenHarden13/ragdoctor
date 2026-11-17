"""PyMuPDF 结构化解析器（零重依赖的表格 + 标题层级恢复）。

为什么需要它：
1. P1 的 ``PyMuPDFParser`` 用 ``get_text("text")`` 纯文本流抽取，多栏表格的单元格会被拆散换行，
   导致列-值错位，且没有任何 Markdown 标题标记供 ``ByHeadingChunker`` 切分；
2. P2 的 ``MinerUParser`` 效果最好，但本地安装需要数 GB 的 PyTorch + 版面模型权重，克隆仓库想
   5 分钟体验的开发者往往卡在这一步。

本解析器直接调用 PyMuPDF 1.28 内置的 ``page.find_tables()`` 几何表格检测器与字体字号信号：
- 检出的表格还原为 ``列1 | 列2 | ...`` 行文本（单元格内软换行压平为空格，保证同行指标与数值共现）；
- 表格区域之外的正文按字号倍率与中文公文/财报章节正则识别标题，补齐 ``#``~``###`` 前缀；
- 表格块与正文块按页面纵向坐标 ``y0`` 归并，保持自然阅读顺序；
- 页码严格遵守全项目 1-based 契约。
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from pathlib import Path

import fitz  # PyMuPDF

from ragdoctor.core.schema import Document, Page

_H1_RE = re.compile(
    r"^(?:第[零一二三四五六七八九十百\d]+[章节篇部分]\b|[一二三四五六七八九十]+、)"
)
_H2_RE = re.compile(
    r"^(?:（[一二三四五六七八九十\d]+）|\([一二三四五六七八九十\d]+\)|\d+\.\d+(?!\d))"
)


def _clean_cell(cell: object) -> str:
    if cell is None:
        return ""
    text = unicodedata.normalize("NFKC", str(cell))
    return re.sub(r"\s+", " ", text).strip()


def _format_table(rows: list[list[object]]) -> str:
    lines: list[str] = []
    for row in rows:
        cells = [_clean_cell(c) for c in row]
        if any(cells):
            lines.append(" | ".join(c if c else "-" for c in cells))
    return "\n".join(lines)


def _inside_any(bbox: tuple[float, float, float, float], rects: list[fitz.Rect]) -> bool:
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    point = fitz.Point(cx, cy)
    return any(r.contains(point) for r in rects)


def _heading_prefix(text: str, max_size: float, median_size: float) -> str:
    stripped = text.strip()
    if not stripped or stripped.startswith("#") or len(stripped) > 60:
        return ""
    if _H1_RE.match(stripped):
        return "# "
    if _H2_RE.match(stripped):
        return "## "
    if median_size > 0 and max_size >= median_size * 1.22 and len(stripped) <= 42:
        return "# " if max_size >= median_size * 1.4 else "## "
    return ""


class PyMuPDFStructParser:
    """基于 PyMuPDF 几何表格检测与字号层级的轻量结构化解析器。"""

    def __init__(self, *, detect_tables: bool = True, detect_headings: bool = True) -> None:
        self.detect_tables = detect_tables
        self.detect_headings = detect_headings

    def parse(self, path: str | Path) -> Document:
        path = Path(path)
        pages: list[Page] = []
        with fitz.open(path) as pdf:
            for idx, page in enumerate(pdf):
                pages.append(Page(page_no=idx + 1, text=self._parse_page(page)))
        return Document(
            doc_id=path.name,
            source_path=str(path),
            pages=pages,
            meta={"parser_backend": "pymupdf_struct"},
        )

    def _parse_page(self, page: fitz.Page) -> str:
        segments: list[tuple[float, float, str]] = []
        table_rects: list[fitz.Rect] = []

        if self.detect_tables:
            try:
                finder = page.find_tables()
                tables = list(getattr(finder, "tables", []) or [])
            except Exception:
                tables = []
            for tab in tables:
                if getattr(tab, "row_count", 0) < 2 or getattr(tab, "col_count", 0) < 2:
                    continue
                try:
                    extracted = tab.extract()
                except Exception:
                    continue
                formatted = _format_table(extracted)
                if formatted.strip():
                    rect = fitz.Rect(tab.bbox)
                    table_rects.append(rect)
                    segments.append((rect.y0, rect.x0, formatted))

        raw = page.get_text("dict")
        sizes: list[float] = []
        for block in raw.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if str(span.get("text", "")).strip() and span.get("size"):
                        sizes.append(float(span["size"]))
        median_size = statistics.median(sizes) if sizes else 0.0

        for block in raw.get("blocks", []):
            if block.get("type") != 0:
                continue
            lines_out: list[str] = []
            block_y0 = float(block.get("bbox", (0.0, 0.0, 0.0, 0.0))[1])
            block_x0 = float(block.get("bbox", (0.0, 0.0, 0.0, 0.0))[0])
            for line in block.get("lines", []):
                lbbox = tuple(float(v) for v in line.get("bbox", (0.0, 0.0, 0.0, 0.0)))
                if table_rects and _inside_any(lbbox, table_rects):
                    continue
                spans = line.get("spans", [])
                line_text = "".join(str(s.get("text", "")) for s in spans).rstrip()
                if not line_text.strip():
                    continue
                if self.detect_headings:
                    max_sz = max((float(s.get("size", 0.0)) for s in spans), default=0.0)
                    prefix = _heading_prefix(line_text, max_sz, median_size)
                    if prefix:
                        line_text = prefix + line_text.strip()
                lines_out.append(line_text)
            if lines_out:
                segments.append((block_y0, block_x0, "\n".join(lines_out)))

        segments.sort(key=lambda item: (round(item[0], 1), round(item[1], 1)))
        return "\n".join(seg[2] for seg in segments).replace("\x00", "").strip()
