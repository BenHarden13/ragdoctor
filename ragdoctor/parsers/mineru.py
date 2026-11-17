"""MinerU 解析器（P2 strong：保留表格/公式/章节结构的解析，SPEC §2）。

与 PyMuPDF 纯文本抽取的差别：MinerU 用版面模型识别表格/标题/公式/列表，产出结构化
``*_content_list.json``（每项带 0-based ``page_idx``）。本模块对齐 MinerU 2.5 ~ 4.x 全系列产物：

1. ``parse_content_list`` 纯函数——content_list 条目 → Document：
   - ``table``：``table_body`` HTML 转成 ``单元格 | 单元格`` 行文本，附带 ``table_caption`` / ``table_footnote``；
   - ``title``：按 ``text_level`` 冠以 ``#``~``######`` Markdown 标题前缀，与 ``by_heading`` 切块器契约对齐；
   - ``interline_equation`` / ``equation``：兼容 ``text`` 与 ``latex`` 字段，包裹 ``$$ ... $$``；
   - ``list``：兼容顶层 ``text``、2.x 的 ``list_items`` 数组以及 3.x/4.x 嵌套 ``blocks`` 结构；
   - ``code`` / ``code_body``：兼容 ``text`` 与 ``code_body`` 字段；
   - 物理页数以 PDF 实测页数为准（fitz 直读），不依赖 MinerU 是否略过末尾空白/纯图页。
2. ``MinerUParser.parse``：
   - 缓存发现同时支持 ``{stem}_content_list.json``（真实 CLI 默认命名）、``content_list.json``
     以及新版 ``*_content_list_v2.json``；
   - ``mineru`` CLI 未安装时，若显式配置 ``fallback="pymupdf_struct"``（内置 ``strong.yaml`` 默认开启），
     自动降级到零重依赖的 ``PyMuPDFStructParser`` 并在 ``Document.meta["parser_backend"]`` 如实记录；
     未配置 ``fallback`` 时抛出带明确安装/预跑指引的 ``RuntimeError``。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF，用来数物理页及可选结构化回退

from ragdoctor.core.schema import Document, Page

_TAG_RE = re.compile(r"</?(?:tr|td|th|table|tbody|thead|html|body)[^>]*>", re.I)
_ROW_SPLIT_RE = re.compile(r"</tr\s*>", re.I)


def html_table_to_text(html: str) -> str:
    """HTML 表格 → 每行「单元格 | 单元格」的纯文本。"""
    rows = _ROW_SPLIT_RE.split(html)
    lines: list[str] = []
    for row in rows:
        cells = [c.strip() for c in _TAG_RE.split(row)]
        cells = [re.sub(r"\s+", " ", unicodedata.normalize("NFKC", c)).strip() for c in cells if c.strip()]
        if cells:
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _extract_nested_blocks_text(blocks: list[dict[str, Any]]) -> str:
    """从 MinerU 3.x/4.x 嵌套 blocks -> lines -> spans 树中提取列表/代码文本。"""
    out: list[str] = []
    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        direct = str(blk.get("text") or "").strip()
        if direct:
            out.append(direct)
            continue
        line_parts: list[str] = []
        for line in blk.get("lines") or []:
            if not isinstance(line, dict):
                continue
            spans = line.get("spans") or []
            span_txt = "".join(str(s.get("content") or s.get("text") or "") for s in spans if isinstance(s, dict))
            if span_txt.strip():
                line_parts.append(span_txt.strip())
        if line_parts:
            prefix = "- " if blk.get("type") == "list_item" else ""
            out.append(prefix + " ".join(line_parts))
    return "\n".join(out)


def _normalize_raw_content_list(raw: Any) -> list[dict[str, Any]]:
    """兼容 v1/v2 扁平数组及 v3/v4 content_list_v2 按页分组结构。"""
    if isinstance(raw, list):
        # 若元素本身是单页数组（部分 v2 导出形态为 list[list[dict]]），展开并补齐 page_idx
        if raw and all(isinstance(elem, list) for elem in raw):
            flat: list[dict[str, Any]] = []
            for p_idx, page_items in enumerate(raw):
                for item in page_items:
                    if isinstance(item, dict):
                        flat.append({"page_idx": p_idx, **item})
            return flat
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        if isinstance(raw.get("content_list"), list):
            return _normalize_raw_content_list(raw["content_list"])
        if isinstance(raw.get("pages"), list):
            flat = []
            for p_idx, page_obj in enumerate(raw["pages"]):
                if isinstance(page_obj, dict):
                    p_no = int(page_obj.get("page_idx", p_idx))
                    for item in page_obj.get("blocks") or page_obj.get("items") or []:
                        if isinstance(item, dict):
                            flat.append({"page_idx": p_no, **item})
            return flat
    return []


def parse_content_list(doc_id: str, items: list[dict], *, num_pages: int) -> Document:
    """content_list 条目 → Document。纯函数，单测主战场。"""
    page_texts: dict[int, list[str]] = {}
    for item in items:
        page_idx = int(item.get("page_idx", 0))
        kind = str(item.get("type", "text"))
        if kind == "table":
            body = item.get("table_body") or item.get("text") or ""
            text = html_table_to_text(str(body)) if "<" in str(body) else str(body)
            caption = item.get("table_caption") or []
            footnote = item.get("table_footnote") or []
            if caption:
                cap_str = "".join(str(c) for c in caption) if isinstance(caption, list) else str(caption)
                if cap_str.strip():
                    text = cap_str.strip() + "\n" + text
            if footnote:
                fn_str = "".join(str(c) for c in footnote) if isinstance(footnote, list) else str(footnote)
                if fn_str.strip():
                    text = text + "\n" + fn_str.strip()
        elif kind in ("image", "figure"):
            caption = item.get("img_caption") or item.get("image_caption") or []
            text = "".join(str(c) for c in caption) if isinstance(caption, list) else str(caption)
        elif kind in ("interline_equation", "equation"):
            formula = str(item.get("text") or item.get("latex") or "").strip()
            if formula and not formula.startswith("$$"):
                text = f"$$\n{formula}\n$$"
            else:
                text = formula
        elif kind == "list":
            text = str(item.get("text") or "").strip()
            if not text and isinstance(item.get("list_items"), list):
                text = "\n".join(f"- {str(x).strip()}" for x in item["list_items"] if str(x).strip())
            if not text and isinstance(item.get("blocks"), list):
                text = _extract_nested_blocks_text(item["blocks"])
        elif kind in ("code", "code_body"):
            code = str(item.get("text") or item.get("code_body") or "").strip()
            text = f"```\n{code}\n```" if code and not code.startswith("```") else code
        else:
            text = str(item.get("text") or "")
            if kind == "title":
                level = int(item.get("text_level") or 1)
                text = "#" * max(1, min(6, level)) + " " + text.lstrip("#").strip()
        if not text.strip():
            continue
        page_texts.setdefault(page_idx, []).append(text)
    pages = [
        Page(page_no=idx + 1, text="\n".join(page_texts.get(idx, [])))
        for idx in range(num_pages)
    ]
    return Document(
        doc_id=doc_id,
        source_path=f"mineru://{doc_id}",
        pages=pages,
        meta={"parser_backend": "mineru"},
    )


class MinerUParser:
    """content_list 有缓存读缓存，没有则调 mineru CLI；支持可选轻量结构化回退。"""

    def __init__(
        self,
        work_dir: str | Path | None = None,
        *,
        timeout: float = 1800.0,
        fallback: str | None = None,
    ) -> None:
        if fallback not in (None, "pymupdf_struct"):
            raise ValueError(f"未知的 MinerU fallback '{fallback}'，可选: None / 'pymupdf_struct'")
        self.work_dir = Path(work_dir) if work_dir else None
        self.timeout = timeout
        self.fallback = fallback

    def parse(self, path: str | Path) -> Document:
        path = Path(path)
        cached = self._find_cached(path)
        if cached is not None:
            num_pages = fitz.open(path).page_count
            raw = json.loads(cached.read_text(encoding="utf-8"))
            return parse_content_list(path.name, _normalize_raw_content_list(raw), num_pages=num_pages)

        if shutil.which("mineru") is None and self.fallback == "pymupdf_struct":
            from ragdoctor.parsers.pymupdf_struct import PyMuPDFStructParser

            doc = PyMuPDFStructParser().parse(path)
            doc.meta["parser_backend"] = "pymupdf_struct(mineru_fallback)"
            return doc

        items = self._load_content_list(path)
        num_pages = fitz.open(path).page_count
        return parse_content_list(path.name, items, num_pages=num_pages)

    def _load_content_list(self, pdf: Path) -> list[dict]:
        cached = self._find_cached(pdf)
        if cached is not None:
            raw = json.loads(cached.read_text(encoding="utf-8"))
            return _normalize_raw_content_list(raw)
        return self._run_mineru(pdf)

    def _find_cached(self, pdf: Path) -> Path | None:
        """兼容真实 MinerU 2.5~4.x 的多种输出布局：
        - <work_dir>/<stem>/**/<stem>_content_list.json（CLI 标准输出）
        - <work_dir>/<stem>/**/content_list.json（手工归档或旧布局）
        - <work_dir>/<stem>_content_list.json / content_list.json（扁平目录）
        - <work_dir>/<stem>/**/*content_list_v2.json（3.x/4.x 新格式兜底）
        """
        if self.work_dir is None or not self.work_dir.exists():
            return None
        stem = pdf.stem
        patterns = (
            f"{stem}/**/{stem}_content_list.json",
            f"{stem}/**/content_list.json",
            f"{stem}*/**/*content_list.json",
            f"{stem}_content_list.json",
            f"{stem}/**/*content_list_v2.json",
            f"{stem}_content_list_v2.json",
        )
        for pattern in patterns:
            hits = sorted(self.work_dir.glob(pattern))
            # 优先非 v2 扁平文件，保证稳定性
            v1_hits = [h for h in hits if not h.name.endswith("_v2.json") and h.is_file()]
            if v1_hits:
                return v1_hits[0]
            v2_hits = [h for h in hits if h.is_file()]
            if v2_hits:
                return v2_hits[0]
        direct = self.work_dir / "content_list.json"
        return direct if direct.is_file() else None

    def _run_mineru(self, pdf: Path) -> list[dict]:
        binary = shutil.which("mineru")
        if binary is None:
            raise RuntimeError(
                "未找到 mineru 可执行文件。MinerU 是 P2 的可选依赖（torch 全家桶较重），"
                "安装方式：uv pip install 'mineru[core]'，或先在别的环境预跑 "
                "`mineru -p 文档.pdf -o 输出目录` 并把 work_dir 指向该目录；"
                "也可在配置中设 fallback: pymupdf_struct 使用内置零依赖结构化解析。"
            )
        out_dir = self.work_dir or (pdf.parent / ".ragdoctor_cache" / "mineru")
        out_dir.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            [binary, "-p", str(pdf), "-o", str(out_dir)],
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"mineru 解析 {pdf.name} 失败（exit {result.returncode}）："
                f"{(result.stderr or result.stdout)[-500:]}"
            )
        found = self._find_cached(pdf)
        if found is None:
            produced = [str(p.relative_to(out_dir)) for p in out_dir.rglob("*")][:10]
            raise RuntimeError(
                f"mineru 跑完了但在 {out_dir} 下没找到 *_content_list.json"
                f"（看到: {produced}）——版本输出布局可能变了，请手动预跑并把 "
                "work_dir 指向输出目录"
            )
        raw = json.loads(found.read_text(encoding="utf-8"))
        return _normalize_raw_content_list(raw)
