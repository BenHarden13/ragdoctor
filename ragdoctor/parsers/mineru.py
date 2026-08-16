"""MinerU 解析器（P2 strong：保留表格结构的解析，SPEC §2）。

与 PyMuPDF 纯文本抽取的差别：MinerU 用版面模型识别表格/标题/公式，
产出结构化 content_list（每项带 page_idx）。本模块分两层：

1. ``parse_content_list`` 纯函数——content_list 条目 → Document。页数以 PDF
   物理页数为准（用 fitz 直读，不依赖 MinerU 是否漏了末尾空页），文本按
   page_idx 回填；
2. ``MinerUParser.parse``——确保 content_list 存在（有缓存直接读，没有则调
   mineru CLI），再走纯函数。mineru 是**可选依赖**（torch 全家桶很重），
   没装时给出明确指引而不是 ImportError 裸 traceback。

表格条目（table_body 是 HTML）转成 ``单元格 | 单元格`` 的行文本：数字与
列-值对应关系是表格题的命根子，纯文本抽取在这一步就已经断了（examples
第 2 页实测：同比变动的 +12.4% 被换行甩到下一行）。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import fitz  # PyMuPDF，只用来数物理页

from ragdoctor.core.schema import Document, Page

_TAG_RE = re.compile(r"</?(?:tr|td|th|table|tbody|thead|html|body)[^>]*>", re.I)
_ROW_SPLIT_RE = re.compile(r"</tr\s*>", re.I)


def html_table_to_text(html: str) -> str:
    """HTML 表格 → 每行「单元格 | 单元格」的纯文本。

    保留数字与单位的原样（jieba 能把「12.4%」完整保留成 token，前提是我们
    没在解析层把它切碎）；空白归一化交给检索层的分词器，这里只做结构展开。
    """
    rows = _ROW_SPLIT_RE.split(html)
    lines: list[str] = []
    for row in rows:
        cells = [c.strip() for c in _TAG_RE.split(row)]
        cells = [unicodedata.normalize("NFKC", c) for c in cells if c.strip()]
        if cells:
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def parse_content_list(doc_id: str, items: list[dict], *, num_pages: int) -> Document:
    """content_list 条目 → Document。纯函数，单测主战场。

    标题写成 Markdown 井号前缀（text_level 1→#），by_heading 切块器靠它识别
    章节边界——解析层与切块层的契约固定在这一个约定上。
    """
    page_texts: dict[int, list[str]] = {}
    for item in items:
        page_idx = int(item.get("page_idx", 0))
        kind = str(item.get("type", "text"))
        if kind == "table":
            body = item.get("table_body") or ""
            text = html_table_to_text(str(body)) if "<" in body else str(body)
            caption = item.get("table_caption") or []
            if caption:
                text = "".join(str(c) for c in caption) + "\n" + text
        elif kind in ("image", "figure"):
            caption = item.get("img_caption") or item.get("image_caption") or []
            text = "".join(str(c) for c in caption)
        else:  # text / title / equation / 其它一律按文本走
            text = str(item.get("text") or "")
            if kind == "title":
                level = int(item.get("text_level") or 1)
                text = "#" * max(1, min(6, level)) + " " + text
        if not text.strip():
            continue
        page_texts.setdefault(page_idx, []).append(text)
    pages = [
        Page(page_no=idx + 1, text="\n".join(page_texts.get(idx, [])))
        for idx in range(num_pages)
    ]
    return Document(doc_id=doc_id, source_path=f"mineru://{doc_id}", pages=pages)


class MinerUParser:
    """content_list 有缓存读缓存，没有则调 mineru CLI（可选依赖）。"""

    def __init__(self, work_dir: str | Path | None = None, *, timeout: float = 1800.0) -> None:
        self.work_dir = Path(work_dir) if work_dir else None
        self.timeout = timeout

    def parse(self, path: str | Path) -> Document:
        path = Path(path)
        num_pages = fitz.open(path).page_count
        items = self._load_content_list(path)
        return parse_content_list(path.name, items, num_pages=num_pages)

    def _load_content_list(self, pdf: Path) -> list[dict]:
        cached = self._find_cached(pdf)
        if cached is not None:
            return json.loads(cached.read_text(encoding="utf-8"))
        return self._run_mineru(pdf)

    def _find_cached(self, pdf: Path) -> Path | None:
        """缓存布局 <work_dir>/<stem>/**/content_list.json——与 CLI 输出布局兼容，
        用户手动预跑 mineru 后把 work_dir 指过去即可复用。"""
        if self.work_dir is None:
            return None
        stem = pdf.stem
        for pattern in (f"{stem}/**/content_list.json", f"{stem}*/**/content_list.json"):
            hits = sorted(self.work_dir.glob(pattern))
            if hits:
                return hits[0]
        direct = self.work_dir / "content_list.json"
        return direct if direct.is_file() else None

    def _run_mineru(self, pdf: Path) -> list[dict]:
        binary = shutil.which("mineru")
        if binary is None:
            raise RuntimeError(
                "未找到 mineru 可执行文件。MinerU 是 P2 的可选依赖（torch 全家桶较重），"
                "安装方式：uv pip install mineru，或先在别的环境预跑 "
                "`mineru -p 文档.pdf -o 输出目录`，再把 work_dir 参数指向该输出目录"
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
                f"mineru 跑完了但在 {out_dir} 下没找到 content_list.json"
                f"（看到: {produced}）——版本输出布局可能变了，请手动预跑并把 "
                "work_dir 指向输出目录"
            )
        return json.loads(found.read_text(encoding="utf-8"))
