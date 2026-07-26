"""核心数据模型。

页码约定（全项目统一，SPEC §3.1）：``page_no`` 从 1 开始计数，与 PDF
阅读器显示页码及 qa.jsonl 中 ``evidence.page`` 一致。PyMuPDF 等 0-based
库的页索引必须在 parser 内部完成 +1 转换，schema 层不接受 0 页码。

页对齐是本项目的核心方法论：文本管线检索 chunk、视觉管线检索整页图片，
两者统一映射为「(doc, page) 集合」后才能共享同一套检索指标。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field


class Page(BaseModel):
    """一页文档的解析结果。"""

    page_no: int = Field(ge=1, description="页码，1-based")
    text: str = ""


class Document(BaseModel):
    """一份源文档（v1 只有 PDF）。"""

    doc_id: str = Field(description="文档标识，默认取文件名（含扩展名），与 evidence.doc 对齐")
    source_path: str = Field(description="源文件路径")
    pages: list[Page] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

    @property
    def num_pages(self) -> int:
        return len(self.pages)


class Chunk(BaseModel):
    """一个检索单元。滑窗切块可能跨页，故来源页码是列表。"""

    chunk_id: str
    doc_id: str
    text: str
    pages: list[Annotated[int, Field(ge=1)]] = Field(
        min_length=1, description="覆盖的来源页码（1-based），顺序由 chunker 决定"
    )
    token_count: int | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class Evidence(BaseModel):
    """一条出处：某文档的某一页。frozen 使其可哈希，方便做页集合运算。"""

    model_config = ConfigDict(frozen=True)

    doc: str
    page: int = Field(ge=1)


class Query(BaseModel):
    """qa.jsonl 中的一条问题（SPEC §1.2）。

    meta.type 取值 text/table/scan/formula，用于分域出报告；
    合成数据必须带 meta.synthetic=true。
    """

    qid: str
    question: str
    reference_answer: str | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """一条检索命中。"""

    chunk: Chunk
    score: float
    rank: int = Field(ge=1, description="排名，1-based")


class RetrievalResult(BaseModel):
    """一次查询的检索结果。"""

    qid: str
    hits: list[RetrievedChunk] = Field(default_factory=list)

    def page_hits(self) -> list[Evidence]:
        """把 chunk 级命中统一映射为页级命中（SPEC §3.1 的核心决定）。

        按 hit 排名顺序展开每个 chunk 覆盖的页，去重并保留首次出现的
        顺序——得到一个「有序页集合」，可直接与 gold evidence 对比算
        Page-Recall@k / MRR / nDCG。
        """
        seen: set[Evidence] = set()
        ordered: list[Evidence] = []
        for hit in sorted(self.hits, key=lambda h: h.rank):
            for page_no in hit.chunk.pages:
                ev = Evidence(doc=hit.chunk.doc_id, page=page_no)
                if ev not in seen:
                    seen.add(ev)
                    ordered.append(ev)
        return ordered


class TokenUsage(BaseModel):
    """某一阶段对某个模型的 token 消耗。"""

    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class RunRecord(BaseModel):
    """一次「单条问题 × 单条管线」的完整运行档案。

    逐条落盘为 JSONL，是 M2 评测层（judge / 指标 / 成本）和 badcase
    分析的唯一数据来源，也保证结果可复现。
    """

    qid: str
    pipeline: str
    question: str
    answer: str
    retrieval: RetrievalResult
    usage: dict[str, TokenUsage] = Field(
        default_factory=dict, description="阶段名 -> token 消耗，如 embed_query / generate"
    )
    cost_rmb: float = 0.0
    latency_ms: dict[str, float] = Field(
        default_factory=dict, description="阶段名 -> 耗时毫秒，如 retrieve / generate"
    )
    created_at: str = Field(default="", description="ISO 8601 时间戳，由调用方填写")
    meta: dict[str, Any] = Field(default_factory=dict)


def load_qa(path: str | Path) -> list[Query]:
    """读取 qa.jsonl，每行一条 Query；空行跳过，坏行报错并带行号。

    用 utf-8-sig 打开：中文 Windows 编辑器（记事本/WPS/Excel 另存）常给
    文件带 UTF-8 BOM，utf-8-sig 对无 BOM 文件行为与 utf-8 完全一致。
    """
    queries: list[Query] = []
    with open(path, encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                queries.append(Query.model_validate(json.loads(line)))
            except Exception as e:
                raise ValueError(f"{path} 第 {lineno} 行不是合法的 QA 记录: {e}") from e
    return queries
