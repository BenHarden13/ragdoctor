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
    """一页文档的解析结果。文本管线填 text，视觉管线填 image_path。"""

    page_no: int = Field(ge=1, description="页码，1-based")
    text: str = ""
    image_path: str | None = Field(default=None, description="整页渲染图片路径（P3 视觉管线）")
    meta: dict[str, Any] = Field(default_factory=dict)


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
    """一个检索单元。滑窗切块可能跨页，故来源页码是列表；视觉管线以单页图片为单元。"""

    chunk_id: str
    doc_id: str
    text: str = ""
    pages: list[Annotated[int, Field(ge=1)]] = Field(
        min_length=1, description="覆盖的来源页码（1-based），顺序由 chunker 决定"
    )
    image_path: str | None = Field(default=None, description="页级图片路径（P3 视觉管线）")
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
    """某一阶段对某个模型的 token 消耗。

    口径（M2 起，两种「缓存」必须分清，否则成本表会一片 0）：
    - prompt_tokens / completion_tokens 是**冷启动口径**：本项目 DiskCache 命中时也填
      归档的原始值，用 requests == 0 表示「本次一分钱没花」。这样重跑评测时成本表
      仍然显示「这条管线要花多少钱」——那才是选型要看的数字。
    - cached_tokens 是 provider 端前缀缓存命中的输入 token：打折但仍要付钱，
      与本地 DiskCache 命中完全是两件事。
    """

    model: str = ""
    provider: str = Field(default="", description="价格表 key = provider:model")
    prompt_tokens: int = Field(default=0, description="provider 口径，含 cached_tokens")
    completion_tokens: int = 0
    cached_tokens: int = Field(default=0, description="命中 provider 前缀缓存的输入 token")
    cache_write_tokens: int = Field(default=0, description="显式缓存创建的 token")
    requests: int = Field(default=0, description="真实计费请求数；0 表示本地缓存命中")
    attempts: int = Field(default=0, description="含重试的尝试次数")
    billed_prompt_tokens: int | None = Field(
        default=None, description="部分命中本地缓存时（如 embedding 批级）真实计费的输入 token"
    )
    billed_completion_tokens: int | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def billed_tokens(self) -> tuple[int, int]:
        """真实账单口径的 (输入, 输出) token。requests==0 即整段命中本地缓存，不花钱。"""
        if self.requests == 0:
            return (0, 0)
        prompt = self.prompt_tokens if self.billed_prompt_tokens is None else self.billed_prompt_tokens
        completion = (
            self.completion_tokens
            if self.billed_completion_tokens is None
            else self.billed_completion_tokens
        )
        return (prompt, completion)

    @property
    def price_key(self) -> str:
        """价格表查询键。同名模型在不同 provider 上价格能差几倍，必须带前缀。"""
        return f"{self.provider}:{self.model}" if self.provider else self.model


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
    cost_rmb: float = Field(default=0.0, description="标准成本：list 价 + 冷启动口径")
    cost_billed_rmb: float = Field(default=0.0, description="本次真实账单（缓存命中为 0）")
    cost_spec_version: str = ""
    latency_ms: dict[str, float] = Field(
        default_factory=dict, description="阶段名 -> 耗时毫秒，如 retrieve / generate"
    )
    created_at: str = Field(default="", description="ISO 8601 时间戳，由调用方填写")
    error: str | None = Field(
        default=None,
        description="该题该管线的失败原因（如 ApiError）。None = 成功；"
        "失败题照样落一行 JSONL——汇总时剔除分子分母、表脚注报失败数，而不是让整轮中断",
    )
    meta: dict[str, Any] = Field(default_factory=dict)


class DocStat(BaseModel):
    """索引阶段的单份文档统计。sha256 让第三方能确认复算用的是同一批文档。"""

    doc_id: str
    pages: int = Field(description="物理页数，每千页成本的分母")
    pages_with_text: int = Field(description="解析出正文的页数；与 pages 的差就是扫描页")
    indexed_pages: list[int] = Field(
        default_factory=list,
        description="实际进入检索索引的 1-based 页码集合（精确归因 parse_loss，避免前 N 页近似）",
    )
    chunks: int = 0
    chunk_tokens: int = 0
    sha256: str = ""
    bytes: int = 0
    meta: dict[str, Any] = Field(default_factory=dict)


class IndexRecord(BaseModel):
    """一次索引的完整档案，落盘 runs/<exp>/index.json。

    存在的理由是「每千页成本」这个卖点（SPEC §3.2）：Pipeline.index() 原来把 Document
    用完即弃，页数根本没留下来。另外分阶段延迟能讲出「P2 的时间全花在 MinerU 解析上」
    这种故事，而单一 elapsed_ms 讲不了。
    """

    pipeline: str
    docs: list[DocStat] = Field(default_factory=list)
    total_pages: int = 0
    total_pages_with_text: int = 0
    total_chunks: int = 0
    total_chunk_tokens: int = 0
    usage: dict[str, TokenUsage] = Field(default_factory=dict)
    compute: dict[str, float] = Field(
        default_factory=dict, description="非 token 计价资源，如 {'gpu_hours': 0.7}"
    )
    cost_rmb: float = 0.0
    cost_billed_rmb: float = 0.0
    cost_per_1k_pages_rmb: float = 0.0
    latency_ms: dict[str, float] = Field(default_factory=dict)
    cache: dict[str, int] = Field(
        default_factory=dict, description="缓存命中统计；全命中时延迟极短，不记会看不出原因"
    )
    embedding_model: str = ""
    embedding_dim: int = 0
    skipped_docs: list[str] = Field(default_factory=list, description="加密或损坏的 PDF")
    created_at: str = ""
    cost_spec_version: str = ""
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
