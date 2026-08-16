"""管线组装与运行：注册表实例化组件 + 索引/问答编排（SPEC §2/§5）。

配置层（core.config）只描述「组件名 + 参数」，这里的注册表负责把描述变成
实例——新组件只需在对应注册表加一行，YAML 即可引用，保证可插拔。
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ragdoctor.chunkers.by_heading import ByHeadingChunker
from ragdoctor.chunkers.fixed_window import FixedWindowChunker
from ragdoctor.chunkers.tokenizer import load_tokenizer
from ragdoctor.core.config import ComponentConfig, PipelineConfig
from ragdoctor.core.schema import (
    Chunk,
    DocStat,
    IndexRecord,
    RetrievalResult,
    RunRecord,
)
from ragdoctor.embedders.api_embed import ApiEmbedder
from ragdoctor.generators.deepseek import PROMPT_VERSION, DeepSeekGenerator
from ragdoctor.parsers.mineru import MinerUParser
from ragdoctor.parsers.pymupdf import PyMuPDFParser
from ragdoctor.rerankers.api_rerank import ApiReranker
from ragdoctor.retrievers.bm25 import BM25Retriever
from ragdoctor.retrievers.dense import DenseRetriever
from ragdoctor.retrievers.hybrid_rrf import HybridRRFRetriever


def _sha256_of(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """文件内容哈希。第三方要复算成本，必须能确认用的是同一批文档。"""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def _build_chunker(params: dict[str, Any]) -> FixedWindowChunker:
    params = dict(params)
    # 传 None 让 load_tokenizer 落它自己的默认值，避免两处硬编码模型名
    tokenizer = load_tokenizer(params.pop("tokenizer", None))
    return FixedWindowChunker(tokenizer=tokenizer, **params)


def _build_heading_chunker(params: dict[str, Any]) -> ByHeadingChunker:
    params = dict(params)
    tokenizer = load_tokenizer(params.pop("tokenizer", None))
    return ByHeadingChunker(tokenizer=tokenizer, **params)


# 各类组件的注册表：注册名 -> 工厂（接收 YAML params 字典）
PARSERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "pymupdf": lambda params: PyMuPDFParser(**params),
    "mineru": lambda params: MinerUParser(**params),
}
CHUNKERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "fixed_window": _build_chunker,
    "by_heading": _build_heading_chunker,
}
EMBEDDERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "api_embed": lambda params: ApiEmbedder(**params),
}
RETRIEVERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "dense": lambda params: DenseRetriever(**params),
    "bm25": lambda params: BM25Retriever(**params),
    "hybrid_rrf": lambda params: HybridRRFRetriever(**params),
}
RERANKERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "api_rerank": lambda params: ApiReranker(**params),
}
GENERATORS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "deepseek": lambda params: DeepSeekGenerator(**params),
}


def _build_component(kind: str, registry: dict[str, Callable[[dict[str, Any]], Any]], cfg: ComponentConfig) -> Any:
    if cfg.name not in registry:
        raise ValueError(f"未知的 {kind} 组件 '{cfg.name}'，可选: {sorted(registry)}")
    try:
        return registry[cfg.name](dict(cfg.params))
    except TypeError as e:
        # 工厂用 **params 展开，YAML 参数名写错会落到这里，转成带上下文的友好错误
        raise ValueError(f"{kind} 组件 '{cfg.name}' 的参数不合法: {e}") from e


def build_pipeline(config: PipelineConfig) -> "Pipeline":
    """按配置实例化整条管线。reranker 可为 null（P1）或 api_rerank（P2）。"""
    reranker = (
        _build_component("reranker", RERANKERS, config.reranker) if config.reranker else None
    )
    return Pipeline(
        config=config,
        parser=_build_component("parser", PARSERS, config.parser),
        chunker=_build_component("chunker", CHUNKERS, config.chunker),
        embedder=_build_component("embedder", EMBEDDERS, config.embedder),
        retriever=_build_component("retriever", RETRIEVERS, config.retriever),
        generator=_build_component("generator", GENERATORS, config.generator),
        reranker=reranker,
    )


class Pipeline:
    """一条可运行的管线：先 index() 建库，再 ask() 问答。"""

    def __init__(
        self,
        config: PipelineConfig,
        parser: Any,
        chunker: Any,
        embedder: Any,
        retriever: Any,
        generator: Any,
        reranker: Any = None,
    ) -> None:
        self.config = config
        self.parser = parser
        self.chunker = chunker
        self.embedder = embedder
        self.retriever = retriever
        self.generator = generator
        self.reranker = reranker
        self.chunks: list[Chunk] = []

    async def index(self, docs_dir: str | Path) -> IndexRecord:
        """解析目录下全部 PDF → 切块 → 向量化 → 建索引，返回可落盘的索引档案。

        逐份记录页数（含无正文的扫描页）是「每千页成本」的唯一数据来源（SPEC §3.2），
        分阶段计时则是为了讲清「P2 的时间都花在 MinerU 解析上」这类结论——单一
        总耗时讲不了这个故事。
        """
        docs_dir = Path(docs_dir)
        pdf_paths = sorted(docs_dir.glob("*.pdf"))
        if not pdf_paths:
            raise FileNotFoundError(f"目录 {docs_dir} 下没有 PDF 文件（v1 只支持 PDF）")

        t0 = time.perf_counter()
        chunks: list[Chunk] = []
        doc_stats: list[DocStat] = []
        skipped: list[str] = []
        parse_ms = chunk_ms = 0.0

        for path in pdf_paths:
            t_parse = time.perf_counter()
            try:
                doc = self.parser.parse(path)
            except Exception as e:  # 加密/损坏 PDF 不该中断整轮索引
                skipped.append(f"{path.name}: {type(e).__name__}: {e}")
                continue
            t_chunk = time.perf_counter()
            parse_ms += (t_chunk - t_parse) * 1000
            doc_chunks = self.chunker.chunk(doc)
            chunk_ms += (time.perf_counter() - t_chunk) * 1000
            chunks.extend(doc_chunks)
            doc_stats.append(
                DocStat(
                    doc_id=doc.doc_id,
                    pages=doc.num_pages,
                    pages_with_text=sum(1 for p in doc.pages if p.text.strip()),
                    chunks=len(doc_chunks),
                    chunk_tokens=sum(c.token_count or 0 for c in doc_chunks),
                    sha256=_sha256_of(path),
                    bytes=path.stat().st_size,
                )
            )

        if not chunks:
            raise ValueError(
                f"{len(pdf_paths)} 份 PDF 未解析出任何文本块"
                f"（可能是扫描件——P1 不支持，等 P3 视觉管线）"
            )

        t_embed = time.perf_counter()
        vectors, embed_usage = await self.embedder.embed_texts([c.text for c in chunks])
        t_build = time.perf_counter()
        self.retriever.build(chunks, vectors)
        t_end = time.perf_counter()
        self.chunks = chunks

        return IndexRecord(
            pipeline=self.config.name,
            docs=doc_stats,
            total_pages=sum(d.pages for d in doc_stats),
            total_pages_with_text=sum(d.pages_with_text for d in doc_stats),
            total_chunks=len(chunks),
            total_chunk_tokens=sum(c.token_count or 0 for c in chunks),
            usage={"embed_docs": embed_usage},
            latency_ms={
                "parse": parse_ms,
                "chunk": chunk_ms,
                "embed": (t_build - t_embed) * 1000,
                "build": (t_end - t_build) * 1000,
                "total": (t_end - t0) * 1000,
            },
            cache={
                "embed_texts_total": len(chunks),
                # requests 是真实 API 调用批数：全命中本地缓存时为 0，否则索引看起来
                # 会像「解析 1000 页只用了 0.3 秒」而找不出原因
                "embed_requests": embed_usage.requests,
            },
            embedding_model=getattr(self.embedder, "model", ""),
            embedding_dim=len(vectors[0]) if vectors else 0,
            skipped_docs=skipped,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    async def ask(
        self, question: str, qid: str = "adhoc", *, qa_type: str | None = None
    ) -> RunRecord:
        """单条问答：查询向量化 → 检索 → 生成，逐阶段记录 usage 与延迟。

        qa_type 由评测层从 Query.meta 复制进来（bucket_of 是唯一入口），让落盘的
        RunRecord 自带分桶信息——报告阶段不再需要回读 qa.jsonl 才能分桶。
        meta["generator_context_chunk_ids"] 现在就记（F11）：M3 接 reranker 后检索
        命中顺序不再等于送进生成器的顺序，届时从 hits 反推必然错。
        """
        if not question.strip():
            raise ValueError("问题为空，请提供要查询的问题")
        t0 = time.perf_counter()
        query_vector, embed_usage = await self.embedder.embed_query(question)
        t1 = time.perf_counter()
        # query_text 是三种检索器的统一接口：dense 忽略它，BM25/混合检索必需
        hits = self.retriever.search(query_vector, query_text=question)
        t2 = time.perf_counter()
        usage = {"embed_query": embed_usage}
        latency = {
            "embed_query": (t1 - t0) * 1000,
            "retrieve": (t2 - t1) * 1000,
        }
        if self.reranker is not None:
            hits, rerank_usage = await self.reranker.rerank(question, hits)
            t2b = time.perf_counter()
            usage["rerank"] = rerank_usage
            latency["rerank"] = (t2b - t2) * 1000
        answer, gen_usage = await self.generator.generate(question, [h.chunk for h in hits])
        t3 = time.perf_counter()
        usage["generate"] = gen_usage
        latency["generate"] = (t3 - t2) * 1000
        # 墙钟而不是各段之和：求和会漏掉编排开销，并发/流式之后还会大于各段之和
        latency["total"] = (t3 - t0) * 1000
        return RunRecord(
            qid=qid,
            pipeline=self.config.name,
            question=question,
            answer=answer,
            retrieval=RetrievalResult(qid=qid, hits=hits),
            usage=usage,
            latency_ms=latency,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            meta={
                "prompt_version": PROMPT_VERSION,
                "qa_type": qa_type or "unknown",
                # rerank 重排 + 截断之后，检索命中顺序 ≠ 送进生成器的顺序，
                # 从 hits 反推上下文必然错（F11）——现在就记实际顺序
                "generator_context_chunk_ids": [h.chunk.chunk_id for h in hits],
            },
        )
