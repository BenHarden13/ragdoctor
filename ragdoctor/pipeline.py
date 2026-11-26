"""管线组装与运行：注册表实例化组件 + 索引/问答编排（SPEC §2/§5）。

配置层（core.config）只描述「组件名 + 参数」，这里的注册表负责把描述变成
实例——新组件只需在对应注册表加一行，YAML 即可引用，保证可插拔。

同时统一承载三条内置管线的编排契约：
- P1 ``baseline``：纯文本 + 固定滑窗 + 单向量稠密检索 + 文本生成
- P2 ``strong``：结构化解析（MinerU / PyMuPDFStruct）+ 标题切块 + 混合 RRF + Rerank + 文本生成
- P3 ``visual``：整页渲染 PNG + 页级单元 + 多模态/多向量 MaxSim 检索 + VLM 看图生成
- 纯稀疏管线（``embedder: null`` + ``bm25``）同样走同一套编排，不为特例分叉。
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ragdoctor.chunkers.by_heading import ByHeadingChunker
from ragdoctor.chunkers.by_page import ByPageChunker
from ragdoctor.chunkers.fixed_window import FixedWindowChunker
from ragdoctor.chunkers.tokenizer import load_tokenizer
from ragdoctor.core.cache import DiskCache
from ragdoctor.core.config import ComponentConfig, PipelineConfig
from ragdoctor.core.schema import (
    Chunk,
    DocStat,
    Document,
    IndexRecord,
    RetrievalResult,
    RunRecord,
    TokenUsage,
)
from ragdoctor.embedders.api_embed import ApiEmbedder
from ragdoctor.embedders.colqwen import ColQwenEmbedder, VLMPageEmbedder
from ragdoctor.embedders.hybrid_multimodal import HybridMultimodalEmbedder
from ragdoctor.embedders.local_embed import LocalNGramEmbedder
from ragdoctor.eval.cost import calibrate_embed_tokens, effective_embed_tokens
from ragdoctor.generators.deepseek import PROMPT_VERSION, DeepSeekGenerator
from ragdoctor.generators.smart_router import SmartRouterGenerator
from ragdoctor.generators.vlm import VLMGenerator
from ragdoctor.parsers.mineru import MinerUParser
from ragdoctor.parsers.page_image import PageImageParser
from ragdoctor.parsers.pymupdf import PyMuPDFParser
from ragdoctor.parsers.pymupdf_struct import PyMuPDFStructParser
from ragdoctor.parsers.smart_hybrid import SmartHybridChunker, SmartPageRouterParser
from ragdoctor.rerankers.api_rerank import ApiReranker
from ragdoctor.rerankers.llm_rerank import LLMReranker
from ragdoctor.retrievers.bm25 import BM25Retriever
from ragdoctor.retrievers.dense import DenseRetriever
from ragdoctor.retrievers.hybrid_rrf import HybridRRFRetriever
from ragdoctor.retrievers.maxsim import MaxSimRetriever


def _sha256_of(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """文件内容哈希。第三方要复算成本，必须能确认用的是同一批文档。"""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def _build_chunker(params: dict[str, Any]) -> FixedWindowChunker:
    params = dict(params)
    tokenizer = load_tokenizer(params.pop("tokenizer", None))
    return FixedWindowChunker(tokenizer=tokenizer, **params)


def _build_heading_chunker(params: dict[str, Any]) -> ByHeadingChunker:
    params = dict(params)
    tokenizer = load_tokenizer(params.pop("tokenizer", None))
    return ByHeadingChunker(tokenizer=tokenizer, **params)


def _infer_embedding_dim(vectors: Any) -> int:
    if not vectors:
        return 0
    first = vectors[0]
    if isinstance(first, (list, tuple)) and first:
        if isinstance(first[0], (list, tuple)):  # ColQwen 3D 多向量 (N_patches, D)
            return len(first[0])
        return len(first)
    return 0


# 各类组件的注册表：注册名 -> 工厂（接收 YAML params 字典）
PARSERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "pymupdf": lambda params: PyMuPDFParser(**params),
    "pymupdf_struct": lambda params: PyMuPDFStructParser(**params),
    "mineru": lambda params: MinerUParser(**params),
    "page_image": lambda params: PageImageParser(**params),
    "smart_hybrid": lambda params: SmartPageRouterParser(**params),
}
CHUNKERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "fixed_window": _build_chunker,
    "by_heading": _build_heading_chunker,
    "by_page": lambda params: ByPageChunker(**params),
    "smart_hybrid": lambda params: SmartHybridChunker(**params),
}
EMBEDDERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "api_embed": lambda params: ApiEmbedder(**params),
    "local_ngram": lambda params: LocalNGramEmbedder(**params),
    "colqwen": lambda params: ColQwenEmbedder(**params),
    "vlm_page_embed": lambda params: VLMPageEmbedder(**params),
    "hybrid_multimodal": lambda params: HybridMultimodalEmbedder(**params),
}
RETRIEVERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "dense": lambda params: DenseRetriever(**params),
    "bm25": lambda params: BM25Retriever(**params),
    "hybrid_rrf": lambda params: HybridRRFRetriever(**params),
    "maxsim": lambda params: MaxSimRetriever(**params),
}
RERANKERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "api_rerank": lambda params: ApiReranker(**params),
    "llm_rerank": lambda params: LLMReranker(**params),
}
GENERATORS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "deepseek": lambda params: DeepSeekGenerator(**params),
    "vlm": lambda params: VLMGenerator(**params),
    "smart_router": lambda params: SmartRouterGenerator(**params),
}


def _build_component(
    kind: str, registry: dict[str, Callable[[dict[str, Any]], Any]], cfg: ComponentConfig
) -> Any:
    if cfg.name not in registry:
        raise ValueError(f"未知的 {kind} 组件 '{cfg.name}'，可选: {sorted(registry)}")
    try:
        return registry[cfg.name](dict(cfg.params))
    except TypeError as e:
        raise ValueError(f"{kind} 组件 '{cfg.name}' 的参数不合法: {e}") from e


def build_pipeline(config: PipelineConfig) -> "Pipeline":
    """按配置实例化整条管线。embedder（纯稀疏时）与 reranker（P1/P3）可为 null。"""
    embedder = (
        _build_component("embedder", EMBEDDERS, config.embedder) if config.embedder else None
    )
    reranker = (
        _build_component("reranker", RERANKERS, config.reranker) if config.reranker else None
    )
    return Pipeline(
        config=config,
        parser=_build_component("parser", PARSERS, config.parser),
        chunker=_build_component("chunker", CHUNKERS, config.chunker),
        embedder=embedder,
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
        self._doc_cache = DiskCache()

    async def aclose(self) -> None:
        """释放组件持有的长连接池（HTTP keep-alive 客户端等）。"""
        for comp in (self.embedder, self.reranker, self.generator):
            close_fn = getattr(comp, "aclose", None)
            if callable(close_fn):
                await close_fn()

    def _parse_with_cache(self, path: Path, pdf_sha: str) -> tuple[Document, bool]:
        """对确定性纯文件解析器（PyMuPDF / PyMuPDFStruct）做内容哈希落盘缓存，加速重复 ask/run。"""
        if type(self.parser) not in (PyMuPDFParser, PyMuPDFStructParser):
            return self.parser.parse(path), False
        key = DiskCache.make_key(
            {
                "kind": "parsed_doc",
                "version": "parsed-doc-v1",
                "parser": type(self.parser).__name__,
                "params": self.config.parser.params,
                "doc_id": path.name,
                "sha256": pdf_sha,
            }
        )
        cached = self._doc_cache.get("parsed_doc", key)
        if isinstance(cached, dict):
            try:
                doc = Document.model_validate({**cached, "doc_id": path.name, "source_path": str(path)})
                return doc, True
            except Exception:
                pass
        doc = self.parser.parse(path)
        self._doc_cache.set("parsed_doc", key, doc.model_dump(mode="json"))
        return doc, False

    async def index(self, docs_dir: str | Path) -> IndexRecord:
        """解析目录下全部 PDF → 切块 →（可选）向量化 → 建索引，返回可落盘的索引档案。"""
        docs_dir = Path(docs_dir)
        pdf_paths = sorted(docs_dir.glob("*.pdf"))
        if not pdf_paths:
            raise FileNotFoundError(f"目录 {docs_dir} 下没有 PDF 文件（v1 只支持 PDF）")

        t0 = time.perf_counter()
        chunks: list[Chunk] = []
        doc_stats: list[DocStat] = []
        skipped: list[str] = []
        parse_ms = chunk_ms = 0.0

        parse_cached_docs = 0
        for path in pdf_paths:
            t_parse = time.perf_counter()
            pdf_sha = _sha256_of(path)
            try:
                doc, hit_parse_cache = self._parse_with_cache(path, pdf_sha)
            except Exception as e:  # 加密/损坏 PDF 不该中断整轮索引
                skipped.append(f"{path.name}: {type(e).__name__}: {e}")
                continue
            if hit_parse_cache:
                parse_cached_docs += 1
            t_chunk = time.perf_counter()
            parse_ms += (t_chunk - t_parse) * 1000
            doc_chunks = self.chunker.chunk(doc)
            chunk_ms += (time.perf_counter() - t_chunk) * 1000
            chunks.extend(doc_chunks)
            covered_pages = sorted({p for c in doc_chunks for p in c.pages})
            pages_with_content = sum(
                1 for p in doc.pages if p.text.strip() or p.image_path
            )
            doc_stats.append(
                DocStat(
                    doc_id=doc.doc_id,
                    pages=doc.num_pages,
                    pages_with_text=pages_with_content,
                    indexed_pages=covered_pages,
                    chunks=len(doc_chunks),
                    chunk_tokens=sum(c.token_count or 0 for c in doc_chunks),
                    sha256=pdf_sha,
                    bytes=path.stat().st_size,
                    meta=dict(doc.meta),
                )
            )

        if not chunks:
            raise ValueError(
                f"{len(pdf_paths)} 份 PDF 未解析出任何可检索块"
                f"（可能是纯扫描件——文本管线不支持，请切换 visual 视觉管线）"
            )

        t_embed = time.perf_counter()
        vectors: Any = None
        embed_usage = TokenUsage()
        extra_usage: dict[str, TokenUsage] = {}
        compute: dict[str, float] = {}
        index_meta: dict[str, Any] = {}

        if self.embedder is not None:
            if hasattr(self.embedder, "embed_chunks"):
                vectors, embed_usage = await self.embedder.embed_chunks(chunks)
            else:
                vectors, embed_usage = await self.embedder.embed_texts([c.text for c in chunks])
            extra_usage = dict(getattr(self.embedder, "extra_usage", {}) or {})
            compute = dict(getattr(self.embedder, "last_compute", {}) or {})
            price_key = getattr(self.embedder, "compute_price_key", "")
            if compute and price_key:
                index_meta["compute_price_key"] = price_key

            # 冷启动标准成本校准（C1）：当 ApiEmbedder 命中本地缓存时，prompt_tokens 只含未命中部分；
            # 用 chunk.token_count 还原完整冷启动输入 token，同时保留 billed_prompt_tokens 作真实账单。
            if (
                all(c.token_count is not None and not c.image_path for c in chunks)
                and embed_usage.model
            ):
                cold_est = effective_embed_tokens(chunks)
                billed_in = (
                    embed_usage.prompt_tokens
                    if embed_usage.billed_prompt_tokens is None
                    else embed_usage.billed_prompt_tokens
                )
                batch_sz = int(getattr(self.embedder, "batch_size", len(chunks)) or len(chunks))
                expected_reqs = (len(chunks) + batch_sz - 1) // max(1, batch_sz)
                if embed_usage.requests == 0 or embed_usage.requests < expected_reqs:
                    embed_usage = embed_usage.model_copy(
                        update={
                            "billed_prompt_tokens": billed_in,
                            "prompt_tokens": max(embed_usage.prompt_tokens, cold_est),
                        }
                    )
                elif embed_usage.prompt_tokens > 0:
                    index_meta["embed_token_calibration_ratio"] = round(
                        calibrate_embed_tokens(embed_usage.prompt_tokens, cold_est), 4
                    )

        t_build = time.perf_counter()
        self.retriever.build(chunks, vectors)
        t_end = time.perf_counter()
        self.chunks = chunks

        usage_map: dict[str, TokenUsage] = {"embed_docs": embed_usage, **extra_usage}
        return IndexRecord(
            pipeline=self.config.name,
            docs=doc_stats,
            total_pages=sum(d.pages for d in doc_stats),
            total_pages_with_text=sum(d.pages_with_text for d in doc_stats),
            total_chunks=len(chunks),
            total_chunk_tokens=sum(c.token_count or 0 for c in chunks),
            usage=usage_map,
            compute=compute,
            latency_ms={
                "parse": parse_ms,
                "chunk": chunk_ms,
                "embed": (t_build - t_embed) * 1000,
                "build": (t_end - t_build) * 1000,
                "total": (t_end - t0) * 1000,
            },
            cache={
                "embed_texts_total": len(chunks) if self.embedder is not None else 0,
                "embed_requests": embed_usage.requests,
                "parse_docs_cached": parse_cached_docs,
            },
            embedding_model=getattr(self.embedder, "model", "") if self.embedder else "",
            embedding_dim=_infer_embedding_dim(vectors),
            skipped_docs=skipped,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            meta=index_meta,
        )

    async def ask(
        self, question: str, qid: str = "adhoc", *, qa_type: str | None = None
    ) -> RunRecord:
        """单条问答：查询向量化 → 检索 →（可选）重排 → 生成，逐阶段记录 usage 与延迟。"""
        if not question.strip():
            raise ValueError("问题为空，请提供要查询的问题")
        t0 = time.perf_counter()
        query_vector: Any = None
        usage: dict[str, TokenUsage] = {}
        if self.embedder is not None:
            query_vector, embed_usage = await self.embedder.embed_query(question)
            if embed_usage.requests == 0 and embed_usage.prompt_tokens == 0 and embed_usage.model:
                # 缓存命中时回填保守的查询冷启动 token 估计，避免第二次运行把 embed_query 标准成本清零
                embed_usage = embed_usage.model_copy(
                    update={"billed_prompt_tokens": 0, "prompt_tokens": max(4, len(question))}
                )
            usage["embed_query"] = embed_usage
        t1 = time.perf_counter()
        hits = self.retriever.search(query_vector, query_text=question)
        t2 = time.perf_counter()
        latency: dict[str, float] = {
            "retrieve": (t2 - t1) * 1000,
        }
        if self.embedder is not None:
            latency = {"embed_query": (t1 - t0) * 1000, **latency}
        t_gen_start = t2
        if self.reranker is not None:
            hits, rerank_usage = await self.reranker.rerank(question, hits)
            t2b = time.perf_counter()
            usage["rerank"] = rerank_usage
            latency["rerank"] = (t2b - t2) * 1000
            t_gen_start = t2b
        answer, gen_usage = await self.generator.generate(question, [h.chunk for h in hits])
        t3 = time.perf_counter()
        usage["generate"] = gen_usage
        latency["generate"] = (t3 - t_gen_start) * 1000
        latency["total"] = (t3 - t0) * 1000
        prompt_ver = getattr(self.generator, "prompt_version", PROMPT_VERSION)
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
                "prompt_version": prompt_ver,
                "qa_type": qa_type or "unknown",
                "generator_context_chunk_ids": [h.chunk.chunk_id for h in hits],
            },
        )
