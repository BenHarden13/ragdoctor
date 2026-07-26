"""管线组装与运行：注册表实例化组件 + 索引/问答编排（SPEC §2/§5）。

配置层（core.config）只描述「组件名 + 参数」，这里的注册表负责把描述变成
实例——新组件只需在对应注册表加一行，YAML 即可引用，保证可插拔。
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ragdoctor.chunkers.fixed_window import FixedWindowChunker
from ragdoctor.chunkers.tokenizer import load_tokenizer
from ragdoctor.core.config import ComponentConfig, PipelineConfig
from ragdoctor.core.schema import Chunk, RetrievalResult, RunRecord
from ragdoctor.embedders.api_embed import ApiEmbedder
from ragdoctor.generators.deepseek import PROMPT_VERSION, DeepSeekGenerator
from ragdoctor.parsers.pymupdf import PyMuPDFParser
from ragdoctor.retrievers.dense import DenseRetriever


def _build_chunker(params: dict[str, Any]) -> FixedWindowChunker:
    params = dict(params)
    # 传 None 让 load_tokenizer 落它自己的默认值，避免两处硬编码模型名
    tokenizer = load_tokenizer(params.pop("tokenizer", None))
    return FixedWindowChunker(tokenizer=tokenizer, **params)


# 各类组件的注册表：注册名 -> 工厂（接收 YAML params 字典）
PARSERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "pymupdf": lambda params: PyMuPDFParser(**params),
}
CHUNKERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "fixed_window": _build_chunker,
}
EMBEDDERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "api_embed": lambda params: ApiEmbedder(**params),
}
RETRIEVERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "dense": lambda params: DenseRetriever(**params),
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
    """按配置实例化整条管线。reranker 在 M3 接入，此前配置里必须为 null。"""
    if config.reranker is not None:
        raise NotImplementedError(f"reranker '{config.reranker.name}' 尚未接入（M3），请先设为 null")
    return Pipeline(
        config=config,
        parser=_build_component("parser", PARSERS, config.parser),
        chunker=_build_component("chunker", CHUNKERS, config.chunker),
        embedder=_build_component("embedder", EMBEDDERS, config.embedder),
        retriever=_build_component("retriever", RETRIEVERS, config.retriever),
        generator=_build_component("generator", GENERATORS, config.generator),
    )


class Pipeline:
    """一条可运行的管线：先 index() 建库，再 ask() 问答。"""

    def __init__(self, config: PipelineConfig, parser: Any, chunker: Any, embedder: Any, retriever: Any, generator: Any) -> None:
        self.config = config
        self.parser = parser
        self.chunker = chunker
        self.embedder = embedder
        self.retriever = retriever
        self.generator = generator
        self.chunks: list[Chunk] = []

    async def index(self, docs_dir: str | Path) -> dict[str, Any]:
        """解析目录下全部 PDF → 切块 → 向量化 → 建索引，返回统计信息。"""
        docs_dir = Path(docs_dir)
        pdf_paths = sorted(docs_dir.glob("*.pdf"))
        if not pdf_paths:
            raise FileNotFoundError(f"目录 {docs_dir} 下没有 PDF 文件（v1 只支持 PDF）")
        t0 = time.perf_counter()
        chunks: list[Chunk] = []
        for path in pdf_paths:
            chunks.extend(self.chunker.chunk(self.parser.parse(path)))
        if not chunks:
            raise ValueError(f"{len(pdf_paths)} 份 PDF 未解析出任何文本块（扫描件？P1 不支持，等 P3）")
        vectors, embed_usage = await self.embedder.embed_texts([c.text for c in chunks])
        self.retriever.build(chunks, vectors)
        self.chunks = chunks
        return {
            "documents": len(pdf_paths),
            "chunks": len(chunks),
            "embed_usage": embed_usage,
            "elapsed_ms": (time.perf_counter() - t0) * 1000,
        }

    async def ask(self, question: str, qid: str = "adhoc") -> RunRecord:
        """单条问答：查询向量化 → 检索 → 生成，逐阶段记录 usage 与延迟。"""
        if not question.strip():
            raise ValueError("问题为空，请提供要查询的问题")
        t0 = time.perf_counter()
        query_vector, embed_usage = await self.embedder.embed_query(question)
        t1 = time.perf_counter()
        hits = self.retriever.search(query_vector)
        t2 = time.perf_counter()
        answer, gen_usage = await self.generator.generate(question, [h.chunk for h in hits])
        t3 = time.perf_counter()
        return RunRecord(
            qid=qid,
            pipeline=self.config.name,
            question=question,
            answer=answer,
            retrieval=RetrievalResult(qid=qid, hits=hits),
            usage={"embed_query": embed_usage, "generate": gen_usage},
            latency_ms={
                "embed_query": (t1 - t0) * 1000,
                "retrieve": (t2 - t1) * 1000,
                "generate": (t3 - t2) * 1000,
            },
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            meta={"prompt_version": PROMPT_VERSION},
        )
