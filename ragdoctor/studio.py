"""RAGDoctor Studio：零外部前端构建依赖的交互式 Web 产品工作台与生产级 REST API 服务。

设计目标：
1. **业务方零门槛交互体验**：内置多管线实时竞技场（Pipeline Arena）、真实 PDF 物理页渲染与放大灯箱、
   拖拽上传自有 PDF 实时建库、实验管理与配对回归对比、企业投产 TCO 人民币精算器、系统就绪体检。
2. **企业微服务无缝接入**：提供标准 JSON REST 接口 ``POST /api/v1/ask``，业务系统一行 HTTP 调用即可获取
   带精确页码引用、溯源片段、延迟与单问标准成本的结构化回答。
3. **零额外依赖与毫秒级单测友好**：基于标准库 ``ThreadingHTTPServer`` 与纯内存解耦核心 ``StudioApp``，
   模块顶层严禁导入 ``faiss`` 等重依赖，单测可直接调用 ``StudioApp`` 方法或 ``port=0`` 瞬时验证。
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import importlib.util
import json
import os
import platform
import re
import shutil
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import fitz
import httpx

from ragdoctor import __version__
from ragdoctor.chunkers.tokenizer import tokenizer_asset_path
from ragdoctor.core.config import BUILTIN_CONFIG_DIR, builtin_pipelines, load_prices
from ragdoctor.core.env import load_env_file
from ragdoctor.core.schema import Chunk, Evidence, IndexRecord, Query, RunRecord, TokenUsage

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 30 * 1024 * 1024  # 30 MB 上传上限
MAX_REQUEST_BODY_BYTES = 45 * 1024 * 1024  # 含 Base64 与 JSON 包装的请求体上限

_KNOWN_KEYS = (
    (
        "SILICONFLOW_API_KEY",
        "SiliconFlow（推荐主力：向量/重排/生成/Judge/视觉一栈）",
        "https://api.siliconflow.cn/v1/models",
    ),
    (
        "DEEPSEEK_API_KEY",
        "DeepSeek 官方（P1/P2 生成可选替换）",
        "https://api.deepseek.com/v1/models",
    ),
    (
        "DASHSCOPE_API_KEY",
        "阿里云百炼（Qwen / 多模态向量可选）",
        "https://dashscope.aliyuncs.com/compatible-mode/v1/models",
    ),
    (
        "OPENCODE_API_KEY",
        "OpenCode Go 订阅网关（开发冒烟生成通道）",
        "https://opencode.ai/zen/go/v1/models",
    ),
)

# 五道一键预设经典四域考题（严格对齐 datasets/cdocrag-mini/qa.jsonl 真题、参考答案与物理页码）
PRESET_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "preset-table-efem",
        "qid": "cdoc-tb01",
        "domain": "table",
        "domain_label": "多栏财报表格",
        "short_title": "真空传输平台营收与毛利率",
        "corpus": "cdocrag-mini",
        "question": "远航精密 2025 年度真空传输平台(EFEM/VTM)实现营业收入多少，同比变动和毛利率各是多少？",
        "reference_answer": "2025 年度收入 16.80 亿元，同比增长 34.4%，毛利率 49.6%",
        "evidence": [{"doc": "fin_report_2025.pdf", "page": 2}],
        "insight": "诊断看点：P1 纯文本流抽取会将多栏表格行名与右侧数值拆散导致拒答/漏项；P2/P4 几何表格恢复完整保留同行对齐关系。",
    },
    {
        "id": "preset-scan-energy",
        "qid": "cdoc-sc06",
        "domain": "scan",
        "domain_label": "红头盖章扫描件",
        "short_title": "节能审查批复文号与总用电配额",
        "corpus": "cdocrag-mini",
        "question": "苏园能审〔2025〕078 号节能批复中，云枢华东智算中心一期年总用电量配额上限和绿电直购最低比例是多少？",
        "reference_answer": "年总用电量配额上限 3.76 亿千瓦时，绿电直购最低比例 45%",
        "evidence": [{"doc": "scan_archive_notices.pdf", "page": 2}],
        "insight": "诊断看点：红头公文扫描件无内嵌文本层，P1/P2 解析失真（parse_loss）诚实拒答；P3 全视觉与 P4 自适应视觉路由精准提取。",
    },
    {
        "id": "preset-scan-vessel",
        "qid": "cdoc-sc02",
        "domain": "scan",
        "domain_label": "特检扫描证书",
        "short_title": "氮气缓冲压力容器最高允许工作压力",
        "corpus": "cdocrag-mini",
        "question": "氮气缓冲压力容器（TS-PV-2025-3319）的最高允许工作压力和安全阀整定起跳压力分别是多少？",
        "reference_answer": "最高允许工作压力 2.45 MPa，安全阀整定起跳压力 2.52 MPa",
        "evidence": [{"doc": "scan_certificates_2025.pdf", "page": 3}],
        "insight": "诊断看点：特种设备印章扫描页，验证视觉索引在多证书混排 PDF 中按铭牌编号精确定位第 3 页并提取双压力指标。",
    },
    {
        "id": "preset-formula-duv",
        "qid": "cdoc-fm03",
        "domain": "formula",
        "domain_label": "深紫外光栅公式",
        "short_title": "瑞利判据与理论焦深半宽",
        "corpus": "cdocrag-mini",
        "question": "晶圆边缘检测深紫外显微物镜的照明中心波长 λ_duv、数值孔径 NA 及理论焦深半宽 DOF 分别是多少？",
        "reference_answer": "λ_duv = 266 nm，NA = 0.85，理论焦深半宽 DOF = ±184.1 nm",
        "evidence": [{"doc": "optics_control_formulas.pdf", "page": 3}],
        "insight": "诊断看点：希腊字母下标（λ_duv）与正负公差符号（±184.1 nm）密集共现，检验混合稀疏+稠密重排的符号敏感度。",
    },
    {
        "id": "preset-text-rd",
        "qid": "cdoc-t01",
        "domain": "text",
        "domain_label": "纯文本规程与年报",
        "short_title": "研发工程技术人员数量",
        "corpus": "cdocrag-mini",
        "question": "远航精密截至 2025 年末在职员工总数和研发工程技术人员分别是多少？",
        "reference_answer": "员工总数 2,860 人，其中研发及工程技术人员 945 人",
        "evidence": [{"doc": "fin_report_2025.pdf", "page": 1}],
        "insight": "诊断看点：常规叙述性段落基线题，验证四条管线在纯文本域均能准确作答，凸显重型视觉管线在简单文本上的超额成本。",
    },
]

PIPELINE_CATALOG: list[dict[str, str]] = [
    {
        "id": "baseline",
        "tag": "P1 基线",
        "title": "Baseline 纯文本滑窗",
        "desc": "PyMuPDF 纯文本 + 512 滑窗 + 单向量稠密检索",
    },
    {
        "id": "strong",
        "tag": "P2 增强",
        "title": "Strong 结构化混合重排",
        "desc": "几何表格恢复 + 标题切块 + RRF 混合检索 + Rerank",
    },
    {
        "id": "visual",
        "tag": "P3 视觉",
        "title": "Visual 多模态整页看图",
        "desc": "PDF 逐页渲染图像 + 页面级多模态检索 + VLM 生成",
    },
    {
        "id": "smart",
        "tag": "P4 路由",
        "title": "Smart 自适应双路引擎",
        "desc": "文本/表格走结构化快路，无字扫描页自动走视觉侧车兜底",
    },
]


class StudioBadRequestError(ValueError):
    """客户端参数错误（映射为 HTTP 400）。"""


class StudioForbiddenError(PermissionError):
    """越权或路径穿越拦截（映射为 HTTP 403）。"""


class StudioNotFoundError(FileNotFoundError):
    """目标资源不存在（映射为 HTTP 404）。"""


class StudioPayloadTooLargeError(ValueError):
    """请求体或上传文件超限（映射为 HTTP 413）。"""


@dataclass
class StudioResponse:
    """HTTP 协议无关的响应载体，便于单测直接调用 ``StudioApp.handle_request`` 断言。"""

    status: int = 200
    content_type: str = "application/json; charset=utf-8"
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))

    @classmethod
    def make_json(cls, payload: Any, status: int = 200) -> "StudioResponse":
        raw = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        return cls(
            status=status,
            content_type="application/json; charset=utf-8",
            body=raw,
            headers={"Cache-Control": "no-store"},
        )


class _OfflineSmartPipeline:
    """离线自适应混合路由管线（P4 ``smart`` 兼容实现）。

    工程逻辑（零作弊、完全基于页面文本密度自动分流）：
    1. ``index()`` 阶段用 ``PyMuPDFStructParser`` 扫描全部 PDF，将有文本层页面编入结构化混合索引（P2），
       仅对近乎无文本的扫描页（页有效字符 < 40）按需建立页面图像视觉索引（P3），大幅节省建库成本。
    2. ``ask()`` 阶段优先检索并调用结构化快路（Flash 级低成本）；仅当快路资料不足拒答且存在扫描页索引时，
       自动降级/升级至视觉分支作答，兼顾复杂表格精度、扫描件召回与企业级 TCO。
    """

    def __init__(self, docs_dir: Path, cache_dir: Path) -> None:
        from ragdoctor.core.config import ComponentConfig, PipelineConfig

        self.docs_dir = docs_dir
        self.cache_dir = cache_dir
        self.config = PipelineConfig(
            name="smart",
            description="P4 自适应路由：结构化混合检索快路 + 扫描页按需视觉侧车兜底",
            parser=ComponentConfig(name="pymupdf_struct"),
            chunker=ComponentConfig(name="by_heading", params={"max_tokens": 512}),
            embedder=ComponentConfig(
                name="local_ngram",
                params={"model": "Pro/BAAI/bge-m3", "provider": "siliconflow"},
            ),
            retriever=ComponentConfig(name="hybrid_rrf", params={"top_k": 10}),
            reranker=ComponentConfig(name="api_rerank", params={"top_n": 5}),
            generator=ComponentConfig(
                name="deepseek",
                params={"model": "deepseek-ai/DeepSeek-V4-Flash", "provider": "siliconflow"},
            ),
        )
        self._struct_pipe: Any = None
        self._visual_pipe: Any = None
        self._has_text_docs = False
        self._has_scan_pages = False
        self._scan_doc_pages: set[tuple[str, int]] = set()
        self.chunks: list[Chunk] = []

    async def aclose(self) -> None:
        for p in (self._struct_pipe, self._visual_pipe):
            if p is not None and hasattr(p, "aclose"):
                await p.aclose()

    async def index(self, docs_dir: str | Path) -> IndexRecord:
        from ragdoctor.demo import build_offline_demo_pipelines
        from ragdoctor.parsers.pymupdf_struct import PyMuPDFStructParser

        docs_path = Path(docs_dir)
        pdf_paths = sorted(docs_path.glob("*.pdf"))
        if not pdf_paths:
            raise StudioBadRequestError(f"目录 {docs_path} 下没有 PDF 文件")

        t0 = time.perf_counter()
        parser = PyMuPDFStructParser()
        text_pdfs: list[Path] = []
        scan_pages: set[tuple[str, int]] = set()
        total_pages = 0
        total_pages_with_text = 0

        for pdf_path in pdf_paths:
            try:
                doc = parser.parse(pdf_path)
            except Exception:
                continue
            doc_has_text = False
            for page in doc.pages:
                total_pages += 1
                if len(page.text.strip()) >= 40:
                    total_pages_with_text += 1
                    doc_has_text = True
                else:
                    scan_pages.add((doc.doc_id, page.page_no))
            if doc_has_text:
                text_pdfs.append(pdf_path)

        base_pipes = build_offline_demo_pipelines(docs_path, cache_dir=self.cache_dir)
        merged_usage: dict[str, TokenUsage] = {}
        doc_stats = []
        all_chunks: list[Chunk] = []

        if text_pdfs:
            self._struct_pipe = base_pipes["strong"]
            struct_idx = await self._struct_pipe.index(docs_path)
            self._has_text_docs = True
            doc_stats = list(struct_idx.docs)
            all_chunks.extend(self._struct_pipe.chunks)
            merged_usage.update(struct_idx.usage)

        if scan_pages:
            # 仅对含扫描页的 PDF 建立按需视觉侧车目录（通过硬链接/复制轻量引用或子集过滤）
            scan_doc_names = {doc_id for doc_id, _ in scan_pages}
            scan_stage_dir = self.cache_dir / "_smart_scan_subset"
            scan_stage_dir.mkdir(parents=True, exist_ok=True)
            for existing in scan_stage_dir.glob("*.pdf"):
                if existing.name not in scan_doc_names:
                    existing.unlink(missing_ok=True)
            for pdf_path in pdf_paths:
                if pdf_path.name in scan_doc_names:
                    dst = scan_stage_dir / pdf_path.name
                    if not dst.is_file() or dst.stat().st_size != pdf_path.stat().st_size:
                        shutil.copy2(pdf_path, dst)
            sidecar_src = docs_path / "visual_ground_truth.json"
            if sidecar_src.is_file():
                shutil.copy2(sidecar_src, scan_stage_dir / "visual_ground_truth.json")

            vis_pipes = build_offline_demo_pipelines(scan_stage_dir, cache_dir=self.cache_dir / "vis")
            self._visual_pipe = vis_pipes["visual"]
            vis_idx = await self._visual_pipe.index(scan_stage_dir)
            self._has_scan_pages = True
            self._scan_doc_pages = scan_pages
            all_chunks.extend(self._visual_pipe.chunks)
            if not doc_stats:
                doc_stats = list(vis_idx.docs)
            for k, u in vis_idx.usage.items():
                merged_usage[f"scan_{k}"] = u

        if not self._has_text_docs and not self._has_scan_pages:
            raise StudioBadRequestError(f"目录 {docs_path} 中的 PDF 无法解析出有效页面")

        self.chunks = all_chunks
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return IndexRecord(
            pipeline="smart",
            docs=doc_stats,
            total_pages=total_pages,
            total_pages_with_text=total_pages_with_text,
            total_chunks=len(all_chunks),
            total_chunk_tokens=sum(c.token_count or 0 for c in all_chunks),
            usage=merged_usage,
            latency_ms={"total": elapsed_ms},
            meta={
                "smart_router": True,
                "scan_pages_count": len(scan_pages),
                "text_docs_count": len(text_pdfs),
            },
        )

    async def ask(
        self, question: str, qid: str = "adhoc", *, qa_type: str | None = None
    ) -> RunRecord:
        from ragdoctor.eval.judge import is_abstention

        if not question.strip():
            raise StudioBadRequestError("问题为空，请提供要查询的问题")

        t0 = time.perf_counter()
        if self._has_text_docs and self._struct_pipe is not None:
            rec_struct = await self._struct_pipe.ask(question, qid=qid, qa_type=qa_type)
            if not is_abstention(rec_struct.answer) or not self._has_scan_pages:
                total_ms = (time.perf_counter() - t0) * 1000
                return rec_struct.model_copy(
                    update={
                        "pipeline": "smart",
                        "latency_ms": {**rec_struct.latency_ms, "total": total_ms},
                        "meta": {
                            **rec_struct.meta,
                            "routed_branch": "structured_fast",
                            "scan_pages_indexed": len(self._scan_doc_pages),
                        },
                    }
                )

            # 结构化快路资料不足拒答，自动升级至扫描页视觉侧车
            rec_vis = await self._visual_pipe.ask(question, qid=qid, qa_type=qa_type)
            merged_usage = {f"probe_{k}": v for k, v in rec_struct.usage.items() if k != "generate"}
            merged_usage.update(rec_vis.usage)
            total_ms = (time.perf_counter() - t0) * 1000
            return rec_vis.model_copy(
                update={
                    "pipeline": "smart",
                    "usage": merged_usage,
                    "latency_ms": {**rec_vis.latency_ms, "total": total_ms},
                    "meta": {
                        **rec_vis.meta,
                        "routed_branch": "visual_fallback",
                        "scan_pages_indexed": len(self._scan_doc_pages),
                    },
                }
            )

        rec_only_vis = await self._visual_pipe.ask(question, qid=qid, qa_type=qa_type)
        total_ms = (time.perf_counter() - t0) * 1000
        return rec_only_vis.model_copy(
            update={
                "pipeline": "smart",
                "latency_ms": {**rec_only_vis.latency_ms, "total": total_ms},
                "meta": {
                    **rec_only_vis.meta,
                    "routed_branch": "visual_only_scan_corpus",
                    "scan_pages_indexed": len(self._scan_doc_pages),
                },
            }
        )


class StudioApp:
    """RAGDoctor Studio 后端路由与业务核心（线程安全、懒加载缓存、零端口可直接单测）。"""

    def __init__(self, workspace: str | Path | None = None) -> None:
        self.workspace: Path = Path(workspace).resolve() if workspace is not None else REPO_ROOT
        self._lock = threading.RLock()
        self._pipe_locks: dict[tuple[str, str, str], threading.Lock] = {}
        self._pipeline_cache: dict[tuple[str, str, str], Any] = {}
        self._index_record_cache: dict[tuple[str, str, str], IndexRecord] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # 生命周期与异步协程调度器（复用连接池并兼容外部已有事件循环）
    # ------------------------------------------------------------------
    def _ensure_async_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and self._loop.is_running():
                return self._loop
            ready = threading.Event()
            loop_holder: list[asyncio.AbstractEventLoop] = []

            def _loop_Main() -> None:
                lp = asyncio.new_event_loop()
                asyncio.set_event_loop(lp)
                loop_holder.append(lp)
                ready.set()
                lp.run_forever()

            t = threading.Thread(target=_loop_Main, name="ragdoctor-studio-async", daemon=True)
            t.start()
            ready.wait(timeout=5.0)
            self._loop = loop_holder[0]
            self._loop_thread = t
            return self._loop

    def _run_async(self, coro: Any) -> Any:
        loop = self._ensure_async_loop()
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        return fut.result()

    def close(self) -> None:
        """释放已缓存管线的长连接池并停止后台事件循环。"""
        with self._lock:
            pipes = list(self._pipeline_cache.values())
            self._pipeline_cache.clear()
            self._index_record_cache.clear()
            loop = self._loop
            thread = self._loop_thread
            self._loop = None
            self._loop_thread = None

        if loop is not None and loop.is_running():
            async def _cleanup() -> None:
                for p in pipes:
                    close_fn = getattr(p, "aclose", None)
                    if callable(close_fn):
                        try:
                            await close_fn()
                        except Exception:
                            pass

            try:
                asyncio.run_coroutine_threadsafe(_cleanup(), loop).result(timeout=5.0)
            except Exception:
                pass
            loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout=2.0)

    # ------------------------------------------------------------------
    # 一、语料库管理、安全上传与 PDF 物理页渲染
    # ------------------------------------------------------------------
    def _corpus_definitions(self) -> dict[str, tuple[str, Path]]:
        return {
            "cdocrag-mini": (
                "CDocRAG-mini（四域复杂文档基准）",
                self.workspace / "datasets" / "cdocrag-mini",
            ),
            "examples": (
                "Examples（内置示例文档集）",
                self.workspace / "examples",
            ),
            "studio_uploads": (
                "Studio Uploads（拖拽上传自有 PDF）",
                self.workspace / "runs" / "studio_uploads",
            ),
        }

    def _resolve_corpus_dir(self, corpus: str, *, ensure_builtin: bool = False) -> tuple[str, str, Path]:
        norm = (corpus or "").strip()
        if norm == "uploads":
            norm = "studio_uploads"
        defs = self._corpus_definitions()
        if norm not in defs:
            raise StudioBadRequestError(
                f"未知语料库 '{corpus}'，可选: {list(defs.keys())}"
            )
        label, cdir = defs[norm]
        if norm == "studio_uploads":
            cdir.mkdir(parents=True, exist_ok=True)
        elif (
            ensure_builtin
            and norm == "cdocrag-mini"
            and (cdir / "generate_dataset.py").is_file()
            and len(list(cdir.glob("*.pdf"))) < 8
        ):
            from ragdoctor.demo import _ensure_cdocrag_mini

            if self.workspace == REPO_ROOT:
                cdir = _ensure_cdocrag_mini()
        return norm, label, cdir.resolve()

    def _resolve_safe_pdf(self, corpus: str, doc_name: str) -> Path:
        _, _, corpus_dir = self._resolve_corpus_dir(corpus, ensure_builtin=True)
        raw = (doc_name or "").strip()
        if not raw:
            raise StudioBadRequestError("缺少参数 doc（PDF 文件名）")
        # 严防路径穿越：禁止任何斜杠、反斜杠、父目录跳转或隐藏控制字符
        if (
            "/" in raw
            or "\\" in raw
            or ".." in raw
            or "\x00" in raw
            or Path(raw).name != raw
            or not raw.lower().endswith(".pdf")
        ):
            raise StudioForbiddenError(f"拒绝访问非法 PDF 文件路径: {doc_name!r}")

        candidate = (corpus_dir / raw).resolve()
        if candidate.parent != corpus_dir or not candidate.is_relative_to(corpus_dir):
            raise StudioForbiddenError(f"路径越界拦截: {doc_name!r}")
        if not candidate.is_file():
            raise StudioNotFoundError(f"语料库 '{corpus}' 中不存在文档 '{raw}'")
        return candidate

    def invalidate_corpus_cache(self, corpus: str) -> int:
        norm = "studio_uploads" if corpus == "uploads" else corpus
        removed = 0
        with self._lock:
            keys = [k for k in self._pipeline_cache if k[0] == norm]
            for k in keys:
                self._pipeline_cache.pop(k, None)
                self._index_record_cache.pop(k, None)
                removed += 1
        return removed

    def list_corpora(self) -> dict[str, Any]:
        corpora_out: list[dict[str, Any]] = []
        for cid, (label, cdir) in self._corpus_definitions().items():
            if cid == "studio_uploads":
                cdir.mkdir(parents=True, exist_ok=True)
            docs_info: list[dict[str, Any]] = []
            total_pages = 0
            if cdir.is_dir():
                for pdf_path in sorted(cdir.glob("*.pdf")):
                    pages = 0
                    try:
                        with fitz.open(pdf_path) as pdf:
                            pages = len(pdf)
                    except Exception:
                        pages = 0
                    total_pages += pages
                    docs_info.append(
                        {
                            "doc": pdf_path.name,
                            "pages": pages,
                            "size_bytes": pdf_path.stat().st_size,
                        }
                    )
            rel_path = (
                cdir.relative_to(self.workspace).as_posix()
                if cdir.is_relative_to(self.workspace)
                else cdir.as_posix()
            )
            corpora_out.append(
                {
                    "id": cid,
                    "name": label,
                    "path": rel_path,
                    "doc_count": len(docs_info),
                    "total_pages": total_pages,
                    "has_qa": (cdir / "qa.jsonl").is_file(),
                    "docs": docs_info,
                }
            )

        live_builtins = builtin_pipelines()
        return {
            "corpora": corpora_out,
            "presets": PRESET_QUESTIONS,
            "pipelines_catalog": PIPELINE_CATALOG,
            "available_pipelines": {
                "offline": ["baseline", "strong", "visual", "smart"],
                "live": sorted(set(live_builtins) | {"smart"}),
            },
        }

    def upload_pdf(self, filename: str, content_b64: str) -> dict[str, Any]:
        if not filename or not str(filename).strip():
            raise StudioBadRequestError("上传文件名不能为空")
        # 统一归一化反斜杠再提取纯文件名，彻底阻断 Windows/Unix 跨平台路径穿越
        normalized_raw = str(filename).replace("\\", "/").strip()
        safe_name = Path(normalized_raw).name.strip()
        safe_name = re.sub(r"[\x00-\x1f\x7f]+", "", safe_name)
        if not safe_name or safe_name in (".", "..") or ".." in safe_name:
            raise StudioBadRequestError(f"非法文件名: {filename!r}")
        if not safe_name.lower().endswith(".pdf"):
            raise StudioBadRequestError("仅允许上传 .pdf 格式文件")

        if not content_b64 or not isinstance(content_b64, str):
            raise StudioBadRequestError("缺少 PDF 文件内容 (content_b64)")

        b64_clean = content_b64.strip()
        if b64_clean.startswith("data:") and "," in b64_clean:
            b64_clean = b64_clean.split(",", 1)[1].strip()

        # 先做长度上限快速拦截，防止超大 Base64 撑爆内存
        if len(b64_clean) > (MAX_UPLOAD_BYTES * 4 // 3) + 1024:
            raise StudioPayloadTooLargeError("上传 PDF 超过 30MB 上限")

        try:
            raw_bytes = base64.b64decode(b64_clean, validate=False)
        except (binascii.Error, ValueError) as exc:
            raise StudioBadRequestError(f"Base64 解码失败: {exc}") from exc

        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise StudioPayloadTooLargeError(
                f"上传文件大小 ({len(raw_bytes) / (1024 * 1024):.1f} MB) 超过 30MB 限制"
            )
        if not raw_bytes.startswith(b"%PDF-"):
            raise StudioBadRequestError("文件头校验失败：不是合法的 PDF 文件（缺少 %PDF- 魔数）")

        _, _, upload_dir = self._resolve_corpus_dir("studio_uploads")
        target = (upload_dir / safe_name).resolve()
        if target.parent != upload_dir:
            raise StudioForbiddenError("非法目标写入路径")

        pages = 0
        try:
            with fitz.open(stream=raw_bytes, filetype="pdf") as pdf:
                pages = len(pdf)
        except Exception:
            pages = 0

        target.write_bytes(raw_bytes)
        invalidated = self.invalidate_corpus_cache("studio_uploads")
        return {
            "status": "ok",
            "corpus": "studio_uploads",
            "filename": safe_name,
            "size_bytes": len(raw_bytes),
            "pages": pages,
            "cache_invalidated": invalidated,
        }

    def render_pdf_page(
        self, corpus: str, doc: str, page: int = 1, dpi: int = 130
    ) -> bytes:
        pdf_path = self._resolve_safe_pdf(corpus, doc)
        try:
            page_no = int(page)
            dpi_val = int(dpi)
        except (TypeError, ValueError) as exc:
            raise StudioBadRequestError("page 与 dpi 必须为整数") from exc

        safe_dpi = max(50, min(dpi_val, 300))
        with fitz.open(pdf_path) as pdf:
            total = len(pdf)
            if page_no < 1 or page_no > total:
                raise StudioBadRequestError(
                    f"页码超出范围：请求第 {page_no} 页，但《{pdf_path.name}》共有 {total} 页"
                )
            pix = pdf[page_no - 1].get_pixmap(dpi=safe_dpi, alpha=False)
            return pix.tobytes("png")

    # ------------------------------------------------------------------
    # 二、多管线索引缓存、竞技场（Arena）与生产级 /api/v1/ask
    # ------------------------------------------------------------------
    def _get_pipe_lock(self, key: tuple[str, str, str]) -> threading.Lock:
        with self._lock:
            if key not in self._pipe_locks:
                self._pipe_locks[key] = threading.Lock()
            return self._pipe_locks[key]

    def _build_unindexed_pipeline(self, mode: str, pipe_name: str, docs_dir: Path) -> Any:
        cache_root = self.workspace / ".ragdoctor_cache" / "studio_pages" / docs_dir.name
        if mode == "offline":
            import ragdoctor.demo as demo_mod

            single_builder = getattr(demo_mod, "_build_offline_pipeline", None)
            if callable(single_builder):
                try:
                    return single_builder(pipe_name, docs_dir)
                except Exception:
                    pass

            pool = demo_mod.build_offline_demo_pipelines(docs_dir, cache_dir=cache_root)
            if pipe_name in pool:
                return pool[pipe_name]
            if pipe_name == "smart":
                return _OfflineSmartPipeline(docs_dir=docs_dir, cache_dir=cache_root)
            raise StudioBadRequestError(
                f"离线模式不支持管线 '{pipe_name}'，可选: ['baseline', 'strong', 'visual', 'smart']"
            )

        if mode == "live":
            from ragdoctor.core.config import load_pipeline
            from ragdoctor.pipeline import build_pipeline

            load_env_file()
            try:
                cfg = load_pipeline(pipe_name)
                return build_pipeline(cfg)
            except FileNotFoundError:
                if pipe_name == "smart":
                    # 若工作区尚未放置 configs/smart.yaml，回退至 strong 结构化生产配置以防报错
                    cfg = load_pipeline("strong")
                    cfg = cfg.model_copy(
                        update={
                            "name": "smart",
                            "description": "Smart 生产管线（结构化混合重排路由）",
                        }
                    )
                    return build_pipeline(cfg)
                raise

        raise StudioBadRequestError(f"未知运行模式 '{mode}'，可选: 'offline' | 'live'")

    def _get_indexed_pipeline(
        self, corpus_id: str, docs_dir: Path, mode: str, pipe_name: str
    ) -> tuple[Any, IndexRecord, bool]:
        key = (corpus_id, mode, pipe_name)
        with self._lock:
            if key in self._pipeline_cache and key in self._index_record_cache:
                return self._pipeline_cache[key], self._index_record_cache[key], True

        pipe_lock = self._get_pipe_lock(key)
        with pipe_lock:
            with self._lock:
                if key in self._pipeline_cache and key in self._index_record_cache:
                    return self._pipeline_cache[key], self._index_record_cache[key], True

            pdf_files = list(docs_dir.glob("*.pdf"))
            if not pdf_files:
                raise StudioBadRequestError(
                    f"语料库 '{corpus_id}' 当前没有任何 PDF 文件，请先上传 PDF 或切换至 CDocRAG-mini"
                )

            pipe = self._build_unindexed_pipeline(mode, pipe_name, docs_dir)
            idx_rec = self._run_async(pipe.index(docs_dir))
            with self._lock:
                self._pipeline_cache[key] = pipe
                self._index_record_cache[key] = idx_rec
            return pipe, idx_rec, False

    def _format_pipeline_result(
        self,
        *,
        corpus_id: str,
        pipe_name: str,
        rec: RunRecord,
        index_cached: bool,
        prices: Any,
        question: str,
        reference_answer: str,
        gold_evidence: list[Evidence],
    ) -> dict[str, Any]:
        from ragdoctor.eval.citation import extract_citations, score_citation
        from ragdoctor.eval.cost import record_cost
        from ragdoctor.eval.judge import is_abstention
        from ragdoctor.eval.retrieval_metrics import normalize_doc_id

        citations_ev = extract_citations(rec.answer)
        citations = [{"doc": ev.doc, "page": ev.page} for ev in citations_ev]

        gold_keys = {(normalize_doc_id(e.doc), e.page) for e in gold_evidence}
        page_hits_out: list[dict[str, Any]] = []
        for ev in rec.retrieval.page_hits()[:5]:
            q_params = urllib.parse.urlencode(
                {"corpus": corpus_id, "doc": ev.doc, "page": ev.page, "dpi": 130}
            )
            hd_params = urllib.parse.urlencode(
                {"corpus": corpus_id, "doc": ev.doc, "page": ev.page, "dpi": 210}
            )
            page_hits_out.append(
                {
                    "doc": ev.doc,
                    "page": ev.page,
                    "thumbnail_url": f"/api/pdf-page?{q_params}",
                    "hd_url": f"/api/pdf-page?{hd_params}",
                    "is_gold": (normalize_doc_id(ev.doc), ev.page) in gold_keys,
                }
            )

        snippets_out: list[dict[str, Any]] = []
        for hit in rec.retrieval.hits[:3]:
            c = hit.chunk
            is_vis = bool(c.image_path and not c.text.strip())
            raw_txt = (
                c.text.strip()
                or str(c.meta.get("visual_caption") or c.meta.get("text_proxy") or "").strip()
            )
            if is_vis and raw_txt:
                summary_txt = f"[页面视觉层] {raw_txt[:240]}"
            elif is_vis:
                summary_txt = f"[页面图像 PNG] 《{c.doc_id}》第 {c.pages[0]} 页"
            else:
                summary_txt = raw_txt[:260]
            snippets_out.append(
                {
                    "rank": hit.rank,
                    "doc": c.doc_id,
                    "pages": list(c.pages),
                    "score": round(float(hit.score), 4),
                    "text": summary_txt,
                    "is_visual": is_vis,
                }
            )

        cost_bd = record_cost(rec, prices, basis="list", strict=False)
        cost_rmb = cost_bd.total_rmb

        citation_f1: float | None = None
        citation_status: str | None = None
        if gold_evidence:
            q_obj = Query(
                qid="arena",
                question=question,
                reference_answer=reference_answer or None,
                evidence=gold_evidence,
            )
            c_score = score_citation(rec.answer, q_obj, pipeline=pipe_name)
            citation_f1 = c_score.f1
            citation_status = c_score.status

        verdict_info: dict[str, Any] | None = None
        if reference_answer.strip():
            verdict_info = self._score_reference_rubric(reference_answer.strip(), rec.answer)

        total_ms = float(rec.latency_ms.get("total", sum(rec.latency_ms.values())))
        return {
            "pipeline": pipe_name,
            "status": "ok",
            "error": None,
            "answer": rec.answer,
            "abstained": is_abstention(rec.answer),
            "citations": citations,
            "page_hits": page_hits_out,
            "snippets": snippets_out,
            "latency_ms": round(total_ms, 2),
            "stage_latency_ms": {k: round(float(v), 2) for k, v in rec.latency_ms.items()},
            "cost_rmb": round(cost_rmb, 6),
            "cost_breakdown_rmb": {k: round(v, 6) for k, v in cost_bd.by_stage_rmb.items()},
            "cost_partial": cost_bd.partial,
            "citation_f1": round(citation_f1, 4) if citation_f1 is not None else None,
            "citation_status": citation_status,
            "verdict": verdict_info,
            "routed_branch": rec.meta.get("routed_branch"),
            "index_cached": index_cached,
        }

    def arena(self, payload: dict[str, Any]) -> dict[str, Any]:
        question = str(payload.get("question") or "").strip()
        if not question:
            raise StudioBadRequestError("提问内容 question 不能为空")

        corpus_raw = str(payload.get("corpus") or "cdocrag-mini").strip()
        corpus_id, _, docs_dir = self._resolve_corpus_dir(corpus_raw, ensure_builtin=True)
        mode = str(payload.get("mode") or "offline").strip().lower()
        if mode not in ("offline", "live"):
            raise StudioBadRequestError("mode 仅支持 'offline' 或 'live'")

        req_pipes = payload.get("pipelines")
        if not req_pipes or not isinstance(req_pipes, list):
            req_pipes = ["baseline", "strong", "visual", "smart"]
        pipeline_names = [str(p).strip() for p in req_pipes if str(p).strip()]
        if not pipeline_names:
            raise StudioBadRequestError("请至少选择一条管线 (pipelines)")

        reference_answer = str(payload.get("reference_answer") or "").strip()
        raw_ev = payload.get("evidence") or []
        gold_evidence: list[Evidence] = []
        if isinstance(raw_ev, list):
            for item in raw_ev:
                if isinstance(item, dict) and item.get("doc") and item.get("page"):
                    gold_evidence.append(
                        Evidence(doc=str(item["doc"]).strip(), page=int(item["page"]))
                    )

        prices = load_prices()
        results_list: list[dict[str, Any]] = []
        by_pipeline: dict[str, dict[str, Any]] = {}

        # 遵守 runner 纪律：多管线串行执行，防止争抢配额与污染单管线延迟测量
        for pname in pipeline_names:
            try:
                pipe, _, index_cached = self._get_indexed_pipeline(corpus_id, docs_dir, mode, pname)
                rec = self._run_async(pipe.ask(question, qid="arena"))
                formatted = self._format_pipeline_result(
                    corpus_id=corpus_id,
                    pipe_name=pname,
                    rec=rec,
                    index_cached=index_cached,
                    prices=prices,
                    question=question,
                    reference_answer=reference_answer,
                    gold_evidence=gold_evidence,
                )
            except StudioBadRequestError:
                if len(pipeline_names) == 1:
                    raise
                formatted = {
                    "pipeline": pname,
                    "status": "error",
                    "error": f"管线不可用或参数有误: {pname}",
                    "answer": "",
                    "abstained": False,
                    "citations": [],
                    "page_hits": [],
                    "snippets": [],
                    "latency_ms": 0.0,
                    "stage_latency_ms": {},
                    "cost_rmb": 0.0,
                    "cost_breakdown_rmb": {},
                    "cost_partial": False,
                    "citation_f1": None,
                    "citation_status": None,
                    "verdict": None,
                    "routed_branch": None,
                    "index_cached": False,
                }
            except Exception as exc:
                formatted = {
                    "pipeline": pname,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "answer": "",
                    "abstained": False,
                    "citations": [],
                    "page_hits": [],
                    "snippets": [],
                    "latency_ms": 0.0,
                    "stage_latency_ms": {},
                    "cost_rmb": 0.0,
                    "cost_breakdown_rmb": {},
                    "cost_partial": False,
                    "citation_f1": None,
                    "citation_status": None,
                    "verdict": None,
                    "routed_branch": None,
                    "index_cached": False,
                }

            results_list.append(formatted)
            by_pipeline[pname] = formatted

        return {
            "corpus": corpus_id,
            "question": question,
            "mode": mode,
            "reference_answer": reference_answer,
            "evidence": [{"doc": e.doc, "page": e.page} for e in gold_evidence],
            "results": results_list,
            "pipelines": by_pipeline,
        }

    def ask_v1(self, payload: dict[str, Any]) -> dict[str, Any]:
        """标准生产级微服务问答接口 ``POST /api/v1/ask``。"""
        question = str(payload.get("question") or "").strip()
        if not question:
            raise StudioBadRequestError("question 不能为空")
        corpus_raw = str(payload.get("corpus") or "cdocrag-mini").strip()
        pipeline_name = str(payload.get("pipeline") or "strong").strip()
        mode = str(payload.get("mode") or "offline").strip().lower()
        if mode not in ("offline", "live"):
            raise StudioBadRequestError("mode 仅支持 'offline' 或 'live'")

        corpus_id, _, docs_dir = self._resolve_corpus_dir(corpus_raw, ensure_builtin=True)
        prices = load_prices()
        pipe, _, index_cached = self._get_indexed_pipeline(corpus_id, docs_dir, mode, pipeline_name)
        rec = self._run_async(pipe.ask(question, qid="api-v1"))
        item = self._format_pipeline_result(
            corpus_id=corpus_id,
            pipe_name=pipeline_name,
            rec=rec,
            index_cached=index_cached,
            prices=prices,
            question=question,
            reference_answer="",
            gold_evidence=[],
        )

        sources: list[dict[str, Any]] = []
        for hit in rec.retrieval.hits[:5]:
            c = hit.chunk
            pno = c.pages[0]
            q_params = urllib.parse.urlencode(
                {"corpus": corpus_id, "doc": c.doc_id, "page": pno, "dpi": 130}
            )
            snippet_txt = (
                c.text.strip()
                or str(c.meta.get("visual_caption") or c.meta.get("text_proxy") or "").strip()
            )[:280]
            sources.append(
                {
                    "rank": hit.rank,
                    "doc": c.doc_id,
                    "page": pno,
                    "pages": list(c.pages),
                    "score": round(float(hit.score), 4),
                    "snippet": snippet_txt,
                    "pdf_page_url": f"/api/pdf-page?{q_params}",
                }
            )

        return {
            "answer": item["answer"],
            "citations": item["citations"],
            "sources": sources,
            "latency_ms": item["latency_ms"],
            "cost_rmb": item["cost_rmb"],
            "pipeline": pipeline_name,
            "corpus": corpus_id,
            "mode": mode,
            "abstained": item["abstained"],
            "routed_branch": item["routed_branch"],
        }

    # ------------------------------------------------------------------
    # 三、实验归档管理、一键重跑演示与配对统计回归对比
    # ------------------------------------------------------------------
    def _resolve_run_dir(self, name_or_rel: str) -> tuple[str, Path]:
        runs_root = (self.workspace / "runs").resolve()
        raw = (name_or_rel or "").strip().replace("\\", "/").strip("/")
        if raw.startswith("runs/"):
            raw = raw[len("runs/") :]
        if not raw or ".." in raw.split("/"):
            raise StudioForbiddenError(f"非法实验名称: {name_or_rel!r}")
        candidate = (runs_root / raw).resolve()
        if candidate == runs_root or not candidate.is_relative_to(runs_root):
            raise StudioForbiddenError(f"实验目录越界拦截: {name_or_rel!r}")
        if not candidate.is_dir():
            raise StudioNotFoundError(f"实验目录不存在: runs/{raw}")
        return raw, candidate

    def list_runs(self) -> dict[str, Any]:
        runs_root = self.workspace / "runs"
        if not runs_root.is_dir():
            return {"runs": []}

        items: list[dict[str, Any]] = []
        for man_path in sorted(runs_root.rglob("manifest.json")):
            run_dir = man_path.parent
            if run_dir.name.startswith(".") or "studio_uploads" in run_dir.parts:
                continue
            sum_path = run_dir / "summary.json"
            if not sum_path.is_file():
                continue
            try:
                manifest = json.loads(man_path.read_text(encoding="utf-8"))
                summary = json.loads(sum_path.read_text(encoding="utf-8"))
            except Exception:
                continue

            rel_name = run_dir.relative_to(runs_root).as_posix()
            overall_by_pipe: dict[str, dict[str, Any]] = {}
            index_meta = summary.get("index") or {}
            for b in summary.get("buckets") or []:
                if b.get("bucket") != "总体":
                    continue
                pname = b.get("pipeline", "")
                ret = b.get("retrieval") or {}
                overall_by_pipe[pname] = {
                    "ndcg@10": (ret.get("ndcg@10") or {}).get("mean"),
                    "recall@5": (ret.get("recall@5") or {}).get("mean"),
                    "correctness": (b.get("correctness") or {}).get("mean"),
                    "citation_f1": (b.get("citation_f1") or {}).get("mean"),
                    "mean_cost_rmb": b.get("mean_cost_rmb"),
                    "cost_per_1k_pages_rmb": (index_meta.get(pname) or {}).get(
                        "cost_per_1k_pages_rmb"
                    ),
                }

            html_sibling = runs_root / f"{rel_name}_report.html"
            html_inside = run_dir / "report.html"
            items.append(
                {
                    "name": rel_name,
                    "created_at": manifest.get("created_at", ""),
                    "pipelines": manifest.get("pipelines", []),
                    "qa_count": manifest.get("qa_count", 0),
                    "demo_offline_mode": bool(manifest.get("demo_offline_mode", False)),
                    "judged": manifest.get("judge") is not None,
                    "judge_model": (manifest.get("judge") or {}).get("model"),
                    "headline": overall_by_pipe,
                    "conclusions": summary.get("conclusions", {}),
                    "warnings_count": len(summary.get("warnings") or []),
                    "has_saved_html": html_sibling.is_file() or html_inside.is_file(),
                    "report_url": f"/api/runs/{urllib.parse.quote(rel_name)}/report",
                }
            )

        items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
        return {"runs": items}

    @staticmethod
    def _score_reference_rubric(reference_answer: str, answer: str) -> dict[str, Any]:
        norm_ans = re.sub(r"\s+", "", answer or "")
        if "无法回答" in norm_ans or not norm_ans:
            return {
                "label": "ABSTAIN",
                "score": 0,
                "reason": "模型明确表示资料不足拒答。",
                "missing_points": [reference_answer],
            }
        tokens = [
            re.sub(r"\s+", "", m.group(0)).lstrip("+")
            for m in re.finditer(
                r"[A-Za-z]{2,}[-_][A-Za-z0-9.\-_]+|\d+(?:,\d{3})*(?:\.\d+)?%?",
                reference_answer,
            )
        ]
        required = list(dict.fromkeys(t for t in tokens if t))
        missing = [
            t
            for t in required
            if t.lower() not in norm_ans.lower()
            and t.replace(",", "").lower() not in norm_ans.replace(",", "").lower()
        ]
        if not required:
            hit_ratio = 1.0 if re.sub(r"\s+", "", reference_answer)[:6] in norm_ans else 0.0
        else:
            hit_ratio = (len(required) - len(missing)) / len(required)

        if hit_ratio >= 0.999:
            label, score, reason = "CORRECT", 2, "参考答案全部关键数值与编号均准确命中。"
        elif hit_ratio >= 0.5:
            label, score, reason = "PARTIAL", 1, "命中部分指标，但遗漏部分子问数值。"
        else:
            label, score, reason = "INCORRECT", 0, "未包含参考答案的核心数值或定位到错误行。"
        return {
            "label": label,
            "score": score,
            "reason": reason,
            "missing_points": missing,
        }

    def get_run(self, name: str) -> dict[str, Any]:
        clean_name, run_dir = self._resolve_run_dir(name)
        man_path = run_dir / "manifest.json"
        sum_path = run_dir / "summary.json"
        if not man_path.is_file():
            raise StudioNotFoundError(f"{man_path} 不存在")
        if not sum_path.is_file():
            raise StudioNotFoundError(f"{sum_path} 不存在")
        return {
            "name": clean_name,
            "manifest": json.loads(man_path.read_text(encoding="utf-8")),
            "summary": json.loads(sum_path.read_text(encoding="utf-8")),
            "report_url": f"/api/runs/{urllib.parse.quote(clean_name)}/report",
        }

    def render_run_report_html(self, name: str) -> str:
        clean_name, run_dir = self._resolve_run_dir(name)
        runs_root = self.workspace / "runs"
        sibling = runs_root / f"{clean_name}_report.html"
        inside = run_dir / "report.html"
        if inside.is_file():
            return inside.read_text(encoding="utf-8")
        if sibling.is_file():
            return sibling.read_text(encoding="utf-8")

        from ragdoctor.report.html import render_html

        return render_html(run_dir)

    def trigger_demo_run(self) -> dict[str, Any]:
        from ragdoctor.demo import _ensure_cdocrag_mini, run_offline_showcase
        from ragdoctor.report.html import render_html

        out_dir = self.workspace / "runs" / "demo"
        html_path = self.workspace / "runs" / "demo_report.html"

        if self.workspace == REPO_ROOT:
            ds_dir = _ensure_cdocrag_mini()
            self._run_async(
                run_offline_showcase(
                    docs_dir=ds_dir, qa_path=ds_dir / "qa.jsonl", out_dir=out_dir
                )
            )
        else:
            ds_candidate = self.workspace / "datasets" / "cdocrag-mini"
            if (ds_candidate / "qa.jsonl").is_file():
                self._run_async(
                    run_offline_showcase(
                        docs_dir=ds_candidate,
                        qa_path=ds_candidate / "qa.jsonl",
                        out_dir=out_dir,
                    )
                )
            else:
                self._run_async(run_offline_showcase(out_dir=out_dir))

        html_content = render_html(out_dir)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(html_content, encoding="utf-8")
        data = self.get_run("demo")
        return {
            "status": "ok",
            "name": "demo",
            "report_url": "/api/runs/demo/report",
            "manifest": data["manifest"],
            "summary": data["summary"],
        }

    def compare_experiments(
        self,
        run_a: str,
        run_b: str,
        *,
        metric: str = "ndcg@10",
        pipeline_a: str | None = None,
        pipeline_b: str | None = None,
    ) -> dict[str, Any]:
        from ragdoctor.eval.runner import compare_runs

        if not run_a or not run_b:
            raise StudioBadRequestError("对比参数 run_a 与 run_b 不能为空")
        _, dir_a = self._resolve_run_dir(run_a)
        _, dir_b = self._resolve_run_dir(run_b)
        try:
            return compare_runs(
                dir_a,
                dir_b,
                pipeline_a=pipeline_a or None,
                pipeline_b=pipeline_b or None,
                metric=metric or "ndcg@10",
            )
        except (ValueError, FileNotFoundError) as exc:
            raise StudioBadRequestError(str(exc)) from exc

    # ------------------------------------------------------------------
    # 四、企业生产 TCO 人民币精算器与一键交付模板生成
    # ------------------------------------------------------------------
    def _build_deploy_snippets(
        self, recommended: str, host_hint: str = "http://127.0.0.1:7860"
    ) -> dict[str, str]:
        direct_cfg = BUILTIN_CONFIG_DIR / f"{recommended}.yaml"
        fallback_cfg = BUILTIN_CONFIG_DIR / "strong.yaml"
        if direct_cfg.is_file():
            yaml_code = direct_cfg.read_text(encoding="utf-8").strip()
        elif fallback_cfg.is_file():
            raw_yaml = fallback_cfg.read_text(encoding="utf-8").strip()
            yaml_code = (
                f"# RAGDoctor 推荐投产配置：{recommended}\n"
                + re.sub(r"^name:\s*\S+", f"name: {recommended}", raw_yaml, count=1, flags=re.M)
            )
        else:
            yaml_code = f"name: {recommended}\nparser:\n  name: pymupdf_struct\n"

        curl_code = (
            f'curl -X POST "{host_hint}/api/v1/ask" \\\n'
            '  -H "Content-Type: application/json" \\\n'
            "  -d '{\n"
            '    "question": "远航精密 2025 年度真空传输平台营业收入与毛利率各是多少？",\n'
            '    "corpus": "cdocrag-mini",\n'
            f'    "pipeline": "{recommended}",\n'
            '    "mode": "live"\n'
            "  }'"
        )

        python_code = (
            "import httpx\n\n"
            f'STUDIO_URL = "{host_hint}/api/v1/ask"\n\n'
            "def ask_ragdoctor(question: str, corpus: str = \"cdocrag-mini\") -> dict:\n"
            "    resp = httpx.post(\n"
            "        STUDIO_URL,\n"
            "        json={\n"
            "            \"question\": question,\n"
            "            \"corpus\": corpus,\n"
            f"            \"pipeline\": \"{recommended}\",\n"
            "            \"mode\": \"live\",\n"
            "        },\n"
            "        timeout=60.0,\n"
            "    )\n"
            "    resp.raise_for_status()\n"
            "    data = resp.json()\n"
            "    print(f\"回答: {data['answer']}\")\n"
            "    print(f\"引用页: {data['citations']} | 成本: ¥{data['cost_rmb']:.5f} | 延迟: {data['latency_ms']:.0f}ms\")\n"
            "    return data\n\n"
            "if __name__ == \"__main__\":\n"
            "    ask_ragdoctor(\"远航精密 2025 年度真空传输平台营业收入与毛利率各是多少？\")"
        )
        return {"yaml": yaml_code, "curl": curl_code, "python": python_code}

    def estimate_tco(
        self, payload: dict[str, Any], *, host_hint: str = "http://127.0.0.1:7860"
    ) -> dict[str, Any]:
        corpus_pages = int(payload.get("corpus_pages", 50000))
        monthly_new_pages = int(payload.get("monthly_new_pages", 5000))
        daily_queries = int(payload.get("daily_queries", 2000))
        quality_floor = float(payload.get("quality_floor", 0.80))
        if corpus_pages < 0 or monthly_new_pages < 0 or daily_queries < 0:
            raise StudioBadRequestError("页数与提问量参数不能为负数")
        if not 0.0 <= quality_floor <= 1.0:
            raise StudioBadRequestError("quality_floor 必须在 [0.0, 1.0] 之间")
        run_name = str(payload.get("run_name") or "").strip()

        raw_weights = payload.get("domain_weights") or {}
        w_map = {
            "text": max(0.0, float(raw_weights.get("text", 0.40))),
            "table": max(0.0, float(raw_weights.get("table", 0.30))),
            "scan": max(0.0, float(raw_weights.get("scan", 0.20))),
            "formula": max(0.0, float(raw_weights.get("formula", 0.10))),
        }
        w_sum = sum(w_map.values())
        if w_sum <= 0:
            w_map = {"text": 0.40, "table": 0.30, "scan": 0.20, "formula": 0.10}
            w_sum = 1.0
        domain_weights = {k: round(v / w_sum, 4) for k, v in w_map.items()}

        labels = {
            "baseline": "P1 Baseline（纯文本滑窗）",
            "strong": "P2 Strong（结构化表格 + 混合重排）",
            "smart": "P4 Smart（结构化 + 扫描页自适应视觉路由）",
            "visual": "P3 Visual（全量页面渲染 + 多模态 VLM）",
        }

        # 优先调用 ragdoctor.eval.tco.estimate_production_tco 权威精算核心
        try:
            from ragdoctor.eval.tco import estimate_production_tco

            summary_arg: Any = None
            calibrated_from: str | None = None
            if run_name:
                try:
                    _, rdir = self._resolve_run_dir(run_name)
                    loaded_sum = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
                    sum_pipes = {
                        b.get("pipeline") for b in (loaded_sum.get("buckets") or [])
                    }
                    # 若归档实验已覆盖 smart 则直接用实测档案；否则走完整四管线基准引擎并按需校准
                    if "smart" in sum_pipes:
                        summary_arg = loaded_sum
                        calibrated_from = run_name
                except Exception:
                    summary_arg = None

            tco_res = estimate_production_tco(
                summary_arg,
                corpus_pages=corpus_pages,
                monthly_new_pages=monthly_new_pages,
                daily_queries=daily_queries,
                domain_weights=domain_weights,
                quality_floor=quality_floor,
            )
            pipes_dict = tco_res.get("pipelines") or {}
            visual_annual = float(
                (pipes_dict.get("visual") or {}).get("annual_tco_rmb") or 0.0
            )
            pipe_rows: list[dict[str, Any]] = []
            order = [
                p for p in ("baseline", "strong", "smart", "visual") if p in pipes_dict
            ] + [p for p in pipes_dict if p not in ("baseline", "strong", "smart", "visual")]

            for pid in order:
                item = pipes_dict[pid]
                init_idx = float(item["initial_index_rmb"])
                inc_idx = float(item["monthly_index_rmb"])
                q_month = float(item["monthly_query_rmb"])
                monthly_opex = inc_idx + q_month
                monthly_amortized = (init_idx / 12.0) + monthly_opex
                annual_total = float(item["annual_tco_rmb"])
                saved_rmb = visual_annual - annual_total if visual_annual > 0 else 0.0
                saved_pct = (saved_rmb / visual_annual * 100.0) if visual_annual > 0 else 0.0
                pipe_rows.append(
                    {
                        "pipeline": pid,
                        "label": labels.get(pid, pid),
                        "cost_per_1k_pages_rmb": round(float(item["cost_per_1k_pages_rmb"]), 4),
                        "cost_per_query_rmb": round(float(item["mean_rmb"]), 6),
                        "initial_index_rmb": round(init_idx, 2),
                        "monthly_incremental_index_rmb": round(inc_idx, 2),
                        "monthly_index_rmb": round(inc_idx, 2),
                        "monthly_query_rmb": round(q_month, 2),
                        "monthly_opex_rmb": round(monthly_opex, 2),
                        "monthly_total_rmb": round(monthly_amortized, 2),
                        "annual_total_rmb": round(annual_total, 2),
                        "annual_tco_rmb": round(annual_total, 2),
                        "estimated_quality": round(float(item["weighted_accuracy"]), 4),
                        "weighted_accuracy": round(float(item["weighted_accuracy"]), 4),
                        "domain_scores": {
                            k: round(float(v), 4)
                            for k, v in (item.get("domain_accuracy") or {}).items()
                        },
                        "meets_quality_floor": bool(item["meets_quality_floor"]),
                        "savings_vs_visual_pct": round(saved_pct, 1),
                        "annual_savings_vs_visual_rmb": round(saved_rmb, 2),
                    }
                )

            rec_id = str(tco_res["recommended_pipeline"])
            reason = str(tco_res["reason"])
            snippets = self._build_deploy_snippets(rec_id, host_hint=host_hint)
            return {
                "engine": "ragdoctor.eval.tco",
                "spec_version": tco_res.get("spec_version", "tco-v1"),
                "inputs": {
                    "corpus_pages": corpus_pages,
                    "monthly_new_pages": monthly_new_pages,
                    "daily_queries": daily_queries,
                    "monthly_queries": daily_queries * 30,
                    "domain_weights": domain_weights,
                    "quality_floor": quality_floor,
                    "calibrated_from_run": calibrated_from,
                },
                "pipelines": pipe_rows,
                "by_pipeline": {r["pipeline"]: r for r in pipe_rows},
                "ranking": tco_res.get("ranking", [r["pipeline"] for r in pipe_rows]),
                "recommended_pipeline": rec_id,
                "recommendation_reason": reason,
                "reason": reason,
                "recommended_command": tco_res.get("recommended_command", ""),
                "deploy_snippets": snippets,
            }
        except ImportError:
            pass

        # 内置独立兜底计算引擎（当 ragdoctor.eval.tco 尚未安装时无缝回退）
        index_per_1k_rmb = {"baseline": 0.0455, "strong": 0.0490, "visual": 2.6650}
        query_mean_rmb = {"baseline": 0.00316, "strong": 0.00293, "visual": 0.00615}
        domain_quality: dict[str, dict[str, float]] = {
            "baseline": {"text": 0.95, "table": 0.30, "scan": 0.00, "formula": 0.70},
            "strong": {"text": 0.98, "table": 0.95, "scan": 0.00, "formula": 0.92},
            "visual": {"text": 0.92, "table": 0.90, "scan": 0.95, "formula": 0.90},
        }
        scan_ratio = min(1.0, domain_weights["scan"] * 1.05 + 0.02 if domain_weights["scan"] > 0 else 0.0)
        index_per_1k_rmb["smart"] = (
            (1.0 - scan_ratio) * index_per_1k_rmb["strong"]
            + scan_ratio * index_per_1k_rmb["visual"]
        )
        query_mean_rmb["smart"] = (
            (1.0 - scan_ratio) * query_mean_rmb["strong"]
            + scan_ratio * (query_mean_rmb["visual"] + 0.00035)
        )
        domain_quality["smart"] = {
            "text": 0.98,
            "table": 0.95,
            "scan": 0.93,
            "formula": 0.92,
        }

        monthly_queries = daily_queries * 30
        fallback_rows: list[dict[str, Any]] = []
        for pid in ("baseline", "strong", "smart", "visual"):
            init_idx = (corpus_pages / 1000.0) * index_per_1k_rmb[pid]
            inc_idx = (monthly_new_pages / 1000.0) * index_per_1k_rmb[pid]
            q_month = monthly_queries * query_mean_rmb[pid]
            monthly_opex = inc_idx + q_month
            monthly_amortized = (init_idx / 12.0) + monthly_opex
            annual_total = init_idx + 12.0 * monthly_opex
            est_qual = sum(domain_weights[d] * domain_quality[pid][d] for d in domain_weights)
            fallback_rows.append(
                {
                    "pipeline": pid,
                    "label": labels[pid],
                    "cost_per_1k_pages_rmb": round(index_per_1k_rmb[pid], 4),
                    "cost_per_query_rmb": round(query_mean_rmb[pid], 6),
                    "initial_index_rmb": round(init_idx, 2),
                    "monthly_incremental_index_rmb": round(inc_idx, 2),
                    "monthly_index_rmb": round(inc_idx, 2),
                    "monthly_query_rmb": round(q_month, 2),
                    "monthly_opex_rmb": round(monthly_opex, 2),
                    "monthly_total_rmb": round(monthly_amortized, 2),
                    "annual_total_rmb": round(annual_total, 2),
                    "annual_tco_rmb": round(annual_total, 2),
                    "estimated_quality": round(est_qual, 4),
                    "weighted_accuracy": round(est_qual, 4),
                    "domain_scores": domain_quality[pid],
                    "meets_quality_floor": est_qual + 1e-9 >= quality_floor,
                }
            )

        visual_annual = next(r["annual_total_rmb"] for r in fallback_rows if r["pipeline"] == "visual")
        for r in fallback_rows:
            saved = (visual_annual - r["annual_total_rmb"]) / visual_annual * 100.0 if visual_annual > 0 else 0.0
            r["savings_vs_visual_pct"] = round(saved, 1)
            r["annual_savings_vs_visual_rmb"] = round(visual_annual - r["annual_total_rmb"], 2)

        qualified = [r for r in fallback_rows if r["meets_quality_floor"]]
        best = (
            min(qualified, key=lambda r: (r["annual_total_rmb"], -r["estimated_quality"]))
            if qualified
            else max(fallback_rows, key=lambda r: (r["estimated_quality"], -r["annual_total_rmb"]))
        )
        rec_id = best["pipeline"]
        reason = (
            f"推荐投产 {best['label']}：预估综合达标率 {best['estimated_quality'] * 100:.1f}%，"
            f"月均摊销 ¥{best['monthly_total_rmb']:,.2f}，首年总 TCO ¥{best['annual_total_rmb']:,.2f}。"
        )
        snippets = self._build_deploy_snippets(rec_id, host_hint=host_hint)
        return {
            "engine": "studio_builtin_v1",
            "inputs": {
                "corpus_pages": corpus_pages,
                "monthly_new_pages": monthly_new_pages,
                "daily_queries": daily_queries,
                "monthly_queries": monthly_queries,
                "domain_weights": domain_weights,
                "quality_floor": quality_floor,
                "calibrated_from_run": None,
            },
            "pipelines": fallback_rows,
            "by_pipeline": {r["pipeline"]: r for r in fallback_rows},
            "recommended_pipeline": rec_id,
            "recommendation_reason": reason,
            "reason": reason,
            "deploy_snippets": snippets,
        }

    # ------------------------------------------------------------------
    # 五、系统环境与密钥就绪自检（零重依赖快速探测）
    # ------------------------------------------------------------------
    @staticmethod
    def _ping_gateway(url: str, key: str, *, env_name: str = "", timeout: float = 8.0) -> tuple[bool, str]:
        try:
            resp = httpx.get(url, headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
            if resp.status_code == 200:
                if env_name == "SILICONFLOW_API_KEY":
                    probe = httpx.post(
                        "https://api.siliconflow.cn/v1/embeddings",
                        headers={"Authorization": f"Bearer {key}"},
                        json={"model": "BAAI/bge-m3", "input": ["ping"]},
                        timeout=timeout,
                    )
                    if probe.status_code == 402:
                        return False, "HTTP 402 账户余额为 0（免费模型亦需余额 > 0；离线引擎不受影响）"
                return True, "鉴权与额度正常 (HTTP 200)"
            return False, f"HTTP {resp.status_code}（密钥可能失效或配额受限）"
        except httpx.HTTPError as exc:
            return False, f"网络不可达 ({type(exc).__name__})"

    def doctor(self, *, ping: bool = False) -> dict[str, Any]:
        load_env_file()
        checks: list[dict[str, str]] = [
            {
                "category": "运行环境",
                "item": "Python 运行时",
                "status": "OK",
                "note": f"Python {platform.python_version()} ({platform.system()}) · RAGDoctor v{__version__}",
            }
        ]

        core_ok = True
        for mod_name, label, required in (
            ("fitz", "PyMuPDF（PDF 解析与实时物理页渲染）", True),
            ("faiss", "faiss-cpu（内存稠密向量检索）", True),
            ("bm25s", "bm25s + jieba（中文稀疏混合检索）", True),
            ("sentence_transformers", "sentence-transformers（本地 GPU ColQwen 可选）", False),
        ):
            found = importlib.util.find_spec(mod_name) is not None
            if required and not found:
                core_ok = False
            status = "OK" if found else ("MISSING" if required else "OPTIONAL")
            note = (
                "已安装就绪"
                if found
                else ("缺失（请执行 uv sync）" if required else "未安装（默认走云端/离线侧车免装）")
            )
            checks.append({"category": "依赖包", "item": label, "status": status, "note": note})

        mineru_bin = shutil.which("mineru")
        checks.append(
            {
                "category": "可选工具",
                "item": "mineru CLI（重型版面解析器）",
                "status": "OK" if mineru_bin else "OPTIONAL",
                "note": f"已就绪 ({mineru_bin})" if mineru_bin else "未装（自动回退内置 pymupdf_struct 几何表格解析）",
            }
        )

        tok_ok = tokenizer_asset_path("BAAI/bge-m3").is_file()
        checks.append(
            {
                "category": "本地资产",
                "item": "BAAI/bge-m3 分词器缓存",
                "status": "OK" if tok_ok else "WARN",
                "note": "已缓存（100% 离线可用）" if tok_ok else "未缓存（离线模式自动回退字符级分词器）",
            }
        )

        cdoc_qa = self.workspace / "datasets" / "cdocrag-mini" / "qa.jsonl"
        checks.append(
            {
                "category": "基准数据",
                "item": "CDocRAG-mini 四域数据集",
                "status": "OK" if cdoc_qa.is_file() else "OPTIONAL",
                "note": "已就绪（8 PDF / 40 道四域考题）" if cdoc_qa.is_file() else "首次竞技或点击重跑基准将自动生成",
            }
        )

        keys_status: dict[str, bool] = {}
        for env_name, desc, url in _KNOWN_KEYS:
            val = os.environ.get(env_name, "").strip()
            if not val:
                keys_status[env_name] = False
                checks.append(
                    {
                        "category": "API 密钥",
                        "item": env_name,
                        "status": "OPTIONAL",
                        "note": f"未配置（已隐藏明文）· {desc}",
                    }
                )
            elif ping:
                ok, msg = self._ping_gateway(url, val, env_name=env_name)
                keys_status[env_name] = ok
                checks.append(
                    {
                        "category": "API 密钥",
                        "item": env_name,
                        "status": "OK" if ok else "WARN",
                        "note": f"{msg} · {desc}",
                    }
                )
            else:
                keys_status[env_name] = True
                checks.append(
                    {
                        "category": "API 密钥",
                        "item": env_name,
                        "status": "OK",
                        "note": f"已配置环境变量（点击右上角「实测网关连通性」可在线探活）· {desc}",
                    }
                )

        rec_cmds = [
            "uv run ragdoctor demo --open",
            "uv run ragdoctor doctor --ping",
            "uv run ragdoctor run --docs examples --qa examples/qa.jsonl --pipelines baseline,strong,visual --out runs/exp1",
        ]
        return {
            "ragdoctor_version": __version__,
            "python_version": platform.python_version(),
            "platform": platform.system(),
            "ping_tested": ping,
            "ready_offline": core_ok,
            "ready_live": any(keys_status.values()),
            "checks": checks,
            "keys": keys_status,
            "recommended_commands": rec_cmds,
        }

    # ------------------------------------------------------------------
    # 六、统一 HTTP 请求分发器（纯内存可测）与前端工作台渲染
    # ------------------------------------------------------------------
    def get_index_html(self) -> str:
        return _STUDIO_HTML.replace("__RAGDOCTOR_VERSION__", __version__)

    @staticmethod
    def _parse_json_body(body: bytes | str | dict[str, Any] | None) -> dict[str, Any]:
        if body is None:
            return {}
        if isinstance(body, dict):
            return body
        if isinstance(body, bytes):
            if len(body) > MAX_REQUEST_BODY_BYTES:
                raise StudioPayloadTooLargeError("请求体超过允许的最大大小限制")
            text = body.decode("utf-8") if body else ""
        else:
            text = str(body)
        if not text.strip():
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise StudioBadRequestError(f"JSON 格式不合法: {exc}") from exc
        if not isinstance(parsed, dict):
            raise StudioBadRequestError("JSON 请求体顶层必须为对象 (object)")
        return parsed

    def handle_request(
        self,
        method: str,
        target: str,
        body: bytes | str | dict[str, Any] | None = None,
        *,
        host_header: str = "127.0.0.1:7860",
    ) -> StudioResponse:
        verb = method.upper().strip()
        parsed_url = urllib.parse.urlsplit(target)
        path = parsed_url.path or "/"
        if path != "/" and path.endswith("/"):
            path = path.rstrip("/")
        qs = urllib.parse.parse_qs(parsed_url.query, keep_blank_values=False)

        def _q1(key: str, default: str = "") -> str:
            vals = qs.get(key)
            return vals[0] if vals else default

        try:
            if verb == "OPTIONS":
                return StudioResponse(status=204, content_type="text/plain", body=b"")

            if verb in ("GET", "HEAD") and path in ("/", "/index.html"):
                html_bytes = self.get_index_html().encode("utf-8")
                return StudioResponse(
                    status=200,
                    content_type="text/html; charset=utf-8",
                    body=b"" if verb == "HEAD" else html_bytes,
                    headers={"Cache-Control": "no-cache"},
                )

            if verb == "GET" and path == "/api/health":
                return StudioResponse.make_json(
                    {"status": "ok", "version": __version__, "service": "ragdoctor-studio"}
                )

            if verb == "GET" and path == "/api/corpora":
                return StudioResponse.make_json(self.list_corpora())

            if verb == "POST" and path == "/api/upload-pdf":
                data = self._parse_json_body(body)
                res = self.upload_pdf(
                    filename=str(data.get("filename") or ""),
                    content_b64=str(data.get("content_b64") or ""),
                )
                return StudioResponse.make_json(res)

            if verb == "GET" and path == "/api/pdf-page":
                png_bytes = self.render_pdf_page(
                    corpus=_q1("corpus", "cdocrag-mini"),
                    doc=_q1("doc", ""),
                    page=int(_q1("page", "1")),
                    dpi=int(_q1("dpi", "130")),
                )
                return StudioResponse(
                    status=200,
                    content_type="image/png",
                    body=png_bytes,
                    headers={"Cache-Control": "public, max-age=120"},
                )

            if verb == "POST" and path == "/api/arena":
                data = self._parse_json_body(body)
                return StudioResponse.make_json(self.arena(data))

            if verb == "POST" and path == "/api/v1/ask":
                data = self._parse_json_body(body)
                return StudioResponse.make_json(self.ask_v1(data))

            if verb == "GET" and path == "/api/runs":
                return StudioResponse.make_json(self.list_runs())

            if verb == "POST" and path == "/api/run-demo":
                return StudioResponse.make_json(self.trigger_demo_run())

            if verb == "GET" and path.startswith("/api/runs/"):
                tail = urllib.parse.unquote(path[len("/api/runs/") :])
                if tail.endswith("/report"):
                    run_name = tail[: -len("/report")]
                    html_rep = self.render_run_report_html(run_name).encode("utf-8")
                    return StudioResponse(
                        status=200,
                        content_type="text/html; charset=utf-8",
                        body=html_rep,
                    )
                return StudioResponse.make_json(self.get_run(tail))

            if verb == "GET" and path == "/api/compare":
                diff = self.compare_experiments(
                    run_a=_q1("run_a", ""),
                    run_b=_q1("run_b", ""),
                    metric=_q1("metric", "ndcg@10"),
                    pipeline_a=_q1("pipeline_a", "") or None,
                    pipeline_b=_q1("pipeline_b", "") or None,
                )
                return StudioResponse.make_json(diff)

            if verb == "POST" and path == "/api/tco":
                data = self._parse_json_body(body)
                scheme_host = (
                    host_header
                    if host_header.startswith(("http://", "https://"))
                    else f"http://{host_header}"
                )
                return StudioResponse.make_json(
                    self.estimate_tco(data, host_hint=scheme_host)
                )

            if verb == "GET" and path == "/api/doctor":
                ping_flag = _q1("ping", "0").strip().lower() in ("1", "true", "yes")
                return StudioResponse.make_json(self.doctor(ping=ping_flag))

            return StudioResponse.make_json(
                {"error": f"未知接口路径: {verb} {path}", "type": "NotFound"}, status=404
            )

        except StudioPayloadTooLargeError as exc:
            return StudioResponse.make_json(
                {"error": str(exc), "type": "PayloadTooLarge"}, status=413
            )
        except StudioForbiddenError as exc:
            return StudioResponse.make_json(
                {"error": str(exc), "type": "Forbidden"}, status=403
            )
        except StudioNotFoundError as exc:
            return StudioResponse.make_json(
                {"error": str(exc), "type": "NotFound"}, status=404
            )
        except (StudioBadRequestError, ValueError) as exc:
            return StudioResponse.make_json(
                {"error": str(exc), "type": "BadRequest"}, status=400
            )
        except FileNotFoundError as exc:
            return StudioResponse.make_json(
                {"error": str(exc), "type": "NotFound"}, status=404
            )
        except Exception as exc:
            return StudioResponse.make_json(
                {"error": f"{type(exc).__name__}: {exc}", "type": "InternalError"}, status=500
            )


def _make_http_handler(studio_app: StudioApp) -> type[BaseHTTPRequestHandler]:
    class _StudioRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if os.environ.get("RAGDOCTOR_STUDIO_LOG", "").strip() == "1":
                super().log_message(format, *args)

        def _dispatch(self, method: str) -> None:
            content_length = int(self.headers.get("Content-Length") or 0)
            if content_length > MAX_REQUEST_BODY_BYTES:
                resp = StudioResponse.make_json(
                    {"error": "请求体超过最大允许上限 (45MB)", "type": "PayloadTooLarge"},
                    status=413,
                )
            else:
                body = self.rfile.read(content_length) if content_length > 0 else b""
                host_hdr = self.headers.get("Host") or f"{self.server.server_address[0]}:{self.server.server_address[1]}"
                resp = studio_app.handle_request(method, self.path, body, host_header=host_hdr)

            self.send_response(resp.status)
            self.send_header("Content-Type", resp.content_type)
            self.send_header("Content-Length", str(len(resp.body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Connection", "close")
            for k, v in resp.headers.items():
                self.send_header(k, v)
            self.end_headers()
            if method != "HEAD" and resp.body:
                self.wfile.write(resp.body)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_HEAD(self) -> None:  # noqa: N802
            self._dispatch("HEAD")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._dispatch("OPTIONS")

    return _StudioRequestHandler


class _StudioThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_studio_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    workspace: Path | None = None,
) -> tuple[ThreadingHTTPServer, StudioApp]:
    """创建（但不阻塞启动）RAGDoctor Studio HTTP 服务器与核心实例。

    ``port=0`` 时由操作系统自动分配空闲端口（``server.server_port``），方便并发单测。
    """
    app = StudioApp(workspace=workspace)
    handler_cls = _make_http_handler(app)
    server = _StudioThreadingHTTPServer((host, port), handler_cls)
    return server, app


def run_studio(
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    open_browser: bool = True,
    workspace: Path | None = None,
) -> None:
    """启动交互式 RAGDoctor Studio Web 工作台与 REST API 微服务。"""
    try:
        server, app = create_studio_server(host=host, port=port, workspace=workspace)
    except OSError:
        if port != 0:
            server, app = create_studio_server(host=host, port=0, workspace=workspace)
        else:
            raise

    actual_port = server.server_address[1]
    browser_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{browser_host}:{actual_port}"

    print(f"\n  ⚡ RAGDoctor Studio v{__version__} 已启动")
    print(f"  ├─ 交互式工作台 : {url}")
    print(f"  ├─ 生产问答 API : POST {url}/api/v1/ask")
    print("  └─ 按 Ctrl+C 安全停止服务\n")

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭 RAGDoctor Studio...")
    finally:
        server.server_close()
        app.close()


# ======================================================================================
# 内嵌零外部依赖单页 Web 产品工作台（Linear / Raycast / Langfuse / Vercel AI Playground 风格）
# ======================================================================================
_STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RAGDoctor Studio · 复杂文档 RAG 诊断工作台与投产交付中心</title>
<style>
:root {
  --bg-app: #f6f8fb;
  --bg-sidebar: rgba(255, 255, 255, 0.86);
  --bg-card: #ffffff;
  --bg-subtle: #f1f4f9;
  --bg-elevated: #ffffff;
  --bg-code: #0f172a;
  --text-primary: #0f172a;
  --text-secondary: #475569;
  --text-muted: #64748b;
  --border-subtle: #e2e8f0;
  --border-strong: #cbd5e1;
  --accent: #4f46e5;
  --accent-hover: #4338ca;
  --accent-soft: rgba(79, 70, 229, 0.09);
  --accent-border: rgba(79, 70, 229, 0.28);
  --emerald: #059669;
  --emerald-soft: rgba(5, 150, 105, 0.10);
  --amber: #d97706;
  --amber-soft: rgba(217, 119, 6, 0.11);
  --rose: #e11d48;
  --rose-soft: rgba(225, 29, 72, 0.10);
  --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04), 0 1px 1px rgba(15, 23, 42, 0.02);
  --shadow-md: 0 8px 24px -4px rgba(15, 23, 42, 0.07), 0 2px 6px -1px rgba(15, 23, 42, 0.04);
  --shadow-lg: 0 20px 44px -10px rgba(15, 23, 42, 0.16);
  --glow-1: radial-gradient(600px circle at 18% 0%, rgba(99, 102, 241, 0.09), transparent 65%);
  --glow-2: radial-gradient(520px circle at 88% 8%, rgba(14, 165, 233, 0.08), transparent 65%);
  --radius-sm: 8px;
  --radius-md: 12px;
  --radius-lg: 16px;
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  --font-mono: "JetBrains Mono", "SF Mono", "Cascadia Mono", Consolas, "Liberation Mono", Menlo, monospace;
}

html[data-theme="dark"] {
  --bg-app: #090b10;
  --bg-sidebar: rgba(15, 18, 26, 0.88);
  --bg-card: #111520;
  --bg-subtle: #181d2c;
  --bg-elevated: #161b29;
  --bg-code: #07090e;
  --text-primary: #f1f5f9;
  --text-secondary: #94a3b8;
  --text-muted: #64748b;
  --border-subtle: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(255, 255, 255, 0.15);
  --accent: #6366f1;
  --accent-hover: #818cf8;
  --accent-soft: rgba(99, 102, 241, 0.15);
  --accent-border: rgba(99, 102, 241, 0.38);
  --emerald: #10b981;
  --emerald-soft: rgba(16, 185, 129, 0.15);
  --amber: #f59e0b;
  --amber-soft: rgba(245, 158, 11, 0.15);
  --rose: #fb7185;
  --rose-soft: rgba(251, 113, 133, 0.15);
  --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.35);
  --shadow-md: 0 10px 28px -6px rgba(0, 0, 0, 0.55);
  --shadow-lg: 0 24px 52px -10px rgba(0, 0, 0, 0.75);
  --glow-1: radial-gradient(640px circle at 20% 0%, rgba(99, 102, 241, 0.13), transparent 65%);
  --glow-2: radial-gradient(540px circle at 85% 6%, rgba(16, 185, 129, 0.08), transparent 65%);
}

* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: var(--font-sans);
  background-color: var(--bg-app);
  background-image: var(--glow-1), var(--glow-2);
  background-attachment: fixed;
  color: var(--text-primary);
  line-height: 1.55;
  min-height: 100vh;
  display: flex;
  -webkit-font-smoothing: antialiased;
}
.mono {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}

/* 左侧精致工作台导航 */
.sidebar {
  width: 252px;
  flex-shrink: 0;
  background: var(--bg-sidebar);
  backdrop-filter: blur(18px);
  border-right: 1px solid var(--border-subtle);
  display: flex;
  flex-direction: column;
  padding: 20px 14px;
  position: sticky;
  top: 0;
  height: 100vh;
  z-index: 30;
}
.brand {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 4px 10px 18px;
  border-bottom: 1px solid var(--border-subtle);
  margin-bottom: 16px;
}
.brand-logo {
  width: 34px;
  height: 34px;
  border-radius: 10px;
  background: linear-gradient(135deg, #4f46e5 0%, #0ea5e9 100%);
  display: flex;
  align-items: center;
  justify-content: center;
  color: #fff;
  box-shadow: 0 4px 12px rgba(79, 70, 229, 0.32);
  flex-shrink: 0;
}
.brand-title {
  font-weight: 700;
  font-size: 15.5px;
  letter-spacing: -0.02em;
  display: flex;
  align-items: center;
  gap: 6px;
}
.badge-studio {
  font-size: 10px;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 99px;
  background: var(--accent-soft);
  color: var(--accent);
  border: 1px solid var(--accent-border);
  letter-spacing: 0.04em;
}
.brand-sub {
  font-size: 11.5px;
  color: var(--text-muted);
  margin-top: 1px;
}

.nav-section-label {
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--text-muted);
  padding: 6px 10px;
}
.nav-list {
  display: flex;
  flex-direction: column;
  gap: 4px;
  flex: 1;
}
.nav-btn {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  border: 1px solid transparent;
  background: transparent;
  color: var(--text-secondary);
  padding: 9px 11px;
  border-radius: var(--radius-sm);
  font-size: 13.5px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.15s ease;
  text-align: left;
  font-family: inherit;
}
.nav-btn:hover {
  background: var(--bg-subtle);
  color: var(--text-primary);
}
.nav-btn.active {
  background: var(--accent-soft);
  color: var(--accent);
  border-color: var(--accent-border);
  font-weight: 600;
}
.nav-btn-left {
  display: flex;
  align-items: center;
  gap: 9px;
}
.kbd-hint {
  font-family: var(--font-mono);
  font-size: 10.5px;
  padding: 1px 5px;
  border-radius: 5px;
  background: var(--bg-subtle);
  color: var(--text-muted);
  border: 1px solid var(--border-subtle);
}

.sidebar-footer {
  border-top: 1px solid var(--border-subtle);
  padding-top: 14px;
  display: flex;
  flex-direction: column;
  gap: 9px;
}
.api-mini-card {
  background: var(--bg-subtle);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  padding: 9px 11px;
  font-size: 11.5px;
}
.api-mini-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 4px;
}
.dot-live {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--emerald);
  display: inline-block;
  box-shadow: 0 0 0 3px var(--emerald-soft);
}
.theme-btn {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  padding: 8px 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-subtle);
  background: var(--bg-card);
  color: var(--text-secondary);
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.15s;
  font-family: inherit;
}
.theme-btn:hover {
  border-color: var(--border-strong);
  color: var(--text-primary);
}

/* 主视图画布 */
.main-stage {
  flex: 1;
  min-width: 0;
  padding: 26px 32px 56px;
  max-width: 1520px;
  margin: 0 auto;
}
.view-panel { display: none; animation: fadeIn 0.18s ease; }
.view-panel.active { display: block; }
@keyframes fadeIn {
  from { opacity: 0; transform: translateY(4px); }
  to { opacity: 1; transform: translateY(0); }
}

.page-header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 20px;
  flex-wrap: wrap;
}
.page-title {
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.025em;
  display: flex;
  align-items: center;
  gap: 10px;
}
.page-subtitle {
  font-size: 13.5px;
  color: var(--text-secondary);
  margin-top: 4px;
}

/* 通用卡片与按钮组件 */
.card {
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md);
  box-shadow: var(--shadow-sm);
  padding: 18px 20px;
  margin-bottom: 16px;
}
.card-title {
  font-size: 14px;
  font-weight: 600;
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  padding: 8px 15px;
  border-radius: var(--radius-sm);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  border: 1px solid var(--border-subtle);
  background: var(--bg-card);
  color: var(--text-primary);
  transition: all 0.15s;
  font-family: inherit;
  text-decoration: none;
}
.btn:hover:not(:disabled) {
  border-color: var(--border-strong);
  background: var(--bg-subtle);
}
.btn:disabled { opacity: 0.55; cursor: not-allowed; }
.btn-primary {
  background: var(--accent);
  color: #ffffff;
  border-color: var(--accent);
  box-shadow: 0 2px 8px rgba(79, 70, 229, 0.28);
}
.btn-primary:hover:not(:disabled) {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
}
.btn-sm { padding: 5px 10px; font-size: 12px; }

/* 顶部竞技场配置栏 */
.arena-toolbar {
  display: grid;
  grid-template-columns: 1.2fr auto 1.5fr;
  gap: 16px;
  align-items: end;
}
@media (max-width: 1120px) {
  .arena-toolbar { grid-template-columns: 1fr; }
}
.field-label {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--text-secondary);
  margin-bottom: 6px;
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.select-input, .text-input {
  width: 100%;
  padding: 8px 11px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-subtle);
  background: var(--bg-subtle);
  color: var(--text-primary);
  font-size: 13px;
  font-family: inherit;
  outline: none;
  transition: border-color 0.15s;
}
.select-input:focus, .text-input:focus, .question-box:focus {
  border-color: var(--accent);
  background: var(--bg-card);
}
.seg-group {
  display: inline-flex;
  background: var(--bg-subtle);
  padding: 3px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-subtle);
}
.seg-btn {
  border: none;
  background: transparent;
  color: var(--text-secondary);
  padding: 6px 12px;
  border-radius: 6px;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
  font-family: inherit;
  transition: all 0.14s;
}
.seg-btn.active {
  background: var(--bg-card);
  color: var(--accent);
  box-shadow: var(--shadow-sm);
}

.pipe-check-row {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
}
.pipe-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 11px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-subtle);
  background: var(--bg-subtle);
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  user-select: none;
  transition: all 0.14s;
}
.pipe-chip input { accent-color: var(--accent); cursor: pointer; }
.pipe-chip.checked {
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: var(--accent);
  font-weight: 600;
}

/* PDF 拖拽上传区与文档列表 */
.upload-zone {
  margin-top: 12px;
  border: 1.5px dashed var(--border-strong);
  border-radius: var(--radius-md);
  padding: 14px 18px;
  background: var(--bg-subtle);
  display: none;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  transition: all 0.15s;
}
.upload-zone.open { display: flex; }
.upload-zone.dragover {
  border-color: var(--accent);
  background: var(--accent-soft);
}
.corpus-docs-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 11px;
  padding-top: 10px;
  border-top: 1px dashed var(--border-subtle);
}
.doc-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 11.5px;
  padding: 3px 9px;
  border-radius: 99px;
  background: var(--bg-subtle);
  border: 1px solid var(--border-subtle);
  color: var(--text-secondary);
  cursor: pointer;
  transition: all 0.14s;
}
.doc-pill:hover {
  border-color: var(--accent);
  color: var(--accent);
}

/* 五大经典考题胶囊 */
.preset-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 12px;
}
.preset-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 12px;
  border-radius: 99px;
  border: 1px solid var(--border-subtle);
  background: var(--bg-subtle);
  color: var(--text-primary);
  font-size: 12.5px;
  cursor: pointer;
  transition: all 0.15s;
  font-family: inherit;
}
.preset-pill:hover {
  border-color: var(--accent);
  background: var(--accent-soft);
}
.preset-pill.active {
  border-color: var(--accent);
  background: var(--accent-soft);
  color: var(--accent);
  font-weight: 600;
}
.domain-tag {
  font-size: 10.5px;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 99px;
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
}

.question-box {
  width: 100%;
  min-height: 76px;
  padding: 11px 13px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-subtle);
  background: var(--bg-subtle);
  color: var(--text-primary);
  font-size: 14px;
  font-family: inherit;
  resize: vertical;
  outline: none;
}
.arena-meta-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-top: 11px;
  flex-wrap: wrap;
}
.insight-banner {
  font-size: 12.5px;
  color: var(--text-secondary);
  background: var(--accent-soft);
  border: 1px solid var(--accent-border);
  padding: 8px 12px;
  border-radius: var(--radius-sm);
  margin-top: 10px;
  display: none;
}
.insight-banner.show { display: block; }

/* 并排竞技结果卡片网格 */
.arena-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(330px, 1fr));
  gap: 16px;
  align-items: stretch;
}
.pipe-result-card {
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md);
  box-shadow: var(--shadow-md);
  display: flex;
  flex-direction: column;
  overflow: hidden;
  transition: transform 0.16s ease, border-color 0.16s ease;
}
.pipe-result-card.highlight-correct {
  border-color: rgba(16, 185, 129, 0.45);
}
.pipe-card-head {
  padding: 13px 16px;
  border-bottom: 1px solid var(--border-subtle);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  background: var(--bg-subtle);
}
.pipe-name-wrap {
  display: flex;
  align-items: center;
  gap: 7px;
  font-weight: 700;
  font-size: 14px;
}
.status-pill {
  font-size: 11px;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 99px;
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.st-ok { background: var(--emerald-soft); color: var(--emerald); }
.st-warn { background: var(--amber-soft); color: var(--amber); }
.st-err { background: var(--rose-soft); color: var(--rose); }
.st-muted { background: var(--bg-card); color: var(--text-muted); border: 1px solid var(--border-subtle); }

.pipe-kpi-strip {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  border-bottom: 1px solid var(--border-subtle);
  background: var(--bg-card);
}
.pipe-kpi-cell {
  padding: 8px 12px;
  border-right: 1px solid var(--border-subtle);
}
.pipe-kpi-cell:last-child { border-right: none; }
.kpi-lbl { font-size: 10.5px; color: var(--text-muted); }
.kpi-val { font-size: 13px; font-weight: 700; margin-top: 1px; }

.pipe-answer-body {
  padding: 15px 16px;
  font-size: 13.8px;
  line-height: 1.65;
  flex: 1;
  white-space: pre-wrap;
  word-break: break-word;
}
.cite-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 1px 8px;
  margin: 0 2px;
  border-radius: 99px;
  background: var(--accent-soft);
  border: 1px solid var(--accent-border);
  color: var(--accent);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.14s;
}
.cite-chip:hover {
  background: var(--accent);
  color: #fff;
}

/* 真实 PDF 页面缩略图胶片横条 */
.thumb-section {
  padding: 11px 16px 13px;
  border-top: 1px solid var(--border-subtle);
  background: var(--bg-subtle);
}
.thumb-strip-title {
  font-size: 11px;
  font-weight: 600;
  color: var(--text-secondary);
  margin-bottom: 8px;
  display: flex;
  justify-content: space-between;
}
.thumb-strip {
  display: flex;
  gap: 9px;
  overflow-x: auto;
  padding-bottom: 4px;
}
.thumb-item {
  flex: 0 0 92px;
  border-radius: 7px;
  border: 1.5px solid var(--border-subtle);
  background: var(--bg-card);
  overflow: hidden;
  cursor: zoom-in;
  position: relative;
  transition: transform 0.15s, border-color 0.15s;
}
.thumb-item:hover {
  transform: translateY(-2px);
  border-color: var(--accent);
}
.thumb-item.gold-hit {
  border-color: var(--emerald);
  box-shadow: 0 0 0 2px var(--emerald-soft);
}
.thumb-item img {
  width: 100%;
  height: 118px;
  object-fit: cover;
  object-position: top center;
  display: block;
  background: #e2e8f0;
}
.thumb-cap {
  font-size: 10px;
  padding: 3px 5px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  color: var(--text-secondary);
  border-top: 1px solid var(--border-subtle);
}
.gold-ribbon {
  position: absolute;
  top: 4px;
  right: 4px;
  background: var(--emerald);
  color: #fff;
  font-size: 9.5px;
  font-weight: 700;
  padding: 1px 5px;
  border-radius: 4px;
}

.snippets-details {
  border-top: 1px solid var(--border-subtle);
  padding: 8px 16px;
  font-size: 12px;
  background: var(--bg-card);
}
.snippets-details summary {
  cursor: pointer;
  color: var(--text-muted);
  font-weight: 600;
  user-select: none;
}
.snippet-box {
  margin-top: 7px;
  padding: 7px 9px;
  border-radius: 6px;
  background: var(--bg-subtle);
  font-size: 11.5px;
  color: var(--text-secondary);
  line-height: 1.5;
}

/* 骨架屏加载动画 */
.skeleton {
  background: linear-gradient(90deg, var(--bg-subtle) 25%, var(--border-subtle) 50%, var(--bg-subtle) 75%);
  background-size: 200% 100%;
  animation: shimmer 1.3s infinite;
  border-radius: 6px;
}
@keyframes shimmer {
  0% { background-position: 200% 0; }
  100% { background-position: -200% 0; }
}

/* 表格与统计比较组件 */
.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
.data-table th, .data-table td {
  padding: 10px 12px;
  border-bottom: 1px solid var(--border-subtle);
  text-align: left;
}
.data-table th {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--text-muted);
  background: var(--bg-subtle);
}
.data-table tr:last-child td { border-bottom: none; }

/* TCO 测算滑块与横向对比条 */
.tco-layout {
  display: grid;
  grid-template-columns: 370px 1fr;
  gap: 18px;
  align-items: start;
}
@media (max-width: 1080px) {
  .tco-layout { grid-template-columns: 1fr; }
}
.slider-group { margin-bottom: 14px; }
.slider-group input[type="range"] {
  width: 100%;
  accent-color: var(--accent);
  cursor: pointer;
}
.tco-bar-row {
  padding: 13px 15px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-subtle);
  background: var(--bg-subtle);
  margin-bottom: 10px;
}
.tco-bar-row.recommended {
  border-color: var(--emerald);
  background: var(--emerald-soft);
}
.tco-track {
  height: 11px;
  background: var(--bg-card);
  border-radius: 99px;
  overflow: hidden;
  margin: 8px 0 6px;
  border: 1px solid var(--border-subtle);
}
.tco-fill {
  height: 100%;
  border-radius: 99px;
  background: linear-gradient(90deg, #4f46e5, #0ea5e9);
  transition: width 0.25s ease;
}
.tco-bar-row.recommended .tco-fill {
  background: linear-gradient(90deg, #059669, #10b981);
}

.code-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 14px;
}
.code-card {
  background: var(--bg-code);
  color: #e2e8f0;
  border-radius: var(--radius-md);
  overflow: hidden;
  border: 1px solid rgba(255, 255, 255, 0.1);
  display: flex;
  flex-direction: column;
}
.code-head {
  padding: 9px 13px;
  background: rgba(255, 255, 255, 0.05);
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 12px;
  font-weight: 600;
}
.code-pre {
  padding: 13px;
  font-family: var(--font-mono);
  font-size: 11.8px;
  line-height: 1.55;
  overflow-x: auto;
  max-height: 290px;
  white-space: pre;
}

/* Doctor 网格 */
.doctor-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
  gap: 12px;
}
.doc-check-card {
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  padding: 13px 15px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

/* 高清 PDF 原页对照灯箱 Modal */
.modal-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(9, 11, 16, 0.76);
  backdrop-filter: blur(6px);
  z-index: 100;
  display: none;
  align-items: center;
  justify-content: center;
  padding: 22px;
}
.modal-backdrop.open { display: flex; }
.modal-dialog {
  background: var(--bg-card);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-lg);
  max-width: 1060px;
  width: 100%;
  max-height: 92vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.modal-header {
  padding: 13px 18px;
  border-bottom: 1px solid var(--border-subtle);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  background: var(--bg-subtle);
}
.modal-body {
  flex: 1;
  overflow: auto;
  padding: 18px;
  background: #1e293b;
  display: flex;
  justify-content: center;
  align-items: flex-start;
}
.modal-body img {
  max-width: 100%;
  height: auto;
  border-radius: 6px;
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
  transition: max-width 0.2s ease;
}
.modal-body img.zoomed {
  max-width: 148%;
}
.modal-footer {
  padding: 10px 18px;
  border-top: 1px solid var(--border-subtle);
  font-size: 12.5px;
  color: var(--text-secondary);
  background: var(--bg-card);
  display: flex;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.toast {
  position: fixed;
  bottom: 22px;
  right: 24px;
  padding: 10px 16px;
  border-radius: var(--radius-sm);
  background: var(--text-primary);
  color: var(--bg-card);
  font-size: 13px;
  font-weight: 500;
  box-shadow: var(--shadow-lg);
  z-index: 200;
  opacity: 0;
  transform: translateY(10px);
  pointer-events: none;
  transition: all 0.2s ease;
}
.toast.show { opacity: 1; transform: translateY(0); }
</style>
</head>
<body>

<aside class="sidebar">
  <div class="brand">
    <div class="brand-logo" aria-hidden="true">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
        <polyline points="14 2 14 8 20 8"/>
        <path d="M9 15l2 2 4-4"/>
      </svg>
    </div>
    <div>
      <div class="brand-title">RAGDoctor <span class="badge-studio">STUDIO</span></div>
      <div class="brand-sub mono">v__RAGDOCTOR_VERSION__ · 本地工作台</div>
    </div>
  </div>

  <div class="nav-section-label">产品诊断与交付</div>
  <nav class="nav-list">
    <button class="nav-btn active" data-view="arena" onclick="switchView('arena')">
      <span class="nav-btn-left">⚡ 多管线实时竞技场</span>
      <span class="kbd-hint">1</span>
    </button>
    <button class="nav-btn" data-view="experiments" onclick="switchView('experiments')">
      <span class="nav-btn-left">📊 实验与统计回归</span>
      <span class="kbd-hint">2</span>
    </button>
    <button class="nav-btn" data-view="tco" onclick="switchView('tco')">
      <span class="nav-btn-left">🚀 投产 TCO 与 API</span>
      <span class="kbd-hint">3</span>
    </button>
    <button class="nav-btn" data-view="doctor" onclick="switchView('doctor')">
      <span class="nav-btn-left">🩺 系统就绪自检</span>
      <span class="kbd-hint">4</span>
    </button>
  </nav>

  <div class="sidebar-footer">
    <div class="api-mini-card">
      <div class="api-mini-row">
        <span style="font-weight:600;"><span class="dot-live"></span> 生产微服务已就绪</span>
      </div>
      <div class="mono" style="color:var(--text-muted);font-size:11px;">POST /api/v1/ask</div>
    </div>
    <button class="theme-btn" id="themeToggleBtn" onclick="toggleTheme()">
      <span id="themeIcon">🌙</span> <span id="themeLabel">切换深色模式</span>
    </button>
  </div>
</aside>

<main class="main-stage">

  <!-- ==================== 视图 1：多管线实时竞技场 ==================== -->
  <section id="view-arena" class="view-panel active">
    <div class="page-header">
      <div>
        <h1 class="page-title">⚡ 多管线实时竞技场 <span class="status-pill st-ok mono" style="font-size:11.5px;">Pipeline Arena</span></h1>
        <p class="page-subtitle">同一份复杂 PDF 语料、同一道业务提问，并排实测 P1 纯文本 / P2 结构化重排 / P3 多模态视觉 / P4 自适应路由的答案、引用页原图与人民币单问成本。</p>
      </div>
      <div style="display:flex;gap:8px;">
        <button class="btn" onclick="toggleUploadZone()">📄 拖拽 / 上传自有 PDF</button>
      </div>
    </div>

    <div class="card">
      <div class="arena-toolbar">
        <div>
          <div class="field-label">
            <span>目标 PDF 语料库</span>
            <span id="corpusStatText" class="mono" style="color:var(--text-muted);">加载中...</span>
          </div>
          <select id="corpusSelect" class="select-input" onchange="onCorpusChange()"></select>
        </div>

        <div>
          <div class="field-label"><span>推理引擎模式</span></div>
          <div class="seg-group">
            <button class="seg-btn active" id="modeOfflineBtn" onclick="setEngineMode('offline')">🟢 零 Key 离线真检</button>
            <button class="seg-btn" id="modeLiveBtn" onclick="setEngineMode('live')">☁️ 云端真机 API</button>
          </div>
        </div>

        <div>
          <div class="field-label"><span>同台竞技管线（点击多选）</span></div>
          <div class="pipe-check-row" id="pipelineCheckGroup">
            <label class="pipe-chip checked"><input type="checkbox" value="baseline" checked onchange="syncPipeChips()"> P1 · baseline</label>
            <label class="pipe-chip checked"><input type="checkbox" value="strong" checked onchange="syncPipeChips()"> P2 · strong</label>
            <label class="pipe-chip checked"><input type="checkbox" value="visual" checked onchange="syncPipeChips()"> P3 · visual</label>
            <label class="pipe-chip checked"><input type="checkbox" value="smart" checked onchange="syncPipeChips()"> P4 · smart</label>
          </div>
        </div>
      </div>

      <div id="uploadZone" class="upload-zone"
           ondragover="handleDragOver(event)" ondragleave="handleDragLeave(event)" ondrop="handlePdfDrop(event)">
        <div>
          <div style="font-weight:600;font-size:13.5px;">将本地 .pdf 文件拖拽到此处，或点击右侧按钮选择文件（上限 30MB）</div>
          <div style="font-size:12px;color:var(--text-muted);margin-top:2px;">服务端自动校验 <code>%PDF-</code> 文件头魔数与安全文件名，写入 <code>runs/studio_uploads/</code> 并自动刷新内存索引。</div>
        </div>
        <div>
          <input type="file" id="pdfFileInput" accept=".pdf,application/pdf" style="display:none" onchange="handleFileSelect(event)">
          <button class="btn btn-primary btn-sm" onclick="document.getElementById('pdfFileInput').click()">选择 PDF 上传</button>
        </div>
      </div>

      <div id="corpusDocsStrip" class="corpus-docs-strip"></div>
    </div>

    <div class="card">
      <div class="field-label">
        <span>一键装填五大经典四域考题（点击胶囊自动填入标准答案与 Gold 页码）</span>
        <span style="font-weight:400;color:var(--text-muted);">快捷键 Ctrl + Enter 立即开跑</span>
      </div>
      <div id="presetCapsules" class="preset-row"></div>

      <textarea id="arenaQuestion" class="question-box" placeholder="输入针对当前语料库的具体业务问题，例如：远航精密 2025 年度真空传输平台营业收入与毛利率各是多少？"></textarea>

      <div id="presetInsightBanner" class="insight-banner"></div>

      <div class="arena-meta-bar">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;flex:1;">
          <input id="arenaRefAnswer" class="text-input" style="max-width:360px;font-size:12px;padding:6px 10px;" placeholder="可选：标准参考答案（用于实时核验命中率）">
          <span id="goldEvidenceBadge" style="font-size:12px;color:var(--text-muted);"></span>
        </div>
        <button id="runArenaBtn" class="btn btn-primary" style="padding:9px 20px;font-size:13.5px;" onclick="runArena()">
          ⚡ 开始同台竞技
        </button>
      </div>
    </div>

    <div id="arenaResultsGrid" class="arena-grid"></div>
  </section>

  <!-- ==================== 视图 2：实验管理与统计回归中心 ==================== -->
  <section id="view-experiments" class="view-panel">
    <div class="page-header">
      <div>
        <h1 class="page-title">📊 实验管理与统计回归中心 <span class="status-pill st-muted mono">Experiments &amp; Diff</span></h1>
        <p class="page-subtitle">浏览本地已归档四域实验、一键重跑零 Key 全量基准，并在共享题集上执行配对置换检验（Sign-Flip Permutation）+ Holm 显著性校正。</p>
      </div>
      <div style="display:flex;gap:8px;">
        <button id="btnRunDemo" class="btn btn-primary" onclick="triggerRunDemo()">🔄 重新运行四域基准 (40 QA)</button>
        <a id="btnOpenFullReport" href="/api/runs/demo/report" target="_blank" class="btn">📄 打开完整交互体检报告 ↗</a>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>已归档实验列表（<code>runs/</code>）</span>
        <button class="btn btn-sm" onclick="loadRuns()">刷新列表</button>
      </div>
      <div id="runsListContainer" style="overflow-x:auto;"></div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>🔬 配对统计回归对比器（实验 A vs 实验 B · B − A 百分点提升与 95% Bootstrap CI）</span>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px;margin-bottom:14px;align-items:end;">
        <div>
          <div class="field-label">实验 A（基线目录）</div>
          <select id="cmpRunA" class="select-input" onchange="syncComparePipes('A')"></select>
        </div>
        <div>
          <div class="field-label">管线 A</div>
          <select id="cmpPipeA" class="select-input"></select>
        </div>
        <div>
          <div class="field-label">实验 B（候选目录）</div>
          <select id="cmpRunB" class="select-input" onchange="syncComparePipes('B')"></select>
        </div>
        <div>
          <div class="field-label">管线 B</div>
          <select id="cmpPipeB" class="select-input"></select>
        </div>
        <div>
          <div class="field-label">对比指标</div>
          <select id="cmpMetric" class="select-input">
            <option value="ndcg@10">ndcg@10（预注册主指标）</option>
            <option value="correctness">correctness（答案准确率）</option>
            <option value="recall@5">recall@5（Top5 页召回）</option>
            <option value="citation_f1">citation_f1（引用页 F1）</option>
            <option value="mrr@10">mrr@10</option>
          </select>
        </div>
        <div>
          <button class="btn btn-primary" style="width:100%;" onclick="runCompare()">运行配对检验</button>
        </div>
      </div>
      <div id="compareResultBox"></div>
    </div>
  </section>

  <!-- ==================== 视图 3：投产落地与 API 交付台 ==================== -->
  <section id="view-tco" class="view-panel">
    <div class="page-header">
      <div>
        <h1 class="page-title">🚀 投产落地与 API 交付台 <span class="status-pill st-ok mono">Production TCO &amp; Deploy</span></h1>
        <p class="page-subtitle">拖动业务规模与文档分布滑块，基于 <code>configs/prices.yaml</code> 实测单价实时核算月度/年度人民币总拥有成本，一键复制可投产配置与微服务调用代码。</p>
      </div>
    </div>

    <div class="tco-layout">
      <div class="card">
        <div class="card-title">
          <span>企业业务规模参数</span>
        </div>

        <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:14px;">
          <button class="btn btn-sm" onclick="applyIndustryPreset(80000,8000,3000,0.35,0.45,0.10,0.10,0.85)">🏦 金融投研年报</button>
          <button class="btn btn-sm" onclick="applyIndustryPreset(120000,10000,1500,0.30,0.20,0.45,0.05,0.82)">🏛️ 政务红头档案</button>
          <button class="btn btn-sm" onclick="applyIndustryPreset(40000,3000,2500,0.30,0.25,0.20,0.25,0.85)">🏭 半导体制造 SOP</button>
          <button class="btn btn-sm" onclick="applyIndustryPreset(60000,6000,4000,0.80,0.15,0.00,0.05,0.85)">⚖️ 纯文本合同库</button>
        </div>

        <div class="slider-group">
          <div class="field-label"><span>存量知识库总页数</span><span id="lblCorpusPages" class="mono">50,000 页</span></div>
          <input type="range" id="slCorpusPages" min="1000" max="500000" step="1000" value="50000" oninput="scheduleTcoUpdate()">
        </div>
        <div class="slider-group">
          <div class="field-label"><span>每月新增 / 修订页数</span><span id="lblMonthlyPages" class="mono">5,000 页/月</span></div>
          <input type="range" id="slMonthlyPages" min="0" max="100000" step="500" value="5000" oninput="scheduleTcoUpdate()">
        </div>
        <div class="slider-group">
          <div class="field-label"><span>日均在线业务提问量 (QPD)</span><span id="lblDailyQueries" class="mono">2,000 次/天</span></div>
          <input type="range" id="slDailyQueries" min="50" max="50000" step="50" value="2000" oninput="scheduleTcoUpdate()">
        </div>
        <div class="slider-group">
          <div class="field-label"><span>最低可接受综合准确率红线</span><span id="lblQualityFloor" class="mono">82%</span></div>
          <input type="range" id="slQualityFloor" min="50" max="95" step="1" value="82" oninput="scheduleTcoUpdate()">
        </div>

        <div style="border-top:1px solid var(--border-subtle);padding-top:12px;margin-top:8px;">
          <div class="field-label" style="margin-bottom:9px;"><span>四域业务文档权重（自动归一化）</span></div>
          <div class="slider-group">
            <div class="field-label"><span>📑 纯文本 (text)</span><span id="lblWText" class="mono">40%</span></div>
            <input type="range" id="slWText" min="0" max="100" step="5" value="40" oninput="scheduleTcoUpdate()">
          </div>
          <div class="slider-group">
            <div class="field-label"><span>📊 复杂表格 (table)</span><span id="lblWTable" class="mono">30%</span></div>
            <input type="range" id="slWTable" min="0" max="100" step="5" value="30" oninput="scheduleTcoUpdate()">
          </div>
          <div class="slider-group">
            <div class="field-label"><span>🏛️ 扫描盖章件 (scan)</span><span id="lblWScan" class="mono">20%</span></div>
            <input type="range" id="slWScan" min="0" max="100" step="5" value="20" oninput="scheduleTcoUpdate()">
          </div>
          <div class="slider-group" style="margin-bottom:0;">
            <div class="field-label"><span>📐 公式与工程参数 (formula)</span><span id="lblWFormula" class="mono">10%</span></div>
            <input type="range" id="slWFormula" min="0" max="100" step="5" value="10" oninput="scheduleTcoUpdate()">
          </div>
        </div>
      </div>

      <div>
        <div class="card" id="tcoSummaryCard">
          <div class="card-title"><span>人民币 TCO 账单对比与选型推荐</span></div>
          <div id="tcoRecommendationBanner" class="insight-banner show" style="margin-top:0;margin-bottom:14px;font-weight:500;"></div>
          <div id="tcoBarsContainer"></div>
        </div>

        <div class="code-grid">
          <div class="code-card">
            <div class="code-head">
              <span>1 · Production YAML 配置</span>
              <button class="btn btn-sm" style="padding:3px 9px;font-size:11px;" onclick="copyCode('codeYaml', this)">📋 复制</button>
            </div>
            <pre id="codeYaml" class="code-pre"></pre>
          </div>
          <div class="code-card">
            <div class="code-head">
              <span>2 · cURL 微服务直连</span>
              <button class="btn btn-sm" style="padding:3px 9px;font-size:11px;" onclick="copyCode('codeCurl', this)">📋 复制</button>
            </div>
            <pre id="codeCurl" class="code-pre"></pre>
          </div>
          <div class="code-card">
            <div class="code-head">
              <span>3 · Python httpx 业务接入</span>
              <button class="btn btn-sm" style="padding:3px 9px;font-size:11px;" onclick="copyCode('codePython', this)">📋 复制</button>
            </div>
            <pre id="codePython" class="code-pre"></pre>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- ==================== 视图 4：系统就绪自检 ==================== -->
  <section id="view-doctor" class="view-panel">
    <div class="page-header">
      <div>
        <h1 class="page-title">🩺 系统环境与密钥就绪自检 <span class="status-pill st-ok mono">System Doctor</span></h1>
        <p class="page-subtitle">秒级核验 PDF 解析渲染引擎、稠密/稀疏检索组件、分词器离线资产与网关 API 密钥状态（严守零明文泄露纪律）。</p>
      </div>
      <div>
        <button id="btnDoctorPing" class="btn btn-primary" onclick="loadDoctor(true)">🔌 实测云端网关连通性 (--ping)</button>
      </div>
    </div>

    <div id="doctorKpiRow" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-bottom:16px;"></div>
    <div id="doctorCardsGrid" class="doctor-grid"></div>
  </section>

</main>

<!-- 高清 PDF 物理原页对照灯箱 Modal -->
<div id="pdfModal" class="modal-backdrop" onclick="onModalBackdropClick(event)">
  <div class="modal-dialog">
    <div class="modal-header">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <span style="font-weight:700;font-size:14.5px;" id="modalDocTitle">PDF 原页核验</span>
        <span class="status-pill st-ok mono" id="modalPageBadge">第 1 页</span>
      </div>
      <div style="display:flex;align-items:center;gap:7px;">
        <button class="btn btn-sm" onclick="stepModalPage(-1)">◀ 上一页</button>
        <button class="btn btn-sm" onclick="stepModalPage(1)">下一页 ▶</button>
        <button class="btn btn-sm" id="modalZoomBtn" onclick="toggleModalZoom()">🔍 150% 放大细节</button>
        <button class="btn btn-sm" onclick="closePdfModal()">✕ 关闭 (Esc)</button>
      </div>
    </div>
    <div class="modal-body">
      <img id="modalPdfImg" src="" alt="PDF 物理原页高清渲染">
    </div>
    <div class="modal-footer">
      <span id="modalContextHint">实时由 PyMuPDF (fitz) 物理渲染原文档字节流，绝非近似文本重构。</span>
      <span class="mono" id="modalCorpusTag"></span>
    </div>
  </div>
</div>

<div id="toastEl" class="toast"></div>

<script>
const STATE = {
  corpora: [],
  presets: [],
  activeCorpus: 'cdocrag-mini',
  mode: 'offline',
  activePreset: null,
  goldEvidence: [],
  runs: [],
  modal: { corpus: 'cdocrag-mini', doc: '', page: 1, maxPages: 99, zoomed: false },
  tcoTimer: null,
};

function escHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function showToast(msg) {
  const el = document.getElementById('toastEl');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove('show'), 2800);
}

/* 主题切换 */
function initTheme() {
  const saved = localStorage.getItem('ragdoctor_studio_theme') || 'light';
  applyTheme(saved);
}
function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('ragdoctor_studio_theme', theme);
  document.getElementById('themeIcon').textContent = theme === 'dark' ? '☀️' : '🌙';
  document.getElementById('themeLabel').textContent = theme === 'dark' ? '切换浅色模式' : '切换深色模式';
}
function toggleTheme() {
  const cur = document.documentElement.getAttribute('data-theme') || 'light';
  applyTheme(cur === 'dark' ? 'light' : 'dark');
}

/* 视图切换 */
function switchView(viewId) {
  document.querySelectorAll('.view-panel').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.nav-btn').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.view === viewId);
  });
  const target = document.getElementById('view-' + viewId);
  if (target) target.classList.add('active');
  if (viewId === 'experiments') loadRuns();
  if (viewId === 'tco') updateTco();
  if (viewId === 'doctor') loadDoctor(false);
}

/* 语料库与预设题加载 */
async function loadCorpora(preferredCorpus) {
  try {
    const resp = await fetch('/api/corpora');
    const data = await resp.json();
    STATE.corpora = data.corpora || [];
    STATE.presets = data.presets || [];

    const sel = document.getElementById('corpusSelect');
    const keep = preferredCorpus || STATE.activeCorpus || 'cdocrag-mini';
    sel.innerHTML = STATE.corpora.map(c =>
      `<option value="${escHtml(c.id)}">${escHtml(c.name)} (${c.doc_count} PDF · ${c.total_pages} 页)</option>`
    ).join('');
    if (STATE.corpora.some(c => c.id === keep)) {
      sel.value = keep;
      STATE.activeCorpus = keep;
    }
    renderCorpusDocsStrip();
    renderPresets();
  } catch (err) {
    showToast('加载语料库失败: ' + err.message);
  }
}

function onCorpusChange() {
  STATE.activeCorpus = document.getElementById('corpusSelect').value;
  renderCorpusDocsStrip();
}

function renderCorpusDocsStrip() {
  const c = STATE.corpora.find(x => x.id === STATE.activeCorpus);
  const statEl = document.getElementById('corpusStatText');
  const strip = document.getElementById('corpusDocsStrip');
  if (!c) {
    statEl.textContent = '';
    strip.innerHTML = '';
    return;
  }
  statEl.textContent = `${c.doc_count} 份 PDF · 共 ${c.total_pages} 页`;
  if (!c.docs || c.docs.length === 0) {
    strip.innerHTML = `<span style="font-size:12px;color:var(--text-muted);">当前语料库暂无 PDF，点击右上角「拖拽 / 上传自有 PDF」即可添加文档。</span>`;
    return;
  }
  strip.innerHTML = `<span style="font-size:11.5px;color:var(--text-muted);align-self:center;margin-right:4px;">点击预览原件：</span>` +
    c.docs.map(d =>
      `<button class="doc-pill" onclick="openPdfModal('${escHtml(c.id)}', '${escHtml(d.doc)}', 1, ${d.pages || 1})">
        📄 ${escHtml(d.doc)} <span class="mono" style="opacity:0.7;">(${d.pages}p)</span>
      </button>`
    ).join('');
}

function renderPresets() {
  const wrap = document.getElementById('presetCapsules');
  const icons = { table: '📊', scan: '🏛️', formula: '📐', text: '📑' };
  wrap.innerHTML = STATE.presets.map((p, idx) => `
    <button class="preset-pill ${STATE.activePreset === p.id ? 'active' : ''}" onclick="selectPreset(${idx})">
      <span>${icons[p.domain] || '⚡'}</span>
      <span class="domain-tag">${escHtml(p.domain_label)}</span>
      <span>${escHtml(p.short_title)}</span>
    </button>
  `).join('');
}

function selectPreset(idx) {
  const p = STATE.presets[idx];
  if (!p) return;
  STATE.activePreset = p.id;
  if (p.corpus && STATE.corpora.some(c => c.id === p.corpus)) {
    STATE.activeCorpus = p.corpus;
    document.getElementById('corpusSelect').value = p.corpus;
    renderCorpusDocsStrip();
  }
  document.getElementById('arenaQuestion').value = p.question;
  document.getElementById('arenaRefAnswer').value = p.reference_answer || '';
  STATE.goldEvidence = p.evidence || [];

  const insightEl = document.getElementById('presetInsightBanner');
  if (p.insight) {
    insightEl.textContent = '💡 ' + p.insight;
    insightEl.classList.add('show');
  } else {
    insightEl.classList.remove('show');
  }

  const goldEl = document.getElementById('goldEvidenceBadge');
  if (STATE.goldEvidence.length > 0) {
    const ev = STATE.goldEvidence[0];
    goldEl.innerHTML = `Gold 证据页：<button class="cite-chip" onclick="openPdfModal('${escHtml(STATE.activeCorpus)}', '${escHtml(ev.doc)}', ${ev.page}, 20)">★ 《${escHtml(ev.doc)}》第 ${ev.page} 页</button>`;
  } else {
    goldEl.innerHTML = '';
  }
  renderPresets();
}

function setEngineMode(mode) {
  STATE.mode = mode;
  document.getElementById('modeOfflineBtn').classList.toggle('active', mode === 'offline');
  document.getElementById('modeLiveBtn').classList.toggle('active', mode === 'live');
}

function syncPipeChips() {
  document.querySelectorAll('#pipelineCheckGroup .pipe-chip').forEach(lbl => {
    const cb = lbl.querySelector('input');
    lbl.classList.toggle('checked', cb.checked);
  });
}

/* PDF 拖拽上传逻辑 */
function toggleUploadZone() {
  document.getElementById('uploadZone').classList.toggle('open');
}
function handleDragOver(e) {
  e.preventDefault();
  document.getElementById('uploadZone').classList.add('dragover');
}
function handleDragLeave() {
  document.getElementById('uploadZone').classList.remove('dragover');
}
function handlePdfDrop(e) {
  e.preventDefault();
  document.getElementById('uploadZone').classList.remove('dragover');
  const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (file) uploadPdfFile(file);
}
function handleFileSelect(e) {
  const file = e.target.files && e.target.files[0];
  if (file) uploadPdfFile(file);
  e.target.value = '';
}
function uploadPdfFile(file) {
  if (!file.name.toLowerCase().endsWith('.pdf')) {
    showToast('仅支持上传 .pdf 文件');
    return;
  }
  if (file.size > 30 * 1024 * 1024) {
    showToast('文件超过 30MB 上限');
    return;
  }
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      showToast('正在上传并校验 PDF...');
      const resp = await fetch('/api/upload-pdf', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename: file.name, content_b64: reader.result }),
      });
      const res = await resp.json();
      if (!resp.ok) throw new Error(res.error || '上传失败');
      showToast(`✔ 已上传《${res.filename}》（${res.pages} 页），已切换至上传语料库`);
      STATE.goldEvidence = [];
      document.getElementById('goldEvidenceBadge').innerHTML = '';
      document.getElementById('arenaRefAnswer').value = '';
      await loadCorpora('studio_uploads');
    } catch (err) {
      showToast('上传失败: ' + err.message);
    }
  };
  reader.readAsDataURL(file);
}

/* 答案内联页码引用高亮为可点击芯片 */
function renderAnswerWithCitations(answerText, corpusId) {
  const safe = escHtml(answerText || '');
  const bookRe = /《\s*([^》]+?\.pdf)\s*》\s*第\s*(\d+)\s*页/gi;
  return safe.replace(bookRe, (match, docName, pageStr) => {
    const pageNo = parseInt(pageStr, 10) || 1;
    return `<button class="cite-chip" title="点击打开高清 PDF 原页核验" onclick="openPdfModal('${escHtml(corpusId)}', '${docName}', ${pageNo}, 30)">📖 《${docName}》第 ${pageNo} 页</button>`;
  });
}

/* 运行多管线竞技场 */
async function runArena() {
  const question = document.getElementById('arenaQuestion').value.trim();
  if (!question) {
    showToast('请先输入提问或点击上方经典考题胶囊');
    return;
  }
  const selectedPipes = Array.from(document.querySelectorAll('#pipelineCheckGroup input:checked')).map(i => i.value);
  if (selectedPipes.length === 0) {
    showToast('请至少勾选一条管线');
    return;
  }

  const btn = document.getElementById('runArenaBtn');
  const grid = document.getElementById('arenaResultsGrid');
  btn.disabled = true;
  btn.textContent = '⏳ 正在真实解析检索中...';

  grid.innerHTML = selectedPipes.map(p => `
    <div class="pipe-result-card">
      <div class="pipe-card-head">
        <span class="pipe-name-wrap">${escHtml(p.toUpperCase())}</span>
        <span class="status-pill st-muted">运行中...</span>
      </div>
      <div style="padding:18px;display:flex;flex-direction:column;gap:10px;">
        <div class="skeleton" style="height:18px;width:75%;"></div>
        <div class="skeleton" style="height:18px;width:92%;"></div>
        <div class="skeleton" style="height:110px;width:100%;margin-top:8px;"></div>
      </div>
    </div>
  `).join('');

  try {
    const refAns = document.getElementById('arenaRefAnswer').value.trim();
    const resp = await fetch('/api/arena', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        corpus: STATE.activeCorpus,
        question,
        pipelines: selectedPipes,
        mode: STATE.mode,
        reference_answer: refAns,
        evidence: STATE.goldEvidence,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '竞技场请求失败');
    renderArenaCards(data);
  } catch (err) {
    grid.innerHTML = `<div class="card" style="border-color:var(--rose);color:var(--rose);">运行异常：${escHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = '⚡ 开始同台竞技';
  }
}

function renderArenaCards(data) {
  const grid = document.getElementById('arenaResultsGrid');
  const pipeLabels = {
    baseline: 'P1 · Baseline 纯文本',
    strong: 'P2 · Strong 结构化重排',
    visual: 'P3 · Visual 视觉看图',
    smart: 'P4 · Smart 自适应路由',
  };

  grid.innerHTML = (data.results || []).map(item => {
    let badgeHtml = `<span class="status-pill st-ok">✔ 已完成</span>`;
    let cardCls = 'pipe-result-card';
    if (item.status === 'error') {
      badgeHtml = `<span class="status-pill st-err">✘ 运行报错</span>`;
    } else if (item.verdict) {
      const v = item.verdict.label;
      if (v === 'CORRECT') {
        badgeHtml = `<span class="status-pill st-ok">✔ 准确命中</span>`;
        cardCls += ' highlight-correct';
      } else if (v === 'PARTIAL') {
        badgeHtml = `<span class="status-pill st-warn">◐ 部分命中</span>`;
      } else if (v === 'ABSTAIN') {
        badgeHtml = `<span class="status-pill st-muted">○ 诚实拒答</span>`;
      } else {
        badgeHtml = `<span class="status-pill st-err">✘ 数值偏差</span>`;
      }
    } else if (item.abstained) {
      badgeHtml = `<span class="status-pill st-muted">○ 资料不足拒答</span>`;
    }

    const routeTag = item.routed_branch
      ? `<span class="domain-tag mono" title="Smart 自适应实际路由分支">${item.routed_branch === 'structured_fast' ? '⚡ 结构化快路' : '👁 视觉兜底'}</span>`
      : '';

    const citeDisplay = item.citation_f1 !== null && item.citation_f1 !== undefined
      ? `${(item.citation_f1 * 100).toFixed(0)}%`
      : (item.citation_status === 'abstained' ? '拒答免评' : '—');

    const stageTip = Object.entries(item.stage_latency_ms || {})
      .map(([k, v]) => `${k}: ${v}ms`).join(' | ');

    const bodyContent = item.status === 'error'
      ? `<span style="color:var(--rose);font-size:13px;">${escHtml(item.error)}</span>`
      : renderAnswerWithCitations(item.answer, data.corpus);

    const thumbsHtml = (item.page_hits || []).length > 0
      ? `<div class="thumb-section">
          <div class="thumb-strip-title">
            <span>命中 PDF 物理原页 Top ${item.page_hits.length}（点击放大核验）</span>
            <span class="mono">${item.index_cached ? '⚡ 内存热索引' : '🔨 首次建库'}</span>
          </div>
          <div class="thumb-strip">
            ${item.page_hits.map(ph => `
              <div class="thumb-item ${ph.is_gold ? 'gold-hit' : ''}"
                   onclick="openPdfModal('${escHtml(data.corpus)}', '${escHtml(ph.doc)}', ${ph.page}, 30)">
                ${ph.is_gold ? '<span class="gold-ribbon">★ Gold</span>' : ''}
                <img src="${escHtml(ph.thumbnail_url)}" alt="${escHtml(ph.doc)} p${ph.page}" loading="lazy">
                <div class="thumb-cap mono" title="${escHtml(ph.doc)} 第 ${ph.page} 页">p.${ph.page} · ${escHtml(ph.doc)}</div>
              </div>
            `).join('')}
          </div>
        </div>`
      : '';

    const snippetsHtml = (item.snippets || []).length > 0
      ? `<details class="snippets-details">
          <summary>查看检索命中上下文摘要 (Top ${item.snippets.length})</summary>
          ${item.snippets.map(s => `
            <div class="snippet-box">
              <div class="mono" style="font-weight:700;margin-bottom:2px;color:var(--text-primary);">
                #${s.rank} 《${escHtml(s.doc)}》p.${(s.pages || []).join(',')} · score=${s.score}
              </div>
              <div>${escHtml(s.text)}</div>
            </div>
          `).join('')}
        </details>`
      : '';

    return `
      <article class="${cardCls}">
        <div class="pipe-card-head">
          <div class="pipe-name-wrap">
            <span>${escHtml(pipeLabels[item.pipeline] || item.pipeline)}</span>
            ${routeTag}
          </div>
          ${badgeHtml}
        </div>
        <div class="pipe-kpi-strip mono">
          <div class="pipe-kpi-cell">
            <div class="kpi-lbl">标准单问成本</div>
            <div class="kpi-val">¥${Number(item.cost_rmb || 0).toFixed(5)}</div>
          </div>
          <div class="pipe-kpi-cell" title="${escHtml(stageTip)}">
            <div class="kpi-lbl">检索+生成耗时</div>
            <div class="kpi-val">${Number(item.latency_ms || 0).toFixed(1)} ms</div>
          </div>
          <div class="pipe-kpi-cell">
            <div class="kpi-lbl">Citation F1</div>
            <div class="kpi-val">${escHtml(citeDisplay)}</div>
          </div>
        </div>
        <div class="pipe-answer-body">${bodyContent}</div>
        ${thumbsHtml}
        ${snippetsHtml}
      </article>
    `;
  }).join('');
}

/* PDF 灯箱 Modal 控制 */
function openPdfModal(corpus, doc, page, maxPagesHint) {
  const cObj = STATE.corpora.find(x => x.id === corpus);
  const dObj = cObj && cObj.docs ? cObj.docs.find(d => d.doc === doc) : null;
  STATE.modal.corpus = corpus;
  STATE.modal.doc = doc;
  STATE.modal.page = Math.max(1, parseInt(page, 10) || 1);
  STATE.modal.maxPages = (dObj && dObj.pages) ? dObj.pages : (maxPagesHint || 50);
  STATE.modal.zoomed = false;
  refreshModalImage();
  document.getElementById('pdfModal').classList.add('open');
}
function refreshModalImage() {
  const m = STATE.modal;
  const img = document.getElementById('modalPdfImg');
  img.classList.toggle('zoomed', m.zoomed);
  document.getElementById('modalZoomBtn').textContent = m.zoomed ? '🔎 适应窗口' : '🔍 150% 放大细节';
  document.getElementById('modalDocTitle').textContent = `《${m.doc}》物理原页对照`;
  document.getElementById('modalPageBadge').textContent = `第 ${m.page} / ${m.maxPages} 页`;
  document.getElementById('modalCorpusTag').textContent = `corpus=${m.corpus} · dpi=210`;
  const qs = new URLSearchParams({ corpus: m.corpus, doc: m.doc, page: String(m.page), dpi: '210' });
  img.src = '/api/pdf-page?' + qs.toString();
}
function stepModalPage(delta) {
  const next = STATE.modal.page + delta;
  if (next < 1 || next > STATE.modal.maxPages) return;
  STATE.modal.page = next;
  refreshModalImage();
}
function toggleModalZoom() {
  STATE.modal.zoomed = !STATE.modal.zoomed;
  refreshModalImage();
}
function closePdfModal() {
  document.getElementById('pdfModal').classList.remove('open');
}
function onModalBackdropClick(e) {
  if (e.target.id === 'pdfModal') closePdfModal();
}

/* ==================== 视图 2：实验中心与配对对比 ==================== */
async function loadRuns() {
  const box = document.getElementById('runsListContainer');
  try {
    const resp = await fetch('/api/runs');
    const data = await resp.json();
    STATE.runs = data.runs || [];
    if (STATE.runs.length === 0) {
      box.innerHTML = `<div style="padding:18px;color:var(--text-muted);font-size:13.5px;">暂无已归档实验，点击右上角「重新运行四域基准 (40 QA)」即可在数秒内生成完整三管线评测档案。</div>`;
      return;
    }

    let rowsHtml = '';
    for (const r of STATE.runs) {
      const modeTag = r.demo_offline_mode
        ? `<span class="status-pill st-muted">离线真检</span>`
        : `<span class="status-pill st-ok">云端评测</span>`;
      const pipeSummaries = (r.pipelines || []).map(p => {
        const h = (r.headline || {})[p] || {};
        const ndcg = h['ndcg@10'] != null ? (h['ndcg@10'] * 100).toFixed(1) + '%' : '—';
        const corr = h['correctness'] != null ? (h['correctness'] * 100).toFixed(1) + '%' : '—';
        const cost = h['mean_cost_rmb'] != null ? '¥' + Number(h['mean_cost_rmb']).toFixed(5) : '—';
        return `<div class="mono" style="font-size:12px;margin-bottom:2px;"><b>${escHtml(p)}</b>: nDCG@10=${ndcg} · 准确率=${corr} · 均价=${cost}</div>`;
      }).join('');

      rowsHtml += `
        <tr>
          <td class="mono" style="font-weight:700;">runs/${escHtml(r.name)}</td>
          <td>${modeTag}</td>
          <td class="mono">${r.qa_count} 题</td>
          <td>${pipeSummaries}</td>
          <td class="mono" style="font-size:12px;color:var(--text-muted);">${escHtml(r.created_at || '')}</td>
          <td><a class="btn btn-sm" href="${escHtml(r.report_url)}" target="_blank">查看报告 ↗</a></td>
        </tr>
      `;
    }
    box.innerHTML = `
      <table class="data-table">
        <thead><tr><th>实验目录</th><th>口径</th><th>题量</th><th>总体核心指标汇总</th><th>归档时间</th><th>操作</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;

    const selA = document.getElementById('cmpRunA');
    const selB = document.getElementById('cmpRunB');
    const opts = STATE.runs.map(r => `<option value="${escHtml(r.name)}">runs/${escHtml(r.name)}</option>`).join('');
    selA.innerHTML = opts;
    selB.innerHTML = opts;
    if (STATE.runs.length > 1) selB.selectedIndex = 1;
    document.getElementById('btnOpenFullReport').href = STATE.runs[0].report_url;
    syncComparePipes('A');
    syncComparePipes('B', true);
    runCompare();
  } catch (err) {
    box.innerHTML = `<div style="color:var(--rose);">读取实验列表失败：${escHtml(err.message)}</div>`;
  }
}

function syncComparePipes(side, preferSecondPipe) {
  const runSel = document.getElementById('cmpRun' + side);
  const pipeSel = document.getElementById('cmpPipe' + side);
  const rObj = STATE.runs.find(r => r.name === runSel.value);
  const pipes = (rObj && rObj.pipelines) ? rObj.pipelines : ['baseline'];
  pipeSel.innerHTML = pipes.map(p => `<option value="${escHtml(p)}">${escHtml(p)}</option>`).join('');
  if (preferSecondPipe && pipes.includes('strong')) {
    pipeSel.value = 'strong';
  }
}

async function triggerRunDemo() {
  const btn = document.getElementById('btnRunDemo');
  btn.disabled = true;
  btn.textContent = '⏳ 正在评测 8 份 PDF × 40 题...';
  try {
    const resp = await fetch('/api/run-demo', { method: 'POST' });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '运行失败');
    showToast('✔ 四域基准评测已完成并刷新 runs/demo_report.html');
    await loadRuns();
  } catch (err) {
    showToast('运行失败: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '🔄 重新运行四域基准 (40 QA)';
  }
}

async function runCompare() {
  const runA = document.getElementById('cmpRunA').value;
  const runB = document.getElementById('cmpRunB').value;
  const pipeA = document.getElementById('cmpPipeA').value;
  const pipeB = document.getElementById('cmpPipeB').value;
  const metric = document.getElementById('cmpMetric').value;
  const box = document.getElementById('compareResultBox');
  if (!runA || !runB) return;

  try {
    const qs = new URLSearchParams({
      run_a: runA, run_b: runB, pipeline_a: pipeA, pipeline_b: pipeB, metric,
    });
    const resp = await fetch('/api/compare?' + qs.toString());
    const diff = await resp.json();
    if (!resp.ok) throw new Error(diff.error || '对比失败');

    const costDelta = diff.cost_diff != null
      ? `${diff.cost_diff >= 0 ? '+' : ''}¥${Number(diff.cost_diff).toFixed(5)}/题`
      : '—';

    box.innerHTML = `
      <div style="font-size:12.5px;color:var(--text-secondary);margin-bottom:10px;">
        配对样本数：<b class="mono">${diff.shared_qids}</b> 题 · 对比：
        <code class="mono">${escHtml(diff.run_a)}(${escHtml(diff.pipeline_a)})</code> vs
        <code class="mono">${escHtml(diff.run_b)}(${escHtml(diff.pipeline_b)})</code> ·
        单题均价变化：<b class="mono">${costDelta}</b>
      </div>
      <table class="data-table mono">
        <thead>
          <tr>
            <th>分域桶 (Bucket)</th>
            <th>题数 n</th>
            <th>A 均值</th>
            <th>B 均值</th>
            <th>提升 Δ (B − A)</th>
            <th>95% Bootstrap CI</th>
            <th>置换检验 p 值 (Holm 校正)</th>
          </tr>
        </thead>
        <tbody>
          ${(diff.rows || []).map(row => {
            const pp = row.diff * 100;
            const sign = pp > 0 ? '+' : '';
            const color = pp > 0.01 ? 'var(--emerald)' : (pp < -0.01 ? 'var(--rose)' : 'var(--text-secondary)');
            const sigBadge = row.significant
              ? `<span class="status-pill st-ok">★ 显著 p=${Number(row.p_value).toFixed(4)}</span>`
              : `<span class="status-pill st-muted">ns (p=${Number(row.p_value).toFixed(4)})</span>`;
            return `
              <tr style="${row.bucket === '总体' ? 'font-weight:700;background:var(--bg-subtle);' : ''}">
                <td>${escHtml(row.bucket)}</td>
                <td>${row.n}</td>
                <td>${(row.mean_a * 100).toFixed(1)}%</td>
                <td>${(row.mean_b * 100).toFixed(1)}%</td>
                <td style="color:${color};font-weight:700;">${sign}${pp.toFixed(1)} pp</td>
                <td>[${(row.ci_low * 100).toFixed(1)}, ${(row.ci_high * 100).toFixed(1)}] pp</td>
                <td>${sigBadge}</td>
              </tr>
            `;
          }).join('')}
        </tbody>
      </table>
    `;
  } catch (err) {
    box.innerHTML = `<div style="color:var(--amber);font-size:13px;">提示：${escHtml(err.message)}</div>`;
  }
}

/* ==================== 视图 3：企业投产 TCO 精算器 ==================== */
function applyIndustryPreset(cp, mp, dq, wt, wtb, wsc, wfm, qf) {
  document.getElementById('slCorpusPages').value = cp;
  document.getElementById('slMonthlyPages').value = mp;
  document.getElementById('slDailyQueries').value = dq;
  document.getElementById('slWText').value = Math.round(wt * 100);
  document.getElementById('slWTable').value = Math.round(wtb * 100);
  document.getElementById('slWScan').value = Math.round(wsc * 100);
  document.getElementById('slWFormula').value = Math.round(wfm * 100);
  document.getElementById('slQualityFloor').value = Math.round(qf * 100);
  updateTco();
}

function scheduleTcoUpdate() {
  syncTcoLabels();
  clearTimeout(STATE.tcoTimer);
  STATE.tcoTimer = setTimeout(updateTco, 90);
}

function syncTcoLabels() {
  const cp = Number(document.getElementById('slCorpusPages').value);
  const mp = Number(document.getElementById('slMonthlyPages').value);
  const dq = Number(document.getElementById('slDailyQueries').value);
  const qf = Number(document.getElementById('slQualityFloor').value);
  document.getElementById('lblCorpusPages').textContent = cp.toLocaleString() + ' 页';
  document.getElementById('lblMonthlyPages').textContent = mp.toLocaleString() + ' 页/月';
  document.getElementById('lblDailyQueries').textContent = dq.toLocaleString() + ' 次/天';
  document.getElementById('lblQualityFloor').textContent = qf + '%';

  const wt = Number(document.getElementById('slWText').value);
  const wtb = Number(document.getElementById('slWTable').value);
  const wsc = Number(document.getElementById('slWScan').value);
  const wfm = Number(document.getElementById('slWFormula').value);
  const sum = Math.max(1, wt + wtb + wsc + wfm);
  document.getElementById('lblWText').textContent = Math.round(wt / sum * 100) + '%';
  document.getElementById('lblWTable').textContent = Math.round(wtb / sum * 100) + '%';
  document.getElementById('lblWScan').textContent = Math.round(wsc / sum * 100) + '%';
  document.getElementById('lblWFormula').textContent = Math.round(wfm / sum * 100) + '%';
}

async function updateTco() {
  syncTcoLabels();
  const payload = {
    corpus_pages: Number(document.getElementById('slCorpusPages').value),
    monthly_new_pages: Number(document.getElementById('slMonthlyPages').value),
    daily_queries: Number(document.getElementById('slDailyQueries').value),
    quality_floor: Number(document.getElementById('slQualityFloor').value) / 100.0,
    domain_weights: {
      text: Number(document.getElementById('slWText').value),
      table: Number(document.getElementById('slWTable').value),
      scan: Number(document.getElementById('slWScan').value),
      formula: Number(document.getElementById('slWFormula').value),
    },
    run_name: 'demo',
  };

  try {
    const resp = await fetch('/api/tco', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'TCO 测算失败');

    document.getElementById('tcoRecommendationBanner').textContent = '🏆 ' + data.recommendation_reason;
    const maxAnnual = Math.max(1, ...(data.pipelines || []).map(r => r.annual_total_rmb));

    document.getElementById('tcoBarsContainer').innerHTML = (data.pipelines || []).map(r => {
      const isRec = r.pipeline === data.recommended_pipeline;
      const widthPct = Math.max(3, Math.min(100, (r.annual_total_rmb / maxAnnual) * 100));
      const qualBadge = r.meets_quality_floor
        ? `<span class="status-pill st-ok">达标 ${(r.estimated_quality * 100).toFixed(1)}%</span>`
        : `<span class="status-pill st-warn">未达标 ${(r.estimated_quality * 100).toFixed(1)}%</span>`;
      const saveTag = r.savings_vs_visual_pct > 0
        ? `<span class="mono" style="color:var(--emerald);font-weight:700;font-size:12px;">省 ${r.savings_vs_visual_pct.toFixed(1)}%</span>`
        : `<span class="mono" style="color:var(--text-muted);font-size:12px;">全量视觉基准</span>`;

      return `
        <div class="tco-bar-row ${isRec ? 'recommended' : ''}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <div style="font-weight:700;font-size:13.5px;">
              ${escHtml(r.label)} ${isRec ? '<span class="status-pill st-ok">★ 推荐落地</span>' : ''}
            </div>
            <div style="display:flex;align-items:center;gap:10px;">
              ${qualBadge}
              ${saveTag}
              <span class="mono" style="font-weight:700;font-size:14.5px;">月均 ¥${Number(r.monthly_total_rmb).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})}</span>
            </div>
          </div>
          <div class="tco-track"><div class="tco-fill" style="width:${widthPct.toFixed(1)}%;"></div></div>
          <div class="mono" style="display:flex;justify-content:space-between;font-size:11.5px;color:var(--text-secondary);flex-wrap:wrap;gap:6px;">
            <span>首年总 TCO：<b>¥${Number(r.annual_total_rmb).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})}</b></span>
            <span>存量建库：¥${r.initial_index_rmb.toFixed(2)} · 月增量索引：¥${r.monthly_incremental_index_rmb.toFixed(2)} · 月在线问答：¥${r.monthly_query_rmb.toFixed(2)}</span>
          </div>
        </div>
      `;
    }).join('');

    const sn = data.deploy_snippets || {};
    document.getElementById('codeYaml').textContent = sn.yaml || '';
    document.getElementById('codeCurl').textContent = sn.curl || '';
    document.getElementById('codePython').textContent = sn.python || '';
  } catch (err) {
    showToast('TCO 计算异常: ' + err.message);
  }
}

function copyCode(elId, btn) {
  const txt = document.getElementById(elId).textContent;
  navigator.clipboard.writeText(txt).then(() => {
    const old = btn.textContent;
    btn.textContent = '✔ 已复制';
    setTimeout(() => { btn.textContent = old; }, 1600);
  });
}

/* ==================== 视图 4：系统就绪自检 ==================== */
async function loadDoctor(ping) {
  const btn = document.getElementById('btnDoctorPing');
  if (ping) {
    btn.disabled = true;
    btn.textContent = '⏳ 正在探活各云端网关...';
  }
  try {
    const resp = await fetch('/api/doctor?ping=' + (ping ? '1' : '0'));
    const data = await resp.json();
    const checks = data.checks || [];

    document.getElementById('doctorKpiRow').innerHTML = `
      <div class="card" style="margin:0;">
        <div class="kpi-lbl">离线零 Key 检索引擎</div>
        <div class="kpi-val" style="margin-top:4px;color:${data.ready_offline ? 'var(--emerald)' : 'var(--rose)'};">
          ${data.ready_offline ? '● 100% 就绪可跑' : '● 缺少基础依赖'}
        </div>
      </div>
      <div class="card" style="margin:0;">
        <div class="kpi-lbl">云端大模型 API 密钥</div>
        <div class="kpi-val" style="margin-top:4px;color:${data.ready_live ? 'var(--emerald)' : 'var(--amber)'};">
          ${data.ready_live ? '● 已检测密钥就绪' : '○ 未配置（可用离线引擎）'}
        </div>
      </div>
      <div class="card" style="margin:0;">
        <div class="kpi-lbl">运行时版本</div>
        <div class="kpi-val mono" style="margin-top:4px;">Python ${escHtml(data.python_version)} · ${escHtml(data.platform)}</div>
      </div>
    `;

    const badgeFor = st => {
      if (st === 'OK') return `<span class="status-pill st-ok">✔ 就绪</span>`;
      if (st === 'WARN') return `<span class="status-pill st-warn">⚠ 注意</span>`;
      if (st === 'MISSING') return `<span class="status-pill st-err">✘ 缺失</span>`;
      return `<span class="status-pill st-muted">○ 可选</span>`;
    };

    document.getElementById('doctorCardsGrid').innerHTML = checks.map(c => `
      <div class="doc-check-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <span style="font-size:11px;font-weight:700;color:var(--text-muted);">${escHtml(c.category)}</span>
          ${badgeFor(c.status)}
        </div>
        <div style="font-weight:700;font-size:13.5px;">${escHtml(c.item)}</div>
        <div style="font-size:12px;color:var(--text-secondary);">${escHtml(c.note)}</div>
      </div>
    `).join('');
  } catch (err) {
    showToast('系统自检失败: ' + err.message);
  } finally {
    if (ping) {
      btn.disabled = false;
      btn.textContent = '🔌 实测云端网关连通性 (--ping)';
    }
  }
}

/* 键盘快捷键支持 */
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') closePdfModal();
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    if (document.getElementById('view-arena').classList.contains('active')) runArena();
  }
  const tag = (e.target && e.target.tagName || '').toLowerCase();
  if (!['input', 'textarea', 'select'].includes(tag) && !e.ctrlKey && !e.metaKey && !e.altKey) {
    if (e.key === '1') switchView('arena');
    if (e.key === '2') switchView('experiments');
    if (e.key === '3') switchView('tco');
    if (e.key === '4') switchView('doctor');
  }
});

/* 初始化工作台 */
window.addEventListener('DOMContentLoaded', async () => {
  initTheme();
  await loadCorpora('cdocrag-mini');
  if (STATE.presets.length > 0) selectPreset(0);
  const qs = new URLSearchParams(window.location.search);
  if (qs.get('view')) switchView(qs.get('view'));
  if (qs.get('autorun') === '1') await runArena();
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    run_studio()
