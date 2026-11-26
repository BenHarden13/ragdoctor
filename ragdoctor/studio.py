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
import contextlib
import csv
import hashlib
import importlib.util
import io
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
from ragdoctor.core.schema import (
    Chunk,
    Evidence,
    IndexRecord,
    Query,
    RunRecord,
    TokenUsage,
)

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
    def make_json(cls, payload: Any, status: int = 200) -> StudioResponse:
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
            except (OSError, RuntimeError, ValueError):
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
        self._mounted_corpora: dict[str, tuple[str, Path]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._load_mounted_corpora()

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
                        with contextlib.suppress(Exception):
                            await close_fn()

            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(_cleanup(), loop).result(timeout=5.0)
            loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout=2.0)

    # ------------------------------------------------------------------
    # 一、语料库管理、本地目录挂载、安全上传删除与 PDF 物理页渲染
    # ------------------------------------------------------------------
    def _corpora_registry_path(self) -> Path:
        return self.workspace / "runs" / "studio_corpora.json"

    @staticmethod
    def _list_pdf_files(cdir: Path) -> list[Path]:
        if not cdir.is_dir():
            return []
        return sorted(
            (p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
            key=lambda p: p.name.lower(),
        )

    def _load_mounted_corpora(self) -> None:
        reg_path = self._corpora_registry_path()
        if not reg_path.is_file():
            return
        try:
            raw = json.loads(reg_path.read_text(encoding="utf-8"))
            entries = raw.get("corpora") if isinstance(raw, dict) else []
            if not isinstance(entries, list):
                return
            with self._lock:
                for item in entries:
                    if not isinstance(item, dict):
                        continue
                    cid = str(item.get("id") or "").strip()
                    label = str(item.get("label") or "").strip()
                    p_str = str(item.get("path") or "").strip()
                    if not cid or not p_str:
                        continue
                    p_obj = Path(p_str)
                    if p_obj.is_dir():
                        self._mounted_corpora[cid] = (label or p_obj.name, p_obj.resolve())
        except (OSError, ValueError, TypeError):
            return

    def _save_mounted_corpora(self) -> None:
        reg_path = self._corpora_registry_path()
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            items = [
                {"id": cid, "label": label, "path": str(cdir)}
                for cid, (label, cdir) in self._mounted_corpora.items()
            ]
        reg_path.write_text(
            json.dumps({"corpora": items}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _corpus_definitions(self) -> dict[str, tuple[str, Path]]:
        defs: dict[str, tuple[str, Path]] = {
            "cdocrag-mini": (
                "CDocRAG-mini（内置四域基准）",
                self.workspace / "datasets" / "cdocrag-mini",
            ),
            "examples": (
                "Examples（内置示例文档集）",
                self.workspace / "examples",
            ),
            "studio_uploads": (
                "已上传文档（studio_uploads）",
                self.workspace / "runs" / "studio_uploads",
            ),
        }
        with self._lock:
            for cid, (label, cdir) in self._mounted_corpora.items():
                if cid not in defs:
                    defs[cid] = (f"{label}（本地挂载）", cdir)
        return defs

    def mount_corpus(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_path = str(payload.get("path") or "").strip().strip('"').strip("'")
        if not raw_path:
            raise StudioBadRequestError("请填写要挂载的本地文件夹路径 (path)")
        candidate = Path(raw_path).expanduser()
        target_dir = (
            candidate.resolve()
            if candidate.is_absolute()
            else (self.workspace / candidate).resolve()
        )
        if not target_dir.exists() or not target_dir.is_dir():
            raise StudioBadRequestError(f"本地目录不存在或不是有效文件夹: {raw_path}")

        pdf_files = self._list_pdf_files(target_dir)
        if not pdf_files:
            raise StudioBadRequestError(f"目录 {target_dir} 下未找到任何 .pdf 文件")

        raw_label = str(payload.get("label") or "").strip()
        label = raw_label or target_dir.name or "本地文档库"

        with self._lock:
            existing_id = next(
                (cid for cid, (_, p) in self._mounted_corpora.items() if p == target_dir),
                None,
            )
            if existing_id:
                cid = existing_id
            else:
                slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", target_dir.name).strip("_").lower() or "local"
                short_hash = hashlib.sha1(str(target_dir).encode("utf-8")).hexdigest()[:6]
                cid = f"mount-{slug[:20]}-{short_hash}"
            self._mounted_corpora[cid] = (label, target_dir)

        self._save_mounted_corpora()
        self.invalidate_corpus_cache(cid)

        total_pages = 0
        for pdf_path in pdf_files:
            with (
                contextlib.suppress(OSError, RuntimeError, ValueError),
                fitz.open(pdf_path) as pdf,
            ):
                total_pages += len(pdf)

        return {
            "status": "ok",
            "corpus": {
                "id": cid,
                "name": f"{label}（本地挂载）",
                "label": label,
                "path": target_dir.as_posix(),
                "doc_count": len(pdf_files),
                "total_pages": total_pages,
                "has_qa": (target_dir / "qa.jsonl").is_file(),
                "mounted": True,
            },
        }

    def unmount_corpus(self, corpus_id: str) -> dict[str, Any]:
        cid = (corpus_id or "").strip()
        if not cid:
            raise StudioBadRequestError("缺少参数 id")
        with self._lock:
            if cid not in self._mounted_corpora:
                raise StudioNotFoundError(f"未找到已挂载语料库: {cid}")
            self._mounted_corpora.pop(cid, None)
        self._save_mounted_corpora()
        invalidated = self.invalidate_corpus_cache(cid)
        return {"status": "ok", "unmounted": cid, "cache_invalidated": invalidated}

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
        with self._lock:
            mounted_ids = set(self._mounted_corpora.keys())
        for cid, (label, cdir) in self._corpus_definitions().items():
            if cid == "studio_uploads":
                cdir.mkdir(parents=True, exist_ok=True)
            docs_info: list[dict[str, Any]] = []
            total_pages = 0
            for pdf_path in self._list_pdf_files(cdir):
                pages = 0
                try:
                    with fitz.open(pdf_path) as pdf:
                        pages = len(pdf)
                except (OSError, RuntimeError, ValueError):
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
                    "mounted": cid in mounted_ids,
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
        except (OSError, RuntimeError, ValueError):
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

    def delete_uploaded_pdf(self, doc_name: str) -> dict[str, Any]:
        pdf_path = self._resolve_safe_pdf("studio_uploads", doc_name)
        pdf_path.unlink()
        invalidated = self.invalidate_corpus_cache("studio_uploads")
        return {
            "status": "ok",
            "corpus": "studio_uploads",
            "deleted": pdf_path.name,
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
        dir_key = (
            docs_dir.name
            if docs_dir.is_relative_to(self.workspace)
            else f"{docs_dir.name}_{hashlib.sha1(str(docs_dir).encode('utf-8')).hexdigest()[:8]}"
        )
        cache_root = self.workspace / ".ragdoctor_cache" / "studio_pages" / dir_key
        if mode == "offline":
            import ragdoctor.demo as demo_mod

            single_builder = getattr(demo_mod, "_build_offline_pipeline", None)
            if callable(single_builder):
                with contextlib.suppress(Exception):
                    return single_builder(pipe_name, docs_dir)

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

            ws_env = self.workspace / ".env"
            if ws_env.is_file():
                load_env_file(ws_env)
            else:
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

            pdf_files = self._list_pdf_files(docs_dir)
            if not pdf_files:
                raise StudioBadRequestError(
                    f"语料库 '{corpus_id}' 当前没有任何 PDF 文件，请先上传 PDF 或切换语料库"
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
            except Exception as exc:  # noqa: BLE001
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
        raw = raw.removeprefix("runs/")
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
            except (OSError, ValueError):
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
                    "csv_url": f"/api/runs/{urllib.parse.quote(rel_name)}/export.csv",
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
            "csv_url": "/api/runs/demo/export.csv",
            "manifest": data["manifest"],
            "summary": data["summary"],
        }

    @staticmethod
    def _parse_evidence_spec(spec_text: str) -> list[Evidence]:
        ev_list: list[Evidence] = []
        if not spec_text.strip():
            return ev_list
        for chunk in re.split(r"[,，;；]+", spec_text.strip()):
            token = chunk.strip()
            if not token:
                continue
            m = re.match(
                r"^《?\s*([^》#:]+?\.pdf)\s*》?\s*(?:[#:]|\s*第|\s*[pP])\s*(\d+)\s*页?$",
                token,
                flags=re.IGNORECASE,
            )
            if m:
                doc_id = Path(m.group(1).strip()).name
                page_no = int(m.group(2))
                if page_no >= 1:
                    ev_list.append(Evidence(doc=doc_id, page=page_no))
        return ev_list

    @classmethod
    def _parse_custom_queries(cls, questions_text: str, questions_list: Any = None) -> list[Query]:
        queries: list[Query] = []
        if isinstance(questions_list, list) and questions_list:
            for idx, item in enumerate(questions_list, start=1):
                if isinstance(item, str):
                    line = item.strip()
                    if not line:
                        continue
                    parts = [p.strip() for p in re.split(r"[|｜]", line)]
                    q_txt = parts[0] if parts else ""
                    ref_txt = parts[1] if len(parts) >= 2 and parts[1] else None
                    ev_objs = cls._parse_evidence_spec(parts[2]) if len(parts) >= 3 else []
                    if q_txt:
                        queries.append(
                            Query(
                                qid=f"q{idx:03d}",
                                question=q_txt,
                                reference_answer=ref_txt,
                                evidence=ev_objs,
                                meta={"domain": "custom"},
                            )
                        )
                elif isinstance(item, dict):
                    q_txt = str(item.get("question") or "").strip()
                    if not q_txt:
                        continue
                    ref_raw = str(item.get("reference_answer") or "").strip() or None
                    raw_ev = item.get("evidence") or []
                    ev_objs = []
                    if isinstance(raw_ev, list):
                        for e in raw_ev:
                            if isinstance(e, dict) and e.get("doc") and e.get("page"):
                                ev_objs.append(
                                    Evidence(doc=str(e["doc"]).strip(), page=int(e["page"]))
                                )
                    elif isinstance(raw_ev, str):
                        ev_objs = cls._parse_evidence_spec(raw_ev)
                    queries.append(
                        Query(
                            qid=str(item.get("qid") or f"q{idx:03d}"),
                            question=q_txt,
                            reference_answer=ref_raw,
                            evidence=ev_objs,
                            meta=dict(item.get("meta") or {"domain": "custom"}),
                        )
                    )
            return queries

        lines = [ln.strip() for ln in (questions_text or "").splitlines()]
        idx = 0
        for line in lines:
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in re.split(r"[|｜]", line)]
            q_txt = parts[0] if parts else ""
            if not q_txt:
                continue
            idx += 1
            ref_txt = parts[1] if len(parts) >= 2 and parts[1] else None
            ev_objs = cls._parse_evidence_spec(parts[2]) if len(parts) >= 3 else []
            queries.append(
                Query(
                    qid=f"q{idx:03d}",
                    question=q_txt,
                    reference_answer=ref_txt,
                    evidence=ev_objs,
                    meta={"domain": "custom"},
                )
            )
        return queries

    def create_eval_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        from ragdoctor.demo import _DeterministicRubricJudge, load_qa
        from ragdoctor.eval.runner import run_suite
        from ragdoctor.report.html import render_html

        raw_name = str(payload.get("run_name") or payload.get("name") or "").strip()
        if not raw_name:
            raw_name = f"eval_{time.strftime('%Y%m%d_%H%M%S')}"
        if (
            not re.fullmatch(r"[A-Za-z0-9_\-\u4e00-\u9fff]{1,64}", raw_name)
            or raw_name in ("studio_uploads", ".", "..")
            or raw_name.startswith(".")
        ):
            raise StudioBadRequestError(
                f"任务名称不合法: {raw_name!r}（仅允许字母、数字、中文、下划线与连字符）"
            )

        runs_root = (self.workspace / "runs").resolve()
        runs_root.mkdir(parents=True, exist_ok=True)
        out_dir = (runs_root / raw_name).resolve()
        if out_dir == runs_root or not out_dir.is_relative_to(runs_root):
            raise StudioForbiddenError("非法的评测输出目录")

        corpus_raw = str(payload.get("corpus") or "cdocrag-mini").strip()
        corpus_id, _, docs_dir = self._resolve_corpus_dir(corpus_raw, ensure_builtin=True)
        if not self._list_pdf_files(docs_dir):
            raise StudioBadRequestError(f"语料库 '{corpus_id}' 下没有 PDF 文件，无法启动评测")

        mode = str(payload.get("mode") or "offline").strip().lower()
        if mode not in ("offline", "live"):
            raise StudioBadRequestError("mode 仅支持 'offline' 或 'live'")

        req_pipes = payload.get("pipelines")
        if not req_pipes or not isinstance(req_pipes, list):
            req_pipes = ["baseline", "strong"]
        pipeline_names = [str(p).strip() for p in req_pipes if str(p).strip()]
        if not pipeline_names:
            raise StudioBadRequestError("请至少勾选一条参评管线")

        use_corpus_qa = bool(payload.get("use_corpus_qa", False)) or (
            str(payload.get("question_source") or "").strip() == "qa_file"
        )
        qa_path_arg: Path | None = None
        if use_corpus_qa:
            qa_file = docs_dir / "qa.jsonl"
            if not qa_file.is_file():
                raise StudioBadRequestError(
                    f"语料库 '{corpus_id}' 目录下未找到 qa.jsonl，请改用文本框粘贴问题"
                )
            queries = load_qa(qa_file)
            qa_path_arg = qa_file
        else:
            queries = self._parse_custom_queries(
                str(payload.get("questions_text") or ""),
                payload.get("questions"),
            )
        if not queries:
            raise StudioBadRequestError("题目列表为空：请粘贴问题（每行一题）或选用已有 qa.jsonl")

        out_dir.mkdir(parents=True, exist_ok=True)
        if qa_path_arg is None:
            custom_qa_path = out_dir / "input_qa.jsonl"
            custom_qa_path.write_text(
                "\n".join(q.model_dump_json() for q in queries) + "\n",
                encoding="utf-8",
            )
            qa_path_arg = custom_qa_path

        pipes = [self._build_unindexed_pipeline(mode, pname, docs_dir) for pname in pipeline_names]

        judge_obj: Any = None
        has_ref = any(bool((q.reference_answer or "").strip()) for q in queries)
        if has_ref:
            if mode == "live":
                try:
                    from ragdoctor.eval.judge import CorrectnessJudge, load_judge_config

                    ws_env = self.workspace / ".env"
                    if ws_env.is_file():
                        load_env_file(ws_env)
                    judge_obj = CorrectnessJudge(load_judge_config())
                except Exception:  # noqa: BLE001
                    judge_obj = _DeterministicRubricJudge()
            else:
                judge_obj = _DeterministicRubricJudge()

        async def _exec_suite() -> None:
            try:
                await run_suite(
                    pipes,
                    queries,
                    docs_dir=docs_dir,
                    out_dir=out_dir,
                    qa_path=qa_path_arg,
                    prices=load_prices(),
                    judge=judge_obj,
                    resume=False,
                    force=True,
                )
            finally:
                for p in pipes:
                    close_fn = getattr(p, "aclose", None)
                    if callable(close_fn):
                        with contextlib.suppress(Exception):
                            await close_fn()

        self._run_async(_exec_suite())

        man_path = out_dir / "manifest.json"
        if man_path.is_file() and mode == "offline":
            with contextlib.suppress(OSError, ValueError, TypeError):
                man_data = json.loads(man_path.read_text(encoding="utf-8"))
                man_data["demo_offline_mode"] = True
                man_data["corpus_id"] = corpus_id
                man_path.write_text(
                    json.dumps(man_data, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        html_content = render_html(out_dir)
        (out_dir / "report.html").write_text(html_content, encoding="utf-8")

        run_info = self.get_run(raw_name)
        return {
            "status": "ok",
            "name": raw_name,
            "corpus": corpus_id,
            "mode": mode,
            "qa_count": len(queries),
            "pipelines": pipeline_names,
            "report_url": f"/api/runs/{urllib.parse.quote(raw_name)}/report",
            "csv_url": f"/api/runs/{urllib.parse.quote(raw_name)}/export.csv",
            "manifest": run_info["manifest"],
            "summary": run_info["summary"],
        }

    def export_run_csv(self, name: str) -> bytes:
        from ragdoctor.eval.citation import extract_citations
        from ragdoctor.eval.judge import is_abstention
        from ragdoctor.eval.runner import RUNS_FILENAME, load_records

        clean_name, run_dir = self._resolve_run_dir(name)
        runs_path = run_dir / RUNS_FILENAME
        if not runs_path.is_file():
            raise StudioNotFoundError(f"实验 {clean_name} 缺少逐题记录文件 {RUNS_FILENAME}")

        ref_map: dict[str, tuple[str, str]] = {}
        for cand_qa in (run_dir / "input_qa.jsonl",):
            if cand_qa.is_file():
                for ln in cand_qa.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    with contextlib.suppress(ValueError, TypeError):
                        obj = json.loads(ln)
                        qid = str(obj.get("qid") or "")
                        ref_ans = str(obj.get("reference_answer") or "")
                        evs = obj.get("evidence") or []
                        ev_str = "; ".join(
                            f"{e.get('doc')}#{e.get('page')}"
                            for e in evs
                            if isinstance(e, dict) and e.get("doc")
                        )
                        ref_map[qid] = (ref_ans, ev_str)

        records = load_records(runs_path, dedupe=True)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "qid",
                "pipeline",
                "question",
                "reference_answer",
                "gold_evidence",
                "answer",
                "citations",
                "abstained",
                "verdict",
                "latency_ms",
                "cost_rmb",
                "error",
            ]
        )
        for rec in records:
            cites = "; ".join(f"{c.doc}#p{c.page}" for c in extract_citations(rec.answer or ""))
            total_ms = round(
                float(rec.latency_ms.get("total", sum(rec.latency_ms.values()))), 2
            )
            ref_ans, gold_ev = ref_map.get(rec.qid, ("", ""))
            verdict_lbl = ""
            if isinstance(rec.meta, dict) and rec.meta.get("verdict"):
                v_raw = rec.meta["verdict"]
                verdict_lbl = v_raw.get("label", "") if isinstance(v_raw, dict) else str(v_raw)
            elif ref_ans and rec.answer:
                verdict_lbl = self._score_reference_rubric(ref_ans, rec.answer)["label"]
            writer.writerow(
                [
                    rec.qid,
                    rec.pipeline,
                    rec.question,
                    ref_ans,
                    gold_ev,
                    rec.answer,
                    cites,
                    "yes" if is_abstention(rec.answer or "") else "no",
                    verdict_lbl,
                    total_ms,
                    round(float(rec.cost_rmb or 0.0), 6),
                    rec.error or "",
                ]
            )
        # UTF-8 with BOM 保障 Windows Excel 双击直接正常显示中文
        return ("\ufeff" + buf.getvalue()).encode("utf-8")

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
                + re.sub(
                    r"^name:\s*\S+",
                    f"name: {recommended}",
                    raw_yaml,
                    count=1,
                    flags=re.MULTILINE,
                )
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
                except (OSError, ValueError, TypeError):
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
    # 五、系统环境、API 密钥在线脱敏配置与连通性自检
    # ------------------------------------------------------------------
    @staticmethod
    def _mask_secret(raw: str) -> str:
        val = (raw or "").strip()
        if not val:
            return ""
        if len(val) <= 6:
            return "****"
        if len(val) <= 10:
            return f"{val[:2]}****{val[-2:]}"
        if val.startswith("sk-"):
            return f"sk-****{val[-4:]}"
        return f"{val[:3]}****{val[-4:]}"

    def _read_workspace_env_map(self) -> dict[str, str]:
        env_path = self.workspace / ".env"
        result: dict[str, str] = {}
        if not env_path.is_file():
            return result
        with contextlib.suppress(OSError, ValueError):
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                if "=" not in line:
                    continue
                k, v = line.split("=", 1)
                key = k.strip()
                val = v.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                    val = val[1:-1]
                if key:
                    result[key] = val
        return result

    def _effective_key_value(self, env_name: str, ws_map: dict[str, str] | None = None) -> str:
        file_map = ws_map if ws_map is not None else self._read_workspace_env_map()
        if env_name in file_map and file_map[env_name].strip():
            val = file_map[env_name].strip()
            os.environ.setdefault(env_name, val)
            return os.environ.get(env_name, val).strip()
        return os.environ.get(env_name, "").strip()

    def get_env_config(self) -> dict[str, Any]:
        ws_env = self.workspace / ".env"
        if ws_env.is_file():
            load_env_file(ws_env)
        ws_map = self._read_workspace_env_map()
        keys_out: list[dict[str, Any]] = []
        for env_name, desc, _ in _KNOWN_KEYS:
            val = self._effective_key_value(env_name, ws_map)
            keys_out.append(
                {
                    "name": env_name,
                    "description": desc,
                    "configured": bool(val),
                    "masked": self._mask_secret(val) if val else "",
                }
            )
        return {
            "status": "ok",
            "env_file": ".env",
            "ready_live": any(item["configured"] for item in keys_out),
            "keys": keys_out,
        }

    def save_env_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_keys = payload.get("keys")
        if raw_keys is None or not isinstance(raw_keys, dict):
            raise StudioBadRequestError("请求体需包含对象字段 keys，例如 {'keys': {'SILICONFLOW_API_KEY': 'sk-...'}}")

        updates: dict[str, str] = {}
        for k_raw, v_raw in raw_keys.items():
            k = str(k_raw or "").strip()
            if not k:
                continue
            if not re.fullmatch(r"[A-Z][A-Z0-9_]{1,63}_API_KEY", k):
                raise StudioBadRequestError(f"不允许写入非 API_KEY 环境变量: {k!r}")
            if v_raw is None:
                continue
            v = str(v_raw).strip()
            if not v or "****" in v:
                continue
            if "\n" in v or "\r" in v or "\x00" in v:
                raise StudioBadRequestError(f"密钥 {k} 包含非法换行或控制字符")
            updates[k] = v

        env_path = self.workspace / ".env"
        if updates:
            existing_lines: list[str] = []
            if env_path.is_file():
                existing_lines = env_path.read_text(encoding="utf-8").splitlines()

            written: set[str] = set()
            new_lines: list[str] = []
            key_line_re = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
            for ln in existing_lines:
                m = key_line_re.match(ln)
                if m and m.group(1) in updates:
                    k_hit = m.group(1)
                    if k_hit not in written:
                        new_lines.append(f"{k_hit}={updates[k_hit]}")
                        written.add(k_hit)
                else:
                    new_lines.append(ln)

            for k_rem, v_rem in updates.items():
                if k_rem not in written:
                    new_lines.append(f"{k_rem}={v_rem}")

            env_path.parent.mkdir(parents=True, exist_ok=True)
            env_path.write_text("\n".join(new_lines).rstrip("\n") + "\n", encoding="utf-8")

            for k_up, v_up in updates.items():
                os.environ[k_up] = v_up

        live_invalidated = 0
        with self._lock:
            live_keys = [ck for ck in self._pipeline_cache if ck[1] == "live"]
            for ck in live_keys:
                self._pipeline_cache.pop(ck, None)
                self._index_record_cache.pop(ck, None)
                live_invalidated += 1

        cfg_state = self.get_env_config()
        return {
            "status": "ok",
            "updated": sorted(updates.keys()),
            "live_cache_invalidated": live_invalidated,
            "ready_live": cfg_state["ready_live"],
            "keys": cfg_state["keys"],
        }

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
        ws_env = self.workspace / ".env"
        if ws_env.is_file():
            load_env_file(ws_env)
        else:
            load_env_file()
        ws_map = self._read_workspace_env_map()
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
                "note": "已就绪（8 PDF / 40 道四域考题）" if cdoc_qa.is_file() else "首次运行或点击重跑基准将自动生成",
            }
        )

        keys_status: dict[str, bool] = {}
        for env_name, desc, url in _KNOWN_KEYS:
            val = self._effective_key_value(env_name, ws_map)
            masked = self._mask_secret(val)
            if not val:
                keys_status[env_name] = False
                checks.append(
                    {
                        "category": "API 密钥",
                        "item": env_name,
                        "status": "OPTIONAL",
                        "note": f"未配置 · {desc}",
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
                        "note": f"{masked} · {msg} · {desc}",
                    }
                )
            else:
                keys_status[env_name] = True
                checks.append(
                    {
                        "category": "API 密钥",
                        "item": env_name,
                        "status": "OK",
                        "note": f"已配置 ({masked})，点击「测试连接」可验证连通性 · {desc}",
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

            if verb == "POST" and path == "/api/corpora/mount":
                data = self._parse_json_body(body)
                return StudioResponse.make_json(self.mount_corpus(data))

            if verb == "DELETE" and path == "/api/corpora/mount":
                cid = _q1("id", "")
                if not cid and body:
                    cid = str(self._parse_json_body(body).get("id") or "")
                return StudioResponse.make_json(self.unmount_corpus(cid))

            if verb == "POST" and path == "/api/upload-pdf":
                data = self._parse_json_body(body)
                files_batch = data.get("files")
                if isinstance(files_batch, list):
                    if not files_batch:
                        raise StudioBadRequestError("files 列表不能为空")
                    uploaded = []
                    for fitem in files_batch:
                        if not isinstance(fitem, dict):
                            raise StudioBadRequestError("files 每项必须为对象")
                        uploaded.append(
                            self.upload_pdf(
                                filename=str(fitem.get("filename") or ""),
                                content_b64=str(fitem.get("content_b64") or ""),
                            )
                        )
                    return StudioResponse.make_json(
                        {"status": "ok", "corpus": "studio_uploads", "uploaded": uploaded}
                    )
                res = self.upload_pdf(
                    filename=str(data.get("filename") or ""),
                    content_b64=str(data.get("content_b64") or ""),
                )
                return StudioResponse.make_json(res)

            if verb == "DELETE" and path == "/api/upload-pdf":
                doc_arg = _q1("doc", "")
                if not doc_arg and body:
                    doc_arg = str(self._parse_json_body(body).get("doc") or "")
                return StudioResponse.make_json(self.delete_uploaded_pdf(doc_arg))

            if verb == "GET" and path == "/api/config/env":
                return StudioResponse.make_json(self.get_env_config())

            if verb == "POST" and path == "/api/config/env":
                data = self._parse_json_body(body)
                return StudioResponse.make_json(self.save_env_config(data))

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

            if verb == "POST" and path == "/api/runs/create":
                data = self._parse_json_body(body)
                return StudioResponse.make_json(self.create_eval_run(data))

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
                if tail.endswith("/export.csv"):
                    run_name = tail[: -len("/export.csv")]
                    csv_bytes = self.export_run_csv(run_name)
                    safe_dl = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name) or "eval"
                    return StudioResponse(
                        status=200,
                        content_type="text/csv; charset=utf-8",
                        body=csv_bytes,
                        headers={
                            "Content-Disposition": f'attachment; filename="{safe_dl}_results.csv"',
                            "Cache-Control": "no-store",
                        },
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
        except Exception as exc:  # noqa: BLE001
            return StudioResponse.make_json(
                {"error": f"{type(exc).__name__}: {exc}", "type": "InternalError"}, status=500
            )


def _make_http_handler(studio_app: StudioApp) -> type[BaseHTTPRequestHandler]:
    class _StudioRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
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
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Connection", "close")
            for k, v in resp.headers.items():
                self.send_header(k, v)
            self.end_headers()
            if method != "HEAD" and resp.body:
                self.wfile.write(resp.body)

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_HEAD(self) -> None:
            self._dispatch("HEAD")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def do_DELETE(self) -> None:
            self._dispatch("DELETE")

        def do_OPTIONS(self) -> None:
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

    print(f"\n  RAGDoctor Studio v{__version__} 已启动")
    print(f"  ├─ 工作台地址   : {url}")
    print(f"  ├─ 问答 REST API: POST {url}/api/v1/ask")
    print("  └─ 按 Ctrl+C 停止服务\n")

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
# 内嵌零外部依赖企业级 Web 工作台（GitHub Primer / Linear / Grafana 工业克制风格）
# ======================================================================================
_STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RAGDoctor Studio - 文档问答对比与批量评测工作台</title>
<style>
:root {
  --bg-app: #f6f8fa;
  --bg-sidebar: #ffffff;
  --bg-card: #ffffff;
  --bg-subtle: #f6f8fa;
  --bg-muted: #eff2f5;
  --bg-code: #0d1117;
  --text-primary: #111827;
  --text-secondary: #4b5563;
  --text-muted: #6b7280;
  --border-primary: #d0d7de;
  --border-subtle: #e5e7eb;
  --btn-primary-bg: #111827;
  --btn-primary-hover: #1f2937;
  --btn-primary-text: #ffffff;
  --accent: #0969da;
  --accent-hover: #0550ae;
  --accent-soft: #ddf4ff;
  --accent-border: rgba(9, 105, 218, 0.32);
  --success: #1a7f37;
  --success-soft: #dafbe1;
  --success-border: rgba(26, 127, 55, 0.28);
  --warn: #9a6700;
  --warn-soft: #fff8c5;
  --warn-border: rgba(154, 103, 0, 0.28);
  --danger: #cf222e;
  --danger-soft: #ffebe9;
  --danger-border: rgba(207, 34, 46, 0.28);
  --shadow-xs: 0 1px 2px rgba(16, 24, 40, 0.04);
  --shadow-md: 0 8px 24px rgba(16, 24, 40, 0.12);
  --radius-sm: 6px;
  --radius-md: 8px;
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  --font-mono: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
}

html[data-theme="dark"] {
  --bg-app: #0d1117;
  --bg-sidebar: #161b22;
  --bg-card: #161b22;
  --bg-subtle: #0d1117;
  --bg-muted: #21262d;
  --bg-code: #010409;
  --text-primary: #e6edf3;
  --text-secondary: #8b949e;
  --text-muted: #6e7681;
  --border-primary: #30363d;
  --border-subtle: #21262d;
  --btn-primary-bg: #1f6feb;
  --btn-primary-hover: #388bfd;
  --btn-primary-text: #ffffff;
  --accent: #2f81f7;
  --accent-hover: #58a6ff;
  --accent-soft: rgba(47, 129, 247, 0.14);
  --accent-border: rgba(47, 129, 247, 0.40);
  --success: #3fb950;
  --success-soft: rgba(63, 185, 80, 0.15);
  --success-border: rgba(63, 185, 80, 0.35);
  --warn: #d29922;
  --warn-soft: rgba(210, 153, 34, 0.15);
  --warn-border: rgba(210, 153, 34, 0.35);
  --danger: #f85149;
  --danger-soft: rgba(248, 81, 73, 0.15);
  --danger-border: rgba(248, 81, 73, 0.35);
  --shadow-xs: 0 1px 2px rgba(0, 0, 0, 0.28);
  --shadow-md: 0 12px 28px rgba(0, 0, 0, 0.55);
}

* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: var(--font-sans);
  background-color: var(--bg-app);
  color: var(--text-primary);
  font-size: 13px;
  line-height: 1.5;
  min-height: 100vh;
  display: flex;
  -webkit-font-smoothing: antialiased;
}
.mono {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}

/* 左侧固定工程导航栏 */
.sidebar {
  width: 216px;
  flex-shrink: 0;
  background: var(--bg-sidebar);
  border-right: 1px solid var(--border-primary);
  display: flex;
  flex-direction: column;
  padding: 12px 10px;
  position: sticky;
  top: 0;
  height: 100vh;
  z-index: 30;
}
.brand {
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 4px 8px 12px;
  border-bottom: 1px solid var(--border-subtle);
  margin-bottom: 10px;
}
.brand-mark {
  width: 26px;
  height: 26px;
  border-radius: var(--radius-sm);
  background: var(--btn-primary-bg);
  color: var(--btn-primary-text);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.brand-title {
  font-weight: 600;
  font-size: 13.5px;
  color: var(--text-primary);
  letter-spacing: -0.01em;
}
.brand-sub {
  font-size: 11px;
  color: var(--text-muted);
}

.nav-section-label {
  font-size: 11px;
  font-weight: 600;
  color: var(--text-muted);
  padding: 4px 8px 6px;
}
.nav-list {
  display: flex;
  flex-direction: column;
  gap: 2px;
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
  padding: 7px 9px;
  border-radius: var(--radius-sm);
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 0.12s, color 0.12s;
  text-align: left;
  font-family: inherit;
}
.nav-btn:hover {
  background: var(--bg-subtle);
  color: var(--text-primary);
}
.nav-btn.active {
  background: var(--bg-muted);
  color: var(--text-primary);
  border-color: var(--border-subtle);
  font-weight: 600;
}
.nav-btn-left {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}
.nav-icon {
  width: 15px;
  height: 15px;
  flex-shrink: 0;
  color: currentColor;
}
.kbd-hint {
  font-family: var(--font-mono);
  font-size: 10px;
  padding: 0 5px;
  border-radius: 4px;
  background: var(--bg-subtle);
  color: var(--text-muted);
  border: 1px solid var(--border-subtle);
}

.sidebar-footer {
  border-top: 1px solid var(--border-subtle);
  padding-top: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.api-mini-card {
  background: var(--bg-subtle);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-sm);
  padding: 7px 9px;
  font-size: 11px;
}
.api-mini-row {
  display: flex;
  align-items: center;
  gap: 6px;
  color: var(--text-secondary);
  font-weight: 600;
  margin-bottom: 2px;
}
.status-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
  flex-shrink: 0;
}
.dot-ok { background: var(--success); }
.dot-warn { background: var(--warn); }
.dot-err { background: var(--danger); }

.theme-btn {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 6px 10px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-primary);
  background: var(--bg-card);
  color: var(--text-secondary);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  font-family: inherit;
}
.theme-btn:hover {
  background: var(--bg-subtle);
  color: var(--text-primary);
}

/* 右侧工作区外框与 48px 紧凑工具顶栏 */
.workspace-shell {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
}
.topbar {
  height: 48px;
  background: var(--bg-card);
  border-bottom: 1px solid var(--border-primary);
  padding: 0 20px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  position: sticky;
  top: 0;
  z-index: 20;
}
.topbar-left {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}
.topbar-title {
  font-size: 14px;
  font-weight: 600;
  color: var(--text-primary);
  white-space: nowrap;
}
.sub-code {
  font-size: 11px;
  color: var(--text-muted);
  padding: 1px 6px;
  border: 1px solid var(--border-subtle);
  border-radius: 4px;
  background: var(--bg-subtle);
  white-space: nowrap;
}
.topbar-divider {
  width: 1px;
  height: 16px;
  background: var(--border-primary);
}
.topbar-corpus {
  font-size: 12px;
  color: var(--text-secondary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.topbar-right {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
}
.env-status-btn {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 4px 10px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-primary);
  background: var(--bg-subtle);
  color: var(--text-secondary);
  font-size: 12px;
  cursor: pointer;
  font-family: inherit;
}
.env-status-btn:hover {
  border-color: var(--accent);
  color: var(--text-primary);
}
.env-link-txt {
  color: var(--accent);
  font-weight: 600;
}

.main-stage {
  flex: 1;
  padding: 14px 20px 40px;
  max-width: 1560px;
  width: 100%;
  margin: 0 auto;
}
.view-panel { display: none; }
.view-panel.active { display: block; }

/* 通用工业级面板与按钮 */
.card {
  background: var(--bg-card);
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  box-shadow: var(--shadow-xs);
  padding: 12px 14px;
  margin-bottom: 12px;
}
.card-title {
  font-size: 13px;
  font-weight: 600;
  color: var(--text-primary);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 10px;
}
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  padding: 6px 12px;
  border-radius: var(--radius-sm);
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  border: 1px solid var(--border-primary);
  background: var(--bg-card);
  color: var(--text-primary);
  transition: background-color 0.12s, border-color 0.12s;
  font-family: inherit;
  text-decoration: none;
  white-space: nowrap;
}
.btn:hover:not(:disabled) {
  background: var(--bg-subtle);
}
.btn:disabled { opacity: 0.55; cursor: not-allowed; }
.btn-primary {
  background: var(--btn-primary-bg);
  color: var(--btn-primary-text);
  border-color: var(--btn-primary-bg);
  font-weight: 600;
}
.btn-primary:hover:not(:disabled) {
  background: var(--btn-primary-hover);
  border-color: var(--btn-primary-hover);
}
.btn-sm { padding: 4px 9px; font-size: 12px; }
.btn-danger-ghost {
  color: var(--danger);
  border-color: var(--danger-border);
}
.btn-danger-ghost:hover:not(:disabled) {
  background: var(--danger-soft);
}

/* 表单与工具条 */
.arena-toolbar {
  display: grid;
  grid-template-columns: minmax(240px, 1.25fr) auto minmax(280px, 1.5fr);
  gap: 12px;
  align-items: end;
}
@media (max-width: 1100px) {
  .arena-toolbar { grid-template-columns: 1fr; }
}
.field-label {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--text-secondary);
  margin-bottom: 5px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.select-input, .text-input {
  width: 100%;
  padding: 6px 9px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-primary);
  background: var(--bg-card);
  color: var(--text-primary);
  font-size: 12.5px;
  font-family: inherit;
  outline: none;
}
.select-input:focus, .text-input:focus, .question-box:focus {
  border-color: var(--accent);
  box-shadow: 0 0 0 2px var(--accent-soft);
}
.seg-group {
  display: inline-flex;
  background: var(--bg-subtle);
  padding: 2px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-primary);
}
.seg-btn {
  border: none;
  background: transparent;
  color: var(--text-secondary);
  padding: 4px 11px;
  border-radius: 4px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  font-family: inherit;
}
.seg-btn.active {
  background: var(--bg-card);
  color: var(--text-primary);
  font-weight: 600;
  box-shadow: var(--shadow-xs);
}

.pipe-check-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.pipe-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 5px 9px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-primary);
  background: var(--bg-subtle);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  user-select: none;
}
.pipe-chip input { accent-color: var(--accent); cursor: pointer; }
.pipe-chip.checked {
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: var(--accent);
  font-weight: 600;
}

/* 上传抽屉与挂载本地目录抽屉 */
.drawer-zone {
  margin-top: 10px;
  border: 1px dashed var(--border-primary);
  border-radius: var(--radius-sm);
  padding: 10px 12px;
  background: var(--bg-subtle);
  display: none;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}
.drawer-zone.open { display: flex; }
.drawer-zone.dragover {
  border-color: var(--accent);
  background: var(--accent-soft);
}

.corpus-docs-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
  margin-top: 9px;
  padding-top: 8px;
  border-top: 1px solid var(--border-subtle);
}
.doc-item-wrap {
  display: inline-flex;
  align-items: center;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-subtle);
  background: var(--bg-subtle);
  overflow: hidden;
}
.doc-item-wrap:hover {
  border-color: var(--border-primary);
}
.doc-pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11.5px;
  padding: 2px 7px;
  border: none;
  background: transparent;
  color: var(--text-secondary);
  cursor: pointer;
  font-family: inherit;
}
.doc-pill:hover {
  color: var(--accent);
}
.doc-del-btn {
  border: none;
  border-left: 1px solid var(--border-subtle);
  background: transparent;
  color: var(--text-muted);
  padding: 2px 6px;
  font-size: 12px;
  line-height: 1;
  cursor: pointer;
}
.doc-del-btn:hover {
  background: var(--danger-soft);
  color: var(--danger);
}

/* 示例问题按钮条 */
.preset-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin-bottom: 8px;
}
.preset-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 8px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-primary);
  background: var(--bg-subtle);
  color: var(--text-secondary);
  font-size: 12px;
  cursor: pointer;
  font-family: inherit;
}
.preset-pill:hover {
  border-color: var(--accent);
  color: var(--text-primary);
}
.preset-pill.active {
  border-color: var(--accent-border);
  background: var(--accent-soft);
  color: var(--accent);
  font-weight: 600;
}
.domain-tag {
  font-size: 10.5px;
  font-weight: 600;
  padding: 0 5px;
  border-radius: 4px;
  background: var(--bg-card);
  border: 1px solid var(--border-subtle);
  color: var(--text-secondary);
}

.question-box {
  width: 100%;
  min-height: 56px;
  padding: 8px 10px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-primary);
  background: var(--bg-card);
  color: var(--text-primary);
  font-size: 13.5px;
  font-family: inherit;
  resize: vertical;
  outline: none;
}
.arena-meta-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-top: 8px;
  flex-wrap: wrap;
}
.insight-banner {
  font-size: 12px;
  color: var(--text-secondary);
  background: var(--bg-subtle);
  border: 1px solid var(--border-subtle);
  border-left: 3px solid var(--accent);
  padding: 6px 10px;
  border-radius: var(--radius-sm);
  margin-top: 8px;
  display: none;
}
.insight-banner.show { display: block; }

/* 问答对比结果卡片网格（标准屏 2x2 对称排布，超宽屏 4 列，窄屏单列） */
.arena-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  align-items: stretch;
}
@media (min-width: 1840px) {
  .arena-grid { grid-template-columns: repeat(4, minmax(0, 1fr)); }
}
@media (max-width: 960px) {
  .arena-grid { grid-template-columns: 1fr; }
}
.pipe-result-card {
  background: var(--bg-card);
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  box-shadow: var(--shadow-xs);
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.pipe-result-card.highlight-correct {
  border-color: var(--success-border);
}
.pipe-card-head {
  padding: 9px 12px;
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
  gap: 6px;
  font-weight: 600;
  font-size: 13px;
}
.status-pill {
  font-size: 11px;
  font-weight: 600;
  padding: 1px 7px;
  border-radius: 4px;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  border: 1px solid transparent;
}
.st-ok { background: var(--success-soft); color: var(--success); border-color: var(--success-border); }
.st-warn { background: var(--warn-soft); color: var(--warn); border-color: var(--warn-border); }
.st-err { background: var(--danger-soft); color: var(--danger); border-color: var(--danger-border); }
.st-muted { background: var(--bg-subtle); color: var(--text-muted); border-color: var(--border-subtle); }

.pipe-kpi-strip {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  border-bottom: 1px solid var(--border-subtle);
  background: var(--bg-card);
}
.pipe-kpi-cell {
  padding: 6px 10px;
  border-right: 1px solid var(--border-subtle);
}
.pipe-kpi-cell:last-child { border-right: none; }
.kpi-lbl { font-size: 10.5px; color: var(--text-muted); }
.kpi-val { font-size: 12.5px; font-weight: 600; margin-top: 1px; }

.pipe-answer-body {
  padding: 11px 12px;
  font-size: 13px;
  line-height: 1.6;
  flex: 1;
  white-space: pre-wrap;
  word-break: break-word;
}
.cite-chip {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  padding: 0 6px;
  margin: 0 2px;
  border-radius: 4px;
  background: var(--accent-soft);
  border: 1px solid var(--accent-border);
  color: var(--accent);
  font-size: 11.5px;
  font-weight: 500;
  cursor: pointer;
  font-family: inherit;
}
.cite-chip:hover {
  background: var(--accent);
  color: #ffffff;
}

/* PDF 缩略图横条 */
.thumb-section {
  padding: 9px 12px 10px;
  border-top: 1px solid var(--border-subtle);
  background: var(--bg-subtle);
}
.thumb-strip-title {
  font-size: 11px;
  font-weight: 600;
  color: var(--text-secondary);
  margin-bottom: 6px;
  display: flex;
  justify-content: space-between;
}
.thumb-strip {
  display: flex;
  gap: 8px;
  overflow-x: auto;
  padding-bottom: 3px;
}
.thumb-item {
  flex: 0 0 84px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-primary);
  background: var(--bg-card);
  overflow: hidden;
  cursor: zoom-in;
  position: relative;
}
.thumb-item:hover {
  border-color: var(--accent);
}
.thumb-item.gold-hit {
  border-color: var(--success);
}
.thumb-item img {
  width: 100%;
  height: 106px;
  object-fit: cover;
  object-position: top center;
  display: block;
  background: var(--bg-muted);
}
.thumb-cap {
  font-size: 10px;
  padding: 2px 5px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  color: var(--text-secondary);
  border-top: 1px solid var(--border-subtle);
}
.gold-ribbon {
  position: absolute;
  top: 3px;
  right: 3px;
  background: var(--success);
  color: #ffffff;
  font-size: 9px;
  font-weight: 600;
  padding: 0 4px;
  border-radius: 3px;
}

.snippets-details {
  border-top: 1px solid var(--border-subtle);
  padding: 7px 12px;
  font-size: 11.5px;
  background: var(--bg-card);
}
.snippets-details summary {
  cursor: pointer;
  color: var(--text-muted);
  font-weight: 500;
  user-select: none;
}
.snippet-box {
  margin-top: 6px;
  padding: 6px 8px;
  border-radius: var(--radius-sm);
  background: var(--bg-subtle);
  border: 1px solid var(--border-subtle);
  font-size: 11.5px;
  color: var(--text-secondary);
  line-height: 1.5;
}

.skeleton {
  background: linear-gradient(90deg, var(--bg-subtle) 25%, var(--bg-muted) 50%, var(--bg-subtle) 75%);
  background-size: 200% 100%;
  animation: shimmer 1.2s infinite;
  border-radius: 4px;
}
@keyframes shimmer {
  0% { background-position: 200% 0; }
  100% { background-position: -200% 0; }
}

/* 批量评测双栏与数据表 */
.eval-top-grid {
  display: grid;
  grid-template-columns: 440px 1fr;
  gap: 12px;
  align-items: start;
}
@media (max-width: 1120px) {
  .eval-top-grid { grid-template-columns: 1fr; }
}
.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
}
.data-table th, .data-table td {
  padding: 8px 10px;
  border-bottom: 1px solid var(--border-subtle);
  text-align: left;
  vertical-align: top;
}
.data-table th {
  font-size: 11px;
  font-weight: 600;
  color: var(--text-muted);
  background: var(--bg-subtle);
}
.data-table tr:last-child td { border-bottom: none; }

/* 成本测算与 API 代码区 */
.tco-layout {
  display: grid;
  grid-template-columns: 350px 1fr;
  gap: 12px;
  align-items: start;
}
@media (max-width: 1080px) {
  .tco-layout { grid-template-columns: 1fr; }
}
.slider-group { margin-bottom: 11px; }
.slider-group input[type="range"] {
  width: 100%;
  accent-color: var(--accent);
  cursor: pointer;
}
.tco-bar-row {
  padding: 10px 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-primary);
  background: var(--bg-subtle);
  margin-bottom: 8px;
}
.tco-bar-row.recommended {
  border-color: var(--success);
  background: var(--bg-card);
}
.tco-track {
  height: 8px;
  background: var(--bg-muted);
  border-radius: 4px;
  overflow: hidden;
  margin: 7px 0 5px;
}
.tco-fill {
  height: 100%;
  border-radius: 4px;
  background: var(--accent);
  transition: width 0.2s ease;
}
.tco-bar-row.recommended .tco-fill {
  background: var(--success);
}

.code-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 12px;
}
.code-card {
  background: var(--bg-code);
  color: #e6edf3;
  border-radius: var(--radius-md);
  overflow: hidden;
  border: 1px solid var(--border-primary);
  display: flex;
  flex-direction: column;
}
.code-head {
  padding: 7px 11px;
  background: rgba(255, 255, 255, 0.04);
  border-bottom: 1px solid rgba(255, 255, 255, 0.10);
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 12px;
  font-weight: 600;
}
.code-pre {
  padding: 11px;
  font-family: var(--font-mono);
  font-size: 11.5px;
  line-height: 1.5;
  overflow-x: auto;
  max-height: 270px;
  white-space: pre;
}

/* 设置与环境表单 */
.env-key-row {
  display: grid;
  grid-template-columns: 240px 1fr auto;
  gap: 10px;
  align-items: center;
  padding: 9px 0;
  border-bottom: 1px solid var(--border-subtle);
}
.env-key-row:last-child { border-bottom: none; }
@media (max-width: 900px) {
  .env-key-row { grid-template-columns: 1fr; }
}
.doctor-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
  gap: 10px;
}
.doc-check-card {
  background: var(--bg-card);
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-sm);
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

/* PDF 原页核验弹窗 */
.modal-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(13, 17, 23, 0.72);
  z-index: 100;
  display: none;
  align-items: center;
  justify-content: center;
  padding: 20px;
}
.modal-backdrop.open { display: flex; }
.modal-dialog {
  background: var(--bg-card);
  border: 1px solid var(--border-primary);
  border-radius: var(--radius-md);
  box-shadow: var(--shadow-md);
  max-width: 1040px;
  width: 100%;
  max-height: 92vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.modal-header {
  padding: 10px 14px;
  border-bottom: 1px solid var(--border-primary);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  background: var(--bg-subtle);
}
.modal-body {
  flex: 1;
  overflow: auto;
  padding: 16px;
  background: #1f242c;
  display: flex;
  justify-content: center;
  align-items: flex-start;
}
.modal-body img {
  max-width: 100%;
  height: auto;
  border-radius: 4px;
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.4);
  transition: max-width 0.18s ease;
}
.modal-body img.zoomed {
  max-width: 148%;
}
.modal-footer {
  padding: 8px 14px;
  border-top: 1px solid var(--border-primary);
  font-size: 12px;
  color: var(--text-secondary);
  background: var(--bg-card);
  display: flex;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.toast {
  position: fixed;
  bottom: 18px;
  right: 20px;
  padding: 8px 14px;
  border-radius: var(--radius-sm);
  background: var(--text-primary);
  color: var(--bg-card);
  font-size: 12.5px;
  font-weight: 500;
  box-shadow: var(--shadow-md);
  z-index: 200;
  opacity: 0;
  transform: translateY(8px);
  pointer-events: none;
  transition: opacity 0.16s ease, transform 0.16s ease;
}
.toast.show { opacity: 1; transform: translateY(0); }
</style>
</head>
<body>

<aside class="sidebar">
  <div class="brand">
    <div class="brand-mark" aria-hidden="true">
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
        <polyline points="14 2 14 8 20 8"/>
        <line x1="9" y1="13" x2="15" y2="13"/>
        <line x1="9" y1="17" x2="13" y2="17"/>
      </svg>
    </div>
    <div>
      <div class="brand-title">RAGDoctor Studio</div>
      <div class="brand-sub mono">v__RAGDOCTOR_VERSION__</div>
    </div>
  </div>

  <div class="nav-section-label">工作区视图</div>
  <nav class="nav-list">
    <button class="nav-btn active" data-view="arena" onclick="switchView('arena')">
      <span class="nav-btn-left">
        <svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
          <rect x="3" y="3" width="7" height="18" rx="1"/>
          <rect x="14" y="3" width="7" height="18" rx="1"/>
        </svg>
        <span>问答对比</span>
      </span>
      <span class="kbd-hint">1</span>
    </button>
    <button class="nav-btn" data-view="experiments" onclick="switchView('experiments')">
      <span class="nav-btn-left">
        <svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
          <path d="M9 11l3 3L22 4"/>
          <path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/>
        </svg>
        <span>批量评测</span>
      </span>
      <span class="kbd-hint">2</span>
    </button>
    <button class="nav-btn" data-view="tco" onclick="switchView('tco')">
      <span class="nav-btn-left">
        <svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
          <line x1="18" y1="20" x2="18" y2="10"/>
          <line x1="12" y1="20" x2="12" y2="4"/>
          <line x1="6" y1="20" x2="6" y2="14"/>
        </svg>
        <span>成本与接口</span>
      </span>
      <span class="kbd-hint">3</span>
    </button>
    <button class="nav-btn" data-view="doctor" onclick="switchView('doctor')">
      <span class="nav-btn-left">
        <svg class="nav-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="3"/>
          <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>
        </svg>
        <span>设置与环境</span>
      </span>
      <span class="kbd-hint">4</span>
    </button>
  </nav>

  <div class="sidebar-footer">
    <div class="api-mini-card">
      <div class="api-mini-row">
        <span class="status-dot dot-ok"></span>
        <span>问答接口在线</span>
      </div>
      <div class="mono" style="color:var(--text-muted);">POST /api/v1/ask</div>
    </div>
    <button class="theme-btn" id="themeToggleBtn" onclick="toggleTheme()">
      <span id="themeLabel">切换深色外观</span>
    </button>
  </div>
</aside>

<div class="workspace-shell">
  <!-- 48px 紧凑顶部工具栏 -->
  <header class="topbar">
    <div class="topbar-left">
      <span class="topbar-title" id="topbarTitle">问答对比</span>
      <span class="sub-code mono" id="topbarSub">Pipeline Arena</span>
      <span class="topbar-divider"></span>
      <span class="topbar-corpus" id="topbarCorpusSummary">当前语料：加载中...</span>
    </div>
    <div class="topbar-right">
      <button class="btn btn-sm" onclick="openCorpusAction('upload')">上传 PDF</button>
      <button class="btn btn-sm" onclick="openCorpusAction('mount')">挂载本地目录</button>
      <button class="env-status-btn" id="topbarEnvBtn" onclick="jumpToKeyConfig()" title="点击配置云端大模型 API 密钥">
        <span class="status-dot dot-warn" id="topbarEnvDot"></span>
        <span id="topbarEnvText">检查密钥状态...</span>
        <span class="env-link-txt">配置密钥</span>
      </button>
    </div>
  </header>

  <main class="main-stage">

    <!-- ==================== 视图 1：问答对比 (Pipeline Arena) ==================== -->
    <section id="view-arena" class="view-panel active">
      <div class="card">
        <div class="arena-toolbar">
          <div>
            <div class="field-label">
              <span>目标文档库</span>
              <span style="display:inline-flex;align-items:center;gap:8px;">
                <span id="corpusStatText" class="mono" style="color:var(--text-muted);font-weight:400;"></span>
                <button id="unmountCorpusBtn" class="btn btn-sm btn-danger-ghost" style="display:none;padding:1px 6px;font-size:11px;" onclick="unmountActiveCorpus()">移除挂载</button>
              </span>
            </div>
            <select id="corpusSelect" class="select-input" onchange="onCorpusChange()"></select>
          </div>

          <div>
            <div class="field-label"><span>推理模式</span></div>
            <div class="seg-group">
              <button class="seg-btn active" id="modeOfflineBtn" onclick="setEngineMode('offline')">离线引擎</button>
              <button class="seg-btn" id="modeLiveBtn" onclick="setEngineMode('live')">云端 API</button>
            </div>
          </div>

          <div>
            <div class="field-label"><span>对比管线（多选）</span></div>
            <div class="pipe-check-row" id="pipelineCheckGroup">
              <label class="pipe-chip checked"><input type="checkbox" value="baseline" checked onchange="syncPipeChips()"> P1 baseline</label>
              <label class="pipe-chip checked"><input type="checkbox" value="strong" checked onchange="syncPipeChips()"> P2 strong</label>
              <label class="pipe-chip checked"><input type="checkbox" value="visual" checked onchange="syncPipeChips()"> P3 visual</label>
              <label class="pipe-chip checked"><input type="checkbox" value="smart" checked onchange="syncPipeChips()"> P4 smart</label>
            </div>
          </div>
        </div>

        <!-- 多文件上传抽屉 -->
        <div id="uploadZone" class="drawer-zone"
             ondragover="handleDragOver(event)" ondragleave="handleDragLeave(event)" ondrop="handlePdfDrop(event)">
          <div>
            <div style="font-weight:600;font-size:12.5px;">拖入一份或多份 PDF 文件，或点击右侧选择文件（单文件上限 30MB）</div>
            <div id="uploadProgressText" style="font-size:11.5px;color:var(--text-muted);margin-top:2px;">自动校验 %PDF- 文件头并保存至 runs/studio_uploads/，支持批量选入与随时删除。</div>
          </div>
          <div style="display:flex;gap:6px;">
            <input type="file" id="pdfFileInput" accept=".pdf,application/pdf" multiple style="display:none" onchange="handleFileSelect(event)">
            <button class="btn btn-primary btn-sm" onclick="document.getElementById('pdfFileInput').click()">选择 PDF 文件</button>
            <button class="btn btn-sm" onclick="toggleUploadZone(false)">收起</button>
          </div>
        </div>

        <!-- 挂载本地文件夹抽屉 -->
        <div id="mountZone" class="drawer-zone">
          <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;flex:1;">
            <input id="mountPathInput" class="text-input mono" style="max-width:380px;" placeholder="本地 PDF 文件夹路径，例如 D:/2025采购合同">
            <input id="mountLabelInput" class="text-input" style="max-width:200px;" placeholder="显示名称（可选，如 2025采购合同）">
            <button id="mountSubmitBtn" class="btn btn-primary btn-sm" onclick="submitMountCorpus()">确认挂载</button>
            <button class="btn btn-sm" onclick="toggleMountZone(false)">收起</button>
          </div>
          <div style="font-size:11.5px;color:var(--text-muted);">直接读取本地目录中的 PDF 建立索引，不复制原文件。</div>
        </div>

        <div id="corpusDocsStrip" class="corpus-docs-strip"></div>
      </div>

      <div class="card">
        <div class="preset-row">
          <span style="font-size:11.5px;font-weight:600;color:var(--text-secondary);">示例问题：</span>
          <div id="presetCapsules" style="display:flex;flex-wrap:wrap;gap:6px;flex:1;"></div>
          <span style="font-size:11px;color:var(--text-muted);">Ctrl + Enter 运行对比</span>
        </div>

        <textarea id="arenaQuestion" class="question-box" placeholder="输入针对当前文档库的问题，例如：远航精密 2025 年度真空传输平台营业收入与毛利率各是多少？"></textarea>

        <div id="presetInsightBanner" class="insight-banner"></div>

        <div class="arena-meta-bar">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;flex:1;">
            <input id="arenaRefAnswer" class="text-input" style="max-width:340px;font-size:12px;" placeholder="可选：参考答案（用于自动核对关键数值）">
            <span id="goldEvidenceBadge" style="font-size:12px;color:var(--text-muted);"></span>
          </div>
          <div style="display:flex;align-items:center;gap:8px;">
            <button id="copyArenaMdBtn" class="btn" style="display:none;" onclick="copyArenaMarkdown()">复制对比结果 Markdown</button>
            <button id="runArenaBtn" class="btn btn-primary" style="padding:7px 18px;" onclick="runArena()">运行对比</button>
          </div>
        </div>
      </div>

      <div id="arenaResultsGrid" class="arena-grid"></div>
    </section>

    <!-- ==================== 视图 2：批量评测 ==================== -->
    <section id="view-experiments" class="view-panel">
      <div class="eval-top-grid">
        <!-- 左栏：新建自定义评测任务 -->
        <div class="card">
          <div class="card-title">
            <span>新建评测任务</span>
            <span class="sub-code mono">POST /api/runs/create</span>
          </div>

          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px;">
            <div>
              <div class="field-label"><span>目标文档库</span></div>
              <select id="evalCorpusSelect" class="select-input" onchange="onEvalCorpusChange()"></select>
            </div>
            <div>
              <div class="field-label"><span>任务名称（保存至 runs/）</span></div>
              <input id="evalRunName" class="text-input mono" value="my_eval_01" placeholder="例如 my_eval_01">
            </div>
          </div>

          <div style="display:flex;justify-content:space-between;align-items:end;gap:10px;flex-wrap:wrap;margin-bottom:10px;">
            <div>
              <div class="field-label"><span>参评管线</span></div>
              <div class="pipe-check-row" id="evalPipeGroup">
                <label class="pipe-chip checked"><input type="checkbox" value="baseline" checked onchange="syncEvalPipeChips()"> baseline</label>
                <label class="pipe-chip checked"><input type="checkbox" value="strong" checked onchange="syncEvalPipeChips()"> strong</label>
                <label class="pipe-chip"><input type="checkbox" value="visual" onchange="syncEvalPipeChips()"> visual</label>
                <label class="pipe-chip checked"><input type="checkbox" value="smart" checked onchange="syncEvalPipeChips()"> smart</label>
              </div>
            </div>
            <div>
              <div class="field-label"><span>推理模式</span></div>
              <select id="evalModeSelect" class="select-input" style="width:120px;">
                <option value="offline">离线引擎</option>
                <option value="live">云端 API</option>
              </select>
            </div>
          </div>

          <div style="margin-bottom:8px;">
            <div class="field-label">
              <span>评测题库来源</span>
              <div class="seg-group">
                <button type="button" class="seg-btn active" id="evalSrcPasteBtn" onclick="setEvalQuestionSource('paste')">粘贴问题列表</button>
                <button type="button" class="seg-btn" id="evalSrcQaFileBtn" onclick="setEvalQuestionSource('qa_file')">目录内 qa.jsonl</button>
              </div>
            </div>

            <div id="evalPasteWrap">
              <textarea id="evalQuestionsText" class="question-box mono" style="min-height:112px;font-size:12px;" placeholder="每行一题，支持以下格式：&#10;1) 纯问题：2025年研发工程技术人员有多少人？&#10;2) 含参考答案与页码：问题 | 参考答案 | fin_report_2025.pdf#1"></textarea>
              <div style="display:flex;justify-content:space-between;align-items:center;margin-top:5px;font-size:11.5px;color:var(--text-muted);">
                <span>竖线分隔可选字段：问题 | 参考答案 | 文件名.pdf#页码</span>
                <button type="button" class="btn btn-sm" style="padding:2px 7px;font-size:11px;" onclick="fillSampleEvalQuestions()">填入示例题目</button>
              </div>
            </div>

            <div id="evalQaFileWrap" style="display:none;padding:10px;border:1px solid var(--border-subtle);border-radius:var(--radius-sm);background:var(--bg-subtle);font-size:12px;color:var(--text-secondary);">
              <div id="evalQaFileStatus">正在检查当前目录是否包含 qa.jsonl...</div>
            </div>
          </div>

          <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:10px;">
            <button id="btnCreateEvalRun" class="btn btn-primary" style="width:100%;" onclick="submitCreateEvalRun()">开始批量评测</button>
          </div>

          <div id="evalCreateResultBar" style="display:none;margin-top:10px;padding:9px 10px;border-radius:var(--radius-sm);border:1px solid var(--success-border);background:var(--success-soft);font-size:12px;"></div>
        </div>

        <!-- 右栏：历史实验归档列表 -->
        <div class="card">
          <div class="card-title">
            <span>历史评测记录（<code>runs/</code>）</span>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <button class="btn btn-sm" onclick="loadRuns()">刷新</button>
              <button id="btnRunDemo" class="btn btn-sm" onclick="triggerRunDemo()">运行内置四域基准 (40题)</button>
              <a id="btnOpenFullReport" href="/api/runs/demo/report" target="_blank" class="btn btn-sm">打开最新报告</a>
            </div>
          </div>
          <div id="runsListContainer" style="overflow-x:auto;"></div>
        </div>
      </div>

      <!-- 配对统计回归对比 -->
      <div class="card">
        <div class="card-title">
          <span>配对统计回归对比（实验 A vs 实验 B · 共享题目置换检验与 95% Bootstrap CI）</span>
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-bottom:12px;align-items:end;">
          <div>
            <div class="field-label">实验 A（基线）</div>
            <select id="cmpRunA" class="select-input" onchange="syncComparePipes('A')"></select>
          </div>
          <div>
            <div class="field-label">管线 A</div>
            <select id="cmpPipeA" class="select-input"></select>
          </div>
          <div>
            <div class="field-label">实验 B（候选）</div>
            <select id="cmpRunB" class="select-input" onchange="syncComparePipes('B')"></select>
          </div>
          <div>
            <div class="field-label">管线 B</div>
            <select id="cmpPipeB" class="select-input"></select>
          </div>
          <div>
            <div class="field-label">对比指标</div>
            <select id="cmpMetric" class="select-input">
              <option value="ndcg@10">ndcg@10（检索排序）</option>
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

    <!-- ==================== 视图 3：成本与接口 ==================== -->
    <section id="view-tco" class="view-panel">
      <div class="tco-layout">
        <div class="card">
          <div class="card-title">
            <span>业务规模与文档结构参数</span>
          </div>

          <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;">
            <button class="btn btn-sm" onclick="applyIndustryPreset(80000,8000,3000,0.35,0.45,0.10,0.10,0.85)">金融年报库</button>
            <button class="btn btn-sm" onclick="applyIndustryPreset(120000,10000,1500,0.30,0.20,0.45,0.05,0.82)">政务扫描档案</button>
            <button class="btn btn-sm" onclick="applyIndustryPreset(40000,3000,2500,0.30,0.25,0.20,0.25,0.85)">制造工程规程</button>
            <button class="btn btn-sm" onclick="applyIndustryPreset(60000,6000,4000,0.80,0.15,0.00,0.05,0.85)">常规合同库</button>
          </div>

          <div class="slider-group">
            <div class="field-label"><span>存量文档总页数</span><span id="lblCorpusPages" class="mono">50,000 页</span></div>
            <input type="range" id="slCorpusPages" min="1000" max="500000" step="1000" value="50000" oninput="scheduleTcoUpdate()">
          </div>
          <div class="slider-group">
            <div class="field-label"><span>每月新增 / 修订页数</span><span id="lblMonthlyPages" class="mono">5,000 页/月</span></div>
            <input type="range" id="slMonthlyPages" min="0" max="100000" step="500" value="5000" oninput="scheduleTcoUpdate()">
          </div>
          <div class="slider-group">
            <div class="field-label"><span>日均在线提问量</span><span id="lblDailyQueries" class="mono">2,000 次/天</span></div>
            <input type="range" id="slDailyQueries" min="50" max="50000" step="50" value="2000" oninput="scheduleTcoUpdate()">
          </div>
          <div class="slider-group">
            <div class="field-label"><span>最低目标综合准确率</span><span id="lblQualityFloor" class="mono">82%</span></div>
            <input type="range" id="slQualityFloor" min="50" max="95" step="1" value="82" oninput="scheduleTcoUpdate()">
          </div>

          <div style="border-top:1px solid var(--border-subtle);padding-top:10px;margin-top:8px;">
            <div class="field-label" style="margin-bottom:8px;"><span>文档类型分布权重（自动归一化）</span></div>
            <div class="slider-group">
              <div class="field-label"><span>纯文本 (text)</span><span id="lblWText" class="mono">40%</span></div>
              <input type="range" id="slWText" min="0" max="100" step="5" value="40" oninput="scheduleTcoUpdate()">
            </div>
            <div class="slider-group">
              <div class="field-label"><span>多栏与复杂表格 (table)</span><span id="lblWTable" class="mono">30%</span></div>
              <input type="range" id="slWTable" min="0" max="100" step="5" value="30" oninput="scheduleTcoUpdate()">
            </div>
            <div class="slider-group">
              <div class="field-label"><span>扫描与盖章件 (scan)</span><span id="lblWScan" class="mono">20%</span></div>
              <input type="range" id="slWScan" min="0" max="100" step="5" value="20" oninput="scheduleTcoUpdate()">
            </div>
            <div class="slider-group" style="margin-bottom:0;">
              <div class="field-label"><span>公式与技术参数 (formula)</span><span id="lblWFormula" class="mono">10%</span></div>
              <input type="range" id="slWFormula" min="0" max="100" step="5" value="10" oninput="scheduleTcoUpdate()">
            </div>
          </div>
        </div>

        <div>
          <div class="card" id="tcoSummaryCard">
            <div class="card-title"><span>年度/月度人民币成本估算与管线选型</span></div>
            <div id="tcoRecommendationBanner" class="insight-banner show" style="margin-top:0;margin-bottom:10px;"></div>
            <div id="tcoBarsContainer"></div>
          </div>

          <div class="code-grid">
            <div class="code-card">
              <div class="code-head">
                <span>管线 YAML 配置</span>
                <button class="btn btn-sm" style="padding:2px 8px;font-size:11px;" onclick="copyCode('codeYaml', this)">复制代码</button>
              </div>
              <pre id="codeYaml" class="code-pre"></pre>
            </div>
            <div class="code-card">
              <div class="code-head">
                <span>cURL 接口调用</span>
                <button class="btn btn-sm" style="padding:2px 8px;font-size:11px;" onclick="copyCode('codeCurl', this)">复制代码</button>
              </div>
              <pre id="codeCurl" class="code-pre"></pre>
            </div>
            <div class="code-card">
              <div class="code-head">
                <span>Python httpx 接入</span>
                <button class="btn btn-sm" style="padding:2px 8px;font-size:11px;" onclick="copyCode('codePython', this)">复制代码</button>
              </div>
              <pre id="codePython" class="code-pre"></pre>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- ==================== 视图 4：设置与环境 ==================== -->
    <section id="view-doctor" class="view-panel">
      <div class="card">
        <div class="card-title">
          <div>
            <span>云端大模型 API 密钥配置（写入工作区 <code>.env</code>）</span>
            <div style="font-size:11.5px;font-weight:400;color:var(--text-muted);margin-top:2px;">已保存密钥仅展示脱敏掩码，留空保存不会覆盖已有密钥；更新后自动刷新云端管线缓存。</div>
          </div>
          <div style="display:flex;gap:8px;">
            <button id="btnSaveEnvKeys" class="btn btn-primary" onclick="saveEnvKeys(false)">保存密钥</button>
            <button id="btnPingEnvKeys" class="btn" onclick="testEnvConnection()">测试连接</button>
          </div>
        </div>
        <div id="envKeysFormRows"></div>
      </div>

      <div id="doctorKpiRow" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;margin-bottom:12px;"></div>
      <div id="doctorCardsGrid" class="doctor-grid"></div>
    </section>

  </main>
</div>

<!-- PDF 物理原页预览弹窗 -->
<div id="pdfModal" class="modal-backdrop" onclick="onModalBackdropClick(event)">
  <div class="modal-dialog">
    <div class="modal-header">
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <span style="font-weight:600;font-size:13.5px;" id="modalDocTitle">PDF 原页预览</span>
        <span class="status-pill st-ok mono" id="modalPageBadge">第 1 页</span>
      </div>
      <div style="display:flex;align-items:center;gap:6px;">
        <button class="btn btn-sm" onclick="stepModalPage(-1)">上一页</button>
        <button class="btn btn-sm" onclick="stepModalPage(1)">下一页</button>
        <button class="btn btn-sm" id="modalZoomBtn" onclick="toggleModalZoom()">150% 放大</button>
        <button class="btn btn-sm" onclick="closePdfModal()">关闭 (Esc)</button>
      </div>
    </div>
    <div class="modal-body">
      <img id="modalPdfImg" src="" alt="PDF 物理原页高清渲染">
    </div>
    <div class="modal-footer">
      <span id="modalContextHint">由 PyMuPDF 直接渲染 PDF 物理页图像，用于核对原文表格与印章扫描内容。</span>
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
  lastArenaData: null,
  runs: [],
  evalQuestionSource: 'paste',
  envKeys: [],
  readyLive: false,
  modal: { corpus: 'cdocrag-mini', doc: '', page: 1, maxPages: 99, zoomed: false },
  tcoTimer: null,
};

const VIEW_META = {
  arena: { title: '问答对比', sub: 'Pipeline Arena' },
  experiments: { title: '批量评测', sub: 'Batch Evaluation' },
  tco: { title: '成本与接口', sub: 'TCO & REST API' },
  doctor: { title: '设置与环境', sub: 'Environment & Keys' },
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

async function copyTextSafe(text) {
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.position = 'fixed';
  ta.style.left = '-9999px';
  document.body.appendChild(ta);
  ta.focus();
  ta.select();
  document.execCommand('copy');
  document.body.removeChild(ta);
}

/* 主题切换 */
function initTheme() {
  const saved = localStorage.getItem('ragdoctor_studio_theme') || 'light';
  applyTheme(saved);
}
function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('ragdoctor_studio_theme', theme);
  document.getElementById('themeLabel').textContent = theme === 'dark' ? '切换浅色外观' : '切换深色外观';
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

  const meta = VIEW_META[viewId] || VIEW_META.arena;
  document.getElementById('topbarTitle').textContent = meta.title;
  document.getElementById('topbarSub').textContent = meta.sub;

  if (viewId === 'experiments') {
    syncEvalCorporaOptions();
    loadRuns();
  }
  if (viewId === 'tco') updateTco();
  if (viewId === 'doctor') {
    loadEnvConfig();
    loadDoctor(false);
  }
}

function jumpToKeyConfig() {
  switchView('doctor');
  setTimeout(() => {
    const firstInput = document.querySelector('#envKeysFormRows input[type="password"], #envKeysFormRows input[type="text"]');
    if (firstInput) firstInput.focus();
  }, 80);
}

function openCorpusAction(kind) {
  switchView('arena');
  if (kind === 'upload') {
    toggleMountZone(false);
    toggleUploadZone(true);
  } else if (kind === 'mount') {
    toggleUploadZone(false);
    toggleMountZone(true);
    setTimeout(() => document.getElementById('mountPathInput').focus(), 50);
  }
}

/* 顶部与设置页 API Key 配置读写 */
async function loadEnvConfig() {
  try {
    const resp = await fetch('/api/config/env');
    const data = await resp.json();
    if (!resp.ok) return;
    STATE.envKeys = data.keys || [];
    STATE.readyLive = Boolean(data.ready_live);
    renderTopbarEnvIndicator();
    renderEnvKeysForm();
  } catch (_) {
    // 忽略后台静默检查异常
  }
}

function renderTopbarEnvIndicator() {
  const dot = document.getElementById('topbarEnvDot');
  const txt = document.getElementById('topbarEnvText');
  const configuredCount = STATE.envKeys.filter(k => k.configured).length;
  if (STATE.readyLive) {
    dot.className = 'status-dot dot-ok';
    txt.textContent = `已配置密钥 (${configuredCount})`;
  } else {
    dot.className = 'status-dot dot-warn';
    txt.textContent = '未配置云端密钥';
  }
}

function renderEnvKeysForm() {
  const box = document.getElementById('envKeysFormRows');
  if (!box) return;
  box.innerHTML = STATE.envKeys.map((item, idx) => {
    const badge = item.configured
      ? `<span class="status-pill st-ok mono">已配置 ${escHtml(item.masked)}</span>`
      : `<span class="status-pill st-muted">未配置</span>`;
    return `
      <div class="env-key-row">
        <div>
          <div class="mono" style="font-weight:600;font-size:12.5px;">${escHtml(item.name)}</div>
          <div style="font-size:11.5px;color:var(--text-muted);margin-top:2px;">${escHtml(item.description || '')}</div>
        </div>
        <div style="display:flex;align-items:center;gap:8px;">
          <input
            type="password"
            class="text-input mono env-key-input"
            id="envInput_${idx}"
            data-env-name="${escHtml(item.name)}"
            autocomplete="off"
            placeholder="${item.configured ? '当前 ' + escHtml(item.masked) + '（留空保持不变，输入新值覆盖）' : '粘贴对应平台 API Key（例如 sk-...）'}"
          >
          <button type="button" class="btn btn-sm" onclick="toggleKeyVisibility('envInput_${idx}', this)">显示</button>
        </div>
        <div style="min-width:140px;text-align:right;">${badge}</div>
      </div>
    `;
  }).join('');
}

function toggleKeyVisibility(inputId, btn) {
  const inp = document.getElementById(inputId);
  if (!inp) return;
  if (inp.type === 'password') {
    inp.type = 'text';
    btn.textContent = '隐藏';
  } else {
    inp.type = 'password';
    btn.textContent = '显示';
  }
}

async function saveEnvKeys(silentIfEmpty) {
  const inputs = Array.from(document.querySelectorAll('.env-key-input'));
  const keysPayload = {};
  let count = 0;
  for (const inp of inputs) {
    const val = inp.value.trim();
    if (val && !val.includes('****')) {
      keysPayload[inp.dataset.envName] = val;
      count += 1;
    }
  }
  if (count === 0) {
    if (!silentIfEmpty) showToast('未输入新的密钥内容，现有配置保持不变');
    return false;
  }

  const btn = document.getElementById('btnSaveEnvKeys');
  btn.disabled = true;
  btn.textContent = '保存中...';
  try {
    const resp = await fetch('/api/config/env', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ keys: keysPayload }),
    });
    const res = await resp.json();
    if (!resp.ok) throw new Error(res.error || '保存密钥失败');
    STATE.envKeys = res.keys || [];
    STATE.readyLive = Boolean(res.ready_live);
    renderTopbarEnvIndicator();
    renderEnvKeysForm();
    await loadDoctor(false);
    showToast(`已保存 ${res.updated.length} 项密钥至 .env`);
    return true;
  } catch (err) {
    showToast('保存失败: ' + err.message);
    return false;
  } finally {
    btn.disabled = false;
    btn.textContent = '保存密钥';
  }
}

async function testEnvConnection() {
  await saveEnvKeys(true);
  await loadDoctor(true);
}

/* 语料库与示例问题加载 */
async function loadCorpora(preferredCorpus) {
  try {
    const resp = await fetch('/api/corpora');
    const data = await resp.json();
    STATE.corpora = data.corpora || [];
    STATE.presets = data.presets || [];

    const sel = document.getElementById('corpusSelect');
    const keep = preferredCorpus || STATE.activeCorpus || 'cdocrag-mini';
    sel.innerHTML = STATE.corpora.map(c =>
      `<option value="${escHtml(c.id)}">${escHtml(c.name)} (${c.doc_count} PDF / ${c.total_pages} 页)</option>`
    ).join('');
    if (STATE.corpora.some(c => c.id === keep)) {
      sel.value = keep;
      STATE.activeCorpus = keep;
    } else if (STATE.corpora.length > 0) {
      sel.value = STATE.corpora[0].id;
      STATE.activeCorpus = STATE.corpora[0].id;
    }
    renderCorpusDocsStrip();
    renderPresets();
    syncEvalCorporaOptions();
  } catch (err) {
    showToast('加载文档库失败: ' + err.message);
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
  const topSum = document.getElementById('topbarCorpusSummary');
  const unmountBtn = document.getElementById('unmountCorpusBtn');
  if (!c) {
    statEl.textContent = '';
    strip.innerHTML = '';
    topSum.textContent = '当前语料：未选择';
    unmountBtn.style.display = 'none';
    return;
  }
  statEl.textContent = `${c.doc_count} 份 PDF · ${c.total_pages} 页`;
  topSum.textContent = `当前语料：${c.name} (${c.doc_count} PDF / ${c.total_pages} 页)`;
  unmountBtn.style.display = c.mounted ? 'inline-flex' : 'none';

  if (!c.docs || c.docs.length === 0) {
    strip.innerHTML = `<span style="font-size:12px;color:var(--text-muted);">当前文档库暂无 PDF，可点击顶部「上传 PDF」或「挂载本地目录」添加文档。</span>`;
    return;
  }
  const isUploads = c.id === 'studio_uploads';
  strip.innerHTML = `<span style="font-size:11.5px;color:var(--text-muted);margin-right:2px;">文档预览：</span>` +
    c.docs.map(d => {
      const delBtn = isUploads
        ? `<button type="button" class="doc-del-btn" title="从上传库删除 ${escHtml(d.doc)}" onclick="deleteUploadedPdf(event, '${escHtml(d.doc)}')">&times;</button>`
        : '';
      return `<span class="doc-item-wrap">
        <button type="button" class="doc-pill" onclick="openPdfModal('${escHtml(c.id)}', '${escHtml(d.doc)}', 1, ${d.pages || 1})">
          <span>${escHtml(d.doc)}</span>
          <span class="mono" style="color:var(--text-muted);">(${d.pages}p)</span>
        </button>${delBtn}
      </span>`;
    }).join('');
}

async function deleteUploadedPdf(ev, docName) {
  ev.stopPropagation();
  try {
    const qs = new URLSearchParams({ doc: docName });
    const resp = await fetch('/api/upload-pdf?' + qs.toString(), { method: 'DELETE' });
    const res = await resp.json();
    if (!resp.ok) throw new Error(res.error || '删除失败');
    showToast(`已删除上传文件 ${res.deleted}`);
    await loadCorpora('studio_uploads');
  } catch (err) {
    showToast('删除失败: ' + err.message);
  }
}

function toggleUploadZone(forceState) {
  const el = document.getElementById('uploadZone');
  const next = typeof forceState === 'boolean' ? forceState : !el.classList.contains('open');
  el.classList.toggle('open', next);
}

function toggleMountZone(forceState) {
  const el = document.getElementById('mountZone');
  const next = typeof forceState === 'boolean' ? forceState : !el.classList.contains('open');
  el.classList.toggle('open', next);
}

async function submitMountCorpus() {
  const pathVal = document.getElementById('mountPathInput').value.trim();
  const labelVal = document.getElementById('mountLabelInput').value.trim();
  if (!pathVal) {
    showToast('请输入本地 PDF 文件夹路径');
    return;
  }
  const btn = document.getElementById('mountSubmitBtn');
  btn.disabled = true;
  btn.textContent = '挂载中...';
  try {
    const resp = await fetch('/api/corpora/mount', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: pathVal, label: labelVal }),
    });
    const res = await resp.json();
    if (!resp.ok) throw new Error(res.error || '挂载目录失败');
    document.getElementById('mountPathInput').value = '';
    document.getElementById('mountLabelInput').value = '';
    toggleMountZone(false);
    STATE.goldEvidence = [];
    document.getElementById('goldEvidenceBadge').innerHTML = '';
    document.getElementById('arenaRefAnswer').value = '';
    await loadCorpora(res.corpus.id);
    showToast(`已挂载目录：${res.corpus.label}（${res.corpus.doc_count} 份 PDF）`);
  } catch (err) {
    showToast('挂载失败: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '确认挂载';
  }
}

async function unmountActiveCorpus() {
  const cid = STATE.activeCorpus;
  const c = STATE.corpora.find(x => x.id === cid);
  if (!c || !c.mounted) return;
  try {
    const qs = new URLSearchParams({ id: cid });
    const resp = await fetch('/api/corpora/mount?' + qs.toString(), { method: 'DELETE' });
    const res = await resp.json();
    if (!resp.ok) throw new Error(res.error || '移除挂载失败');
    showToast('已移除挂载目录（本地原文件未改动）');
    await loadCorpora('cdocrag-mini');
  } catch (err) {
    showToast('操作失败: ' + err.message);
  }
}

function renderPresets() {
  const wrap = document.getElementById('presetCapsules');
  const domainShort = { table: '表格', scan: '扫描', formula: '公式', text: '文本' };
  wrap.innerHTML = STATE.presets.map((p, idx) => `
    <button type="button" class="preset-pill ${STATE.activePreset === p.id ? 'active' : ''}" onclick="selectPreset(${idx})">
      <span class="domain-tag">${escHtml(domainShort[p.domain] || p.domain_label)}</span>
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
    insightEl.textContent = p.insight;
    insightEl.classList.add('show');
  } else {
    insightEl.classList.remove('show');
  }

  const goldEl = document.getElementById('goldEvidenceBadge');
  if (STATE.goldEvidence.length > 0) {
    const ev = STATE.goldEvidence[0];
    goldEl.innerHTML = `标准证据页：<button type="button" class="cite-chip" onclick="openPdfModal('${escHtml(STATE.activeCorpus)}', '${escHtml(ev.doc)}', ${ev.page}, 20)">《${escHtml(ev.doc)}》第 ${ev.page} 页</button>`;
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

/* 多文件 PDF 拖拽与批量上传 */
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
  const files = e.dataTransfer && e.dataTransfer.files ? Array.from(e.dataTransfer.files) : [];
  if (files.length > 0) uploadPdfFiles(files);
}
function handleFileSelect(e) {
  const files = e.target.files ? Array.from(e.target.files) : [];
  if (files.length > 0) uploadPdfFiles(files);
  e.target.value = '';
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error('读取本地文件失败'));
    reader.readAsDataURL(file);
  });
}

async function uploadPdfFiles(files) {
  const valid = [];
  for (const f of files) {
    if (!f.name.toLowerCase().endsWith('.pdf')) {
      showToast(`已跳过非 PDF 文件: ${f.name}`);
      continue;
    }
    if (f.size > 30 * 1024 * 1024) {
      showToast(`文件超过 30MB 上限: ${f.name}`);
      continue;
    }
    valid.push(f);
  }
  if (valid.length === 0) return;

  const prog = document.getElementById('uploadProgressText');
  let okCount = 0;
  for (let i = 0; i < valid.length; i++) {
    const file = valid[i];
    prog.textContent = `正在上传 (${i + 1}/${valid.length})：${file.name} ...`;
    try {
      const dataUrl = await readFileAsDataUrl(file);
      const resp = await fetch('/api/upload-pdf', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename: file.name, content_b64: dataUrl }),
      });
      const res = await resp.json();
      if (!resp.ok) throw new Error(res.error || '上传失败');
      okCount += 1;
    } catch (err) {
      showToast(`上传 ${file.name} 失败: ${err.message}`);
    }
  }
  prog.textContent = `已完成上传 ${okCount}/${valid.length} 份 PDF，存储于 runs/studio_uploads/。`;
  if (okCount > 0) {
    STATE.goldEvidence = [];
    document.getElementById('goldEvidenceBadge').innerHTML = '';
    document.getElementById('arenaRefAnswer').value = '';
    await loadCorpora('studio_uploads');
    showToast(`成功上传 ${okCount} 份 PDF，已切换至上传文档库`);
  }
}

/* 答案内联页码引用高亮为可点击标签 */
function renderAnswerWithCitations(answerText, corpusId) {
  const safe = escHtml(answerText || '');
  const bookRe = /《\s*([^》]+?\.pdf)\s*》\s*第\s*(\d+)\s*页/gi;
  return safe.replace(bookRe, (match, docName, pageStr) => {
    const pageNo = parseInt(pageStr, 10) || 1;
    return `<button type="button" class="cite-chip" title="点击打开 PDF 原页核验" onclick="openPdfModal('${escHtml(corpusId)}', '${docName}', ${pageNo}, 30)">《${docName}》第 ${pageNo} 页</button>`;
  });
}

/* 运行多管线问答对比 */
async function runArena() {
  const question = document.getElementById('arenaQuestion').value.trim();
  if (!question) {
    showToast('请先输入问题或点击示例问题');
    return;
  }
  const selectedPipes = Array.from(document.querySelectorAll('#pipelineCheckGroup input:checked')).map(i => i.value);
  if (selectedPipes.length === 0) {
    showToast('请至少选择一条对比管线');
    return;
  }

  const btn = document.getElementById('runArenaBtn');
  const grid = document.getElementById('arenaResultsGrid');
  btn.disabled = true;
  btn.textContent = '对比运行中...';

  grid.innerHTML = selectedPipes.map(p => `
    <div class="pipe-result-card">
      <div class="pipe-card-head">
        <span class="pipe-name-wrap mono">${escHtml(p)}</span>
        <span class="status-pill st-muted">运行中</span>
      </div>
      <div style="padding:14px;display:flex;flex-direction:column;gap:8px;">
        <div class="skeleton" style="height:14px;width:72%;"></div>
        <div class="skeleton" style="height:14px;width:90%;"></div>
        <div class="skeleton" style="height:96px;width:100%;margin-top:6px;"></div>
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
    if (!resp.ok) throw new Error(data.error || '问答对比请求失败');
    STATE.lastArenaData = data;
    document.getElementById('copyArenaMdBtn').style.display = 'inline-flex';
    renderArenaCards(data);
  } catch (err) {
    grid.innerHTML = `<div class="card" style="border-color:var(--danger);color:var(--danger);">运行失败：${escHtml(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = '运行对比';
  }
}

function renderArenaCards(data) {
  const grid = document.getElementById('arenaResultsGrid');
  const pipeLabels = {
    baseline: 'P1 Baseline（纯文本滑窗）',
    strong: 'P2 Strong（结构化混合重排）',
    visual: 'P3 Visual（整页多模态视觉）',
    smart: 'P4 Smart（自适应双路路由）',
  };

  grid.innerHTML = (data.results || []).map(item => {
    let badgeHtml = `<span class="status-pill st-ok">已完成</span>`;
    let cardCls = 'pipe-result-card';
    if (item.status === 'error') {
      badgeHtml = `<span class="status-pill st-err">运行报错</span>`;
    } else if (item.verdict) {
      const v = item.verdict.label;
      if (v === 'CORRECT') {
        badgeHtml = `<span class="status-pill st-ok">准确命中</span>`;
        cardCls += ' highlight-correct';
      } else if (v === 'PARTIAL') {
        badgeHtml = `<span class="status-pill st-warn">部分命中</span>`;
      } else if (v === 'ABSTAIN') {
        badgeHtml = `<span class="status-pill st-muted">诚实拒答</span>`;
      } else {
        badgeHtml = `<span class="status-pill st-err">数值偏差</span>`;
      }
    } else if (item.abstained) {
      badgeHtml = `<span class="status-pill st-muted">资料不足拒答</span>`;
    }

    const routeTag = item.routed_branch
      ? `<span class="domain-tag mono" title="Smart 路由分支">${item.routed_branch === 'structured_fast' ? '结构化快路' : '视觉兜底'}</span>`
      : '';

    const citeDisplay = item.citation_f1 !== null && item.citation_f1 !== undefined
      ? `${(item.citation_f1 * 100).toFixed(0)}%`
      : (item.citation_status === 'abstained' ? '拒答免评' : '—');

    const stageTip = Object.entries(item.stage_latency_ms || {})
      .map(([k, v]) => `${k}: ${v}ms`).join(' | ');

    const bodyContent = item.status === 'error'
      ? `<span style="color:var(--danger);font-size:12.5px;">${escHtml(item.error)}</span>`
      : renderAnswerWithCitations(item.answer, data.corpus);

    const thumbsHtml = (item.page_hits || []).length > 0
      ? `<div class="thumb-section">
          <div class="thumb-strip-title">
            <span>检索命中页 Top ${item.page_hits.length}（点击放大）</span>
            <span class="mono">${item.index_cached ? '缓存索引' : '新建索引'}</span>
          </div>
          <div class="thumb-strip">
            ${item.page_hits.map(ph => `
              <div class="thumb-item ${ph.is_gold ? 'gold-hit' : ''}"
                   onclick="openPdfModal('${escHtml(data.corpus)}', '${escHtml(ph.doc)}', ${ph.page}, 30)">
                ${ph.is_gold ? '<span class="gold-ribbon">Gold</span>' : ''}
                <img src="${escHtml(ph.thumbnail_url)}" alt="${escHtml(ph.doc)} p${ph.page}" loading="lazy">
                <div class="thumb-cap mono" title="${escHtml(ph.doc)} 第 ${ph.page} 页">p.${ph.page} · ${escHtml(ph.doc)}</div>
              </div>
            `).join('')}
          </div>
        </div>`
      : '';

    const snippetsHtml = (item.snippets || []).length > 0
      ? `<details class="snippets-details">
          <summary>检索片段明细 (Top ${item.snippets.length})</summary>
          ${item.snippets.map(s => `
            <div class="snippet-box">
              <div class="mono" style="font-weight:600;margin-bottom:2px;color:var(--text-primary);">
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
            <div class="kpi-lbl">单问成本</div>
            <div class="kpi-val">¥${Number(item.cost_rmb || 0).toFixed(5)}</div>
          </div>
          <div class="pipe-kpi-cell" title="${escHtml(stageTip)}">
            <div class="kpi-lbl">总耗时</div>
            <div class="kpi-val">${Number(item.latency_ms || 0).toFixed(1)} ms</div>
          </div>
          <div class="pipe-kpi-cell">
            <div class="kpi-lbl">引用页 F1</div>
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

async function copyArenaMarkdown() {
  const d = STATE.lastArenaData;
  if (!d || !d.results) {
    showToast('暂无可复制的对比结果');
    return;
  }
  const lines = [];
  lines.push(`### RAGDoctor 问答对比实测`);
  lines.push(`- **文档库**：\`${d.corpus}\`（模式：\`${d.mode}\`）`);
  lines.push(`- **问题**：${d.question}`);
  if (d.reference_answer) {
    lines.push(`- **参考答案**：${d.reference_answer}`);
  }
  lines.push('');
  lines.push(`| 管线 | 判定状态 | 单问成本 (RMB) | 耗时 (ms) | 引用页 |`);
  lines.push(`| :--- | :--- | :---: | :---: | :--- |`);
  for (const r of d.results) {
    const st = r.status === 'error'
      ? '运行报错'
      : (r.verdict ? r.verdict.label : (r.abstained ? '拒答' : '已完成'));
    const cites = (r.citations || []).map(c => `${c.doc}#p${c.page}`).join(', ') || '-';
    lines.push(`| \`${r.pipeline}\` | ${st} | ¥${Number(r.cost_rmb || 0).toFixed(5)} | ${Number(r.latency_ms || 0).toFixed(1)} | ${cites} |`);
  }
  lines.push('');
  for (const r of d.results) {
    lines.push(`**[\`${r.pipeline}\`] 回答**：`);
    lines.push(`> ${(r.status === 'error' ? r.error : r.answer || '').replace(/\n/g, '\n> ')}`);
    lines.push('');
  }
  try {
    await copyTextSafe(lines.join('\n'));
    showToast('已复制对比结果 Markdown，可直接粘贴至飞书/钉钉/企微');
  } catch (err) {
    showToast('复制失败: ' + err.message);
  }
}

/* PDF 预览弹窗控制 */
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
  document.getElementById('modalZoomBtn').textContent = m.zoomed ? '适应窗口' : '150% 放大';
  document.getElementById('modalDocTitle').textContent = `《${m.doc}》原页预览`;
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

/* ==================== 视图 2：批量评测（新建任务 + 历史记录 + 配对检验） ==================== */
function syncEvalCorporaOptions() {
  const sel = document.getElementById('evalCorpusSelect');
  if (!sel) return;
  const prev = sel.value || STATE.activeCorpus || 'cdocrag-mini';
  sel.innerHTML = STATE.corpora.map(c =>
    `<option value="${escHtml(c.id)}">${escHtml(c.name)} (${c.doc_count} PDF${c.has_qa ? ' · 含 qa.jsonl' : ''})</option>`
  ).join('');
  if (STATE.corpora.some(c => c.id === prev)) {
    sel.value = prev;
  }
  onEvalCorpusChange();
}

function onEvalCorpusChange() {
  const sel = document.getElementById('evalCorpusSelect');
  const statusEl = document.getElementById('evalQaFileStatus');
  if (!sel || !statusEl) return;
  const c = STATE.corpora.find(x => x.id === sel.value);
  if (c && c.has_qa) {
    statusEl.innerHTML = `当前文档库目录下已检测到 <code>qa.jsonl</code>，可直接用于全量评测。`;
  } else {
    statusEl.innerHTML = `<span style="color:var(--warn);">当前文档库目录下未检测到 qa.jsonl，请切换为「粘贴问题列表」直接输入评测题目。</span>`;
  }
}

function syncEvalPipeChips() {
  document.querySelectorAll('#evalPipeGroup .pipe-chip').forEach(lbl => {
    const cb = lbl.querySelector('input');
    lbl.classList.toggle('checked', cb.checked);
  });
}

function setEvalQuestionSource(src) {
  STATE.evalQuestionSource = src;
  document.getElementById('evalSrcPasteBtn').classList.toggle('active', src === 'paste');
  document.getElementById('evalSrcQaFileBtn').classList.toggle('active', src === 'qa_file');
  document.getElementById('evalPasteWrap').style.display = src === 'paste' ? 'block' : 'none';
  document.getElementById('evalQaFileWrap').style.display = src === 'qa_file' ? 'block' : 'none';
  onEvalCorpusChange();
}

function fillSampleEvalQuestions() {
  const cId = document.getElementById('evalCorpusSelect').value;
  if (cId === 'cdocrag-mini') {
    document.getElementById('evalQuestionsText').value = [
      '远航精密 2025 年度真空传输平台(EFEM/VTM)实现营业收入多少，同比变动和毛利率各是多少？ | 2025 年度收入 16.80 亿元，同比增长 34.4%，毛利率 49.6% | fin_report_2025.pdf#2',
      '苏园能审〔2025〕078 号节能批复中，云枢华东智算中心一期年总用电量配额上限和绿电直购最低比例是多少？ | 年总用电量配额上限 3.76 亿千瓦时，绿电直购最低比例 45% | scan_archive_notices.pdf#2',
      '远航精密截至 2025 年末在职员工总数和研发工程技术人员分别是多少？ | 员工总数 2,860 人，其中研发及工程技术人员 945 人 | fin_report_2025.pdf#1',
    ].join('\n');
  } else {
    const c = STATE.corpora.find(x => x.id === cId);
    const firstDoc = c && c.docs && c.docs[0] ? c.docs[0].doc : 'example.pdf';
    document.getElementById('evalQuestionsText').value = [
      '这份文档的核心结论或关键指标是什么？',
      `请列出关键金额或技术指标数值 | | ${firstDoc}#1`,
    ].join('\n');
  }
}

async function submitCreateEvalRun() {
  const corpus = document.getElementById('evalCorpusSelect').value;
  const runName = document.getElementById('evalRunName').value.trim();
  const mode = document.getElementById('evalModeSelect').value;
  const pipes = Array.from(document.querySelectorAll('#evalPipeGroup input:checked')).map(i => i.value);
  if (pipes.length === 0) {
    showToast('请至少勾选一条参评管线');
    return;
  }
  const useCorpusQa = STATE.evalQuestionSource === 'qa_file';
  const questionsText = document.getElementById('evalQuestionsText').value.trim();
  if (!useCorpusQa && !questionsText) {
    showToast('请粘贴评测问题（每行一题），或切换使用目录内 qa.jsonl');
    return;
  }

  const btn = document.getElementById('btnCreateEvalRun');
  const resBar = document.getElementById('evalCreateResultBar');
  btn.disabled = true;
  btn.textContent = '正在执行批量评测与生成报告...';
  resBar.style.display = 'none';

  try {
    const resp = await fetch('/api/runs/create', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        corpus,
        run_name: runName,
        pipelines: pipes,
        mode,
        use_corpus_qa: useCorpusQa,
        questions_text: questionsText,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '创建评测任务失败');

    resBar.style.display = 'block';
    resBar.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <span>评测完成：<b>runs/${escHtml(data.name)}</b>（共 ${data.qa_count} 题 · ${escHtml((data.pipelines || []).join(', '))}）</span>
        <span style="display:inline-flex;gap:6px;">
          <a class="btn btn-sm" href="${escHtml(data.report_url)}" target="_blank">打开完整报告</a>
          <a class="btn btn-sm" href="${escHtml(data.csv_url)}" download>导出 CSV</a>
        </span>
      </div>
    `;
    showToast(`评测任务 ${data.name} 已完成`);
    await loadRuns(data.name);
  } catch (err) {
    showToast('批量评测失败: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '开始批量评测';
  }
}

async function loadRuns(focusRunName) {
  const box = document.getElementById('runsListContainer');
  try {
    const resp = await fetch('/api/runs');
    const data = await resp.json();
    STATE.runs = data.runs || [];
    if (STATE.runs.length === 0) {
      box.innerHTML = `<div style="padding:14px;color:var(--text-muted);font-size:12.5px;">暂无历史评测记录。可在左侧新建自定义评测任务，或点击右上角「运行内置四域基准 (40题)」。</div>`;
      return;
    }

    let rowsHtml = '';
    for (const r of STATE.runs) {
      const modeTag = r.demo_offline_mode
        ? `<span class="status-pill st-muted">离线</span>`
        : `<span class="status-pill st-ok">云端</span>`;
      const pipeSummaries = (r.pipelines || []).map(p => {
        const h = (r.headline || {})[p] || {};
        const ndcg = h['ndcg@10'] != null ? (h['ndcg@10'] * 100).toFixed(1) + '%' : '—';
        const corr = h['correctness'] != null ? (h['correctness'] * 100).toFixed(1) + '%' : '—';
        const cost = h['mean_cost_rmb'] != null ? '¥' + Number(h['mean_cost_rmb']).toFixed(5) : '—';
        return `<div class="mono" style="font-size:11.5px;margin-bottom:2px;"><b>${escHtml(p)}</b>: nDCG=${ndcg} · 准确率=${corr} · 均价=${cost}</div>`;
      }).join('');
      const csvHref = r.csv_url || (`/api/runs/${encodeURIComponent(r.name)}/export.csv`);

      rowsHtml += `
        <tr>
          <td class="mono" style="font-weight:600;">runs/${escHtml(r.name)}</td>
          <td>${modeTag}</td>
          <td class="mono">${r.qa_count} 题</td>
          <td>${pipeSummaries}</td>
          <td class="mono" style="font-size:11.5px;color:var(--text-muted);">${escHtml((r.created_at || '').slice(0, 19).replace('T', ' '))}</td>
          <td>
            <div style="display:flex;gap:5px;flex-wrap:wrap;">
              <a class="btn btn-sm" href="${escHtml(r.report_url)}" target="_blank">打开完整报告</a>
              <a class="btn btn-sm" href="${escHtml(csvHref)}" download>导出 CSV</a>
            </div>
          </td>
        </tr>
      `;
    }
    box.innerHTML = `
      <table class="data-table">
        <thead><tr><th>任务目录</th><th>模式</th><th>题量</th><th>核心指标汇总</th><th>创建时间</th><th>报告与数据</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;

    const selA = document.getElementById('cmpRunA');
    const selB = document.getElementById('cmpRunB');
    const opts = STATE.runs.map(r => `<option value="${escHtml(r.name)}">runs/${escHtml(r.name)}</option>`).join('');
    selA.innerHTML = opts;
    selB.innerHTML = opts;
    if (focusRunName && STATE.runs.some(r => r.name === focusRunName)) {
      selA.value = focusRunName;
      selB.value = focusRunName;
    } else if (STATE.runs.length > 1) {
      selB.selectedIndex = 1;
    }
    document.getElementById('btnOpenFullReport').href = STATE.runs[0].report_url;
    syncComparePipes('A');
    syncComparePipes('B', true);
    runCompare();
  } catch (err) {
    box.innerHTML = `<div style="color:var(--danger);">读取评测列表失败：${escHtml(err.message)}</div>`;
  }
}

function syncComparePipes(side, preferSecondPipe) {
  const runSel = document.getElementById('cmpRun' + side);
  const pipeSel = document.getElementById('cmpPipe' + side);
  const rObj = STATE.runs.find(r => r.name === runSel.value);
  const pipes = (rObj && rObj.pipelines && rObj.pipelines.length) ? rObj.pipelines : ['baseline'];
  pipeSel.innerHTML = pipes.map(p => `<option value="${escHtml(p)}">${escHtml(p)}</option>`).join('');
  if (preferSecondPipe) {
    if (pipes.includes('strong') && pipes[0] !== 'strong') pipeSel.value = 'strong';
    else if (pipes.length > 1) pipeSel.selectedIndex = 1;
  }
}

async function triggerRunDemo() {
  const btn = document.getElementById('btnRunDemo');
  btn.disabled = true;
  btn.textContent = '基准运行中...';
  try {
    const resp = await fetch('/api/run-demo', { method: 'POST' });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '运行失败');
    showToast('四域基准评测已完成，报告已更新');
    await loadRuns('demo');
  } catch (err) {
    showToast('运行失败: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '运行内置四域基准 (40题)';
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
      <div style="font-size:12px;color:var(--text-secondary);margin-bottom:8px;">
        共享配对题数：<b class="mono">${diff.shared_qids}</b> 题 · 对比：
        <code class="mono">${escHtml(diff.run_a)}(${escHtml(diff.pipeline_a)})</code> vs
        <code class="mono">${escHtml(diff.run_b)}(${escHtml(diff.pipeline_b)})</code> ·
        单题均价差：<b class="mono">${costDelta}</b>
      </div>
      <table class="data-table mono">
        <thead>
          <tr>
            <th>分域 (Bucket)</th>
            <th>题数 n</th>
            <th>A 均值</th>
            <th>B 均值</th>
            <th>差值 (B − A)</th>
            <th>95% Bootstrap CI</th>
            <th>置换检验 p 值 (Holm)</th>
          </tr>
        </thead>
        <tbody>
          ${(diff.rows || []).map(row => {
            const pp = row.diff * 100;
            const sign = pp > 0 ? '+' : '';
            const color = pp > 0.01 ? 'var(--success)' : (pp < -0.01 ? 'var(--danger)' : 'var(--text-secondary)');
            const sigBadge = row.significant
              ? `<span class="status-pill st-ok">显著 p=${Number(row.p_value).toFixed(4)}</span>`
              : `<span class="status-pill st-muted">ns (p=${Number(row.p_value).toFixed(4)})</span>`;
            return `
              <tr style="${row.bucket === '总体' ? 'font-weight:600;background:var(--bg-subtle);' : ''}">
                <td>${escHtml(row.bucket)}</td>
                <td>${row.n}</td>
                <td>${(row.mean_a * 100).toFixed(1)}%</td>
                <td>${(row.mean_b * 100).toFixed(1)}%</td>
                <td style="color:${color};font-weight:600;">${sign}${pp.toFixed(1)} pp</td>
                <td>[${(row.ci_low * 100).toFixed(1)}, ${(row.ci_high * 100).toFixed(1)}] pp</td>
                <td>${sigBadge}</td>
              </tr>
            `;
          }).join('')}
        </tbody>
      </table>
    `;
  } catch (err) {
    box.innerHTML = `<div style="color:var(--text-muted);font-size:12px;">对比提示：${escHtml(err.message)}</div>`;
  }
}

/* ==================== 视图 3：成本与接口 ==================== */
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
    if (!resp.ok) throw new Error(data.error || 'TCO 估算失败');

    document.getElementById('tcoRecommendationBanner').textContent = data.recommendation_reason;
    const maxAnnual = Math.max(1, ...(data.pipelines || []).map(r => r.annual_total_rmb));

    document.getElementById('tcoBarsContainer').innerHTML = (data.pipelines || []).map(r => {
      const isRec = r.pipeline === data.recommended_pipeline;
      const widthPct = Math.max(3, Math.min(100, (r.annual_total_rmb / maxAnnual) * 100));
      const qualBadge = r.meets_quality_floor
        ? `<span class="status-pill st-ok">达标 ${(r.estimated_quality * 100).toFixed(1)}%</span>`
        : `<span class="status-pill st-warn">低于目标 ${(r.estimated_quality * 100).toFixed(1)}%</span>`;
      const saveTag = r.savings_vs_visual_pct > 0
        ? `<span class="mono" style="color:var(--success);font-weight:600;font-size:11.5px;">较全视觉省 ${r.savings_vs_visual_pct.toFixed(1)}%</span>`
        : `<span class="mono" style="color:var(--text-muted);font-size:11.5px;">全视觉基准</span>`;

      return `
        <div class="tco-bar-row ${isRec ? 'recommended' : ''}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <div style="font-weight:600;font-size:13px;">
              ${escHtml(r.label)} ${isRec ? '<span class="status-pill st-ok">推荐方案</span>' : ''}
            </div>
            <div style="display:flex;align-items:center;gap:10px;">
              ${qualBadge}
              ${saveTag}
              <span class="mono" style="font-weight:600;font-size:13.5px;">月均 ¥${Number(r.monthly_total_rmb).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})}</span>
            </div>
          </div>
          <div class="tco-track"><div class="tco-fill" style="width:${widthPct.toFixed(1)}%;"></div></div>
          <div class="mono" style="display:flex;justify-content:space-between;font-size:11px;color:var(--text-secondary);flex-wrap:wrap;gap:6px;">
            <span>首年总计：<b>¥${Number(r.annual_total_rmb).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})}</b></span>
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
    showToast('成本计算失败: ' + err.message);
  }
}

async function copyCode(elId, btn) {
  const txt = document.getElementById(elId).textContent;
  try {
    await copyTextSafe(txt);
    const old = btn.textContent;
    btn.textContent = '已复制';
    setTimeout(() => { btn.textContent = old; }, 1500);
  } catch (err) {
    showToast('复制失败: ' + err.message);
  }
}

/* ==================== 视图 4：设置与环境自检 ==================== */
async function loadDoctor(ping) {
  const btn = document.getElementById('btnPingEnvKeys');
  if (ping && btn) {
    btn.disabled = true;
    btn.textContent = '连接测试中...';
  }
  try {
    const resp = await fetch('/api/doctor?ping=' + (ping ? '1' : '0'));
    const data = await resp.json();
    const checks = data.checks || [];
    STATE.readyLive = Boolean(data.ready_live);
    renderTopbarEnvIndicator();

    document.getElementById('doctorKpiRow').innerHTML = `
      <div class="card" style="margin:0;">
        <div class="kpi-lbl">离线检索引擎</div>
        <div class="kpi-val" style="margin-top:4px;color:${data.ready_offline ? 'var(--success)' : 'var(--danger)'};">
          ${data.ready_offline ? '已就绪' : '缺少依赖'}
        </div>
      </div>
      <div class="card" style="margin:0;">
        <div class="kpi-lbl">云端大模型密钥</div>
        <div class="kpi-val" style="margin-top:4px;color:${data.ready_live ? 'var(--success)' : 'var(--warn)'};">
          ${data.ready_live ? (ping ? '网关探活通过' : '已配置密钥') : '未配置（可使用离线引擎）'}
        </div>
      </div>
      <div class="card" style="margin:0;">
        <div class="kpi-lbl">运行环境</div>
        <div class="kpi-val mono" style="margin-top:4px;">Python ${escHtml(data.python_version)} · ${escHtml(data.platform)}</div>
      </div>
    `;

    const badgeFor = st => {
      if (st === 'OK') return `<span class="status-pill st-ok">正常</span>`;
      if (st === 'WARN') return `<span class="status-pill st-warn">提示</span>`;
      if (st === 'MISSING') return `<span class="status-pill st-err">缺失</span>`;
      return `<span class="status-pill st-muted">可选</span>`;
    };

    document.getElementById('doctorCardsGrid').innerHTML = checks.map(c => `
      <div class="doc-check-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <span style="font-size:11px;font-weight:600;color:var(--text-muted);">${escHtml(c.category)}</span>
          ${badgeFor(c.status)}
        </div>
        <div style="font-weight:600;font-size:13px;">${escHtml(c.item)}</div>
        <div style="font-size:12px;color:var(--text-secondary);">${escHtml(c.note)}</div>
      </div>
    `).join('');

    if (ping) showToast('已完成网关连通性测试');
  } catch (err) {
    showToast('环境检查失败: ' + err.message);
  } finally {
    if (ping && btn) {
      btn.disabled = false;
      btn.textContent = '测试连接';
    }
  }
}

/* 键盘快捷键 */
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

/* 初始化 */
window.addEventListener('DOMContentLoaded', async () => {
  initTheme();
  await Promise.all([loadCorpora('cdocrag-mini'), loadEnvConfig()]);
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
