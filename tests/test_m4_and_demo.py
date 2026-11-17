"""M3/M4 升级与全链路回归测试：
1. 五项核心接线层 Bug 回归（分桶成本不跨管线混算、缓存命中冷启动成本回填、中间扫描页精确 parse_loss、
   非主指标表不混贴 Holm 箭头、限时折扣过期判定）；
2. MinerU 2.5~4.x 真实输出命名（{stem}_content_list.json / v2 / 公式 / 列表）与 PyMuPDFStruct 表格还原；
3. P3 visual 视觉管线全组件（PageImageParser / ByPageChunker / ColQwenEmbedder / VLMPageEmbedder /
   MaxSimRetriever / VLMGenerator / F14 代理忠实度）；
4. 零 Embedding Key 组件（LocalNGramEmbedder / LLMReranker / 纯 BM25 embedder=None）与 doctor/demo CLI。
"""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import httpx
import pymupdf
import pytest
from rich.console import Console
from typer.testing import CliRunner

from ragdoctor.chunkers.by_page import ByPageChunker
from ragdoctor.cli import app
from ragdoctor.core.config import (
    ComponentConfig,
    ModelPrice,
    PipelineConfig,
    PriceTable,
    PriceTier,
    builtin_pipelines,
    load_pipeline,
    load_prices,
)
from ragdoctor.core.schema import (
    Chunk,
    DocStat,
    Document,
    Evidence,
    IndexRecord,
    Page,
    Query,
    RetrievedChunk,
    load_qa,
)
from ragdoctor.embedders.colqwen import ColQwenEmbedder, VLMPageEmbedder
from ragdoctor.embedders.local_embed import LocalNGramEmbedder
from ragdoctor.eval.aggregate import decompose_failures, indexed_pages_of
from ragdoctor.eval.cost import stage_cost_rmb
from ragdoctor.eval.judge import FaithfulnessJudge, JudgeSettings, JudgeVerdict
from ragdoctor.eval.retrieval_metrics import score_query
from ragdoctor.eval.runner import run_suite
from ragdoctor.generators.vlm import VLMGenerator
from ragdoctor.parsers.mineru import MinerUParser, parse_content_list
from ragdoctor.parsers.page_image import PageImageParser
from ragdoctor.parsers.pymupdf import PyMuPDFParser
from ragdoctor.parsers.pymupdf_struct import PyMuPDFStructParser
from ragdoctor.pipeline import Pipeline, build_pipeline
from ragdoctor.report.html import render_html
from ragdoctor.report.terminal import render_report
from ragdoctor.rerankers.llm_rerank import LLMReranker
from ragdoctor.retrievers.bm25 import BM25Retriever
from ragdoctor.retrievers.dense import DenseRetriever
from ragdoctor.retrievers.maxsim import MaxSimRetriever
from tests.helpers import chat_response, make_embedding_handler

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
QA_PATH = EXAMPLES_DIR / "qa.jsonl"
cli_runner = CliRunner()


# --------------------------------------------------------------------------------------
# 1. 五项核心 Bug 回归测试
# --------------------------------------------------------------------------------------


class TestCoreBugRegressions:
    def test_per_bucket_cost_not_mixed_across_pipelines(self, tmp_path, monkeypatch):
        """回归 Bug #1：两条成本相差 10 倍的管线同跑时，BucketReport.mean_cost_rmb 必须各自独立。"""
        monkeypatch.setenv("RAGD_K", "sk-test")
        prices = PriceTable(
            version=2,
            fetched_at="2026-11-18",
            models={
                "p:cheap": ModelPrice(provider="p", tiers=[PriceTier(input_per_mtok_rmb=1.0, output_per_mtok_rmb=2.0)]),
                "p:pricey": ModelPrice(provider="p", tiers=[PriceTier(input_per_mtok_rmb=20.0, output_per_mtok_rmb=40.0)]),
                "local:char_ngram": ModelPrice(provider="local", free=True, tiers=[PriceTier()]),
            },
        )
        from ragdoctor.generators.deepseek import DeepSeekGenerator

        def make_pipe(name: str, gen_model: str) -> Pipeline:
            return Pipeline(
                config=PipelineConfig(
                    name=name,
                    parser=ComponentConfig(name="pymupdf"),
                    chunker=ComponentConfig(name="by_page"),
                    embedder=ComponentConfig(name="local_ngram"),
                    retriever=ComponentConfig(name="dense", params={"top_k": 2}),
                    generator=ComponentConfig(
                        name="deepseek",
                        params={"provider": "p", "base_url": "https://x/v1", "model": gen_model, "api_key_env": "RAGD_K"},
                    ),
                ),
                parser=PyMuPDFParser(),
                chunker=ByPageChunker(),
                embedder=LocalNGramEmbedder(),
                retriever=DenseRetriever(top_k=2),
                generator=DeepSeekGenerator(
                    base_url="https://fake.test/v1",
                    model=gen_model,
                    provider="p",
                    api_key_env="RAGD_K",
                    cache_dir=str(tmp_path / f"c_{name}"),
                    transport=httpx.MockTransport(lambda req: chat_response("答案（《x.pdf》第 1 页）")),
                ),
            )

        out = tmp_path / "exp_cost"
        asyncio.run(
            run_suite(
                [make_pipe("cheap_p", "cheap"), make_pipe("pricey_p", "pricey")],
                load_qa(QA_PATH)[:3],
                EXAMPLES_DIR,
                out,
                qa_path=QA_PATH,
                prices=prices,
            )
        )
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        by_key = {(b["pipeline"], b["bucket"]): b["mean_cost_rmb"] for b in summary["buckets"]}
        assert by_key[("pricey_p", "text")] == pytest.approx(20 * by_key[("cheap_p", "text")])
        assert by_key[("pricey_p", "总体")] == pytest.approx(20 * by_key[("cheap_p", "总体")])

        # 回归 Bug #3：元/题表与 Page-Recall@5 表不得混贴主指标的 ▲/▼ 或 +0 差值
        buf = io.StringIO()
        render_report(out, console=Console(width=110, file=buf, legacy_windows=False))
        rendered = buf.getvalue()
        html = render_html(out)
        assert "0%<" in html and "50%<" in html and "100%<" in html  # 回归 Bug #4：SVG 纵轴不再是 0, 0, 1
        assert "RAGDoctor 分域体检报告" in rendered

    def test_cached_embedding_preserves_cold_start_index_cost(self, tmp_path, monkeypatch):
        """回归 Bug #2：第二条管线命中同一份本地 embedding 缓存时，IndexRecord 冷启动 token 不归零。"""
        monkeypatch.setenv("RAGD_K", "sk-test")
        from ragdoctor.chunkers.fixed_window import FixedWindowChunker
        from ragdoctor.embedders.api_embed import ApiEmbedder
        from ragdoctor.generators.deepseek import DeepSeekGenerator

        class CharTok:
            def encode_offsets(self, text):
                return [(i, i + 1) for i in range(len(text))]

        shared_cache = str(tmp_path / "shared_cache")

        def build_one(name: str) -> Pipeline:
            return Pipeline(
                config=PipelineConfig(
                    name=name,
                    parser=ComponentConfig(name="pymupdf"),
                    chunker=ComponentConfig(name="fixed_window"),
                    embedder=ComponentConfig(
                        name="api_embed",
                        params={"provider": "p", "base_url": "https://fake.test/v1", "model": "m", "api_key_env": "RAGD_K"},
                    ),
                    retriever=ComponentConfig(name="dense"),
                    generator=ComponentConfig(
                        name="deepseek",
                        params={"provider": "p", "base_url": "https://fake.test/v1", "model": "m", "api_key_env": "RAGD_K"},
                    ),
                ),
                parser=PyMuPDFParser(),
                chunker=FixedWindowChunker(CharTok(), chunk_size=512, overlap=64),
                embedder=ApiEmbedder(
                    provider="p",
                    base_url="https://fake.test/v1",
                    model="m",
                    api_key_env="RAGD_K",
                    cache_dir=shared_cache,
                    transport=httpx.MockTransport(make_embedding_handler()),
                ),
                retriever=DenseRetriever(top_k=3),
                generator=DeepSeekGenerator(
                    base_url="https://fake.test/v1",
                    model="m",
                    provider="p",
                    api_key_env="RAGD_K",
                    cache_dir=shared_cache,
                    transport=httpx.MockTransport(lambda req: chat_response("答")),
                ),
            )

        idx1 = asyncio.run(build_one("p1").index(EXAMPLES_DIR))
        idx2 = asyncio.run(build_one("p2").index(EXAMPLES_DIR))
        assert idx1.usage["embed_docs"].requests > 0
        assert idx2.usage["embed_docs"].requests == 0  # 全命中本地缓存
        assert idx2.usage["embed_docs"].prompt_tokens > 0  # 冷启动标准口径依然非零！
        assert idx2.usage["embed_docs"].billed_tokens() == (0, 0)  # 真实账单仍为 0

    def test_middle_scan_page_exact_parse_loss(self):
        """回归 Bug #5：中间页（第 2 页）为扫描无文本页、第 1 和第 3 页有文本时，第 2 页精确归因 parse_loss。"""
        idx = IndexRecord(
            pipeline="p1",
            docs=[DocStat(doc_id="mid_scan.pdf", pages=3, pages_with_text=2, indexed_pages=[1, 3])],
        )
        covered = indexed_pages_of([idx])
        assert covered == {("mid_scan.pdf", 1), ("mid_scan.pdf", 3)}
        q_mid = Query(qid="qm", question="q", evidence=[Evidence(doc="mid_scan.pdf", page=2)])
        from ragdoctor.core.schema import RetrievalResult

        sc = score_query(RetrievalResult(qid="qm", hits=[]), q_mid)
        assert sc is not None
        verdicts = {"qm": JudgeVerdict(qid="qm", pipeline="p1", label="ABSTAIN", score=0, judge_model="j")}
        fd = decompose_failures([sc], verdicts, covered, {"qm": q_mid}, k=5)
        assert fd.parse_loss == 1.0 and fd.rank_loss == 0.0

    def test_expired_discount_until_reverts_when_as_of_passed(self):
        plus = load_prices().lookup("qwen3.7-plus", "bailian")
        assert plus is not None
        from ragdoctor.core.schema import TokenUsage

        u = TokenUsage(model="qwen3.7-plus", provider="bailian", prompt_tokens=1_000, completion_tokens=100, requests=1)
        # 未传 as_of 时保持历史快照 0.8 折；传入过期后日期恢复原价 1.0
        assert stage_cost_rmb(u, plus, as_of="2026-08-01") < stage_cost_rmb(u, plus, as_of="2026-11-18")
        assert plus.effective_discount("2026-11-18") == 1.0


# --------------------------------------------------------------------------------------
# 2. MinerU 2.5~4.x 兼容与 PyMuPDFStruct 结构化解析测试
# --------------------------------------------------------------------------------------


class TestMinerUAndStructAlignment:
    def test_mineru_finds_prefixed_content_list_and_parses_v4_blocks(self, tmp_path):
        """真实 MinerU CLI 输出文件名为 {stem}_content_list.json，且含公式/列表/代码块。"""
        pdf_path = tmp_path / "report_2025.pdf"
        doc = pymupdf.open()
        doc.new_page()
        doc.new_page()
        doc.save(pdf_path)
        doc.close()

        out_sub = tmp_path / "mineru_out" / "report_2025" / "vlm"
        out_sub.mkdir(parents=True)
        items = [
            {"type": "title", "text": "第一章 关键方程", "text_level": 1, "page_idx": 0},
            {"type": "interline_equation", "latex": "E = mc^2", "page_idx": 0},
            {"type": "list", "list_items": ["第一项指标", "第二项指标"], "page_idx": 1},
            {"type": "code_body", "code_body": "x = 42", "page_idx": 1},
        ]
        (out_sub / "report_2025_content_list.json").write_text(
            json.dumps(items, ensure_ascii=False), encoding="utf-8"
        )
        parsed = MinerUParser(work_dir=tmp_path / "mineru_out").parse(pdf_path)
        assert "$$" in parsed.pages[0].text and "E = mc^2" in parsed.pages[0].text
        assert "- 第一项指标" in parsed.pages[1].text
        assert "x = 42" in parsed.pages[1].text

    def test_mineru_fallback_to_pymupdf_struct_when_binary_absent(self, tmp_path, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda name: None)
        parser = MinerUParser(work_dir=tmp_path / "empty", fallback="pymupdf_struct")
        parsed = parser.parse(EXAMPLES_DIR / "sample_annual_report.pdf")
        assert parsed.num_pages == 6
        assert "pymupdf_struct" in parsed.meta["parser_backend"]

    def test_pymupdf_struct_recovers_column_stream_table(self, tmp_path):
        """列优先写入的网格表格：PyMuPDF 纯文本流行列脱节，PyMuPDFStruct 还原同行 `|` 分隔。"""
        pdf_path = tmp_path / "col_table.pdf"
        d = pymupdf.open()
        p = d.new_page()
        # 2x2 表格，按列写入
        cells = [[(50, 100, 200, 130), (200, 100, 350, 130)], [(50, 130, 200, 160), (200, 130, 350, 160)]]
        vals = [["Item", "Revenue"], ["AlphaLine", "987.6M"]]
        for r in range(2):
            for c in range(2):
                p.draw_rect(pymupdf.Rect(*cells[r][c]), color=(0, 0, 0), width=0.8)
        for c in range(2):
            for r in range(2):
                x0, y0, x1, y1 = cells[r][c]
                p.insert_textbox(pymupdf.Rect(x0 + 4, y0 + 4, x1 - 4, y1 - 2), vals[r][c], fontsize=10)
        d.save(pdf_path)
        d.close()

        struct_doc = PyMuPDFStructParser().parse(pdf_path)
        assert "AlphaLine | 987.6M" in struct_doc.pages[0].text


# --------------------------------------------------------------------------------------
# 3. M4 P3 Visual 管线与新增组件全离线测试
# --------------------------------------------------------------------------------------


class TestVisualPipelineAndComponents:
    def test_builtin_pipelines_include_all_three_spec_presets(self):
        assert {"baseline", "strong", "visual"} <= set(builtin_pipelines())
        vis = load_pipeline("visual")
        assert vis.parser.name == "page_image"
        assert vis.chunker.name == "by_page"
        assert vis.retriever.name == "maxsim"
        assert vis.generator.name == "vlm"
        # 价格表覆盖 visual 默认模型，且全部内置管线生成模型均与默认 Judge（GLM 系）跨家族
        from ragdoctor.eval.judge import load_judge_config

        judge_cfg = load_judge_config()
        prices = load_prices()
        assert prices.lookup(judge_cfg.model, judge_cfg.provider) is not None
        assert prices.lookup(vis.generator.params["model"], vis.generator.params["provider"]) is not None
        assert "glm" in judge_cfg.model.lower()
        for preset in ("baseline", "strong", "visual"):
            gen_m = load_pipeline(preset).generator.params["model"].lower()
            assert "glm" not in gen_m, f"{preset} 与 Judge 同族"

    def test_colqwen_maxsim_and_vlm_generator_end_to_end(self, tmp_path, monkeypatch):
        """P3 完整端到端契约：扫描件第 3 页无文本层，但视觉管线渲染出 PNG、命中第 3 页并看图回答。"""
        monkeypatch.setenv("RAGD_VLM_KEY", "sk-vlm")
        scan_pdf = EXAMPLES_DIR / "sample_scan.pdf"
        single_dir = tmp_path / "docs"
        single_dir.mkdir()
        (single_dir / "sample_scan.pdf").write_bytes(scan_pdf.read_bytes())

        # ColQwen 打桩：第 3 页（下标 2）给 [1, 0] 方向多向量，查询也给 [1, 0]，确保扫描页排第 1
        def fake_encode_imgs(paths: list[str]):
            out = []
            for p in paths:
                if "page_0003" in p:
                    out.append([[1.0, 0.0], [0.9, 0.1]])
                else:
                    out.append([[0.0, 1.0], [0.1, 0.9]])
            return out

        vlm_calls: list[dict] = []

        def vlm_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            vlm_calls.append(body)
            return chat_response("出厂编号 SN-2087-0416（《sample_scan.pdf》第 3 页）")

        pipe = Pipeline(
            config=PipelineConfig(
                name="visual",
                parser=ComponentConfig(name="page_image"),
                chunker=ComponentConfig(name="by_page"),
                embedder=ComponentConfig(name="colqwen"),
                retriever=ComponentConfig(name="maxsim", params={"top_k": 2}),
                generator=ComponentConfig(
                    name="vlm",
                    params={"provider": "siliconflow", "base_url": "https://fake.test/v1", "model": "THUDM/GLM-4.5V", "api_key_env": "RAGD_VLM_KEY"},
                ),
            ),
            parser=PageImageParser(dpi=72, cache_dir=tmp_path / "img_cache"),
            chunker=ByPageChunker(),
            embedder=ColQwenEmbedder(
                cache_dir=str(tmp_path / "cache"),
                encode_images_fn=fake_encode_imgs,
                encode_query_fn=lambda q: [[1.0, 0.0]],
            ),
            retriever=MaxSimRetriever(top_k=2),
            generator=VLMGenerator(
                base_url="https://fake.test/v1",
                model="THUDM/GLM-4.5V",
                provider="siliconflow",
                api_key_env="RAGD_VLM_KEY",
                cache_dir=str(tmp_path / "cache"),
                transport=httpx.MockTransport(vlm_handler),
            ),
        )

        async def _go():
            idx = await pipe.index(single_dir)
            rec = await pipe.ask("外观检测线 3 号机的出厂编号是多少？", qid="q007", qa_type="scan")
            # 第二次问答验证 VLM DiskCache 命中
            rec2 = await pipe.ask("外观检测线 3 号机的出厂编号是多少？", qid="q007", qa_type="scan")
            return idx, rec, rec2

        idx, rec, rec2 = asyncio.run(_go())
        assert idx.total_pages == 3 and idx.embedding_dim == 2
        assert "gpu_hours" in idx.compute
        assert idx.docs[0].indexed_pages == [1, 2, 3]
        assert rec.retrieval.page_hits()[0] == Evidence(doc="sample_scan.pdf", page=3)
        assert "SN-2087-0416" in rec.answer
        assert len(vlm_calls) == 1 and rec2.usage["generate"].requests == 0
        # 验证发送给 VLM 的是 OpenAI 兼容 image_url base64 结构
        user_parts = vlm_calls[0]["messages"][1]["content"]
        assert any(p.get("type") == "image_url" for p in user_parts)

    def test_visual_faithfulness_uses_f14_page_text_proxy(self, tmp_path, monkeypatch):
        """F14 验证：纯扫描页无 text_proxy 时忠实度诚实返回 no_judgeable_context，不冤枉记 0 分。"""
        monkeypatch.setenv("RAGD_K", "sk-test")
        scan_dir = tmp_path / "docs"
        scan_dir.mkdir()
        (scan_dir / "sample_scan.pdf").write_bytes((EXAMPLES_DIR / "sample_scan.pdf").read_bytes())

        pipe = Pipeline(
            config=PipelineConfig(
                name="visual",
                parser=ComponentConfig(name="page_image"),
                chunker=ComponentConfig(name="by_page"),
                embedder=ComponentConfig(name="local_ngram"),
                retriever=ComponentConfig(name="maxsim", params={"top_k": 1}),
                generator=ComponentConfig(
                    name="vlm",
                    params={"provider": "siliconflow", "base_url": "https://fake.test/v1", "model": "THUDM/GLM-4.5V", "api_key_env": "RAGD_K"},
                ),
            ),
            parser=PageImageParser(dpi=72, cache_dir=tmp_path / "imgs"),
            chunker=ByPageChunker(),
            embedder=ColQwenEmbedder(
                cache_dir=str(tmp_path / "c"),
                encode_images_fn=lambda ps: [[[1.0, 0.0]] if "page_0003" in p else [[0.0, 1.0]] for p in ps],
                encode_query_fn=lambda q: [[1.0, 0.0]],
            ),
            retriever=MaxSimRetriever(top_k=1),
            generator=VLMGenerator(
                base_url="https://fake.test/v1",
                model="THUDM/GLM-4.5V",
                provider="siliconflow",
                api_key_env="RAGD_K",
                cache_dir=str(tmp_path / "c"),
                transport=httpx.MockTransport(lambda req: chat_response("出厂编号 SN-2087-0416（《sample_scan.pdf》第 3 页）")),
            ),
        )
        from ragdoctor.eval.judge import CorrectnessJudge

        settings = JudgeSettings(provider="siliconflow", base_url="https://fake.test/v1", model="Qwen/Qwen3.5-397B-A17B", api_key_env="RAGD_K")
        transport = httpx.MockTransport(
            lambda req: chat_response('{"reason":"一致","missing_points":[],"label":"CORRECT"}')
        )
        judge = CorrectnessJudge.from_settings(settings, cache_dir=str(tmp_path / "jc"), transport=transport)
        faith = FaithfulnessJudge.from_settings(settings, cache_dir=str(tmp_path / "jc"), transport=transport)

        q_scan = [q for q in load_qa(QA_PATH) if q.qid == "q007"]
        prices = load_prices()
        prices.models["local:colqwen2"].hourly_rmb = 2.5  # 给卡时单价使 strict=True 核算通过
        out = tmp_path / "vis_run"
        asyncio.run(
            run_suite([pipe], q_scan, scan_dir, out, prices=prices, judge=judge, faithfulness=faith)
        )
        faith_line = json.loads((out / "faithfulness.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert faith_line["context_mode"] == "page_text_proxy"
        assert faith_line["status"] == "no_judgeable_context"
        assert faith_line["score"] is None

    def test_pure_bm25_without_embedder_and_llm_reranker(self, tmp_path, monkeypatch):
        """无 embedder（embedder=None）+ BM25 + LLMReranker 单 Chat Key 管线端到端跑通。"""
        monkeypatch.setenv("RAGD_CHAT", "sk-chat")
        from ragdoctor.generators.deepseek import DeepSeekGenerator

        def handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            sys_txt = body["messages"][0]["content"]
            if "排序器" in sys_txt:
                return chat_response('{"ranking": [1, 0]}')
            return chat_response("同比增长 18.3%（《sample_annual_report.pdf》第 3 页）")

        pipe = Pipeline(
            config=PipelineConfig(
                name="bm25_only",
                parser=ComponentConfig(name="pymupdf_struct"),
                chunker=ComponentConfig(name="by_page"),
                embedder=None,
                retriever=ComponentConfig(name="bm25", params={"top_k": 3}),
                reranker=ComponentConfig(name="llm_rerank", params={"top_n": 2}),
                generator=ComponentConfig(
                    name="deepseek",
                    params={"provider": "opencode", "base_url": "https://fake.test/v1", "model": "deepseek-v4.1-flash", "api_key_env": "RAGD_CHAT"},
                ),
            ),
            parser=PyMuPDFStructParser(),
            chunker=ByPageChunker(skip_empty=True),
            embedder=None,
            retriever=BM25Retriever(top_k=3),
            reranker=LLMReranker(
                base_url="https://fake.test/v1",
                model="deepseek-v4.1-flash",
                provider="opencode",
                api_key_env="RAGD_CHAT",
                top_n=2,
                cache_dir=str(tmp_path / "c"),
                transport=httpx.MockTransport(handler),
            ),
            generator=DeepSeekGenerator(
                base_url="https://fake.test/v1",
                model="deepseek-v4.1-flash",
                provider="opencode",
                api_key_env="RAGD_CHAT",
                cache_dir=str(tmp_path / "c"),
                transport=httpx.MockTransport(handler),
            ),
        )

        async def _go():
            idx = await pipe.index(EXAMPLES_DIR)
            rec = await pipe.ask("2024 年公司研发费用同比增长多少？")
            return idx, rec

        idx, rec = asyncio.run(_go())
        assert idx.embedding_dim == 0
        assert "embed_query" not in rec.usage
        assert "rerank" in rec.usage
        assert "18.3%" in rec.answer


# --------------------------------------------------------------------------------------
# 4. CLI doctor 与 demo 端到端烟雾测试
# --------------------------------------------------------------------------------------


class TestDoctorAndDemoCLI:
    def test_doctor_command_runs_without_keys(self, monkeypatch):
        monkeypatch.setattr("ragdoctor.demo.load_env_file", lambda *a, **kw: {})
        res = cli_runner.invoke(app, ["doctor"])
        assert res.exit_code == 0, res.output
        assert "RAGDoctor 环境与管线就绪体检" in res.output
        assert "ragdoctor demo" in res.output

    def test_demo_offline_runs_three_pipelines_and_writes_html(self, tmp_path):
        out_dir = tmp_path / "demo_run"
        html_path = tmp_path / "demo_report.html"
        res = cli_runner.invoke(
            app, ["demo", "--out", str(out_dir), "--html", str(html_path)]
        )
        assert res.exit_code == 0, res.output
        assert html_path.is_file()
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        # 验证三条管线在四域上跑出真实预期规律：
        # 1) 扫描桶：P1/P2 为 0，P3 visual 大幅领先
        # 2) 表格桶：P2 strong 显著高于 P1 baseline
        by_key = {(b["pipeline"], b["bucket"]): b for b in summary["buckets"]}
        assert by_key[("baseline", "scan")]["correctness"]["mean"] == 0.0
        assert by_key[("strong", "scan")]["correctness"]["mean"] == 0.0
        assert by_key[("visual", "scan")]["correctness"]["mean"] >= 0.8
        assert (
            by_key[("strong", "table")]["correctness"]["mean"]
            > by_key[("baseline", "table")]["correctness"]["mean"]
        )
        html = html_path.read_text(encoding="utf-8")
        assert 'src="http' not in html and 'href="http' not in html
        assert "按题横向对比" in html

    def test_chat_offline_repl_switch_and_retry(self):
        """测试交互式问答台：支持提问、查看命中片段、热切换管线重跑与退出。"""
        script = (
            "远航精密截至 2025 年末在职员工总数和研发工程技术人员分别是多少？\n"
            "/hits\n"
            "/switch visual\n"
            "/retry\n"
            "/quit\n"
        )
        res = cli_runner.invoke(app, ["chat", "--offline"], input=script)
        assert res.exit_code == 0, res.output
        assert "2,860" in res.output
        assert "[visual] 回答" in res.output

    def test_quickstart_template_option(self):
        res = cli_runner.invoke(app, ["quickstart"], input="4\n")
        assert res.exit_code == 0, res.output
        assert "自定义 PDF 选型四步法" in res.output
