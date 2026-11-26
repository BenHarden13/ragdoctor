"""产品化升级集成测试：
1. P4 smart 自适应多模态路由管线（SmartPageRouterParser / SmartHybridChunker / HybridMultimodalEmbedder / SmartRouterGenerator / smart.yaml）；
2. 企业生产投产 TCO 预算测算与选型处方引擎（estimate_production_tco / recommend_deployment / CLI tco --export-yaml）；
3. 本地交互式 Web Studio 与 /api/v1/ask 生产微服务接口（StudioApp 全路由与安全边界校验）；
4. 新版旗舰级单文件诊断看板（五维 SVG 雷达图 / TCO 实时滑块 / 深浅色主题 / 引用胶囊高亮）。
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import urllib.request
from pathlib import Path

import httpx
import pymupdf
from typer.testing import CliRunner

from ragdoctor.cli import app
from ragdoctor.core.config import builtin_pipelines, load_pipeline, load_prices
from ragdoctor.embedders.hybrid_multimodal import HybridMultimodalEmbedder
from ragdoctor.eval.cost import index_cost, record_cost
from ragdoctor.eval.tco import estimate_production_tco, recommend_deployment
from ragdoctor.generators.smart_router import SmartRouterGenerator
from ragdoctor.parsers.smart_hybrid import SmartHybridChunker, SmartPageRouterParser
from ragdoctor.pipeline import build_pipeline
from ragdoctor.studio import StudioApp, create_studio_server
from tests.helpers import chat_response, make_embedding_handler

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
CDOC_DIR = REPO_ROOT / "datasets" / "cdocrag-mini"
cli_runner = CliRunner()


# --------------------------------------------------------------------------------------
# 1. P4 Smart 自适应多模态路由管线契约测试
# --------------------------------------------------------------------------------------


class TestSmartPrescriptionPipeline:
    def test_smart_preset_is_registered_and_builds(self, monkeypatch):
        monkeypatch.setenv("SILICONFLOW_API_KEY", "sk-test")
        assert "smart" in builtin_pipelines()
        cfg = load_pipeline("smart")
        pipe = build_pipeline(cfg)
        assert isinstance(pipe.parser, SmartPageRouterParser)
        assert isinstance(pipe.chunker, SmartHybridChunker)
        assert isinstance(pipe.embedder, HybridMultimodalEmbedder)
        assert isinstance(pipe.generator, SmartRouterGenerator)

    def test_smart_router_selectively_captions_scans_and_routes_generation(self, tmp_path, monkeypatch):
        """混合语料（1 页纯文本表 + 1 页无文本扫描件）：只对扫描页调 VLM 转写，文本问走文本模型、扫描问走 VLM。"""
        monkeypatch.setenv("RAGD_K", "sk-test")
        docs_dir = tmp_path / "mixed_docs"
        docs_dir.mkdir()

        pdf_path = docs_dir / "mixed_contract.pdf"
        doc = pymupdf.open()
        # 第 1 页：原生电子文本
        p1 = doc.new_page()
        p1.insert_text((72, 100), "第一章 年度维保合同金额\n本合同 2025 年度维保总价为 360 万元，质保期 24 个月。" * 3)
        # 第 2 页：纯光栅图像页（无文本层）
        tmp_img_doc = pymupdf.open()
        tp = tmp_img_doc.new_page(width=400, height=300)
        tp.insert_text((40, 120), "SCAN SEAL: CERT-9981")
        png_bytes = tp.get_pixmap(dpi=100).tobytes("png")
        tmp_img_doc.close()
        p2 = doc.new_page()
        p2.insert_image(pymupdf.Rect(50, 50, 350, 250), stream=png_bytes)
        doc.save(pdf_path)
        doc.close()

        vlm_caption_calls = 0
        gen_models_called: list[str] = []
        emb_handler = make_embedding_handler(dim=16)

        def router_transport(req: httpx.Request) -> httpx.Response:
            nonlocal vlm_caption_calls
            if req.url.path.endswith("/embeddings"):
                return emb_handler(req)
            body = json.loads(req.content)
            model_name = body.get("model", "")
            # 判断是否为索引期 VLM 页面转写
            msgs = body.get("messages", [])
            if msgs and isinstance(msgs[0].get("content"), list):
                vlm_caption_calls += 1
                return chat_response("特种设备批文编号 CERT-9981，核准压力 4.2 MPa")
            gen_models_called.append(model_name)
            if "VL" in model_name:
                return chat_response("批文编号为 CERT-9981（《mixed_contract.pdf》第 2 页）")
            return chat_response("年度维保总价 360 万元（《mixed_contract.pdf》第 1 页）")

        transport = httpx.MockTransport(router_transport)
        cfg = load_pipeline("smart")
        pipe = build_pipeline(cfg)
        pipe.parser = SmartPageRouterParser(dpi=96, cache_dir=tmp_path / "imgs")
        pipe.embedder = HybridMultimodalEmbedder(
            provider="siliconflow",
            base_url="https://fake.test/v1",
            embed_model="Pro/BAAI/bge-m3",
            vlm_model="Qwen/Qwen3-VL-32B-Instruct",
            api_key_env="RAGD_K",
            cache_dir=str(tmp_path / "cache"),
            transport=transport,
        )
        pipe.reranker = None  # 用纯 BM25 精确词项匹配验证第 1 页文本块与第 2 页扫描摘要块各自命中第一
        from ragdoctor.retrievers.bm25 import BM25Retriever

        pipe.retriever = BM25Retriever(top_k=1)
        pipe.generator = SmartRouterGenerator(
            provider="siliconflow",
            base_url="https://fake.test/v1",
            text_model="deepseek-ai/DeepSeek-V4-Flash",
            vision_model="Qwen/Qwen3-VL-32B-Instruct",
            api_key_env="RAGD_K",
            cache_dir=str(tmp_path / "cache"),
            transport=transport,
        )

        async def _run():
            try:
                idx = await pipe.index(docs_dir)
                r_text = await pipe.ask("2025 年度维保总价是多少？", qid="qt")
                r_scan = await pipe.ask("特种设备批文编号 CERT-9981 的核准信息？", qid="qs")
                return idx, r_text, r_scan
            finally:
                await pipe.aclose()

        idx, r_text, r_scan = asyncio.run(_run())
        # 2 页 PDF 中只有第 2 页（扫描页）触发了 VLM 索引转写！
        assert vlm_caption_calls == 1
        assert idx.docs[0].indexed_pages == [1, 2]
        assert r_text.usage["generate"].model == "deepseek-ai/DeepSeek-V4-Flash"
        assert r_scan.usage["generate"].model == "Qwen/Qwen3-VL-32B-Instruct"

        prices = load_prices()
        ic = index_cost(idx, prices, strict=True)
        rc_t = record_cost(r_text, prices, strict=True)
        rc_s = record_cost(r_scan, prices, strict=True)
        assert ic.total_rmb > 0 and rc_s.total_rmb > rc_t.total_rmb > 0


# --------------------------------------------------------------------------------------
# 2. 企业投产 TCO 预算引擎与 CLI 导出测试
# --------------------------------------------------------------------------------------


class TestEnterpriseTCOAndCLI:
    def test_recommend_deployment_picks_smart_for_mixed_enterprise_workload(self):
        rec = recommend_deployment(
            corpus_pages=50_000,
            monthly_new_pages=5_000,
            daily_queries=1_000,
            domain_weights={"text": 0.4, "table": 0.3, "scan": 0.15, "formula": 0.15},
            quality_floor=0.85,
        )
        assert rec["recommended_pipeline"] == "smart"
        assert rec["meets_quality_floor"] is True
        assert rec["savings_vs_visual_pct"] > 0.40

        # 纯报表+文本（0% 扫描件、0% 光栅公式）且质量门槛 0.90 时自动优选更便宜的 strong
        rec_no_scan = estimate_production_tco(
            corpus_pages=50_000,
            monthly_new_pages=5_000,
            daily_queries=1_000,
            domain_weights={"text": 0.5, "table": 0.5, "scan": 0.0, "formula": 0.0},
            quality_floor=0.90,
        )
        assert rec_no_scan["recommended_pipeline"] == "strong"

    def test_tco_cli_prints_table_and_exports_production_yaml(self, tmp_path):
        out_yaml = tmp_path / "prod_smart.yaml"
        res = cli_runner.invoke(
            app,
            ["tco", "--pages", "20000", "--daily-queries", "800", "--export-yaml", str(out_yaml)],
        )
        assert res.exit_code == 0, res.output
        assert "smart" in res.output
        assert out_yaml.is_file()
        loaded = load_pipeline(out_yaml)
        assert loaded.name == "smart"


# --------------------------------------------------------------------------------------
# 3. Web Studio 产品工作台与 /api/v1/ask 微服务全链路测试
# --------------------------------------------------------------------------------------


class TestWebStudioAndProductionAPI:
    def test_studio_spa_pdf_rendering_upload_security_and_arena(self, tmp_path):
        studio = StudioApp(workspace=REPO_ROOT)
        studio.uploads_dir = tmp_path / "uploads"
        studio.uploads_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1) 首页 SPA 零外部 CDN 且包含四大核心工作台视图
            r_home = studio.handle_request("GET", "/")
            assert r_home.status == 200
            html = r_home.body.decode("utf-8")
            assert 'src="http' not in html and 'href="http' not in html
            assert "Arena" in html or "竞技场" in html

            # 2) 语料发现与 PDF 物理页实时 PNG 渲染 + 路径穿越拦截
            r_corp = studio.handle_request("GET", "/api/corpora")
            assert r_corp.status == 200
            corp_data = json.loads(r_corp.body)
            assert any(c["id"] == "examples" for c in corp_data["corpora"])

            r_page = studio.handle_request(
                "GET", "/api/pdf-page?corpus=examples&doc=sample_annual_report.pdf&page=2&dpi=96"
            )
            assert r_page.status == 200 and r_page.content_type == "image/png"
            assert r_page.body.startswith(b"\x89PNG")

            r_trav = studio.handle_request("GET", "/api/pdf-page?corpus=examples&doc=../pyproject.toml&page=1")
            assert r_trav.status in (400, 403, 404)

            # 3) PDF 上传：使用独立临时 workspace 验证伪造文件头拦截与路径穿越清洗落盘
            up_studio = StudioApp(workspace=tmp_path)
            try:
                bad_up = up_studio.handle_request(
                    "POST",
                    "/api/upload-pdf",
                    json.dumps({"filename": "evil.pdf", "content_b64": base64.b64encode(b"not-a-pdf").decode()}).encode(),
                )
                assert bad_up.status == 400

                pdf_bytes = (EXAMPLES_DIR / "sample_annual_report.pdf").read_bytes()
                good_up = up_studio.handle_request(
                    "POST",
                    "/api/upload-pdf",
                    json.dumps({"filename": "../../my_sop.pdf", "content_b64": base64.b64encode(pdf_bytes).decode()}).encode(),
                )
                assert good_up.status == 200
                assert (tmp_path / "runs" / "studio_uploads" / "my_sop.pdf").is_file()
            finally:
                up_studio.close()

            # 4) 多管线实时竞技场（离线四管线同台对比）与 /api/v1/ask 生产微服务接口
            r_arena = studio.handle_request(
                "POST",
                "/api/arena",
                json.dumps(
                    {
                        "corpus": "cdocrag-mini",
                        "question": "远航精密 2025 年度真空传输平台(EFEM/VTM)实现营业收入多少，同比变动和毛利率各是多少？",
                        "pipelines": ["baseline", "strong", "smart"],
                        "mode": "offline",
                        "evidence": [{"doc": "fin_report_2025.pdf", "page": 2}],
                    }
                ).encode("utf-8"),
            )
            assert r_arena.status == 200
            arena_json = json.loads(r_arena.body)
            results = {item["pipeline"]: item for item in arena_json["results"]}
            assert "16.80" in results["strong"]["answer"]
            assert "16.80" in results["smart"]["answer"]
            assert results["strong"]["citation_f1"] == 1.0

            r_ask = studio.handle_request(
                "POST",
                "/api/v1/ask",
                json.dumps(
                    {
                        "corpus": "examples",
                        "pipeline": "strong",
                        "mode": "offline",
                        "question": "2024 年公司营业收入和研发费用分别是多少？",
                    }
                ).encode("utf-8"),
            )
            assert r_ask.status == 200
            ask_payload = json.loads(r_ask.body)
            assert "answer" in ask_payload and "sources" in ask_payload and "cost_rmb" in ask_payload
        finally:
            studio.close()

    def test_ephemeral_http_server_roundtrip(self):
        server, studio_app = create_studio_server(host="127.0.0.1", port=0, workspace=REPO_ROOT)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
                assert resp.status == 200
                data = json.loads(resp.read().decode("utf-8"))
                assert data.get("status") == "ok"
        finally:
            server.shutdown()
            server.server_close()
            studio_app.close()

    def test_colleague_workflows_env_mount_custom_eval_csv_and_zero_emoji(self, tmp_path, monkeypatch):
        """验证同事日常真用流程：网页端脱敏配密钥、挂载本地文件夹、粘贴问题批量评测导出 CSV，且界面零装饰 Emoji。"""
        import re as _re

        from ragdoctor.report.html import render_html

        emoji_re = _re.compile(r"[\U00010000-\U0010ffff]")
        ws = tmp_path / "ws"
        ws.mkdir()
        local_docs = tmp_path / "my_contracts"
        local_docs.mkdir()
        (local_docs / "sample_annual_report.pdf").write_bytes(
            (EXAMPLES_DIR / "sample_annual_report.pdf").read_bytes()
        )

        # 避免污染当前进程真实环境变量
        monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
        studio = StudioApp(workspace=ws)
        try:
            # 1) 网页端保存密钥与脱敏读取（绝不回显明文，拦截非法变量名注入）
            r_bad_env = studio.handle_request(
                "POST",
                "/api/config/env",
                json.dumps({"keys": {"PATH": "/evil"}}).encode("utf-8"),
            )
            assert r_bad_env.status == 400

            r_save = studio.handle_request(
                "POST",
                "/api/config/env",
                json.dumps({"keys": {"SILICONFLOW_API_KEY": "sk-abcd1234efgh5678"}}).encode("utf-8"),
            )
            assert r_save.status == 200
            r_get_env = studio.handle_request("GET", "/api/config/env")
            env_text = r_get_env.body.decode("utf-8")
            assert "sk-abcd1234efgh5678" not in env_text  # 明文绝不泄漏
            assert "5678" in env_text

            # 2) 上传后单文件删除
            pdf_bytes = (EXAMPLES_DIR / "sample_annual_report.pdf").read_bytes()
            studio.handle_request(
                "POST",
                "/api/upload-pdf",
                json.dumps({"filename": "temp_del.pdf", "content_b64": base64.b64encode(pdf_bytes).decode()}).encode(),
            )
            assert (ws / "runs" / "studio_uploads" / "temp_del.pdf").is_file()
            r_del = studio.handle_request("DELETE", "/api/upload-pdf?doc=temp_del.pdf")
            assert r_del.status == 200
            assert not (ws / "runs" / "studio_uploads" / "temp_del.pdf").exists()

            # 3) 直接挂载本机已有 PDF 文件夹 + 粘贴自定义问题发起批量评测 + 导出 Excel CSV
            r_mount = studio.handle_request(
                "POST",
                "/api/corpora/mount",
                json.dumps({"path": str(local_docs), "label": "2025合同目录"}).encode("utf-8"),
            )
            assert r_mount.status == 200
            mount_id = json.loads(r_mount.body)["corpus"]["id"]

            r_eval = studio.handle_request(
                "POST",
                "/api/runs/create",
                json.dumps(
                    {
                        "run_name": "team_batch_01",
                        "corpus": mount_id,
                        "pipelines": ["baseline", "strong"],
                        "mode": "offline",
                        "questions_text": (
                            "华星智能 2024 年度营业收入是多少？ | 营业收入 28.76 亿元 | sample_annual_report.pdf#2\n"
                            "2024 年公司研发费用同比增长多少？ | 同比增长 18.3% | sample_annual_report.pdf#3"
                        ),
                    }
                ).encode("utf-8"),
            )
            assert r_eval.status == 200, r_eval.body.decode("utf-8")
            assert (ws / "runs" / "team_batch_01" / "summary.json").is_file()

            r_csv = studio.handle_request("GET", "/api/runs/team_batch_01/export.csv")
            assert r_csv.status == 200
            assert r_csv.body.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM 供中文 Excel 直接打开

            # 4) 验证 Studio 首页与新版体检报告 HTML 均已彻底清除装饰性 Emoji
            spa_html = studio.handle_request("GET", "/").body.decode("utf-8")
            rep_html = render_html(ws / "runs" / "team_batch_01")
            assert emoji_re.search(spa_html) is None
            assert emoji_re.search(rep_html) is None
            assert "ragdoctor_details.csv" in rep_html
        finally:
            studio.close()
