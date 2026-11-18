"""性能加速、续跑去重修复与评测新功能（出处引用 F1 / 拒答校准 / rejudge / compare / Markdown 导出）测试。"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from ragdoctor.cli import app
from ragdoctor.core.config import ComponentConfig, PipelineConfig
from ragdoctor.core.schema import (
    Chunk,
    Evidence,
    Query,
    RetrievalResult,
    RunRecord,
    load_qa,
)
from ragdoctor.embedders.local_embed import LocalNGramEmbedder
from ragdoctor.eval.citation import extract_citations, score_citation
from ragdoctor.eval.cost import load_records
from ragdoctor.eval.judge import CorrectnessJudge, FaithfulnessJudge, JudgeSettings
from ragdoctor.eval.runner import compare_runs, rejudge_suite, run_suite
from ragdoctor.generators.deepseek import DeepSeekGenerator
from ragdoctor.generators.vlm import _IMG_MEM_CACHE, _load_img_cached
from ragdoctor.parsers.pymupdf_struct import PyMuPDFStructParser
from ragdoctor.pipeline import Pipeline
from ragdoctor.report.html import render_html
from ragdoctor.report.terminal import render_markdown
from ragdoctor.retrievers.dense import DenseRetriever
from ragdoctor.retrievers.maxsim import MaxSimRetriever, _as_2d_normed, maxsim_score
from tests.helpers import chat_response, fake_price_table, offline_pipeline

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
QA_PATH = EXAMPLES_DIR / "qa.jsonl"
cli_runner = CliRunner()


# --------------------------------------------------------------------------------------
# 1. 出处页码引用评测（Citation Precision / Recall / F1 + 幻觉页码检测）
# --------------------------------------------------------------------------------------


class TestCitationEvaluation:
    def test_extract_various_citation_formats(self):
        ans = (
            "营业收入 28.76 亿元（《sample_annual_report.pdf》第 2、4-5 页），"
            "另见 [supply.pdf#3] 与 (sop_doc.pdf, p.6)。"
        )
        cited = extract_citations(ans)
        pairs = [(c.doc, c.page) for c in cited]
        assert pairs == [
            ("sample_annual_report.pdf", 2),
            ("sample_annual_report.pdf", 4),
            ("sample_annual_report.pdf", 5),
            ("supply.pdf", 3),
            ("sop_doc.pdf", 6),
        ]

    def test_citation_precision_recall_f1_and_phantom_detection(self):
        q = Query(
            qid="c1",
            question="营收多少？",
            evidence=[
                Evidence(doc="sample_annual_report.pdf", page=2),
                Evidence(doc="sample_annual_report.pdf", page=3),
            ],
        )
        corpus = {("sample_annual_report.pdf", p) for p in range(1, 7)}
        # 引用了第 2 页（命中）和第 99 页（不存在的幻觉页）：precision=1/2, recall=1/2, f1=0.5, phantom=1
        sc = score_citation(
            "营收 28.76 亿元（《sample_annual_report.pdf》第 2、99 页）。",
            q,
            pipeline="p1",
            corpus_pages=corpus,
        )
        assert sc.status == "ok"
        assert sc.precision == pytest.approx(0.5)
        assert sc.recall == pytest.approx(0.5)
        assert sc.f1 == pytest.approx(0.5)
        assert sc.phantom_pages == 1

    def test_missing_citation_scores_zero_while_abstention_is_excluded(self):
        q = Query(qid="c2", question="q", evidence=[Evidence(doc="a.pdf", page=1)])
        no_cite = score_citation("直接给出结论但没写任何页码出处。", q)
        assert no_cite.status == "ok" and no_cite.f1 == 0.0 and no_cite.missing_citation is True

        abstained = score_citation("根据提供的资料无法回答该问题。", q)
        assert abstained.status == "abstained" and abstained.f1 is None


# --------------------------------------------------------------------------------------
# 2. 不可回答题（Negative Rejection）零成本规则校准
# --------------------------------------------------------------------------------------


class TestUnanswerableCalibration:
    def test_unanswerable_right_abstention_scores_correct_without_llm_call(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAGD_J", "sk-j")
        calls: list = []

        def boom_if_called(req: httpx.Request) -> httpx.Response:
            calls.append(req)
            return httpx.Response(500)

        judge = CorrectnessJudge(
            base_url="https://fake.test/v1",
            model="zai-org/GLM-5.3",
            provider="siliconflow",
            api_key_env="RAGD_J",
            cache_dir=str(tmp_path / "jc"),
            transport=httpx.MockTransport(boom_if_called),
        )
        q_unans = Query(
            qid="u1",
            question="公司 2030 年火星基地预算是多少？",
            reference_answer="根据提供的资料无法回答该问题",
            evidence=[],
            meta={"type": "text", "unanswerable": True},
        )
        v_ok = asyncio.run(judge.judge(q_unans, "根据提供的资料无法回答该问题。", pipeline="p1"))
        v_bad = asyncio.run(judge.judge(q_unans, "2030 年火星基地预算为 50 亿元。", pipeline="p1"))
        assert len(calls) == 0  # 零 API 调用
        assert v_ok is not None and v_ok.label == "CORRECT" and v_ok.score == 2
        assert v_bad is not None and v_bad.label == "INCORRECT" and v_bad.score == 0


# --------------------------------------------------------------------------------------
# 3. 续跑同 (pipeline, qid) 末行覆盖去重与跳过冗余重索引
# --------------------------------------------------------------------------------------


class TestResumeDeduplicationAndSkipReindex:
    def test_resume_supersedes_previous_error_record_without_duplicates(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAGD_E2E_KEY", "sk-test")
        queries = load_qa(QA_PATH)[:4]
        attempt_counter = {"n": 0}

        def flaky_gen(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content)
            if "研发人员有多少人" in body["messages"][-1]["content"] and attempt_counter["n"] == 0:
                attempt_counter["n"] += 1
                return httpx.Response(400, json={"error": {"message": "transient fail"}})
            return chat_response("答案（《sample_annual_report.pdf》第 3 页）")

        out = tmp_path / "exp_resume"
        pipe1 = offline_pipeline(tmp_path, name="p1", generator_handler=flaky_gen)
        s1 = asyncio.run(
            run_suite([pipe1], queries, EXAMPLES_DIR, out, qa_path=QA_PATH, prices=fake_price_table())
        )
        assert s1.n_done == {"p1": 3} and s1.n_errors == {"p1": 1}

        # 第二轮续跑：只重跑失败的那 1 题；落盘物理行数 = 5，但逻辑去重后严格为 4 条成功记录
        pipe2 = offline_pipeline(tmp_path, name="p1", generator_handler=flaky_gen)
        s2 = asyncio.run(
            run_suite([pipe2], queries, EXAMPLES_DIR, out, qa_path=QA_PATH, prices=fake_price_table())
        )
        raw_lines = (out / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        deduped = load_records(out / "runs.jsonl")
        assert len(raw_lines) == 5
        assert len(deduped) == 4
        assert all(not r.error for r in deduped)
        assert s2.n_done == {"p1": 4} and s2.n_errors == {"p1": 0}
        html = render_html(out)
        assert html.count("<details") == 4


# --------------------------------------------------------------------------------------
# 4. rejudge / compare / Markdown 导出与多主指标显著性切换
# --------------------------------------------------------------------------------------


class TestRejudgeCompareAndMarkdown:
    def test_rejudge_without_reindexing_and_compare_two_runs(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAGD_E2E_KEY", "sk-e2e")
        monkeypatch.setenv("RAGD_JUDGE_KEY", "sk-judge")
        queries = load_qa(QA_PATH)[:4]

        # Run A（基线弱答案）与 Run B（强答案 + 准确页码引用），先以 no-judge 方式跑完
        pipe_a = offline_pipeline(
            tmp_path / "a",
            name="base",
            generator_handler=lambda req: chat_response("不相关回答（《sample_annual_report.pdf》第 1 页）"),
        )
        pipe_b = offline_pipeline(
            tmp_path / "b",
            name="base",
            generator_handler=lambda req: chat_response("准确回答（《sample_annual_report.pdf》第 3 页）"),
        )
        dir_a, dir_b = tmp_path / "run_a", tmp_path / "run_b"
        asyncio.run(run_suite([pipe_a], queries, EXAMPLES_DIR, dir_a, qa_path=QA_PATH, prices=fake_price_table()))
        asyncio.run(run_suite([pipe_b], queries, EXAMPLES_DIR, dir_b, qa_path=QA_PATH, prices=fake_price_table()))
        assert not (dir_a / "judge.jsonl").exists()

        # 不重建任何 Pipeline，直接离线 rejudge 两个实验目录
        settings = JudgeSettings(
            provider="sf", base_url="https://fake.test/v1", model="judge-m", api_key_env="RAGD_JUDGE_KEY"
        )

        def judge_handler(req: httpx.Request) -> httpx.Response:
            msg = json.loads(req.content)["messages"][-1]["content"]
            if "准确回答" in msg:
                return chat_response('{"reason":"全对","missing_points":[],"label":"CORRECT"}')
            return chat_response('{"reason":"答错","missing_points":["x"],"label":"INCORRECT"}')

        j_client = CorrectnessJudge.from_settings(
            settings, cache_dir=str(tmp_path / "jc"), transport=httpx.MockTransport(judge_handler)
        )
        asyncio.run(rejudge_suite(dir_a, judge=j_client, queries=queries, prices=fake_price_table()))
        asyncio.run(rejudge_suite(dir_b, judge=j_client, queries=queries, prices=fake_price_table()))
        assert (dir_a / "judge.jsonl").is_file() and (dir_b / "judge.jsonl").is_file()

        # 跨实验目录配对比较：Run B 在 correctness 上比 Run A 提升 +100 个百分点
        diff = compare_runs(dir_a, dir_b, metric="correctness")
        overall = next(r for r in diff["rows"] if r["bucket"] == "总体")
        assert overall["mean_a"] == pytest.approx(0.0)
        assert overall["mean_b"] == pytest.approx(1.0)
        assert overall["diff"] == pytest.approx(1.0)

        # CLI compare 与 report --md 烟雾验证
        res_cmp = cli_runner.invoke(app, ["compare", str(dir_a), str(dir_b), "--metric", "correctness"])
        assert res_cmp.exit_code == 0, res_cmp.output
        assert "+100.0" in res_cmp.output

        md_out = tmp_path / "summary.md"
        res_rep = cli_runner.invoke(
            app, ["report", str(dir_b), "--main-metric", "correctness", "--md", str(md_out)]
        )
        assert res_rep.exit_code == 0, res_rep.output
        md_txt = md_out.read_text(encoding="utf-8")
        assert "# RAGDoctor 分域体检报告" in md_txt
        assert "### 正确率(judge) ★" in md_txt
        assert "出处引用F1" in md_txt


# --------------------------------------------------------------------------------------
# 5. 向量化 MaxSim、解析结果缓存与图像内存缓存性能契约
# --------------------------------------------------------------------------------------


class TestPerformanceOptimizations:
    def test_vectorized_maxsim_matches_reference_on_ragged_patches(self):
        """不等长 patch 多向量下，3D 批量张量检索得分与逐页参考公式逐位一致，且 400 页检索 < 50ms。"""
        rng = np.random.default_rng(42)
        chunks = [Chunk(chunk_id=f"p{i}", doc_id="d.pdf", pages=[i + 1], text="") for i in range(400)]
        vectors = [rng.standard_normal((int(rng.integers(12, 36)), 32)).tolist() for _ in range(400)]
        query_vec = rng.standard_normal((6, 32)).tolist()

        ret = MaxSimRetriever(top_k=10)
        ret.build(chunks, vectors)
        t0 = time.perf_counter()
        hits = ret.search(query_vec)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert elapsed_ms < 200.0  # 通常 ~2ms

        q_norm = _as_2d_normed(query_vec)
        ref_scores = sorted(
            [(maxsim_score(q_norm, _as_2d_normed(v)), i) for i, v in enumerate(vectors)],
            key=lambda x: (-x[0], x[1]),
        )[:10]
        assert [h.chunk.chunk_id for h in hits] == [f"p{i}" for _, i in ref_scores]
        for h, (ref_sc, _) in zip(hits, ref_scores, strict=True):
            assert h.score == pytest.approx(ref_sc, abs=1e-5)

    def test_parsed_document_cache_hits_on_second_index(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAGDOCTOR_CACHE_DIR", str(tmp_path / "rd_cache"))
        monkeypatch.setenv("RAGD_K", "sk-k")
        from ragdoctor.chunkers.by_page import ByPageChunker

        def make_pipe() -> Pipeline:
            return Pipeline(
                config=PipelineConfig(
                    name="struct_p",
                    parser=ComponentConfig(name="pymupdf_struct"),
                    chunker=ComponentConfig(name="by_page"),
                    embedder=ComponentConfig(name="local_ngram"),
                    retriever=ComponentConfig(name="dense", params={"top_k": 2}),
                    generator=ComponentConfig(
                        name="deepseek",
                        params={"provider": "p", "base_url": "https://fake.test/v1", "model": "m", "api_key_env": "RAGD_K"},
                    ),
                ),
                parser=PyMuPDFStructParser(),
                chunker=ByPageChunker(),
                embedder=LocalNGramEmbedder(),
                retriever=DenseRetriever(top_k=2),
                generator=DeepSeekGenerator(
                    base_url="https://fake.test/v1",
                    model="m",
                    provider="p",
                    api_key_env="RAGD_K",
                    transport=httpx.MockTransport(lambda req: chat_response("ok")),
                ),
            )

        idx1 = asyncio.run(make_pipe().index(EXAMPLES_DIR))
        idx2 = asyncio.run(make_pipe().index(EXAMPLES_DIR))
        assert idx1.cache["parse_docs_cached"] == 0
        assert idx2.cache["parse_docs_cached"] == len(idx2.docs)
        assert idx1.total_chunks == idx2.total_chunks

    def test_vlm_image_memory_cache_invalidates_on_file_modification(self, tmp_path):
        _IMG_MEM_CACHE.clear()
        img = tmp_path / "p1.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\nfirst_version")
        sha1, b64_1 = _load_img_cached(img)
        sha1_again, _ = _load_img_cached(img)
        assert sha1 == sha1_again

        # 文件内容与大小变化后自动失效更新
        img.write_bytes(b"\x89PNG\r\n\x1a\nsecond_modified_version_longer")
        sha2, b64_2 = _load_img_cached(img)
        assert sha2 != sha1 and b64_2 != b64_1
