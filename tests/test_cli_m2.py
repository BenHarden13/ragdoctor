"""M2 CLI 命令测试：run / report / genqa 的接线与错误映射。

库层逻辑（runner / terminal / synthesize）各有专门测试；这里专测 CLI 侧的
参数传递、字典取键、异常 → 友好错误 + exit 1 映射。
"""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.helpers import fake_price_table
from ragdoctor.cli import app
from ragdoctor.core.config import ComponentConfig, PipelineConfig
from ragdoctor.core.schema import (
    Chunk,
    DocStat,
    Evidence,
    IndexRecord,
    RetrievalResult,
    RetrievedChunk,
    RunRecord,
    TokenUsage,
)

runner = CliRunner()
EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
QA_PATH = EXAMPLES_DIR / "qa.jsonl"


def _pipeline_config(name: str, generator_model: str = "m") -> PipelineConfig:
    return PipelineConfig(
        name=name,
        parser=ComponentConfig(name="pymupdf"),
        chunker=ComponentConfig(name="fixed_window"),
        embedder=ComponentConfig(
            name="api_embed",
            params={"provider": "p", "base_url": "https://x/v1", "model": "m", "api_key_env": "K"},
        ),
        retriever=ComponentConfig(name="dense"),
        generator=ComponentConfig(
            name="deepseek",
            params={"provider": "p", "base_url": "https://x/v1", "model": generator_model, "api_key_env": "K"},
        ),
    )


class FakePipeline2:
    """满足 run_suite 契约的打桩管线：带 config 与 chunks，ask 接受 qa_type。"""

    def __init__(self, name: str = "baseline") -> None:
        self.config = _pipeline_config(name)
        self.chunks: list[Chunk] = []

    async def index(self, docs_dir):
        return IndexRecord(
            pipeline=self.config.name,
            docs=[
                DocStat(doc_id="sample_annual_report.pdf", pages=6, pages_with_text=6, chunks=4),
                DocStat(doc_id="sample_policy.pdf", pages=5, pages_with_text=5, chunks=3),
                DocStat(doc_id="sample_tech_manual.pdf", pages=5, pages_with_text=5, chunks=4),
            ],
            total_pages=16,
            total_pages_with_text=16,
            total_chunks=11,
            usage={"embed_docs": TokenUsage(model="m", provider="p", prompt_tokens=5255, requests=1)},
            latency_ms={"parse": 1.0, "chunk": 1.0, "embed": 1.0, "build": 1.0, "total": 4.0},
        )

    async def ask(self, question, qid="adhoc", *, qa_type=None):
        chunk = Chunk(
            chunk_id="a.pdf::c0000",
            doc_id="sample_annual_report.pdf",
            text="正文",
            pages=[3],
        )
        return RunRecord(
            qid=qid,
            pipeline=self.config.name,
            question=question,
            answer="同比增长 18.3%",
            retrieval=RetrievalResult(qid=qid, hits=[RetrievedChunk(chunk=chunk, score=0.9, rank=1)]),
            usage={
                "embed_query": TokenUsage(model="m", provider="p", prompt_tokens=12, requests=1),
                "generate": TokenUsage(model="m", provider="p", prompt_tokens=5004, completion_tokens=339, requests=1),
            },
            latency_ms={"embed_query": 30.0, "retrieve": 1.0, "generate": 7801.0, "total": 7832.0},
            meta={"qa_type": qa_type or "unknown", "generator_context_chunk_ids": ["a.pdf::c0000"]},
        )


@pytest.fixture(autouse=True)
def _no_real_env_file(monkeypatch):
    monkeypatch.setattr("ragdoctor.core.env.load_env_file", lambda *a, **kw: {})


@pytest.fixture()
def offline_prices(monkeypatch):
    monkeypatch.setattr("ragdoctor.eval.runner.load_prices", lambda: fake_price_table())


class TestRunCommand:
    def test_run_no_judge_produces_archive(self, tmp_path, monkeypatch, offline_prices):
        monkeypatch.setattr("ragdoctor.pipeline.build_pipeline", lambda config: FakePipeline2())
        out = tmp_path / "exp"
        result = runner.invoke(
            app,
            ["run", "--docs", str(EXAMPLES_DIR), "--qa", str(QA_PATH),
             "--out", str(out), "--no-judge"],
        )
        assert result.exit_code == 0, result.output
        assert "成功 8/8" in result.output
        for name in ("manifest.json", "runs.jsonl", "summary.json", "prices.snapshot.yaml"):
            assert (out / name).is_file(), name
        records = [json.loads(l) for l in (out / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(records) == 8 and records[0]["meta"]["qa_type"] in ("text", "table")
        qa_types = {r["meta"]["qa_type"] for r in records}
        assert {"text", "table", "scan", "formula"} <= qa_types  # 四类桶都进档

    def test_run_judge_same_model_as_generator_rejected(self, tmp_path, monkeypatch, offline_prices):
        """J12 机器校验：judge 与生成模型同名必须在开跑前拦下，而不是靠人记得。"""
        # judge.yaml 默认 Qwen/Qwen3.5-397B-A17B；把打桩管线的生成模型配成同一个
        fake = FakePipeline2()
        fake.config = _pipeline_config("qwen-judge", generator_model="Qwen/Qwen3.5-397B-A17B")
        monkeypatch.setattr("ragdoctor.pipeline.build_pipeline", lambda config: fake)
        result = runner.invoke(
            app,
            ["run", "--docs", str(EXAMPLES_DIR), "--qa", str(QA_PATH),
             "--out", str(tmp_path / "exp")],
        )
        assert result.exit_code == 1
        assert "跨家族" in result.output or "相同" in result.output
        assert not (tmp_path / "exp" / "runs.jsonl").exists()

    def test_run_missing_qa_file_friendly(self, tmp_path, monkeypatch, offline_prices):
        monkeypatch.setattr("ragdoctor.pipeline.build_pipeline", lambda config: FakePipeline2())
        result = runner.invoke(
            app, ["run", "--qa", str(tmp_path / "不存在.jsonl"), "--docs", str(EXAMPLES_DIR)]
        )
        assert result.exit_code == 1
        assert "错误：" in result.output


class TestReportCommand:
    def test_report_on_real_run(self, tmp_path, monkeypatch, offline_prices):
        monkeypatch.setattr("ragdoctor.pipeline.build_pipeline", lambda config: FakePipeline2())
        out = tmp_path / "exp"
        assert runner.invoke(
            app, ["run", "--docs", str(EXAMPLES_DIR), "--qa", str(QA_PATH),
                  "--out", str(out), "--no-judge"]
        ).exit_code == 0
        result = runner.invoke(app, ["report", str(out)])
        assert result.exit_code == 0, result.output
        assert "RAGDoctor 分域体检报告" in result.output
        assert "nDCG@10" in result.output

    def test_report_missing_manifest_field_exits(self, tmp_path, monkeypatch, offline_prices):
        monkeypatch.setattr("ragdoctor.pipeline.build_pipeline", lambda config: FakePipeline2())
        out = tmp_path / "exp"
        runner.invoke(app, ["run", "--docs", str(EXAMPLES_DIR), "--qa", str(QA_PATH),
                            "--out", str(out), "--no-judge"])
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        del manifest["qa_sha256"]
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        result = runner.invoke(app, ["report", str(out)])
        assert result.exit_code == 1
        assert "缺必填项" in result.output

    def test_report_on_missing_dir_friendly(self, tmp_path):
        result = runner.invoke(app, ["report", str(tmp_path / "不存在")])
        assert result.exit_code == 1
        assert "错误：" in result.output


class TestGenqaCommand:
    @pytest.fixture()
    def fake_genqa(self, monkeypatch):
        """打桩 synthesize 与四个角色客户端：CLI 侧只测接线（库层见 test_genqa.py）。"""
        from ragdoctor.core.schema import Query
        from ragdoctor.genqa import GenQAReport

        made = {"calls": 0}

        async def fake_synthesize(docs, *, generator, critic=None, verifier=None, equiv=None,
                                  options=None, existing_qids=(), existing_questions=()):
            made["calls"] += 1
            made["existing_qids"] = list(existing_qids)
            made["existing_questions"] = list(existing_questions)
            query = Query(
                qid=f"annual-report-p{made['calls']:04d}-01",
                question=f"第 {made['calls']} 条合成问题：研发费用是多少？",
                reference_answer="4.56 亿元",
                evidence=[Evidence(doc="sample_annual_report.pdf", page=3)],
                meta={"type": "text", "synthetic": True},
            )
            return [query], GenQAReport(windows_planned=len(docs), kept=1)

        monkeypatch.setattr("ragdoctor.genqa.synthesize", fake_synthesize)
        monkeypatch.setattr(
            "ragdoctor.genqa.build_genqa_clients",
            lambda settings, **kw: ("gen", "critic", "verify", "equiv"),
        )
        return made

    def test_genqa_writes_qa_and_prints_funnel(self, tmp_path, fake_genqa):
        out = tmp_path / "qa.jsonl"
        result = runner.invoke(
            app, ["genqa", "--docs", str(EXAMPLES_DIR), "--out", str(out), "--no-critic"]
        )
        assert result.exit_code == 0, result.output
        assert "新增 1 题" in result.output
        lines = out.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1 and json.loads(lines[0])["qid"].startswith("annual-report-")

    def test_genqa_resume_merges_old_questions(self, tmp_path, fake_genqa):
        out = tmp_path / "qa.jsonl"
        first = runner.invoke(app, ["genqa", "--docs", str(EXAMPLES_DIR), "--out", str(out)])
        second = runner.invoke(app, ["genqa", "--docs", str(EXAMPLES_DIR), "--out", str(out)])
        assert first.exit_code == 0 and second.exit_code == 0, second.output
        lines = out.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2  # 第二轮合并了第一轮的题
        assert fake_genqa["existing_qids"] == ["annual-report-p0001-01"]
        assert "新增 1 题（原有 1 题）" in second.output


class TestAgreeCommand:
    """SPEC §3.4 的一致率工作流：--out 导出屏蔽 judge 的分层样本，--annotations 回填出报告。"""

    @pytest.fixture()
    def judged_run(self, tmp_path, monkeypatch, offline_prices):
        """--no-judge 跑一轮，再手工补一份 judge.jsonl（CORRECT×5 + PARTIAL×1 + INCORRECT×2）。"""
        monkeypatch.setattr("ragdoctor.pipeline.build_pipeline", lambda config: FakePipeline2())
        out = tmp_path / "exp"
        assert runner.invoke(
            app, ["run", "--docs", str(EXAMPLES_DIR), "--qa", str(QA_PATH),
                  "--out", str(out), "--no-judge"]
        ).exit_code == 0
        labels = {
            "q001": "CORRECT", "q002": "CORRECT", "q003": "CORRECT",
            "q004": "PARTIAL", "q005": "CORRECT", "q006": "INCORRECT",
            "q007": "INCORRECT", "q008": "CORRECT",
        }
        lines = []
        for qid, label in labels.items():
            lines.append(json.dumps({
                "qid": qid, "pipeline": "baseline", "label": label,
                "score": {"CORRECT": 2, "PARTIAL": 1, "INCORRECT": 0}[label],
                "reason": "测试用", "missing_points": [], "judge_model": "judge-m",
            }, ensure_ascii=False))
        (out / "judge.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out

    def test_export_hides_judge_output(self, judged_run, tmp_path):
        out = tmp_path / "annotations.jsonl"
        result = runner.invoke(app, ["agree", str(judged_run), "--sample", "6", "--out", str(out)])
        assert result.exit_code == 0, result.output
        rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 6
        for row in rows:
            assert set(row) == {"qid", "pipeline", "question", "reference_answer", "answer", "human_label"}
            assert row["human_label"] == ""
        text = out.read_text(encoding="utf-8")
        assert "reason" not in text and "judge" not in text.lower()  # 屏蔽锚定源
        assert "分层抽样" in result.output or "已导出" in result.output

    def test_report_mode_computes_kappa(self, judged_run, tmp_path):
        annotations = tmp_path / "annotations.jsonl"
        result = runner.invoke(app, ["agree", str(judged_run), "--sample", "8", "--out", str(annotations)])
        assert result.exit_code == 0
        rows = [json.loads(l) for l in annotations.read_text(encoding="utf-8").splitlines()]
        # 人工标注：6 条与 judge 一致，2 条相邻档分歧（PARTIAL↔CORRECT）
        by_qid = {r["qid"]: r for r in rows}
        by_qid["q004"]["human_label"] = "CORRECT"      # judge=PARTIAL，相邻分歧
        by_qid["q006"]["human_label"] = "PARTIAL"      # judge=INCORRECT，相邻分歧
        judge_map = {
            "q001": "CORRECT", "q002": "CORRECT", "q003": "CORRECT", "q004": "PARTIAL",
            "q005": "CORRECT", "q006": "INCORRECT", "q007": "INCORRECT", "q008": "CORRECT",
        }
        for row in rows:
            row["human_label"] = row["human_label"] or judge_map[row["qid"]]
        annotations.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )

        result = runner.invoke(app, ["agree", str(judged_run), "--annotations", str(annotations)])
        assert result.exit_code == 0, result.output
        assert "accuracy = 0.7500" in result.output
        assert "quadratic" in result.output and "linear" in result.output
        assert "bootstrap 95% CI" in result.output
        assert "分层样本" in result.output  # 样本量告警必须出现

    def test_unfilled_labels_are_skipped_not_guessed(self, judged_run, tmp_path):
        annotations = tmp_path / "annotations.jsonl"
        runner.invoke(app, ["agree", str(judged_run), "--sample", "4", "--out", str(annotations)])
        rows = [json.loads(l) for l in annotations.read_text(encoding="utf-8").splitlines()]
        rows[0]["human_label"] = "CORRECT"  # 只标 1 条
        annotations.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )
        result = runner.invoke(app, ["agree", str(judged_run), "--annotations", str(annotations)])
        assert result.exit_code == 1
        assert "有效标注不足" in result.output

    def test_requires_exactly_one_mode(self, judged_run, tmp_path):
        result = runner.invoke(app, ["agree", str(judged_run)])
        assert result.exit_code == 1
        assert "二选一" in result.output

    def test_missing_judge_file_friendly(self, tmp_path, monkeypatch, offline_prices):
        monkeypatch.setattr("ragdoctor.pipeline.build_pipeline", lambda config: FakePipeline2())
        out = tmp_path / "exp"
        runner.invoke(app, ["run", "--docs", str(EXAMPLES_DIR), "--qa", str(QA_PATH),
                            "--out", str(out), "--no-judge"])
        result = runner.invoke(app, ["agree", str(out), "--out", str(tmp_path / "a.jsonl")])
        assert result.exit_code == 1
        assert "judge" in result.output
