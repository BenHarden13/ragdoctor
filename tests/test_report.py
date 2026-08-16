"""终端报告测试（docs/M2-genqa-and-report-design.md §5.3/§5.4 的验收）。

渲染函数必须返回 rich 对象而不直接 print：用 Console(width=104, file=StringIO(),
legacy_windows=False) 捕获输出做断言——重定向到文件时 rich 宽度回退就是 80，
宽表在 80 列下的物理可读性是被测属性之一。
"""

import asyncio
import io
import json
from pathlib import Path

import pytest
from rich.console import Console

from tests.helpers import fake_price_table, offline_pipeline
from tests.test_runner import QA_PATH, _generator_handler, _judges, _role_handler
from ragdoctor.core.schema import load_qa
from ragdoctor.eval.runner import run_suite
from ragdoctor.report.terminal import (
    missing_manifest_fields,
    render_metric_table,
    render_report,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    monkeypatch.setenv("RAGD_E2E_KEY", "sk-test-e2e")
    monkeypatch.setenv("RAGD_JUDGE_KEY", "sk-test-judge")


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """两条件相同的管线跑一轮：比较列、差值符号、结论句才有内容可断言。"""
    import os

    os.environ.setdefault("RAGD_E2E_KEY", "sk-test-e2e")
    os.environ.setdefault("RAGD_JUDGE_KEY", "sk-test-judge")
    tmp = tmp_path_factory.mktemp("run")
    role = _role_handler()
    judge, _ = _judges(tmp, role.handler)
    pipes = [
        offline_pipeline(tmp, name="t1", generator_handler=_generator_handler()),
        offline_pipeline(tmp, name="t2", generator_handler=_generator_handler()),
    ]
    asyncio.run(
        run_suite(
            pipelines=pipes, queries=load_qa(QA_PATH), docs_dir=EXAMPLES_DIR,
            out_dir=tmp / "exp", qa_path=QA_PATH, prices=fake_price_table(),
            judge=judge, faithfulness=None,
        )
    )
    return tmp / "exp"


def _capture(run_directory: Path) -> str:
    buffer = io.StringIO()
    console = Console(width=104, file=buffer, legacy_windows=False, force_terminal=False)
    render_report(run_directory, console=console)
    return buffer.getvalue()


class TestManifestValidation:
    def test_complete_manifest_has_no_missing_fields(self, run_dir):
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        assert missing_manifest_fields(manifest) == []

    def test_missing_field_is_reported(self, run_dir):
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        del manifest["qa_sha256"]
        del manifest["spec_versions"]["metric"]
        assert missing_manifest_fields(manifest) == ["qa_sha256", "spec_versions.metric"]

    def test_report_refuses_without_manifest(self, run_dir, tmp_path):
        import shutil

        broken = tmp_path / "broken"
        shutil.copytree(run_dir, broken)
        (broken / "manifest.json").unlink()
        with pytest.raises(FileNotFoundError, match="manifest"):
            render_report(broken)

    def test_report_refuses_when_required_field_missing(self, run_dir, tmp_path):
        import shutil

        broken = tmp_path / "broken"
        shutil.copytree(run_dir, broken)
        manifest = json.loads((broken / "manifest.json").read_text(encoding="utf-8"))
        del manifest["judge"]  # 假设性破坏：任意必填项缺失都该拦下
        manifest.pop("ks")
        (broken / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="缺必填项"):
            render_report(broken)


class TestRendering:
    def test_full_output_contains_tables_conclusion_caption(self, run_dir):
        out = _capture(run_dir)
        assert "RAGDoctor 分域体检报告" in out
        assert "nDCG@10" in out and "Page-Recall@5" in out
        assert "正确率" in out and "元/题" in out
        # 桶做列：四域标签 + 总体列必须同屏（扫描/公式列来自新增样例 PDF）
        assert "纯文本" in out and "扫描件" in out and "公式" in out and "总体" in out
        assert "【结论】" in out
        # 溯源行：judge 模型 + 价格表日期 + 口径版本
        assert "judge=judge-m" in out
        assert "价格表 2026-01-01" in out
        assert "口径 metric-v1/cost-v1" in out
        # 两条件相同的管线：n=6 < 10，结论必须如实说样本不足而不是硬比
        assert "样本仅 6 题" in out or "不足以得出结论" in out
        # 差值符号图例
        assert "▲" in out

    def test_no_judge_marks_missing_correctness_gracefully(self, tmp_path):
        """没开 judge 的 run 不印正确率表（一排 — 是误导），caption 如实写未启用。"""
        tmp = tmp_path
        pipe = offline_pipeline(tmp, name="solo", generator_handler=_generator_handler())
        asyncio.run(
            run_suite(
                pipelines=[pipe], queries=load_qa(QA_PATH), docs_dir=EXAMPLES_DIR,
                out_dir=tmp / "exp", qa_path=QA_PATH, prices=fake_price_table(),
            )
        )
        out = _capture(tmp / "exp")
        assert "正确率(judge)" not in out
        assert "judge=未启用" in out
        assert "nDCG@10" in out  # 检索指标仍然有

    def test_metric_table_is_a_pure_function(self, run_dir):
        """render_metric_table 返回 Table 不打印：单测可以直接构造快照。"""
        from rich.table import Table

        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        pipelines, buckets, matrix = _matrix(summary)
        table = render_metric_table(
            summary, pipelines, buckets, matrix, "retrieval:ndcg@10", "nDCG@10 ★"
        )
        assert isinstance(table, Table)
        assert table.row_count == len(pipelines)


def _matrix(summary):
    """tests 侧复用 runner 的矩阵提取（不导出私有函数，这里重写一个薄版本）。"""
    pipelines, buckets, matrix = [], [], {}
    for report in summary.get("buckets", []):
        name, bucket = report["pipeline"], report["bucket"]
        if name not in pipelines:
            pipelines.append(name)
        if bucket not in buckets:
            buckets.append(bucket)
        matrix[(name, bucket)] = report
    if "总体" in buckets:
        buckets.remove("总体")
        buckets.append("总体")
    return pipelines, buckets, matrix


class TestHtmlReport:
    def test_html_single_file_with_drilldown(self, run_dir):
        """单文件硬约束：无外部 http(s) 引用；下钻表覆盖全部记录；关键区块齐全。"""
        from ragdoctor.report.html import render_html

        html = render_html(run_dir)
        assert html.startswith("<!DOCTYPE html>")
        assert "RAGDoctor 分域体检报告" in html
        assert "nDCG@10 ★" in html and "Page-Recall@5" in html
        assert "逐题下钻" in html and "Recall@k" in html
        assert "judge=undef" not in html and "judge-m" in html
        # 12 条记录（2 管线 × 6 题）全部在下钻表里
        assert html.count("<details") == 16
        # 无外部资源：双击打开不能依赖网络
        assert 'src="http' not in html and "href=\"http" not in html
        # SVG 折线存在
        assert "<polyline" in html

    def test_html_renders_for_no_judge_run(self, tmp_path):
        import asyncio

        pipe = offline_pipeline(tmp_path, name="solo", generator_handler=_generator_handler())
        asyncio.run(
            run_suite(
                pipelines=[pipe], queries=load_qa(QA_PATH), docs_dir=EXAMPLES_DIR,
                out_dir=tmp_path / "exp", qa_path=QA_PATH, prices=fake_price_table(),
            )
        )
        from ragdoctor.report.html import render_html

        html = render_html(tmp_path / "exp")
        assert "judge" in html  # 溯源区如实显示，但下钻判定列是 —
        assert html.count("<details") == 8
