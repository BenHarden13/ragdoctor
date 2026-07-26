"""CLI 入口测试：可导入性、version、以及 ask 命令的输出接线与错误映射。

ask 的库层逻辑在 test_pipeline.py 覆盖；这里专测 CLI 侧的字典取键、
出处打印与「异常 → 友好错误 + exit 1」映射——这些接线一旦打错字，
库层测试全绿也拦不住用户崩在 KeyError 上。
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragdoctor import __version__
from ragdoctor.cli import app
from ragdoctor.core.api import ApiError
from ragdoctor.core.schema import (
    Chunk,
    DocStat,
    IndexRecord,
    RetrievalResult,
    RetrievedChunk,
    RunRecord,
    TokenUsage,
)

runner = CliRunner()
EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def test_version_command():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_no_args_shows_help():
    """no_args_is_help：裸调用列出可用命令而非报错退出。"""
    result = runner.invoke(app, [])
    assert "Usage" in result.output
    assert "version" in result.output
    assert "ask" in result.output


class FakePipeline:
    """打桩管线：不碰网络，返回一条结构完整的 RunRecord。"""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    async def index(self, docs_dir):
        if self.error is not None:
            raise self.error
        return IndexRecord(
            pipeline="baseline",
            docs=[
                DocStat(doc_id=f"d{i}.pdf", pages=5, pages_with_text=5, chunks=4)
                for i in range(3)
            ],
            total_pages=15,
            total_chunks=11,
            usage={"embed_docs": TokenUsage(model="m", prompt_tokens=5255, requests=1)},
            latency_ms={"parse": 300.0, "chunk": 27.0, "embed": 900.0, "build": 100.0, "total": 1327.0},
        )

    async def ask(self, question, qid="adhoc"):
        chunk = Chunk(
            chunk_id="a.pdf::c0000", doc_id="sample_annual_report.pdf", text="正文", pages=[3, 4]
        )
        return RunRecord(
            qid=qid,
            pipeline="baseline",
            question=question,
            answer="同比增长 18.3%",
            retrieval=RetrievalResult(
                qid=qid, hits=[RetrievedChunk(chunk=chunk, score=0.9, rank=1)]
            ),
            usage={
                "embed_query": TokenUsage(model="m", prompt_tokens=12),
                "generate": TokenUsage(model="g", prompt_tokens=5004, completion_tokens=339),
            },
            latency_ms={"embed_query": 30.0, "retrieve": 1.0, "generate": 7801.0},
            created_at="2026-07-26T00:00:00+00:00",
        )


@pytest.fixture(autouse=True)
def _no_real_env_file(monkeypatch):
    """屏蔽真实 .env：否则 invoke 一次就把仓库根的真实 API key 注入
    整个 pytest 会话的 os.environ，后续测试的「未配置 key」断言会被污染。"""
    monkeypatch.setattr("ragdoctor.core.env.load_env_file", lambda *args, **kwargs: {})


@pytest.fixture()
def fake_build(monkeypatch):
    """把 build_pipeline 换成打桩，可选注入 index 阶段的异常。"""

    def install(error: Exception | None = None):
        monkeypatch.setattr("ragdoctor.pipeline.build_pipeline", lambda config: FakePipeline(error))

    return install


class TestAskOutput:
    def test_prints_answer_sources_usage_latency(self, fake_build):
        fake_build()
        result = runner.invoke(app, ["ask", "研发费用增长多少？", "--docs", str(EXAMPLES_DIR)])
        assert result.exit_code == 0, result.output
        assert "已索引 3 份文档 / 15 页 → 11 个块" in result.output
        assert "5255 token" in result.output
        assert "同比增长 18.3%" in result.output
        # 页对齐出处：一个跨页 chunk 展开成两页
        assert "《sample_annual_report.pdf》第 3 页" in result.output
        assert "《sample_annual_report.pdf》第 4 页" in result.output
        assert "5004+339 token" in result.output
        assert "7801ms" in result.output


class TestAskErrors:
    @pytest.mark.parametrize(
        "error",
        [
            ApiError("余额不足"),
            FileNotFoundError("目录下没有 PDF 文件"),
            ValueError("未解析出任何文本块"),
            RuntimeError("下载 tokenizer.json 失败（可设 HF_ENDPOINT 换镜像）"),
            NotImplementedError("reranker 尚未接入（M3）"),
        ],
    )
    def test_errors_become_friendly_message_and_exit_1(self, fake_build, error):
        """每类已知错误都必须变成一行提示 + exit 1，而不是裸 traceback。"""
        fake_build(error)
        result = runner.invoke(app, ["ask", "问题", "--docs", str(EXAMPLES_DIR)])
        assert result.exit_code == 1
        assert result.exception is None or isinstance(result.exception, SystemExit)
        assert "错误：" in result.output

    def test_malformed_user_yaml_is_friendly(self, tmp_path):
        """用户自定义管线 YAML 语法错误：YAMLError 不是 ValueError 子类，
        必须显式捕获，否则裸 traceback。"""
        bad = tmp_path / "bad.yaml"
        bad.write_text("name: [未闭合\n", encoding="utf-8")
        result = runner.invoke(
            app, ["ask", "问题", "--docs", str(EXAMPLES_DIR), "--pipeline", str(bad)]
        )
        assert result.exit_code == 1
        assert "错误：" in result.output

    def test_blank_question_rejected_before_indexing(self, fake_build):
        """空问题必须在索引前拦下——否则先付一轮 embedding 的钱再报错。"""
        fake_build()
        result = runner.invoke(app, ["ask", "   ", "--docs", str(EXAMPLES_DIR)])
        assert result.exit_code == 1
        assert "问题为空" in result.output
        assert "已索引" not in result.output  # 没有走到索引阶段
