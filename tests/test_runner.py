"""run_suite 编排测试（docs/M2-genqa-and-report-design.md §3.2 的验收）。

全部离线：examples 的 3 个真实 PDF + 假 embedding/生成/judge 网络。覆盖：
端到端落盘契约、样本级失败隔离、续跑语义（含哈希不一致拒续跑）、gold 硬校验、
manifest 不泄密（不含任何环境变量的值）。
"""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from tests.helpers import RoleChatHandler, chat_response, fake_price_table, offline_pipeline
from ragdoctor.core.schema import load_qa
from ragdoctor.eval.judge import (
    CORRECTNESS_SYSTEM,
    DECOMPOSE_SYSTEM,
    VERIFY_SYSTEM,
    CorrectnessJudge,
    FaithfulnessJudge,
    JudgeSettings,
)
from ragdoctor.eval.runner import completed_qids, run_suite

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
QA_PATH = EXAMPLES_DIR / "qa.jsonl"

CORRECT_JSON = '{"reason": "数值一致。", "missing_points": [], "label": "CORRECT"}'
DECOMPOSE_JSON = json.dumps(
    {"statements": ["2024 年公司研发费用同比增长 18.3%"]}, ensure_ascii=False
)
VERIFY_JSON = json.dumps(
    {
        "verdicts": [
            {"statement": "2024 年公司研发费用同比增长 18.3%", "reason": "有据", "verdict": "supported"}
        ]
    },
    ensure_ascii=False,
)


def _judge_settings() -> JudgeSettings:
    return JudgeSettings(
        provider="sf",
        base_url="https://fake.test/v1",
        model="judge-m",
        api_key_env="RAGD_JUDGE_KEY",
    )


def _judges(tmp_path, handler):
    settings = _judge_settings()
    transport = httpx.MockTransport(handler)
    return (
        CorrectnessJudge.from_settings(settings, cache_dir=str(tmp_path / "cache"), transport=transport),
        FaithfulnessJudge.from_settings(settings, cache_dir=str(tmp_path / "cache"), transport=transport),
    )


def _role_handler(generator_content="假答案（《x.pdf》第 1 页）") -> RoleChatHandler:
    """生成 + judge 三种角色共用一个假网络，按 system prompt 分发。"""
    return RoleChatHandler(
        {
            "你是严格的中文问答评分员": CORRECT_JSON,
            "断言抽取器": DECOMPOSE_JSON,
            "蕴含判定器": VERIFY_JSON,
            "你是一名严谨的资料问答助手": generator_content,
        }
    )


def _generator_handler(_role: RoleChatHandler | None = None):
    """管线生成器的假 handler（offline_pipeline 内部会再包 MockTransport）。"""
    return lambda req: chat_response("假答案（《x.pdf》第 1 页）")


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    monkeypatch.setenv("RAGD_E2E_KEY", "sk-test-e2e")
    monkeypatch.setenv("RAGD_JUDGE_KEY", "sk-test-judge")


def _run(pipeline, tmp_path, out_name="exp1", **kwargs):
    defaults = dict(
        pipelines=[pipeline],
        queries=load_qa(QA_PATH),
        docs_dir=EXAMPLES_DIR,
        out_dir=tmp_path / out_name,
        qa_path=QA_PATH,
        prices=fake_price_table(),
    )
    defaults.update(kwargs)
    return asyncio.run(run_suite(**defaults))


class TestEndToEnd:
    def test_full_round_writes_archive(self, tmp_path):
        """一轮完整评测必须落齐全部档案文件（M2-eval-design §13 的清单）。"""
        role = _role_handler()
        judge, faith = _judges(tmp_path, role.handler)
        pipe = offline_pipeline(tmp_path, generator_handler=_generator_handler())
        summary = _run(pipe, tmp_path, judge=judge, faithfulness=faith)

        out = tmp_path / "exp1"
        for name in (
            "manifest.json", "index.json", "runs.jsonl", "retrieval_scores.jsonl",
            "judge.jsonl", "faithfulness.jsonl", "summary.json",
            "prices.snapshot.yaml", "configs/t.yaml",
        ):
            assert (out / name).is_file(), f"缺少 {name}"

        records = [json.loads(l) for l in (out / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(records) == 8 and all(r["error"] is None for r in records)
        assert summary.n_done == {"t": 8} and summary.n_errors == {"t": 0}
        assert summary.judged and summary.faithfulness

        verdicts = [json.loads(l) for l in (out / "judge.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(verdicts) == 8 and all(v["label"] == "CORRECT" for v in verdicts)
        faith_results = [json.loads(l) for l in (out / "faithfulness.jsonl").read_text(encoding="utf-8").splitlines()]
        assert all(r["status"] == "ok" and r["score"] == 1.0 for r in faith_results)

        summary_json = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        buckets = {(b["pipeline"], b["bucket"]) for b in summary_json["buckets"]}
        # 四类桶 + 总体都有数据（扫描/公式样例 PDF 的意义所在）
        assert {"总体", "text", "table", "scan", "formula"} <= {b for _, b in buckets}
        # 扫描题：evidence 页不在任何 chunk 里 → 检索分全 0 但保留在 n_scored（Z11）
        scan_bucket = next(b for b in summary_json["buckets"] if b["bucket"] == "scan")
        assert scan_bucket["n_scored"] == 1
        assert scan_bucket["retrieval"]["ndcg@10"]["mean"] == 0.0
        assert scan_bucket["failure"]["parse_loss"] is not None  # 归因到解析层
        # 失败三分解恒等式在聚合层仍然成立：1 − 正确率 == parse_loss + rank_loss + prl
        for b in summary_json["buckets"]:
            failure = b["failure"]
            if None not in (failure["answer_acc"], failure["parse_loss"], failure["rank_loss"], failure["prl"]):
                assert (
                    abs((1 - failure["answer_acc"])
                        - (failure["parse_loss"] + failure["rank_loss"] + failure["prl"])) < 1e-9
                )

    def test_manifest_records_versions_and_no_secrets(self, tmp_path):
        """manifest 是 eval card：必填项齐全；绝不含任何环境变量的值（含 sk- 前缀）。"""
        import os

        role = _role_handler()
        judge, _ = _judges(tmp_path, role.handler)
        pipe = offline_pipeline(tmp_path, generator_handler=_generator_handler())
        _run(pipe, tmp_path, judge=judge, faithfulness=None)

        text = (tmp_path / "exp1" / "manifest.json").read_text(encoding="utf-8")
        for key in (
            "ragdoctor_version", "git_commit", "git_dirty", "created_at",
            "spec_versions", "generator_prompt_version", "judge", "pipelines",
            "ks", "main_metric", "qa_sha256", "qa_count", "seeds", "docs",
        ):
            assert key in text, f"manifest 缺 {key}"
        for name, value in os.environ.items():
            if name.startswith(("RAGD_", "SILICONFLOW", "DEEPSEEK")) and value:
                assert value not in text, f"manifest 泄漏了 {name} 的值"
        assert "sk-" not in text

    def test_judge_model_same_as_generator_is_caught_by_cli_not_runner(self, tmp_path):
        """runner 不做 J12 校验（它不知道被测口径），但 manifest 必须记 judge 信息供审计。"""
        role = _role_handler()
        judge, _ = _judges(tmp_path, role.handler)
        pipe = offline_pipeline(tmp_path, generator_handler=_generator_handler())
        _run(pipe, tmp_path, judge=judge, faithfulness=None)
        manifest = json.loads((tmp_path / "exp1" / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["judge"]["model"] == "judge-m"


class TestFailureIsolation:
    def test_single_query_failure_is_isolated(self, tmp_path):
        """一题 400 只落一行 error 记录，其余 5 题照常完成——烧掉全部已花的钱不可接受。"""

        def gen_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if "研发人员有多少人" in body["messages"][-1]["content"]:
                return httpx.Response(400, json={"error": {"message": "boom"}})
            return httpx.Response(200, json={
                "choices": [{"message": {"role": "assistant", "content": "假答案"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            })

        role = _role_handler()
        judge, _ = _judges(tmp_path, role.handler)
        pipe = offline_pipeline(tmp_path, generator_handler=gen_handler)
        summary = _run(pipe, tmp_path, judge=judge, faithfulness=None)

        assert summary.n_done == {"t": 7} and summary.n_errors == {"t": 1}
        records = [json.loads(l) for l in (tmp_path / "exp1" / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        failed = [r for r in records if r["error"]]
        assert len(failed) == 1 and failed[0]["qid"] == "q003" and "ApiError" in failed[0]["error"]
        # 失败题不产生检索分，也不进 judge
        scores = (tmp_path / "exp1" / "retrieval_scores.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(scores) == 7


class TestResume:
    def test_resume_skips_completed_and_appends_rest(self, tmp_path):
        role = _role_handler()
        judge, _ = _judges(tmp_path, role.handler)
        pipe = offline_pipeline(tmp_path, generator_handler=_generator_handler())
        queries = load_qa(QA_PATH)

        # 模拟中断：第一轮只跑前 3 题
        asyncio.run(
            run_suite(
                pipelines=[pipe], queries=queries[:3], docs_dir=EXAMPLES_DIR,
                out_dir=tmp_path / "exp", qa_path=QA_PATH, prices=fake_price_table(),
                judge=judge, faithfulness=None,
            )
        )
        first = (tmp_path / "exp" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(first) == 3
        assert completed_qids(tmp_path / "exp", "t") == {"q001", "q002", "q003"}

        # 第二轮全量 + resume：只补后 3 题，旧记录不动
        summary = asyncio.run(
            run_suite(
                pipelines=[pipe], queries=queries, docs_dir=EXAMPLES_DIR,
                out_dir=tmp_path / "exp", qa_path=QA_PATH, prices=fake_price_table(),
                judge=judge, faithfulness=None,
            )
        )
        lines = (tmp_path / "exp" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 8
        assert summary.n_done == {"t": 8}

    def test_resume_refuses_when_qa_changed(self, tmp_path):
        role = _role_handler()
        pipe = offline_pipeline(tmp_path, generator_handler=_generator_handler())
        _run(pipe, tmp_path)

        changed = tmp_path / "qa_changed.jsonl"
        changed.write_text(
            json.dumps({"qid": "q001", "question": "改过的问题", "reference_answer": "x",
                        "evidence": [{"doc": "sample_annual_report.pdf", "page": 3}]},
                       ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        queries = load_qa(changed)
        with pytest.raises(ValueError, match="qa.jsonl 与上次运行不一致"):
            asyncio.run(
                run_suite(
                    pipelines=[offline_pipeline(tmp_path, name="t")], queries=queries,
                    docs_dir=EXAMPLES_DIR, out_dir=tmp_path / "exp1",
                    qa_path=changed, prices=fake_price_table(),
                )
            )

    def test_force_discards_old_results(self, tmp_path):
        role = _role_handler()
        pipe = offline_pipeline(tmp_path, generator_handler=_generator_handler())
        _run(pipe, tmp_path)
        # --force 语义重跑：旧目录整体作废，runs.jsonl 只剩新一轮的记录
        _run(pipe, tmp_path, force=True)
        lines = (tmp_path / "exp1" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 8


class TestGoldValidation:
    def test_gold_page_not_in_corpus_aborts_before_index(self, tmp_path):
        """gold 指向不存在的页必须在建索引前炸掉：否则白付一轮 embedding 的钱。"""
        from ragdoctor.core.schema import Evidence

        queries = load_qa(QA_PATH)
        bad = queries[0].model_copy(
            update={"evidence": [Evidence(doc=queries[0].evidence[0].doc, page=999)]}
        )
        queries[0] = bad
        with pytest.raises(ValueError, match="不存在的页"):
            asyncio.run(
                run_suite(
                    pipelines=[offline_pipeline(tmp_path)], queries=queries,
                    docs_dir=EXAMPLES_DIR, out_dir=tmp_path / "exp1",
                    qa_path=QA_PATH, prices=fake_price_table(),
                )
            )
        assert not (tmp_path / "exp1" / "runs.jsonl").exists()
