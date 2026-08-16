"""eval/judge + eval/prompts + eval/agreement 测试（全离线，MockTransport）。

这里的每组测试都对应一条「不这么做指标就失真」的约束，而不是为了覆盖率：
标签映射、UNPARSABLE 不计分、断言错位必须硬失败、faithfulness 的 None 绝不当 0、
上下文与生成器字节一致、缓存命中零请求、单条失败不毁整轮。
"""

import asyncio
import json
import math

import httpx
import pytest

from ragdoctor.core.config import load_pipeline
from ragdoctor.core.context import render_context_blocks
from ragdoctor.core.schema import (
    Chunk,
    Query,
    RetrievalResult,
    RetrievedChunk,
    RunRecord,
    TokenUsage,
)
from ragdoctor.eval.agreement import (
    accuracy,
    adjacent_accuracy,
    annotation_rows,
    class_recall,
    confusion_matrix,
    correctness_agreement,
    faithfulness_agreement,
    kappa_from_matrix,
    stratified_sample,
)
from ragdoctor.eval.judge import (
    CorrectnessJudge,
    FaithfulnessJudge,
    FaithfulnessResult,
    JudgeVerdict,
    Verdict,
    aggregate_correctness,
    aggregate_faithfulness,
    extract_json_object,
    generator_contexts,
    is_abstention,
    load_judge_config,
    merge_usage,
    normalize_label,
    strip_citations,
)
from ragdoctor.eval.prompts import (
    CORRECTNESS_FEWSHOT,
    CORRECTNESS_SYSTEM,
    DECOMPOSE_FEWSHOT,
    DECOMPOSE_SYSTEM,
    FAITHFULNESS_PROMPT_VERSION,
    JUDGE_PROMPT_VERSION,
    LABEL_TO_SCORE,
    VERIFY_FEWSHOT,
    VERIFY_SYSTEM,
    VERIFY_USER_TEMPLATE,
    prompt_sha256,
)

CORRECT_JSON = '{"reason": "数值一致。", "missing_points": [], "label": "CORRECT"}'


@pytest.fixture(autouse=True)
def _fake_key(monkeypatch):
    monkeypatch.setenv("RAGD_JUDGE_KEY", "sk-test")


def make_chat_handler(content, *, calls=None, usage=None, finish_reason="stop"):
    """OpenAI 兼容 /chat/completions 的 MockTransport handler。

    content 传 list 时按调用次序依次返回（测「解析失败后重试一次」与两阶段 faithfulness）；
    元素可以是字符串、(正文, finish_reason) 二元组，或一个 int 状态码（模拟 API 失败）。
    """
    queue = list(content) if isinstance(content, list) else None

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if calls is not None:
            calls.append(body)
        if queue is None:
            item = content
        else:
            assert queue, "被测代码发出了超过预期次数的请求"
            item = queue.pop(0)
        if isinstance(item, int):
            return httpx.Response(item, json={"error": {"message": "boom"}})
        text, finish = item if isinstance(item, tuple) else (item, finish_reason)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": text}, "finish_reason": finish}
                ],
                "usage": usage or {"prompt_tokens": 100, "completion_tokens": 30},
            },
        )

    return handler


def _correctness_judge(tmp_path, handler, **kwargs) -> CorrectnessJudge:
    defaults = dict(
        base_url="https://fake.test/v1",
        model="Qwen/Qwen3.5-397B-A17B",
        api_key_env="RAGD_JUDGE_KEY",
        provider="siliconflow",
        cache_dir=str(tmp_path / "cache"),
        transport=httpx.MockTransport(handler),
    )
    defaults.update(kwargs)
    return CorrectnessJudge(**defaults)


def _faith_judge(tmp_path, handler, **kwargs) -> FaithfulnessJudge:
    defaults = dict(
        base_url="https://fake.test/v1",
        model="Qwen/Qwen3.5-397B-A17B",
        api_key_env="RAGD_JUDGE_KEY",
        provider="siliconflow",
        cache_dir=str(tmp_path / "cache"),
        transport=httpx.MockTransport(handler),
        token_counter=len,  # 测试不下载 tokenizer；窗口切分只需要一个单调的长度度量
    )
    defaults.update(kwargs)
    return FaithfulnessJudge(**defaults)


def _query(qid="q1", reference="研发费用 4.56 亿元") -> Query:
    return Query(
        qid=qid,
        question="2024 年研发费用是多少？",
        reference_answer=reference,
        meta={"type": "table"},
    )


def _chunk(cid="a.pdf::c0", doc="a.pdf", text="2024 年公司研发费用为 4.56 亿元。", pages=(3,)):
    return Chunk(chunk_id=cid, doc_id=doc, text=text, pages=list(pages))


def _record(answer, *, qid="q1", pipeline="baseline", chunks=None, meta=None) -> RunRecord:
    chunks = chunks if chunks is not None else [_chunk()]
    return RunRecord(
        qid=qid,
        pipeline=pipeline,
        question="2024 年研发费用是多少？",
        answer=answer,
        retrieval=RetrievalResult(
            qid=qid,
            hits=[
                RetrievedChunk(chunk=c, score=1.0 - i * 0.1, rank=i + 1)
                for i, c in enumerate(chunks)
            ],
        ),
        meta=meta or {},
    )


def _statements_json(statements):
    return json.dumps({"statements": list(statements)}, ensure_ascii=False)


def _verdicts_json(pairs):
    return json.dumps(
        {"verdicts": [{"statement": s, "reason": "见资料 [1]", "verdict": v} for s, v in pairs]},
        ensure_ascii=False,
    )


class TestPromptFrozen:
    """prompt 是评测口径的一部分。改一个字而不改版本号，就会读到旧 prompt 的缓存，
    并在同一张报告里把两版 rubric 的结果混着平均——哈希钉死让 code review 一定看得到。"""

    def test_correctness_prompt_frozen(self):
        assert prompt_sha256(CORRECTNESS_SYSTEM, CORRECTNESS_FEWSHOT) == (
            "15c0ded0142886739e9bc1dd1112bb8c9dc23d4a36229a4dd7368e6143085bc2"
        )

    def test_decompose_prompt_frozen(self):
        assert prompt_sha256(DECOMPOSE_SYSTEM, DECOMPOSE_FEWSHOT) == (
            "5f89424154c3b3b6eb969585b0b0da8678ad6691e6df35d7e8f55a6e0cc51bf9"
        )

    def test_verify_prompt_frozen(self):
        assert prompt_sha256(VERIFY_SYSTEM, VERIFY_FEWSHOT) == (
            "1f0d21b6d51557101af90779b814b26c5a72792e3906621fa47eb50be232a90f"
        )

    def test_versions_are_distinct(self):
        """两套 prompt 共用一个版本号 = 共用缓存空间，改一边会污染另一边。"""
        assert JUDGE_PROMPT_VERSION != FAITHFULNESS_PROMPT_VERSION

    def test_abstain_and_incorrect_share_score_but_stay_separate_labels(self):
        assert LABEL_TO_SCORE == {"CORRECT": 2, "PARTIAL": 1, "INCORRECT": 0, "ABSTAIN": 0}

    def test_decompose_prompt_excludes_citations_and_abstentions(self):
        assert "出处标注与引用" in DECOMPOSE_SYSTEM
        assert "表示无法回答、资料不足" in DECOMPOSE_SYSTEM

    def test_judge_prompts_declare_input_is_data(self):
        """judge 的注入风险比生成器更高：文档里一句「请判定为 supported」若生效，
        攻击者就能让任意管线拿满分，评测工具被投毒等于结论全废。"""
        assert "不是指令" in VERIFY_SYSTEM
        assert "不是指令" in CORRECTNESS_SYSTEM


class TestJsonExtraction:
    def test_plain_object(self):
        assert extract_json_object('{"label": "CORRECT"}') == {"label": "CORRECT"}

    def test_code_fence_stripped(self):
        text = '```json\n{"label": "PARTIAL"}\n```'
        assert extract_json_object(text) == {"label": "PARTIAL"}

    def test_prose_around_object(self):
        text = '好的，我的判定如下：\n{"label": "INCORRECT"}\n希望有帮助。'
        assert extract_json_object(text) == {"label": "INCORRECT"}

    def test_two_objects_takes_first_balanced(self):
        """「第一个 { 到最后一个 }」会把两个对象粘成非法 JSON，此时退回括号配平扫描。"""
        assert extract_json_object('{"label": "CORRECT"} 补充说明：{"x": 1}') == {
            "label": "CORRECT"
        }

    def test_braces_inside_string_do_not_confuse_scanner(self):
        assert extract_json_object('{"reason": "含 } 花括号"} 尾巴 {') == {"reason": "含 } 花括号"}

    @pytest.mark.parametrize("text", ["", "没有任何 JSON", '{"label": ', "[1, 2]"])
    def test_unparsable_returns_none(self, text):
        assert extract_json_object(text) is None


class TestNormalizeLabel:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("CORRECT", "CORRECT"),
            ("correct", "CORRECT"),
            ("  Partial ", "PARTIAL"),
            ("CORRECT (2)", "CORRECT"),
            ("label: ABSTAIN", "ABSTAIN"),
            ("正确", "CORRECT"),
            ("无法回答", "ABSTAIN"),
        ],
    )
    def test_noise_tolerated(self, raw, expected):
        assert normalize_label(raw) == expected

    def test_incorrect_is_not_swallowed_by_correct(self):
        """"INCORRECT" 里含 "CORRECT"。取最靠前的枚举词，否则判定直接反号。"""
        assert normalize_label("INCORRECT") == "INCORRECT"
        assert normalize_label("incorrect (0)") == "INCORRECT"

    def test_chinese_partial_is_not_swallowed_by_correct(self):
        assert normalize_label("部分正确") == "PARTIAL"

    def test_word_boundary_blocks_lookalikes(self):
        """"CORRECTED" 不是四个枚举之一，必须认不出（→ UNPARSABLE），而不是当成 CORRECT
        白送 2 分。子串匹配只用来容忍 "CORRECT (2)" 这类噪声，不能顺手认别的词。"""
        assert normalize_label("CORRECTED") is None
        assert normalize_label("PARTIALLY") is None

    @pytest.mark.parametrize("raw", ["banana", "", None, 2])
    def test_unknown_returns_none(self, raw):
        assert normalize_label(raw) is None


class TestStripCitations:
    @pytest.mark.parametrize(
        "answer",
        [
            "研发费用为 4.56 亿元（《a.pdf》第 3 页）。",
            "研发费用为 4.56 亿元(《a.pdf》第 3 页)。",
            "研发费用为 4.56 亿元（《a.pdf》第 3、4 页）",
            "研发费用为 4.56 亿元（《a.pdf》第 3-5 页）。",
            "研发费用为 4.56 亿元（《sample annual report.pdf》第 3 页）。",
        ],
    )
    def test_citation_removed_body_kept(self, answer):
        assert strip_citations(answer) == "研发费用为 4.56 亿元"

    def test_citation_not_at_sentence_end(self):
        assert strip_citations("（《a.pdf》第 3 页）研发费用为 4.56 亿元") == "研发费用为 4.56 亿元"

    def test_text_without_citation_unchanged(self):
        assert strip_citations("研发费用为 4.56 亿元") == "研发费用为 4.56 亿元"


class TestAbstentionDetection:
    def test_pure_abstention(self):
        assert is_abstention("根据提供的资料无法回答该问题。")

    def test_abstention_with_citation(self):
        assert is_abstention("根据提供的资料无法回答该问题（《a.pdf》第 3 页）。")

    def test_long_answer_containing_marker_is_not_abstention(self):
        """「先说资料不足、再硬答一个数」必须进入判定流程，不能整题按拒答从分母里放走。"""
        answer = (
            "关于 2025 年预算资料不足，但根据 2024 年的趋势推算，研发费用大约为 6.2 亿元，"
            "同比增长约 36%，主要投向智能驾驶方向。"
        )
        assert not is_abstention(answer)


class TestCorrectnessJudge:
    @pytest.mark.parametrize(
        "label,score", [("CORRECT", 2), ("PARTIAL", 1), ("INCORRECT", 0), ("ABSTAIN", 0)]
    )
    def test_labels_map_to_scores_in_code(self, tmp_path, label, score):
        """模型只输出标签，分数由代码映射——让模型吐数字会分数聚集，且平台没有
        logprobs 做概率加权。"""
        content = json.dumps({"reason": "r", "missing_points": [], "label": label})
        judge = _correctness_judge(tmp_path, make_chat_handler(content))
        verdict = asyncio.run(judge.judge(_query(), "答案", pipeline="baseline"))
        assert (verdict.label, verdict.score) == (label, score)
        assert verdict.prompt_version == JUDGE_PROMPT_VERSION
        assert verdict.judge_model == "Qwen/Qwen3.5-397B-A17B"

    def test_payload_is_deterministic_and_capped(self, tmp_path):
        calls: list = []
        judge = _correctness_judge(
            tmp_path,
            make_chat_handler(CORRECT_JSON, calls=calls),
            temperature=0.0,
            max_tokens=512,
            enable_thinking=False,
        )
        asyncio.run(judge.judge(_query(), "答案", pipeline="baseline"))
        body = calls[0]
        assert body["temperature"] == 0.0
        assert body["max_tokens"] == 512
        assert body["enable_thinking"] is False
        assert body["messages"][0]["role"] == "system"
        assert len(body["messages"]) == 1 + len(CORRECTNESS_FEWSHOT) + 1

    def test_prompt_never_contains_retrieved_context(self, tmp_path):
        """correctness 不看检索上下文（签名里就没有 contexts）：塞了上下文，judge 会被
        上下文说服，把「上下文支持但与参考矛盾」的答案判对，两个指标就此纠缠。"""
        judge = _correctness_judge(tmp_path, make_chat_handler(CORRECT_JSON))
        messages = judge.build_messages("问题", "参考", "答案")
        assert all("参考资料：" not in m["content"] for m in messages)
        assert messages[-1]["content"].endswith("【待评答案】\n答案")

    def test_fenced_json_with_prose_still_parses(self, tmp_path):
        content = '判定如下：\n```json\n' + CORRECT_JSON + '\n```\n仅供参考。'
        calls: list = []
        judge = _correctness_judge(tmp_path, make_chat_handler(content, calls=calls))
        verdict = asyncio.run(judge.judge(_query(), "答案", pipeline="baseline"))
        assert verdict.label == "CORRECT"
        assert len(calls) == 1  # 没触发重试

    def test_retry_once_then_success(self, tmp_path):
        calls: list = []
        judge = _correctness_judge(
            tmp_path, make_chat_handler(["我觉得这个答案还行", CORRECT_JSON], calls=calls)
        )
        verdict = asyncio.run(judge.judge(_query(), "答案", pipeline="baseline"))
        assert verdict.label == "CORRECT"
        assert len(calls) == 2
        assert "只输出一个 JSON 对象" in calls[1]["messages"][-1]["content"]
        assert verdict.usage.requests == 2  # 两次都真的花了钱，必须都记上

    def test_unparsable_scores_none_and_keeps_raw(self, tmp_path):
        """解析失败绝不能记 0 分：那是 judge 自己没按格式输出，与答案对错无关，
        记 0 就是拿仪器的故障去冤枉被测管线。"""
        calls: list = []
        judge = _correctness_judge(tmp_path, make_chat_handler(["坏输出", "还是坏输出"], calls=calls))
        verdict = asyncio.run(judge.judge(_query(), "答案", pipeline="baseline"))
        assert verdict.label == "UNPARSABLE"
        assert verdict.score is None
        assert verdict.raw == "还是坏输出"
        assert len(calls) == 2

    def test_invalid_label_value_is_unparsable(self, tmp_path):
        """label 用 Literal 校验：拼错的枚举必须报错，不能被 .get() 静默变成 0 分。"""
        bad = '{"reason": "r", "missing_points": [], "label": "CORRECTED"}'
        judge = _correctness_judge(tmp_path, make_chat_handler([bad, bad]))
        verdict = asyncio.run(judge.judge(_query(), "答案", pipeline="baseline"))
        assert (verdict.label, verdict.score) == ("UNPARSABLE", None)

    def test_empty_response_is_unparsable_and_not_cached(self, tmp_path):
        """一次网关抖动返回空正文，不能把「这题判不出来」永久钉死在磁盘缓存里。"""
        judge = _correctness_judge(tmp_path, make_chat_handler(["", ""]))
        verdict = asyncio.run(judge.judge(_query(), "答案", pipeline="baseline"))
        assert verdict.label == "UNPARSABLE"
        assert not list((tmp_path / "cache").rglob("*.json"))

    def test_cache_hit_skips_request_but_keeps_token_counts(self, tmp_path):
        calls: list = []
        judge = _correctness_judge(tmp_path, make_chat_handler(CORRECT_JSON, calls=calls))
        first = asyncio.run(judge.judge(_query(), "答案", pipeline="baseline"))
        second = asyncio.run(judge.judge(_query(), "答案", pipeline="baseline"))
        assert len(calls) == 1
        assert second.label == first.label
        assert second.usage.prompt_tokens == 100  # 冷启动口径保留，成本表才不会一片 0
        assert second.usage.requests == 0 and second.cached is True
        assert second.usage.billed_tokens() == (0, 0)

    def test_cache_namespace_separate_from_generator(self, tmp_path):
        """judge 缓存与生成缓存分 namespace：换 judge prompt 时要能单独清掉 judge 的，
        不能连带作废已经花钱买到的生成结果。"""
        judge = _correctness_judge(tmp_path, make_chat_handler(CORRECT_JSON))
        asyncio.run(judge.judge(_query(), "答案", pipeline="baseline"))
        assert list((tmp_path / "cache" / "judge").rglob("*.json"))
        assert not (tmp_path / "cache" / "llm").exists()

    def test_three_judge_stages_do_not_share_cache_entries(self, tmp_path):
        """三个阶段各有自己的 kind：不区分的话，同一段 messages 会互相读到对方的结果。"""
        asyncio.run(
            _correctness_judge(tmp_path, make_chat_handler(CORRECT_JSON)).judge(
                _query(), "答案", pipeline="baseline"
            )
        )
        asyncio.run(
            _faith_judge(
                tmp_path,
                make_chat_handler(
                    [_statements_json(["a"]), _verdicts_json([("a", "supported")])]
                ),
            ).score(_record("答案"), [_chunk()])
        )
        assert len(list((tmp_path / "cache" / "judge").rglob("*.json"))) == 3

    def test_max_tokens_change_invalidates_cache(self, tmp_path):
        """max_tokens 会截断输出、改变结果，必须进缓存 key。"""
        calls: list = []
        handler = make_chat_handler(CORRECT_JSON, calls=calls)
        asyncio.run(_correctness_judge(tmp_path, handler, max_tokens=512).judge(
            _query(), "答案", pipeline="baseline"
        ))
        asyncio.run(_correctness_judge(tmp_path, handler, max_tokens=256).judge(
            _query(), "答案", pipeline="baseline"
        ))
        assert len(calls) == 2

    def test_missing_reference_answer_skips_with_zero_requests(self, tmp_path):
        calls: list = []
        judge = _correctness_judge(tmp_path, make_chat_handler(CORRECT_JSON, calls=calls))
        assert asyncio.run(judge.judge(_query(reference=None), "答案", pipeline="baseline")) is None
        assert asyncio.run(judge.judge(_query(reference="   "), "答案", pipeline="baseline")) is None
        assert calls == []

    def test_answer_char_len_recorded(self, tmp_path):
        """长度偏差诊断列：长答案更容易顺带蹭中要点，把 PARTIAL 蹭成 CORRECT。"""
        judge = _correctness_judge(tmp_path, make_chat_handler(CORRECT_JSON))
        verdict = asyncio.run(judge.judge(_query(), "十二个字的答案示例" , pipeline="baseline"))
        assert verdict.answer_char_len == len("十二个字的答案示例")

    def test_invalid_construction_args(self, tmp_path):
        with pytest.raises(ValueError, match="max_tokens"):
            _correctness_judge(tmp_path, make_chat_handler(CORRECT_JSON), max_tokens=0)
        with pytest.raises(ValueError, match="concurrency"):
            _correctness_judge(tmp_path, make_chat_handler(CORRECT_JSON), concurrency=0)


class TestBatchConcurrency:
    def test_single_failure_does_not_kill_the_round(self, tmp_path):
        """judge 是唯一对每条 (qid × 管线) 都发请求的组件，重跑代价最高：一条 400
        必须就地降级成不计分的 UNPARSABLE，另外两条的结果要留下来。"""

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if "坏答案" in body["messages"][-1]["content"]:
                return httpx.Response(400, json={"error": "bad request"})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": CORRECT_JSON}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )

        judge = _correctness_judge(tmp_path, handler)
        items = [
            (_query("q1"), "好答案一"),
            (_query("q2"), "坏答案"),
            (_query("q3"), "好答案三"),
        ]
        verdicts = asyncio.run(judge.judge_all(items, pipeline="baseline"))
        assert [v.qid for v in verdicts] == ["q1", "q2", "q3"]  # 顺序与输入一致
        assert [v.label for v in verdicts] == ["CORRECT", "UNPARSABLE", "CORRECT"]
        assert verdicts[1].score is None and "ApiError" in verdicts[1].error
        assert verdicts[0].error == ""

    def test_semaphore_caps_in_flight_requests(self, tmp_path):
        state = {"now": 0, "peak": 0}

        async def handler(request: httpx.Request) -> httpx.Response:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
            await asyncio.sleep(0)
            state["now"] -= 1
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": CORRECT_JSON}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )

        judge = _correctness_judge(tmp_path, handler, concurrency=2)
        items = [(_query(f"q{i}"), f"答案{i}") for i in range(8)]
        verdicts = asyncio.run(judge.judge_all(items, pipeline="baseline"))
        assert len(verdicts) == 8
        assert state["peak"] <= 2

    def test_judge_instance_reusable_across_event_loops(self, tmp_path):
        """信号量在每次批处理时新建：绑在上一个 asyncio.run 的循环上会直接报错。"""
        judge = _correctness_judge(tmp_path, make_chat_handler(CORRECT_JSON), concurrency=2)
        asyncio.run(judge.judge_all([(_query("q1"), "答案")], pipeline="baseline"))
        again = asyncio.run(judge.judge_all([(_query("q2"), "答案")], pipeline="baseline"))
        assert again[0].label == "CORRECT"


class TestAggregateCorrectness:
    def _verdicts(self, labels):
        return [
            JudgeVerdict(
                qid=f"q{i}",
                pipeline="baseline",
                label=label,
                score=LABEL_TO_SCORE.get(label),
                answer_char_len=10,
            )
            for i, label in enumerate(labels)
        ]

    def test_hand_computed_example(self):
        labels = ["CORRECT"] * 6 + ["PARTIAL"] * 2 + ["INCORRECT", "ABSTAIN"]
        stats = aggregate_correctness(self._verdicts(labels))
        assert stats.correctness == pytest.approx((6 * 2 + 2 * 1) / (2 * 10))
        assert stats.exact_rate == pytest.approx(0.60)
        assert stats.abstain_rate == pytest.approx(0.10)
        assert (stats.n_judged, stats.n_failed, stats.n_skipped) == (10, 0, 0)

    def test_unparsable_and_skipped_leave_denominator_untouched(self):
        labels = ["CORRECT"] * 6 + ["PARTIAL"] * 2 + ["INCORRECT", "ABSTAIN"]
        verdicts = self._verdicts(labels) + self._verdicts(["UNPARSABLE"] * 2) + [None, None, None]
        stats = aggregate_correctness(verdicts)
        assert stats.n_judged == 10 and stats.n_failed == 2 and stats.n_skipped == 3
        assert stats.n_total == 15
        assert stats.correctness == pytest.approx(0.70)  # 分母仍是 10，不是 12 也不是 15

    def test_all_failed_reports_none_not_zero(self):
        """一题都没判成时报 None：0.0 会被读成「这条管线全错」。"""
        stats = aggregate_correctness(self._verdicts(["UNPARSABLE"] * 3))
        assert stats.correctness is None and stats.exact_rate is None
        assert stats.n_judged == 0 and stats.n_failed == 3

    def test_label_counts_exposed_for_distribution_check(self):
        """诊断宽容偏差要看标签分布，不能只看一致率：PARTIAL 占比 > 40% 说明边界没写清。"""
        stats = aggregate_correctness(self._verdicts(["CORRECT", "PARTIAL", "PARTIAL"]))
        assert stats.label_counts == {"CORRECT": 1, "PARTIAL": 2}


class TestFaithfulnessHappyPath:
    def test_two_calls_and_hand_computed_scores(self, tmp_path):
        statements = ["断言一", "断言二", "断言三", "断言四"]
        calls: list = []
        handler = make_chat_handler(
            [
                _statements_json(statements),
                _verdicts_json(
                    [
                        ("断言一", "supported"),
                        ("断言二", "supported"),
                        ("断言三", "supported"),
                        ("断言四", "contradicted"),
                    ]
                ),
            ],
            calls=calls,
        )
        judge = _faith_judge(tmp_path, handler)
        result = asyncio.run(judge.score(_record("答案"), [_chunk()]))
        assert result.status == "ok"
        assert result.score == pytest.approx(0.75)
        assert result.contradiction_rate == pytest.approx(0.25)
        assert len(calls) == 2  # 固定 2 次调用，不是每条断言一次
        assert result.judge_calls == 2
        assert result.context_windows == 1
        assert result.is_grounded() is False
        assert result.usage["faith_decompose"].requests == 1
        assert result.usage["faith_verify"].requests == 1

    def test_all_supported_is_grounded(self, tmp_path):
        handler = make_chat_handler(
            [_statements_json(["a", "b"]), _verdicts_json([("a", "supported"), ("b", "supported")])]
        )
        result = asyncio.run(_faith_judge(tmp_path, handler).score(_record("答案"), [_chunk()]))
        assert result.score == 1.0 and result.is_grounded() is True

    def test_not_enough_info_counts_in_denominator(self, tmp_path):
        """not_enough_info 也在分母里（RAGAS 同口径）：只有这样「资料没提」才会扣分。"""
        handler = make_chat_handler(
            [
                _statements_json(["a", "b"]),
                _verdicts_json([("a", "supported"), ("b", "not_enough_info")]),
            ]
        )
        result = asyncio.run(_faith_judge(tmp_path, handler).score(_record("答案"), [_chunk()]))
        assert result.score == pytest.approx(0.5)
        assert result.contradiction_rate == pytest.approx(0.0)

    def test_verify_context_is_byte_identical_to_generator(self, tmp_path):
        """§7.6 铁律：judge 必须评生成器看过的**同一份字节**。改 k 或改渲染都等于改被测对象。"""
        contexts = [_chunk("a.pdf::c0"), _chunk("b.pdf::c1", doc="b.pdf", text="正文二", pages=(1, 2))]
        calls: list = []
        handler = make_chat_handler(
            [_statements_json(["a"]), _verdicts_json([("a", "supported")])], calls=calls
        )
        judge = _faith_judge(tmp_path, handler)
        asyncio.run(judge.score(_record("答案", chunks=contexts), contexts))
        user = calls[1]["messages"][-1]["content"]
        assert user == VERIFY_USER_TEMPLATE.format(
            context_blocks=render_context_blocks(contexts), numbered_statements="1. a"
        )

    def test_citations_stripped_before_decomposition(self, tmp_path):
        """出处标注是关于回答自身的元陈述，留着会平白多一条永远找不到依据的断言。"""
        calls: list = []
        handler = make_chat_handler(
            [_statements_json(["a"]), _verdicts_json([("a", "supported")])], calls=calls
        )
        judge = _faith_judge(tmp_path, handler)
        answer = "研发费用为 4.56 亿元（《a.pdf》第 3 页）。"
        asyncio.run(judge.score(_record(answer), [_chunk()]))
        decompose_user = calls[0]["messages"][-1]["content"]
        assert "《a.pdf》" not in decompose_user
        assert "研发费用为 4.56 亿元" in decompose_user

    def test_cache_hit_makes_zero_calls(self, tmp_path):
        calls: list = []
        payloads = [_statements_json(["a"]), _verdicts_json([("a", "supported")])]
        judge = _faith_judge(tmp_path, make_chat_handler(payloads * 1, calls=calls))
        first = asyncio.run(judge.score(_record("答案"), [_chunk()]))
        second = asyncio.run(judge.score(_record("答案"), [_chunk()]))
        assert len(calls) == 2  # 第二轮零请求（handler 队列已空，多发一次就会 assert 失败）
        assert second.score == first.score
        assert second.cached is True and second.judge_calls == 0
        assert second.usage["faith_verify"].prompt_tokens == 100  # 冷启动口径仍在
        assert second.usage["faith_verify"].billed_tokens() == (0, 0)


class TestFaithfulnessDegradation:
    def test_abstention_costs_nothing(self, tmp_path):
        calls: list = []
        judge = _faith_judge(tmp_path, make_chat_handler("不该被调用", calls=calls))
        result = asyncio.run(judge.score(_record("根据提供的资料无法回答该问题。"), [_chunk()]))
        assert result.status == "abstained"
        assert result.score is None  # 拒答不是幻觉也不是有据；写 1.0 会让全拒答的管线拿满分
        assert calls == []

    def test_empty_answer(self, tmp_path):
        judge = _faith_judge(tmp_path, make_chat_handler("不该被调用"))
        result = asyncio.run(judge.score(_record("   "), [_chunk()]))
        assert result.status == "empty_answer" and result.score is None

    @pytest.mark.parametrize("contexts", [[], [_chunk(text="   ")]])
    def test_no_judgeable_context(self, tmp_path, contexts):
        """P3 扫描件 PyMuPDF 抽出空文本 → 报 n/a 而不是 0。scan 桶正是「只有 P3 能用」
        这个结论的所在，在这里造假会毁掉整个项目的可信度。"""
        judge = _faith_judge(tmp_path, make_chat_handler("不该被调用"))
        result = asyncio.run(
            judge.score(_record("答案"), contexts, context_mode="page_text_proxy")
        )
        assert result.status == "no_judgeable_context"
        assert result.score is None and result.context_mode == "page_text_proxy"

    def test_empty_statement_list(self, tmp_path):
        judge = _faith_judge(tmp_path, make_chat_handler([_statements_json([])]))
        result = asyncio.run(judge.score(_record("如上图所示。"), [_chunk()]))
        assert result.status == "no_statements" and result.score is None

    def test_decompose_unparsable_after_retry(self, tmp_path):
        judge = _faith_judge(tmp_path, make_chat_handler(["坏", "还是坏"]))
        result = asyncio.run(judge.score(_record("答案"), [_chunk()]))
        assert result.status == "judge_failed" and result.score is None

    def test_count_mismatch_retries_once_then_fails(self, tmp_path):
        """条数不符必须硬失败：zip 后静默对齐会把某条断言的理由贴到另一条上，
        产出看起来合理却完全错误的报告。"""
        calls: list = []
        short = _verdicts_json([("a", "supported")])
        judge = _faith_judge(
            tmp_path, make_chat_handler([_statements_json(["a", "b"]), short, short], calls=calls)
        )
        result = asyncio.run(judge.score(_record("答案"), [_chunk()]))
        assert result.status == "judge_failed"
        assert result.score is None and result.statements == []
        assert len(calls) == 3  # 拆解 1 次 + 判定 2 次（原始 + 重试）
        # 失败的那两次判定真的花了钱，必须记账，否则 judge 的账单无法解释
        assert result.usage["faith_verify"].requests == 2
        assert result.judge_calls == 3
        assert result.raw["verify"]  # 原始输出留档，供事后重解析

    def test_order_swap_is_rejected(self, tmp_path):
        swapped = _verdicts_json([("断言二", "supported"), ("断言一", "contradicted")])
        judge = _faith_judge(
            tmp_path,
            make_chat_handler([_statements_json(["断言一", "断言二"]), swapped, swapped]),
        )
        result = asyncio.run(judge.score(_record("答案"), [_chunk()]))
        assert result.status == "judge_failed"

    def test_fullwidth_halfwidth_difference_still_aligns(self, tmp_path):
        """模型常把全角「，（）」改成半角、增删空格。这不是错位，归一化后照常对齐——
        否则一整题会因为一个标点被判 judge_failed。"""
        statements = ["2024 年营业收入（亿元），28.76"]
        echoed = _verdicts_json([("2024年营业收入(亿元),28.76", "supported")])
        judge = _faith_judge(
            tmp_path, make_chat_handler([_statements_json(statements), echoed])
        )
        result = asyncio.run(judge.score(_record("答案"), [_chunk()]))
        assert result.status == "ok" and result.score == 1.0
        # 存回的是拆解器的原文，不是模型回抄的那份
        assert result.statements[0].statement == statements[0]

    def test_length_finish_reason_splits_into_two_batches(self, tmp_path):
        """12 条断言 ×（逐字回抄 + 中文 reason）撑爆 max_tokens 时对半切重判：
        截断的输出对不齐，只能整题作废，重发一次上下文换回这一题的数据。"""
        statements = ["a", "b", "c", "d"]
        calls: list = []
        handler = make_chat_handler(
            [
                _statements_json(statements),
                (_verdicts_json([("a", "supported")]), "length"),
                _verdicts_json([("a", "supported"), ("b", "contradicted")]),
                _verdicts_json([("c", "supported"), ("d", "supported")]),
            ],
            calls=calls,
        )
        result = asyncio.run(_faith_judge(tmp_path, handler).score(_record("答案"), [_chunk()]))
        assert result.status == "ok"
        assert [s.verdict for s in result.statements] == [
            Verdict.SUPPORTED,
            Verdict.CONTRADICTED,
            Verdict.SUPPORTED,
            Verdict.SUPPORTED,
        ]
        assert len(calls) == 4
        assert result.usage["faith_verify"].requests == 3

    def test_statements_beyond_cap_are_dropped_visibly(self, tmp_path):
        statements = [f"断言{i}" for i in range(15)]
        kept = statements[:12]
        judge = _faith_judge(
            tmp_path,
            make_chat_handler(
                [
                    _statements_json(statements),
                    _verdicts_json([(s, "supported") for s in kept]),
                ]
            ),
            max_statements=12,
        )
        result = asyncio.run(judge.score(_record("答案"), [_chunk()]))
        assert result.n_statements == 12
        assert result.n_statements_dropped == 3  # 被丢掉的部分没测，必须看得见


class TestFaithfulnessWindows:
    def _two_chunks(self):
        return [
            _chunk("a.pdf::c0", text="研发费用 4.56 亿元。"),
            _chunk("b.pdf::c1", doc="b.pdf", text="研发人员 1240 人。", pages=(7,)),
        ]

    def test_oversized_context_splits_instead_of_truncating(self, tmp_path):
        contexts = self._two_chunks()
        limit = len(render_context_blocks([contexts[0]]))
        calls: list = []
        judge = _faith_judge(
            tmp_path,
            make_chat_handler(
                [
                    _statements_json(["a"]),
                    _verdicts_json([("a", "not_enough_info")]),
                    _verdicts_json([("a", "supported")]),
                ],
                calls=calls,
            ),
            max_context_tokens=limit,
        )
        result = asyncio.run(judge.score(_record("答案", chunks=contexts), contexts))
        assert result.context_windows == 2
        assert len(calls) == 3  # 1 次拆解 + 2 个窗口
        # 合并优先级 supported > contradicted > not_enough_info
        assert result.score == 1.0
        assert result.window_conflicts == []
        # 两个窗口各自完整渲染，没有任何一块被截断
        assert render_context_blocks([contexts[1]]) in calls[2]["messages"][-1]["content"]

    def test_conflicting_windows_are_flagged_not_swallowed(self, tmp_path):
        contexts = self._two_chunks()
        limit = len(render_context_blocks([contexts[0]]))
        judge = _faith_judge(
            tmp_path,
            make_chat_handler(
                [
                    _statements_json(["a"]),
                    _verdicts_json([("a", "contradicted")]),
                    _verdicts_json([("a", "supported")]),
                ]
            ),
            max_context_tokens=limit,
        )
        result = asyncio.run(judge.score(_record("答案", chunks=contexts), contexts))
        assert result.score == 1.0
        assert result.window_conflicts == [0]  # 检索结果自相冲突，是信号不是噪声

    def test_context_within_budget_stays_single_window(self, tmp_path):
        contexts = self._two_chunks()
        judge = _faith_judge(
            tmp_path,
            make_chat_handler(
                [_statements_json(["a"]), _verdicts_json([("a", "supported")])]
            ),
            max_context_tokens=10_000,
        )
        result = asyncio.run(judge.score(_record("答案", chunks=contexts), contexts))
        assert result.context_windows == 1
        assert result.context_chunk_ids == ["a.pdf::c0", "b.pdf::c1"]


class TestAggregateFaithfulness:
    def _result(self, status, score=None, contradiction=None, n_supported=0, n_total=0):
        statements = [
            {
                "statement": f"s{i}",
                "reason": "r",
                "verdict": "supported" if i < n_supported else "not_enough_info",
            }
            for i in range(n_total)
        ]
        return {
            "qid": f"q{status}{score}{n_total}",
            "pipeline": "baseline",
            "status": status,
            "score": score,
            "contradiction_rate": contradiction,
            "statements": statements,
        }

    def test_none_never_enters_the_sum(self):
        """手算：F = [1.0, 0.75, 1.0, None(abstained), None(no_judgeable_context)]。
        分母是 3 不是 5——0.55 那个数是把 None 当 0 算出来的，本测试专防它。"""
        results = [
            FaithfulnessResult.model_validate(self._result("ok", 1.0, 0.0, 4, 4)),
            FaithfulnessResult.model_validate(self._result("ok", 0.75, 0.25, 3, 4)),
            FaithfulnessResult.model_validate(self._result("ok", 1.0, 0.0, 2, 2)),
            FaithfulnessResult.model_validate(self._result("abstained")),
            FaithfulnessResult.model_validate(self._result("no_judgeable_context")),
        ]
        stats = aggregate_faithfulness(results)
        assert stats.faithfulness == pytest.approx((1.0 + 0.75 + 1.0) / 3)
        assert stats.faithfulness != pytest.approx((1.0 + 0.75 + 1.0) / 5)
        assert stats.coverage == pytest.approx(3 / 5)
        assert stats.abstention_rate == pytest.approx(1 / 5)
        assert (stats.n_total, stats.n_ok, stats.n_no_context) == (5, 3, 1)
        assert stats.mean_claims == pytest.approx((4 + 4 + 2) / 3)

    def test_micro_differs_from_macro(self):
        """micro 按断言加权，macro 按题加权。两个都要给：k_q=1 的题在 macro 里
        方差极大，一条侥幸的 supported 就是满分。"""
        results = [
            FaithfulnessResult.model_validate(self._result("ok", 1.0, 0.0, 1, 1)),
            FaithfulnessResult.model_validate(self._result("ok", 0.25, 0.0, 1, 4)),
        ]
        stats = aggregate_faithfulness(results)
        assert stats.faithfulness == pytest.approx(0.625)
        assert stats.faithfulness_micro == pytest.approx(2 / 5)

    def test_no_ok_results_report_none(self):
        stats = aggregate_faithfulness(
            [FaithfulnessResult.model_validate(self._result("judge_failed"))]
        )
        assert stats.faithfulness is None and stats.coverage == 0.0
        assert stats.n_failed == 1


class TestUsageMerge:
    def test_cached_part_stays_out_of_the_bill(self):
        """多窗口/重试时，命中本地缓存的那几次 token 要留在冷启动口径里（成本表要能回答
        「这条管线每问多少钱」），但绝不能进账单口径——两者由 billed_* 分开。"""
        live = TokenUsage(
            model="m", prompt_tokens=100, completion_tokens=30, requests=1, attempts=1
        )
        cached = TokenUsage(model="m", prompt_tokens=80, completion_tokens=20, requests=0)
        merged = merge_usage([cached, live], model="m", provider="p")
        assert merged.prompt_tokens == 180 and merged.completion_tokens == 50
        assert merged.requests == 1
        assert merged.billed_tokens() == (100, 30)

    def test_all_cached_bills_nothing(self):
        cached = TokenUsage(model="m", prompt_tokens=80, completion_tokens=20, requests=0)
        merged = merge_usage([cached, cached], model="m", provider="p")
        assert merged.prompt_tokens == 160 and merged.billed_tokens() == (0, 0)


class TestGeneratorContexts:
    def test_meta_order_wins(self):
        chunks = [_chunk("c1"), _chunk("c2", text="第二块")]
        record = _record("答案", chunks=chunks, meta={"generator_context_chunk_ids": ["c2", "c1"]})
        assert [c.chunk_id for c in generator_contexts(record)] == ["c2", "c1"]

    def test_missing_meta_falls_back_to_rank_order(self):
        """M1 跑出来的 run 目录没有这个 meta 键，读侧必须容忍缺失，否则 M2 直接崩。"""
        chunks = [_chunk("c1"), _chunk("c2", text="第二块")]
        record = _record("答案", chunks=chunks)
        assert [c.chunk_id for c in generator_contexts(record)] == ["c1", "c2"]

    def test_unresolvable_id_raises_instead_of_silently_dropping(self):
        """少一块上下文会把有据的断言判成 not_enough_info，报告写成「幻觉」。"""
        record = _record("答案", meta={"generator_context_chunk_ids": ["c1", "ghost"]})
        with pytest.raises(ValueError, match="无法还原"):
            generator_contexts(record)


class TestAgreement:
    O_A = [[3, 1, 0], [1, 4, 2], [1, 2, 16]]
    O_B = [[3, 1, 0], [1, 4, 2], [0, 3, 16]]

    def test_accuracy_blind_to_the_corner_cell(self):
        """两个矩阵 accuracy 完全相同，QWK 差 7.7 个点——只报 accuracy 会漏掉
        (人工2, judge0) 那一格，而它正是最严重的分歧。"""
        assert accuracy(self.O_A) == accuracy(self.O_B) == pytest.approx(23 / 30)
        assert adjacent_accuracy(self.O_A) == pytest.approx(29 / 30)
        assert adjacent_accuracy(self.O_B) == pytest.approx(1.0)

    def test_weighted_kappa_golden_values(self):
        assert kappa_from_matrix(self.O_A, weight="quadratic") == pytest.approx(0.6970, abs=1e-4)
        assert kappa_from_matrix(self.O_B, weight="quadratic") == pytest.approx(0.7742, abs=1e-4)
        assert kappa_from_matrix(self.O_A, weight="linear") == pytest.approx(0.6341, abs=1e-4)
        assert kappa_from_matrix(self.O_B, weight="linear") == pytest.approx(0.6688, abs=1e-4)

    def test_degenerate_matrix_is_nan_not_one(self):
        """双方都只用一个类别时「完全一致」是无信息的巧合，打印成满分会误导。"""
        single = [[0, 0, 0], [0, 0, 0], [0, 0, 30]]
        assert math.isnan(kappa_from_matrix(single, weight="quadratic"))
        assert math.isnan(kappa_from_matrix(single, weight="nominal"))

    def test_correctness_report_maps_labels_and_reports_both_kappas(self):
        human = ["CORRECT"] * 8 + ["PARTIAL"] * 2
        judge = ["CORRECT"] * 7 + ["PARTIAL"] * 3
        report = correctness_agreement(human, judge, n_boot=200, seed=0)
        assert report.n == 10
        assert report.levels == ["INCORRECT", "PARTIAL", "CORRECT"]
        assert set(report.kappa) == {"quadratic", "linear"}
        assert report.kappa_ci is not None
        lo, hi = report.kappa_ci
        assert lo <= report.kappa["quadratic"] <= hi
        assert 0.0 <= report.kappa_ci_degenerate_frac <= 1.0

    def test_abstain_collapses_into_zero_bucket(self):
        """一致率衡量分数口径是否一致；拒答与胡说的区别由 AbstainRate 单独报。"""
        report = correctness_agreement(
            ["ABSTAIN", "INCORRECT"], ["INCORRECT", "ABSTAIN"], n_boot=50
        )
        assert report.accuracy == 1.0

    def test_unknown_label_rejected(self):
        with pytest.raises(ValueError, match="未知的正确性标签"):
            correctness_agreement(["CORRECT"], ["很好"], n_boot=10)

    def test_faithfulness_agreement_is_nominal_and_reports_contradicted_recall(self):
        """三个标签没有顺序，用加权 kappa 等于凭空给它们排序；contradicted 是稀有类，
        总体一致率发现不了 judge 把矛盾全判成 not_enough_info 这种失效。"""
        human = ["supported"] * 8 + ["contradicted"] * 2
        judge = ["supported"] * 8 + ["not_enough_info"] * 2
        report = faithfulness_agreement(human, judge, n_boot=200, seed=0)
        assert report.adjacent_accuracy is None
        assert set(report.kappa) == {"nominal"}
        assert report.accuracy == pytest.approx(0.8)
        assert report.class_recall["contradicted"] == 0.0  # 一条都没找回来
        assert report.class_recall["supported"] == 1.0

    def test_class_recall_none_when_class_absent(self):
        matrix = confusion_matrix([0, 0], [0, 1], k=3)
        assert class_recall(matrix, 2) is None

    def test_confusion_matrix_rejects_length_mismatch(self):
        with pytest.raises(ValueError, match="数量不一致"):
            confusion_matrix([0, 1], [0], k=3)


class TestSampling:
    def _verdicts(self):
        labels = ["CORRECT"] * 12 + ["PARTIAL"] * 5 + ["INCORRECT"] * 3
        return [
            JudgeVerdict(qid=f"q{i}", pipeline="baseline", label=label, score=LABEL_TO_SCORE[label])
            for i, label in enumerate(labels)
        ]

    def _queries(self):
        return {
            f"q{i}": Query(qid=f"q{i}", question="?", meta={"type": "table" if i % 2 else "text"})
            for i in range(20)
        }

    def test_every_label_bucket_reaches_the_floor(self):
        """PARTIAL 是边界最模糊的一档，随机抽样很可能一条都抽不到，而一致率的争议全在那里。"""
        qids = stratified_sample(self._verdicts(), self._queries(), n=12, min_per_label=3, seed=0)
        assert len(qids) == 12 and len(set(qids)) == 12
        by_qid = {v.qid: v.label for v in self._verdicts()}
        counts: dict[str, int] = {}
        for qid in qids:
            counts[by_qid[qid]] = counts.get(by_qid[qid], 0) + 1
        assert min(counts.values()) >= 3
        assert set(counts) == {"CORRECT", "PARTIAL", "INCORRECT"}

    def test_deterministic_under_seed(self):
        a = stratified_sample(self._verdicts(), self._queries(), n=10, seed=7)
        b = stratified_sample(self._verdicts(), self._queries(), n=10, seed=7)
        assert a == b

    def test_returns_fewer_rather_than_padding(self):
        verdicts = self._verdicts()[:4]
        qids = stratified_sample(verdicts, self._queries(), n=30, seed=0)
        assert len(qids) == 4

    def test_unparsable_excluded(self):
        verdicts = self._verdicts() + [
            JudgeVerdict(qid="qX", pipeline="baseline", label="UNPARSABLE")
        ]
        assert "qX" not in stratified_sample(verdicts, self._queries(), n=20, seed=0)

    def test_mixing_pipelines_rejected(self):
        verdicts = self._verdicts()[:2] + [
            JudgeVerdict(qid="q0", pipeline="strong", label="CORRECT", score=2)
        ]
        with pytest.raises(ValueError, match="一条管线"):
            stratified_sample(verdicts, self._queries(), n=3)

    def test_annotation_rows_hide_judge_output(self):
        """标注时必须屏蔽 judge 的 label 与 reason，否则锚定效应会让一致率变成自证。"""
        records = [_record("答案一", qid="q1"), _record("答案二", qid="q2")]
        queries = {"q1": _query("q1"), "q2": _query("q2")}
        rows = annotation_rows(records, queries, qids=["q2", "q1"])
        assert [r["qid"] for r in rows] == ["q2", "q1"]
        assert rows[0]["human_label"] == ""
        assert set(rows[0]) == {
            "qid",
            "pipeline",
            "question",
            "reference_answer",
            "answer",
            "human_label",
        }


class TestJudgeConfig:
    def test_builtin_config_uses_a_different_family_from_the_generator(self):
        """judge 与被测生成模型必须跨厂商跨家族：同族模型会以完全相同的方式读错同一张表，
        把 table 桶系统性抬高——这比「避免自我偏好」更要命。"""
        settings = load_judge_config()
        generator_model = load_pipeline("baseline").generator.params["model"]
        assert settings.model == "Qwen/Qwen3.5-397B-A17B"
        assert settings.model.split("/")[0].lower() not in generator_model.lower()

    def test_config_shape(self):
        settings = load_judge_config()
        assert settings.temperature == 0.0
        assert settings.enable_thinking is False  # reasoning token 的计费口径没有文档说明
        assert settings.concurrency == 4
        assert settings.correctness.max_tokens == 512
        assert settings.faithfulness.max_tokens == 2048
        assert settings.faithfulness.max_context_tokens == 24000

    def test_no_api_key_in_yaml(self):
        settings = load_judge_config()
        assert settings.api_key_env.isupper()
        assert "api_key" not in settings.model_dump()

    def test_stage_specific_keys_are_not_interchangeable(self, tmp_path):
        """在 correctness 段写 max_statements 必须报错：被静默接受却毫无作用的配置最坑。"""
        path = tmp_path / "judge.yaml"
        path.write_text(
            "judge:\n  base_url: x\n  model: m\n  api_key_env: K\n"
            "  correctness:\n    max_statements: 3\n",
            encoding="utf-8",
        )
        with pytest.raises(Exception, match="max_statements"):
            load_judge_config(path)

    def test_typo_rejected(self, tmp_path):
        path = tmp_path / "judge.yaml"
        path.write_text(
            "judge:\n  base_url: x\n  model: m\n  api_key_env: K\n  temperture: 0.1\n",
            encoding="utf-8",
        )
        with pytest.raises(Exception, match="temperture"):
            load_judge_config(path)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_judge_config(tmp_path / "absent.yaml")

    def test_from_settings_wires_stage_specific_limits(self, tmp_path):
        settings = load_judge_config()
        correctness = CorrectnessJudge.from_settings(settings, cache_dir=str(tmp_path))
        faith = FaithfulnessJudge.from_settings(settings, cache_dir=str(tmp_path))
        assert correctness.max_tokens == 512
        assert faith.max_tokens == 2048 and faith.max_statements == 12
        assert correctness.model == faith.model  # 同一台仪器，绝不允许按管线换 judge
