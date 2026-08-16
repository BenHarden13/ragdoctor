"""genqa 测试（全离线，MockTransport）。

组织方式与 test_generator_deepseek.py 一致：一个类一级流水线，docstring 说明
「这条测试为什么存在」。过滤层的阈值全部是在 6–10 条样本上校准的（设计文档 §2.5.2），
所以每条阈值都要有正反例——阈值漂移必须在这里立刻炸，而不是等到合成数据变差。
"""

import asyncio
import inspect
import json

import httpx
import pytest

from ragdoctor.core.api import ApiError
from ragdoctor.core.schema import Document, Evidence, Page, load_qa
from ragdoctor.genqa import prompts
from ragdoctor.genqa.filters import (
    DEDUP_CROSS_PAGE,
    DEDUP_SAME_PAGE,
    FilterVerdict,
    RejectReason,
    apply_rule_filters,
    char_lcs_f1,
    check_answer_leakage,
    check_numeric_grounding,
    check_self_contained,
    check_shallow,
    cheap_equivalence,
    dedup,
    derive_evidence,
    extract_numbers,
    is_refusal,
    locate_quote,
    norm_for_match,
)
from ragdoctor.genqa.generate import (
    ChatClient,
    GenQAOptions,
    GenQAQuota,
    PageSignals,
    QACandidate,
    QAGenerator,
    RoundTripValidator,
    Window,
    build_verify_messages,
    critic_gate,
    doc_slug,
    doc_slugs,
    extract_json_object,
    make_qid,
    merge_page_type,
    page_signals,
    plan_quota,
    plan_windows,
    rule_page_type,
    synthesize,
    write_qa_jsonl,
)

PAGE1 = (
    "第一节 公司基本情况\n"
    "华星智能科技股份有限公司成立于 2009 年 3 月，注册资本 12.8 亿元，\n"
    "主营业务为工业视觉检测设备的研发、生产与销售。公司总部位于苏州\n"
    "工业园区，在深圳、成都设有两个研发中心，员工总数 3,935 人。\n"
)
PAGE2 = (
    "第三节 研发投入情况\n"
    "2024 年度，公司研发费用为 4.56 亿元，同比增长 18.3%，研发费用占\n"
    "营业收入的比例为 15.9%，较上年提升 0.8 个百分点。\n"
    "截至 2024 年末，公司研发人员共 1,240 人，占员工总数的 31.5%。\n"
)
PAGES = {1: PAGE1, 2: PAGE2}
# 63 个有效字符：过了扫描页阈值（50）但仍出不了题（80）
SHORT_PAGE = (
    "目录\n第一节 公司基本情况 …… 3\n第二节 主要财务指标 …… 5\n"
    "第三节 研发投入情况 …… 8\n第四节 风险因素分析 …… 12\n"
    "第五节 董事会报告 …… 15\n第六节 监事会报告 …… 18\n"
)

RD_QUESTION = "华星智能 2024 年度研发费用同比增长多少？"
RD_ANSWER = "同比增长 18.3%"
RD_QUOTE = "公司研发费用为 4.56 亿元，同比增长 18.3%"


def _cand(**overrides) -> QACandidate:
    """默认是一条合格候选；测试按需只覆盖要测的那个字段。"""
    payload = {
        "question": RD_QUESTION,
        "reference_answer": RD_ANSWER,
        "evidence_quotes": [RD_QUOTE],
        "question_kind": "fact",
        "difficulty": 2,
        "page_type": "text",
        "doc_id": "annual.pdf",
        "main_page": 2,
        "window_pages": [1, 2],
    }
    payload.update(overrides)
    return QACandidate.model_validate(payload)


def _gen_item(**overrides) -> dict:
    item = {
        "question": RD_QUESTION,
        "reference_answer": RD_ANSWER,
        "evidence_quotes": [RD_QUOTE],
        "question_kind": "fact",
        "difficulty": 2,
        "page_type": "text",
        "thought": "考点是研发费用同比增速",
    }
    item.update(overrides)
    return item


CAPITAL_ITEM = _gen_item(
    question="华星智能的注册资本是多少？",
    reference_answer="12.8 亿元",
    evidence_quotes=["注册资本 12.8 亿元"],
)


def _per_page_gen(user: str) -> list[dict]:
    """让两页各出一道不同的题，用于验证 qid 序号与 --resume。"""
    return [CAPITAL_ITEM] if "第 1 页】" in user else [_gen_item()]


def _per_page_verify(user: str) -> str:
    return "12.8 亿元" if "注册资本" in user else RD_ANSWER


class FakeLLM:
    """按 system prompt 路由的假服务端：genqa 四个角色共用同一个 MockTransport。

    路由依据是 system 文本而不是 URL——四个角色打的是同一个 /chat/completions，
    只有 prompt 不同，这也顺带断言了「每个角色确实用了自己那份 prompt」。
    """

    def __init__(self, *, gen=None, critic=None, rewrite=None, verify=None, equiv=None):
        self.gen = gen if gen is not None else [_gen_item()]
        self.critic = critic if critic is not None else '{"verdict": 1, "feedback": "ok"}'
        self.rewrite = rewrite if rewrite is not None else "改写后的问题是什么？"
        self.verify = verify if verify is not None else RD_ANSWER
        self.equiv = equiv if equiv is not None else '{"verdict": 1, "reason": "一致"}'
        self.calls: list[dict] = []

    def _content(self, system: str, body: dict) -> str:
        user = body["messages"][-1]["content"]
        if system == prompts.GEN_SYSTEM:
            items = self.gen(user) if callable(self.gen) else self.gen
            return items if isinstance(items, str) else json.dumps({"items": items})
        for marker, value in (
            (prompts.CRITIC_SYSTEM, self.critic),
            (prompts.REWRITE_SYSTEM, self.rewrite),
            (prompts.VERIFY_SYSTEM, self.verify),
            (prompts.EQUIV_SYSTEM, self.equiv),
        ):
            if system == marker:
                return value(user) if callable(value) else value
        raise AssertionError(f"未知角色的 system prompt：{system[:40]}")

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(body)
        content = self._content(body["messages"][0]["content"], body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
            },
        )

    def role_calls(self, system: str) -> list[dict]:
        return [c for c in self.calls if c["messages"][0]["content"] == system]


def _client(tmp_path, llm: FakeLLM, **kwargs) -> ChatClient:
    defaults = dict(
        base_url="https://fake.test/v1",
        model="fake-model",
        api_key_env="RAGD_GENQA_KEY",
        cache_dir=str(tmp_path / "cache"),
        transport=httpx.MockTransport(llm.handler),
    )
    defaults.update(kwargs)
    return ChatClient(**defaults)


def _generator(tmp_path, llm: FakeLLM, **kwargs) -> QAGenerator:
    defaults = dict(
        base_url="https://fake.test/v1",
        model="gen-model",
        api_key_env="RAGD_GENQA_KEY",
        cache_dir=str(tmp_path / "cache"),
        transport=httpx.MockTransport(llm.handler),
    )
    defaults.update(kwargs)
    return QAGenerator(**defaults)


def _messages(system: str, user: str = "q") -> list[dict[str, str]]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _window(main_page: int = 2) -> Window:
    return Window(
        doc_id="annual.pdf",
        main_page=main_page,
        main_text=PAGES[main_page],
        ctx_before=PAGES.get(main_page - 1, "")[-300:],
        ctx_after=PAGES.get(main_page + 1, "")[:300],
        window_pages=sorted(PAGES),
    )


def _doc(pages: dict[int, str] | None = None, doc_id: str = "annual.pdf") -> Document:
    pages = pages or PAGES
    return Document(
        doc_id=doc_id,
        source_path=f"/tmp/{doc_id}",
        pages=[Page(page_no=no, text=text) for no, text in sorted(pages.items())],
    )


@pytest.fixture(autouse=True)
def _fake_key(monkeypatch):
    monkeypatch.setenv("RAGD_GENQA_KEY", "sk-test")


class TestNormalization:
    def test_norm_removes_soft_wrap_and_punctuation(self):
        """PDF 的软换行、全角空格、中英标点都只是排版差异，不该影响引文匹配。"""
        assert norm_for_match("研发费用占\n营业收入") == norm_for_match("研发费用占营业收入")
        assert norm_for_match("同比增长　18.3％") == norm_for_match("同比增长18.3%")

    def test_extract_numbers_strips_separators_but_keeps_percent(self):
        """千分位是排版、百分号是语义：12.4 与 12.4% 在财报里是两个不同的事实。"""
        assert extract_numbers("研发人员共 1,240 人") == {"1240"}
        assert extract_numbers("同比增长 12.4%，收入 28.76 亿元") == {"12.4%", "28.76"}

    def test_char_lcs_f1_separates_paraphrase_from_unrelated(self):
        """去重阈值全靠这个函数：近义问句 0.65–0.77、无关问句 ≈0.1（设计文档 §2.5.3 实测）。"""
        near = char_lcs_f1(
            "公司研发人员有多少人，占员工总数的比例是多少？",
            "公司的研发人员数量及其占全体员工的比重是多少？",
        )
        unrelated = char_lcs_f1(
            "2024 年公司研发费用同比增长多少？", "StreamCore 单节点吞吐量是多少？"
        )
        assert 0.6 <= near < 0.8
        assert unrelated < 0.3

    def test_is_refusal_matches_shared_wording(self):
        """拒答判定只有一处定义：round-trip 与不可回答题共用同一个标记表。"""
        assert is_refusal("无法回答")
        assert is_refusal(prompts.REFUSAL_ANSWER)
        assert not is_refusal("同比增长 18.3%")


class TestLocateQuote:
    """引文回查是幻觉过滤与 evidence 来源同一个信号的两个用途，六种真实变形都要命中。"""

    @pytest.mark.parametrize(
        "quote",
        [
            RD_QUOTE,
            "研发费用占\n营业收入的比例为 15.9%",  # 跨软换行
            "公司研发费用为　4.56　亿元，同比增长　18.3％",  # 全角空格与全角百分号
            "公司研发人员共1,240人,占员工总数的31.5%",  # CJK 间空格丢失 + 半角逗号
        ],
    )
    def test_real_variants_hit_the_right_page(self, quote):
        assert locate_quote(quote, PAGES) == ([2], 1.0)

    def test_paraphrased_quote_is_rejected(self):
        """改写过的引文必须拒：它是「模型在编」与「模型在抄」的分界线。"""
        pages, cover = locate_quote("研发费用同比增长了 18.3 个百分点", PAGES)
        assert pages == []
        assert cover < 0.9

    def test_short_quote_is_rejected(self):
        """短引文会误命中多页（「同比增长」在年报里到处都是），宁可漏检。"""
        assert locate_quote("同比增长", PAGES) == ([], 0.0)

    def test_cross_page_quote_returns_both_pages(self):
        """表格跨页时这条分支会真实触发，不测就是个安静的 bug。"""
        quote = "员工总数 3,935 人。\n第三节 研发投入情况"
        assert locate_quote(quote, PAGES) == ([1, 2], 1.0)

    def test_hallucinated_quote_returns_best_cover(self):
        """失败也要带回最好的覆盖率：报告里靠它区分「改写」和「凭空编」。"""
        pages, cover = locate_quote("公司在纳斯达克上市并发行了美国存托凭证", PAGES)
        assert pages == []
        assert 0.0 <= cover < 0.9


class TestDeriveEvidence:
    def test_evidence_comes_from_quote_not_from_fed_page(self):
        """核心断言：喂的是 p2 的窗口，引文出自 p1，evidence 就必须是 p1。

        SPEC §1.2 的「evidence 免费获得」是假定；反推之后它才是可验证的事实。
        """
        cand = _cand(evidence_quotes=["注册资本 12.8 亿元"], main_page=2)
        evidences, verdict = derive_evidence(cand, PAGES)
        assert verdict.passed
        assert evidences == [Evidence(doc="annual.pdf", page=1)]

    def test_any_unlocatable_quote_rejects_whole_item(self):
        """留下半条证据链会产出 gold 不完整的题——那比丢掉这道题贵得多。"""
        cand = _cand(evidence_quotes=[RD_QUOTE, "公司已在纳斯达克成功上市并发行存托凭证"])
        evidences, verdict = derive_evidence(cand, PAGES)
        assert evidences == []
        assert verdict.reason == RejectReason.QUOTE_NOT_FOUND
        assert len(verdict.covers) == 2  # 覆盖率逐条保留，供人工审计

    def test_multiple_quotes_merge_into_page_set(self):
        cand = _cand(evidence_quotes=[RD_QUOTE, "研发人员共 1,240 人"])
        evidences, verdict = derive_evidence(cand, PAGES)
        assert verdict.passed
        assert evidences == [Evidence(doc="annual.pdf", page=2)]


class TestRuleFilters:
    def test_reference_words_are_rejected(self):
        """「表中第二行的数值是多少」测的是运气不是检索质量。"""
        for question in ("表中第二行的数值是多少？", "上述文件的有效期到什么时候？"):
            verdict = check_self_contained(_cand(question=question))
            assert not verdict.passed
            assert verdict.reason == RejectReason.NOT_SELF_CONTAINED

    def test_normal_questions_pass_self_contained(self):
        assert check_self_contained(_cand()).passed

    def test_answer_leakage_uses_number_difference_not_intersection(self):
        """交集写法会误杀两道正常题（问题含 2025 / P99），差集写法零误报。"""
        assert check_answer_leakage(
            _cand(
                question="2025 年度专精特新补贴的申报窗口是什么时间？",
                reference_answer="2025 年 7 月 1 日至 2025 年 9 月 30 日",
            )
        ).passed
        assert check_answer_leakage(
            _cand(
                question="StreamCore 单节点吞吐量和 P99 查询延迟分别是多少？",
                reference_answer="单节点吞吐 12,000 QPS，P99 查询延迟 45ms",
            )
        ).passed

    def test_answer_leakage_caught_by_both_criteria(self):
        verdict = check_answer_leakage(
            _cand(
                question="营业收入 28.76 亿元同比增长 12.4%，增长率是多少？",
                reference_answer="同比增长 12.4%",
            )
        )
        assert not verdict.passed
        assert verdict.reason == RejectReason.ANSWER_LEAKED

    def test_question_giving_other_facts_is_not_leakage(self):
        """问题里给的是**别的**事实（用增速问金额），这是正常出题不是泄漏。"""
        assert check_answer_leakage(
            _cand(question="公司研发费用同比增长 18.3%，对应金额是多少？", reference_answer="4.56 亿元")
        ).passed

    def test_negation_kind_gets_a_looser_ngram_threshold(self):
        """negation 题的答案往往就是原文列举项，用统一阈值会被大批误杀。

        这条样本的 3gram 覆盖率是 0.83，正好落在 0.8（默认）与 0.9（negation）之间。
        """
        question = "哪些情形不属于可以申报智能化改造补贴的范围？"
        answer = "不属于可以申报智能化改造补贴的范围的情形"
        assert not check_answer_leakage(_cand(question=question, reference_answer=answer)).passed
        assert check_answer_leakage(
            _cand(question=question, reference_answer=answer, question_kind="negation")
        ).passed

    def test_shallow_copy_only_rejected_at_difficulty_one(self):
        """抄写题是限流不是禁止：简单事实题也要有，只是不能全是。"""
        copy_cand = dict(
            question="华星智能 2024 年度的研发费用规模与增速如何？",
            reference_answer="公司研发费用为 4.56 亿元，同比增长",
            evidence_quotes=[RD_QUOTE],
        )
        assert not check_shallow(_cand(**copy_cand, difficulty=1)).passed
        assert check_shallow(_cand(**copy_cand, difficulty=2)).passed

    def test_numeric_grounding_rejects_invented_numbers(self):
        verdict = check_numeric_grounding(_cand(reference_answer="同比增长 25.7%"), RD_QUOTE)
        assert not verdict.passed
        assert verdict.reason == RejectReason.NUMBER_UNGROUNDED

    def test_numeric_grounding_exempts_derived_kinds(self):
        """numeric/aggregate 的答案是算出来的，原文没有那个数——这是最容易写错的一处。

        豁免是「至少一个数字有锚点」而不是「完全不查」：全部数字都与引文无交集时仍然拒，
        这是刻意保守的边界——纯推算且不复述任何原文数字的答案会被误杀，代价换的是
        「模型凭空造一组数」不会溜进基准。
        """
        cand = _cand(reference_answer="研发费用由 3.85 亿元增至 4.56 亿元", question_kind="numeric")
        assert check_numeric_grounding(cand, RD_QUOTE).passed
        assert not check_numeric_grounding(
            _cand(reference_answer="共计 88 家子公司", question_kind="numeric"), RD_QUOTE
        ).passed

    def test_apply_rule_filters_short_circuits_in_cost_order(self):
        """规则层是 0 元的一级，必须在任何调用之前拿到第一个失败原因。"""
        verdict = apply_rule_filters(_cand(question="表中第二行同比增长 18.3% 是多少？"))
        assert verdict.reason == RejectReason.NOT_SELF_CONTAINED


class TestDedup:
    def test_same_page_threshold_is_stricter_than_cross_page(self):
        """同页出两道措辞不同的同题是最刺眼的失败，所以同页 0.65 / 跨页 0.75。"""
        assert DEDUP_SAME_PAGE < DEDUP_CROSS_PAGE
        pair = (
            "公司研发人员有多少人，占员工总数的比例是多少？",
            "公司的研发人员数量及其占全体员工的比重是多少？",
        )
        same_page = [_cand(question=pair[0], main_page=2), _cand(question=pair[1], main_page=2)]
        cross_page = [_cand(question=pair[0], main_page=2), _cand(question=pair[1], main_page=5)]
        assert len(dedup(same_page)[0]) == 1
        assert len(dedup(cross_page)[0]) == 2  # 0.65 落在两个阈值之间

    def test_close_paraphrase_rejected_even_across_pages(self):
        kept, rejected = dedup(
            [
                _cand(question="2024 年公司研发费用同比增长多少？", main_page=2),
                _cand(question="公司 2024 年度研发费用的同比增速是多少？", main_page=7),
            ]
        )
        assert len(kept) == 1
        assert rejected[0][1].reason == RejectReason.DUPLICATE

    def test_unrelated_questions_survive(self):
        cands = [
            _cand(question="2024 年公司研发费用同比增长多少？"),
            _cand(question="StreamCore 单节点吞吐量是多少？"),
        ]
        assert len(dedup(cands)[0]) == 2

    def test_kept_seeds_cross_batch_dedup(self):
        prior = [_cand(question="2024 年公司研发费用同比增长多少？")]
        fresh, rejected = dedup(
            [_cand(question="公司 2024 年度研发费用的同比增速是多少？", main_page=9)], kept=prior
        )
        assert fresh == [] and len(rejected) == 1


class TestPageType:
    def test_scan_threshold_follows_mineru(self):
        """扫描页 get_text 返回空串，阈值沿用 MinerU 的 CHARS_THRESHOLD=50。"""
        assert rule_page_type(page_signals("")) == ("scan", 0.98)
        assert rule_page_type(page_signals("第 3 页")) == ("scan", 0.98)

    def test_formula_signal_is_weak_but_present(self):
        signals = page_signals("设总量 ∑x ≤ ∫f(x)dx，" + "推导过程见下文所述内容。" * 6)
        label, confidence = rule_page_type(signals)
        assert label == "formula"
        assert confidence < 0.9  # 弱信号：字体名信号才强，纯文本层拿不到

    def test_plain_text_page_leaves_rule_undecided(self):
        """规则说不了就返回 None，绝不假装是 text——否则模型那一票永远用不上。"""
        assert rule_page_type(page_signals(PAGE2)) == (None, 0.0)

    def test_table_needs_vector_lines_not_text_alignment(self):
        """空格对齐的表在 find_tables(lines) 下是 0 张表（examples 16/16 页实测），
        所以纯文本路径不敢定 table；有线框信号时才定。"""
        text_table = page_signals("项目    2024 年度    2023 年度\n营业收入   28.76   25.59\n" * 3)
        assert text_table.aligned_rows >= 3  # 只当人工复核的排序提示
        assert rule_page_type(text_table)[0] is None
        assert rule_page_type(PageSignals(n_chars=500, table_rows_from_lines=4)) == ("table", 0.80)

    def test_merge_priority(self):
        """冲突优先级写死在 merge_page_type 的 docstring 里，这里逐条钉住。"""
        assert merge_page_type(("scan", 0.98), "table") == ("scan", "rule", 0.98)
        assert merge_page_type((None, 0.0), "scan") == ("text", "model", 0.6)
        assert merge_page_type((None, 0.0), "table") == ("table", "model", 0.6)
        assert merge_page_type((None, 0.0), None) == ("text", "model", 0.6)
        assert merge_page_type(("table", 0.8), "table")[:2] == ("table", "both")
        assert merge_page_type(("table", 0.8), "text") == ("table", "rule", 0.8)


class TestWindowsAndQuota:
    def test_window_context_is_page_boundary_slices(self):
        """跨页断裂总发生在页边界上，所以取前页尾部 / 后页首部而不是各取一半。"""
        windows = plan_windows(_doc())
        assert [w.main_page for w in windows] == [1, 2]
        assert windows[1].ctx_before == PAGE1[-300:]
        assert windows[1].ctx_after == ""
        assert windows[1].window_pages == [1, 2]

    def test_skip_pages_are_not_main_but_still_context(self):
        windows = plan_windows(_doc(), skip_pages=[1])
        assert [w.main_page for w in windows] == [2]
        assert windows[0].ctx_before == PAGE1[-300:]

    def test_quota_is_deterministic_and_complete(self):
        """同一批文档必须得到同一份配额计划——不依赖 Python RNG 的任何实现细节。"""
        windows = [("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 1)]
        first = plan_quota(windows, GenQAQuota(), k=3)
        second = plan_quota(windows, GenQAQuota(), k=3)
        assert [s.model_dump() for s in first] == [s.model_dump() for s in second]
        assert len(first) == 9

    def test_quota_rotates_instead_of_blocking(self):
        """直接展开成 [fact]*n 会让前几个窗口全是 fact，等于第一份文档只出一种题。"""
        slots = plan_quota([("a.pdf", i) for i in range(1, 11)], GenQAQuota(), k=1)
        assert len({s.question_kind for s in slots[:4]}) > 1

    def test_empty_window_list_gives_empty_quota(self):
        assert plan_quota([], GenQAQuota(), k=3) == []


class TestQid:
    def test_qid_is_stable_against_question_edits(self):
        """SPEC §6 要人工逐条筛改；qid 若随文本变，历史 RunRecord.qid 全部对不上。"""
        assert make_qid("annual-report", 47, 1) == "annual-report-p0047-01"
        assert doc_slug("sample_annual_report.pdf") == "sample-annual-report"

    def test_all_chinese_filename_falls_back_to_hash(self):
        slug = doc_slug("年报节选.pdf")
        assert slug and slug.isalnum()

    def test_colliding_slugs_all_get_suffix(self):
        """后来者才加后缀会让 slug 取决于处理顺序，换个顺序跑一遍 qid 就变了。"""
        mapping = doc_slugs(["Sample Report.pdf", "sample_report.pdf", "other.pdf"])
        assert mapping["other.pdf"] == "other"
        assert mapping["Sample Report.pdf"] != mapping["sample_report.pdf"]
        colliding = [v for k, v in mapping.items() if k != "other.pdf"]
        assert all(value.startswith("sample-report-") for value in colliding)


class TestChatClient:
    def test_cache_hit_skips_request_but_keeps_token_counts(self, tmp_path):
        """缓存命中要回填冷启动 token 并置 requests=0，否则重跑时成本表一片 0。"""
        llm = FakeLLM()
        client = _client(tmp_path, llm)
        messages = _messages(prompts.CRITIC_SYSTEM)
        def call():
            return client.complete(messages, namespace="genqa_critic", prompt_version="v1")

        first, live = asyncio.run(call())
        again, cached = asyncio.run(call())
        assert again == first
        assert len(llm.calls) == 1
        assert (cached.prompt_tokens, cached.requests) == (120, 0)
        assert live.requests == 1

    def test_prompt_version_is_part_of_the_key(self, tmp_path):
        """prompt 一改必须自动失效——否则旧缓存会被当成新 prompt 的结果读回来。"""
        llm = FakeLLM()
        client = _client(tmp_path, llm)
        messages = _messages(prompts.CRITIC_SYSTEM)
        asyncio.run(client.complete(messages, namespace="genqa_critic", prompt_version="v1"))
        asyncio.run(client.complete(messages, namespace="genqa_critic", prompt_version="v2"))
        assert len(llm.calls) == 2

    def test_empty_content_is_not_cached(self, tmp_path):
        """DeepSeek 的 JSON 模式偶发返回空 content，写进缓存就永久缓存住一个空结果。"""
        calls: list = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": ""}}], "usage": {}}
            )

        client = ChatClient(
            "https://fake.test/v1",
            "m",
            "RAGD_GENQA_KEY",
            cache_dir=str(tmp_path / "cache"),
            transport=httpx.MockTransport(handler),
        )
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        for _ in range(2):
            with pytest.raises(ApiError, match="响应为空"):
                asyncio.run(client.complete(messages, namespace="genqa", prompt_version="v1"))
        assert len(calls) == 2  # 第二次仍然发了请求，说明空结果没被缓存

    def test_json_mode_is_opt_in(self, tmp_path):
        """SiliconFlow 的文档没有列出 json_object，默认不发 response_format。"""
        llm = FakeLLM()
        messages = _messages(prompts.CRITIC_SYSTEM)
        asyncio.run(_client(tmp_path, llm).complete(messages, namespace="n", prompt_version="v1"))
        assert "response_format" not in llm.calls[0]
        json_client = _client(tmp_path, llm, json_mode=True)
        asyncio.run(json_client.complete(messages, namespace="n2", prompt_version="v1"))
        assert llm.calls[1]["response_format"] == {"type": "json_object"}


class TestGeneration:
    def test_prompt_carries_quota_and_marks_context_as_reference_only(self, tmp_path):
        llm = FakeLLM()
        generator = _generator(tmp_path, llm)
        messages = generator.build_messages(
            _window(2), k=3, quota=plan_quota([("annual.pdf", 2)], GenQAQuota(), k=3)
        )
        user = messages[1]["content"]
        assert messages[0]["content"] == prompts.GEN_SYSTEM
        assert "本轮配额" in user and "请命制 3 条" in user
        assert "出题区" in user and "参考区" in user
        assert PAGE1[-50:] in user  # 邻页参考区确实喂进去了
        assert "【《annual.pdf》第 2 页】" in user

    def test_context_block_reuses_shared_renderer(self, tmp_path):
        """参考区复用 core.context 的资料块格式，避免项目里出现第二套出处写法。"""
        user = _generator(tmp_path, FakeLLM()).build_messages(_window(2), k=1)[1]["content"]
        assert "[1] 《annual.pdf》第 1 页：" in user

    def test_parses_items_and_fills_code_side_fields(self, tmp_path):
        llm = FakeLLM(gen=[_gen_item(), _gen_item(question="公司注册资本是多少？")])
        cands, usage, parse_errors = asyncio.run(
            _generator(tmp_path, llm).generate_window(_window(2), k=2)
        )
        assert parse_errors == 0
        assert [c.main_page for c in cands] == [2, 2]
        assert cands[0].doc_id == "annual.pdf" and cands[0].window_pages == [1, 2]
        assert usage.prompt_tokens == 120

    def test_json_fenced_response_is_tolerated(self, tmp_path):
        """SiliconFlow 不保证服务端强制结构，外层被包 ```json 是最常见的形态。"""
        payload = "```json\n" + json.dumps({"items": [_gen_item()]}) + "\n```"
        llm = FakeLLM(gen=payload)
        cands, _, _ = asyncio.run(_generator(tmp_path, llm).generate_window(_window(2), k=1))
        assert len(cands) == 1

    def test_bad_item_is_dropped_alone(self, tmp_path):
        """一次调用出 3 条，为一条缺字段的丢掉另外两条是纯浪费。"""
        llm = FakeLLM(gen=[_gen_item(), {"question": "缺答案"}, _gen_item(question_kind="不存在的类型")])
        cands, _, parse_errors = asyncio.run(
            _generator(tmp_path, llm).generate_window(_window(2), k=3)
        )
        assert len(cands) == 1 and parse_errors == 2

    def test_non_json_response_raises_for_caller_to_isolate(self, tmp_path):
        llm = FakeLLM(gen="服务器开小差了")
        with pytest.raises(ValueError):
            asyncio.run(_generator(tmp_path, llm).generate_window(_window(2), k=1))

    def test_extract_json_object_rejects_non_object(self):
        with pytest.raises(ValueError):
            extract_json_object("[1, 2, 3]")


class TestCritic:
    def test_pass_through_when_verdict_is_one(self, tmp_path):
        llm = FakeLLM()
        cand = _cand()
        revised, verdict, usage = asyncio.run(critic_gate(cand, PAGE2, _client(tmp_path, llm)))
        assert revised is cand and verdict.passed
        assert usage["critic"].requests == 1

    def test_rewrite_once_then_accept(self, tmp_path):
        """RAGAS 的 max_tries=5 且会往上游多取 node——那会破坏 evidence 的页语义。"""
        verdicts = iter(['{"verdict": 0, "feedback": "缺主体"}', '{"verdict": 1, "feedback": "ok"}'])
        llm = FakeLLM(
            critic=lambda user: next(verdicts),
            rewrite="华星智能 2024 年度的研发费用增速是多少？",
        )
        revised, verdict, usage = asyncio.run(
            critic_gate(_cand(question="研发费用增长多少？"), PAGE2, _client(tmp_path, llm))
        )
        assert verdict.passed
        assert revised is not None and revised.question == "华星智能 2024 年度的研发费用增速是多少？"
        assert usage["rewrite"].requests == 1

    def test_rewrite_must_rerun_rule_filters(self, tmp_path):
        """重写最省事的做法就是把答案抄进问题——不重跑规则层就会放行一条泄漏题。"""
        llm = FakeLLM(
            critic='{"verdict": 0, "feedback": "缺主体"}',
            rewrite="华星智能 2024 年度研发费用同比增长 18.3% 是多少？",
        )
        revised, verdict, _ = asyncio.run(
            critic_gate(_cand(question="研发费用增长多少？"), PAGE2, _client(tmp_path, llm))
        )
        assert revised is None
        assert verdict.reason == RejectReason.ANSWER_LEAKED

    def test_two_failures_drop_the_candidate(self, tmp_path):
        llm = FakeLLM(critic='{"verdict": 0, "feedback": "仍不自足"}', rewrite="还是不自足的问题？")
        revised, verdict, _ = asyncio.run(critic_gate(_cand(), PAGE2, _client(tmp_path, llm)))
        assert revised is None and verdict.reason == RejectReason.LLM_UNCLEAR

    def test_unparseable_critic_response_fails_closed(self, tmp_path):
        """候选过剩，宁可丢一条好题也不要因为解析抖动放行一条指代不清的题。"""
        llm = FakeLLM(critic="我觉得还行吧")
        revised, verdict, _ = asyncio.run(critic_gate(_cand(), PAGE2, _client(tmp_path, llm)))
        assert revised is None and verdict.reason == RejectReason.LLM_UNCLEAR


class TestRoundTrip:
    def test_answer_back_never_sees_the_reference_answer(self, tmp_path):
        """G13 用类型签名固化：prompt 一旦带上参考答案，验证就退化成「你同意吗」。"""
        verify_params = list(inspect.signature(build_verify_messages).parameters)
        assert verify_params == ["question", "page_text"]
        assert "reference_answer" not in inspect.signature(RoundTripValidator.verify).parameters

        llm = FakeLLM(verify=RD_ANSWER)
        validator = RoundTripValidator(_client(tmp_path, llm), _client(tmp_path, llm))
        marked = _cand(reference_answer=f"{RD_ANSWER}（参考答案标记 ZZZ）")
        asyncio.run(validator.verify(marked, PAGE2))
        verify_user = llm.role_calls(prompts.VERIFY_SYSTEM)[0]["messages"][1]["content"]
        # 逐字锁死：答题这一步的 user 消息只由「原文 + 问题」两块拼成，多一个字都不行
        assert verify_user == prompts.VERIFY_USER.format(page_text=PAGE2, question=RD_QUESTION)
        assert "ZZZ" not in verify_user

    def test_cheap_equivalence_short_circuits_the_second_call(self, tmp_path):
        """短路把等价判定的实际调用量压到 30% 以下，这是 round-trip 成本可接受的前提。"""
        llm = FakeLLM(verify=RD_ANSWER)
        validator = RoundTripValidator(_client(tmp_path, llm), _client(tmp_path, llm))
        verdict, usage = asyncio.run(validator.verify(_cand(), PAGE2))
        assert verdict.passed
        assert llm.role_calls(prompts.EQUIV_SYSTEM) == []
        assert "equiv" not in usage

    def test_refusal_rejects_without_paying_for_equivalence(self, tmp_path):
        """独立模型读着原文都答不出，这题要么不自足要么答案不在页内。"""
        llm = FakeLLM(verify="无法回答")
        validator = RoundTripValidator(_client(tmp_path, llm), _client(tmp_path, llm))
        verdict, _ = asyncio.run(validator.verify(_cand(), PAGE2))
        assert not verdict.passed and verdict.reason == RejectReason.ROUNDTRIP_MISMATCH
        assert llm.role_calls(prompts.EQUIV_SYSTEM) == []

    def test_llm_equivalence_decides_the_undecidable(self, tmp_path):
        llm = FakeLLM(verify="研发投入增速为百分之十八点三", equiv='{"verdict": 1, "reason": "同一事实"}')
        validator = RoundTripValidator(_client(tmp_path, llm), _client(tmp_path, llm))
        verdict, usage = asyncio.run(validator.verify(_cand(), PAGE2))
        assert verdict.passed and usage["equiv"].requests == 1

    def test_mismatch_is_rejected(self, tmp_path):
        llm = FakeLLM(verify="同比增长 25.7%", equiv='{"verdict": 0, "reason": "数字不同"}')
        validator = RoundTripValidator(_client(tmp_path, llm), _client(tmp_path, llm))
        verdict, _ = asyncio.run(validator.verify(_cand(), PAGE2))
        assert not verdict.passed and verdict.reason == RejectReason.ROUNDTRIP_MISMATCH
        assert "25.7%" in verdict.detail  # 人工复核阶段直接看差异

    def test_unanswerable_flips_the_criterion(self, tmp_path):
        """答出内容说明这题其实可回答——那是错标，不是难题。"""
        answering = FakeLLM(verify="毛利率为 42.1%")
        refusing = FakeLLM(verify=prompts.REFUSAL_ANSWER)
        for index, (llm, expected) in enumerate(((answering, False), (refusing, True))):
            # 两轮必须用不同的缓存目录：同一份 (messages, namespace, prompt_version)
            # 命中缓存就拿不到第二个假服务端的回答了
            cache = str(tmp_path / f"cache{index}")
            validator = RoundTripValidator(
                _client(tmp_path, llm, cache_dir=cache), _client(tmp_path, llm, cache_dir=cache)
            )
            verdict, _ = asyncio.run(
                validator.verify(_cand(answerable=False), PAGE2, expect_unanswerable=True)
            )
            assert verdict.passed is expected

    def test_cheap_equivalence_never_decides_alone_without_numbers(self):
        """没有数字的中文答案字面相似度不足以判等价，只能交给 LLM。"""
        assert cheap_equivalence("适用于规模以上工业企业", "适用于规模以上的工业企业") is None
        assert cheap_equivalence("同比增长 18.3%", "研发费用同比增长 18.3%") is True
        # 数字相同但量纲/主体缺失时也不敢自己拍板，交给 LLM——放行错题比多花一次调用贵
        assert cheap_equivalence("研发费用为 4.56 亿元", "4.56") is None


class TestSynthesize:
    """端到端编排：全部离线，一个 MockTransport 服务四个角色。"""

    def _run(
        self, tmp_path, llm, *, doc=None, options=None, existing_qids=(), existing_questions=()
    ):
        client = _client(tmp_path, llm)
        return asyncio.run(
            synthesize(
                [doc or _doc()],
                generator=_generator(tmp_path, llm),
                critic=client,
                verifier=client,
                equiv=client,
                options=options or GenQAOptions(k=1),
                existing_qids=existing_qids,
                existing_questions=existing_questions,
            )
        )

    def test_end_to_end_produces_valid_queries(self, tmp_path):
        queries, report = self._run(tmp_path, FakeLLM())
        assert report.windows_planned == 2
        assert report.kept == len(queries) == 1  # 两窗口出同一条题，去重留一条
        query = queries[0]
        assert query.qid == "annual-p0001-01"
        assert query.meta["synthetic"] is True
        assert query.meta["type"] in {"text", "table", "scan", "formula"}
        assert query.evidence == [Evidence(doc="annual.pdf", page=2)]
        assert report.stage_pass["roundtrip"] >= 1
        assert report.prompt_versions["gen"] == prompts.PROMPT_VERSION

    def test_evidence_page_follows_the_quote_across_the_window(self, tmp_path):
        """窗口喂了 p1+p2，引文出自 p1，evidence 就是 p1——页对齐语义不被窗口污染。"""
        llm = FakeLLM(
            gen=lambda user: [
                _gen_item(
                    question="华星智能的注册资本是多少？",
                    reference_answer="12.8 亿元",
                    evidence_quotes=["注册资本 12.8 亿元，"],
                )
            ]
        )
        queries, _ = self._run(tmp_path, llm)
        assert queries[0].evidence == [Evidence(doc="annual.pdf", page=1)]

    def test_blank_and_short_pages_are_skipped_not_crashed(self, tmp_path):
        """扫描页 get_text 是空串、目录页只有几十个字——跳过并计数，绝不硬报错。

        两级阈值分工不同：<50 字判扫描页（沿用 MinerU），50–80 字判「有文字但出不了题」。
        """
        doc = _doc({1: "", 2: SHORT_PAGE, 3: PAGE2})
        queries, report = self._run(tmp_path, FakeLLM(), doc=doc)
        assert report.skipped_scan_pages == [("annual.pdf", 1)]
        assert report.skipped_short_pages == [("annual.pdf", 2)]
        assert report.windows_planned == 1
        assert len(queries) == 1

    def test_roundtrip_can_be_switched_off(self, tmp_path):
        """成本翻倍的一步必须可关；关掉时一次验证请求都不该发。"""
        llm = FakeLLM()
        queries, report = self._run(
            tmp_path, llm, options=GenQAOptions(k=1, use_roundtrip=False)
        )
        assert queries and "roundtrip" not in report.stage_in
        assert llm.role_calls(prompts.VERIFY_SYSTEM) == []

    def test_roundtrip_rejection_is_recorded_by_difficulty(self, tmp_path):
        """G15：round-trip 会系统性砍掉难题，不分层统计就看不见这个偏差。"""
        llm = FakeLLM(verify="无法回答")
        queries, report = self._run(tmp_path, llm)
        assert queries == []
        assert report.roundtrip_pass_by_difficulty == {2: 0.0}
        assert report.rejects[RejectReason.ROUNDTRIP_MISMATCH] == 2

    def test_missing_verifier_is_a_configuration_error(self, tmp_path):
        with pytest.raises(ValueError, match="verifier"):
            asyncio.run(
                synthesize(
                    [_doc()],
                    generator=_generator(tmp_path, FakeLLM()),
                    critic=_client(tmp_path, FakeLLM()),
                    options=GenQAOptions(k=1),
                )
            )

    def test_window_failure_is_isolated(self, tmp_path):
        """一轮 genqa 要跑几百个窗口，为一个窗口炸掉已经花掉的钱是不可接受的。"""
        llm = FakeLLM(
            gen=lambda user: "服务器开小差" if "第 1 页】" in user else [_gen_item()]
        )
        queries, report = self._run(tmp_path, llm)
        assert len(queries) == 1
        assert list(report.window_errors) == ["annual.pdf#p1"]
        assert report.rejects[RejectReason.WINDOW_ERROR] == 1

    def test_qid_is_reproducible_and_resume_freezes_it(self, tmp_path):
        """删掉一条题重跑一次就序号重排的话，人工筛改的成果全废（G18）。"""
        llm = FakeLLM(gen=_per_page_gen, verify=_per_page_verify)
        first, _ = self._run(tmp_path, llm)
        second, _ = self._run(tmp_path, llm)
        assert [q.qid for q in first] == ["annual-p0001-01", "annual-p0002-01"]
        assert [q.qid for q in second] == [q.qid for q in first]
        resumed, report = self._run(tmp_path, llm, existing_qids=[q.qid for q in first])
        assert resumed == []
        assert report.skipped_done_pages == [("annual.pdf", 1), ("annual.pdf", 2)]
        assert report.windows_planned == 0

    def test_existing_questions_block_cross_batch_duplicates(self, tmp_path):
        """只冻结页码不比题面的话，新增页很容易再出一道旧题的近义句。"""
        queries, report = self._run(
            tmp_path, FakeLLM(), existing_questions=["公司 2024 年度研发费用的同比增速是多少？"]
        )
        assert queries == []
        assert report.rejects[RejectReason.DUPLICATE] == 2

    def test_question_hash_tracks_manual_edits(self, tmp_path):
        """qid 稳定、内容哈希单独存：两个需求各由一个字段承担（G17）。"""
        queries, _ = self._run(tmp_path, FakeLLM())
        assert len(queries[0].meta["question_hash"]) == 12
        edited = queries[0].model_copy(update={"question": queries[0].question + "（改）"})
        assert edited.qid == queries[0].qid

    def test_report_prints_plan_versus_actual(self, tmp_path):
        """配额是愿望不是保证：偏差过大要调文档配比，不是硬压模型。"""
        _, report = self._run(tmp_path, FakeLLM())
        assert report.plan_dist and report.actual_dist
        assert report.actual_dist["kind:fact"] == 1.0
        assert report.usage["gen"].requests >= 1

    def test_output_round_trips_through_load_qa(self, tmp_path):
        """合成结果必须能被 core.schema.load_qa 原样读回，否则 run 命令根本用不了。"""
        queries, _ = self._run(tmp_path, FakeLLM())
        path = tmp_path / "qa.jsonl"
        write_qa_jsonl(path, queries)
        assert path.read_bytes().endswith(b"}\n")  # 显式 \n，不随平台变成 CRLF
        assert load_qa(path) == queries

    def test_unanswerable_generation_stays_off_by_default(self, tmp_path):
        """v1 默认关闭：模型很容易生成一个其实在别的页上有答案的「假不可回答题」。"""
        assert GenQAOptions().unanswerable_ratio == 0.0
        llm = FakeLLM(
            gen=[
                _gen_item(
                    question="华星智能 2024 年度的毛利率是多少？",
                    reference_answer="占位，会被强制改写",
                    evidence_quotes=[RD_QUOTE],
                )
            ],
            verify=prompts.REFUSAL_ANSWER,
        )
        queries, report = self._run(
            tmp_path, llm, options=GenQAOptions(k=1, unanswerable_ratio=1.0)
        )
        assert queries and all(q.reference_answer == prompts.REFUSAL_ANSWER for q in queries)
        # 不可回答题的 evidence 必须为空：检索层据此排除，端到端层仍评它是否正确拒答
        assert all(q.evidence == [] for q in queries)
        assert all(q.meta["answerable"] is False for q in queries)
        assert report.kept == len(queries)


class TestFilterVerdictContract:
    def test_verdict_carries_reason_and_audit_score(self):
        """通过的判定也要带分数：quote 覆盖率是「通过」之后的可信度，不能丢。"""
        _, verdict = derive_evidence(_cand(), PAGES)
        assert verdict.passed and verdict.covers == [1.0] and verdict.score == 1.0
        assert FilterVerdict(passed=True).reason is None
