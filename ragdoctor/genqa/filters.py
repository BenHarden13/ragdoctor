"""genqa 质量过滤流水线（设计见 docs/M2-genqa-and-report-design.md §2.3/§2.5）。

这一层全部是纯函数、零网络。两个理由：

1. 合成数据的质量下限由它决定，而每条阈值都是在极小样本上校准的（§2.5.2 用
   6 条真题 + 4 条构造坏题）。只有把判据写成可离线逐条断言的纯函数，阈值漂移才会
   在测试里立刻暴露，而不是表现成「合成数据好像变差了」这种没人能定位的现象。
2. 流水线顺序按**成本递增**写死：规则层（0 元）→ critic（1 次调用）→ round-trip
   （1–2 次调用）。规则层挡掉的 20–40% 垃圾必须挡在花钱之前。

`derive_evidence` 是本模块最重要的结构决定：它**既是幻觉过滤也是 evidence 的来源**。
SPEC §1.2 说「按页喂 LLM 所以 evidence 免费获得」——那只是个假定，模型完全可能引用
同窗口另一页甚至根本不存在的文字。把引文回查原文之后，evidence 才从假定变成可验证的
事实（实测：同窗口喂了 p2+p3，模型引用的「研发费用 4.56 亿元」被正确归到 p3）。

已知的精度/召回边界（写在这里免得后人以为是 bug）：
- 指代黑名单抓不住软指代（「该公司」「这项政策」），只能靠 critic 层兜底。
- 字级 3gram 对 <12 字的短问题方差大，必须与 `min_len` 长度门配合。
- 剔除标点会带来极低概率的误匹配，所以 quote 覆盖率必须保留进 meta 供审计，
  不能因为「反正命中了」就丢掉。
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from difflib import SequenceMatcher
from enum import StrEnum
from typing import Protocol, TypeVar

from pydantic import BaseModel, Field

from ragdoctor.core.schema import Evidence
from ragdoctor.genqa.prompts import REFUSAL_MARKERS

# 归一化后短于此长度的引文不做定位：「同比增长」在年报里到处都是，短 quote 会命中多页
MIN_QUOTE_CHARS = 8
# §2.5.3 实测：中文近义问题对落在 0.65–0.77，Self-Instruct 的单一 0.7 阈值正好落在
# 这条带的正中间（一半近义题会漏过去），所以拆成两个阈值。
DEDUP_SAME_PAGE = 0.65
DEDUP_CROSS_PAGE = 0.75
# negation 类题的答案往往就是原文列举项，用统一阈值会被大批误杀（§2.5.4）
NEGATION_NGRAM_COVER = 0.9
# 这两类的答案数字是算出来的、原文里没有，套默认判据会把正确的题全丢掉（G11）
DERIVED_NUMBER_KINDS = frozenset({"numeric", "aggregate"})


class RejectReason(StrEnum):
    QUOTE_NOT_FOUND = "quote_not_found"  # 幻觉：引文不在原文
    ANSWER_LEAKED = "answer_leaked"  # 问题里泄漏答案
    NOT_SELF_CONTAINED = "not_self_contained"  # 依赖原文指代
    SHALLOW_COPY = "shallow_copy"  # 抄写题
    NUMBER_UNGROUNDED = "number_ungrounded"  # 答案数字不在引文里
    DUPLICATE = "duplicate"
    LLM_UNCLEAR = "llm_unclear"  # critic 判定不自足
    ROUNDTRIP_MISMATCH = "roundtrip_mismatch"
    PARSE_ERROR = "parse_error"
    WINDOW_ERROR = "window_error"  # 整个窗口的调用失败，失败隔离后记这里


class FilterVerdict(BaseModel):
    """一级过滤的判定结果。detail 是给人看的原因，score/covers 是给审计用的原始分数。"""

    passed: bool
    reason: RejectReason | None = None
    detail: str = ""
    score: float | None = None
    covers: list[float] = Field(
        default_factory=list, description="逐条引文的定位覆盖率，通过也要保留（可信度分）"
    )


class Candidate(Protocol):
    """过滤器只依赖候选的这几个字段。

    写成 Protocol 而不是直接 import QACandidate，是为了让 filters 保持零依赖于生成侧
    （generate.py 依赖 filters，反向依赖会成环），同时测试可以用最小对象喂进来。
    """

    doc_id: str
    main_page: int
    question: str
    reference_answer: str
    evidence_quotes: list[str]
    question_kind: str
    difficulty: int


C = TypeVar("C", bound=Candidate)

_STRIP = re.compile(
    r"[\s　]+"  # 所有空白，含 PDF 软换行与全角空格
    r"|[，。、；：！？「」『』（）【】《》〈〉“”‘’…—·"  # 中文标点
    r",.;:!?\"'()\[\]{}<>/\\|~`@#$^&*+=_\-]"  # 英文标点
)
# 千分位与百分号都要留在 token 里：单位/百分号丢掉会让「12.4%」与「12.4」判成同一个数
_NUM_RE = re.compile(r"\d+(?:[,\d]*\d)?(?:\.\d+)?%?")
_REF_BLOCKLIST = re.compile(
    r"表中|图中|文中|上表|下表|上图|下图|上述|前述|本文|本表|本图|本条|本节|本报告"
    r"|该表|该图|该段|该条|以上|如下|如上|附件"
    r"|第[一二三四五六七八九十\d]+行|第[一二三四五六七八九十\d]+列"
)


def norm_for_match(text: str) -> str:
    """NFKC → 去掉所有空白（含 PDF 软换行）→ 剔除中英标点。

    为什么不能用 `str.find` 直接比：`page.get_text("text")` 对坐标排版的表格会输出
    「每个单元格一行」，模型引用表格行时几乎必然改变空白布局；全角/半角、软换行、
    CJK 间空格四种变形任何一种都能让裸子串匹配失败。
    """
    return _STRIP.sub("", unicodedata.normalize("NFKC", text))


def extract_numbers(text: str) -> set[str]:
    """提取数值 token（NFKC 后），去千分位，保留百分号。

    保留 `%` 是刻意的：泄漏判据比的是「同一个数是否已在问题里给出」，18.3 与 18.3%
    在中文财报语境下经常是两个不同的事实（金额 vs 增速）。
    """
    normalized = unicodedata.normalize("NFKC", text)
    return {m.group(0).replace(",", "") for m in _NUM_RE.finditer(normalized)}


def char_ngrams(text: str, n: int = 3) -> set[str]:
    """字级 n-gram（已归一化）。中文没有词边界，字级是最省事且稳定的粒度。"""
    normalized = norm_for_match(text)
    if len(normalized) < n:
        return {normalized} if normalized else set()
    return {normalized[i : i + n] for i in range(len(normalized) - n + 1)}


def char_lcs_f1(a: str, b: str) -> float:
    """字级最长公共子序列（按 difflib 匹配块之和）的 F1，作为中文版 ROUGE-L。

    Self-Instruct 用 ROUGE-L 做去重，但它按空格分词，中文上整句会变成一个 token。
    这里先做与定位同一套的归一化，避免「，」「,」这种纯排版差异影响相似度。
    """
    na, nb = norm_for_match(a), norm_for_match(b)
    if not na or not nb:
        return 0.0
    matcher = SequenceMatcher(None, na, nb, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    if matched == 0:
        return 0.0
    precision = matched / len(nb)
    recall = matched / len(na)
    return 2 * precision * recall / (precision + recall)


def is_refusal(text: str) -> bool:
    """答题模型是否表达了「答不出」。判据只在这一处，拒答题与 round-trip 共用。"""
    normalized = norm_for_match(text)
    return any(norm_for_match(marker) in normalized for marker in REFUSAL_MARKERS)


def locate_quote(
    quote: str, pages: Mapping[int, str], *, min_cover: float = 0.90
) -> tuple[list[int], float]:
    """把一条引文回查到窗口内的页码，返回 (命中页码列表, 覆盖率)。

    三级，顺序不能换：
    1) 归一化后精确子串 → 命中页（表格行同时出现在多页时可能多页），cover=1.0；
    2) 失败则用 difflib 最长公共块 / len(norm(quote)) 作覆盖率，≥ min_cover 才算命中——
       改写过的引文覆盖率通常只有 0.2–0.4，会被正确拒绝；
    3) 仍失败则把相邻两页归一化后拼接再试，命中返回两页（表格跨页时会真实触发）。

    归一化后长度 < MIN_QUOTE_CHARS 直接判失败：短引文的多页误命中比漏检更有害。
    失败时返回的覆盖率是最好的一页的分数，用来在报告里区分「模型在改写」和「模型在编」。
    """
    normalized_quote = norm_for_match(quote)
    if len(normalized_quote) < MIN_QUOTE_CHARS:
        return ([], 0.0)
    norm_pages = {page: norm_for_match(text) for page, text in pages.items()}

    exact = sorted(page for page, text in norm_pages.items() if normalized_quote in text)
    if exact:
        return (exact, 1.0)

    best_page: int | None = None
    best_cover = 0.0
    for page in sorted(norm_pages):
        text = norm_pages[page]
        if not text:
            continue
        matcher = SequenceMatcher(None, normalized_quote, text, autojunk=False)
        block = matcher.find_longest_match(0, len(normalized_quote), 0, len(text))
        cover = block.size / len(normalized_quote)
        if cover > best_cover:
            best_page, best_cover = page, cover
    if best_page is not None and best_cover >= min_cover:
        return ([best_page], best_cover)

    for page in sorted(norm_pages):
        nxt = page + 1
        if nxt in norm_pages and normalized_quote in norm_pages[page] + norm_pages[nxt]:
            return ([page, nxt], 1.0)
    return ([], best_cover)


def derive_evidence(
    cand: Candidate, pages: Mapping[int, str], *, min_cover: float = 0.90
) -> tuple[list[Evidence], FilterVerdict]:
    """逐条引文定位 → 去重合并成 evidence；任一条定位失败则整条 QA 拒绝。

    「任一失败即拒」而不是「保留能定位的那几条」：定位不到的引文说明模型至少编了一部分，
    而参考答案是由全部引文共同支撑的——留下半条证据链会产出一道 gold 不完整的题，
    那比丢掉这道题贵得多（检索指标会把正确检索判成 miss）。
    """
    evidences: list[Evidence] = []
    seen: set[Evidence] = set()
    covers: list[float] = []
    for quote in cand.evidence_quotes:
        hit_pages, cover = locate_quote(quote, pages, min_cover=min_cover)
        covers.append(round(cover, 4))
        if not hit_pages:
            return (
                [],
                FilterVerdict(
                    passed=False,
                    reason=RejectReason.QUOTE_NOT_FOUND,
                    detail=f"引文未能回查到原文（最高覆盖率 {cover:.2f}）：{quote[:40]}",
                    score=cover,
                    covers=covers,
                ),
            )
        for page in hit_pages:
            evidence = Evidence(doc=cand.doc_id, page=page)
            if evidence not in seen:
                seen.add(evidence)
                evidences.append(evidence)
    if not evidences:
        return (
            [],
            FilterVerdict(
                passed=False,
                reason=RejectReason.QUOTE_NOT_FOUND,
                detail="没有任何引文",
                covers=covers,
            ),
        )
    return (evidences, FilterVerdict(passed=True, score=min(covers), covers=covers))


def check_self_contained(cand: Candidate, *, min_len: int = 8) -> FilterVerdict:
    """问题是否脱离原文仍可独立回答：命中指代黑名单或过短即拒。

    「读者看不到任何原文」是评测题的硬要求——「表中第二行的数值是多少」这种题
    检索器根本无从下手，它测的是运气不是检索质量。
    """
    hit = _REF_BLOCKLIST.search(cand.question)
    if hit:
        return FilterVerdict(
            passed=False,
            reason=RejectReason.NOT_SELF_CONTAINED,
            detail=f"命中指代词「{hit.group(0)}」",
        )
    if len(norm_for_match(cand.question)) < min_len:
        return FilterVerdict(
            passed=False, reason=RejectReason.NOT_SELF_CONTAINED, detail="问题过短，主体不明"
        )
    return FilterVerdict(passed=True)


def check_answer_leakage(cand: Candidate, *, max_ngram_cover: float = 0.8) -> FilterVerdict:
    """问题里是否已经把答案说了。两条判据取或。

    (a) 数字判据必须写成**差集为空**（答案的所有数字都已在问题里给出），不能写成
        「有交集」：实测「2025 年度的申报窗口」（问题含 2025，答案含 2025 年 7 月 1 日）
        和「P99 延迟」（问题含 99，答案含 99）两道正常题会被交集写法误杀。
    (b) 字形判据：答案的 3gram 有 ≥80% 已出现在问题里。真题实测 0.04–0.40，
        泄漏题 1.00，阈值余量极大。negation 类的答案常常就是原文列举项，放宽到 0.9。
    """
    answer_numbers = extract_numbers(cand.reference_answer)
    question_numbers = extract_numbers(cand.question)
    if answer_numbers and not (answer_numbers - question_numbers):
        return FilterVerdict(
            passed=False,
            reason=RejectReason.ANSWER_LEAKED,
            detail=f"答案数字 {sorted(answer_numbers)} 已全部出现在问题中",
            score=1.0,
        )
    answer_grams = char_ngrams(cand.reference_answer)
    if answer_grams:
        cover = len(answer_grams & char_ngrams(cand.question)) / len(answer_grams)
        threshold = (
            NEGATION_NGRAM_COVER if cand.question_kind == "negation" else max_ngram_cover
        )
        if cover >= threshold:
            return FilterVerdict(
                passed=False,
                reason=RejectReason.ANSWER_LEAKED,
                detail=f"答案 3gram 覆盖率 {cover:.2f} ≥ {threshold}",
                score=cover,
            )
        return FilterVerdict(passed=True, score=cover)
    return FilterVerdict(passed=True)


def check_shallow(cand: Candidate, *, max_copy_f1: float = 0.85) -> FilterVerdict:
    """答案几乎就是引文原句、且模型自评难度 ≤1 → 抄写题。

    两个条件必须**同时**成立才拒：简单事实题本来就该有，只是不能全是抄写。所以这是
    限流而不是一律丢——真正防止「全是抄写题」的是配额（difficulty 权重）。
    """
    if cand.difficulty > 1:
        return FilterVerdict(passed=True)
    similarity = char_lcs_f1(cand.reference_answer, "".join(cand.evidence_quotes))
    if similarity >= max_copy_f1:
        return FilterVerdict(
            passed=False,
            reason=RejectReason.SHALLOW_COPY,
            detail=f"答案与引文相似度 {similarity:.2f}，且难度自评为 {cand.difficulty}",
            score=similarity,
        )
    return FilterVerdict(passed=True, score=similarity)


def check_numeric_grounding(cand: Candidate, quote_text: str) -> FilterVerdict:
    """答案里的数字能不能在引文里找到（幻觉数字的最后一道纯规则防线）。

    kind ∈ {numeric, aggregate} 时判据必须**放宽成「至少一个数字命中」**：这两类的答案
    是算出来的（增长率、合计、极值），结果那个数原文里根本没有——套默认判据会把这两类
    正确的题全部丢掉。这是整个过滤层最容易写错的一处。

    放宽到「至少一个」而不是「完全不查」是刻意保守：答案与引文一个数字都对不上时仍然拒，
    代价是「纯推算且不复述任何原文数字」的答案会被误杀，换来的是模型凭空造一组数不会
    溜进基准——合成数据里候选过剩，宁可少一道题。
    """
    answer_numbers = extract_numbers(cand.reference_answer)
    if not answer_numbers:
        return FilterVerdict(passed=True)
    quote_numbers = extract_numbers(quote_text)
    if cand.question_kind in DERIVED_NUMBER_KINDS:
        if answer_numbers & quote_numbers:
            return FilterVerdict(passed=True)
        return FilterVerdict(
            passed=False,
            reason=RejectReason.NUMBER_UNGROUNDED,
            detail=f"推算类答案的数字 {sorted(answer_numbers)} 与引文无任何交集",
        )
    missing = answer_numbers - quote_numbers
    if missing:
        return FilterVerdict(
            passed=False,
            reason=RejectReason.NUMBER_UNGROUNDED,
            detail=f"答案数字 {sorted(missing)} 不在引文中",
        )
    return FilterVerdict(passed=True)


RULE_FILTERS = (check_self_contained, check_answer_leakage, check_shallow)


def apply_rule_filters(cand: Candidate) -> FilterVerdict:
    """规则层总入口：短路返回第一个失败的判定。

    顺序即优先级：先判自足性（最便宜且最确定）→ 泄漏 → 抄写。critic 重写过的问题
    **必须重跑这一整套**，重写会重新引入答案泄漏。
    """
    for rule in RULE_FILTERS:
        verdict = rule(cand)
        if not verdict.passed:
            return verdict
    return FilterVerdict(passed=True)


def dedup(
    cands: Sequence[C],
    *,
    kept: Iterable[C] = (),
    same_page_threshold: float = DEDUP_SAME_PAGE,
    cross_page_threshold: float = DEDUP_CROSS_PAGE,
) -> tuple[list[C], list[tuple[C, FilterVerdict]]]:
    """近似去重：按字级 LCS-F1 两两比，同页/跨页两个阈值。

    同页从严（0.65）、跨页从宽（0.75）：同一页出两道措辞不同的同题是最刺眼的失败，
    而不同页/不同文档的相似问法往往真的是两道题（同一份年报每一节都在问「同比增长」）。
    `kept` 传入本批之前已保留的候选，用于跨批次（--resume）去重。
    """
    survivors: list[C] = list(kept)
    fresh: list[C] = []
    rejected: list[tuple[C, FilterVerdict]] = []
    for cand in cands:
        duplicate_of: C | None = None
        score = 0.0
        for other in survivors:
            threshold = (
                same_page_threshold if _same_page(cand, other) else cross_page_threshold
            )
            similarity = char_lcs_f1(cand.question, other.question)
            if similarity >= threshold:
                duplicate_of, score = other, similarity
                break
        if duplicate_of is None:
            survivors.append(cand)
            fresh.append(cand)
        else:
            rejected.append(
                (
                    cand,
                    FilterVerdict(
                        passed=False,
                        reason=RejectReason.DUPLICATE,
                        detail=f"与「{duplicate_of.question[:30]}」相似度 {score:.2f}",
                        score=score,
                    ),
                )
            )
    return (fresh, rejected)


def _same_page(a: Candidate, b: Candidate) -> bool:
    return a.doc_id == b.doc_id and a.main_page == b.main_page


def cheap_equivalence(reference: str, candidate: str, *, min_lcs: float = 0.6) -> bool | None:
    """round-trip 第二步的廉价判据：True=一致，None=不确定（才值得再花一次调用）。

    只在「数字集合完全相同」时才敢直接判一致——中文答案的表述自由度太高，
    单靠字面相似度判等价必然出假阳性，而假阳性会**放行**错题，比多花一次调用贵。
    没有任何数字的答案（如「适用于全部规模以上工业企业」）只能交给 LLM。
    """
    if is_refusal(candidate):
        return None
    reference_numbers = extract_numbers(reference)
    candidate_numbers = extract_numbers(candidate)
    if reference_numbers and reference_numbers == candidate_numbers:
        if char_lcs_f1(reference, candidate) >= min_lcs:
            return True
    return None
