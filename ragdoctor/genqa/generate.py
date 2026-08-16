"""genqa 合成主流程（设计见 docs/M2-genqa-and-report-design.md §2）。

数据流（每一步的产出都可单测）：

    Document → 页信号 → 窗口 + 配额 → LLM 生成候选
      → 规则层（0 元）→ evidence 反推（幻觉过滤 + evidence 来源，同一步）
      → 数值 grounding → critic（1 次调用）→ round-trip（1–2 次调用）
      → 去重 → meta.type 融合 → qid → Query + GenQAReport 漏斗表

三个必须先说清的口径：

1. **页码全项目 1-based**（core.schema 模块 docstring），窗口、evidence、qid 里的页码
   全部同一套；PyMuPDF 的 0-based 索引已在 parser 内转换完。
2. **evidence 是反推出来的，不是假定的**。SPEC §1.2 说「按页喂 LLM 所以 evidence
   免费获得」——模型完全可能引用同窗口的邻页，所以 evidence 由 `filters.derive_evidence`
   回查原文得到，回查不到整条丢弃。
3. **qid 不含问题文本哈希**（G16）。SPEC §6 的流程是「genqa 初生成 → 人工逐条筛改」，
   若 qid 随文本变，人工改一个字就会让历史 RunRecord.qid 全部对不上、badcase 无法跨轮
   追踪。qid = doc_slug + 主页页码 + 页内序号，人工润色文本时保持不变；内容哈希单独
   存进 `meta.question_hash` 承担「这条题被人改过吗」这个需求（G17）。

温度与版本：temperature=0.0（多样性由配额提供，不由采样提供），不使用 seed（DeepSeek 与
SiliconFlow 的请求体都没有这个参数）。可复现性绑定 DiskCache 而不是绑定参数——清空缓存
重跑不保证逐字节相同，原因是服务端批处理导致的非批不变性，与 temperature 无关。
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field

from ragdoctor.core.api import (
    ApiError,
    cached_usage,
    post_json,
    require_api_key,
    usage_from_response,
)
from ragdoctor.core.cache import DiskCache
from ragdoctor.core.context import render_context_blocks
from ragdoctor.core.schema import Chunk, Document, Evidence, Query, TokenUsage
from ragdoctor.genqa import prompts
from ragdoctor.genqa.filters import (
    FilterVerdict,
    RejectReason,
    apply_rule_filters,
    cheap_equivalence,
    check_numeric_grounding,
    check_self_contained,
    dedup,
    derive_evidence,
    is_refusal,
    norm_for_match,
)

QuestionKind = Literal[
    "fact", "numeric", "aggregate", "compare", "negation", "procedure", "definition"
]
PageType = Literal["text", "table", "scan", "formula"]

# 参考区取「前一页尾部 / 后一页首部」各 300 字，而不是各取一半：跨页断裂总发生在页边界上
CTX_CHARS = 300
# MinerU pdf_classify.py 的 CHARS_THRESHOLD=50：清洗后字符数低于此即判扫描页。
# 扫描页 get_text 返回空串，既没有正文可喂也没有原文可校验引文，只能跳过（G21）
SCAN_PAGE_CHARS = 50
# 有文字但极短的页（目录、封面、章节扉页）出不了 3 条互不重复的确定性事实，
# 硬喂只会逼模型编题。跳过而不是报错——一份 PDF 里这种页很正常
MIN_PAGE_CHARS = 80
# Unicode 数学符号密度。注意这是**弱信号**：LaTeX 的 Type1 数学字体常常没有 ToUnicode
# 映射，真公式页也可能一个数学字符都提取不出来（字体名信号更强，但纯文本层拿不到）
MATH_CHAR_RATIO = 0.005

_MATH_CHAR_RE = re.compile(r"[←-⇿∀-⋿⟀-⟯⨀-⫿Α-ω±×÷√∞]")
_ALIGNED_ROW_RE = re.compile(r"\S+(?: {2,}\S+){2,}")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


# --------------------------------------------------------------------------------------
# 数据模型：全部是「生成过程」的产物，不进 core.schema（core 只承载跨切面类型）
# --------------------------------------------------------------------------------------


class QuotaSlot(BaseModel):
    """一条候选的目标类目。写进 prompt 的「本轮配额」行。"""

    question_kind: QuestionKind
    difficulty: int = Field(ge=1, le=5)


class GenQAQuota(BaseModel):
    """二维配额权重。多样性由它提供，不由 temperature 提供（G7）。

    类目选择：砍掉 DataMorgana 的 Phrasing / Linguistic variation（那是「用户怎么说话」），
    换成 numeric / aggregate / negation / procedure——表格聚合、否定条件、数值换算恰好是
    中文表格页与政策文件页最容易让 RAG 翻车的地方，也正是分域报告结论的来源。
    """

    kind_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "fact": 0.30,
            "numeric": 0.20,
            "aggregate": 0.15,
            "compare": 0.10,
            "negation": 0.10,
            "procedure": 0.10,
            "definition": 0.05,
        }
    )
    difficulty_weights: dict[int, float] = Field(
        default_factory=lambda: {1: 0.15, 2: 0.35, 3: 0.30, 4: 0.15, 5: 0.05}
    )


class Window(BaseModel):
    """一个出题窗口：主页全文 + 邻页各 CTX_CHARS 字的只读参考区。

    生成单位是窗口而不是单页，因为事实常跨页断裂（表头在 p2、数据行续到 p3）；
    但答案只能取自主页，evidence 由引文反推——所以窗口不会污染页对齐语义。
    """

    doc_id: str
    main_page: int = Field(ge=1)
    main_text: str
    ctx_before: str = ""
    ctx_after: str = ""
    window_pages: list[int] = Field(default_factory=list)


class QACandidate(BaseModel):
    """LLM 直出的一条候选 + 代码填充的过程字段。"""

    question: str
    reference_answer: str
    evidence_quotes: list[str] = Field(min_length=1)
    # 枚举不做兜底映射：kind 是配额统计与「推算类数值豁免」的依据，猜错比丢掉更贵，
    # 模型给出枚举外的值一律按 parse_error 丢弃
    question_kind: QuestionKind = "fact"
    difficulty: int = Field(default=2, ge=1, le=5)
    page_type: PageType | None = None  # 模型自报，只是三源投票里的一票
    thought: str = ""
    # 以下由代码填充，不来自模型
    doc_id: str = ""
    main_page: int = Field(default=1, ge=1)
    window_pages: list[int] = Field(default_factory=list)
    quota: QuotaSlot | None = None
    answerable: bool = True
    evidence: list[Evidence] = Field(default_factory=list)
    quote_cover: list[float] = Field(default_factory=list)
    roundtrip_answer: str | None = None


class GenQAOptions(BaseModel):
    """合成开关。round-trip 默认开：它让成本翻倍，但它是合成数据质量的关键护栏。"""

    k: int = Field(default=3, ge=1, le=5)
    quota: GenQAQuota = Field(default_factory=GenQAQuota)
    use_critic: bool = True
    use_roundtrip: bool = True
    concurrency: int = Field(default=4, ge=1)
    min_page_chars: int = MIN_PAGE_CHARS
    min_quote_cover: float = 0.90
    unanswerable_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="v1 默认关闭（G25）：模型很容易生成一个其实在同文档别的页上有答案的"
        "「假不可回答题」，那是错标而不是难题。M4 建 CDocRAG-mini 时再开到 0.10–0.15",
    )


class GenQAReport(BaseModel):
    """漏斗表：每一级的输入数 / 通过数 / 各拒绝原因计数。进 README。

    `plan_dist` 与 `actual_dist` 必须两列都印：配额是「愿望」不是「保证」，某页压根没有
    可否定、可聚合的内容时模型只能降级。偏差过大要调**文档配比**而不是硬压模型。
    """

    windows_planned: int = 0
    skipped_scan_pages: list[tuple[str, int]] = Field(default_factory=list)
    skipped_short_pages: list[tuple[str, int]] = Field(default_factory=list)
    skipped_done_pages: list[tuple[str, int]] = Field(
        default_factory=list, description="--resume：qid 已冻结的页，整页跳过不重出题"
    )
    candidates_generated: int = 0
    stage_in: dict[str, int] = Field(default_factory=dict)
    stage_pass: dict[str, int] = Field(default_factory=dict)
    rejects: dict[str, int] = Field(default_factory=dict)
    kept: int = 0
    plan_dist: dict[str, float] = Field(default_factory=dict)
    actual_dist: dict[str, float] = Field(default_factory=dict)
    roundtrip_pass_by_difficulty: dict[int, float] = Field(
        default_factory=dict,
        description="G15：round-trip 会系统性砍掉难题（验证模型自己也答不对），"
        "不分层统计就看不出剩下的题正在变简单",
    )
    window_errors: dict[str, str] = Field(
        default_factory=dict, description="失败隔离：某窗口整体失败只记这里，不中断整轮"
    )
    usage: dict[str, TokenUsage] = Field(default_factory=dict)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)
    cost_rmb: float | None = Field(
        default=None,
        description="留空表示未计价：价格表在 eval/cost.py，本模块不重算一份。"
        "这笔钱归 eval_overhead_rmb，绝不进 RunRecord.cost_rmb",
    )


# --------------------------------------------------------------------------------------
# 页信号与 meta.type 打标（§2.7）
# --------------------------------------------------------------------------------------


class PageSignals(BaseModel):
    """页级版面信号。纯文本层能拿到的只有前三个，`table_rows_from_lines` 需要调用方
    用 PyMuPDF 的 `find_tables()`（lines 策略）填入——本仓库的解析器只产出文本，
    所以默认 0，table 标签在纯文本路径下只能由模型自报承担。
    """

    n_chars: int = Field(description="去掉所有空白后的字符数")
    math_char_ratio: float = 0.0
    aligned_rows: int = Field(
        default=0,
        description="≥3 列、由 2 个以上空格分隔的行数。**只作人工复核的排序提示**，"
        "不直接定标：这个信号在双栏排版上大量误报（左右栏天然同一行）",
    )
    table_rows_from_lines: int = Field(default=0, description="find_tables(lines) 的行数")


def page_signals(text: str, *, table_rows_from_lines: int = 0) -> PageSignals:
    """从页面纯文本算版面信号。"""
    stripped = norm_for_match(text)
    n_chars = len(stripped)
    math_chars = len(_MATH_CHAR_RE.findall(text))
    return PageSignals(
        n_chars=n_chars,
        math_char_ratio=(math_chars / n_chars) if n_chars else 0.0,
        aligned_rows=sum(1 for line in text.splitlines() if _ALIGNED_ROW_RE.search(line)),
        table_rows_from_lines=table_rows_from_lines,
    )


def rule_page_type(signals: PageSignals) -> tuple[PageType | None, float]:
    """规则侧的 meta.type 投票，返回 (标签或 None, 置信度)。

    判定顺序即优先级，前一条命中就不看后面：

    1. scan：n_chars < 50（阈值直接沿用 MinerU 的 `CHARS_THRESHOLD`）→ 0.98
    2. formula：Unicode 数学符号密度 ≥ 0.005 → 0.70（弱信号，见 MATH_CHAR_RATIO 注释）
    3. table：find_tables(lines) 给出 ≥3 行 → 0.80（高精度低召回：本仓库 examples 的
       16/16 页返回 0 张表，因为无线框表靠空格对齐；**不要**改用 text 策略补召回，
       实测它在论文页上 21/21 全报表，精度为零）
    4. 其它返回 (None, 0.0)——明确表示「规则说不了」，绝不假装是 text
    """
    if signals.n_chars < SCAN_PAGE_CHARS:
        return ("scan", 0.98)
    if signals.math_char_ratio >= MATH_CHAR_RATIO:
        return ("formula", 0.70)
    if signals.table_rows_from_lines >= 3:
        return ("table", 0.80)
    return (None, 0.0)


def merge_page_type(
    rule: tuple[PageType | None, float], model_label: PageType | None
) -> tuple[PageType, str, float]:
    """融合规则票与模型自报票，返回 (type, source, confidence)。

    冲突优先级（写死，不许各调用点自行发挥）：

    1. 规则说 scan → 取规则。模型看不到版面，而且这一页压根没有文字可看，它那一票无效。
    2. 模型说 scan 但规则不说 → 降级为 text。scan 只能由版面判定；页面有正文却自报
       scan 通常是模型在描述插图。
    3. 规则给出标签且模型同意 → 取规则，source='both'，置信度上调（上限 0.99）。
    4. 规则给出标签但模型不同意 → 取规则，source='rule'。规则的依据是版面事实，
       模型的自报是它对自己刚读了什么的印象，后者更容易漂。
    5. 规则说不了（None）→ 取模型自报，缺省 'text'，source='model'，置信度固定 0.6。

    目标不是全自动正确，是把人工复核量从 100% 降到只看低置信项（SPEC §6 要逐条筛改）。
    """
    rule_label, rule_conf = rule
    if rule_label == "scan":
        return ("scan", "both" if model_label == "scan" else "rule", rule_conf)
    if model_label == "scan":
        model_label = "text"
    if rule_label is not None:
        if model_label == rule_label:
            return (rule_label, "both", min(0.99, rule_conf + 0.1))
        return (rule_label, "rule", rule_conf)
    return (model_label or "text", "model", 0.6)


# --------------------------------------------------------------------------------------
# 窗口与配额（§2.3.1 / §2.8.1）
# --------------------------------------------------------------------------------------


def plan_windows(doc: Document, *, skip_pages: Iterable[int] = ()) -> list[Window]:
    """按主页顺序产出窗口。skip_pages 传扫描页 / 极短页 / 已冻结页。

    参考区取前一页尾部与后一页首部：跨页断裂总发生在页边界上，各取一半是浪费。
    被跳过的页仍可作为邻页参考区（它可能只是太短，不是没内容）。
    """
    skip = set(skip_pages)
    texts = {page.page_no: page.text for page in doc.pages}
    windows: list[Window] = []
    for page in doc.pages:
        if page.page_no in skip:
            continue
        window_pages = [p for p in (page.page_no - 1, page.page_no, page.page_no + 1) if p in texts]
        windows.append(
            Window(
                doc_id=doc.doc_id,
                main_page=page.page_no,
                main_text=page.text,
                ctx_before=texts.get(page.page_no - 1, "")[-CTX_CHARS:],
                ctx_after=texts.get(page.page_no + 1, "")[:CTX_CHARS],
                window_pages=window_pages,
            )
        )
    return windows


def plan_quota(
    windows: Sequence[tuple[str, int]], quota: GenQAQuota, *, k: int = 1
) -> list[QuotaSlot]:
    """把权重展开成整数配额并轮转分配，返回 len(windows) * k 条 slot。

    用最大余数法 + 固定轮转顺序，**不用随机数**：同一批文档必须得到同一份配额计划，
    否则重跑 genqa 的产物会随 Python RNG 实现细节漂移，可复现性就成了空话。
    """
    total = len(windows) * k
    if total <= 0:
        return []
    kinds = _round_robin(_largest_remainder(quota.kind_weights, total))
    difficulties = _round_robin(_largest_remainder(quota.difficulty_weights, total))
    return [
        QuotaSlot(question_kind=kinds[i], difficulty=difficulties[i]) for i in range(total)
    ]


def _largest_remainder(weights: Mapping[Any, float], total: int) -> dict[Any, int]:
    """Hamilton 最大余数法：按权重把 total 拆成整数，余数大的先分。"""
    usable = {key: value for key, value in weights.items() if value > 0}
    if not usable or total <= 0:
        raise ValueError("配额权重必须非空且存在正权重")
    weight_sum = sum(usable.values())
    exact = {key: total * value / weight_sum for key, value in usable.items()}
    counts = {key: int(math.floor(value)) for key, value in exact.items()}
    remainder = total - sum(counts.values())
    order = sorted(exact, key=lambda key: (-(exact[key] - counts[key]), str(key)))
    for key in order[:remainder]:
        counts[key] += 1
    return counts


def _round_robin(counts: Mapping[Any, int]) -> list[Any]:
    """把整数配额展开成轮转序列：每次取当前剩余量最大的一类（同量按 key 升序）。

    直接展开成 [fact]*30 + [numeric]*20 会让前 30 个窗口全是 fact——而窗口是按文档
    页序排的，等于「第一份文档只出 fact 题」。
    """
    remaining = dict(counts)
    sequence: list[Any] = []
    while any(value > 0 for value in remaining.values()):
        key = min(remaining, key=lambda item: (-remaining[item], str(item)))
        sequence.append(key)
        remaining[key] -= 1
    return sequence


# --------------------------------------------------------------------------------------
# qid（§2.8.2）
# --------------------------------------------------------------------------------------


def doc_slug(doc_id: str, *, max_len: int = 24) -> str:
    """文档名折成 qid 前缀：去扩展名 → NFKC → 非 [a-z0-9] 折成单个 '-' → 截断。

    全中文文件名会折出空串（「年报节选.pdf」），退回内容哈希前 8 位——qid 必须永远
    可生成，不能因为文件名不含 ASCII 就崩。
    """
    stem = doc_id.rsplit(".", 1)[0] if "." in doc_id else doc_id
    folded = _SLUG_RE.sub("-", unicodedata.normalize("NFKC", stem).lower())
    folded = folded.strip("-")[:max_len].strip("-")
    return folded or DiskCache.make_key(doc_id)[:8]


def doc_slugs(doc_ids: Iterable[str]) -> dict[str, str]:
    """批量折 slug 并消歧：折出同一 slug 的文档**全部**加内容哈希后缀。

    「全部加」而不是「后来者加」：后者会让 slug 取决于文档的处理顺序，
    换个顺序跑一遍 qid 就变了。代价是加入一份同名文档会改变另一份的 slug——
    所以 README 必须写「文档一旦入库不要重命名」（evidence.doc 也依赖这条）。
    """
    unique = sorted(set(doc_ids))
    base = {doc_id: doc_slug(doc_id) for doc_id in unique}
    collisions = {slug for slug, count in Counter(base.values()).items() if count > 1}
    return {
        doc_id: (f"{slug}-{DiskCache.make_key(doc_id)[:4]}" if slug in collisions else slug)
        for doc_id, slug in base.items()
    }


def make_qid(slug: str, page: int, index: int) -> str:
    """qid = <slug>-p<页码4位>-<页内序号2位>，序号从 1 开始。例：annual-report-p0047-01。

    页码只是主页页码：跨页题的 evidence 才是权威来源，不要因为 qid 里有 p0047 就以为
    一条题只能有一页 evidence。
    """
    return f"{slug}-p{page:04d}-{index:02d}"


def _page_key(qid: str) -> tuple[str, int] | None:
    """从已有 qid 反解 (slug, page)，用于 --resume 时判断哪些页已经出过题。"""
    match = re.fullmatch(r"(?P<slug>.+)-p(?P<page>\d{4})-(?P<index>\d{2})", qid)
    if not match:
        return None
    return (match.group("slug"), int(match.group("page")))


# --------------------------------------------------------------------------------------
# LLM 客户端（沿用 generators/deepseek.py 的四件套：版本号 + DiskCache + transport 缝）
# --------------------------------------------------------------------------------------


class ChatClient:
    """genqa 四个角色（生成 / critic / 答题 / 等价判定）共用的 OpenAI 兼容客户端。

    四个角色只有 prompt 与模型不同，请求、重试、缓存、usage 解析完全一样——所以差异
    收敛到参数上，而不是复制四份 `generators/deepseek.py`。缓存 key 含 namespace、
    prompt_version、base_url 与完整请求体：换模型、改 prompt、换 provider 都自动失效。

    G14：四个角色至少要用三个不同的模型，且都 ≠ 被测管线的生成模型。同模型不同 prompt
    只能查出「答案压根不在原文」，查不出「问题有歧义」。这条由调用方保证，此处只提供参数。
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        *,
        provider: str = "",
        temperature: float = 0.0,
        max_tokens: int = 3072,
        cache_dir: str | None = None,
        timeout: float = 180.0,
        transport: httpx.AsyncBaseTransport | None = None,
        json_mode: bool = False,
    ) -> None:
        if max_tokens < 1:
            raise ValueError(f"max_tokens 必须为正数，得到 {max_tokens}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.provider = provider
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        # 默认不发 response_format：SiliconFlow 的 chat/completions 文档没有列出
        # json_object，发过去可能直接 400。prompt 里已经写死「只输出 json」，
        # 解析层也做了容错，不把正确性建立在服务端强制结构上
        self.json_mode = json_mode
        self._cache = DiskCache(cache_dir)
        self._transport = transport  # 测试缝：注入 httpx.MockTransport

    async def complete(
        self, messages: list[dict[str, str]], *, namespace: str, prompt_version: str
    ) -> tuple[str, TokenUsage]:
        """一次 chat 调用。命中缓存则不发请求，usage 回填归档值并置 requests=0。"""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        cache_key = DiskCache.make_key(
            {
                "kind": namespace,
                "prompt_version": prompt_version,
                "base_url": self.base_url,
                **payload,
            }
        )
        cached = self._cache.get(namespace, cache_key)
        if isinstance(cached, dict) and isinstance(cached.get("content"), str):
            return cached["content"], cached_usage(cached.get("usage"), model=self.model, provider=self.provider)

        api_key = require_api_key(self.api_key_env)
        async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
            data = await post_json(
                client,
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                payload=payload,
            )
        choices = data.get("choices") or []
        content = choices[0].get("message", {}).get("content") if choices else None
        usage = usage_from_response(self.model, data, provider=self.provider)
        if not isinstance(content, str) or not content.strip():
            # DeepSeek 官方承认 JSON 模式偶发返回空 content。**空结果绝不写缓存**，
            # 否则这个空会被永久缓存住，后面无论怎么重跑都拿不到题（G23）
            raise ApiError(f"chat 响应为空（{namespace}/{self.model}）：{str(data)[:200]}")
        self._cache.set(namespace, cache_key, {"content": content, "usage": usage.model_dump()})
        return content, usage


class GenQARoleSettings(BaseModel):
    """单个角色（gen/critic/verify/equiv）的模型参数。"""

    model_config = ConfigDict(extra="forbid")

    model: str
    max_tokens: int = Field(default=1024, ge=1)
    temperature: float = 0.0


class GenQASettings(BaseModel):
    """configs/genqa.yaml 的 genqa 段。"""

    model_config = ConfigDict(extra="forbid")

    base_url: str
    provider: str = ""
    api_key_env: str
    k: int = Field(default=3, ge=1, le=5)
    concurrency: int = Field(default=4, ge=1)
    roles: dict[str, GenQARoleSettings] = Field(description="键必须是 gen/critic/verify/equiv")


class _GenQAConfigFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    genqa: GenQASettings


def load_genqa_config(path: str | Path | None = None) -> GenQASettings:
    """加载 genqa 配置，默认读包内 configs/genqa.yaml。"""
    if path is None:
        path = Path(__file__).resolve().parent.parent / "configs" / "genqa.yaml"
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"genqa 配置文件不存在: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not data:
        raise ValueError(f"genqa 配置文件为空: {path}")
    return _GenQAConfigFile.model_validate(data).genqa


def build_genqa_clients(
    settings: GenQASettings,
    *,
    cache_dir: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[QAGenerator, ChatClient | None, ChatClient | None, ChatClient | None]:
    """按配置实例化四个角色的客户端，返回 (generator, critic, verifier, equiv)。

    G14 在这里做机器校验而不是只写在文档里：角色模型若与任一角色外重复到只剩一个
    模型，直接抛错——四个角色共用一个模型时，critic/验证只能查出「答案压根不在
    原文」，查不出「问题有歧义」，质控形同虚设。与被测管线生成模型撞车的检查在
    调用方（CLI 知道被测管线是谁，本模块不知道也不该知道）。
    """
    required = {"gen", "critic", "verify", "equiv"}
    missing = required - set(settings.roles)
    if missing:
        raise ValueError(f"genqa 配置缺角色: {sorted(missing)}（需要 {sorted(required)}）")
    models = {role: cfg.model for role, cfg in settings.roles.items()}
    if len(set(models.values())) < 2:
        raise ValueError(
            f"genqa 四个角色至少要用两个不同模型（G14），当前全部是 '{next(iter(models.values()))}'"
        )

    def client(role: str, max_default: int) -> ChatClient:
        cfg = settings.roles[role]
        return ChatClient(
            base_url=settings.base_url,
            model=cfg.model,
            api_key_env=settings.api_key_env,
            provider=settings.provider,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens or max_default,
            cache_dir=cache_dir,
            transport=transport,
        )

    generator = QAGenerator(
        base_url=settings.base_url,
        model=models["gen"],
        api_key_env=settings.api_key_env,
        provider=settings.provider,
        max_tokens=settings.roles["gen"].max_tokens,
        cache_dir=cache_dir,
        transport=transport,
    )
    return (
        generator,
        client("critic", 2048),
        client("verify", 1024),
        client("equiv", 512),
    )



def extract_json_object(content: str) -> dict[str, Any]:
    """先直接 json.loads；失败则截取第一个 '{' 到最后一个 '}' 再试。

    容错的对象是「外层被包了 ```json 代码块」和「模型多说了一句话」这两种最常见的形态。
    解析不出来抛 ValueError，由调用方计入 parse_error——绝不炸穿整轮。
    """
    text = content.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"响应中找不到 JSON 对象：{text[:120]}") from None
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON 解析失败：{e}") from e
    if not isinstance(parsed, dict):
        raise ValueError(f"响应顶层不是 JSON 对象：{text[:120]}")
    return parsed


class QAGenerator:
    """按窗口出题。一次 completion 出 k 条并要求互不相同，**不用 `n=k`**——
    temperature=0 下 `n=k` 会拿回几乎相同的 k 条。"""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        *,
        provider: str = "",
        temperature: float = 0.0,
        max_tokens: int = 3072,
        cache_dir: str | None = None,
        timeout: float = 180.0,
        transport: httpx.AsyncBaseTransport | None = None,
        json_mode: bool = False,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.client = ChatClient(
            base_url,
            model,
            api_key_env,
            provider=provider,
            temperature=temperature,
            max_tokens=max_tokens,
            cache_dir=cache_dir,
            timeout=timeout,
            transport=transport,
            json_mode=json_mode,
        )

    def build_messages(
        self,
        window: Window,
        *,
        k: int,
        quota: Sequence[QuotaSlot] = (),
        unanswerable: bool = False,
    ) -> list[dict[str, str]]:
        """拼装出题对话。参考区复用 core.context 的资料块渲染，与生成器/judge 同一份格式。"""
        kinds = "、".join(dict.fromkeys(slot.question_kind for slot in quota)) or "不限"
        difficulties = (
            "、".join(dict.fromkeys(str(slot.difficulty) for slot in quota)) or "不限"
        )
        user = prompts.GEN_USER_TEMPLATE.format(
            doc_id=window.doc_id,
            kinds=kinds,
            difficulties=difficulties,
            k=k,
            main_page=window.main_page,
            main_text=window.main_text,
            context_block=self._context_block(window),
        )
        if unanswerable:
            user = f"{user}\n{prompts.UNANSWERABLE_SUFFIX}"
        return [
            {"role": "system", "content": prompts.GEN_SYSTEM},
            {"role": "user", "content": user},
        ]

    @staticmethod
    def _context_block(window: Window) -> str:
        chunks: list[Chunk] = []
        for page, text in (
            (window.main_page - 1, window.ctx_before),
            (window.main_page + 1, window.ctx_after),
        ):
            if text.strip() and page >= 1:
                chunks.append(
                    Chunk(
                        chunk_id=f"{window.doc_id}::ctx{page:04d}",
                        doc_id=window.doc_id,
                        text=text,
                        pages=[page],
                    )
                )
        return render_context_blocks(chunks) if chunks else "（无相邻页）"

    async def generate_window(
        self,
        window: Window,
        *,
        k: int = 3,
        quota: Sequence[QuotaSlot] = (),
        unanswerable: bool = False,
    ) -> tuple[list[QACandidate], TokenUsage, int]:
        """返回 (未过滤的候选, usage, 被丢弃的坏条目数)。

        第三个返回值是设计文档没写但漏斗表要求的：`rejects["parse_error"]` 必须能统计到
        「模型给了 3 条、其中 1 条缺字段」这种局部失败，而不是只知道最终少了一条。
        """
        messages = self.build_messages(window, k=k, quota=quota, unanswerable=unanswerable)
        content, usage = await self.client.complete(
            messages, namespace="genqa", prompt_version=prompts.PROMPT_VERSION
        )
        items = extract_json_object(content).get("items")
        if not isinstance(items, list):
            raise ValueError(f"响应缺少 items 数组：{content[:120]}")
        candidates: list[QACandidate] = []
        parse_errors = 0
        for item in items:
            if not isinstance(item, dict):
                parse_errors += 1
                continue
            try:
                candidate = QACandidate.model_validate(
                    {
                        **item,
                        "doc_id": window.doc_id,
                        "main_page": window.main_page,
                        "window_pages": window.window_pages,
                        "quota": quota[len(candidates)] if len(candidates) < len(quota) else None,
                        "answerable": not unanswerable,
                    }
                )
            except Exception:
                # 单条校验失败只丢这一条，其余保留——一次调用出 3 条，为一条坏的丢掉
                # 另外两条是纯浪费
                parse_errors += 1
                continue
            if unanswerable:
                candidate.reference_answer = prompts.REFUSAL_ANSWER
            candidates.append(candidate)
        return (candidates, usage, parse_errors)


# --------------------------------------------------------------------------------------
# critic 与 round-trip（§2.6）
# --------------------------------------------------------------------------------------


def build_critic_messages(question: str, page_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": prompts.CRITIC_SYSTEM},
        {"role": "user", "content": prompts.CRITIC_USER.format(
            question=question, page_text=page_text
        )},
    ]


def build_rewrite_messages(question: str, page_text: str, feedback: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": prompts.REWRITE_SYSTEM},
        {"role": "user", "content": prompts.REWRITE_USER.format(
            question=question, page_text=page_text, feedback=feedback
        )},
    ]


def build_verify_messages(question: str, page_text: str) -> list[dict[str, str]]:
    """答题验证的消息**只接受问题与原文**（G13）。

    签名本身就是约束：一旦 prompt 里带上 reference_answer 或引文，验证就退化成
    「你同意吗」，模型几乎恒答同意，这一步的钱就白花了。
    """
    return [
        {"role": "system", "content": prompts.VERIFY_SYSTEM},
        {"role": "user", "content": prompts.VERIFY_USER.format(
            question=question, page_text=page_text
        )},
    ]


async def critic_gate(
    cand: QACandidate,
    page_text: str,
    critic: ChatClient,
    *,
    max_rewrites: int = 1,
) -> tuple[QACandidate | None, FilterVerdict, dict[str, TokenUsage]]:
    """judge → 不过则原地重写一次 → 再 judge；仍不过即丢弃。

    只允许**原地重写 1 次**（G12）：RAGAS v0.1 的 max_tries=5 且失败时往上游多取一个
    node 再重写，成本不可控，而且往上游取页会破坏 evidence 的页语义。我们的窗口是
    「一页」这个固定单位，候选本来就每页 3 条，丢得起。

    重写后**必须重跑规则层**：重写会重新引入答案泄漏（模型为了让问题「自足」，
    最省事的做法就是把答案抄进问题）。

    critic 响应解析不出来时按**不通过**处理：合成数据里候选过剩，宁可丢一条好题，
    也不要因为一次解析抖动放行一条指代不清的题。
    """
    usage: dict[str, TokenUsage] = {}
    current = cand
    for attempt in range(max_rewrites + 1):
        content, call_usage = await critic.complete(
            build_critic_messages(current.question, page_text),
            namespace="genqa_critic",
            prompt_version=prompts.CRITIC_PROMPT_VERSION,
        )
        merge_usage(usage, "critic", call_usage)
        try:
            parsed = extract_json_object(content)
            verdict = int(parsed.get("verdict", 0))
            feedback = str(parsed.get("feedback", ""))
        except (ValueError, TypeError):
            return (
                None,
                FilterVerdict(
                    passed=False,
                    reason=RejectReason.LLM_UNCLEAR,
                    detail=f"critic 响应无法解析：{content[:80]}",
                ),
                usage,
            )
        if verdict == 1:
            return (current, FilterVerdict(passed=True, detail=feedback), usage)
        if attempt >= max_rewrites:
            return (
                None,
                FilterVerdict(
                    passed=False, reason=RejectReason.LLM_UNCLEAR, detail=feedback
                ),
                usage,
            )
        rewritten, rewrite_usage = await critic.complete(
            build_rewrite_messages(current.question, page_text, feedback),
            namespace="genqa_rewrite",
            prompt_version=prompts.REWRITE_PROMPT_VERSION,
        )
        merge_usage(usage, "rewrite", rewrite_usage)
        current = current.model_copy(update={"question": rewritten.strip()})
        rule_verdict = apply_rule_filters(current)
        if not rule_verdict.passed:
            return (None, rule_verdict, usage)
    # 循环必然在内部返回，这行只是让函数在类型上完整
    return (None, FilterVerdict(passed=False, reason=RejectReason.LLM_UNCLEAR), usage)


class RoundTripValidator:
    """round-trip 可回答性验证（Alberti et al., arXiv:1906.05416 的中文重实现）。

    只保留「用一个独立模型读原文回答该问题，能还原出参考答案」的题。成本翻倍，但它是
    合成数据质量的关键护栏，也是 RAGAS 现行版和 LlamaIndex 都退化掉的那一步。

    三个已知副作用，必须在报告里体现而不是假装没有：
    - 系统性砍掉难题（验证模型自己也答不对）→ `roundtrip_pass_by_difficulty` 强制分层；
    - 等价判定本身是 LLM-as-judge，有自我偏好 → 判定模型必须 ≠ 生成模型；
    - 对「问题过于表面」完全无感（抄写题必然通过）→ 它替代不了规则层，两层互补。
    """

    def __init__(self, verifier: ChatClient, equiv: ChatClient) -> None:
        self.verifier = verifier
        self.equiv = equiv

    async def verify(
        self, cand: QACandidate, page_text: str, *, expect_unanswerable: bool = False
    ) -> tuple[FilterVerdict, dict[str, TokenUsage]]:
        """step1 只给 (question, page_text) 答题 → step2 三级短路判等价。

        签名里没有 reference_answer 参数是刻意的（G13）：参考答案只在 step2 出现，
        step1 的 prompt 绝不能看到它。
        """
        usage: dict[str, TokenUsage] = {}
        content, call_usage = await self.verifier.complete(
            build_verify_messages(cand.question, page_text),
            namespace="genqa_verify",
            prompt_version=prompts.VERIFY_PROMPT_VERSION,
        )
        merge_usage(usage, "verify", call_usage)
        answer = content.strip()
        refused = is_refusal(answer)
        if expect_unanswerable:
            # 判据反转：必须答不出才算合格。答出内容说明这题其实可回答，是错标不是难题
            return (
                FilterVerdict(
                    passed=refused,
                    reason=None if refused else RejectReason.ROUNDTRIP_MISMATCH,
                    detail=answer,
                ),
                usage,
            )
        if refused:
            # 独立模型读着原文都答不出 → 这题要么不自足要么答案不在页内，不再花第二次钱
            return (
                FilterVerdict(
                    passed=False, reason=RejectReason.ROUNDTRIP_MISMATCH, detail=answer
                ),
                usage,
            )
        if cheap_equivalence(cand.reference_answer, answer):
            return (
                FilterVerdict(passed=True, detail=answer, score=1.0),
                usage,
            )
        equiv_content, equiv_usage = await self.equiv.complete(
            [
                {"role": "system", "content": prompts.EQUIV_SYSTEM},
                {
                    "role": "user",
                    "content": prompts.EQUIV_USER.format(
                        question=cand.question,
                        reference_answer=cand.reference_answer,
                        candidate_answer=answer,
                    ),
                },
            ],
            namespace="genqa_equiv",
            prompt_version=prompts.EQUIV_PROMPT_VERSION,
        )
        merge_usage(usage, "equiv", equiv_usage)
        try:
            parsed = extract_json_object(equiv_content)
            agreed = int(parsed.get("verdict", 0)) == 1
            reason = str(parsed.get("reason", ""))
        except (ValueError, TypeError):
            agreed, reason = False, f"等价判定无法解析：{equiv_content[:80]}"
        return (
            FilterVerdict(
                passed=agreed,
                reason=None if agreed else RejectReason.ROUNDTRIP_MISMATCH,
                detail=f"{answer} ／ {reason}",
            ),
            usage,
        )


def merge_usage(acc: dict[str, TokenUsage], stage: str, usage: TokenUsage) -> None:
    """按阶段累加 token 消耗。缓存命中的 requests=0 会如实累加为 0，成本口径才不失真。"""
    existing = acc.get(stage)
    if existing is None:
        acc[stage] = usage.model_copy(deep=True)
        return
    acc[stage] = existing.model_copy(
        update={
            "prompt_tokens": existing.prompt_tokens + usage.prompt_tokens,
            "completion_tokens": existing.completion_tokens + usage.completion_tokens,
            "cached_tokens": existing.cached_tokens + usage.cached_tokens,
            "cache_write_tokens": existing.cache_write_tokens + usage.cache_write_tokens,
            "requests": existing.requests + usage.requests,
            "attempts": existing.attempts + usage.attempts,
        }
    )


def merge_usage_map(acc: dict[str, TokenUsage], other: Mapping[str, TokenUsage]) -> None:
    for stage, usage in other.items():
        merge_usage(acc, stage, usage)


# --------------------------------------------------------------------------------------
# 编排（§2.1）
# --------------------------------------------------------------------------------------


@dataclass
class _WindowOutcome:
    """单窗口的处理结果。计数用 Counter，汇总时直接相加，不必在主流程里写累加逻辑。"""

    candidates: list[QACandidate] = field(default_factory=list)
    stage_in: Counter[str] = field(default_factory=Counter)
    stage_pass: Counter[str] = field(default_factory=Counter)
    rejects: Counter[str] = field(default_factory=Counter)
    usage: dict[str, TokenUsage] = field(default_factory=dict)
    roundtrip_in: Counter[int] = field(default_factory=Counter)
    roundtrip_pass: Counter[int] = field(default_factory=Counter)
    generated: int = 0


async def synthesize(
    docs: Sequence[Document],
    *,
    generator: QAGenerator,
    critic: ChatClient | None = None,
    verifier: ChatClient | None = None,
    equiv: ChatClient | None = None,
    options: GenQAOptions | None = None,
    existing_qids: Iterable[str] = (),
    existing_questions: Iterable[str] = (),
) -> tuple[list[Query], GenQAReport]:
    """对一批文档合成 QA，返回 (Query 列表, 漏斗表)。

    失败隔离：任何一个窗口的异常（网络、解析、结构）只记进 `report.window_errors` 并让
    该窗口产出 0 条，绝不中断整轮——一轮 genqa 要跑几百个窗口，为一个窗口炸掉全部
    已经花掉的钱是不可接受的。

    --resume 语义两件事各管一半：`existing_qids` 让已出过题的 (slug, page) 整页跳过，
    保证 qid 冻结（G18，否则删掉一条题重跑一次序号就重排，人工筛改的成果全废）；
    `existing_questions` 传已有题面，让新增页的候选与旧题一起过去重——只冻结页码而不
    比题面的话，新页很容易再出一道旧题的近义句。
    """
    options = options or GenQAOptions()
    if options.use_critic and critic is None:
        raise ValueError("use_critic=True 但没有提供 critic 客户端")
    if options.use_roundtrip and (verifier is None or equiv is None):
        raise ValueError("use_roundtrip=True 但没有同时提供 verifier 与 equiv 客户端")

    report = GenQAReport(
        prompt_versions={
            "gen": prompts.PROMPT_VERSION,
            "critic": prompts.CRITIC_PROMPT_VERSION,
            "rewrite": prompts.REWRITE_PROMPT_VERSION,
            "verify": prompts.VERIFY_PROMPT_VERSION,
            "equiv": prompts.EQUIV_PROMPT_VERSION,
        },
        models={
            "gen": generator.model,
            "critic": critic.model if critic else "",
            "verify": verifier.model if verifier else "",
            "equiv": equiv.model if equiv else "",
        },
    )
    slugs = doc_slugs(doc.doc_id for doc in docs)
    done_pages = {key for key in (_page_key(qid) for qid in existing_qids) if key}

    windows: list[Window] = []
    page_texts: dict[str, dict[int, str]] = {}
    signals: dict[tuple[str, int], PageSignals] = {}
    for doc in docs:
        page_texts[doc.doc_id] = {page.page_no: page.text for page in doc.pages}
        skip: list[int] = []
        for page in doc.pages:
            signal = page_signals(page.text)
            signals[(doc.doc_id, page.page_no)] = signal
            if signal.n_chars < SCAN_PAGE_CHARS:
                report.skipped_scan_pages.append((doc.doc_id, page.page_no))
                skip.append(page.page_no)
            elif signal.n_chars < options.min_page_chars:
                report.skipped_short_pages.append((doc.doc_id, page.page_no))
                skip.append(page.page_no)
            elif (slugs[doc.doc_id], page.page_no) in done_pages:
                report.skipped_done_pages.append((doc.doc_id, page.page_no))
                skip.append(page.page_no)
        windows.extend(plan_windows(doc, skip_pages=skip))

    report.windows_planned = len(windows)
    slots = plan_quota(
        [(w.doc_id, w.main_page) for w in windows], options.quota, k=options.k
    )
    unanswerable_windows = _select_unanswerable(len(windows), options.unanswerable_ratio)
    report.plan_dist = _distribution(
        [(slot.question_kind, slot.difficulty) for slot in slots]
    )

    semaphore = asyncio.Semaphore(options.concurrency)

    async def run(index: int, window: Window) -> _WindowOutcome:
        async with semaphore:
            return await _process_window(
                window,
                quota=slots[index * options.k : (index + 1) * options.k],
                pages={
                    page: page_texts[window.doc_id][page]
                    for page in window.window_pages
                    if page in page_texts[window.doc_id]
                },
                generator=generator,
                critic=critic if options.use_critic else None,
                roundtrip=(
                    RoundTripValidator(verifier, equiv)
                    if options.use_roundtrip and verifier and equiv
                    else None
                ),
                options=options,
                unanswerable=index in unanswerable_windows,
            )

    outcomes = await asyncio.gather(
        *(run(index, window) for index, window in enumerate(windows)), return_exceptions=True
    )

    survivors: list[QACandidate] = []
    roundtrip_in: Counter[int] = Counter()
    roundtrip_pass: Counter[int] = Counter()
    for window, outcome in zip(windows, outcomes, strict=True):
        if isinstance(outcome, BaseException):
            key = f"{window.doc_id}#p{window.main_page}"
            report.window_errors[key] = f"{type(outcome).__name__}: {outcome}"
            reason = str(RejectReason.WINDOW_ERROR)
            report.rejects[reason] = report.rejects.get(reason, 0) + 1
            continue
        report.candidates_generated += outcome.generated
        _accumulate(report.stage_in, outcome.stage_in)
        _accumulate(report.stage_pass, outcome.stage_pass)
        _accumulate(report.rejects, outcome.rejects)
        merge_usage_map(report.usage, outcome.usage)
        roundtrip_in.update(outcome.roundtrip_in)
        roundtrip_pass.update(outcome.roundtrip_pass)
        survivors.extend(outcome.candidates)

    # 分层通过率在最后由累计计数重算：逐窗口先算比例再平均会失真（每窗口题数不等），
    # 分母为 0 的难度档不写入——「这档一条都没通过」与「压根没有这档题」是两件事
    report.roundtrip_pass_by_difficulty = {
        difficulty: round(roundtrip_pass[difficulty] / total, 4)
        for difficulty, total in sorted(roundtrip_in.items())
        if total > 0
    }

    # 旧题只提供题面用于比对，其余字段是占位；doc_id 留空即走跨页（更宽）的阈值
    prior = [
        QACandidate(
            question=question, reference_answer="", evidence_quotes=[""], doc_id="", main_page=1
        )
        for question in existing_questions
    ]
    kept, duplicates = dedup(survivors, kept=prior)
    report.stage_in["dedup"] = len(survivors)
    report.stage_pass["dedup"] = len(kept)
    for _, verdict in duplicates:
        reason = str(verdict.reason)
        report.rejects[reason] = report.rejects.get(reason, 0) + 1

    queries = _build_queries(kept, slugs, signals)
    report.kept = len(queries)
    report.actual_dist = _distribution(
        [(cand.question_kind, cand.difficulty) for cand in kept]
    )
    return (queries, report)


async def _process_window(
    window: Window,
    *,
    quota: Sequence[QuotaSlot],
    pages: Mapping[int, str],
    generator: QAGenerator,
    critic: ChatClient | None,
    roundtrip: RoundTripValidator | None,
    options: GenQAOptions,
    unanswerable: bool,
) -> _WindowOutcome:
    """单窗口：生成 → 规则层 → evidence 反推 → 数值 grounding → critic → round-trip。

    顺序按成本递增排，任何一级失败都短路——花在一条注定要丢的候选上的每一次调用都是纯损失。
    """
    outcome = _WindowOutcome()
    k = 1 if unanswerable else options.k
    candidates, usage, parse_errors = await generator.generate_window(
        window, k=k, quota=quota, unanswerable=unanswerable
    )
    merge_usage(outcome.usage, "gen", usage)
    outcome.generated = len(candidates) + parse_errors
    if parse_errors:
        outcome.rejects[RejectReason.PARSE_ERROR] += parse_errors

    for cand in candidates:
        outcome.stage_in["rule"] += 1
        # 不可回答题的参考答案是固定拒答话术，泄漏/抄写判据对它没有意义，
        # 但「问题必须自足」对它同样成立——那正是它要考的东西
        verdict = check_self_contained(cand) if unanswerable else apply_rule_filters(cand)
        if not verdict.passed:
            outcome.rejects[str(verdict.reason)] += 1
            continue
        outcome.stage_pass["rule"] += 1

        outcome.stage_in["evidence"] += 1
        evidences, evidence_verdict = derive_evidence(
            cand, pages, min_cover=options.min_quote_cover
        )
        cand.quote_cover = evidence_verdict.covers
        if not evidence_verdict.passed:
            outcome.rejects[str(evidence_verdict.reason)] += 1
            continue
        cand.evidence = evidences
        outcome.stage_pass["evidence"] += 1

        if not unanswerable:
            outcome.stage_in["numeric"] += 1
            numeric_verdict = check_numeric_grounding(cand, "\n".join(cand.evidence_quotes))
            if not numeric_verdict.passed:
                outcome.rejects[str(numeric_verdict.reason)] += 1
                continue
            outcome.stage_pass["numeric"] += 1

        current = cand
        if critic is not None:
            outcome.stage_in["critic"] += 1
            revised, critic_verdict, critic_usage = await critic_gate(
                current, window.main_text, critic
            )
            merge_usage_map(outcome.usage, critic_usage)
            if revised is None:
                outcome.rejects[str(critic_verdict.reason)] += 1
                continue
            current = revised
            outcome.stage_pass["critic"] += 1

        if roundtrip is not None:
            outcome.stage_in["roundtrip"] += 1
            outcome.roundtrip_in[current.difficulty] += 1
            rt_verdict, rt_usage = await roundtrip.verify(
                current, window.main_text, expect_unanswerable=unanswerable
            )
            merge_usage_map(outcome.usage, rt_usage)
            current.roundtrip_answer = rt_verdict.detail
            if not rt_verdict.passed:
                outcome.rejects[str(rt_verdict.reason)] += 1
                continue
            outcome.stage_pass["roundtrip"] += 1
            outcome.roundtrip_pass[current.difficulty] += 1

        outcome.candidates.append(current)
    return outcome


def _select_unanswerable(n_windows: int, ratio: float) -> set[int]:
    """按比例均匀挑出要出不可回答题的窗口下标。等距取样，不用随机数（配额同理）。"""
    count = int(round(n_windows * ratio))
    if count <= 0 or n_windows <= 0:
        return set()
    step = n_windows / count
    return {min(n_windows - 1, int(i * step)) for i in range(count)}


def _accumulate(target: dict[str, int], source: Mapping[str, int]) -> None:
    for key, value in source.items():
        target[key] = target.get(key, 0) + value


def _distribution(items: Sequence[tuple[str, int]]) -> dict[str, float]:
    """类目分布：kind 与 difficulty 各自归一化，键写成 `kind:fact` / `difficulty:3`。"""
    if not items:
        return {}
    total = len(items)
    counts = Counter[str]()
    for kind, difficulty in items:
        counts[f"kind:{kind}"] += 1
        counts[f"difficulty:{difficulty}"] += 1
    return {key: round(value / total, 4) for key, value in sorted(counts.items())}


def _build_queries(
    candidates: Sequence[QACandidate],
    slugs: Mapping[str, str],
    signals: Mapping[tuple[str, int], PageSignals],
) -> list[Query]:
    """给保留下来的候选编 qid 并转成 core.schema.Query。

    序号按 (doc, page) 内的保留顺序从 1 递增；被过滤掉的候选不占号，所以序号是紧凑的。
    """
    counters = Counter[tuple[str, int]]()
    queries: list[Query] = []
    for cand in candidates:
        key = (cand.doc_id, cand.main_page)
        counters[key] += 1
        qid = make_qid(slugs.get(cand.doc_id, doc_slug(cand.doc_id)), cand.main_page, counters[key])
        # 缺信号时退回「规则说不了」而不是构造一个空信号：空信号会被判成 scan，
        # 把一道正常的表格题标成扫描件——分域报告的四列语义会当场失真
        rule = rule_page_type(signals[key]) if key in signals else (None, 0.0)
        page_type, source, confidence = merge_page_type(rule, cand.page_type)
        queries.append(
            Query(
                qid=qid,
                question=cand.question,
                reference_answer=cand.reference_answer,
                # 不可回答题的 evidence 必须为空：检索层据此把它排除（eval R13），
                # 端到端层仍然评它（判「是否正确拒答」）
                evidence=[] if not cand.answerable else cand.evidence,
                meta={
                    "type": page_type,
                    "synthetic": True,
                    "answerable": cand.answerable,
                    "question_kind": cand.question_kind,
                    "difficulty": cand.difficulty,
                    "question_hash": DiskCache.make_key({"q": cand.question})[:12],
                    "type_rule": rule[0],
                    "type_model": cand.page_type,
                    "type_source": source,
                    "type_conf": confidence,
                    "type_reviewed": False,
                    "genqa": {
                        "main_page": cand.main_page,
                        "window_pages": cand.window_pages,
                        "quote_pages": [ev.page for ev in cand.evidence],
                        "quote_cover": cand.quote_cover,
                        "roundtrip_answer": cand.roundtrip_answer,
                        "thought": cand.thought,
                        "reviewed": False,
                    },
                },
            )
        )
    return queries


def write_qa_jsonl(path: str | Path, queries: Sequence[Query]) -> None:
    """落盘 qa.jsonl（SPEC §1.2 格式），一行一条，可被 core.schema.load_qa 读回。

    显式 newline="\\n"：Windows 上默认会写成 CRLF，同一份文档在两台机器上产出的文件
    就不再逐字节相同，而「重跑得到同一份 qa.jsonl」是本模块的承诺之一。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for query in queries:
            f.write(json.dumps(query.model_dump(), ensure_ascii=False) + "\n")
