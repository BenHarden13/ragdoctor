"""LLM-as-judge：答案正确性（设计文档 §6）与忠实度 faithfulness（§7）。

三条不可妥协的口径，违反其一整套指标就没有意义：

1. **模型只输出标签枚举**，分数由 LABEL_TO_SCORE 在代码里映射。让模型直接吐 0-10 分
   会聚集在中间档，而 SiliconFlow 的参数表里没有 logprobs（逐项确认过），G-Eval 那套
   概率加权在本项目根本做不了。
2. **解析不出标签 → UNPARSABLE / score=None，从分母剔除并单列 n_failed**，绝不记 0 分。
   记 0 是拿 judge 自己的失败去冤枉被测管线。faithfulness 同理：status != "ok" 时
   score 恒为 None，聚合时 None 绝不参与求和，且 Coverage 必须与 headline 一起打印。
3. **judge 与被测生成模型必须跨厂商跨家族**（默认 Qwen3.5-397B-A17B vs DeepSeek-V4-Flash）。
   理由不是「避免自夸」，而是**相关误差**：若被测模型把跨页合并单元格读串了行，同族
   judge 极可能以完全相同的方式读串，从而认定「断言与资料一致」→ table 桶的分数被
   系统性抬高，而 table 桶恰是本项目最想测准的桶。换厂商是为了让 judge 的误差与被测
   模型的误差尽量不相关。

faithfulness 判定用的上下文必须与生成器实际收到的**字节一致**（同 chunk、同顺序、同渲染
文本），因此渲染一律走 core.context.render_context_blocks，且**不设 top-k' 截断**：judge
只拿 top-5 而生成器看了 top-10 时，真实依据落在第 8 块的断言会被判 not_enough_info，报告
写成「管线幻觉」，其实是我们测错了——而且这个误差有系统性方向，专门惩罚召回排名靠后的
弱管线，把差距人为放大。上下文超长时的唯一安全阀是多窗口分判，不是截断。
"""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ragdoctor.core.api import (
    ApiError,
    cached_usage,
    post_json,
    require_api_key,
    usage_from_response,
)
from ragdoctor.core.cache import DiskCache
from ragdoctor.core.context import render_context_blocks
from ragdoctor.core.schema import Chunk, Query, RunRecord, TokenUsage
from ragdoctor.eval.prompts import (
    CORRECTNESS_FEWSHOT,
    CORRECTNESS_SYSTEM,
    CORRECTNESS_USER_TEMPLATE,
    DECOMPOSE_FEWSHOT,
    DECOMPOSE_SYSTEM,
    DECOMPOSE_USER_TEMPLATE,
    FAITHFULNESS_PROMPT_VERSION,
    JUDGE_PROMPT_VERSION,
    LABEL_TO_SCORE,
    VERIFY_FEWSHOT,
    VERIFY_SYSTEM,
    VERIFY_USER_TEMPLATE,
)

# 缓存 namespace 与生成器的 "llm" 分开：judge 换 prompt 时要能单独清掉，
# 不能连带作废已经花钱买到的生成结果。
CACHE_NAMESPACE = "judge"

_KIND_CORRECTNESS = "judge-correctness"
_KIND_DECOMPOSE = "judge-faith-decompose"
_KIND_VERIFY = "judge-faith-verify"

_JSON_ONLY_RETRY = "上一条回复无法被解析。请只输出一个 JSON 对象，不要输出解释、前后缀或代码块标记。"

# 出处标注在拆解 prompt 里已明令丢弃，这里再做一道程序化剥离：LLM 对「不要输出 X」的
# 遵循率不是 100%，而这个 X 的格式是我们自己在生成器 prompt 里定的、正则可精确匹配，
# 属于免费的确定性收益。允许全角/半角括号、书名号内含空格、页码写成「第 3、4 页」
# 「第 3-5 页」，且出处可以不在句尾。
_CITATION_RE = re.compile(r"[（(]\s*《[^》]+》\s*第\s*[\d、,，\-—~]+\s*页\s*[)）]\s*[。；;]?")

_ABSTAIN_MARKERS = ("根据提供的资料无法回答", "无法回答该问题", "资料不足")
# 纯拒答句都很短。夹在长答案里的「资料不足」不能让整题按拒答扔掉——那会把「先说资料
# 不足、再硬答一个数」的幻觉从分母里放走；那种答案交给拆解规则 4c 逐句处理。
_ABSTAIN_MAX_CHARS = 48

_LABEL_ALIASES: dict[str, str] = {
    "CORRECT": "CORRECT",
    "PARTIAL": "PARTIAL",
    "INCORRECT": "INCORRECT",
    "ABSTAIN": "ABSTAIN",
    "部分正确": "PARTIAL",
    "正确": "CORRECT",
    "错误": "INCORRECT",
    "无法回答": "ABSTAIN",
    "拒答": "ABSTAIN",
}
# 英文枚举要求两侧不是字母：这样 "CORRECT (2)" 能认，"CORRECTED" 认不出（→ UNPARSABLE）。
# 中文别名不加这个约束——\w 包含 CJK，「部分正确」内部根本没有词边界，靠位置优先区分。
_LABEL_PATTERNS: list[tuple[re.Pattern[str], str, int]] = [
    (
        re.compile(rf"(?<![A-Za-z]){token}(?![A-Za-z])") if token.isascii() else re.compile(token),
        canonical,
        len(token),
    )
    for token, canonical in _LABEL_ALIASES.items()
]

_ORDINAL_PREFIX_RE = re.compile(r"^\d+[.、)]\s*")
_WHITESPACE_RE = re.compile(r"\s+")


# --------------------------------------------------------------------------------------
# 文本工具
# --------------------------------------------------------------------------------------


def strip_citations(answer: str) -> str:
    """剥掉「（《x.pdf》第 3 页）」这类出处标注。

    出处是关于回答自身的元陈述，不是关于文档内容的事实。留着它，拆解器会抽出
    「回答引用了第 3 页」这种断言，而它在参考资料里永远找不到依据 → 平白多一条
    not_enough_info，把 faithfulness 系统性拉低。
    """
    return _CITATION_RE.sub("", answer).strip()


def is_abstention(answer: str) -> bool:
    """判断整段回答是否为拒答。命中则不调 LLM（零成本），status="abstained"。

    拒答不是幻觉，也不是有据——它的 faithfulness 无定义，只能单列 AbstentionRate。
    DeepEval 那套「无 verdict 时返回 1.0」的反向约定明确不采：一律拒答的管线会拿满分。
    """
    text = strip_citations(answer).strip()
    if len(text) > _ABSTAIN_MAX_CHARS:
        return False
    return any(marker in text for marker in _ABSTAIN_MARKERS)


def normalize_label(raw: object) -> str | None:
    """把模型输出的标签归一到四个枚举之一，认不出返回 None（→ UNPARSABLE）。

    要认三类噪声：大小写与空白、"CORRECT (2)" 这种带分数的写法、中文标签。匹配取
    **出现位置最靠前**的枚举词，同位置取更长的那个——否则 "INCORRECT" 会被里面的
    "CORRECT" 抢走，"部分正确" 会被 "正确" 抢走，判定直接反号。
    """
    if not isinstance(raw, str):
        return None
    text = raw.strip().upper()
    if not text:
        return None
    best: tuple[int, int, str] | None = None
    for pattern, canonical, length in _LABEL_PATTERNS:
        match = pattern.search(text)
        if match is None:
            continue
        candidate = (match.start(), -length, canonical)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    return best[2] if best else None


def extract_json_object(text: str) -> dict[str, Any] | None:
    """从模型输出里抠出第一个 JSON 对象，失败返回 None。

    先试「第一个 { 到最后一个 }」（这一步顺带把 ```json 围栏和前后废话剥掉），不成再
    做一次**括号配平扫描**（识别字符串与转义）。绝不用正则去抓嵌套结构——嵌套深度不定，
    正则要么漏要么把两个相邻对象粘成一个。
    """
    if not isinstance(text, str):
        return None
    start = text.find("{")
    if start < 0:
        return None
    end = text.rfind("}")
    if end > start:
        parsed = _loads_object(text[start : end + 1])
        if parsed is not None:
            return parsed
    span = _balanced_object_span(text, start)
    return _loads_object(text[start:span]) if span else None


def _loads_object(raw: str) -> dict[str, Any] | None:
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _balanced_object_span(text: str, start: int) -> int | None:
    """返回 start 处 '{' 对应右括号的下一位下标；字符串内的括号不计。"""
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _match_key(text: str) -> str:
    """断言回抄校验用的归一化键。

    模型常把全角「，（）」写成半角、增删空格、给断言补上序号「1. 」。这些差异不代表
    错位，归一化后再比；真正的错位（条数不符或内容对不上）必须硬失败，绝不 zip 后
    静默对齐——那会把某条断言的判定理由贴到另一条上，产出看起来合理却完全错误的报告。
    """
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _ORDINAL_PREFIX_RE.sub("", normalized.strip())
    return _WHITESPACE_RE.sub("", normalized).casefold()


def merge_usage(parts: Sequence[TokenUsage], *, model: str, provider: str) -> TokenUsage:
    """把同一阶段的多次调用（重试 / 多窗口 / 断言分批）合并成一条 TokenUsage。

    本地缓存命中的那几次 requests==0，其 token 必须留在冷启动口径里（成本表要能回答
    「这条管线每问多少钱」），但不能进账单口径——用 billed_* 字段把两者分开，这正是
    schema 里给 embedding 批级部分命中准备的那对字段。
    """
    prompt = sum(u.prompt_tokens for u in parts)
    completion = sum(u.completion_tokens for u in parts)
    requests = sum(u.requests for u in parts)
    billed_in = sum(u.billed_tokens()[0] for u in parts)
    billed_out = sum(u.billed_tokens()[1] for u in parts)
    # requests==0 时 billed_tokens() 自己会短路成 (0,0)，无需冗余写字段
    explicit = requests > 0 and (billed_in != prompt or billed_out != completion)
    return TokenUsage(
        model=model,
        provider=provider,
        prompt_tokens=prompt,
        completion_tokens=completion,
        cached_tokens=sum(u.cached_tokens for u in parts),
        cache_write_tokens=sum(u.cache_write_tokens for u in parts),
        requests=requests,
        attempts=sum(u.attempts for u in parts),
        billed_prompt_tokens=billed_in if explicit else None,
        billed_completion_tokens=billed_out if explicit else None,
    )


def generator_contexts(
    record: RunRecord, chunk_by_id: Mapping[str, Chunk] | None = None
) -> list[Chunk]:
    """还原生成器**实际收到**的上下文（§7.6 铁律的落地入口）。

    优先用 meta["generator_context_chunk_ids"]（M3 接 reranker 后，检索命中顺序不再等于
    送进生成器的顺序）；该键缺失时回退到按 rank 排序的检索命中——否则 M1 跑出来的 run
    目录在 M2 直接崩。id 指向的 chunk 找不到时抛错而不是悄悄少给一块：少一块上下文会把
    有据的断言判成 not_enough_info，报告写成「幻觉」。
    """
    pool = dict(chunk_by_id or {})
    for hit in sorted(record.retrieval.hits, key=lambda h: h.rank):
        pool.setdefault(hit.chunk.chunk_id, hit.chunk)
    ids = record.meta.get("generator_context_chunk_ids")
    if not isinstance(ids, list) or not ids:
        return [hit.chunk for hit in sorted(record.retrieval.hits, key=lambda h: h.rank)]
    missing = [cid for cid in ids if cid not in pool]
    if missing:
        raise ValueError(
            f"qid={record.qid} pipeline={record.pipeline} 的 generator_context_chunk_ids "
            f"有 {len(missing)} 个 chunk 无法还原（如 {missing[0]}），"
            "请把索引期的 chunk 传入 chunk_by_id。"
        )
    return [pool[cid] for cid in ids]


# --------------------------------------------------------------------------------------
# 结果模型
# --------------------------------------------------------------------------------------

CorrectnessLabel = Literal["CORRECT", "PARTIAL", "INCORRECT", "ABSTAIN", "UNPARSABLE"]


class JudgeVerdict(BaseModel):
    """单题单管线的正确性判定，逐行落盘 runs/<exp>/judge.jsonl。"""

    qid: str
    pipeline: str
    label: CorrectnessLabel
    score: int | None = Field(default=None, description="LABEL_TO_SCORE 映射；UNPARSABLE → None")
    reason: str = ""
    missing_points: list[str] = Field(default_factory=list)
    judge_model: str = ""
    prompt_version: str = JUDGE_PROMPT_VERSION
    temperature: float = 0.0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_rmb: float = Field(default=0.0, description="由 eval.cost 回填，judge 不自己算钱")
    cached: bool = False
    raw: str = Field(default="", description="原始输出全文：争议复核与事后重解析的唯一依据")
    answer_char_len: int = Field(default=0, description="长度偏差诊断：corr(长度, 分数) 分桶用")
    error: str = Field(default="", description="非空表示这条是 API/网络失败，不是模型没按格式输出")


class Verdict(str, Enum):
    """str 枚举而不是 0/1 整数：整数 verdict 跟在中文 reason 后面时，模型很容易写成
    "1" / "是" / true 混着来；字符串枚举 + pydantic 能让非法值直接报错，而不是静默变成 0。
    """

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    NOT_ENOUGH_INFO = "not_enough_info"


class StatementVerdict(BaseModel):
    """一条断言的判定。字段顺序即生成顺序：先 reason 后 verdict（强制一步 CoT）。"""

    statement: str
    reason: str = ""
    verdict: Verdict

    @field_validator("verdict", mode="before")
    @classmethod
    def _normalize_verdict(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower().replace(" ", "_").replace("-", "_")
        return value


FaithStatus = Literal[
    "ok", "abstained", "empty_answer", "no_statements", "no_judgeable_context", "judge_failed"
]


class FaithfulnessResult(BaseModel):
    """单题单管线的忠实度结果，逐行落盘 runs/<exp>/faithfulness.jsonl。

    status != "ok" 时 score 与 contradiction_rate 恒为 None，**绝不写 0 或 1**：
    「无法判定」与「判定为不忠实」是两件事，写成 0 会把拒答的管线打成幻觉冠军。
    """

    qid: str
    pipeline: str
    status: FaithStatus
    statements: list[StatementVerdict] = Field(default_factory=list)
    score: float | None = Field(default=None, description="F_q = n_supported / k_q")
    contradiction_rate: float | None = Field(default=None, description="C_q = n_contradicted / k_q")
    judge_model: str = ""
    prompt_version: str = FAITHFULNESS_PROMPT_VERSION
    context_mode: Literal["chunk_text", "page_text_proxy"] = "chunk_text"
    context_chunk_ids: list[str] = Field(default_factory=list, description="判定时实际用的上下文")
    context_windows: int = Field(default=1, description=">1 表示上下文超长走了多窗口分判")
    window_conflicts: list[int] = Field(
        default_factory=list, description="多窗口互相矛盾的断言下标：检索自相冲突的信号，不吞掉"
    )
    n_statements_dropped: int = Field(
        default=0, description="超过 max_statements 被丢弃的断言数；>0 说明这题只测了一部分"
    )
    judge_calls: int = Field(default=0, description="真实发出的 API 调用数（缓存命中为 0）")
    usage: dict[str, TokenUsage] = Field(default_factory=dict)
    cost_rmb: float = Field(default=0.0, description="由 eval.cost 回填")
    cached: bool = Field(default=False, description="两阶段全部命中本地缓存")
    raw: dict[str, str] = Field(default_factory=dict, description="两次调用的原始文本")
    error: str = ""

    @property
    def n_statements(self) -> int:
        return len(self.statements)

    @property
    def n_supported(self) -> int:
        return sum(1 for s in self.statements if s.verdict is Verdict.SUPPORTED)

    @property
    def n_contradicted(self) -> int:
        return sum(1 for s in self.statements if s.verdict is Verdict.CONTRADICTED)

    def is_grounded(self) -> bool | None:
        """「有据」= 全部断言 supported 且无矛盾。status != ok 时返回 None。

        这是**定义**不是调出来的阈值——一旦写成 F_q >= 0.8，就得回答「为什么不是 0.75」。
        报告里的 3×2 列联表（正确性 0/1/2 × 有据/无据）用的就是它。
        """
        if self.status != "ok":
            return None
        return self.score == 1.0 and self.contradiction_rate == 0.0


class _CorrectnessPayload(BaseModel):
    """模型输出的结构校验。label 用 Literal 而不是裸 str：拼错的枚举必须报错，
    否则一个 "CORRECTED" 会被 LABEL_TO_SCORE.get 静默映射成 None 再变成 0 分。"""

    model_config = ConfigDict(extra="ignore")

    reason: str = ""
    missing_points: list[str] = Field(default_factory=list)
    label: Literal["CORRECT", "PARTIAL", "INCORRECT", "ABSTAIN"]

    @field_validator("label", mode="before")
    @classmethod
    def _normalize(cls, value: object) -> object:
        return normalize_label(value) or value

    @field_validator("reason", mode="before")
    @classmethod
    def _coerce_reason(cls, value: object) -> str:
        return "" if value is None else str(value)

    @field_validator("missing_points", mode="before")
    @classmethod
    def _coerce_points(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, list):
            return [str(v) for v in value if str(v).strip()]
        return [str(value)]


class _DecomposePayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    statements: list[str] = Field(default_factory=list)

    @field_validator("statements", mode="before")
    @classmethod
    def _coerce(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if not isinstance(value, list):
            raise ValueError("statements 必须是数组")
        out: list[str] = []
        for item in value:
            text = item.get("statement") if isinstance(item, dict) else item
            if isinstance(text, str) and text.strip():
                out.append(text.strip())
        return out


class _VerifyPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    verdicts: list[StatementVerdict] = Field(default_factory=list)


# --------------------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------------------


class CorrectnessStageConfig(BaseModel):
    """正确性阶段只有一个旋钮。与 faithfulness 分成两个模型而不是共用一个：共用的话，
    在 correctness 段里写 max_statements 会被静默接受却毫无作用——看起来生效的配置最坑。"""

    model_config = ConfigDict(extra="forbid")

    max_tokens: int = 512


class FaithfulnessStageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_tokens: int = 2048
    max_statements: int = 12
    max_context_tokens: int = 24_000


class JudgeSettings(BaseModel):
    """judge.yaml 的 judge 段。

    judge **不进** pipeline.py 的组件注册表：它是测量仪器，不是被测系统的部件。放进去
    就等于允许「P1 用宽松 judge、P2 用严格 judge」这种破坏可比性的配置——用结构把错误
    用法变成不可能。
    """

    model_config = ConfigDict(extra="forbid")

    provider: str = ""
    base_url: str
    model: str
    api_key_env: str
    temperature: float = 0.0
    enable_thinking: bool | None = None
    concurrency: int = 4
    timeout: float = 180.0
    correctness: CorrectnessStageConfig = Field(default_factory=CorrectnessStageConfig)
    faithfulness: FaithfulnessStageConfig = Field(default_factory=FaithfulnessStageConfig)


class JudgeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    judge: JudgeSettings


def load_judge_config(path: str | Path | None = None) -> JudgeSettings:
    """加载 judge 配置，默认读包内 configs/judge.yaml。"""
    if path is None:
        path = Path(__file__).resolve().parent.parent / "configs" / "judge.yaml"
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"judge 配置文件不存在: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not data:
        raise ValueError(f"judge 配置文件为空: {path}")
    return JudgeConfig.model_validate(data).judge


# --------------------------------------------------------------------------------------
# 共用的 HTTP / 缓存 / 解析层
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _ChatResult:
    content: str
    usage: TokenUsage
    finish_reason: str
    cached: bool


class _JudgeParseError(RuntimeError):
    """模型输出无法解析成约定结构（含重试后仍失败）。不是 API 错误。"""


class _BaseJudge:
    """两个 judge 共用的 HTTP + 缓存 + 并发骨架，范式照搬 generators/deepseek.py。

    缓存 payload 含全部影响输出的因素（含 prompt 版本与 max_tokens——截断会改变结果，
    必须进 key）；命中时回填归档 usage 并置 requests=0；transport 是测试缝。
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        *,
        provider: str = "",
        temperature: float = 0.0,
        max_tokens: int = 512,
        concurrency: int = 4,
        enable_thinking: bool | None = None,
        cache_dir: str | None = None,
        timeout: float = 180.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if max_tokens < 1:
            raise ValueError(f"max_tokens 必须为正数，得到 {max_tokens}")
        if concurrency < 1:
            raise ValueError(f"concurrency 必须为正数，得到 {concurrency}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.provider = provider
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.concurrency = concurrency
        # SiliconFlow 的非标准扩展参数：进 payload 就进缓存 key，换一个值全部缓存失效。
        # judge 一律 false——思考型模型的 reasoning token 是否计 output 计费，价格页上
        # 没有说明（已核过），成本就算不准。None 表示不发这个字段（兼容其他 provider）。
        self.enable_thinking = enable_thinking
        self.timeout = timeout
        self.cache_dir = cache_dir
        self._cache = DiskCache(cache_dir)
        self._transport = transport

    async def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        kind: str,
        prompt_version: str,
        max_tokens: int,
        client: httpx.AsyncClient | None = None,
    ) -> _ChatResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if self.enable_thinking is not None:
            payload["enable_thinking"] = self.enable_thinking
        cache_key = DiskCache.make_key(
            {
                "kind": kind,  # 不改 kind 就可能与生成器撞同一条缓存
                "prompt_version": prompt_version,  # 冗余但故意：便于人读缓存与审计
                "base_url": self.base_url,
                **payload,
            }
        )
        cached = self._cache.get(CACHE_NAMESPACE, cache_key)
        if isinstance(cached, dict) and isinstance(cached.get("content"), str):
            return _ChatResult(
                content=cached["content"],
                usage=cached_usage(cached.get("usage"), model=self.model, provider=self.provider),
                finish_reason=str(cached.get("finish_reason") or ""),
                cached=True,
            )
        # 结构不符（缓存文件被截断/篡改）按未命中处理，与 DiskCache 的降级策略一致

        api_key = require_api_key(self.api_key_env)
        async with AsyncExitStack() as stack:
            if client is None:
                client = await stack.enter_async_context(
                    httpx.AsyncClient(timeout=self.timeout, transport=self._transport)
                )
            data = await post_json(
                client,
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                payload=payload,
            )
        choices = data.get("choices") or []
        if not choices:
            raise ApiError(f"judge 响应缺少 choices：{str(data)[:300]}")
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        finish_reason = str(choices[0].get("finish_reason") or "")
        usage = usage_from_response(self.model, data, provider=self.provider)
        if not isinstance(content, str):
            content = ""
        if content.strip():
            # 空响应不写缓存：一次网关抖动会把「这题判不出来」永久钉死在磁盘上
            self._cache.set(
                CACHE_NAMESPACE,
                cache_key,
                {"content": content, "finish_reason": finish_reason, "usage": usage.model_dump()},
            )
        return _ChatResult(content=content, usage=usage, finish_reason=finish_reason, cached=False)


    async def _gather(self, factories: Sequence[Callable[[], Any]]) -> list[Any]:
        """带信号量的并发执行。信号量在这里创建而不是 __init__：跨 asyncio.run 复用同一个
        judge 实例时，绑在旧事件循环上的信号量会直接报错。"""
        semaphore = asyncio.Semaphore(self.concurrency)

        async def run(factory: Callable[[], Any]) -> Any:
            async with semaphore:
                return await factory()

        return list(await asyncio.gather(*(run(f) for f in factories)))


# --------------------------------------------------------------------------------------
# 答案正确性
# --------------------------------------------------------------------------------------


class CorrectnessJudge(_BaseJudge):
    """参考答案锚定的单答案打分（single-answer grading with reference）。

    位置偏差是 pairwise 设定的产物（只调换顺序就能让弱模型「赢」八成对局），我们不做
    pairwise，只需固定字段顺序 问题→参考答案→待评答案。
    """

    @classmethod
    def from_settings(
        cls,
        settings: JudgeSettings,
        *,
        cache_dir: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> CorrectnessJudge:
        return cls(
            base_url=settings.base_url,
            model=settings.model,
            api_key_env=settings.api_key_env,
            provider=settings.provider,
            temperature=settings.temperature,
            max_tokens=settings.correctness.max_tokens,
            concurrency=settings.concurrency,
            enable_thinking=settings.enable_thinking,
            timeout=settings.timeout,
            cache_dir=cache_dir,
            transport=transport,
        )

    def build_messages(
        self, question: str, reference_answer: str, answer: str
    ) -> list[dict[str, str]]:
        """[system] + few-shot + [user]。few-shot 作为稳定前缀更易命中 provider 的 prefix cache。"""
        user = CORRECTNESS_USER_TEMPLATE.format(
            question=question, reference_answer=reference_answer, answer=answer
        )
        return [
            {"role": "system", "content": CORRECTNESS_SYSTEM},
            *CORRECTNESS_FEWSHOT,
            {"role": "user", "content": user},
        ]

    async def judge(
        self,
        query: Query,
        answer: str,
        *,
        pipeline: str,
        client: httpx.AsyncClient | None = None,
    ) -> JudgeVerdict | None:
        """判定一条答案。reference_answer 缺失 → 返回 None（跳过，零请求，计 n_skipped）。

        签名里**故意没有** contexts 参数：用类型签名把「correctness 不看检索上下文」这个
        决定固化下来，比写注释可靠。塞了上下文，judge 会被上下文说服，把「上下文支持但
        与参考矛盾」的答案判对，correctness 与 faithfulness 就此纠缠成一个指标。
        """
        reference = (query.reference_answer or "").strip()
        unanswerable = bool(query.meta.get("unanswerable")) or (bool(reference) and is_abstention(reference))
        if unanswerable:
            abstained = not answer.strip() or is_abstention(answer)
            label_u: CorrectnessLabel = "CORRECT" if abstained else "INCORRECT"
            reason_u = (
                "不可回答题正确拒答（零成本规则判定）"
                if abstained
                else "不可回答题未拒答，发生无依据幻觉作答"
            )
            return JudgeVerdict(
                qid=query.qid,
                pipeline=pipeline,
                label=label_u,
                score=LABEL_TO_SCORE[label_u],
                reason=reason_u,
                missing_points=[] if abstained else [reference or "应当明确拒答"],
                judge_model=self.model,
                temperature=self.temperature,
                usage=TokenUsage(model=self.model, provider=self.provider, requests=0),
                cached=True,
                raw="",
                answer_char_len=len(answer),
            )
        if not reference:
            return None

        messages = self.build_messages(query.question, reference, answer)
        parts: list[TokenUsage] = []
        raws: list[str] = []
        parsed: _CorrectnessPayload | None = None
        for attempt in range(2):
            if attempt:
                # 解析失败重试一次：只追加一条 user 指令，不回灌模型自己的坏输出
                messages = [*messages, {"role": "user", "content": _JSON_ONLY_RETRY}]
            result = await self._chat(
                messages,
                kind=_KIND_CORRECTNESS,
                prompt_version=JUDGE_PROMPT_VERSION,
                max_tokens=self.max_tokens,
                client=client,
            )
            parts.append(result.usage)
            raws.append(result.content)
            parsed = _parse_correctness(result.content)
            if parsed is not None:
                break

        label: CorrectnessLabel = parsed.label if parsed else "UNPARSABLE"
        return JudgeVerdict(
            qid=query.qid,
            pipeline=pipeline,
            label=label,
            # UNPARSABLE 记 None 而不是 0：那是 judge 自己没按格式输出，与答案对错无关
            score=LABEL_TO_SCORE[label] if parsed else None,
            reason=parsed.reason if parsed else "",
            missing_points=parsed.missing_points if parsed else [],
            judge_model=self.model,
            temperature=self.temperature,
            usage=merge_usage(parts, model=self.model, provider=self.provider),
            cached=all(u.requests == 0 for u in parts),
            raw=raws[-1] if raws else "",
            answer_char_len=len(answer),
        )

    async def judge_all(
        self, items: Sequence[tuple[Query, str]], *, pipeline: str
    ) -> list[JudgeVerdict | None]:
        """并发判定一批 (问题, 答案)，保持输入顺序。

        单条失败不能毁掉整轮：API 错误就地降级成一条带 error 的 UNPARSABLE 记录（同样
        不计分），让另外 299 题的结果留下来。judge 是唯一对每个 (qid × pipeline) 都发
        请求的组件，重跑代价最高。
        """

        async def one(query: Query, answer: str) -> JudgeVerdict | None:
            try:
                return await self.judge(query, answer, pipeline=pipeline, client=client)
            except Exception as exc:  # noqa: BLE001 —— 失败隔离，异常类型不重要，记下来即可
                return JudgeVerdict(
                    qid=query.qid,
                    pipeline=pipeline,
                    label="UNPARSABLE",
                    score=None,
                    judge_model=self.model,
                    temperature=self.temperature,
                    answer_char_len=len(answer),
                    error=f"{type(exc).__name__}: {exc}",
                )

        async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
            return await self._gather([_bind(one, q, a) for q, a in items])


def _parse_correctness(text: str) -> _CorrectnessPayload | None:
    data = extract_json_object(text)
    if data is None:
        return None
    try:
        return _CorrectnessPayload.model_validate(data)
    except Exception:
        return None


def _bind(func: Callable[..., Any], *args: Any) -> Callable[[], Any]:
    """把参数绑进无参工厂，供 _gather 逐个 await（不提前创建协程，避免未 await 警告）。"""

    async def call() -> Any:
        return await func(*args)

    return call


# --------------------------------------------------------------------------------------
# 忠实度
# --------------------------------------------------------------------------------------


class FaithfulnessJudge(_BaseJudge):
    """decompose-then-verify：每题固定 2 次 LLM 调用（多窗口时 1+w）。

    不选 SAFE 那种「每条 fact 一次调用」：我们的证据是封闭的检索上下文，不需要联网搜索，
    逐条调用只是把同一份 5k token 上下文重复送 k 次（k=8 时成本约 8 倍）。批量判定的已知
    代价是跨条锚定（前几条判 supported 后，后面倾向惯性跟随），用「每条独立判定」的显式
    指令 + 断言上限 12 + temperature=0 缓解，并在 README 写明这是与 SAFE/FActScore 的取舍差异。
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        *,
        provider: str = "",
        temperature: float = 0.0,
        max_statements: int = 12,
        max_tokens: int = 2048,
        max_context_tokens: int = 24_000,
        concurrency: int = 4,
        enable_thinking: bool | None = None,
        cache_dir: str | None = None,
        timeout: float = 180.0,
        transport: httpx.AsyncBaseTransport | None = None,
        token_counter: Callable[[str], int] | None = None,
        tokenizer_model: str | None = None,
    ) -> None:
        super().__init__(
            base_url,
            model,
            api_key_env,
            provider=provider,
            temperature=temperature,
            max_tokens=max_tokens,
            concurrency=concurrency,
            enable_thinking=enable_thinking,
            cache_dir=cache_dir,
            timeout=timeout,
            transport=transport,
        )
        if max_statements < 1:
            raise ValueError(f"max_statements 必须为正数，得到 {max_statements}")
        if max_context_tokens < 1:
            raise ValueError(f"max_context_tokens 必须为正数，得到 {max_context_tokens}")
        self.max_statements = max_statements
        self.max_context_tokens = max_context_tokens
        self.tokenizer_model = tokenizer_model
        self._token_counter = token_counter

    @classmethod
    def from_settings(
        cls,
        settings: JudgeSettings,
        *,
        cache_dir: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        token_counter: Callable[[str], int] | None = None,
    ) -> FaithfulnessJudge:
        return cls(
            base_url=settings.base_url,
            model=settings.model,
            api_key_env=settings.api_key_env,
            provider=settings.provider,
            temperature=settings.temperature,
            max_tokens=settings.faithfulness.max_tokens,
            max_statements=settings.faithfulness.max_statements,
            max_context_tokens=settings.faithfulness.max_context_tokens,
            concurrency=settings.concurrency,
            enable_thinking=settings.enable_thinking,
            timeout=settings.timeout,
            cache_dir=cache_dir,
            transport=transport,
            token_counter=token_counter,
        )

    def decompose_messages(self, question: str, answer: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": DECOMPOSE_SYSTEM},
            *DECOMPOSE_FEWSHOT,
            {
                "role": "user",
                "content": DECOMPOSE_USER_TEMPLATE.format(question=question, answer=answer),
            },
        ]

    def verify_messages(
        self, contexts: Sequence[Chunk], statements: Sequence[str]
    ) -> list[dict[str, str]]:
        """判定消息。上下文渲染必须走 core.context，与生成器字节一致（§7.6 铁律）。"""
        return self._verify_messages(render_context_blocks(list(contexts)), statements)

    def _verify_messages(
        self, context_blocks: str, statements: Sequence[str]
    ) -> list[dict[str, str]]:
        numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(statements, start=1))
        return [
            {"role": "system", "content": VERIFY_SYSTEM},
            *VERIFY_FEWSHOT,
            {
                "role": "user",
                "content": VERIFY_USER_TEMPLATE.format(
                    context_blocks=context_blocks, numbered_statements=numbered
                ),
            },
        ]

    async def score(
        self,
        record: RunRecord,
        contexts: Sequence[Chunk],
        *,
        context_mode: Literal["chunk_text", "page_text_proxy"] = "chunk_text",
        client: httpx.AsyncClient | None = None,
    ) -> FaithfulnessResult:
        """判定一条答案的忠实度。

        context_mode="page_text_proxy" 用于 P3 视觉管线：judge 读同样那几页的 PyMuPDF
        文本作代理上下文。给 P3 换 VL judge 会让 judge 在管线间不同、跨管线不可比，直接
        否决；代理方案可比，代价是解析抽不出内容时不能冒充「不忠实」——真扫描件抽出空
        文本一律 status="no_judgeable_context"，报「n/a」而不是 0。scan 桶正是「只有 P3
        能用」这个结论的所在，在这里造假会毁掉整个项目的可信度。
        """
        answer = record.answer or ""
        usage: dict[str, TokenUsage] = {}
        raw: dict[str, str] = {}

        def build(status: FaithStatus, **extra: Any) -> FaithfulnessResult:
            return FaithfulnessResult(
                qid=record.qid,
                pipeline=record.pipeline,
                status=status,
                judge_model=self.model,
                context_mode=context_mode,
                usage=usage,
                raw=raw,
                **extra,
            )

        if not answer.strip():
            return build("empty_answer")
        if is_abstention(answer):
            return build("abstained")
        if not any(chunk.text.strip() for chunk in contexts):
            # 整份上下文没有一个字可判：P3 扫描件的诚实出口。**不过滤个别空块**——
            # 过滤会改变编号与渲染字节，判定的就不再是生成器看到的那份资料了。
            return build("no_judgeable_context")

        calls = [0]
        try:
            statements, dropped = await self._decompose(
                record.question, strip_citations(answer), usage, raw, calls, client
            )
            if not statements:
                return build(
                    "no_statements", n_statements_dropped=dropped, judge_calls=calls[0]
                )
            windows = self._split_contexts(list(contexts))
            per_window: list[list[StatementVerdict]] = []
            for index, window in enumerate(windows):
                per_window.append(
                    await self._verify_window(
                        render_context_blocks(window), statements, usage, raw, calls, index, client
                    )
                )
        except _JudgeParseError as exc:
            return build("judge_failed", error=str(exc), judge_calls=calls[0])

        verdicts, conflicts = _merge_windows(per_window)
        total = len(verdicts)
        supported = sum(1 for v in verdicts if v.verdict is Verdict.SUPPORTED)
        contradicted = sum(1 for v in verdicts if v.verdict is Verdict.CONTRADICTED)
        return build(
            "ok",
            statements=verdicts,
            score=supported / total,
            contradiction_rate=contradicted / total,
            context_chunk_ids=[chunk.chunk_id for chunk in contexts],
            context_windows=len(windows),
            window_conflicts=conflicts,
            n_statements_dropped=dropped,
            judge_calls=calls[0],
            cached=calls[0] == 0,
        )

    async def score_all(
        self,
        items: Sequence[tuple[RunRecord, Sequence[Chunk]]],
        *,
        context_mode: Literal["chunk_text", "page_text_proxy"] = "chunk_text",
    ) -> list[FaithfulnessResult]:
        """并发判定一批记录，保持输入顺序；单条失败降级为 judge_failed（不计入分母）。"""

        async def one(record: RunRecord, contexts: Sequence[Chunk]) -> FaithfulnessResult:
            try:
                return await self.score(
                    record, contexts, context_mode=context_mode, client=client
                )
            except Exception as exc:  # noqa: BLE001 —— 失败隔离
                return FaithfulnessResult(
                    qid=record.qid,
                    pipeline=record.pipeline,
                    status="judge_failed",
                    judge_model=self.model,
                    context_mode=context_mode,
                    error=f"{type(exc).__name__}: {exc}",
                )

        async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
            return await self._gather([_bind(one, r, c) for r, c in items])

    async def _decompose(
        self,
        question: str,
        answer: str,
        usage: dict[str, TokenUsage],
        raw: dict[str, str],
        calls: list[int],
        client: httpx.AsyncClient | None,
    ) -> tuple[list[str], int]:
        messages = self.decompose_messages(question, answer)
        parts: list[TokenUsage] = []
        statements: list[str] | None = None
        content = ""
        for attempt in range(2):
            if attempt:
                messages = [*messages, {"role": "user", "content": _JSON_ONLY_RETRY}]
            result = await self._chat(
                messages,
                kind=_KIND_DECOMPOSE,
                prompt_version=FAITHFULNESS_PROMPT_VERSION,
                max_tokens=self.max_tokens,
                client=client,
            )
            parts.append(result.usage)
            calls[0] += result.usage.requests
            content = result.content
            data = extract_json_object(content)
            if data is not None:
                try:
                    statements = _DecomposePayload.model_validate(data).statements
                    break
                except Exception:
                    statements = None
        usage["faith_decompose"] = merge_usage(parts, model=self.model, provider=self.provider)
        raw["decompose"] = content
        if statements is None:
            raise _JudgeParseError("断言拆解输出无法解析成 {\"statements\": [...]}")
        dropped = max(0, len(statements) - self.max_statements)
        return statements[: self.max_statements], dropped

    async def _verify_window(
        self,
        context_blocks: str,
        statements: Sequence[str],
        usage: dict[str, TokenUsage],
        raw: dict[str, str],
        calls: list[int],
        window_index: int,
        client: httpx.AsyncClient | None,
    ) -> list[StatementVerdict]:
        parts: list[TokenUsage] = []
        raws: list[str] = []
        try:
            return await self._verify_batch(
                context_blocks, list(statements), parts, raws, calls, client
            )
        finally:
            # 判定失败也要记账：那两次调用真的花了钱，不记就无法解释 judge 的账单，
            # 也看不出「这轮有多少钱花在了判不出来的题上」。
            previous = usage.get("faith_verify")
            usage["faith_verify"] = merge_usage(
                ([previous] if previous else []) + parts, model=self.model, provider=self.provider
            )
            key = "verify" if window_index == 0 else f"verify_w{window_index + 1}"
            raw[key] = "\n".join(raws)

    async def _verify_batch(
        self,
        context_blocks: str,
        statements: list[str],
        parts: list[TokenUsage],
        raws: list[str],
        calls: list[int],
        client: httpx.AsyncClient | None,
    ) -> list[StatementVerdict]:
        """判定一批断言，返回与输入等长同序的结果；无法可靠对齐时抛 _JudgeParseError。"""
        messages = self._verify_messages(context_blocks, statements)
        for attempt in range(2):
            if attempt:
                messages = [*messages, {"role": "user", "content": _JSON_ONLY_RETRY}]
            result = await self._chat(
                messages,
                kind=_KIND_VERIFY,
                prompt_version=FAITHFULNESS_PROMPT_VERSION,
                max_tokens=self.max_tokens,
                client=client,
            )
            parts.append(result.usage)
            calls[0] += result.usage.requests
            raws.append(result.content)
            if result.finish_reason == "length" and len(statements) > 1:
                # 12 条断言 ×（逐字回抄 + 中文 reason）很容易撑爆 max_tokens。对半切成两批
                # 重判，上下文重发一次，成本翻倍但可接受——截断的输出对齐不了，只能整题作废。
                mid = len(statements) // 2
                head = await self._verify_batch(
                    context_blocks, statements[:mid], parts, raws, calls, client
                )
                tail = await self._verify_batch(
                    context_blocks, statements[mid:], parts, raws, calls, client
                )
                return head + tail
            verdicts = _parse_verdicts(result.content, statements)
            if verdicts is not None:
                return verdicts
        raise _JudgeParseError(
            f"判定输出与 {len(statements)} 条断言无法对齐（条数、顺序或 JSON 结构不符）"
        )

    def _split_contexts(self, contexts: list[Chunk]) -> list[list[Chunk]]:
        """渲染后超 max_context_tokens 就切窗口，**绝不截断**（§7.6 铁律）。

        单块自身就超限时它独占一个窗口——仍然整块发出去。为省一点钱去截上下文，换来的
        是指标失真，这笔交易极不划算（200 题 × 3 管线的 judge 全部成本也就 ¥7~8）。
        """
        sizes = [self._count_tokens(render_context_blocks([chunk])) for chunk in contexts]
        if sum(sizes) <= self.max_context_tokens:
            return [contexts]
        windows: list[list[Chunk]] = []
        current: list[Chunk] = []
        current_size = 0
        for chunk, size in zip(contexts, sizes, strict=True):
            if current and current_size + size > self.max_context_tokens:
                windows.append(current)
                current, current_size = [], 0
            current.append(chunk)
            current_size += size
        if current:
            windows.append(current)
        return windows

    def _count_tokens(self, text: str) -> int:
        if self._token_counter is None:
            self._token_counter = self._load_token_counter()
        return self._token_counter(text)

    def _load_token_counter(self) -> Callable[[str], int]:
        """默认用 embedding 模型自己的 tokenizer 量长度（与切块口径一致）。

        延迟到第一次真正需要时才加载：它可能触发一次下载，而绝大多数运行根本用不到
        多窗口。加载失败（离线且没有本地资产）退化成字符数——只影响「切不切窗口」这个
        决定，不影响任何分数，比让一轮评测崩在 tokenizer 下载上要好。
        """
        from ragdoctor.chunkers.tokenizer import load_tokenizer

        try:
            return load_tokenizer(self.tokenizer_model, self.cache_dir).count
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"tokenizer 加载失败（{exc}），上下文长度改用字符数估计，可能多切几个窗口。",
                stacklevel=2,
            )
            return len


def _parse_verdicts(text: str, statements: Sequence[str]) -> list[StatementVerdict] | None:
    """解析判定输出并按**下标**对齐，回抄文本只做校验。

    条数不符或归一化后回抄对不上 → 返回 None（上层重试一次后整题 judge_failed）。绝不
    zip 后静默对齐：错位会把某条断言的理由贴到另一条上，产出看起来合理却完全错误的报告。
    """
    data = extract_json_object(text)
    if data is None:
        return None
    try:
        parsed = _VerifyPayload.model_validate(data).verdicts
    except Exception:
        return None
    if len(parsed) != len(statements):
        return None
    aligned: list[StatementVerdict] = []
    for verdict, statement in zip(parsed, statements, strict=True):
        if _match_key(verdict.statement) != _match_key(statement):
            return None
        # 存回原始断言文本：后续列联表与人工标注都以拆解器的原文为准
        aligned.append(verdict.model_copy(update={"statement": statement}))
    return aligned


# 多窗口合并优先级：supported > contradicted > not_enough_info。
# 两个窗口互相矛盾说明检索结果自相冲突，这本身是有价值的信号，记 flag 而不是悄悄吞掉。
_MERGE_PRIORITY = {Verdict.SUPPORTED: 2, Verdict.CONTRADICTED: 1, Verdict.NOT_ENOUGH_INFO: 0}


def _merge_windows(
    per_window: list[list[StatementVerdict]],
) -> tuple[list[StatementVerdict], list[int]]:
    if len(per_window) == 1:
        return per_window[0], []
    merged: list[StatementVerdict] = []
    conflicts: list[int] = []
    for index in range(len(per_window[0])):
        candidates = [window[index] for window in per_window]
        best = max(candidates, key=lambda v: _MERGE_PRIORITY[v.verdict])
        seen = {v.verdict for v in candidates}
        if Verdict.SUPPORTED in seen and Verdict.CONTRADICTED in seen:
            conflicts.append(index)
        merged.append(best)
    return merged, conflicts


# --------------------------------------------------------------------------------------
# 聚合
# --------------------------------------------------------------------------------------


class CorrectnessStats(BaseModel):
    """一个桶（或全局）的正确性汇总。

    n_skipped / n_failed 都**不进分母**且必须单列：把 UNPARSABLE 记 0 分是拿 judge 的
    失败冤枉管线，把 reference_answer 缺失记 0 分是拿数据的缺口冤枉管线。
    """

    n_total: int
    n_judged: int
    n_skipped: int = Field(default=0, description="reference_answer 缺失，零请求跳过")
    n_failed: int = Field(default=0, description="UNPARSABLE：judge 自己没按格式输出")
    correctness: float | None = Field(default=None, description="Σscore / (2·n_judged)")
    exact_rate: float | None = Field(default=None, description="防「靠部分对刷分」")
    abstain_rate: float | None = None
    label_counts: dict[str, int] = Field(default_factory=dict)
    mean_answer_char_len: float | None = Field(
        default=None, description="长度偏差诊断：长答案更容易蹭中要点，把 PARTIAL 蹭成 CORRECT"
    )


def aggregate_correctness(verdicts: Sequence[JudgeVerdict | None]) -> CorrectnessStats:
    """聚合正确性。序列里的 None 元素 = reference_answer 缺失被跳过的题。

    Correctness = Σscore / (2·n_judged)，n_judged 只数解析成功的判定。
    """
    judged = [v for v in verdicts if v is not None and v.label != "UNPARSABLE"]
    n_judged = len(judged)
    counts: dict[str, int] = {}
    for verdict in verdicts:
        if verdict is not None:
            counts[verdict.label] = counts.get(verdict.label, 0) + 1
    scores = [v.score for v in judged]
    if any(s is None for s in scores):
        raise ValueError("解析成功的判定必须有分数，出现 score=None 说明标签映射有 bug")
    return CorrectnessStats(
        n_total=len(verdicts),
        n_judged=n_judged,
        n_skipped=sum(1 for v in verdicts if v is None),
        n_failed=counts.get("UNPARSABLE", 0),
        correctness=sum(scores) / (2 * n_judged) if n_judged else None,
        exact_rate=sum(1 for s in scores if s == 2) / n_judged if n_judged else None,
        abstain_rate=counts.get("ABSTAIN", 0) / n_judged if n_judged else None,
        label_counts=counts,
        mean_answer_char_len=(
            sum(v.answer_char_len for v in judged) / n_judged if n_judged else None
        ),
    )


class FaithBucketStats(BaseModel):
    """一个桶（或全局）的忠实度汇总。

    Coverage 必须紧挨着 headline 打印：faithfulness 只在 status=="ok" 的题上有定义，
    不报 Coverage 的话，一条「大部分题都判不了、剩下几题恰好全对」的管线会顶着 1.00 出现。
    """

    n_total: int
    n_ok: int
    n_abstained: int = 0
    n_failed: int = 0
    n_no_context: int = 0
    faithfulness: float | None = Field(default=None, description="macro：mean_{q∈ok} F_q")
    contradiction_rate: float | None = None
    coverage: float | None = Field(default=None, description="|Q_ok| / |Q|")
    abstention_rate: float | None = None
    mean_claims: float | None = Field(
        default=None, description="答案长度的对照列：k_q=1 时 F_q∈{0,1}，macro 方差极大"
    )
    faithfulness_micro: float | None = Field(default=None, description="Σn_sup / Σk_q，附录用")
    status_counts: dict[str, int] = Field(default_factory=dict)


def aggregate_faithfulness(results: Sequence[FaithfulnessResult]) -> FaithBucketStats:
    """聚合忠实度。先按 status 过滤再求均值，并把各类计数一起返回——从结构上消灭
    「None 当 0」：分母是 |Q_ok| 而不是 |Q|，两者的差由 Coverage 显式呈现。"""
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    ok = [r for r in results if r.status == "ok"]
    if any(r.score is None or r.contradiction_rate is None for r in ok):
        raise ValueError("status=='ok' 的结果必须有 score/contradiction_rate，出现 None 是 bug")
    n_total = len(results)
    n_ok = len(ok)
    total_claims = sum(r.n_statements for r in ok)
    return FaithBucketStats(
        n_total=n_total,
        n_ok=n_ok,
        n_abstained=counts.get("abstained", 0),
        n_failed=counts.get("judge_failed", 0),
        n_no_context=counts.get("no_judgeable_context", 0),
        faithfulness=sum(r.score for r in ok) / n_ok if n_ok else None,
        contradiction_rate=sum(r.contradiction_rate for r in ok) / n_ok if n_ok else None,
        coverage=n_ok / n_total if n_total else None,
        abstention_rate=counts.get("abstained", 0) / n_total if n_total else None,
        mean_claims=total_claims / n_ok if n_ok else None,
        faithfulness_micro=(
            sum(r.n_supported for r in ok) / total_claims if total_claims else None
        ),
        status_counts=counts,
    )
