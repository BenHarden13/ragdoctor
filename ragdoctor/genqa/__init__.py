"""genqa 组件包：按页喂 LLM 合成 QA，并用过滤流水线守住合成数据的质量下限。

三个模块的分工：`prompts` 只放 prompt 与版本号，`filters` 是零网络的纯函数判据，
`generate` 负责 LLM 调用与编排。依赖方向单向：generate → filters → prompts。
"""

from ragdoctor.genqa.filters import (
    FilterVerdict,
    RejectReason,
    apply_rule_filters,
    derive_evidence,
    locate_quote,
)
from ragdoctor.genqa.generate import (
    ChatClient,
    GenQAOptions,
    GenQAQuota,
    GenQAReport,
    GenQASettings,
    QACandidate,
    QAGenerator,
    QuotaSlot,
    RoundTripValidator,
    Window,
    build_genqa_clients,
    critic_gate,
    load_genqa_config,
    make_qid,
    plan_quota,
    plan_windows,
    synthesize,
    write_qa_jsonl,
)

__all__ = [
    "ChatClient",
    "FilterVerdict",
    "GenQAOptions",
    "GenQAQuota",
    "GenQAReport",
    "GenQASettings",
    "QACandidate",
    "QAGenerator",
    "QuotaSlot",
    "RejectReason",
    "RoundTripValidator",
    "Window",
    "apply_rule_filters",
    "build_genqa_clients",
    "load_genqa_config",
    "critic_gate",
    "derive_evidence",
    "locate_quote",
    "make_qid",
    "plan_quota",
    "plan_windows",
    "synthesize",
    "write_qa_jsonl",
]
