"""出处页码引用准确率评测（ALCE 风格 Citation Precision / Recall / F1 + 幽灵页码检测）。

为什么单独评「出处引用」（与检索指标、忠实度正交）：
1. 检索命中了第 2 页、数字也答对了，但模型把末尾出处瞎写成「第 1 页」或根本漏标出处——
   在金融、政务、医疗规程场景下，点开引用页找不到原文会直接摧毁用户对系统的信任；
2. 该层完全基于正则结构解析与 ``query.evidence`` 比对，**零 LLM 调用、零 API 成本、100% 确定性**，
   离线与在线评测均可无条件开启。

空值纪律（与 faithfulness 一致）：
- 纯拒答（``is_abstention(answer)``）不参与引用 F1 分母（拒答本就不该引用出处），记 ``status="abstained"``；
- ``query.evidence`` 为空（如不可回答题）不参与引用 F1 分母，记 ``status="no_gold"``，但若模型在无依据题上
  硬编了出处页码，计入 ``phantom_citations``（幻觉引用告警）。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from ragdoctor.core.schema import Evidence, Query
from ragdoctor.eval.judge import is_abstention
from ragdoctor.eval.retrieval_metrics import normalize_doc_id

CITATION_SPEC_VERSION = "citation-v1"

# 匹配常见中文/英文 PDF 页码引用写法：
# 1) 《xxx.pdf》第 2、3-5 页
# 2) (xxx.pdf 第 2 页) / [xxx.pdf#2]
_BOOK_CITE_RE = re.compile(
    r"《\s*([^》]+?)\s*》\s*第\s*([\d\s、,，\-—~～至到]+)\s*页"
)
_HASH_CITE_RE = re.compile(
    r"([A-Za-z0-9_\-\u4e00-\u9fff.]+\.pdf)\s*#\s*(\d+)",
    re.IGNORECASE,
)
_PAREN_PDF_CITE_RE = re.compile(
    r"[（(\[]\s*([A-Za-z0-9_\-\u4e00-\u9fff\s.]+\.pdf)\s*[,，:：]?\s*(?:第\s*([\d\s、,，\-—~～]+)\s*页|[pP]\.?\s*(\d+))\s*[)）\]]"
)

_RANGE_SPLIT_RE = re.compile(r"[、,，]+")
_SPAN_RE = re.compile(r"^(\d+)\s*[\-—~～至到]\s*(\d+)$")
_MAX_SPAN_EXPAND = 50


def _parse_page_spec(spec: str) -> list[int]:
    pages: list[int] = []
    for part in _RANGE_SPLIT_RE.split(spec.strip()):
        token = part.strip()
        if not token:
            continue
        m_span = _SPAN_RE.match(token)
        if m_span:
            start, end = int(m_span.group(1)), int(m_span.group(2))
            if 1 <= start <= end and (end - start) <= _MAX_SPAN_EXPAND:
                pages.extend(range(start, end + 1))
            elif start >= 1:
                pages.append(start)
        elif token.isdigit():
            val = int(token)
            if val >= 1:
                pages.append(val)
    return pages


def extract_citations(answer: str) -> list[Evidence]:
    """从模型回答中提取去重保序的 (doc, page) 引用列表。"""
    if not answer or not answer.strip():
        return []
    seen: set[tuple[str, int]] = set()
    out: list[Evidence] = []

    def _add(doc_raw: str, page_no: int) -> None:
        doc_clean = doc_raw.strip()
        if not doc_clean or page_no < 1:
            return
        key = (normalize_doc_id(doc_clean), page_no)
        if key not in seen:
            seen.add(key)
            out.append(Evidence(doc=doc_clean, page=page_no))

    for m in _BOOK_CITE_RE.finditer(answer):
        for p in _parse_page_spec(m.group(2)):
            _add(m.group(1), p)

    for m in _HASH_CITE_RE.finditer(answer):
        _add(m.group(1), int(m.group(2)))

    for m in _PAREN_PDF_CITE_RE.finditer(answer):
        page_str = m.group(2) or m.group(3) or ""
        for p in _parse_page_spec(page_str):
            _add(m.group(1), p)

    return out


class CitationScore(BaseModel):
    """单题单管线的出处引用得分。"""

    qid: str
    pipeline: str = ""
    status: Literal["ok", "abstained", "no_gold"] = "ok"
    cited: list[Evidence] = Field(default_factory=list)
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    missing_citation: bool = False
    phantom_pages: int = Field(default=0, description="指向语料中根本不存在页码或无据题硬编出处的页数")
    spec_version: str = CITATION_SPEC_VERSION


def score_citation(
    answer: str,
    query: Query,
    *,
    pipeline: str = "",
    corpus_pages: set[tuple[str, int]] | None = None,
) -> CitationScore:
    """对照 query.evidence 与可选的语料全集评分单条回答的出处引用准确性。"""
    cited = extract_citations(answer)
    cited_keys = [(normalize_doc_id(ev.doc), ev.page) for ev in cited]
    norm_corpus = (
        {(normalize_doc_id(doc), p) for doc, p in corpus_pages}
        if corpus_pages is not None
        else None
    )
    nonexistent = (
        sum(1 for k in cited_keys if k not in norm_corpus)
        if norm_corpus is not None
        else 0
    )

    if is_abstention(answer):
        return CitationScore(
            qid=query.qid,
            pipeline=pipeline,
            status="abstained",
            cited=cited,
            phantom_pages=nonexistent,
        )

    gold_set = {(normalize_doc_id(ev.doc), ev.page) for ev in query.evidence}
    if not gold_set:
        # 不可回答题 / 无 gold 题却给出了实质回答并附带页码引用 → 全部算幻觉引用
        return CitationScore(
            qid=query.qid,
            pipeline=pipeline,
            status="no_gold",
            cited=cited,
            phantom_pages=len(cited_keys),
        )

    if not cited_keys:
        return CitationScore(
            qid=query.qid,
            pipeline=pipeline,
            status="ok",
            cited=[],
            precision=0.0,
            recall=0.0,
            f1=0.0,
            missing_citation=True,
            phantom_pages=0,
        )

    cited_set = set(cited_keys)
    hits = len(cited_set & gold_set)
    prec = hits / len(cited_set)
    rec = hits / len(gold_set)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return CitationScore(
        qid=query.qid,
        pipeline=pipeline,
        status="ok",
        cited=cited,
        precision=prec,
        recall=rec,
        f1=f1,
        missing_citation=False,
        phantom_pages=nonexistent,
    )
