"""评测编排（docs/M2-genqa-and-report-design.md §3.2 / M2-eval-design.md §12）。

三层循环写死为「管线串行（外）→ 问题并发（中）→ 指标顺序（内：检索指标先算，judge 后算）」：

- **管线必须串行**：每条管线各持一份 faiss 内存索引，并行 = 内存翻倍；三条管线抢同一个
  embedding 配额会互相触发 429；最要命的是并行跑出来的延迟数没有意义（与 C18「延迟只在
  相同并发度下可比」是同一条纪律）。
- **问题并发**：`core.aio.gather_limited` 限流。信号量已经限了在途请求数，judge 在每题
  协程内被调用时天然共享同一个信号量——**不要**给 judge 再开一层并发，那会让在途请求数
  变成 concurrency²。
- **失败隔离只做样本级**：单题 embed/retrieve/generate 失败 → 落一行 `error` 记录继续跑；
  index 阶段失败 → 立刻中止这条管线（后面所有题都会失败，继续跑只是烧 API 额度）。

落盘布局（与 eval.cost 的 RUNS_FILENAME / PRICES_SNAPSHOT_NAME 对齐）：manifest.json、
index.json、runs.jsonl、retrieval_scores.jsonl、judge.jsonl、faithfulness.jsonl、
summary.json、prices.snapshot.yaml、configs/<管线>.yaml。runs.jsonl 边跑边 append + flush，
中途 Ctrl-C 已花的钱不白费；`--resume` 只续 records，指标与 judge 每次全量重算
（检索指标是纯函数、judge 有缓存，重算保证汇总一致性）。
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from ragdoctor import __version__
from ragdoctor.core.aio import gather_limited
from ragdoctor.core.config import load_prices, PriceTable
from ragdoctor.core.schema import IndexRecord, Query, RetrievalResult, RunRecord
from ragdoctor.eval.aggregate import (
    AGGREGATE_SPEC_VERSION,
    BucketReport,
    aggregate_correctness,
    aggregate_retrieval,
    bucket_of,
    compare_pipelines,
    conclusion_sentence,
    decompose_failures,
    indexed_pages_of,
)
from ragdoctor.eval.cost import (
    COST_SPEC_VERSION,
    RUNS_FILENAME,
    aggregate_costs,
    aggregate_latency,
    cost_per_1k_pages_rmb,
    index_cost,
    load_records,
    record_cost,
    snapshot_prices,
    stage_cost_rmb,
)
from ragdoctor.eval.judge import (
    FAITHFULNESS_PROMPT_VERSION,
    JUDGE_PROMPT_VERSION,
    CorrectnessJudge,
    FaithfulnessJudge,
    generator_contexts,
)
from ragdoctor.eval.retrieval_metrics import (
    DEFAULT_KS,
    METRIC_SPEC_VERSION,
    RetrievalScores,
    score_query,
    validate_gold,
)
from ragdoctor.generators.deepseek import PROMPT_VERSION as GENERATOR_PROMPT_VERSION
from ragdoctor.parsers.pymupdf import PyMuPDFParser
from ragdoctor.pipeline import Pipeline

MAIN_METRIC = "ndcg@10"
# 固定桶序：报告列顺序稳定，未知桶排最后（前面是 SPEC §1.2 的四类）
BUCKET_ORDER = ("text", "table", "scan", "formula", "unknown")
# 「总体」列 = 对全部题 macro，不是各桶均值的平均（R17：桶题数不等时两者能差 10 个点）
OVERALL_BUCKET = "总体"


def file_sha256(path: str | Path, chunk_bytes: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def _queries_sha256(queries: Sequence[Query], qa_path: str | Path | None) -> str:
    """qa 的内容哈希必须覆盖「人工筛改后」的最终文件；没有文件时对内存内容算。"""
    if qa_path is not None:
        return file_sha256(qa_path)
    digest = hashlib.sha256()
    for query in queries:
        digest.update(query.model_dump_json().encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def corpus_pages(docs_dir: str | Path) -> set[tuple[str, int]]:
    """语料全部物理 (doc, page)。gold 校验只关心页存在性，与哪条管线解析无关。"""
    pages: set[tuple[str, int]] = set()
    for path in sorted(Path(docs_dir).glob("*.pdf")):
        doc = PyMuPDFParser().parse(path)
        pages.update((doc.doc_id, page) for page in range(1, doc.num_pages + 1))
    return pages


def _git_info() -> tuple[str, bool]:
    """(commit, dirty)。git_dirty 必须记：脏工作区上的结果不能叫「commit X 的结果」。"""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=10
        ).stdout
        return (commit[:12] or "unknown", bool(status.strip()))
    except Exception:
        return ("unknown", True)


class RunSummary(BaseModel):
    """run_suite 的返回值：给 CLI 打印与测试断言用的轻量结果。重内容都在 summary.json。"""

    out_dir: str
    pipelines: list[str]
    n_queries: int = 0
    n_done: dict[str, int] = Field(default_factory=dict, description="管线 -> 成功记录数")
    n_errors: dict[str, int] = Field(default_factory=dict, description="管线 -> 失败题数")
    judged: bool = False
    faithfulness: bool = False
    warnings: list[str] = Field(default_factory=list)


def _check_resume_safety(out_dir: Path, qa_sha: str, docs_dir: Path) -> None:
    """qa 或文档变了就拒绝 resume：页码对不上的续跑是在批量制造静默错误。"""
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        raise ValueError(f"{manifest_path} 损坏，无法校验续跑一致性，请用 --force 重跑") from None
    if manifest.get("qa_sha256") not in (None, qa_sha):
        raise ValueError(
            "qa.jsonl 与上次运行不一致（人工筛改过？），续跑会让新旧记录对不上。"
            "确认要放弃旧记录请加 --force"
        )
    old_docs = {d.get("doc_id"): d.get("sha256") for d in manifest.get("docs", [])}
    for pdf in sorted(docs_dir.glob("*.pdf")):
        if pdf.name in old_docs and old_docs[pdf.name] != file_sha256(pdf):
            raise ValueError(
                f"文档 {pdf.name} 与上次运行时不同（语料被替换过？），续跑的 evidence 页码"
                "会整体错位。确认要放弃旧记录请加 --force"
            )


def _append_jsonl(path: Path, obj: BaseModel) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(obj.model_dump_json() + "\n")
        f.flush()  # Ctrl-C / 断电时已花的钱不白费


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def _write_jsonl(path: Path, objs: Sequence[BaseModel]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for obj in objs:
            f.write(obj.model_dump_json() + "\n")


def _as_index_record(value: Any) -> IndexRecord:
    """index.json 里的条目可能是内存对象也可能是 reload 出来的 dict，统一成对象。"""
    return value if isinstance(value, IndexRecord) else IndexRecord.model_validate(value)


def _faithfulness_summary(faith_results: Sequence, pipelines: Sequence[str]) -> dict[str, Any]:
    """macro（题级）headline + Coverage 同屏：macro 的分母是 Q_ok 不是 Q，
    不印 Coverage 就藏住了「静默丢弃拒答题」的漏洞（F8）。"""
    result: dict[str, Any] = {}
    for name in pipelines:
        pipe_faith = [f for f in faith_results if f.pipeline == name]
        ok = [f for f in pipe_faith if f.status == "ok" and f.score is not None]
        result[name] = {
            "n": len(pipe_faith),
            "n_ok": len(ok),
            "coverage": len(ok) / len(pipe_faith) if pipe_faith else None,
            "mean_score": sum(f.score for f in ok) / len(ok) if ok else None,
            "mean_claims": sum(f.n_statements for f in ok) / len(ok) if ok else None,
            "status_counts": {
                status: sum(1 for f in pipe_faith if f.status == status)
                for status in sorted({f.status for f in pipe_faith})
            },
        }
    return result


def _ordered_buckets(names: set[str]) -> list[str]:
    known = [b for b in BUCKET_ORDER if b in names]
    extra = sorted(names - set(BUCKET_ORDER))
    return [*known, *extra]


def _manifest_payload(
    *,
    pipeline_names: Sequence[str],
    pipes: Mapping[str, Pipeline],
    queries: Sequence[Query],
    qa_path: str | Path | None,
    qa_sha: str,
    concurrency: int,
    ks: Sequence[int],
    judge: CorrectnessJudge | None,
    judged_at: str | None,
    warnings: Sequence[str],
    docs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "ragdoctor_version": __version__,
        "git_commit": _git_info()[0],
        "git_dirty": _git_info()[1],
        "python_version": platform.python_version(),
        "platform": sys.platform,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spec_versions": {
            "metric": METRIC_SPEC_VERSION,
            "cost": COST_SPEC_VERSION,
            "aggregate": AGGREGATE_SPEC_VERSION,
        },
        "generator_prompt_version": GENERATOR_PROMPT_VERSION,
        "judge": (
            None
            if judge is None
            else {
                "model": judge.model,
                "provider": judge.provider,
                "base_url": judge.base_url,
                "temperature": judge.temperature,
                "correctness_prompt_version": JUDGE_PROMPT_VERSION,
                "faithfulness_prompt_version": FAITHFULNESS_PROMPT_VERSION,
            }
        ),
        "judged_at": judged_at,
        "pipelines": list(pipeline_names),
        "pipeline_configs": {
            name: {
                "parser": pipe.config.parser.name,
                "chunker": pipe.config.chunker.name,
                "embedder": (
                    pipe.config.embedder.params.get("model", pipe.config.embedder.name)
                    if pipe.config.embedder
                    else None
                ),
                "retriever": pipe.config.retriever.name,
                "reranker": pipe.config.reranker.name if pipe.config.reranker else None,
                "generator": pipe.config.generator.params.get("model", ""),
            }
            for name, pipe in pipes.items()
        },
        "concurrency": {"questions": concurrency},
        "ks": list(ks),
        "main_metric": MAIN_METRIC,
        "qa_path": str(qa_path) if qa_path else None,
        "qa_sha256": qa_sha,
        "qa_count": len(queries),
        "docs": [dict(d) for d in docs],
        "seeds": {"bootstrap": 0, "randomization": 0},
        "resume_semantics": "same (qid, pipeline) -> last line wins",
        "warnings": list(warnings),
    }


def _docs_manifest(indexes: Mapping[str, Any]) -> list[dict[str, Any]]:
    """docs 清单：doc_id + sha256 + 物理页数。同一份 qa.jsonl 配一份被替换过的 PDF，
    evidence 页码会全错位而报告毫无异常——这是最难查的一类脏结果。以第一条管线为准
    （各管线解析同一批物理 PDF，页数和哈希必然一致）。"""
    for value in indexes.values():
        index = _as_index_record(value)
        return [
            {"doc_id": d.doc_id, "sha256": d.sha256, "pages": d.pages} for d in index.docs
        ]
    return []


def _summarize(
    *,
    out_dir: Path,
    records: Sequence[RunRecord],
    queries: Sequence[Query],
    indexes: Mapping[str, Any],
    verdicts: Sequence,
    faith_results: Sequence,
    prices: PriceTable,
    ks: Sequence[int],
) -> dict[str, Any]:
    """从已落盘的数据重算全部聚合（纯离线函数，report/recost 复用同一逻辑）。"""
    queries_by_qid = {q.qid: q for q in queries}
    verdicts_by_key: dict[tuple[str, str], Any] = {}
    for v in verdicts:
        if v is not None:
            verdicts_by_key[(v.pipeline, v.qid)] = v
    records_by_pipeline: dict[str, list[RunRecord]] = {}
    for record in records:
        records_by_pipeline.setdefault(record.pipeline, []).append(record)

    buckets = {bucket_of(q) for q in queries} | {
        bucket_of(r) for r in records if not r.error
    }
    bucket_reports: list[BucketReport] = []
    for name in sorted(records_by_pipeline):
        pipe_records = [r for r in records_by_pipeline[name] if not r.error]
        for bucket in _ordered_buckets(buckets) + [OVERALL_BUCKET]:
            if bucket == OVERALL_BUCKET:
                in_bucket = lambda r: True  # noqa: E731 —— 总体 = 全部题的 macro，不是桶均值平均
            else:
                in_bucket = lambda r, b=bucket: bucket_of(r) == b  # noqa: E731
            scores = [
                score_query(r.retrieval, queries_by_qid[r.qid], pipeline=name, bucket=bucket_of(r))
                for r in pipe_records
                if in_bucket(r) and r.qid in queries_by_qid
            ]
            scores = [s for s in scores if s is not None]
            bucket_verdicts = [
                verdicts_by_key[(name, r.qid)]
                for r in pipe_records
                if in_bucket(r) and (name, r.qid) in verdicts_by_key
            ]
            correctness, exact, abstain, n_failed = aggregate_correctness(bucket_verdicts)
            n_total = (
                len(queries) if bucket == OVERALL_BUCKET else sum(1 for q in queries if bucket_of(q) == bucket)
            )
            bucket_reports.append(
                BucketReport(
                    pipeline=name,
                    bucket=bucket,
                    n_total=n_total,
                    n_scored=len(scores),
                    n_judged=len(bucket_verdicts),
                    n_failed=n_failed,
                    retrieval=aggregate_retrieval(scores, ks=ks),
                    correctness=correctness,
                    exact_rate=exact,
                    abstain_rate=abstain,
                    failure=decompose_failures(
                        scores,
                        {v.qid: v for v in bucket_verdicts},
                        indexed_pages_of(
                            [_as_index_record(indexes[name])] if name in indexes else []
                        ),
                        queries_by_qid,
                        k=5,
                    ),
                )
            )

    # 成本按 (管线, 分桶) 细粒度分组，同时保留管线汇总与跨管线桶汇总字段兼容
    successful_records = [r for r in records if not r.error]
    cost_by_pipeline = aggregate_costs(
        successful_records, prices, group_by=lambda r: r.pipeline
    )
    cost_by_bucket = aggregate_costs(
        successful_records, prices, group_by=lambda r: bucket_of(r)
    )
    overall_cost = aggregate_costs(successful_records, prices)
    if overall_cost:
        cost_by_bucket[OVERALL_BUCKET] = next(iter(overall_cost.values()))
    cost_by_pipe_bucket = aggregate_costs(
        successful_records, prices, group_by=lambda r: f"{r.pipeline}::{bucket_of(r)}"
    )
    for report in bucket_reports:
        if report.bucket == OVERALL_BUCKET:
            summary = cost_by_pipeline.get(report.pipeline)
        else:
            summary = cost_by_pipe_bucket.get(f"{report.pipeline}::{report.bucket}")
        if summary:
            report.mean_cost_rmb = summary.mean_rmb
            report.cost_partial = bool(summary.missing_prices)

    # 配对比较只作用于主指标 nDCG@10（X3：显著性判据不扩散到其他指标）
    comparisons = []
    if 10 in ks:
        main = MAIN_METRIC
        for bucket in _ordered_buckets(buckets) + [OVERALL_BUCKET]:
            per_query: dict[str, dict[str, float]] = {}
            for record in records:
                if record.error or record.qid not in queries_by_qid:
                    continue
                if bucket != OVERALL_BUCKET and bucket_of(record) != bucket:
                    continue
                query = queries_by_qid[record.qid]
                if not query.evidence:
                    continue
                scored = score_query(
                    record.retrieval, query, pipeline=record.pipeline, bucket=bucket_of(query)
                )
                if scored is not None and scored.ndcg_at.get(10) is not None:
                    per_query.setdefault(record.pipeline, {})[record.qid] = scored.ndcg_at[10]
            comparisons.extend(compare_pipelines(per_query, bucket=bucket, metric=main))
    conclusions = {
        bucket: conclusion_sentence(comparisons, bucket)
        for bucket in _ordered_buckets(buckets)
    }

    latency = aggregate_latency(
        [r for r in records if not r.error],
        stages=["retrieve", "rerank", "generate", "total"],  # rerank 缺失的管线自然得 n=0
        scope="api",
        group_by=lambda r: r.pipeline,
    )
    index_summary = {
        name: {
            "cost_rmb": index.cost_rmb,
            "cost_billed_rmb": index.cost_billed_rmb,
            "cost_per_1k_pages_rmb": cost_per_1k_pages_rmb(index, prices, strict=False),
            "text_coverage": (
                index.total_pages_with_text / index.total_pages if index.total_pages else None
            ),
            "total_pages": index.total_pages,
            "total_chunks": index.total_chunks,
            "total_chunk_tokens": index.total_chunk_tokens,
        }
        for name, index in (
            (name, _as_index_record(value)) for name, value in indexes.items()
        )
    }
    n_unjudged = sum(1 for q in queries if not q.evidence)
    warnings: list[str] = []
    if queries and n_unjudged / len(queries) > 0.2:
        warnings.append(
            f"n_unjudged/n_total = {n_unjudged}/{len(queries)} > 20%：大量题没有 evidence，"
            "检索层只覆盖了部分题目（也可能是人工筛改时误删了 evidence）"
        )
    missing_prices = sorted(
        {p for s in cost_by_pipeline.values() for p in s.missing_prices}
    )
    if missing_prices:
        warnings.append(f"价格表缺少: {missing_prices}（相关成本格显示 ?）")
    for report in bucket_reports:
        if 0 < report.n_scored < 10:
            warnings.append(f"{report.pipeline}/{report.bucket} 桶 n={report.n_scored} < 10，样本过少不下结论")

    return {
        "aggregate_spec_version": AGGREGATE_SPEC_VERSION,
        "metric_spec_version": METRIC_SPEC_VERSION,
        "buckets": [b.model_dump(mode="json") for b in bucket_reports],
        "comparisons": [c.model_dump(mode="json") for c in comparisons],
        "conclusions": conclusions,
        "costs_by_pipeline": {k: v.model_dump(mode="json") for k, v in cost_by_pipeline.items()},
        "costs_by_bucket": {k: v.model_dump(mode="json") for k, v in cost_by_bucket.items()},
        "index": index_summary,
        "faithfulness": _faithfulness_summary(faith_results, sorted(records_by_pipeline)),
        "latency": {k: {s: t.model_dump(mode="json") for s, t in v.items()} for k, v in latency.items()},
        "n_unjudged": n_unjudged,
        "warnings": warnings,
    }


async def run_suite(
    pipelines: Sequence[Pipeline],
    queries: Sequence[Query],
    docs_dir: str | Path,
    out_dir: str | Path,
    *,
    qa_path: str | Path | None = None,
    prices: PriceTable | None = None,
    judge: CorrectnessJudge | None = None,
    faithfulness: FaithfulnessJudge | None = None,
    concurrency: int = 8,
    resume: bool = True,
    force: bool = False,
    ks: Sequence[int] = DEFAULT_KS,
) -> RunSummary:
    """跑一轮评测：index → 逐题 ask（失败隔离）→ judge → 指标聚合 → 归档。"""
    if not pipelines:
        raise ValueError("pipelines 为空")
    if not queries:
        raise ValueError("queries 为空")
    docs_dir, out_dir = Path(docs_dir), Path(out_dir)
    prices = prices or load_prices()
    qa_sha = _queries_sha256(queries, qa_path)

    if force and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if resume:
        _check_resume_safety(out_dir, qa_sha, docs_dir)

    # gold 硬校验必须在建索引之前：否则先付一轮 embedding 的钱才发现页码是错的
    validate_gold(queries, corpus_pages(docs_dir))
    snapshot_prices(prices, out_dir)
    configs_dir = out_dir / "configs"
    configs_dir.mkdir(exist_ok=True)

    runs_path = out_dir / RUNS_FILENAME
    existing: list[RunRecord] = (
        [r for r in load_records(runs_path) if resume and not r.error] if runs_path.is_file() else []
    )
    done = {(r.pipeline, r.qid) for r in existing}

    # 管线配置快照：pydantic dump 只有 api_key_env 名，绝不含 key 值
    pipes: dict[str, Pipeline] = {}
    for pipe in pipelines:
        name = pipe.config.name
        if name in pipes:
            raise ValueError(f"管线名重复: {name}（runs.jsonl 无法区分来源）")
        pipes[name] = pipe
        (configs_dir / f"{name}.yaml").write_text(
            yaml.safe_dump(pipe.config.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    indexes: dict[str, Any] = {}
    index_path = out_dir / "index.json"
    if index_path.is_file():
        try:
            cached_indexes = json.loads(index_path.read_text(encoding="utf-8"))
            indexes.update(cached_indexes)
        except Exception:
            pass  # 损坏的旧档案按缺失处理，重索引一遍即可

    queries_by_qid = {q.qid: q for q in queries}
    summary = RunSummary(out_dir=str(out_dir), pipelines=list(pipes), n_queries=len(queries))

    # ---- 阶段 1：逐管线（串行）index + ask ----------------------------------------
    for name, pipe in pipes.items():
        index = await pipe.index(docs_dir)  # index 失败不隔离：后面所有题必然全失败
        breakdown = index_cost(index, prices, strict=True)
        billed = index_cost(index, prices, basis="billed", strict=False)
        index.cost_rmb = breakdown.total_rmb
        index.cost_billed_rmb = billed.total_rmb
        index.cost_per_1k_pages_rmb = breakdown.total_rmb / index.total_pages * 1000 if index.total_pages else 0.0
        index.cost_spec_version = COST_SPEC_VERSION
        indexes[name] = index
        _write_json(
            index_path, {n: i.model_dump(mode="json") for n, i in indexes.items()}
        )

        todo = [q for q in queries if (name, q.qid) not in done]
        errors = 0

        async def ask_one(query: Query, *, pipe: Pipeline = pipe, name: str = name) -> None:
            nonlocal errors
            try:
                record = await pipe.ask(
                    query.question, qid=query.qid, qa_type=bucket_of(query)
                )
            except Exception as exc:  # noqa: BLE001 —— 样本级失败隔离，原因记档
                errors += 1
                record = RunRecord(
                    qid=query.qid,
                    pipeline=name,
                    question=query.question,
                    answer="",
                    retrieval=RetrievalResult(qid=query.qid),
                    error=f"{type(exc).__name__}: {exc}",
                )
            else:
                breakdown = record_cost(record, prices, strict=True)
                record.cost_rmb = breakdown.total_rmb
                record.cost_billed_rmb = record_cost(
                    record, prices, basis="billed", strict=False
                ).total_rmb
                record.cost_spec_version = COST_SPEC_VERSION
            _append_jsonl(runs_path, record)

        await gather_limited(
            [lambda q=q: ask_one(q) for q in todo], limit=concurrency
        )
        summary.n_done[name] = sum(
            1 for r in existing if r.pipeline == name and not r.error
        ) + len(todo) - errors
        summary.n_errors[name] = errors
        for skipped in index.skipped_docs:
            summary.warnings.append(f"索引跳过: {skipped}")

    records = load_records(runs_path) if runs_path.is_file() else []
    successful = [r for r in records if not r.error]

    # ---- 阶段 2：检索指标（纯函数，全量重算） --------------------------------------
    all_scores: list[RetrievalScores] = []
    for record in successful:
        query = queries_by_qid.get(record.qid)
        if query is None:
            continue
        scored = score_query(
            record.retrieval, query, pipeline=record.pipeline, bucket=bucket_of(query)
        )
        if scored is not None:
            all_scores.append(scored)
    _write_jsonl(out_dir / "retrieval_scores.jsonl", all_scores)

    # ---- 阶段 3：judge（独立于管线循环；换 judge 只重写这两个文件） -----------------
    verdicts: list = []
    faith_results: list = []
    judged_at = None
    if judge is not None:
        judged_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        judge_price = prices.lookup(judge.model, judge.provider)
        for name, pipe in pipes.items():
            items = [
                (queries_by_qid[r.qid], r.answer)
                for r in successful
                if r.pipeline == name and r.qid in queries_by_qid
            ]
            pipe_verdicts = await judge.judge_all(items, pipeline=name)
            if judge_price is not None:
                for v in pipe_verdicts:  # judge 成本归 eval_overhead，绝不进 RunRecord.cost_rmb
                    if v is not None:
                        v.cost_rmb = stage_cost_rmb(v.usage, judge_price)
            verdicts.extend(v for v in pipe_verdicts if v is not None)

            if faithfulness is not None:
                chunk_pool = {c.chunk_id: c for c in pipe.chunks}
                is_visual = bool(pipe.chunks) and all(
                    c.image_path and not c.text.strip() for c in pipe.chunks
                )
                faith_items = []
                for r in successful:
                    if r.pipeline != name or r.qid not in queries_by_qid:
                        continue
                    ctxs = generator_contexts(r, chunk_pool)
                    if is_visual:
                        ctxs = [
                            c.model_copy(update={"text": str(c.meta.get("text_proxy", ""))})
                            if not c.text.strip()
                            else c
                            for c in ctxs
                        ]
                    faith_items.append((r, ctxs))
                faith_results.extend(
                    await faithfulness.score_all(
                        faith_items,
                        context_mode="page_text_proxy" if is_visual else "chunk_text",
                    )
                )
        _write_jsonl(out_dir / "judge.jsonl", verdicts)
        if faithfulness is not None:
            _write_jsonl(out_dir / "faithfulness.jsonl", faith_results)
    summary.judged = judge is not None
    summary.faithfulness = faithfulness is not None

    # ---- 阶段 4：聚合 + 归档 --------------------------------------------------------
    summary_payload = _summarize(
        out_dir=out_dir,
        records=records,
        queries=queries,
        indexes=indexes,
        verdicts=verdicts,
        faith_results=faith_results,
        prices=prices,
        ks=ks,
    )
    _write_json(out_dir / "summary.json", summary_payload)
    for warning in summary_payload["warnings"]:
        if warning not in summary.warnings:
            summary.warnings.append(warning)

    _write_json(
        out_dir / "manifest.json",
        _manifest_payload(
            pipeline_names=list(pipes),
            pipes=pipes,
            queries=queries,
            qa_path=qa_path,
            qa_sha=qa_sha,
            concurrency=concurrency,
            ks=ks,
            judge=judge,
            judged_at=judged_at,
            warnings=summary.warnings,
            docs=_docs_manifest(indexes),
        ),
    )
    return summary


def completed_qids(run_dir: str | Path, pipeline: str) -> set[str]:
    """某条管线已成功落盘（error is None）的 qid 集合。坏行跳过但要 warn。"""
    runs_path = Path(run_dir) / RUNS_FILENAME
    if not runs_path.is_file():
        return set()
    qids: set[str] = set()
    with open(runs_path, encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = RunRecord.model_validate(json.loads(line))
            except Exception as e:
                print(f"警告: {runs_path} 第 {lineno} 行损坏，已跳过: {e}", file=sys.stderr)
                continue
            if record.pipeline == pipeline and not record.error:
                qids.add(record.qid)
    return qids


def load_summary(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir) / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} 不存在：请先 ragdoctor run 生成结果")
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} 不存在：请先 ragdoctor run 生成结果")
    return json.loads(path.read_text(encoding="utf-8"))
