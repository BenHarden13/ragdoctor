"""终端报告（M2 的唯一交付面；HTML 是 M3）。

两条铁律（docs/M2-genqa-and-report-design.md §5）：

1. **结论由模板生成，禁止调 LLM 写结论**——报告是给别人下结论用的，评测工具自己的
   输出不能有幻觉风险。
2. **manifest 缺任何必填项 → report 直接报错退出**（N13）：不允许出「无出处的报告」，
   manifest 就是这次实验的 eval card。

布局：桶做列（固定 4 桶 + 未知 + 总体），(指标 × 管线) 做行——同一行内各格的符号分布
直接就是「这条管线在哪种文档上赢」。所有渲染函数返回 rich 对象而不直接 print，
单测用 Console(width=80/104, file=StringIO(), legacy_windows=False) 做快照断言。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from ragdoctor.eval.runner import OVERALL_BUCKET, load_manifest, load_summary

# N13：报告能引用的每一个数字都必须能溯源。缺任何一项 = 不允许出报告。
REQUIRED_MANIFEST_FIELDS = (
    "ragdoctor_version",
    "git_commit",
    "git_dirty",
    "created_at",
    "spec_versions",
    "generator_prompt_version",
    "pipelines",
    "ks",
    "main_metric",
    "qa_sha256",
    "qa_count",
    "seeds",
)

_BUCKET_LABELS = {
    "text": "纯文本",
    "table": "表格",
    "scan": "扫描件",
    "formula": "公式",
    "unknown": "未知",
    OVERALL_BUCKET: "总体",
}

# 默认打三张表：主指标 / 正确率 / 成本（--all-metrics 扩展由 CLI 层做，M2 先给默认集）
DEFAULT_METRIC_TABLES = (
    ("retrieval:ndcg@10", "nDCG@10 ★"),
    ("retrieval:recall@5", "Page-Recall@5"),
    ("correctness:correctness", "正确率(judge)"),
    ("cost:mean_cost_rmb", "元/题"),
)


def missing_manifest_fields(manifest: Mapping[str, Any]) -> list[str]:
    """缺失的必填字段。report 命令据此决定退出。"""
    missing = [key for key in REQUIRED_MANIFEST_FIELDS if key not in manifest]
    if "spec_versions" in manifest:
        missing.extend(
            f"spec_versions.{key}"
            for key in ("metric", "cost")
            if key not in (manifest["spec_versions"] or {})
        )
    return missing


def _bucket_label(bucket: str, report: Mapping[str, Any]) -> str:
    label = _BUCKET_LABELS.get(bucket, bucket)
    n = report.get("n_scored", 0)
    return f"{label} n={n}"


def _report_matrix(
    summary: Mapping[str, Any],
) -> tuple[list[str], list[str], dict[tuple[str, str], Mapping[str, Any]]]:
    """从 summary.json 的 buckets 提出 (管线列表, 桶列表, {(pipeline, bucket): report})。"""
    pipelines: list[str] = []
    buckets: list[str] = []
    matrix: dict[tuple[str, str], Mapping[str, Any]] = {}
    for report in summary.get("buckets", []):
        name, bucket = report["pipeline"], report["bucket"]
        if name not in pipelines:
            pipelines.append(name)
        if bucket not in buckets:
            buckets.append(bucket)
        matrix[(name, bucket)] = report
    # 总体列永远放最后
    if OVERALL_BUCKET in buckets:
        buckets.remove(OVERALL_BUCKET)
        buckets.append(OVERALL_BUCKET)
    return pipelines, buckets, matrix


def _lookup(report: Mapping[str, Any] | None, spec: str) -> float | None:
    if report is None:
        return None
    group, key = spec.split(":", 1)
    if group == "retrieval":
        entry = report.get("retrieval", {}).get(key)
        return entry.get("mean") if entry else None
    if group == "correctness":
        return report.get(key, {}).get("mean") if isinstance(report.get(key), dict) else None
    if group == "cost":
        value = report.get(key)
        return value if isinstance(value, (int, float)) else None
    return None


def _comparison_map(summary: Mapping[str, Any], metric: str) -> dict[tuple[str, str, str], Any]:
    return {
        (c["bucket"], c["pipeline_a"], c["pipeline_b"]): c
        for c in summary.get("comparisons", [])
        if c.get("metric") == metric
    }


def _symbols(console: Console) -> tuple[str, str, str]:
    """▲/▼/≈ 在中文 GBK 控制台会 UnicodeEncodeError 或显示成方块，退化成 ASCII。"""
    if getattr(console, "legacy_windows", False):
        return ("+", "-", "~")
    return ("▲", "▼", "≈")


def _cell(
    value: float | None,
    *,
    percent: bool,
    comparison: Any = None,
    symbols: tuple[str, str, str] = ("▲", "▼", "≈"),
) -> Text:
    """一格 = 绝对值 + 相对基线的差值 + 显著性符号三合一（信息压缩是刻意的）。"""
    if value is None:
        return Text("—", justify="right")
    text = f"{value * 100:.0f}" if percent else f"{value:.4f}"
    if comparison is None:
        return Text(text, justify="right")
    diff = comparison["diff"]
    marker = symbols[2]
    if comparison.get("significant"):
        marker = symbols[0] if diff > 0 else symbols[1]
    sign = "+" if diff >= 0 else "-"
    text = f"{text} {marker}{sign}{abs(diff) * 100:.0f}"
    return Text(text, justify="right")


def render_metric_table(
    summary: Mapping[str, Any],
    pipelines: list[str],
    buckets: list[str],
    matrix: dict[tuple[str, str], Mapping[str, Any]],
    spec: str,
    label: str,
    *,
    console: Console | None = None,
    comparisons: dict[tuple[str, str, str], Any] | None = None,
) -> Table:
    """一张「(指标 × 管线) 行、桶列」的表。桶做列：同一行四格的符号分布就是答案。"""
    symbols = _symbols(console) if console else ("▲", "▼", "≈")
    table = Table(
        title=label,
        box=box.SIMPLE_HEAVY,
        title_justify="left",
        pad_edge=False,
    )
    table.add_column("指标", no_wrap=True)
    table.add_column("管线", no_wrap=True)
    for bucket in buckets:
        first = matrix.get((pipelines[0], bucket)) if pipelines else None
        header = _bucket_label(bucket, first or {})
        # n_scored < 10 的桶灰显：不是装饰，是「这一列的数字不支持下结论」
        column_style = "dim" if first and first.get("n_scored", 0) < 10 else None
        table.add_column(header, justify="right", no_wrap=True, style=column_style)
    baseline = pipelines[0] if pipelines else ""
    for name in pipelines:
        row_cells = []
        for bucket in buckets:
            report = matrix.get((name, bucket))
            value = _lookup(report, spec)
            comparison = None
            if name != baseline and comparisons is not None:
                # compare_pipelines 产出的是 (a, b) 有序对，差值方向恒为 a − b：
                # 表里要的是「该管线 − 基线」，两种朝向都要能取到
                comparison = comparisons.get((bucket, name, baseline))
                if comparison is None:
                    flipped = comparisons.get((bucket, baseline, name))
                    if flipped is not None:
                        comparison = {**flipped, "diff": -flipped["diff"]}
            row_cells.append(_cell(value, percent=not spec.startswith("cost:"), comparison=comparison, symbols=symbols))
        # 指标名只占第一行（管线名换行延续），rich 不支持 rowspan，重复印也可以接受
        table.add_row(label, name, *row_cells, end_section=name == pipelines[-1])
    return table


def render_conclusions(summary: Mapping[str, Any]) -> Text:
    """结论段：每桶一句（模板拼接，N1）。"""
    text = Text("【结论】\n")
    conclusions = summary.get("conclusions", {})
    if not conclusions:
        text.append("（本轮只有一条管线或无比较数据，不生成比较结论）")
        return text
    for bucket, sentence in conclusions.items():
        label = _BUCKET_LABELS.get(bucket, bucket)
        # conclusion_sentence 自带 "{bucket}：" 前缀，这里换成中文标签，避免重复
        prefix = f"{bucket}："
        body = sentence[len(prefix):] if sentence.startswith(prefix) else sentence
        text.append(f"· [{label}] {body}\n")
    return text


def render_caption(run_dir: Path, manifest: Mapping[str, Any], summary: Mapping[str, Any]) -> Text:
    """表尾溯源行：judge 模型、prompt 版本、价格表日期、缓存命中率、口径版本。"""
    judge = manifest.get("judge")
    parts: list[str] = []
    if judge:
        parts.append(
            f"judge={judge.get('model')} / prompt {judge.get('correctness_prompt_version')}"
        )
    else:
        parts.append("judge=未启用")
    snapshot = run_dir / "prices.snapshot.yaml"
    if snapshot.is_file():
        try:
            price_meta = yaml.safe_load(snapshot.read_text(encoding="utf-8")) or {}
            fetched = price_meta.get("fetched_at", "?")
        except Exception:
            fetched = "?"
        parts.append(f"价格表 {fetched}")
    costs = summary.get("costs_by_pipeline", {})
    if costs:
        any_summary = next(iter(costs.values()))
        hit = any_summary.get("local_cache_hit_rate")
        if hit is not None:
            parts.append(f"本地缓存命中 {hit * 100:.0f}%")
    specs = manifest.get("spec_versions", {})
    parts.append(f"口径 {specs.get('metric', '?')}/{specs.get('cost', '?')}")
    parts.append(f"ragdoctor {manifest.get('ragdoctor_version', '?')} @ {manifest.get('git_commit', '?')}")
    return Text("\n" + " · ".join(parts) + "\n", style="dim")


def render_report(
    run_dir: str | Path,
    console: Console | None = None,
) -> None:
    """渲染一份完整终端报告：校验 manifest → 表 × 3 → 结论段 → 溯源行 → 警告。"""
    run_dir = Path(run_dir)
    manifest = load_manifest(run_dir)
    missing = missing_manifest_fields(manifest)
    if missing:
        raise ValueError(f"manifest.json 缺必填项 {missing}：不允许出无出处的报告，请重跑 run")
    summary = load_summary(run_dir)

    console = console or Console()
    pipelines, buckets, matrix = _report_matrix(summary)
    if not pipelines:
        console.print("summary.json 里没有任何管线数据")
        return

    console.print(f"[bold]RAGDoctor 分域体检报告[/bold] · {run_dir}")
    comparisons = _comparison_map(summary, manifest.get("main_metric", "ndcg@10"))
    for spec, label in DEFAULT_METRIC_TABLES:
        if spec.startswith("correctness") and manifest.get("judge") is None:
            continue  # 没开 judge 就没有正确率列，印一排 — 是误导
        if spec.startswith("cost") and not any(
            r.get("mean_cost_rmb") is not None for r in matrix.values()
        ):
            continue
        console.print()
        console.print(
            render_metric_table(summary, pipelines, buckets, matrix, spec, label, console=console, comparisons=comparisons)
        )
    console.print()
    console.print(render_conclusions(summary))
    console.print(render_caption(run_dir, manifest, summary))

    warnings = list(summary.get("warnings", [])) + list(manifest.get("warnings", []))
    if warnings:
        console.print("[yellow]【警告】[/yellow]")
        for warning in dict.fromkeys(warnings):  # 去重保序
            console.print(Text(f"⚠ {warning}"), style="yellow")
    console.print(
        Text("符号：▲ Holm 校正后显著领先 · ▼ 显著落后 · ≈ 未检出差异；差值为该管线 − 基线"
             f"（{pipelines[0]}），单位「个点」；★ = 预注册主指标。", style="dim")
    )
