"""终端报告（M2/M3/M4 终端交付面）。

两条铁律（docs/M2-genqa-and-report-design.md §5）：

1. **结论由模板生成，禁止调 LLM 写结论**——报告是给别人下结论用的，评测工具自己的
   输出不能有幻觉风险。
2. **manifest 缺任何必填项 → report 直接报错退出**（N13）：不允许出「无出处的报告」，
   manifest 就是这次实验的 eval card。

显著性纪律（X3）：``▲/▼/≈`` Holm 校正符号**只打在预注册主指标表**（默认 ``ndcg@10``）上；
次要指标表只印探索性百分点差 ``(+12)``，成本表印真实单题人民币（缺价格印 ``?``），绝不跨指标混贴符号。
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

DEFAULT_METRIC_TABLES = (
    ("retrieval:ndcg@10", "nDCG@10 ★"),
    ("retrieval:recall@5", "Page-Recall@5"),
    ("correctness:correctness", "正确率(judge)"),
    ("citation:citation_f1", "出处引用F1"),
    ("cost:mean_cost_rmb", "元/题"),
)


def normalize_metric_spec(raw: str) -> tuple[str, str]:
    """将用户传入的指标名归一为 (table_spec, comparison_metric_key)。"""
    cleaned = raw.strip()
    if ":" in cleaned:
        group, key = cleaned.split(":", 1)
        return cleaned, key
    if cleaned in ("correctness", "exact_rate", "abstain_rate", "rejection_rate"):
        return f"correctness:{cleaned}", cleaned
    if cleaned in ("citation_f1", "citation_precision", "citation_recall"):
        return f"citation:{cleaned}", cleaned
    if cleaned == "mean_cost_rmb":
        return "cost:mean_cost_rmb", cleaned
    return f"retrieval:{cleaned}", cleaned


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
    if group == "citation":
        return report.get(key, {}).get("mean") if isinstance(report.get(key), dict) else None
    if group == "cost":
        if report.get("cost_partial"):
            return None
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
    if getattr(console, "legacy_windows", False):
        return ("+", "-", "~")
    return ("▲", "▼", "≈")


def _cell(
    value: float | None,
    *,
    percent: bool,
    partial_cost: bool = False,
    comparison: Any = None,
    exploratory_diff: float | None = None,
    symbols: tuple[str, str, str] = ("▲", "▼", "≈"),
) -> Text:
    """一格渲染：主指标带 Holm 显著性符号；探索性指标仅带括号差值；缺价格印 ?。"""
    if partial_cost:
        return Text("?", justify="right")
    if value is None:
        return Text("—", justify="right")
    text = f"{value * 100:.0f}" if percent else f"{value:.4f}"
    if comparison is not None:
        diff = comparison["diff"]
        marker = symbols[2]
        if comparison.get("significant"):
            marker = symbols[0] if diff > 0 else symbols[1]
        sign = "+" if diff >= 0 else "-"
        text = f"{text} {marker}{sign}{abs(diff) * 100:.0f}"
    elif exploratory_diff is not None and percent:
        sign = "+" if exploratory_diff >= 0 else "-"
        text = f"{text} ({sign}{abs(exploratory_diff) * 100:.0f})"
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
        column_style = "dim" if first and first.get("n_scored", 0) < 10 else None
        table.add_column(header, justify="right", no_wrap=True, style=column_style)
    baseline = pipelines[0] if pipelines else ""
    is_cost = spec.startswith("cost:")
    for name in pipelines:
        row_cells = []
        for bucket in buckets:
            report = matrix.get((name, bucket))
            partial_cost = bool(is_cost and report and report.get("cost_partial"))
            value = _lookup(report, spec)
            comparison = None
            exploratory_diff = None
            if name != baseline:
                if comparisons is not None:
                    comparison = comparisons.get((bucket, name, baseline))
                    if comparison is None:
                        flipped = comparisons.get((bucket, baseline, name))
                        if flipped is not None:
                            comparison = {**flipped, "diff": -flipped["diff"]}
                elif not is_cost and value is not None:
                    base_val = _lookup(matrix.get((baseline, bucket)), spec)
                    if base_val is not None:
                        exploratory_diff = value - base_val
            row_cells.append(
                _cell(
                    value,
                    percent=not is_cost,
                    partial_cost=partial_cost,
                    comparison=comparison,
                    exploratory_diff=exploratory_diff,
                    symbols=symbols,
                )
            )
        table.add_row(label, name, *row_cells, end_section=name == pipelines[-1])
    return table


def render_failure_table(
    pipelines: list[str],
    matrix: dict[tuple[str, str], Mapping[str, Any]],
) -> Table | None:
    """失败三分解表（总体桶）：1 - 正确率 == 解析丢失 + 排序丢失 + 检索命中仍答错。"""
    rows: list[tuple[str, str, str, str, str, str]] = []
    for name in pipelines:
        report = matrix.get((name, OVERALL_BUCKET)) or {}
        failure = report.get("failure") or {}
        if failure.get("answer_acc") is None:
            continue
        acc = f"{failure['answer_acc'] * 100:.0f}%"
        p_loss = f"{(failure.get('parse_loss') or 0.0) * 100:.0f}%"
        r_loss = f"{(failure.get('rank_loss') or 0.0) * 100:.0f}%"
        prl = f"{(failure.get('prl') or 0.0) * 100:.0f}%"
        hint = "表现稳健"
        losses = [
            ("换结构化/视觉解析", failure.get("parse_loss") or 0.0),
            ("加混合检索/Rerank", failure.get("rank_loss") or 0.0),
            ("改 Prompt/升级生成模型", failure.get("prl") or 0.0),
        ]
        top_hint, top_val = max(losses, key=lambda kv: kv[1])
        if top_val >= 0.05:
            hint = f"优先：{top_hint}"
        rows.append((name, acc, p_loss, r_loss, prl, hint))
    if not rows:
        return None
    table = Table(
        title="失败归因三分解（总体）",
        box=box.SIMPLE_HEAVY,
        title_justify="left",
        pad_edge=False,
    )
    table.add_column("管线", no_wrap=True)
    table.add_column("正确率", justify="right", no_wrap=True)
    table.add_column("解析丢失", justify="right", no_wrap=True)
    table.add_column("排序丢失", justify="right", no_wrap=True)
    table.add_column("命中答错", justify="right", no_wrap=True)
    table.add_column("可执行诊断建议", no_wrap=True)
    for r in rows:
        table.add_row(*r)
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
        prefix = f"{bucket}："
        body = sentence[len(prefix) :] if sentence.startswith(prefix) else sentence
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
    faith = summary.get("faithfulness") or {}
    faith_entries = [
        f"{p}:{v['mean_score']*100:.0f}%(cov {v['coverage']*100:.0f}%)"
        for p, v in faith.items()
        if isinstance(v, dict) and v.get("mean_score") is not None and v.get("coverage") is not None
    ]
    if faith_entries:
        parts.append("忠实度 " + "/".join(faith_entries))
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
    parts.append(
        f"ragdoctor {manifest.get('ragdoctor_version', '?')} @ {manifest.get('git_commit', '?')}"
    )
    return Text("\n" + " · ".join(parts) + "\n", style="dim")


def render_report(
    run_dir: str | Path,
    console: Console | None = None,
    *,
    main_metric: str | None = None,
) -> None:
    """渲染一份完整终端报告：校验 manifest → 分域对比表 → 失败三分解 → 结论段 → 溯源行 → 警告。"""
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

    raw_main = main_metric or manifest.get("main_metric", "ndcg@10")
    main_spec, cmp_key = normalize_metric_spec(raw_main)

    console.print(f"[bold]RAGDoctor 分域体检报告[/bold] · {run_dir.as_posix()}")
    comparisons = _comparison_map(summary, cmp_key)
    tables_spec = []
    for spec, label in DEFAULT_METRIC_TABLES:
        clean_lbl = label.replace(" ★", "")
        tables_spec.append((spec, f"{clean_lbl} ★" if spec == main_spec else clean_lbl))
    if not any(s == main_spec for s, _ in tables_spec):
        tables_spec.insert(0, (main_spec, f"{cmp_key} ★"))

    for spec, label in tables_spec:
        if spec.startswith("correctness") and manifest.get("judge") is None:
            continue
        if spec.startswith("citation") and not any(
            _lookup(r, spec) is not None for r in matrix.values()
        ):
            continue
        if spec.startswith("cost") and not any(
            r.get("mean_cost_rmb") is not None or r.get("cost_partial") for r in matrix.values()
        ):
            continue
        console.print()
        console.print(
            render_metric_table(
                summary,
                pipelines,
                buckets,
                matrix,
                spec,
                label,
                console=console,
                comparisons=comparisons if spec == main_spec else None,
            )
        )
    if manifest.get("judge") is not None:
        fail_table = render_failure_table(pipelines, matrix)
        if fail_table is not None:
            console.print()
            console.print(fail_table)
    console.print()
    console.print(render_conclusions(summary))
    console.print(render_caption(run_dir, manifest, summary))

    warnings = list(summary.get("warnings", [])) + list(manifest.get("warnings", []))
    if warnings:
        console.print("[yellow]【警告】[/yellow]")
        for warning in dict.fromkeys(warnings):
            console.print(Text(f"⚠ {warning}"), style="yellow")
    console.print(
        Text(
            "符号：▲ Holm 校正后显著领先 · ▼ 显著落后 · ≈ 未检出差异；差值为该管线 − 基线"
            f"（{pipelines[0]}），单位「个点」；★ = 预注册主指标（次要指标括号差值为探索性）。",
            style="dim",
        )
    )


def render_markdown(run_dir: str | Path, *, main_metric: str | None = None) -> str:
    """导出标准 GitHub Flavored Markdown 体检报告（适用于 GitHub PR 评论 / CI Summary）。"""
    run_dir = Path(run_dir)
    manifest = load_manifest(run_dir)
    missing = missing_manifest_fields(manifest)
    if missing:
        raise ValueError(f"manifest.json 缺必填项 {missing}：不允许出无出处的报告")
    summary = load_summary(run_dir)
    pipelines, buckets, matrix = _report_matrix(summary)
    if not pipelines:
        return "# RAGDoctor 分域体检报告\n\nsummary.json 中无管线数据。\n"

    raw_main = main_metric or manifest.get("main_metric", "ndcg@10")
    main_spec, cmp_key = normalize_metric_spec(raw_main)
    comparisons = _comparison_map(summary, cmp_key)
    baseline = pipelines[0]

    lines: list[str] = [
        f"# RAGDoctor 分域体检报告 · `{run_dir.as_posix()}`",
        "",
        f"- **参评管线**：`{'` / `'.join(pipelines)}`",
        f"- **评测题数**：`{manifest.get('qa_count', 0)}` 题（主指标：`{cmp_key} ★`）",
    ]
    judge = manifest.get("judge")
    if judge:
        lines.append(f"- **跨家族 Judge**：`{judge.get('model')}` (`{judge.get('correctness_prompt_version')}`)")
    lines.append("")

    conclusions = summary.get("conclusions") or {}
    if conclusions:
        lines.append("## 分域选型结论")
        lines.append("")
        for bucket, sentence in conclusions.items():
            lbl = _BUCKET_LABELS.get(bucket, bucket)
            prefix = f"{bucket}："
            body = sentence[len(prefix) :] if sentence.startswith(prefix) else sentence
            lines.append(f"- **{lbl}**：{body}")
        lines.append("")

    lines.append("## 分域指标对比矩阵")
    lines.append("")
    for spec, raw_lbl in DEFAULT_METRIC_TABLES:
        clean_lbl = raw_lbl.replace(" ★", "")
        label = f"{clean_lbl} ★" if spec == main_spec else clean_lbl
        if spec.startswith("correctness") and judge is None:
            continue
        if spec.startswith(("citation", "cost")) and not any(
            _lookup(r, spec) is not None or (spec.startswith("cost") and r.get("cost_partial"))
            for r in matrix.values()
        ):
            continue
        is_cost = spec.startswith("cost:")
        col_headers = [_bucket_label(b, matrix.get((baseline, b)) or {}) for b in buckets]
        lines.append(f"### {label}")
        lines.append("")
        lines.append("| 管线 | " + " | ".join(col_headers) + " |")
        lines.append("| :--- | " + " | ".join("---:" for _ in buckets) + " |")
        for name in pipelines:
            cells: list[str] = []
            for b in buckets:
                rep = matrix.get((name, b))
                partial_cost = bool(is_cost and rep and rep.get("cost_partial"))
                val = _lookup(rep, spec)
                cmp = None
                exp_diff = None
                if name != baseline:
                    if spec == main_spec:
                        cmp = comparisons.get((b, name, baseline))
                        if cmp is None:
                            fl = comparisons.get((b, baseline, name))
                            if fl is not None:
                                cmp = {**fl, "diff": -fl["diff"]}
                    elif not is_cost and val is not None:
                        base_v = _lookup(matrix.get((baseline, b)), spec)
                        if base_v is not None:
                            exp_diff = val - base_v
                cells.append(
                    _cell(
                        val,
                        percent=not is_cost,
                        partial_cost=partial_cost,
                        comparison=cmp,
                        exploratory_diff=exp_diff,
                    ).plain
                )
            lines.append(f"| **{name}** | " + " | ".join(cells) + " |")
        lines.append("")

    if judge is not None:
        lines.append("## 失败归因三分解（总体）")
        lines.append("")
        lines.append("| 管线 | 正确率 | 解析丢失 `parse_loss` | 排序丢失 `rank_loss` | 命中答错 `prl` |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for name in pipelines:
            f = (matrix.get((name, OVERALL_BUCKET)) or {}).get("failure") or {}
            if f.get("answer_acc") is None:
                continue
            lines.append(
                f"| **{name}** | {f['answer_acc']*100:.0f}% | {(f.get('parse_loss') or 0)*100:.0f}% | "
                f"{(f.get('rank_loss') or 0)*100:.0f}% | {(f.get('prl') or 0)*100:.0f}% |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_compare_report(diff_result: Mapping[str, Any], console: Console | None = None) -> None:
    """渲染跨实验回归对比表（ragdoctor compare <run_a> <run_b>）。"""
    console = console or Console()
    symbols = _symbols(console)
    pa, pb = diff_result["pipeline_a"], diff_result["pipeline_b"]
    ra, rb = diff_result["run_a"], diff_result["run_b"]
    metric = diff_result["metric"]

    console.print(
        f"[bold]RAGDoctor 跨实验配对回归对比[/bold] · 指标 [cyan]{metric}[/cyan] · 共同题数 n={diff_result['shared_qids']}"
    )
    console.print(f"  A (基线): {ra} [{pa}]")
    console.print(f"  B (候选): {rb} [{pb}]")

    table = Table(box=box.SIMPLE_HEAVY, pad_edge=False)
    table.add_column("分域", no_wrap=True)
    table.add_column("共同题数", justify="right", no_wrap=True)
    table.add_column("A 均值", justify="right", no_wrap=True)
    table.add_column("B 均值", justify="right", no_wrap=True)
    table.add_column("B − A (百分点)", justify="right", no_wrap=True)
    table.add_column("95% 配对 CI", justify="right", no_wrap=True)
    table.add_column("置换 p 值", justify="right", no_wrap=True)

    for row in diff_result.get("rows", []):
        b_lbl = _BUCKET_LABELS.get(row["bucket"], row["bucket"])
        diff = row["diff"]
        sign = "+" if diff >= 0 else "-"
        marker = symbols[2]
        style = None
        if row["significant"]:
            marker = symbols[0] if diff > 0 else symbols[1]
            style = "green" if diff > 0 else "red"
        diff_txt = Text(f"{marker} {sign}{abs(diff)*100:.1f}", style=style)
        ci_txt = f"[{row['ci_low']*100:+.1f}, {row['ci_high']*100:+.1f}]"
        table.add_row(
            b_lbl,
            str(row["n"]),
            f"{row['mean_a']*100:.1f}%",
            f"{row['mean_b']*100:.1f}%",
            diff_txt,
            ci_txt,
            f"{row['p_value']:.4f}",
        )
    console.print()
    console.print(table)
    ca, cb, cd = diff_result.get("cost_mean_a"), diff_result.get("cost_mean_b"), diff_result.get("cost_diff")
    if ca is not None and cb is not None and cd is not None:
        console.print(
            f"\n单题标准成本：A = ¥{ca:.4f} → B = ¥{cb:.4f}（变化 {cd:+.4f} 元/题）"
        )
