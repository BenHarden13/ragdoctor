"""单文件 HTML 报告（M3 交付面，SPEC §3.3：可看、可逐题下钻）。

单文件的硬约束：数据全部内嵌，双击打开就能看——**不引外部 JS**。唯一的图
（Recall@k 曲线）用内联 SVG 画：CDN 版 ECharts 会破坏离线单文件性，而这条
曲线只需要折线+坐标轴，手写 SVG 二十行。数据侧仍是 summary.json 的同一份
聚合（终端表与 HTML 表同源，不会出现两个数）。

下钻粒度 = 逐题：qid / 问题 / 答案 / judge 判定与理由 / 命中页 vs gold 页 /
nDCG@10 / 失败原因。badcase 分析从这里进（SPEC §3.3 的入口承诺）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment

from ragdoctor.core.schema import load_qa
from ragdoctor.eval.runner import OVERALL_BUCKET, load_manifest, load_summary

_TEMPLATE = """\
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>RAGDoctor 体检报告 · {{ run_dir }}</title>
<style>
  :root { --ink:#1a1a1a; --dim:#888; --line:#e3e3e3; --bg:#fafafa; --accent:#0f6ea8; }
  * { box-sizing: border-box; }
  body { font: 14px/1.65 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;
         color: var(--ink); margin: 0; background: var(--bg); }
  main { max-width: 1080px; margin: 0 auto; padding: 28px 20px 80px; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  h2 { font-size: 17px; margin: 36px 0 10px; border-left: 4px solid var(--accent); padding-left: 10px; }
  .meta { color: var(--dim); font-size: 12.5px; }
  table { border-collapse: collapse; width: 100%; background: #fff; font-size: 13px; }
  th, td { border: 1px solid var(--line); padding: 6px 10px; text-align: right; }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  th { background: #f0f4f8; font-weight: 600; }
  tr:hover td { background: #f6fafd; }
  .dim { color: var(--dim); }
  .small-n { color: var(--dim); }
  .up::after { content: " ▲"; color: #1a7f37; }
  .down::after { content: " ▼"; color: #c0392b; }
  details { margin: 2px 0; }
  summary { cursor: pointer; }
  .verdict-CORRECT { color: #1a7f37; font-weight: 600; }
  .verdict-PARTIAL { color: #b8860b; font-weight: 600; }
  .verdict-INCORRECT, .verdict-UNPARSABLE { color: #c0392b; font-weight: 600; }
  .verdict-ABSTAIN { color: #7048b6; font-weight: 600; }
  .warn { background: #fff8e1; border: 1px solid #f0d896; padding: 8px 12px;
          border-radius: 6px; margin: 6px 0; font-size: 12.5px; }
  .cards { display: flex; gap: 14px; flex-wrap: wrap; margin: 14px 0; }
  .card { background: #fff; border: 1px solid var(--line); border-radius: 8px;
          padding: 10px 16px; min-width: 150px; }
  .card .k { color: var(--dim); font-size: 12px; }
  .card .v { font-size: 19px; font-weight: 650; }
  footer { margin-top: 50px; color: var(--dim); font-size: 12px;
           border-top: 1px solid var(--line); padding-top: 12px; }
</style>
</head>
<body>
<main>
  <h1>RAGDoctor 分域体检报告</h1>
  <p class="meta">{{ run_dir }} · {{ manifest.created_at }} · ragdoctor {{ manifest.ragdoctor_version }} @ {{ manifest.git_commit }}{% if manifest.git_dirty %}（dirty）{% endif %}</p>

  <div class="cards">
    <div class="card"><div class="k">题数</div><div class="v">{{ manifest.qa_count }}</div></div>
    <div class="card"><div class="k">管线</div><div class="v">{{ pipelines|join(' / ') }}</div></div>
    {% if judge %}
    <div class="card"><div class="k">judge</div><div class="v" style="font-size:14px">{{ judge.model }}<br><span class="dim" style="font-weight:400">{{ judge.correctness_prompt_version }}</span></div></div>
    {% endif %}
    <div class="card"><div class="k">主指标</div><div class="v" style="font-size:15px">{{ manifest.main_metric }}</div></div>
    <div class="card"><div class="k">k 值</div><div class="v">{{ manifest.ks|join(', ') }}</div></div>
  </div>

  {% for warning in warnings %}
  <div class="warn">⚠ {{ warning }}</div>
  {% endfor %}

  <h2>分域对比</h2>
  {% for table in tables %}
  <p style="margin:18px 0 6px;font-weight:600">{{ table.label }}</p>
  <table>
    <tr><th>指标</th><th>管线</th>
    {% for b in table.buckets %}<th class="{{ 'small-n' if b.small }}">{{ b.label }}{% if b.small %}（样本少）{% endif %}</th>{% endfor %}
    </tr>
    {% for row in table.rows %}
    <tr>
      <td>{{ row.metric }}</td><td>{{ row.pipeline }}</td>
      {% for cell in row.cells %}
      <td class="{{ cell.cls }}">{{ cell.text }}</td>
      {% endfor %}
    </tr>
    {% endfor %}
  </table>
  {% endfor %}
  <p class="meta">▲ = Holm 校正后显著领先 · ▼ = 显著落后 · 无符号 = 未检出差异；差值为该管线 − 基线（{{ baseline }}），单位「个点」。</p>

  {% if conclusions %}
  <h2>结论</h2>
  {% for c in conclusions %}<p style="margin:4px 0">· <b>{{ c.label }}</b>：{{ c.body }}</p>{% endfor %}
  {% endif %}

  <h2>Recall@k</h2>
  <svg viewBox="0 0 {{ svg.width }} {{ svg.height }}" style="max-width:760px;width:100%;background:#fff;border:1px solid var(--line);border-radius:6px">
    {% for item in svg.series %}
    <polyline fill="none" stroke="{{ item.color }}" stroke-width="2.2"
              points="{{ item.points }}"/>
    {% endfor %}
    {% for label in svg.x_labels %}
    <text x="{{ label.x }}" y="{{ svg.height - 14 }}" font-size="12" text-anchor="middle" fill="#888">{{ label.text }}</text>
    {% endfor %}
    {% for label in svg.y_labels %}
    <text x="30" y="{{ label.y }}" font-size="12" text-anchor="end" fill="#888">{{ label.text }}</text>
    {% endfor %}
  </svg>
  <p class="meta">{% for item in svg.series %}<span style="color:{{ item.color }}">■</span> {{ item.name }}　{% endfor %}（总体桶 macro；曲线平段 = 页 run 深度耗尽，不是饱和）</p>

  <h2>索引 · 成本 · 延迟</h2>
  <table>
    <tr><th>管线</th><th>页数</th><th>chunk 数</th><th>文本覆盖率</th><th>索引成本(¥)</th><th>元/千页</th><th>元/题</th><th>P50 total(ms)</th><th>P95 total(ms)</th></tr>
    {% for row in cost_rows %}
    <tr>
      <td>{{ row.pipeline }}</td>
      <td>{{ row.pages }}</td>
      <td>{{ row.chunks }}</td>
      <td>{{ row.coverage }}</td>
      <td>{{ row.index_cost }}</td>
      <td>{{ row.per_1k }}</td>
      <td>{{ row.per_query }}</td>
      <td>{{ row.p50 }}</td>
      <td>{{ row.p95 }}</td>
    </tr>
    {% endfor %}
  </table>

  <h2>逐题下钻（badcase 入口）</h2>
  <p class="meta">共 {{ drill_rows|length }} 条记录。点开看完整答案与 judge 理由；error 非空的行是失败隔离落档的题。</p>
  <table>
    <tr><th>qid</th><th>管线</th><th>判定</th><th>nDCG@10</th><th>命中页</th><th>gold 页</th><th>问题 / 答案 / judge</th></tr>
    {% for r in drill_rows %}
    <tr>
      <td>{{ r.qid }}</td>
      <td>{{ r.pipeline }}</td>
      <td class="verdict-{{ r.label }}">{{ r.label or "—" }}</td>
      <td>{{ r.ndcg }}</td>
      <td>{{ r.hit_pages }}</td>
      <td>{{ r.gold_pages }}</td>
      <td style="max-width:460px;text-align:left">
        {% if r.error %}<span style="color:#c0392b">失败：{{ r.error }}</span>{% endif %}
        <details {% if not r.label or r.label in ('INCORRECT','UNPARSABLE') %}open{% endif %}>
          <summary style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{{ r.question }}</summary>
          <p style="margin:6px 0 2px"><b>答案：</b>{{ r.answer }}</p>
          {% if r.reference %}<p style="margin:2px 0"><b>参考：</b>{{ r.reference }}</p>{% endif %}
          {% if r.reason %}<p style="margin:2px 0;color:#555"><b>judge：</b>{{ r.reason }}{% if r.missing %}（缺要点：{{ r.missing }}）{% endif %}</p>{% endif %}
        </details>
      </td>
    </tr>
    {% endfor %}
  </table>

  <footer>
    口径版本 {{ manifest.spec_versions.metric }} / {{ manifest.spec_versions.cost }} · 生成器 prompt {{ manifest.generator_prompt_version }}
    · qa_sha256 {{ manifest.qa_sha256[:12] }} · 并发 {{ manifest.concurrency.questions }}
    · seeds {{ manifest.seeds }}<br>
    符号 ▲▼ 只认 Holm 校正后的 p；跨桶跨指标的比较为探索性，未校正。
    本报告由模板生成，未经任何 LLM 撰写。
  </footer>
</main>
</body>
</html>
"""

_COLORS = ("#0f6ea8", "#c0504d", "#1a7f37", "#7048b6", "#b8860b", "#555555")
_BUCKET_LABELS = {
    "text": "纯文本", "table": "表格", "scan": "扫描件", "formula": "公式",
    "unknown": "未知", OVERALL_BUCKET: "总体",
}


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.0f}"


def _lookup(report: dict | None, spec: str) -> float | None:
    if report is None:
        return None
    group, key = spec.split(":", 1)
    if group == "retrieval":
        entry = report.get("retrieval", {}).get(key)
        return entry.get("mean") if entry else None
    if group == "correctness":
        entry = report.get(key)
        return entry.get("mean") if isinstance(entry, dict) else None
    if group == "cost":
        return report.get(key) if isinstance(report.get(key), (int, float)) else None
    return None


def _table_views(summary: dict, pipelines: list[str], buckets: list[str],
                 matrix: dict, comparisons: dict) -> list[dict]:
    specs = [
        ("retrieval:ndcg@10", "nDCG@10 ★"),
        ("retrieval:recall@5", "Page-Recall@5"),
        ("correctness:correctness", "正确率(judge)"),
        ("cost:mean_cost_rmb", "元/题"),
    ]
    views: list[dict] = []
    baseline = pipelines[0]
    for spec, label in specs:
        if spec.startswith("correctness") and not any(
            _lookup(matrix.get((p, b)), spec) is not None for p in pipelines for b in buckets
        ):
            continue
        rows = []
        for name in pipelines:
            cells = []
            for bucket in buckets:
                value = _lookup(matrix.get((name, bucket)), spec)
                cell = {"text": _fmt_pct(value), "cls": ""}
                if value is not None and not spec.startswith("cost:"):
                    cell["text"] = _fmt_pct(value)
                elif value is not None:
                    cell["text"] = f"{value:.4f}"
                if name != baseline:
                    cmp = comparisons.get((bucket, name, baseline)) or _flip(
                        comparisons.get((bucket, baseline, name))
                    )
                    if cmp is not None:
                        marker = "≈"
                        if cmp.get("significant"):
                            marker = "up" if cmp["diff"] > 0 else "down"
                        if marker in ("up", "down"):
                            cell["cls"] = marker
                        sign = "+" if cmp["diff"] >= 0 else "-"
                        cell["text"] += f" {sign}{abs(cmp['diff']) * 100:.0f}"
                cells.append(cell)
            rows.append({"metric": label, "pipeline": name, "cells": cells})
        views.append({
            "label": label,
            "buckets": [
                {"label": _BUCKET_LABELS.get(b, b), "small": _small(matrix, pipelines, b)}
                for b in buckets
            ],
            "rows": rows,
        })
    return views


def _small(matrix: dict, pipelines: list[str], bucket: str) -> bool:
    for name in pipelines:
        report = matrix.get((name, bucket))
        if report and 0 < report.get("n_scored", 0) < 10:
            return True
    return False


def _flip(cmp: dict | None) -> dict | None:
    if cmp is None:
        return None
    return {**cmp, "diff": -cmp["diff"]}


def _recall_svg(summary: dict, pipelines: list[str], ks: list[int]) -> dict:
    """Recall@k 折线（总体桶，macro）。SVG 手画：单文件不能依赖 CDN。"""
    width, height, left, top = 720, 260, 44, 18
    plot_w, plot_h = width - left - 16, height - top - 34
    series = []
    for idx, name in enumerate(pipelines):
        points = []
        for i, k in enumerate(ks):
            value = _lookup(
                _bucket_report(summary, name, OVERALL_BUCKET), f"retrieval:recall@{k}"
            )
            if value is None:
                continue
            x = left + (i / max(1, len(ks) - 1)) * plot_w
            y = top + (1 - value) * plot_h
            points.append(f"{x:.1f},{y:.1f}")
        if points:
            series.append({
                "name": name, "color": _COLORS[idx % len(_COLORS)],
                "points": " ".join(points),
            })
    return {
        "width": width, "height": height, "series": series,
        "x_labels": [
            {"x": left + (i / max(1, len(ks) - 1)) * plot_w, "text": f"@{k}"}
            for i, k in enumerate(ks)
        ],
        "y_labels": [
            {"y": top + (1 - v) * plot_h + 4, "text": f"{v:.0f}"}
            for v in (0.0, 0.5, 1.0)
        ],
    }


def _bucket_report(summary: dict, pipeline: str, bucket: str) -> dict | None:
    for report in summary.get("buckets", []):
        if report["pipeline"] == pipeline and report["bucket"] == bucket:
            return report
    return None


def _drill_rows(run_dir: Path, summary: dict) -> list[dict]:
    from ragdoctor.eval.cost import load_records

    scores: dict[tuple[str, str], dict] = {}
    scores_path = run_dir / "retrieval_scores.jsonl"
    if scores_path.is_file():
        for line in scores_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                scores[(entry["pipeline"], entry["qid"])] = entry
    verdicts: dict[tuple[str, str], dict] = {}
    judge_path = run_dir / "judge.jsonl"
    if judge_path.is_file():
        for line in judge_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                verdicts[(entry["pipeline"], entry["qid"])] = entry
    rows: list[dict] = []
    for record in load_records(run_dir / "runs.jsonl"):
        verdict = verdicts.get((record.pipeline, record.qid), {})
        scored = scores.get((record.pipeline, record.qid), {})
        hit_pages = "、".join(
            f"{ev['doc']}#{ev['page']}" for ev in _hit_pages(record)
        ) or "—"
        ndcg = scored.get("ndcg_at", {}).get("10")
        rows.append({
            "qid": record.qid,
            "pipeline": record.pipeline,
            "question": record.question,
            "answer": record.answer or "（空）",
            "reference": "",
            "label": verdict.get("label", ""),
            "reason": verdict.get("reason", ""),
            "missing": "；".join(verdict.get("missing_points", [])),
            "ndcg": f"{ndcg:.2f}" if isinstance(ndcg, (int, float)) else "—",
            "hit_pages": hit_pages,
            "gold_pages": "—",  # qa.jsonl 未随 run 归档时如实显示 —；有则由调用方回填
            "error": record.error or "",
        })
    rows.sort(key=lambda r: (r["pipeline"], r["qid"]))
    return rows


def _hit_pages(record) -> list[dict]:
    return [
        {"doc": ev.doc, "page": ev.page}
        for ev in record.retrieval.page_hits()[:5]
    ]


def _cost_rows(summary: dict, manifest: dict) -> list[dict]:
    rows = []
    for name in manifest.get("pipelines", []):
        index = summary.get("index", {}).get(name, {})
        costs = summary.get("costs_by_pipeline", {}).get(name, {})
        latency = summary.get("latency", {}).get(name, {}).get("total", {})
        per_query = costs.get("mean_rmb")
        coverage = index.get("text_coverage")
        p50, p95 = latency.get("p50"), latency.get("p95")
        rows.append({
            "pipeline": name,
            "pages": index.get("total_pages", "—"),
            "chunks": index.get("total_chunks", "—"),
            "coverage": f"{coverage * 100:.0f}%" if isinstance(coverage, (int, float)) else "—",
            "index_cost": f"{index.get('cost_rmb', 0):.4f}",
            "per_1k": f"{index['cost_per_1k_pages_rmb']:.4f}"
            if isinstance(index.get("cost_per_1k_pages_rmb"), (int, float)) else "?",
            "per_query": f"{per_query:.4f}" if isinstance(per_query, (int, float)) else "?",
            "p50": f"{p50:.0f}" if isinstance(p50, (int, float)) else "—",
            "p95": f"{p95:.0f}" if isinstance(p95, (int, float)) else "—",
        })
    return rows


def render_html(run_dir: str | Path) -> str:
    """渲染单文件 HTML 报告，返回完整 HTML 文本（调用方负责写盘）。"""
    run_dir = Path(run_dir)
    manifest = load_manifest(run_dir)
    summary = load_summary(run_dir)

    pipelines, buckets, matrix = [], [], {}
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
    if not pipelines:
        pipelines = list(manifest.get("pipelines", []))

    comparisons = {}
    for c in summary.get("comparisons", []):
        if c.get("metric") == manifest.get("main_metric", "ndcg@10"):
            comparisons[(c["bucket"], c["pipeline_a"], c["pipeline_b"])] = c

    # gold 页来自 qa.jsonl（未随 run 归档时下钻表 gold 列如实显示 —）
    queries = {}
    qa_path = manifest.get("qa_path")
    if qa_path and Path(qa_path).is_file():
        try:
            queries = {q.qid: q for q in load_qa(qa_path)}
        except Exception:
            queries = {}

    conclusions = []
    for bucket, sentence in summary.get("conclusions", {}).items():
        prefix = f"{bucket}："
        conclusions.append({
            "label": _BUCKET_LABELS.get(bucket, bucket),
            "body": sentence[len(prefix):] if sentence.startswith(prefix) else sentence,
        })

    drill_rows = _drill_rows(run_dir, summary)
    for row in drill_rows:
        query = queries.get(row["qid"])
        if query is not None:
            row["reference"] = query.reference_answer or ""
            row["gold_pages"] = "、".join(
                f"{ev.doc}#{ev.page}" for ev in query.evidence
            ) or "—"

    env = Environment(autoescape=True)
    template = env.from_string(_TEMPLATE)
    return template.render(
        run_dir=str(run_dir),
        manifest=manifest,
        judge=manifest.get("judge"),
        pipelines=pipelines,
        baseline=pipelines[0] if pipelines else "",
        warnings=list(dict.fromkeys(
            list(summary.get("warnings", [])) + list(manifest.get("warnings", []))
        )),
        tables=_table_views(summary, pipelines, buckets, matrix, comparisons),
        conclusions=conclusions,
        svg=_recall_svg(summary, pipelines, list(manifest.get("ks", [1, 3, 5, 10]))),
        cost_rows=_cost_rows(summary, manifest),
        drill_rows=drill_rows,
    )
