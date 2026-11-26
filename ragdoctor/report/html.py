"""单文件交互式 HTML 分域体检报告（工程诊断面板：核心结论与五维雷达 + 分域矩阵 + 失败归因与帕累托 + TCO 测算 + 逐题诊断与 CSV/PDF 导出）。

单文件硬约束：
- **零外部网络请求**：不引任何外部 JS/CSS/字体（``src="http`` 与 ``href="http`` 恒为 0），离线双击即开；
- **数据源唯一**：全部聚合数字直接读取 ``summary.json`` / ``manifest.json``，与终端报告严格同源；
- **工程化协作与诊断**：
  1. 顶栏集成一键导出 UTF-8 BOM CSV 明细（Excel 直接打开不乱码）、打印/导出 PDF（专用 ``@media print`` 排版）与浅色/深色外观切换；
  2. 紧凑实验报告头 + 五维能力雷达图（纯文本 / 多栏表格 / 盖章扫描件 / 数学公式 / 出处引用F1）；
  3. 分域对比矩阵（支持指标速切与全部展开、单元格微进度条、Holm 校正显著性标记 ``▲`` / ``▼``）；
  4. 失败归因三分解、Recall@k 曲线、成本-效果帕累托前沿图；
  5. 生产环境 TCO 成本测算器（文档规模 × 日均问答量双滑块实时核算首月总预算与达标最低成本方案）；
  6. 逐题下钻与按题横向对比诊断台（支持分域/错题筛选、关键词检索、答案出处页码 ``.cite-chip`` 高亮）。
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from jinja2 import Environment
from markupsafe import Markup, escape

from ragdoctor.core.schema import load_qa
from ragdoctor.eval.retrieval_metrics import normalize_doc_id
from ragdoctor.eval.runner import OVERALL_BUCKET, load_manifest, load_summary

_COLORS = (
    "#0969da",  # Primer Blue
    "#1a7f37",  # Primer Green
    "#8250df",  # Primer Purple
    "#bc4c00",  # Rust Orange
    "#cf222e",  # Crimson Red
    "#0e7490",  # Deep Cyan
)

_BUCKET_LABELS = {
    "text": "纯文本",
    "table": "表格",
    "scan": "扫描件",
    "formula": "公式",
    "unknown": "未知",
    OVERALL_BUCKET: "总体",
}

_CITE_RE = re.compile(
    r"(?:[（(]\s*)?《([^》\n<>]{1,90})》\s*(第\s*[0-9,\-\s~～至、]+\s*页(?:\s*[、及和]\s*第?\s*[0-9,\-\s~～至、]+\s*页)*)(?:\s*[）)])?"
    r"|(?:[（(\[]\s*)([A-Za-z0-9_\-\.\u4e00-\u9fa5]{1,90}\.(?:pdf|docx|doc|md|txt))\s*"
    r"(?:#p?([0-9,\-]+)|[，,]?\s*(第\s*[0-9,\-\s~～至、]+\s*页)|[，,]\s*p\.?\s*([0-9,\-]+))(?:\s*[）)\]])"
)


def _safe_json(obj: Any) -> str:
    """序列化内嵌 JSON 并转义尖括号与行分隔符，杜绝脚本注入及意外 HTML 标签子串。"""
    return (
        json.dumps(obj, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _format_answer_html(text: str | None) -> Markup:
    """安全转义答案文本，并将出处引用（如《fin_report_2025.pdf》第 2 页）高亮为页码标签。"""
    safe_str = str(escape(text or "（空）"))

    def _repl(m: re.Match[str]) -> str:
        if m.group(1):
            doc, pg = m.group(1).strip(), re.sub(r"\s+", " ", m.group(2).strip())
            return (
                f'<span class="cite-chip" title="文档出处引用">'
                f'<span class="cite-doc">《{doc}》</span>'
                f'<span class="cite-pg">{pg}</span></span>'
            )
        doc = m.group(3).strip()
        pg = m.group(5) or (f"P.{m.group(4)}" if m.group(4) else f"P.{m.group(6)}")
        pg = re.sub(r"\s+", " ", pg.strip())
        return (
            f'<span class="cite-chip" title="文档出处引用">'
            f'<span class="cite-doc">{doc}</span>'
            f'<span class="cite-pg">{pg}</span></span>'
        )

    return Markup(_CITE_RE.sub(_repl, safe_str))


_TEMPLATE = """\
<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAGDoctor 分域体检报告 · {{ run_dir }}</title>
<script>
(function(){
  try {
    var t = localStorage.getItem('ragdoctor-theme');
    if (t === 'dark' || t === 'light') {
      document.documentElement.setAttribute('data-theme', t);
    }
  } catch (e) {}
})();
</script>
<style>
  :root, [data-theme="light"] {
    --bg: #f6f8fa;
    --surface: #ffffff;
    --surface-subtle: #f6f8fa;
    --surface-hover: #f3f4f6;
    --border: #d0d7de;
    --border-subtle: #eaeef2;
    --border-strong: #afb8c1;
    --ink: #1f2328;
    --ink-2: #424a53;
    --muted: #656d76;
    --ring: rgba(9, 105, 218, 0.22);
    --accent: #0969da;
    --accent-soft: rgba(9, 105, 218, 0.08);
    --accent-border: rgba(9, 105, 218, 0.28);
    --ok: #1a7f37;
    --ok-bg: rgba(26, 127, 55, 0.09);
    --ok-border: rgba(26, 127, 55, 0.28);
    --warn: #9a6700;
    --warn-bg: rgba(154, 103, 0, 0.09);
    --warn-border: rgba(154, 103, 0, 0.28);
    --bad: #cf222e;
    --bad-bg: rgba(207, 34, 46, 0.08);
    --bad-border: rgba(207, 34, 46, 0.28);
    --purple: #8250df;
    --purple-bg: rgba(130, 80, 223, 0.08);
    --purple-border: rgba(130, 80, 223, 0.28);
    --chart-grid: #eaeef2;
    --chart-axis: #8c959f;
    --chart-sweet: rgba(26, 127, 55, 0.05);
    --chart-sweet-stroke: rgba(26, 127, 55, 0.30);
    --shadow: 0 1px 2px rgba(27, 31, 36, 0.04);
    --shadow-float: 0 6px 18px rgba(27, 31, 36, 0.12);
    --win-card-bg: rgba(26, 127, 55, 0.035);
    --bad-card-bg: rgba(207, 34, 46, 0.035);
    --cite-bg: rgba(9, 105, 218, 0.07);
    --cite-border: rgba(9, 105, 218, 0.24);
    --cite-ink: #0969da;
  }

  [data-theme="dark"] {
    --bg: #0d1117;
    --surface: #161b22;
    --surface-subtle: #0d1117;
    --surface-hover: #1f242c;
    --border: #30363d;
    --border-subtle: #21262d;
    --border-strong: #484f58;
    --ink: #e6edf3;
    --ink-2: #b1bac4;
    --muted: #7d8590;
    --ring: rgba(47, 129, 247, 0.32);
    --accent: #2f81f7;
    --accent-soft: rgba(47, 129, 247, 0.14);
    --accent-border: rgba(47, 129, 247, 0.38);
    --ok: #3fb950;
    --ok-bg: rgba(63, 185, 80, 0.13);
    --ok-border: rgba(63, 185, 80, 0.35);
    --warn: #d29922;
    --warn-bg: rgba(210, 153, 34, 0.13);
    --warn-border: rgba(210, 153, 34, 0.35);
    --bad: #f85149;
    --bad-bg: rgba(248, 81, 73, 0.13);
    --bad-border: rgba(248, 81, 73, 0.35);
    --purple: #a371f7;
    --purple-bg: rgba(163, 113, 247, 0.13);
    --purple-border: rgba(163, 113, 247, 0.35);
    --chart-grid: #21262d;
    --chart-axis: #6e7681;
    --chart-sweet: rgba(63, 185, 80, 0.07);
    --chart-sweet-stroke: rgba(63, 185, 80, 0.32);
    --shadow: 0 1px 2px rgba(1, 4, 9, 0.32);
    --shadow-float: 0 8px 24px rgba(1, 4, 9, 0.68);
    --win-card-bg: rgba(63, 185, 80, 0.06);
    --bad-card-bg: rgba(248, 81, 73, 0.06);
    --cite-bg: rgba(47, 129, 247, 0.14);
    --cite-border: rgba(47, 129, 247, 0.35);
    --cite-ink: #58a6ff;
  }

  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    font: 13.5px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    margin: 0;
    background-color: var(--bg);
  }
  code, pre, .mono {
    font-family: ui-monospace, "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }

  /* Top Navigation Bar */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 90;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
  }
  .topbar-inner {
    max-width: 1280px;
    margin: 0 auto;
    padding: 8px 20px;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-weight: 650;
    font-size: 14px;
    color: var(--ink);
    text-decoration: none;
  }
  .brand-mark {
    width: 22px;
    height: 22px;
    border-radius: 5px;
    background: var(--ink);
    color: var(--surface);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .crumb-sep {
    color: var(--border-strong);
    font-size: 13px;
    user-select: none;
  }
  .meta-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 8px;
    border-radius: 5px;
    font-size: 11.5px;
    background: var(--surface-subtle);
    border: 1px solid var(--border-subtle);
    color: var(--muted);
    max-width: 240px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .topnav {
    display: flex;
    align-items: center;
    gap: 2px;
    margin-left: auto;
    flex-wrap: wrap;
  }
  .topnav a {
    color: var(--ink-2);
    text-decoration: none;
    font-size: 12.5px;
    font-weight: 500;
    padding: 4px 9px;
    border-radius: 5px;
    transition: background 0.12s, color 0.12s;
  }
  .topnav a:hover {
    background: var(--surface-hover);
    color: var(--ink);
  }
  .top-actions {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .action-btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 550;
    line-height: 1.4;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    box-shadow: var(--shadow);
    transition: border-color 0.12s, background 0.12s;
  }
  .action-btn:hover {
    border-color: var(--border-strong);
    background: var(--surface-hover);
  }
  .action-btn-primary {
    border-color: var(--accent-border);
    background: var(--accent-soft);
    color: var(--accent);
  }
  .action-btn-primary:hover {
    border-color: var(--accent);
    background: var(--accent-soft);
  }
  [data-theme="light"] .icon-sun { display: none; }
  [data-theme="dark"] .icon-moon { display: none; }

  main {
    max-width: 1280px;
    margin: 0 auto;
    padding: 20px 20px 72px;
  }

  section.sec-block {
    scroll-margin-top: 56px;
    margin-top: 28px;
  }
  section.sec-block:first-child {
    margin-top: 0;
  }

  .sec-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin: 0 0 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border-subtle);
  }
  h2 {
    font-size: 16px;
    font-weight: 650;
    letter-spacing: -0.01em;
    margin: 0;
    color: var(--ink);
  }
  .meta { color: var(--muted); font-size: 12px; }

  /* Compact Engineering Report Header */
  header.hero {
    background: var(--surface);
    color: var(--ink);
    padding: 16px 20px;
    border-radius: 6px;
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    box-shadow: var(--shadow);
  }
  .hero-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    flex-wrap: wrap;
  }
  header.hero h1 {
    font-size: 20px;
    font-weight: 650;
    margin: 0 0 6px;
    letter-spacing: -0.015em;
    color: var(--ink);
  }
  header.hero .hero-meta {
    color: var(--muted);
    font-size: 12px;
    margin: 0;
    display: flex;
    flex-wrap: wrap;
    gap: 6px 14px;
    align-items: center;
  }
  header.hero .hero-meta code {
    color: var(--ink-2);
    background: var(--surface-subtle);
    border: 1px solid var(--border-subtle);
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 11.5px;
  }
  .hero-best {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 11px;
    border-radius: 6px;
    background: var(--ok-bg);
    border: 1px solid var(--ok-border);
    color: var(--ok);
    font-size: 12px;
    font-weight: 600;
    white-space: nowrap;
  }
  .hero-pipes {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
    padding-top: 12px;
    border-top: 1px solid var(--border-subtle);
  }
  .hero-pipe-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 4px 10px;
    border-radius: 6px;
    background: var(--surface-subtle);
    border: 1px solid var(--border-subtle);
    font-size: 12px;
    color: var(--ink);
  }
  .pipe-dot {
    width: 8px;
    height: 8px;
    border-radius: 2px;
    display: inline-block;
    flex-shrink: 0;
  }

  .exec-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(330px, 1fr);
    gap: 14px;
    margin-top: 14px;
    align-items: stretch;
  }
  @media (max-width: 980px) {
    .exec-grid { grid-template-columns: 1fr; }
    .topnav { display: none; }
  }

  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 10px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 11px 14px;
    box-shadow: var(--shadow);
  }
  .card .k {
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 550;
  }
  .card .v {
    font-size: 18px;
    font-weight: 650;
    margin-top: 3px;
    letter-spacing: -0.015em;
    color: var(--ink);
  }
  .card .sub {
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 2px;
  }

  .domain-section-title {
    font-size: 12.5px;
    font-weight: 650;
    color: var(--ink-2);
    margin: 14px 0 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .domain-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
    gap: 10px;
  }
  .domain-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 11px 13px;
    box-shadow: var(--shadow);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 8px;
  }
  .domain-card .d-title {
    font-weight: 650;
    font-size: 13px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
  }
  .domain-card .d-body {
    font-size: 12px;
    color: var(--ink-2);
    line-height: 1.5;
  }
  .domain-rx {
    font-size: 11.5px;
    font-weight: 550;
    color: var(--ink-2);
    padding-top: 6px;
    border-top: 1px solid var(--border-subtle);
  }

  /* Radar Card */
  .radar-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 14px 16px;
    box-shadow: var(--shadow);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .radar-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
  }
  .radar-head h3 {
    margin: 0;
    font-size: 13.5px;
    font-weight: 650;
    color: var(--ink);
  }
  .radar-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 8px;
  }
  .radar-leg-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 8px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: var(--surface-subtle);
    font-size: 11.5px;
    font-weight: 550;
    color: var(--ink-2);
    cursor: pointer;
    transition: border-color 0.12s, background 0.12s;
  }
  .radar-leg-item:hover, .radar-leg-item.active {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--ink);
  }
  .radar-poly {
    transition: fill-opacity 0.15s ease, stroke-width 0.15s ease, opacity 0.15s ease;
  }

  /* Badges */
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 600;
    line-height: 1.45;
    border: 1px solid transparent;
    white-space: nowrap;
  }
  .badge-ok { background: var(--ok-bg); color: var(--ok); border-color: var(--ok-border); }
  .badge-warn { background: var(--warn-bg); color: var(--warn); border-color: var(--warn-border); }
  .badge-bad { background: var(--bad-bg); color: var(--bad); border-color: var(--bad-border); }
  .badge-info { background: var(--accent-soft); color: var(--accent); border-color: var(--accent-border); }
  .badge-purple { background: var(--purple-bg); color: var(--purple); border-color: var(--purple-border); }
  .badge-neutral { background: var(--surface-subtle); color: var(--muted); border-color: var(--border); }

  .warn {
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    padding: 8px 12px;
    border-radius: 6px;
    margin: 10px 0 0;
    font-size: 12px;
    color: var(--warn);
  }

  /* Matrix Tables */
  .matrix-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
    gap: 12px;
  }
  .matrix-grid.single-focus {
    grid-template-columns: 1fr;
  }
  @media (max-width: 720px) {
    .matrix-grid { grid-template-columns: 1fr; }
  }
  .matrix-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
    box-shadow: var(--shadow);
  }
  .matrix-card-head {
    padding: 9px 14px;
    background: var(--surface-subtle);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .matrix-card-title {
    font-weight: 650;
    font-size: 13px;
    color: var(--ink);
  }
  .table-scroll {
    overflow-x: auto;
  }
  table {
    border-collapse: collapse;
    width: 100%;
    background: var(--surface);
    font-size: 12.5px;
  }
  th, td {
    border-bottom: 1px solid var(--border-subtle);
    padding: 8px 11px;
    text-align: right;
  }
  tr:last-child td { border-bottom: none; }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  #sec-matrix .matrix-grid:not(.single-focus) th:first-child,
  #sec-matrix .matrix-grid:not(.single-focus) td:first-child { display: none; }
  #sec-matrix .matrix-grid:not(.single-focus) th,
  #sec-matrix .matrix-grid:not(.single-focus) td { padding: 7px 9px; }
  th {
    background: var(--surface-subtle);
    border-bottom: 1px solid var(--border);
    font-weight: 600;
    font-size: 11.5px;
    color: var(--muted);
    white-space: nowrap;
  }
  tbody tr:hover td { background: var(--surface-hover); }
  .dim, .small-n { color: var(--muted); }

  .metric-cell {
    position: relative;
    white-space: nowrap;
  }
  .metric-cell.is-best .cell-val {
    font-weight: 700;
    color: var(--ink);
  }
  .cell-inner {
    display: inline-flex;
    align-items: center;
    justify-content: flex-end;
    gap: 5px;
  }
  .cell-bar {
    display: block;
    height: 3px;
    border-radius: 2px;
    background: var(--border-subtle);
    margin-top: 3px;
    overflow: hidden;
  }
  .cell-bar > i {
    display: block;
    height: 100%;
    border-radius: 2px;
  }
  .delta-pill {
    display: inline-flex;
    align-items: center;
    padding: 0 5px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 600;
  }
  .delta-up, .up .delta-pill {
    background: var(--ok-bg);
    color: var(--ok);
    border: 1px solid var(--ok-border);
  }
  .delta-down, .down .delta-pill {
    background: var(--bad-bg);
    color: var(--bad);
    border: 1px solid var(--bad-border);
  }
  .delta-neutral {
    background: var(--surface-subtle);
    color: var(--muted);
    border: 1px solid var(--border-subtle);
  }
  .base-tag {
    font-size: 10.5px;
    padding: 0 5px;
    border-radius: 4px;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    color: var(--muted);
    margin-left: 4px;
    font-weight: 500;
  }

  /* Failure Attribution Box */
  .failure-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 14px 16px;
    box-shadow: var(--shadow);
    margin-bottom: 14px;
  }
  .fail-row {
    display: grid;
    grid-template-columns: 125px minmax(0, 1fr) 250px;
    gap: 12px;
    align-items: center;
    padding: 7px 0;
    border-bottom: 1px solid var(--border-subtle);
  }
  .fail-row:last-of-type { border-bottom: none; }
  @media (max-width: 780px) {
    .fail-row { grid-template-columns: 1fr; gap: 6px; }
  }
  .fail-pipe {
    display: flex;
    align-items: center;
    gap: 7px;
    font-weight: 600;
    font-size: 12.5px;
    color: var(--ink);
  }
  .fail-track {
    display: flex;
    width: 100%;
    height: 22px;
    border-radius: 4px;
    overflow: hidden;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    gap: 1px;
  }
  .fail-seg {
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    font-size: 11px;
    font-weight: 650;
    cursor: pointer;
    overflow: hidden;
    white-space: nowrap;
    transition: opacity 0.12s;
  }
  .fail-seg:hover { opacity: 0.88; }
  .rx-tag {
    display: inline-flex;
    align-items: center;
    padding: 3px 9px;
    border-radius: 4px;
    font-size: 11.5px;
    font-weight: 600;
    justify-self: start;
  }
  .rx-bad { background: var(--bad-bg); color: var(--bad); border: 1px solid var(--bad-border); }
  .rx-warn { background: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn-border); }
  .rx-purple { background: var(--purple-bg); color: var(--purple); border: 1px solid var(--purple-border); }
  .rx-ok { background: var(--ok-bg); color: var(--ok); border: 1px solid var(--ok-border); }

  .legend-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 10px;
    padding-top: 9px;
    border-top: 1px solid var(--border-subtle);
    font-size: 11.5px;
    color: var(--muted);
  }
  .legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .legend-swatch {
    width: 9px;
    height: 9px;
    border-radius: 2px;
    display: inline-block;
  }

  /* Dual SVG Charts */
  .chart-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 14px;
  }
  @media (max-width: 600px) {
    .chart-grid { grid-template-columns: 1fr; }
  }
  .chart-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 14px 16px;
    box-shadow: var(--shadow);
  }
  .chart-box h3 {
    font-size: 13.5px;
    font-weight: 650;
    margin: 0 0 10px;
    color: var(--ink);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .rd-tip-node {
    cursor: pointer;
  }

  /* Compact Production TCO Calculator */
  .tco-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 16px 18px;
    box-shadow: var(--shadow);
    margin-bottom: 14px;
  }
  .tco-grid {
    display: grid;
    grid-template-columns: minmax(270px, 0.85fr) minmax(0, 1.45fr);
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 860px) {
    .tco-grid { grid-template-columns: 1fr; }
  }
  .tco-controls {
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 13px 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .slider-group label {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 12px;
    font-weight: 600;
    color: var(--ink-2);
    margin-bottom: 4px;
  }
  .slider-val {
    font-size: 12.5px;
    font-weight: 650;
    color: var(--accent);
  }
  input[type="range"].rd-slider {
    width: 100%;
    accent-color: var(--accent);
    cursor: pointer;
    margin: 2px 0;
  }
  .tco-presets {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .preset-btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink-2);
    font-size: 11.5px;
    padding: 3px 8px;
    border-radius: 5px;
    cursor: pointer;
    transition: border-color 0.12s, color 0.12s;
  }
  .preset-btn:hover {
    border-color: var(--accent);
    color: var(--accent);
  }
  .tco-bars {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .tco-row {
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 12px;
    background: var(--surface);
  }
  .tco-row.tco-winner {
    border-color: var(--ok-border);
    background: var(--win-card-bg);
  }
  .tco-row-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 5px;
    font-size: 12.5px;
  }
  .tco-bar-track {
    height: 7px;
    border-radius: 3px;
    background: var(--surface-subtle);
    border: 1px solid var(--border-subtle);
    display: flex;
    overflow: hidden;
  }
  .tco-seg-idx {
    height: 100%;
    background: var(--muted);
    transition: width 0.18s ease;
  }
  .tco-seg-q {
    height: 100%;
    transition: width 0.18s ease;
  }
  .tco-row-foot {
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 4px;
    font-size: 11.5px;
    color: var(--muted);
  }

  /* Toolbar & Filter Buttons */
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    margin: 10px 0 12px;
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 8px 12px;
    border-radius: 6px;
    box-shadow: var(--shadow);
  }
  .pill {
    border: 1px solid var(--border);
    background: var(--surface-subtle);
    color: var(--ink-2);
    padding: 4px 10px;
    border-radius: 5px;
    font-size: 12px;
    font-weight: 550;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    transition: border-color 0.12s, background 0.12s, color 0.12s;
  }
  .pill:hover {
    border-color: var(--border-strong);
    color: var(--ink);
  }
  .pill.active {
    background: var(--accent);
    border-color: var(--accent);
    color: #ffffff;
    font-weight: 600;
  }
  .pill-cnt {
    font-size: 11px;
    padding: 0 5px;
    border-radius: 4px;
    background: rgba(101, 109, 118, 0.14);
    color: inherit;
  }
  .pill.active .pill-cnt {
    background: rgba(255, 255, 255, 0.22);
    color: #ffffff;
  }
  .search-input {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    border-radius: 5px;
    padding: 4px 10px;
    font-size: 12px;
    min-width: 220px;
    margin-left: auto;
    outline: none;
  }
  .search-input:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 2px var(--ring);
  }

  /* Side-by-Side Badcase Cards */
  .sbs-list {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .sbs-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 13px 16px;
    box-shadow: var(--shadow);
  }
  .sbs-head {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 9px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border-subtle);
  }
  .qid-chip {
    font-size: 11.5px;
    padding: 1px 6px;
    border-radius: 4px;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    color: var(--ink-2);
  }
  .sbs-q {
    font-weight: 650;
    font-size: 13.5px;
    color: var(--ink);
  }
  .sbs-ref-bar {
    font-size: 12px;
    color: var(--ink-2);
    background: var(--surface-subtle);
    border: 1px solid var(--border-subtle);
    border-left: 3px solid var(--border-strong);
    border-radius: 4px;
    padding: 5px 10px;
    margin-bottom: 10px;
  }
  .sbs-cols {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
    gap: 10px;
  }
  .sbs-col {
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 12px;
    background: var(--surface-subtle);
    font-size: 12.5px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .sbs-col.col-win {
    border-color: var(--ok-border);
    background: var(--win-card-bg);
  }
  .sbs-col.col-bad {
    border-color: var(--bad-border);
    background: var(--bad-card-bg);
  }
  .sbs-col-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .sbs-metrics-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    font-size: 11.5px;
    color: var(--muted);
  }
  .ndcg-tag {
    padding: 0 5px;
    border-radius: 4px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--ink-2);
    font-weight: 600;
  }
  .sbs-ans {
    margin: 2px 0;
    color: var(--ink);
    white-space: pre-wrap;
    word-break: break-word;
    line-height: 1.6;
  }
  .sbs-judge-note {
    margin-top: auto;
    padding-top: 6px;
    border-top: 1px solid var(--border-subtle);
    font-size: 11.5px;
    color: var(--muted);
  }

  /* Citation Chip Highlight */
  .cite-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 0 6px;
    margin: 0 2px;
    border-radius: 4px;
    background: var(--cite-bg);
    border: 1px solid var(--cite-border);
    color: var(--cite-ink);
    font-size: 11.5px;
    font-weight: 600;
    vertical-align: baseline;
    white-space: nowrap;
  }
  .cite-pg {
    padding-left: 4px;
    border-left: 1px solid var(--cite-border);
    font-weight: 650;
  }

  .verdict-CORRECT { color: var(--ok); font-weight: 650; font-size: 11.5px; }
  .verdict-PARTIAL { color: var(--warn); font-weight: 650; font-size: 11.5px; }
  .verdict-INCORRECT, .verdict-UNPARSABLE { color: var(--bad); font-weight: 650; font-size: 11.5px; }
  .verdict-ABSTAIN { color: var(--purple); font-weight: 650; font-size: 11.5px; }

  details { margin: 2px 0; }
  summary { cursor: pointer; font-weight: 550; color: var(--ink); }

  /* Floating Tooltip */
  .rd-tooltip {
    position: fixed;
    z-index: 200;
    pointer-events: none;
    max-width: 290px;
    padding: 8px 11px;
    border-radius: 6px;
    background: var(--surface);
    border: 1px solid var(--border-strong);
    box-shadow: var(--shadow-float);
    color: var(--ink);
    font-size: 12px;
    line-height: 1.45;
  }
  .rd-tooltip-title {
    font-weight: 650;
    margin-bottom: 2px;
    color: var(--ink);
  }
  .rd-tooltip-body {
    color: var(--ink-2);
  }

  .hidden { display: none !important; }

  footer {
    margin-top: 44px;
    color: var(--muted);
    font-size: 11.5px;
    border-top: 1px solid var(--border);
    padding-top: 14px;
    line-height: 1.65;
  }

  /* Clean Print / PDF Export Layout */
  @media print {
    :root, [data-theme="dark"], [data-theme="light"] {
      --bg: #ffffff;
      --surface: #ffffff;
      --surface-subtle: #f6f8fa;
      --border: #d0d7de;
      --border-subtle: #eaeef2;
      --border-strong: #afb8c1;
      --ink: #1f2328;
      --ink-2: #424a53;
      --muted: #656d76;
      --shadow: none;
    }
    body {
      background: #ffffff;
      color: #1f2328;
      font-size: 11.5px;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }
    .topbar, .toolbar, .tco-presets, .rd-tooltip {
      display: none !important;
    }
    main {
      max-width: 100%;
      padding: 0;
      margin: 0;
    }
    section.sec-block {
      margin-top: 18px;
    }
    header.hero, .card, .domain-card, .radar-card, .matrix-card, .failure-card, .chart-box, .tco-panel, .sbs-card {
      box-shadow: none !important;
      break-inside: avoid;
      page-break-inside: avoid;
    }
    .exec-grid, .chart-grid, .tco-grid {
      grid-template-columns: 1fr 1fr;
    }
  }
</style>
</head>
<body>

<nav class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="#sec-hero">
      <span class="brand-mark" aria-hidden="true">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
          <path d="M22 12h-4l-3 9L9 3l-3 9H2"/>
        </svg>
      </span>
      <span>RAGDoctor</span>
    </a>
    <span class="crumb-sep">/</span>
    <span class="meta-chip mono" title="{{ run_dir }}">{{ run_dir }}</span>
    <span class="meta-chip">{% if judge %}judge={{ judge.model }}{% else %}judge=未启用{% endif %}</span>
    <div class="topnav">
      <a href="#sec-hero">概览与雷达</a>
      <a href="#sec-matrix">分域矩阵</a>
      <a href="#sec-charts">归因与曲线</a>
      <a href="#sec-tco">TCO 测算</a>
      <a href="#sec-badcase">逐题诊断</a>
    </div>
    <div class="top-actions">
      <button type="button" class="action-btn action-btn-primary" onclick="rdExportCsv()" title="导出全部逐题评测明细为 UTF-8 BOM CSV（Excel 双击直接打开不乱码）">
        <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M8 2v8.5M4.5 7.5L8 11l3.5-3.5M2.5 13.5h11"/>
        </svg>
        <span>导出 CSV 明细</span>
      </button>
      <button type="button" class="action-btn" onclick="window.print()" title="打印当前报告或另存为 PDF 附件">
        <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M4 6V2h8v4M4 12H2.5A1.5 1.5 0 0 1 1 10.5v-3A1.5 1.5 0 0 1 2.5 6h11A1.5 1.5 0 0 1 15 7.5v3a1.5 1.5 0 0 1-1.5 1.5H12M4 10h8v4H4z"/>
        </svg>
        <span>打印 / 导出 PDF</span>
      </button>
      <button type="button" class="action-btn" id="rd-theme-btn" onclick="rdToggleTheme()" title="切换浅色或深色界面外观">
        <svg class="icon-moon" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M13.5 9.8A5.8 5.8 0 0 1 6.2 2.5a5.8 5.8 0 1 0 7.3 7.3Z"/>
        </svg>
        <svg class="icon-sun" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <circle cx="8" cy="8" r="3"/><path d="M8 1.5v1.8M8 12.7v1.8M1.5 8h1.8M12.7 8h1.8M3.4 3.4l1.3 1.3M11.3 11.3l1.3 1.3M3.4 12.6l1.3-1.3M11.3 4.7l1.3-1.3"/>
        </svg>
        <span id="rd-theme-label">深色外观</span>
      </button>
    </div>
  </div>
</nav>

<main>
  <section id="sec-hero" class="sec-block">
    <header class="hero">
      <div class="hero-top">
        <div>
          <h1>RAGDoctor 分域体检报告</h1>
          <p class="hero-meta">
            <span>实验目录：<code>{{ run_dir }}</code></span>
            <span>运行时间：{{ manifest.created_at }}</span>
            <span>版本：<code>ragdoctor {{ manifest.ragdoctor_version }} @ {{ manifest.git_commit }}{% if manifest.git_dirty %} (dirty){% endif %}</code></span>
            <span>{% if judge %}跨家族 Judge：<b>{{ judge.model }}</b> ({{ judge.correctness_prompt_version }}){% else %}跨家族 judge=未启用（仅检索与成本）{% endif %}</span>
          </p>
        </div>
        {% if best_overall %}
        <div class="hero-best">
          <span>综合最优：<b>{{ best_overall.name }}</b></span>
          <span>({{ best_overall.metric }} {{ best_overall.score_str }})</span>
        </div>
        {% endif %}
      </div>
      {% if pipe_cards %}
      <div class="hero-pipes">
        {% for p in pipe_cards %}
        <div class="hero-pipe-pill">
          <span class="pipe-dot" style="background:{{ p.color }}"></span>
          <b>{{ p.name }}</b>
          <span class="dim">{{ p.headline_label }}</span>
          <b>{{ p.headline_val }}</b>
          <span class="dim">· ¥{{ p.per_query }}/题</span>
        </div>
        {% endfor %}
      </div>
      {% endif %}
    </header>

    {% for warning in warnings %}
    <div class="warn"><b>注意：</b>{{ warning }}</div>
    {% endfor %}

    <div class="exec-grid">
      <div>
        <div class="kpi-grid">
          <div class="card">
            <div class="k">评测题数</div>
            <div class="v">{{ manifest.qa_count }}</div>
            <div class="sub">分域评测样本集</div>
          </div>
          <div class="card">
            <div class="k">参评管线</div>
            <div class="v" style="font-size:15px">{{ pipelines|join(' / ') }}</div>
            <div class="sub">共 {{ pipelines|length }} 条候选管线 · 基线 {{ baseline }}</div>
          </div>
          <div class="card">
            <div class="k">跨家族 Judge</div>
            {% if judge %}
            <div class="v" style="font-size:14.5px">{{ judge.model }}</div>
            <div class="sub">{{ judge.correctness_prompt_version }}</div>
            {% else %}
            <div class="v" style="font-size:14.5px;color:var(--muted)">未启用</div>
            <div class="sub">judge=未启用（仅检索与成本）</div>
            {% endif %}
          </div>
          <div class="card">
            <div class="k">预注册主指标</div>
            <div class="v" style="font-size:15.5px">{{ main_metric }} ★</div>
            <div class="sub">检索截断 k = {{ manifest.ks|join(', ') }}</div>
          </div>
        </div>

        {% if conclusions %}
        <div class="domain-section-title">
          <span>分域选型结论</span>
          <span class="meta">配对随机化检验（Holm 校正）</span>
        </div>
        <div class="domain-grid">
          {% for c in conclusions %}
          <div class="domain-card">
            <div>
              <div class="d-title">
                <span>{{ c.label }}</span>
                <span class="badge {{ c.badge_cls }}">{{ c.badge_text }}</span>
              </div>
              <div class="d-body" style="margin-top:5px">{{ c.body }}</div>
            </div>
            <div class="domain-rx">选型建议：{{ c.action }}</div>
          </div>
          {% endfor %}
        </div>
        {% endif %}
      </div>

      <div class="radar-card">
        <div class="radar-head">
          <div>
            <h3>五维能力雷达图</h3>
            <div class="meta">顶点口径：{{ radar.subtitle }}</div>
          </div>
          <span class="badge badge-neutral">五维覆盖对比</span>
        </div>
        <svg viewBox="0 0 {{ radar.width }} {{ radar.height }}" style="width:100%;max-width:410px;margin:4px auto 0;display:block">
          {% for ring in radar.rings %}
          <polygon points="{{ ring.points }}" fill="none" stroke="var(--chart-grid)" stroke-width="1" {% if not loop.last %}stroke-dasharray="3,3"{% endif %}/>
          {% endfor %}
          {% for axis in radar.axes %}
          <line x1="{{ radar.cx }}" y1="{{ radar.cy }}" x2="{{ axis.x }}" y2="{{ axis.y }}" stroke="var(--chart-grid)" stroke-width="1"/>
          <text x="{{ axis.lx }}" y="{{ axis.ly }}" font-size="11.5" font-weight="600" text-anchor="{{ axis.anchor }}" fill="var(--ink-2)">{{ axis.label }}</text>
          {% endfor %}
          {% for s in radar.series %}
          <g class="radar-poly" data-radar-idx="{{ loop.index0 }}">
            <polygon points="{{ s.poly }}" fill="{{ s.color }}" fill-opacity="0.12" stroke="{{ s.color }}" stroke-width="2" stroke-linejoin="round"/>
            {% for pt in s.dots %}
            <circle class="rd-tip-node" cx="{{ pt.x }}" cy="{{ pt.y }}" r="3.6" fill="var(--surface)" stroke="{{ s.color }}" stroke-width="2"
                    data-tip-title="{{ s.name }} · {{ pt.axis }}" data-tip-body="{{ pt.metric_name }}：{{ pt.val_str }}">
              <title>{{ s.name }} · {{ pt.axis }}: {{ pt.val_str }}</title>
            </circle>
            {% endfor %}
          </g>
          {% endfor %}
        </svg>
        <div class="radar-legend">
          {% for s in radar.series %}
          <button type="button" class="radar-leg-item" onmouseenter="rdFocusRadar({{ loop.index0 }})" onmouseleave="rdFocusRadar(-1)" onclick="rdPinRadar({{ loop.index0 }}, this)">
            <span class="pipe-dot" style="background:{{ s.color }}"></span>
            <span>{{ s.name }}</span>
            <span class="meta">均值 {{ s.avg_str }}</span>
          </button>
          {% endfor %}
        </div>
      </div>
    </div>
  </section>

  <section id="sec-matrix" class="sec-block">
    <div class="sec-head">
      <h2>分域对比矩阵</h2>
      <span class="meta">支持单指标聚焦或平铺对照 · 单元格进度条反映当前分域相对得分</span>
    </div>

    <div class="toolbar" style="margin-top:0">
      <button type="button" class="pill active" data-mtable="all" onclick="rdSetMatrixTab('all', this)">全部展开 ({{ tables|length }})</button>
      {% for table in tables %}
      <button type="button" class="pill" data-mtable="m-{{ loop.index0 }}" onclick="rdSetMatrixTab('m-{{ loop.index0 }}', this)">{{ table.label }}</button>
      {% endfor %}
    </div>

    <div id="rd-matrix-grid" class="matrix-grid">
      {% for table in tables %}
      <div class="matrix-card" data-mcard="m-{{ loop.index0 }}">
        <div class="matrix-card-head">
          <span class="matrix-card-title">{{ table.label }}</span>
          <span class="badge {{ 'badge-info' if table.is_main else ('badge-purple' if table.is_cost else 'badge-neutral') }}">{{ table.tag }}</span>
        </div>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>指标</th>
                <th>管线</th>
                {% for b in table.buckets %}
                <th class="{{ 'small-n' if b.small }}">{{ b.label }} <span class="dim">n={{ b.n }}</span>{% if b.small %}（样本少）{% endif %}</th>
                {% endfor %}
              </tr>
            </thead>
            <tbody>
              {% for row in table.rows %}
              <tr>
                <td class="dim">{{ row.metric }}</td>
                <td>
                  <span style="display:inline-flex;align-items:center;gap:6px">
                    <span class="pipe-dot" style="background:{{ row.color }}"></span>
                    <b>{{ row.pipeline }}</b>
                    {% if row.is_baseline %}<span class="base-tag">基线</span>{% endif %}
                  </span>
                </td>
                {% for cell in row.cells %}
                <td class="metric-cell {{ cell.cls }} {{ 'is-best' if cell.is_best }}">
                  <div class="cell-inner">
                    <span class="cell-val">{{ cell.val_text }}</span>
                    {% if cell.delta_text %}
                    <span class="delta-pill {{ cell.delta_cls }}">{{ cell.delta_text }}</span>
                    {% endif %}
                  </div>
                  {% if cell.bar_pct is not none %}
                  <span class="cell-bar"><i style="width:{{ cell.bar_pct }}%;background:{{ row.color }};opacity:{{ '0.85' if cell.is_best else '0.42' }}"></i></span>
                  {% endif %}
                </td>
                {% endfor %}
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </div>
      {% endfor %}
    </div>
    <p class="meta" style="margin:8px 0 0">▲ = Holm 校正后显著领先 · ▼ = 显著落后 · 无箭头 = 未检出显著差异；主指标（{{ main_metric }} ★）差值为该管线 − 基线（{{ baseline }}）的绝对百分点，次要指标括号内为探索性差值。</p>
  </section>

  <section id="sec-charts" class="sec-block">
    <div class="sec-head">
      <h2>失败归因与检索-成本曲线</h2>
      <span class="meta">悬浮数据点或分段条可查看归因比例与指标明细</span>
    </div>

    {% if failure_bars %}
    <div class="failure-card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px">
        <strong style="font-size:13.5px">失败归因三分解（1 − 正确率 = 解析丢失 + 排序丢失 + 命中仍答错）</strong>
        <span class="meta">按失分占比定位首要瓶颈阶段</span>
      </div>
      {% for bar in failure_bars %}
      <div class="fail-row">
        <div class="fail-pipe">
          <span class="pipe-dot" style="background:{{ bar.pipe_color }}"></span>
          <span>{{ bar.pipeline }}</span>
        </div>
        <div class="fail-track">
          {% for seg in bar.segments %}
          <div class="fail-seg" style="width:{{ seg.pct }}%;background:{{ seg.color }}"
               data-tip-title="{{ bar.pipeline }} · {{ seg.stage }}"
               data-tip-body="占比 {{ seg.detail_pct }} — {{ seg.desc }}"
               title="{{ seg.title }}">
            {% if seg.pct >= 9 %}{{ seg.label }}{% endif %}
          </div>
          {% endfor %}
        </div>
        <div>
          <span class="rx-tag {{ bar.rx_cls }}" data-tip-title="瓶颈归因建议 · {{ bar.pipeline }}" data-tip-body="{{ bar.rx_desc }}">{{ bar.rx_text }}</span>
        </div>
      </div>
      {% endfor %}
      <div class="legend-strip">
        <span class="legend-item"><i class="legend-swatch" style="background:#1a7f37"></i> 正确率 (Answer Acc)</span>
        <span class="legend-item"><i class="legend-swatch" style="background:#cf222e"></i> 解析丢失 parse_loss（标准证据页未入库，建议切换结构化或视觉解析）</span>
        <span class="legend-item"><i class="legend-swatch" style="background:#bc4c00"></i> 排序丢失 rank_loss（已入库未进前 5，建议引入混合检索与重排）</span>
        <span class="legend-item"><i class="legend-swatch" style="background:#8250df"></i> 命中仍答错 PRL（前 5 含证据页仍错，建议优化生成模型或提示词）</span>
      </div>
    </div>
    {% endif %}

    <div class="chart-grid">
      <div class="chart-box">
        <h3>
          <span>Recall@k 曲线（总体分域宏平均）</span>
          <span class="meta" style="font-weight:500">Top-k 页级召回率</span>
        </h3>
        <svg viewBox="0 0 {{ svg.width }} {{ svg.height }}" style="width:100%;display:block">
          <defs>
            {% for item in svg.series %}
            <linearGradient id="rd-rc-grad-{{ loop.index0 }}" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="{{ item.color }}" stop-opacity="0.12"/>
              <stop offset="100%" stop-color="{{ item.color }}" stop-opacity="0.0"/>
            </linearGradient>
            {% endfor %}
          </defs>
          {% for label in svg.y_labels %}
          <line x1="46" y1="{{ label.line_y }}" x2="{{ svg.width - 18 }}" y2="{{ label.line_y }}" stroke="var(--chart-grid)" stroke-dasharray="3,3"/>
          <text x="40" y="{{ label.y }}" font-size="11" text-anchor="end" fill="var(--muted)">{{ label.text }}</text>
          {% endfor %}
          {% for item in svg.series %}
          <polygon points="{{ item.area_points }}" fill="url(#rd-rc-grad-{{ loop.index0 }})"/>
          <polyline fill="none" stroke="{{ item.color }}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" points="{{ item.points }}"/>
          {% for pt in item.dots %}
          <circle class="rd-tip-node" cx="{{ pt.x }}" cy="{{ pt.y }}" r="3.8" fill="var(--surface)" stroke="{{ item.color }}" stroke-width="2"
                  data-tip-title="{{ item.name }} · Recall@{{ pt.k }}"
                  data-tip-body="页级召回率：{{ pt.val_str }}（截断 Top-{{ pt.k }}）">
            <title>{{ item.name }} {{ pt.tip }}</title>
          </circle>
          {% endfor %}
          {% endfor %}
          {% for label in svg.x_labels %}
          <text x="{{ label.x }}" y="{{ svg.height - 10 }}" font-size="11" font-weight="600" text-anchor="middle" fill="var(--muted)">{{ label.text }}</text>
          {% endfor %}
        </svg>
        <div class="legend-strip" style="margin-top:8px">
          {% for item in svg.series %}
          <span class="legend-item"><span class="pipe-dot" style="background:{{ item.color }}"></span> <b>{{ item.name }}</b></span>
          {% endfor %}
        </div>
      </div>

      <div class="chart-box">
        <h3>
          <span>成本与效果帕累托分布（单问成本 vs {{ pareto.y_title }}）</span>
          <span class="badge badge-ok">帕累托前沿</span>
        </h3>
        <svg viewBox="0 0 {{ pareto.width }} {{ pareto.height }}" style="width:100%;display:block">
          <rect x="{{ pareto.sweet_x }}" y="{{ pareto.sweet_y }}" width="{{ pareto.sweet_w }}" height="{{ pareto.sweet_h }}" rx="4"
                fill="var(--chart-sweet)" stroke="var(--chart-sweet-stroke)" stroke-dasharray="4,4"/>
          <text x="{{ pareto.sweet_x + 8 }}" y="{{ pareto.sweet_y + 15 }}" font-size="10.5" font-weight="600" fill="var(--ok)">帕累托优效低耗区间</text>
          <line x1="48" y1="{{ pareto.height - 34 }}" x2="{{ pareto.width - 22 }}" y2="{{ pareto.height - 34 }}" stroke="var(--chart-axis)"/>
          <line x1="48" y1="20" x2="48" y2="{{ pareto.height - 34 }}" stroke="var(--chart-axis)"/>
          {% for tick in pareto.y_ticks %}
          <line x1="48" y1="{{ tick.y }}" x2="{{ pareto.width - 22 }}" y2="{{ tick.y }}" stroke="var(--chart-grid)" stroke-dasharray="3,3"/>
          <text x="42" y="{{ tick.y + 4 }}" font-size="11" text-anchor="end" fill="var(--muted)">{{ tick.label }}</text>
          {% endfor %}
          {% if pareto.frontier_path %}
          <path d="{{ pareto.frontier_path }}" fill="none" stroke="var(--ok)" stroke-width="1.8" stroke-dasharray="5,4" opacity="0.88"/>
          {% endif %}
          {% for pt in pareto.points %}
          <circle cx="{{ pt.x }}" cy="{{ pt.y }}" r="{{ 10 if pt.is_pareto else 7 }}" fill="{{ pt.color }}" opacity="{{ 0.14 if pt.is_pareto else 0.08 }}"/>
          <circle class="rd-tip-node" cx="{{ pt.x }}" cy="{{ pt.y }}" r="{{ 5.5 if pt.is_pareto else 4.6 }}" fill="{{ pt.color }}" stroke="var(--surface)" stroke-width="1.8"
                  data-tip-title="{{ pt.name }}{% if pt.is_pareto %}（帕累托最优）{% endif %}"
                  data-tip-body="单问成本：¥{{ pt.cost_str }}/题 · {{ pareto.y_title }}：{{ pt.score_str }} · 建库：{{ pt.per_1k_str }}/千页">
            <title>{{ pt.name }}：¥{{ pt.cost_str }}/题，{{ pareto.y_title }}={{ pt.score_str }}</title>
          </circle>
          <text x="{{ pt.lx }}" y="{{ pt.ly }}" font-size="11" font-weight="600" text-anchor="{{ pt.anchor }}" fill="{{ pt.color }}">{{ pt.name }} (¥{{ pt.cost_str }})</text>
          {% endfor %}
          <text x="{{ pareto.width / 2 }}" y="{{ pareto.height - 8 }}" font-size="11" text-anchor="middle" fill="var(--muted)">单问标准成本（元/题，越靠左上综合性价比越高）</text>
        </svg>
        <p class="meta" style="margin:8px 0 0">虚线连接帕累托前沿方案（同成本效果最优或同效果成本最低）；标准成本按冷启动目录价核算。</p>
      </div>
    </div>
  </section>

  <section id="sec-tco" class="sec-block">
    <div class="sec-head">
      <h2>生产环境 TCO 成本测算与延迟账本</h2>
      <span class="meta">按业务文档规模与日均问答量核算各管线「建库一次性成本 + 月度问答成本 = 首月总预算」</span>
    </div>

    <div class="tco-panel">
      <div class="tco-grid">
        <div class="tco-controls">
          <div class="slider-group">
            <label for="rd-tco-pages">
              <span>文档库规模（千页）</span>
              <span class="slider-val" id="rd-tco-pages-lbl">50 千页 (50,000 页)</span>
            </label>
            <input type="range" class="rd-slider" id="rd-tco-pages" min="1" max="500" step="1" value="50" oninput="rdUpdateTco()">
            <div class="meta" style="display:flex;justify-content:space-between"><span>1 千页</span><span>250 千页</span><span>500 千页</span></div>
          </div>

          <div class="slider-group">
            <label for="rd-tco-qpd">
              <span>日均问答量（次/天）</span>
              <span class="slider-val" id="rd-tco-qpd-lbl">1,000 次/天</span>
            </label>
            <input type="range" class="rd-slider" id="rd-tco-qpd" min="50" max="10000" step="50" value="1000" oninput="rdUpdateTco()">
            <div class="meta" style="display:flex;justify-content:space-between"><span>50 次/天</span><span>5,000 次/天</span><span>10,000 次/天</span></div>
          </div>

          <div>
            <div class="meta" style="margin-bottom:5px;font-weight:600">典型业务规模预设：</div>
            <div class="tco-presets">
              <button type="button" class="preset-btn" onclick="rdSetTcoPreset(10, 200)">团队知识库 (10k页 · 200问/天)</button>
              <button type="button" class="preset-btn" onclick="rdSetTcoPreset(50, 1000)">部门级生产 (50k页 · 1k问/天)</button>
              <button type="button" class="preset-btn" onclick="rdSetTcoPreset(200, 5000)">企业级中台 (200k页 · 5k问/天)</button>
            </div>
          </div>
          <div class="meta" id="rd-tco-summary">按每月 30 天核算；质量达标线默认为最高管线得分的 80%。</div>
        </div>

        <div>
          <div id="rd-tco-bars" class="tco-bars">
            {% for row in cost_rows %}
            <div class="tco-row">
              <div class="tco-row-head">
                <span><b>{{ row.pipeline }}</b></span>
                <span class="mono">建库 ¥{{ row.per_1k }}/千页 · 问答 ¥{{ row.per_query }}/题</span>
              </div>
            </div>
            {% endfor %}
          </div>
          <div class="legend-strip" style="margin-top:8px">
            <span class="legend-item"><i class="legend-swatch" style="background:var(--muted)"></i> 建库一次性成本（文档千页 × 元/千页）</span>
            <span class="legend-item"><i class="legend-swatch" style="background:#0969da"></i> 月度问答成本（日均问答 × 30天 × 元/题）</span>
          </div>
        </div>
      </div>
    </div>

    <div class="matrix-card">
      <div class="matrix-card-head">
        <span class="matrix-card-title">索引 · 成本 · 延迟（生产选型账本）</span>
        <span class="meta">冷启动无缓存标准单价核算</span>
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr><th>管线</th><th>物理页数</th><th>检索单元数</th><th>索引页覆盖率</th><th>索引总成本(¥)</th><th>元/千页</th><th>元/题</th><th>P50 延迟(ms)</th><th>P95 延迟(ms)</th></tr>
          </thead>
          <tbody>
            {% for row in cost_rows %}
            <tr>
              <td>
                <span style="display:inline-flex;align-items:center;gap:6px">
                  <span class="pipe-dot" style="background:{{ row.color }}"></span>
                  <b>{{ row.pipeline }}</b>
                </span>
              </td>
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
          </tbody>
        </table>
      </div>
    </div>

    {% if faith_rows %}
    <div class="matrix-card" style="margin-top:12px">
      <div class="matrix-card-head">
        <span class="matrix-card-title">忠实度与幻觉诊断（Faithfulness · 仅做诊断，不单独排名）</span>
        <span class="badge badge-neutral">断言级核验</span>
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr><th>管线</th><th>忠实度 (Macro)</th><th>可判覆盖率 Coverage</th><th>平均断言数/题</th><th>拒答数</th><th>无文本代理跳过（扫描页）</th></tr>
          </thead>
          <tbody>
            {% for f in faith_rows %}
            <tr>
              <td>
                <span style="display:inline-flex;align-items:center;gap:6px">
                  <span class="pipe-dot" style="background:{{ f.color }}"></span>
                  <b>{{ f.pipeline }}</b>
                </span>
              </td>
              <td><b>{{ f.score }}</b></td>
              <td>{{ f.coverage }}</td>
              <td>{{ f.claims }}</td>
              <td>{{ f.abstained }}</td>
              <td>{{ f.no_ctx }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>
    </div>
    {% endif %}
  </section>

  <section id="sec-badcase" class="sec-block">
    <div class="sec-head">
      <h2>逐题下钻与按题横向对比</h2>
      <span class="meta" id="rd-visible-stat">支持按分域、错题分歧、归因阶段与关键词即时过滤</span>
    </div>

    <div class="toolbar">
      {% if sbs_rows and pipelines|length > 1 %}
      <button type="button" class="pill active" data-view="sbs" onclick="rdSetView('sbs', this)">
        <span>按题横向对比</span><span class="pill-cnt">{{ sbs_rows|length }}</span>
      </button>
      <button type="button" class="pill" data-view="flat" onclick="rdSetView('flat', this)">
        <span>逐条运行明细</span><span class="pill-cnt">{{ drill_rows|length }}</span>
      </button>
      <span style="color:var(--border)">|</span>
      {% endif %}
      <button type="button" class="pill active" data-bucket="all" onclick="rdSetBucket('all', this)">
        <span>全部领域</span><span class="pill-cnt" data-cnt-bucket="all">{{ nav_counts.all }}</span>
      </button>
      <button type="button" class="pill" data-bucket="text" onclick="rdSetBucket('text', this)">
        <span>纯文本</span><span class="pill-cnt" data-cnt-bucket="text">{{ nav_counts.text }}</span>
      </button>
      <button type="button" class="pill" data-bucket="table" onclick="rdSetBucket('table', this)">
        <span>表格</span><span class="pill-cnt" data-cnt-bucket="table">{{ nav_counts.table }}</span>
      </button>
      <button type="button" class="pill" data-bucket="scan" onclick="rdSetBucket('scan', this)">
        <span>扫描件</span><span class="pill-cnt" data-cnt-bucket="scan">{{ nav_counts.scan }}</span>
      </button>
      <button type="button" class="pill" data-bucket="formula" onclick="rdSetBucket('formula', this)">
        <span>公式</span><span class="pill-cnt" data-cnt-bucket="formula">{{ nav_counts.formula }}</span>
      </button>
      <span style="color:var(--border)">|</span>
      <button type="button" class="pill" data-filter="bad" onclick="rdToggleBad(this)">
        <span>错题/管线分歧</span><span class="pill-cnt" id="rd-cnt-bad">{{ nav_counts.bad }}</span>
      </button>
      <input type="search" class="search-input" id="rd-search" placeholder="搜索 qid / 题面 / 答案出处 / Judge 理由…" oninput="rdApply()">
    </div>

    {% if sbs_rows and pipelines|length > 1 %}
    <div id="rd-view-sbs" class="sbs-list">
      {% for q in sbs_rows %}
      <div class="sbs-card" data-bucket="{{ q.bucket }}" data-bad="{{ '1' if q.has_bad_or_diff else '0' }}">
        <div class="sbs-head">
          <span class="badge badge-info">{{ q.bucket_label }}</span>
          <code class="qid-chip">{{ q.qid }}</code>
          <span class="sbs-q">{{ q.question }}</span>
          <span class="meta" style="margin-left:auto">标准证据页：<code class="qid-chip">{{ q.gold_pages }}</code></span>
        </div>
        {% if q.reference %}
        <div class="sbs-ref-bar"><b>标准参考答案：</b>{{ q.reference }}</div>
        {% endif %}
        <div class="sbs-cols">
          {% for c in q.cells %}
          <div class="sbs-col {{ 'col-win' if c.label == 'CORRECT' else ('col-bad' if c.label in ('INCORRECT','UNPARSABLE') or c.error else '') }}"
               style="border-top: 2px solid {{ c.pipe_color }}">
            <div class="sbs-col-top">
              <span style="display:inline-flex;align-items:center;gap:6px">
                <span class="pipe-dot" style="background:{{ c.pipe_color }}"></span>
                <b>{{ c.pipeline }}</b>
              </span>
              <span style="display:inline-flex;align-items:center;gap:5px">
                {% if c.stage_badge %}<span class="badge {{ c.stage_cls }}">{{ c.stage_badge }}</span>{% endif %}
                <span class="verdict-{{ c.label }}">{{ c.label or '—' }}</span>
              </span>
            </div>
            <div class="sbs-metrics-row">
              <span class="ndcg-tag">nDCG@10 {{ c.ndcg }}</span>
              <span>Top5 命中：<span class="mono">{{ c.hit_pages }}</span></span>
            </div>
            {% if c.error %}
            <div style="color:var(--bad);margin-top:4px;font-weight:600">运行失败：{{ c.error }}</div>
            {% else %}
            <div class="sbs-ans">{{ c.answer_html }}</div>
            {% if c.reason %}
            <div class="sbs-judge-note"><b>Judge 诊断：</b>{{ c.reason }}{% if c.missing %} <span style="color:var(--bad)">（缺要点：{{ c.missing }}）</span>{% endif %}</div>
            {% endif %}
            {% endif %}
          </div>
          {% endfor %}
        </div>
      </div>
      {% endfor %}
    </div>
    {% endif %}

    <div id="rd-view-flat" class="{{ 'hidden' if sbs_rows and pipelines|length > 1 else '' }}">
      <p class="meta" style="margin:0 0 8px">共 {{ drill_rows|length }} 条运行记录（可点击顶栏「导出 CSV 明细」在 Excel 中筛选批注）。点开题面查看完整回答与 Judge 理由。</p>
      <div class="matrix-card">
        <div class="table-scroll">
          <table>
            <thead>
              <tr><th>qid</th><th>分域</th><th>管线</th><th>判定</th><th>归因诊断</th><th>nDCG@10</th><th>命中页</th><th>标准证据页</th><th>问题 / 答案 / Judge</th></tr>
            </thead>
            <tbody>
              {% for r in drill_rows %}
              <tr class="rd-flat-row" data-bucket="{{ r.bucket }}" data-bad="{{ '1' if r.is_bad else '0' }}">
                <td><code class="qid-chip">{{ r.qid }}</code></td>
                <td><span class="badge badge-info">{{ r.bucket_label }}</span></td>
                <td>
                  <span style="display:inline-flex;align-items:center;gap:5px">
                    <span class="pipe-dot" style="background:{{ r.pipe_color }}"></span>
                    <b>{{ r.pipeline }}</b>
                  </span>
                </td>
                <td class="verdict-{{ r.label }}">{{ r.label or "—" }}</td>
                <td>{% if r.stage_badge %}<span class="badge {{ r.stage_cls }}">{{ r.stage_badge }}</span>{% else %}—{% endif %}</td>
                <td><span class="ndcg-tag">{{ r.ndcg }}</span></td>
                <td class="mono">{{ r.hit_pages }}</td>
                <td class="mono">{{ r.gold_pages }}</td>
                <td style="max-width:460px;text-align:left">
                  {% if r.error %}<span style="color:var(--bad);font-weight:600">失败：{{ r.error }}</span>{% endif %}
                  <details {% if not r.label or r.label in ('INCORRECT','UNPARSABLE') %}open{% endif %}>
                    <summary style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{{ r.question }}</summary>
                    <div class="sbs-ans" style="margin:6px 0 4px"><b>答案：</b>{{ r.answer_html }}</div>
                    {% if r.reference %}<p style="margin:3px 0;color:var(--ink-2)"><b>参考：</b>{{ r.reference }}</p>{% endif %}
                    {% if r.reason %}<p style="margin:3px 0;color:var(--muted)"><b>Judge：</b>{{ r.reason }}{% if r.missing %}（缺要点：{{ r.missing }}）{% endif %}</p>{% endif %}
                  </details>
                </td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <footer>
    口径版本 {{ manifest.spec_versions.metric }} / {{ manifest.spec_versions.cost }} · 生成器 prompt {{ manifest.generator_prompt_version }}
    · {% if judge %}judge={{ judge.model }}{% else %}judge=未启用{% endif %}
    · qa_sha256 {{ manifest.qa_sha256[:12] }} · 并发 {{ manifest.concurrency.questions }}
    · seeds {{ manifest.seeds }}<br>
    符号 ▲▼ 仅对应 Holm 校正后的配对随机化检验显著结果；次要指标差值仅供探索性诊断。本报告由确定性模板生成，零外部网络依赖，未经任何大语言模型润色结论。
  </footer>

  <div id="rd-tooltip" class="rd-tooltip hidden">
    <div class="rd-tooltip-title" id="rd-tip-t"></div>
    <div class="rd-tooltip-body" id="rd-tip-b"></div>
  </div>
</main>

<script>
  var rdTcoData = {{ tco_json|safe }};
  var rdCountsByView = {{ counts_json|safe }};
  var rdCsvRows = {{ csv_json|safe }};
  var rdState = {
    view: "{{ 'sbs' if sbs_rows and pipelines|length > 1 else 'flat' }}",
    bucket: "all",
    onlyBad: false,
    pinnedRadar: -1
  };

  function rdSyncThemeBtn() {
    var cur = document.documentElement.getAttribute('data-theme') || 'light';
    var lbl = document.getElementById('rd-theme-label');
    if (lbl) {
      lbl.textContent = cur === 'dark' ? '浅色外观' : '深色外观';
    }
  }
  function rdToggleTheme() {
    var cur = document.documentElement.getAttribute('data-theme') || 'light';
    var next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('ragdoctor-theme', next); } catch (e) {}
    rdSyncThemeBtn();
  }

  function rdCsvCell(val) {
    var s = (val === null || val === undefined) ? '' : String(val);
    if (s.indexOf('"') !== -1 || s.indexOf(',') !== -1 || s.indexOf('\\n') !== -1 || s.indexOf('\\r') !== -1) {
      return '"' + s.replace(/"/g, '""') + '"';
    }
    return s;
  }
  function rdExportCsv() {
    var headers = ['qid', '分域', '管线', '问题', '模型回答', '标准参考答案', 'Judge判定', '归因阶段', 'nDCG@10', '命中页', '标准证据页', 'Judge理由'];
    var lines = [headers.map(rdCsvCell).join(',')];
    for (var i = 0; i < rdCsvRows.length; i++) {
      lines.push(rdCsvRows[i].map(rdCsvCell).join(','));
    }
    var blob = new Blob(['\\uFEFF' + lines.join('\\r\\n')], { type: 'text/csv;charset=utf-8;' });
    var url = URL.createObjectURL(blob);
    var link = document.createElement('a');
    link.setAttribute('href', url);
    link.setAttribute('download', 'ragdoctor_details.csv');
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(function() { URL.revokeObjectURL(url); }, 250);
  }

  function rdFocusRadar(idx) {
    var activeIdx = idx >= 0 ? idx : rdState.pinnedRadar;
    document.querySelectorAll('.radar-poly').forEach(function(g) {
      var gIdx = parseInt(g.getAttribute('data-radar-idx'), 10);
      var poly = g.querySelector('polygon');
      if (activeIdx < 0) {
        g.style.opacity = '1';
        if (poly) { poly.setAttribute('fill-opacity', '0.12'); poly.setAttribute('stroke-width', '2'); }
      } else if (gIdx === activeIdx) {
        g.style.opacity = '1';
        if (poly) { poly.setAttribute('fill-opacity', '0.26'); poly.setAttribute('stroke-width', '2.8'); }
      } else {
        g.style.opacity = '0.22';
        if (poly) { poly.setAttribute('fill-opacity', '0.05'); poly.setAttribute('stroke-width', '1.4'); }
      }
    });
  }
  function rdPinRadar(idx, btn) {
    rdState.pinnedRadar = (rdState.pinnedRadar === idx) ? -1 : idx;
    document.querySelectorAll('.radar-leg-item').forEach(function(el, i) {
      el.classList.toggle('active', i === rdState.pinnedRadar);
    });
    rdFocusRadar(-1);
  }

  function rdSetMatrixTab(key, btn) {
    document.querySelectorAll('[data-mtable]').forEach(function(el) {
      el.classList.toggle('active', el.getAttribute('data-mtable') === key);
    });
    var grid = document.getElementById('rd-matrix-grid');
    if (grid) grid.classList.toggle('single-focus', key !== 'all');
    document.querySelectorAll('[data-mcard]').forEach(function(card) {
      card.classList.toggle('hidden', key !== 'all' && card.getAttribute('data-mcard') !== key);
    });
  }

  function rdFmtMoney(v) {
    if (v >= 10000) return '¥' + v.toLocaleString('zh-CN', { minimumFractionDigits: 0, maximumFractionDigits: 0 });
    if (v >= 100) return '¥' + v.toLocaleString('zh-CN', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
    return '¥' + v.toFixed(2);
  }
  function rdSetTcoPreset(pagesK, qpd) {
    var pEl = document.getElementById('rd-tco-pages');
    var qEl = document.getElementById('rd-tco-qpd');
    if (pEl && qEl) {
      pEl.value = pagesK;
      qEl.value = qpd;
      rdUpdateTco();
    }
  }
  function rdUpdateTco() {
    var pEl = document.getElementById('rd-tco-pages');
    var qEl = document.getElementById('rd-tco-qpd');
    var box = document.getElementById('rd-tco-bars');
    if (!pEl || !qEl || !box || !rdTcoData.length) return;
    var pagesK = parseFloat(pEl.value) || 50;
    var qpd = parseFloat(qEl.value) || 1000;
    document.getElementById('rd-tco-pages-lbl').textContent = pagesK + ' 千页 (' + (pagesK * 1000).toLocaleString('zh-CN') + ' 页)';
    document.getElementById('rd-tco-qpd-lbl').textContent = qpd.toLocaleString('zh-CN') + ' 次/天 (月 ' + (qpd * 30).toLocaleString('zh-CN') + ' 问)';

    var maxScore = 0;
    rdTcoData.forEach(function(d) { if (d.score !== null && d.score > maxScore) maxScore = d.score; });
    var qualFloor = maxScore * 0.80;

    var computed = rdTcoData.map(function(d) {
      var hasPrice = (d.per_1k !== null && d.per_query !== null);
      var idxCost = hasPrice ? (pagesK * d.per_1k) : null;
      var qCost = hasPrice ? (qpd * 30 * d.per_query) : null;
      var total = hasPrice ? (idxCost + qCost) : null;
      var qualified = (d.score === null) || (d.score >= qualFloor);
      return { d: d, hasPrice: hasPrice, idxCost: idxCost, qCost: qCost, total: total, qualified: qualified };
    });

    var maxTotal = 0.01;
    var bestQualName = null, bestQualCost = Infinity;
    var cheapestName = null, cheapestCost = Infinity;
    computed.forEach(function(c) {
      if (c.total !== null) {
        if (c.total > maxTotal) maxTotal = c.total;
        if (c.total < cheapestCost) { cheapestCost = c.total; cheapestName = c.d.pipeline; }
        if (c.qualified && c.total < bestQualCost) { bestQualCost = c.total; bestQualName = c.d.pipeline; }
      }
    });

    var html = '';
    computed.forEach(function(c) {
      var isWin = (bestQualName && c.d.pipeline === bestQualName);
      var idxPct = c.hasPrice ? Math.max(0.5, (c.idxCost / maxTotal) * 100) : 0;
      var qPct = c.hasPrice ? Math.max(0.5, (c.qCost / maxTotal) * 100) : 0;
      if (idxPct + qPct > 100) {
        var scale = 100 / (idxPct + qPct);
        idxPct *= scale; qPct *= scale;
      }
      var badges = '';
      if (isWin) {
        badges += '<span class="badge badge-ok">达标最低成本方案</span> ';
      } else if (cheapestName === c.d.pipeline && !c.qualified) {
        badges += '<span class="badge badge-warn">低价但效果未达标</span> ';
      }
      if (c.d.score !== null) {
        badges += '<span class="badge badge-neutral">' + c.d.score_metric + ' ' + c.d.score.toFixed(1) + '%</span>';
      }
      html += '<div class="tco-row' + (isWin ? ' tco-winner' : '') + '">';
      html += '<div class="tco-row-head">';
      html += '<span style="display:inline-flex;align-items:center;gap:6px"><span class="pipe-dot" style="background:' + c.d.color + '"></span><b>' + c.d.pipeline + '</b> ' + badges + '</span>';
      html += '<span style="font-size:13.5px;font-weight:700;color:var(--ink)">' + (c.hasPrice ? ('首月总预算 ' + rdFmtMoney(c.total)) : '价格待补充 (?)') + '</span>';
      html += '</div>';
      html += '<div class="tco-bar-track">';
      if (c.hasPrice) {
        html += '<div class="tco-seg-idx" style="width:' + idxPct.toFixed(1) + '%" title="建库一次性成本"></div>';
        html += '<div class="tco-seg-q" style="width:' + qPct.toFixed(1) + '%;background:' + c.d.color + '" title="月度问答成本"></div>';
      }
      html += '</div>';
      html += '<div class="tco-row-foot">';
      if (c.hasPrice) {
        html += '<span>建库：<b>' + rdFmtMoney(c.idxCost) + '</b> (¥' + c.d.per_1k.toFixed(4) + '/千页) + 月问答：<b>' + rdFmtMoney(c.qCost) + '</b> (¥' + c.d.per_query.toFixed(4) + '/题)</span>';
      } else {
        html += '<span>缺少完整单价配置，暂无法推演生产预算</span>';
      }
      html += '<span>' + (c.d.p95 !== null ? ('P95 延迟 ' + c.d.p95 + ' ms') : '') + '</span>';
      html += '</div></div>';
    });
    box.innerHTML = html;
  }

  function rdRefreshPillCounts() {
    var map = rdCountsByView[rdState.view] || rdCountsByView.flat;
    if (!map) return;
    ['all', 'text', 'table', 'scan', 'formula'].forEach(function(k) {
      var el = document.querySelector('[data-cnt-bucket="' + k + '"]');
      if (el && map[k] !== undefined) el.textContent = map[k];
    });
    var badEl = document.getElementById('rd-cnt-bad');
    if (badEl && map.bad !== undefined) badEl.textContent = map.bad;
  }

  function rdSetView(v, btn) {
    rdState.view = v;
    document.querySelectorAll('[data-view]').forEach(function(el) {
      el.classList.toggle('active', el.getAttribute('data-view') === v);
    });
    var sbs = document.getElementById('rd-view-sbs');
    var flat = document.getElementById('rd-view-flat');
    if (sbs) sbs.classList.toggle('hidden', v !== 'sbs');
    if (flat) flat.classList.toggle('hidden', v !== 'flat');
    rdRefreshPillCounts();
    rdApply();
  }
  function rdSetBucket(b, btn) {
    rdState.bucket = b;
    document.querySelectorAll('[data-bucket]').forEach(function(el) {
      if (el.tagName === 'BUTTON') el.classList.toggle('active', el.getAttribute('data-bucket') === b);
    });
    rdApply();
  }
  function rdToggleBad(btn) {
    rdState.onlyBad = !rdState.onlyBad;
    btn.classList.toggle('active', rdState.onlyBad);
    rdApply();
  }
  function rdApply() {
    var searchEl = document.getElementById('rd-search');
    var q = (searchEl ? searchEl.value : '').toLowerCase().trim();
    var sbsVis = 0, sbsTot = 0, flatVis = 0, flatTot = 0;
    document.querySelectorAll('.sbs-card').forEach(function(el) {
      sbsTot++;
      var okBucket = rdState.bucket === 'all' || el.getAttribute('data-bucket') === rdState.bucket;
      var okBad = !rdState.onlyBad || el.getAttribute('data-bad') === '1';
      var okText = !q || el.textContent.toLowerCase().indexOf(q) !== -1;
      var show = okBucket && okBad && okText;
      el.classList.toggle('hidden', !show);
      if (show) sbsVis++;
    });
    document.querySelectorAll('.rd-flat-row').forEach(function(el) {
      flatTot++;
      var okBucket = rdState.bucket === 'all' || el.getAttribute('data-bucket') === rdState.bucket;
      var okBad = !rdState.onlyBad || el.getAttribute('data-bad') === '1';
      var okText = !q || el.textContent.toLowerCase().indexOf(q) !== -1;
      var show = okBucket && okBad && okText;
      el.classList.toggle('hidden', !show);
      if (show) flatVis++;
    });
    var stat = document.getElementById('rd-visible-stat');
    if (stat) {
      if (rdState.view === 'sbs' && sbsTot > 0) {
        stat.textContent = '当前展示 ' + sbsVis + ' / ' + sbsTot + ' 道题目对比卡片';
      } else {
        stat.textContent = '当前展示 ' + flatVis + ' / ' + flatTot + ' 条运行明细记录';
      }
    }
  }

  /* Floating Tooltip Delegation */
  (function() {
    var tip = document.getElementById('rd-tooltip');
    var tipT = document.getElementById('rd-tip-t');
    var tipB = document.getElementById('rd-tip-b');
    if (!tip) return;
    document.addEventListener('mouseover', function(e) {
      var target = e.target.closest ? e.target.closest('[data-tip-title]') : null;
      if (!target) { tip.classList.add('hidden'); return; }
      tipT.textContent = target.getAttribute('data-tip-title') || '';
      tipB.textContent = target.getAttribute('data-tip-body') || '';
      tip.classList.remove('hidden');
    });
    document.addEventListener('mousemove', function(e) {
      if (tip.classList.contains('hidden')) return;
      var x = e.clientX + 14;
      var y = e.clientY + 14;
      if (x + 290 > window.innerWidth) x = Math.max(8, e.clientX - 295);
      if (y + 90 > window.innerHeight) y = Math.max(8, e.clientY - 85);
      tip.style.left = x + 'px';
      tip.style.top = y + 'px';
    });
    document.addEventListener('mouseout', function(e) {
      var target = e.target.closest ? e.target.closest('[data-tip-title]') : null;
      if (target && (!e.relatedTarget || !target.contains(e.relatedTarget))) {
        tip.classList.add('hidden');
      }
    });
  })();

  rdSyncThemeBtn();
  rdUpdateTco();
  rdRefreshPillCounts();
  rdApply();
</script>
</body>
</html>
"""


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
    if group == "citation":
        entry = report.get(key)
        return entry.get("mean") if isinstance(entry, dict) else None
    if group == "cost":
        if report.get("cost_partial"):
            return None
        return report.get(key) if isinstance(report.get(key), (int, float)) else None
    return None


def _pipe_color_map(pipelines: list[str]) -> dict[str, str]:
    return {name: _COLORS[i % len(_COLORS)] for i, name in enumerate(pipelines)}


def _table_views(
    summary: dict,
    pipelines: list[str],
    buckets: list[str],
    matrix: dict,
    comparisons: dict,
    main_spec: str,
    color_map: dict[str, str],
) -> list[dict]:
    base_specs = [
        ("retrieval:ndcg@10", "nDCG@10"),
        ("retrieval:recall@5", "Page-Recall@5"),
        ("correctness:correctness", "正确率(judge)"),
        ("citation:citation_f1", "出处引用F1"),
        ("cost:mean_cost_rmb", "元/题"),
    ]
    specs = [(s, f"{lbl} ★" if s == main_spec else lbl) for s, lbl in base_specs]
    if not any(s == main_spec for s, _ in specs):
        specs.insert(0, (main_spec, f"{main_spec.split(':', 1)[-1]} ★"))
    views: list[dict] = []
    baseline = pipelines[0] if pipelines else ""

    for spec, label in specs:
        is_cost = spec.startswith("cost:")
        is_main = spec == main_spec
        if spec.startswith(("correctness", "citation")) and not any(
            _lookup(matrix.get((p, b)), spec) is not None for p in pipelines for b in buckets
        ):
            continue

        col_vals: dict[str, list[float]] = {}
        max_cost_table = 0.0
        for bucket in buckets:
            vals = []
            for name in pipelines:
                rep = matrix.get((name, bucket))
                if is_cost and rep and rep.get("cost_partial"):
                    continue
                v = _lookup(rep, spec)
                if isinstance(v, (int, float)):
                    vals.append(float(v))
                    if is_cost and v > max_cost_table:
                        max_cost_table = float(v)
            col_vals[bucket] = vals

        rows = []
        for name in pipelines:
            cells = []
            for bucket in buckets:
                report = matrix.get((name, bucket))
                partial_cost = bool(is_cost and report and report.get("cost_partial"))
                value = _lookup(report, spec)
                val_text = "?" if partial_cost else "—"
                bar_pct: float | None = None
                is_best = False
                if not partial_cost and value is not None:
                    val_text = f"{value:.4f}" if is_cost else _fmt_pct(value)
                    if is_cost:
                        bar_pct = round((value / max_cost_table) * 100, 1) if max_cost_table > 0 else 0.0
                        if col_vals[bucket] and abs(value - min(col_vals[bucket])) < 1e-9 and len(pipelines) > 1:
                            is_best = True
                    else:
                        bar_pct = round(max(0.0, min(1.0, value)) * 100, 1)
                        if col_vals[bucket] and abs(value - max(col_vals[bucket])) < 1e-9 and value > 0 and len(pipelines) > 1:
                            is_best = True

                cls = ""
                delta_text = ""
                delta_cls = "delta-neutral"
                if name != baseline and not partial_cost:
                    if is_main:
                        cmp = comparisons.get((bucket, name, baseline)) or _flip(
                            comparisons.get((bucket, baseline, name))
                        )
                        if cmp is not None:
                            sign = "+" if cmp["diff"] >= 0 else "-"
                            pts = f"{sign}{abs(cmp['diff']) * 100:.0f}"
                            if cmp.get("significant"):
                                if cmp["diff"] > 0:
                                    cls = "up"
                                    delta_cls = "delta-up"
                                    delta_text = f"{pts} ▲"
                                else:
                                    cls = "down"
                                    delta_cls = "delta-down"
                                    delta_text = f"{pts} ▼"
                            else:
                                delta_text = pts
                    elif not is_cost and value is not None:
                        base_val = _lookup(matrix.get((baseline, bucket)), spec)
                        if base_val is not None:
                            diff = value - base_val
                            sign = "+" if diff >= 0 else "-"
                            delta_text = f"({sign}{abs(diff) * 100:.0f})"
                            if diff > 0.005:
                                delta_cls = "delta-up"
                            elif diff < -0.005:
                                delta_cls = "delta-down"

                cells.append(
                    {
                        "val_text": val_text,
                        "delta_text": delta_text,
                        "delta_cls": delta_cls,
                        "cls": cls,
                        "bar_pct": bar_pct,
                        "is_best": is_best,
                    }
                )
            rows.append(
                {
                    "metric": label,
                    "pipeline": name,
                    "color": color_map.get(name, _COLORS[0]),
                    "is_baseline": name == baseline,
                    "cells": cells,
                }
            )

        tag = "预注册主指标" if is_main else ("单问标准成本" if is_cost else "探索性分域指标")
        views.append(
            {
                "label": label,
                "is_main": is_main,
                "is_cost": is_cost,
                "tag": tag,
                "buckets": [
                    {
                        "label": _BUCKET_LABELS.get(b, b),
                        "n": (matrix.get((baseline, b)) or {}).get("n_scored", 0),
                        "small": _small(matrix, pipelines, b),
                    }
                    for b in buckets
                ],
                "rows": rows,
            }
        )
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


def _radar_svg(
    pipelines: list[str], matrix: dict, has_judge: bool, color_map: dict[str, str]
) -> dict:
    width, height = 420, 310
    cx, cy, radius = 210.0, 162.0, 98.0
    use_judge = has_judge and any(
        _lookup(matrix.get((p, OVERALL_BUCKET)), "correctness:correctness") is not None
        for p in pipelines
    )
    dom_spec = "correctness:correctness" if use_judge else "retrieval:ndcg@10"
    dom_label = "Judge 正确率" if use_judge else "检索 nDCG@10"
    has_cite = any(
        _lookup(matrix.get((p, OVERALL_BUCKET)), "citation:citation_f1") is not None
        for p in pipelines
    )
    fifth_spec = "citation:citation_f1" if has_cite else "retrieval:recall@5"
    fifth_metric_label = "出处引用 F1" if has_cite else "总体 Page-Recall@5"

    axis_defs = [
        ("纯文本", "text", dom_spec, dom_label),
        ("多栏表格", "table", dom_spec, dom_label),
        ("盖章扫描件", "scan", dom_spec, dom_label),
        ("数学公式", "formula", dom_spec, dom_label),
        ("出处引用F1", OVERALL_BUCKET, fifth_spec, fifth_metric_label),
    ]

    angles = [-math.pi / 2 + i * (2 * math.pi / 5) for i in range(5)]
    rings = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        pts = [
            f"{cx + math.cos(a) * radius * frac:.1f},{cy + math.sin(a) * radius * frac:.1f}"
            for a in angles
        ]
        rings.append({"points": " ".join(pts)})

    axes = []
    for i, (title, _, _, _) in enumerate(axis_defs):
        a = angles[i]
        ax = cx + math.cos(a) * radius
        ay = cy + math.sin(a) * radius
        lx = cx + math.cos(a) * (radius + 18)
        ly = cy + math.sin(a) * (radius + 16) + 4
        if i == 0:
            anchor = "middle"
            ly -= 2
        elif i in (1, 2):
            anchor = "start"
        else:
            anchor = "end"
        axes.append(
            {
                "label": title,
                "x": f"{ax:.1f}",
                "y": f"{ay:.1f}",
                "lx": f"{lx:.1f}",
                "ly": f"{ly:.1f}",
                "anchor": anchor,
            }
        )

    series = []
    for name in pipelines:
        poly_pts = []
        dots = []
        vals_num = []
        for i, (title, bkt, spec, m_name) in enumerate(axis_defs):
            raw = _lookup(matrix.get((name, bkt)), spec)
            val = max(0.0, min(1.0, float(raw))) if isinstance(raw, (int, float)) else 0.0
            vals_num.append(val)
            r_eff = max(0.03, val) * radius
            px = cx + math.cos(angles[i]) * r_eff
            py = cy + math.sin(angles[i]) * r_eff
            poly_pts.append(f"{px:.1f},{py:.1f}")
            dots.append(
                {
                    "x": f"{px:.1f}",
                    "y": f"{py:.1f}",
                    "axis": title,
                    "metric_name": m_name,
                    "val_str": f"{raw * 100:.1f}%" if isinstance(raw, (int, float)) else "无样本 (0%)",
                }
            )
        avg_v = sum(vals_num) / len(vals_num) if vals_num else 0.0
        series.append(
            {
                "name": name,
                "color": color_map.get(name, _COLORS[0]),
                "poly": " ".join(poly_pts),
                "dots": dots,
                "avg_str": f"{avg_v * 100:.0f}%",
            }
        )

    subtitle = (
        "四域 Judge 正确率 + 出处引用F1"
        if (use_judge and has_cite)
        else (f"四域 {dom_label} + {fifth_metric_label}")
    )
    return {
        "width": width,
        "height": height,
        "cx": f"{cx:.1f}",
        "cy": f"{cy:.1f}",
        "rings": rings,
        "axes": axes,
        "series": series,
        "subtitle": subtitle,
    }


def _recall_svg(
    summary: dict, pipelines: list[str], ks: list[int], color_map: dict[str, str]
) -> dict:
    width, height, left, top = 540, 240, 46, 20
    plot_w, plot_h = width - left - 18, height - top - 36
    bottom_y = top + plot_h
    series = []
    for name in pipelines:
        coords: list[tuple[float, float]] = []
        dots = []
        for i, k in enumerate(ks):
            value = _lookup(
                _bucket_report(summary, name, OVERALL_BUCKET), f"retrieval:recall@{k}"
            )
            if value is None:
                continue
            x = left + (i / max(1, len(ks) - 1)) * plot_w
            y = top + (1 - value) * plot_h
            coords.append((x, y))
            dots.append(
                {
                    "x": f"{x:.1f}",
                    "y": f"{y:.1f}",
                    "k": k,
                    "val_str": f"{value * 100:.1f}%",
                    "tip": f"Recall@{k}={value * 100:.1f}%",
                }
            )
        if coords:
            pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            area_str = (
                f"{coords[0][0]:.1f},{bottom_y:.1f} "
                + pts_str
                + f" {coords[-1][0]:.1f},{bottom_y:.1f}"
            )
            series.append(
                {
                    "name": name,
                    "color": color_map.get(name, _COLORS[0]),
                    "points": pts_str,
                    "area_points": area_str,
                    "dots": dots,
                }
            )
    return {
        "width": width,
        "height": height,
        "series": series,
        "x_labels": [
            {"x": round(left + (i / max(1, len(ks) - 1)) * plot_w, 1), "text": f"@{k}"}
            for i, k in enumerate(ks)
        ],
        "y_labels": [
            {
                "line_y": f"{top + (1 - v) * plot_h:.1f}",
                "y": f"{top + (1 - v) * plot_h + 4:.1f}",
                "text": f"{v * 100:.0f}%",
            }
            for v in (0.0, 0.25, 0.5, 0.75, 1.0)
        ],
    }


def _pareto_svg(
    summary: dict,
    pipelines: list[str],
    matrix: dict,
    has_judge: bool,
    color_map: dict[str, str],
) -> dict:
    width, height, left, top = 540, 240, 48, 22
    plot_w, plot_h = width - left - 22, height - top - 34
    spec = "correctness:correctness" if has_judge else "retrieval:ndcg@10"
    if has_judge and not any(
        _lookup(matrix.get((p, OVERALL_BUCKET)), spec) is not None for p in pipelines
    ):
        spec = "retrieval:ndcg@10"
    y_title = "正确率" if spec.startswith("correctness:") else "nDCG@10"

    raw_pts = []
    for name in pipelines:
        costs = summary.get("costs_by_pipeline", {}).get(name, {})
        c_val = costs.get("mean_rmb") if not costs.get("missing_prices") else None
        s_val = _lookup(matrix.get((name, OVERALL_BUCKET)), spec)
        if c_val is None or s_val is None:
            continue
        per_1k = summary.get("index", {}).get(name, {}).get("cost_per_1k_pages_rmb")
        raw_pts.append((name, float(c_val), float(s_val), per_1k))

    max_cost = max((p[1] for p in raw_pts), default=0.01)
    min_cost = min((p[1] for p in raw_pts), default=0.0)
    span_cost = max(max_cost - min_cost, max_cost * 0.25, 1e-6)

    pareto_names: set[str] = set()
    best_s = -1.0
    for name, c_val, s_val, _ in sorted(raw_pts, key=lambda item: (item[1], -item[2])):
        if s_val > best_s + 1e-9:
            pareto_names.add(name)
            best_s = s_val

    points = []
    for name, c_val, s_val, per_1k in raw_pts:
        norm_x = 0.45 if len(raw_pts) == 1 else (c_val - min_cost) / span_cost
        x = round(left + 26 + norm_x * (plot_w - 56), 1)
        y = round(top + (1.0 - max(0.0, min(1.0, s_val))) * plot_h, 1)
        ly = round(y + 17, 1) if y < top + 22 else round(y - 10, 1)
        if x > width - 95:
            anchor, lx = "end", round(x - 8, 1)
        elif x < left + 55:
            anchor, lx = "start", round(x + 8, 1)
        else:
            anchor, lx = "middle", x
        points.append(
            {
                "name": name,
                "color": color_map.get(name, _COLORS[0]),
                "x": x,
                "y": y,
                "lx": lx,
                "ly": ly,
                "anchor": anchor,
                "c_val": c_val,
                "is_pareto": name in pareto_names,
                "cost_str": f"{c_val:.4f}",
                "score_str": f"{s_val * 100:.1f}%",
                "per_1k_str": f"¥{per_1k:.4f}" if isinstance(per_1k, (int, float)) else "?",
            }
        )

    frontier_pts = sorted(
        [p for p in points if p["is_pareto"]], key=lambda p: (p["c_val"], -p["y"])
    )
    frontier_path = ""
    if len(frontier_pts) >= 2:
        frontier_path = "M " + " L ".join(f"{p['x']} {p['y']}" for p in frontier_pts)

    return {
        "width": width,
        "height": height,
        "y_title": y_title,
        "sweet_x": left + 2,
        "sweet_y": top,
        "sweet_w": round(plot_w * 0.45, 1),
        "sweet_h": round(plot_h * 0.52, 1),
        "frontier_path": frontier_path,
        "points": points,
        "y_ticks": [
            {"y": round(top + (1 - v) * plot_h, 1), "label": f"{v * 100:.0f}%"}
            for v in (0.0, 0.25, 0.5, 0.75, 1.0)
        ],
    }


def _failure_bars(
    pipelines: list[str], matrix: dict, color_map: dict[str, str]
) -> list[dict]:
    bars: list[dict] = []
    for name in pipelines:
        report = matrix.get((name, OVERALL_BUCKET)) or {}
        f = report.get("failure") or {}
        if f.get("answer_acc") is None:
            continue
        acc = max(0.0, float(f.get("answer_acc") or 0.0))
        p_loss = max(0.0, float(f.get("parse_loss") or 0.0))
        r_loss = max(0.0, float(f.get("rank_loss") or 0.0))
        prl = max(0.0, float(f.get("prl") or 0.0))
        total = acc + p_loss + r_loss + prl or 1.0
        parts = [
            ("正确答对", acc, "#1a7f37", "检索命中且 Judge 判定回答正确"),
            ("解析丢失", p_loss, "#cf222e", "标准证据页未进入索引，建议切换结构化或视觉解析"),
            ("排序丢失", r_loss, "#bc4c00", "证据页已在索引中但未进前 5，建议引入混合检索与重排"),
            ("命中仍答错", prl, "#8250df", "前 5 已含证据页仍答错，建议优化生成模型或提示词"),
        ]
        segs = []
        for stage, val, color, desc in parts:
            pct = (val / total) * 100.0
            if pct >= 0.4:
                segs.append(
                    {
                        "stage": stage,
                        "pct": round(pct, 2),
                        "color": color,
                        "label": f"{val * 100:.0f}%",
                        "detail_pct": f"{val * 100:.1f}%",
                        "desc": desc,
                        "title": f"{name} · {stage}: {val * 100:.1f}%",
                    }
                )
        losses = [
            (
                "切换结构化或视觉解析",
                p_loss,
                "rx-bad",
                "首要失分来自解析丢失：建议针对扫描件或复杂表格切换结构化或视觉解析。",
            ),
            (
                "引入混合检索与重排",
                r_loss,
                "rx-warn",
                "首要失分来自排序丢失：建议启用稠密+稀疏混合检索并接入重排模型。",
            ),
            (
                "优化生成模型或提示词",
                prl,
                "rx-purple",
                "首要失分来自命中仍答错 (PRL)：建议升级生成模型或强化数值与表格抽取指令。",
            ),
        ]
        top_advice, top_val, rx_cls, rx_desc = max(losses, key=lambda kv: kv[1])
        if top_val >= 0.05:
            rx_text = f"建议：{top_advice} ({top_val * 100:.0f}%)"
        else:
            rx_text = "建议：维持当前管线配置"
            rx_cls = "rx-ok"
            rx_desc = "各阶段失分均低于 5%，当前管线整体表现稳定。"
        bars.append(
            {
                "pipeline": name,
                "pipe_color": color_map.get(name, _COLORS[0]),
                "segments": segs,
                "rx_text": rx_text,
                "rx_cls": rx_cls,
                "rx_desc": rx_desc,
            }
        )
    return bars


def _bucket_report(summary: dict, pipeline: str, bucket: str) -> dict | None:
    for report in summary.get("buckets", []):
        if report["pipeline"] == pipeline and report["bucket"] == bucket:
            return report
    return None


def _diagnose_stage(
    label: str,
    hit_at_5: float | None,
    gold_set: set[tuple[str, int]],
    indexed_set: set[tuple[str, int]],
    error: str,
) -> tuple[str, str]:
    if error:
        return ("运行报错", "badge-bad")
    if not label:
        if gold_set and not (gold_set <= indexed_set):
            return ("解析丢失", "badge-bad")
        if gold_set and (hit_at_5 or 0.0) == 0.0:
            return ("排序丢失", "badge-warn")
        return ("", "")
    if label == "CORRECT":
        return ("命中答对", "badge-ok") if (hit_at_5 or 0.0) > 0 else ("参数知识命中", "badge-info")
    if gold_set and not (gold_set <= indexed_set):
        return ("解析丢失", "badge-bad")
    if gold_set and (hit_at_5 or 0.0) == 0.0:
        return ("排序丢失", "badge-warn")
    return ("命中仍答错", "badge-purple")


def _drill_and_sbs(
    run_dir: Path,
    queries: dict[str, Any],
    pipelines: list[str],
    color_map: dict[str, str],
) -> tuple[list[dict], list[dict]]:
    from ragdoctor.core.schema import IndexRecord
    from ragdoctor.eval.aggregate import indexed_pages_of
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

    indexed_by_pipe: dict[str, set[tuple[str, int]]] = {}
    idx_path = run_dir / "index.json"
    if idx_path.is_file():
        try:
            raw_idx = json.loads(idx_path.read_text(encoding="utf-8"))
            for pname, val in raw_idx.items():
                indexed_by_pipe[pname] = indexed_pages_of([IndexRecord.model_validate(val)])
        except (OSError, ValueError, TypeError, KeyError):
            indexed_by_pipe = {}

    rows: list[dict] = []
    by_qid: dict[str, dict[str, dict]] = {}
    qid_order: list[str] = []

    for record in load_records(run_dir / "runs.jsonl"):
        verdict = verdicts.get((record.pipeline, record.qid), {})
        scored = scores.get((record.pipeline, record.qid), {})
        query = queries.get(record.qid)
        bucket = str(
            (query.meta.get("type") if query else None)
            or record.meta.get("qa_type")
            or "unknown"
        )
        gold_set = (
            {(normalize_doc_id(ev.doc), ev.page) for ev in query.evidence}
            if query
            else set()
        )
        hit_pages = (
            "、".join(f"{ev['doc']}#{ev['page']}" for ev in _hit_pages(record)) or "—"
        )
        gold_pages = (
            "、".join(f"{ev.doc}#{ev.page}" for ev in query.evidence)
            if query and query.evidence
            else "—"
        )
        ndcg = scored.get("ndcg_at", {}).get("10")
        hit5 = scored.get("hit_at", {}).get("5")
        label = verdict.get("label", "")
        stage_badge, stage_cls = _diagnose_stage(
            label,
            hit5,
            gold_set,
            indexed_by_pipe.get(record.pipeline, set()),
            record.error or "",
        )
        raw_ans = record.answer or "（空）"
        item = {
            "qid": record.qid,
            "bucket": bucket,
            "bucket_label": _BUCKET_LABELS.get(bucket, bucket),
            "pipeline": record.pipeline,
            "pipe_color": color_map.get(record.pipeline, _COLORS[0]),
            "question": record.question,
            "answer": raw_ans,
            "answer_html": _format_answer_html(raw_ans),
            "reference": (query.reference_answer or "") if query else "",
            "label": label,
            "reason": verdict.get("reason", ""),
            "missing": "；".join(verdict.get("missing_points", [])),
            "ndcg": f"{ndcg:.2f}" if isinstance(ndcg, (int, float)) else "—",
            "hit_pages": hit_pages,
            "gold_pages": gold_pages,
            "error": record.error or "",
            "stage_badge": stage_badge,
            "stage_cls": stage_cls,
            "is_bad": bool(
                record.error or label in ("INCORRECT", "PARTIAL", "ABSTAIN", "UNPARSABLE")
            ),
        }
        rows.append(item)
        if record.qid not in by_qid:
            qid_order.append(record.qid)
            by_qid[record.qid] = {}
        by_qid[record.qid][record.pipeline] = item

    rows.sort(key=lambda r: (r["pipeline"], r["qid"]))

    sbs_rows: list[dict] = []
    for qid in qid_order:
        p_map = by_qid[qid]
        any_item = next(iter(p_map.values()))
        cells = [p_map[p] for p in pipelines if p in p_map]
        labels = {c["label"] for c in cells if c["label"]}
        ndcgs = {c["ndcg"] for c in cells}
        has_bad_or_diff = (
            any(c["is_bad"] for c in cells) or len(labels) > 1 or len(ndcgs) > 1
        )
        sbs_rows.append(
            {
                "qid": qid,
                "bucket": any_item["bucket"],
                "bucket_label": any_item["bucket_label"],
                "question": any_item["question"],
                "reference": any_item["reference"],
                "gold_pages": any_item["gold_pages"],
                "cells": cells,
                "has_bad_or_diff": has_bad_or_diff,
            }
        )
    return rows, sbs_rows


def _csv_payload(drill_rows: list[dict]) -> list[list[str]]:
    """构造导出 CSV 明细行（顺序严格对齐前端表头 12 列）。"""
    out: list[list[str]] = []
    for r in drill_rows:
        ans_cell = f"[运行失败] {r['error']}" if r["error"] else r["answer"]
        reason = r["reason"]
        missing = r["missing"]
        if reason and missing:
            judge_note = f"{reason}（缺要点：{missing}）"
        elif reason:
            judge_note = reason
        elif missing:
            judge_note = f"缺要点：{missing}"
        else:
            judge_note = ""
        out.append(
            [
                r["qid"],
                r["bucket_label"],
                r["pipeline"],
                r["question"],
                ans_cell,
                r["reference"],
                r["label"] or "—",
                r["stage_badge"] or "—",
                r["ndcg"],
                r["hit_pages"],
                r["gold_pages"],
                judge_note,
            ]
        )
    return out


def _hit_pages(record: Any) -> list[dict]:
    return [{"doc": ev.doc, "page": ev.page} for ev in record.retrieval.page_hits()[:5]]


def _cost_rows(
    summary: dict, manifest: dict, color_map: dict[str, str]
) -> list[dict]:
    rows = []
    for name in manifest.get("pipelines", []):
        index = summary.get("index", {}).get(name, {})
        costs = summary.get("costs_by_pipeline", {}).get(name, {})
        latency = summary.get("latency", {}).get(name, {}).get("total", {})
        per_query = costs.get("mean_rmb") if not costs.get("missing_prices") else None
        coverage = index.get("text_coverage")
        p50, p95 = latency.get("p50"), latency.get("p95")
        per_1k = index.get("cost_per_1k_pages_rmb")
        rows.append(
            {
                "pipeline": name,
                "color": color_map.get(name, _COLORS[0]),
                "pages": index.get("total_pages", "—"),
                "chunks": index.get("total_chunks", "—"),
                "coverage": f"{coverage * 100:.0f}%" if isinstance(coverage, (int, float)) else "—",
                "index_cost": f"{index.get('cost_rmb', 0):.4f}" if isinstance(per_1k, (int, float)) else "?",
                "per_1k": f"{per_1k:.4f}" if isinstance(per_1k, (int, float)) else "?",
                "per_query": f"{per_query:.4f}" if isinstance(per_query, (int, float)) else "?",
                "p50": f"{p50:.0f}" if isinstance(p50, (int, float)) else "—",
                "p95": f"{p95:.0f}" if isinstance(p95, (int, float)) else "—",
            }
        )
    return rows


def _tco_payload(
    summary: dict,
    pipelines: list[str],
    matrix: dict,
    has_judge: bool,
    color_map: dict[str, str],
) -> list[dict]:
    spec = "correctness:correctness" if has_judge else "retrieval:ndcg@10"
    if has_judge and not any(
        _lookup(matrix.get((p, OVERALL_BUCKET)), spec) is not None for p in pipelines
    ):
        spec = "retrieval:ndcg@10"
    score_metric = "正确率" if spec.startswith("correctness:") else "nDCG@10"

    out = []
    for name in pipelines:
        index = summary.get("index", {}).get(name, {})
        costs = summary.get("costs_by_pipeline", {}).get(name, {})
        latency = summary.get("latency", {}).get(name, {}).get("total", {})
        per_1k = index.get("cost_per_1k_pages_rmb")
        per_query = costs.get("mean_rmb") if not costs.get("missing_prices") else None
        score = _lookup(matrix.get((name, OVERALL_BUCKET)), spec)
        p95 = latency.get("p95")
        out.append(
            {
                "pipeline": name,
                "color": color_map.get(name, _COLORS[0]),
                "per_1k": round(float(per_1k), 6) if isinstance(per_1k, (int, float)) else None,
                "per_query": round(float(per_query), 6) if isinstance(per_query, (int, float)) else None,
                "score": round(float(score) * 100.0, 2) if isinstance(score, (int, float)) else None,
                "score_metric": score_metric,
                "p95": round(float(p95)) if isinstance(p95, (int, float)) else None,
            }
        )
    return out


def _faith_rows(
    summary: dict, pipelines: list[str], color_map: dict[str, str]
) -> list[dict]:
    faith = summary.get("faithfulness") or {}
    out = []
    for name in pipelines:
        entry = faith.get(name)
        if not isinstance(entry, dict) or not entry.get("n"):
            continue
        counts = entry.get("status_counts") or {}
        ms = entry.get("mean_score")
        cov = entry.get("coverage")
        mc = entry.get("mean_claims")
        out.append(
            {
                "pipeline": name,
                "color": color_map.get(name, _COLORS[0]),
                "score": f"{ms * 100:.1f}%" if isinstance(ms, (int, float)) else "n/a",
                "coverage": f"{cov * 100:.0f}%" if isinstance(cov, (int, float)) else "0%",
                "claims": f"{mc:.1f}" if isinstance(mc, (int, float)) else "—",
                "abstained": counts.get("abstained", 0),
                "no_ctx": counts.get("no_judgeable_context", 0),
            }
        )
    return out


def _count_map(items: list[dict], bad_key: str) -> dict[str, int]:
    res = {"all": len(items), "text": 0, "table": 0, "scan": 0, "formula": 0, "bad": 0}
    for it in items:
        b = it.get("bucket", "")
        if b in res:
            res[b] += 1
        if it.get(bad_key):
            res["bad"] += 1
    return res


def render_html(run_dir: str | Path, *, main_metric: str | None = None) -> str:
    """渲染单文件交互式 HTML 报告，返回完整 HTML 文本（调用方负责写盘）。"""
    run_dir = Path(run_dir)
    manifest = load_manifest(run_dir)
    summary = load_summary(run_dir)

    pipelines: list[str] = []
    buckets: list[str] = []
    matrix: dict[tuple[str, str], dict] = {}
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

    color_map = _pipe_color_map(pipelines)

    from ragdoctor.report.terminal import normalize_metric_spec

    raw_main = main_metric or manifest.get("main_metric", "ndcg@10")
    main_spec, cmp_key = normalize_metric_spec(raw_main)

    comparisons = {}
    for c in summary.get("comparisons", []):
        if c.get("metric") == cmp_key:
            comparisons[(c["bucket"], c["pipeline_a"], c["pipeline_b"])] = c

    queries = {}
    qa_path = manifest.get("qa_path")
    if qa_path and Path(qa_path).is_file():
        try:
            queries = {q.qid: q for q in load_qa(qa_path)}
        except (OSError, ValueError, TypeError):
            queries = {}

    has_judge = bool(manifest.get("judge"))
    headline_spec = "correctness:correctness" if has_judge else main_spec
    if has_judge and not any(
        _lookup(matrix.get((p, OVERALL_BUCKET)), headline_spec) is not None for p in pipelines
    ):
        headline_spec = main_spec
    headline_label = "正确率" if headline_spec.startswith("correctness:") else cmp_key

    pipe_cards = []
    best_overall = None
    best_val = -1.0
    for name in pipelines:
        h_val = _lookup(matrix.get((name, OVERALL_BUCKET)), headline_spec)
        m_val = _lookup(matrix.get((name, OVERALL_BUCKET)), main_spec)
        costs = summary.get("costs_by_pipeline", {}).get(name, {})
        pq = costs.get("mean_rmb") if not costs.get("missing_prices") else None
        pipe_cards.append(
            {
                "name": name,
                "color": color_map[name],
                "headline_label": headline_label,
                "headline_val": f"{h_val * 100:.0f}%" if isinstance(h_val, (int, float)) else "—",
                "per_query": f"{pq:.4f}" if isinstance(pq, (int, float)) else "?",
            }
        )
        if isinstance(m_val, (int, float)) and m_val > best_val:
            best_val = float(m_val)
            best_overall = {
                "name": name,
                "metric": cmp_key,
                "score_str": f"{m_val * 100:.0f}%",
            }

    conclusions = []
    for bucket, sentence in summary.get("conclusions", {}).items():
        prefix = f"{bucket}："
        body = sentence.removeprefix(prefix)
        best_in_bkt = None
        best_bkt_score = -1.0
        for p in pipelines:
            sv = _lookup(matrix.get((p, bucket)), main_spec)
            if isinstance(sv, (int, float)) and sv > best_bkt_score:
                best_bkt_score = float(sv)
                best_in_bkt = p

        if "领先" in body:
            badge_text, badge_cls = "显著领先", "badge-ok"
            action = f"将该域路由至 {best_in_bkt}" if best_in_bkt else "采用显著占优管线"
        elif "样本仅" in body or "不足" in body:
            badge_text, badge_cls = "样本较少", "badge-warn"
            action = "扩充该域评测集至 ≥10 题后再做显著性判定"
        else:
            badge_text, badge_cls = "无显著差", "badge-neutral"
            action = "效果相当，优先选用低成本管线"
        conclusions.append(
            {
                "label": _BUCKET_LABELS.get(bucket, bucket),
                "body": body,
                "badge_text": badge_text,
                "badge_cls": badge_cls,
                "action": action,
            }
        )

    drill_rows, sbs_rows = _drill_and_sbs(run_dir, queries, pipelines, color_map)
    f_bars = _failure_bars(pipelines, matrix, color_map)
    tco_data = _tco_payload(summary, pipelines, matrix, has_judge, color_map)
    csv_rows = _csv_payload(drill_rows)

    sbs_cnt = _count_map(sbs_rows, "has_bad_or_diff")
    flat_cnt = _count_map(drill_rows, "is_bad")
    default_cnt = sbs_cnt if (sbs_rows and len(pipelines) > 1) else flat_cnt

    env = Environment(autoescape=True)
    template = env.from_string(_TEMPLATE)
    return template.render(
        run_dir=run_dir.as_posix(),
        manifest=manifest,
        main_metric=cmp_key,
        judge=manifest.get("judge"),
        pipelines=pipelines,
        baseline=pipelines[0] if pipelines else "",
        pipe_cards=pipe_cards,
        best_overall=best_overall,
        warnings=list(
            dict.fromkeys(list(summary.get("warnings", [])) + list(manifest.get("warnings", [])))
        ),
        radar=_radar_svg(pipelines, matrix, has_judge, color_map),
        tables=_table_views(
            summary, pipelines, buckets, matrix, comparisons, main_spec, color_map
        ),
        conclusions=conclusions,
        failure_bars=f_bars,
        svg=_recall_svg(
            summary, pipelines, list(manifest.get("ks", [1, 3, 5, 10])), color_map
        ),
        pareto=_pareto_svg(summary, pipelines, matrix, has_judge, color_map),
        cost_rows=_cost_rows(summary, manifest, color_map),
        tco_json=_safe_json(tco_data),
        faith_rows=_faith_rows(summary, pipelines, color_map),
        drill_rows=drill_rows,
        sbs_rows=sbs_rows,
        nav_counts=default_cnt,
        counts_json=_safe_json({"sbs": sbs_cnt, "flat": flat_cnt}),
        csv_json=_safe_json(csv_rows),
    ).replace("\x00", "")
