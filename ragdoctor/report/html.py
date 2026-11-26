"""单文件交互式旗舰级 HTML 体检看板（M3/M4 交付面：Executive Radar + 分域矩阵 + 归因与帕累托 + TCO 测算器 + Badcase 诊断台）。

单文件硬约束：
- **零外部网络请求**：不引任何 CDN JS/CSS/字体（``src="http`` 与 ``href="http`` 恒为 0），双击离线即开；
- **数据源唯一**：全部聚合数字直接读 ``summary.json`` / ``manifest.json``，与终端报告严格同源；
- **多维交互诊断**：
  1. Sticky Glass 导航栏 + Light/Dark 双主题无缝切换（``localStorage`` 持久化，全局 ``tabular-nums`` 数字对齐）；
  2. 首屏 Executive Hero + 五维能力雷达图（纯文本 / 多栏表格 / 盖章扫描件 / 数学公式 / 出处引用F1）；
  3. 现代化分域对比矩阵（支持指标速切与全部展开、单元格内嵌微进度条、显著性胶囊徽章 ``+41 ▲``）；
  4. 失败归因三分解（圆角分段条 + 悬浮提示 + 处方药签）、带渐变面积层的 Recall@k 曲线、带甜点区与前沿线的成本-效果帕累托图；
  5. 企业生产落地 TCO 预算测算器（文档千页规模 × 日均问答量双滑块实时推演首月总预算与最优达标管线）；
  6. 高颜值 Badcase 横向诊断台（实时计数胶囊、答案出处页码胶囊高亮、多管线自适应网格对比与逐条下钻）。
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
    "#2563eb",  # Royal Blue
    "#059669",  # Emerald
    "#7c3aed",  # Violet
    "#d97706",  # Amber
    "#db2777",  # Pink / Rose
    "#0891b2",  # Cyan
    "#4f46e5",  # Indigo
    "#ea580c",  # Deep Orange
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


def _hex_rgb(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    if len(h) == 6:
        return f"{int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}"
    return "37, 99, 235"


def _format_answer_html(text: str | None) -> Markup:
    """安全转义答案文本，并将出处引用（如《fin_report_2025.pdf》第 2 页）高亮为页码胶囊。"""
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
    --bg: #f5f7fb;
    --bg-mesh-1: rgba(37, 99, 235, 0.06);
    --bg-mesh-2: rgba(5, 150, 105, 0.05);
    --surface: #ffffff;
    --surface-subtle: #f8fafc;
    --surface-hover: #f1f5f9;
    --surface-glass: rgba(255, 255, 255, 0.84);
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --ink: #0f172a;
    --ink-2: #334155;
    --muted: #64748b;
    --ring: rgba(37, 99, 235, 0.22);
    --accent: #2563eb;
    --accent-soft: rgba(37, 99, 235, 0.10);
    --ok: #059669;
    --ok-bg: rgba(5, 150, 105, 0.11);
    --ok-border: rgba(5, 150, 105, 0.28);
    --warn: #d97706;
    --warn-bg: rgba(217, 119, 6, 0.12);
    --warn-border: rgba(217, 119, 6, 0.30);
    --bad: #dc2626;
    --bad-bg: rgba(220, 38, 38, 0.10);
    --bad-border: rgba(220, 38, 38, 0.28);
    --purple: #7c3aed;
    --purple-bg: rgba(124, 58, 237, 0.11);
    --purple-border: rgba(124, 58, 237, 0.28);
    --chart-grid: #e2e8f0;
    --chart-axis: #94a3b8;
    --chart-sweet: rgba(5, 150, 105, 0.065);
    --chart-sweet-stroke: rgba(5, 150, 105, 0.28);
    --shadow-xs: 0 1px 2px rgba(15, 23, 42, 0.04);
    --shadow-sm: 0 2px 8px -2px rgba(15, 23, 42, 0.06), 0 1px 3px rgba(15, 23, 42, 0.04);
    --shadow-md: 0 12px 28px -6px rgba(15, 23, 42, 0.08), 0 4px 10px -2px rgba(15, 23, 42, 0.04);
    --shadow-lg: 0 20px 42px -10px rgba(15, 23, 42, 0.16);
    --win-card-bg: rgba(5, 150, 105, 0.045);
    --bad-card-bg: rgba(220, 38, 38, 0.04);
    --cite-bg: rgba(37, 99, 235, 0.08);
    --cite-border: rgba(37, 99, 235, 0.24);
    --cite-ink: #1d4ed8;
  }

  [data-theme="dark"] {
    --bg: #090d16;
    --bg-mesh-1: rgba(59, 130, 246, 0.10);
    --bg-mesh-2: rgba(16, 185, 129, 0.07);
    --surface: #111827;
    --surface-subtle: #162032;
    --surface-hover: #1e293b;
    --surface-glass: rgba(15, 22, 36, 0.82);
    --border: #1f2b3e;
    --border-strong: #334155;
    --ink: #f1f5f9;
    --ink-2: #cbd5e1;
    --muted: #94a3b8;
    --ring: rgba(59, 130, 246, 0.36);
    --accent: #3b82f6;
    --accent-soft: rgba(59, 130, 246, 0.16);
    --ok: #34d399;
    --ok-bg: rgba(16, 185, 129, 0.15);
    --ok-border: rgba(52, 211, 153, 0.32);
    --warn: #fbbf24;
    --warn-bg: rgba(245, 158, 11, 0.16);
    --warn-border: rgba(251, 191, 36, 0.32);
    --bad: #f87171;
    --bad-bg: rgba(239, 68, 68, 0.16);
    --bad-border: rgba(248, 113, 113, 0.32);
    --purple: #a78bfa;
    --purple-bg: rgba(139, 92, 246, 0.18);
    --purple-border: rgba(167, 139, 250, 0.32);
    --chart-grid: #1e293b;
    --chart-axis: #64748b;
    --chart-sweet: rgba(16, 185, 129, 0.09);
    --chart-sweet-stroke: rgba(52, 211, 153, 0.32);
    --shadow-xs: 0 1px 2px rgba(0, 0, 0, 0.35);
    --shadow-sm: 0 4px 12px rgba(0, 0, 0, 0.38);
    --shadow-md: 0 14px 32px rgba(0, 0, 0, 0.48);
    --shadow-lg: 0 24px 48px rgba(0, 0, 0, 0.65);
    --win-card-bg: rgba(16, 185, 129, 0.07);
    --bad-card-bg: rgba(239, 68, 68, 0.065);
    --cite-bg: rgba(59, 130, 246, 0.16);
    --cite-border: rgba(96, 165, 250, 0.32);
    --cite-ink: #93c5fd;
  }

  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    font: 14px/1.6 "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    margin: 0;
    background-color: var(--bg);
    background-image:
      radial-gradient(900px 420px at 12% -6%, var(--bg-mesh-1), transparent 70%),
      radial-gradient(820px 380px at 88% -4%, var(--bg-mesh-2), transparent 70%);
    background-attachment: fixed;
    transition: background-color 0.2s ease, color 0.2s ease;
  }
  code, pre, .mono {
    font-family: "JetBrains Mono", "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    font-variant-numeric: tabular-nums;
  }

  /* Sticky Glass Topbar */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 90;
    backdrop-filter: blur(14px) saturate(165%);
    -webkit-backdrop-filter: blur(14px) saturate(165%);
    background: var(--surface-glass);
    border-bottom: 1px solid var(--border);
  }
  .topbar-inner {
    max-width: 1280px;
    margin: 0 auto;
    padding: 10px 24px;
    display: flex;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    font-weight: 750;
    font-size: 15px;
    letter-spacing: -0.02em;
    color: var(--ink);
    text-decoration: none;
  }
  .brand-mark {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: linear-gradient(135deg, #2563eb 0%, #059669 100%);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #fff;
    box-shadow: 0 3px 10px rgba(37, 99, 235, 0.28);
    flex-shrink: 0;
  }
  .meta-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11.5px;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    color: var(--muted);
    max-width: 240px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .topnav {
    display: flex;
    align-items: center;
    gap: 4px;
    margin-left: auto;
    flex-wrap: wrap;
  }
  .topnav a {
    color: var(--ink-2);
    text-decoration: none;
    font-size: 12.5px;
    font-weight: 550;
    padding: 5px 10px;
    border-radius: 7px;
    transition: background 0.14s, color 0.14s;
  }
  .topnav a:hover {
    background: var(--surface-hover);
    color: var(--accent);
  }
  .theme-btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink);
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    box-shadow: var(--shadow-xs);
    transition: border-color 0.15s, background 0.15s, transform 0.1s;
  }
  .theme-btn:hover {
    border-color: var(--accent);
    background: var(--surface-hover);
  }

  main {
    max-width: 1280px;
    margin: 0 auto;
    padding: 24px 24px 88px;
  }

  section.sec-block {
    scroll-margin-top: 68px;
    margin-top: 34px;
  }
  section.sec-block:first-child {
    margin-top: 0;
  }

  .sec-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin: 0 0 14px;
  }
  h2 {
    font-size: 18px;
    font-weight: 720;
    letter-spacing: -0.015em;
    margin: 0;
    display: flex;
    align-items: center;
    gap: 9px;
    color: var(--ink);
  }
  h2::before {
    content: "";
    display: inline-block;
    width: 4px;
    height: 18px;
    border-radius: 999px;
    background: linear-gradient(180deg, #2563eb 0%, #059669 100%);
  }
  .meta { color: var(--muted); font-size: 12.5px; }

  /* Hero Banner & Executive Grid */
  header.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #0b1324 0%, #112548 54%, #1d4ed8 100%);
    color: #f8fafc;
    padding: 26px 30px 24px;
    border-radius: 16px;
    box-shadow: 0 16px 38px -10px rgba(15, 23, 42, 0.32);
    border: 1px solid rgba(255, 255, 255, 0.10);
  }
  header.hero::after {
    content: "";
    position: absolute;
    inset: 0;
    background:
      radial-gradient(500px 220px at 88% 15%, rgba(56, 189, 248, 0.22), transparent 70%),
      radial-gradient(360px 200px at 18% 100%, rgba(16, 185, 129, 0.16), transparent 70%);
    pointer-events: none;
  }
  .hero-top {
    position: relative;
    z-index: 1;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 18px;
    flex-wrap: wrap;
  }
  .hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 650;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #93c5fd;
    background: rgba(37, 99, 235, 0.28);
    border: 1px solid rgba(147, 197, 253, 0.28);
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 8px;
  }
  header.hero h1 {
    font-size: 25px;
    font-weight: 780;
    margin: 0 0 6px;
    letter-spacing: -0.02em;
    color: #ffffff;
  }
  header.hero .hero-meta {
    color: rgba(241, 245, 249, 0.82);
    font-size: 12.5px;
    margin: 0;
    display: flex;
    flex-wrap: wrap;
    gap: 8px 14px;
    align-items: center;
  }
  .hero-pipes {
    position: relative;
    z-index: 1;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 16px;
    padding-top: 14px;
    border-top: 1px solid rgba(255, 255, 255, 0.12);
  }
  .hero-pipe-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.46);
    border: 1px solid rgba(255, 255, 255, 0.14);
    font-size: 12.5px;
    color: #f8fafc;
  }
  .pipe-dot {
    width: 9px;
    height: 9px;
    border-radius: 999px;
    display: inline-block;
    flex-shrink: 0;
  }

  .exec-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(340px, 1fr);
    gap: 18px;
    margin-top: 18px;
    align-items: stretch;
  }
  @media (max-width: 980px) {
    .exec-grid { grid-template-columns: 1fr; }
    .topnav { display: none; }
  }

  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 13px 15px;
    box-shadow: var(--shadow-sm);
  }
  .card .k {
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 550;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .card .v {
    font-size: 20px;
    font-weight: 740;
    margin-top: 4px;
    letter-spacing: -0.02em;
    color: var(--ink);
  }
  .card .sub {
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 2px;
  }

  .domain-section-title {
    font-size: 13px;
    font-weight: 680;
    color: var(--ink-2);
    margin: 16px 0 9px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .domain-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px;
  }
  .domain-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 13px 15px;
    box-shadow: var(--shadow-xs);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 8px;
    transition: border-color 0.15s, box-shadow 0.15s;
  }
  .domain-card:hover {
    border-color: var(--border-strong);
    box-shadow: var(--shadow-sm);
  }
  .domain-card .d-title {
    font-weight: 700;
    font-size: 13.5px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
  }
  .domain-card .d-body {
    font-size: 12.5px;
    color: var(--ink-2);
    line-height: 1.5;
  }
  .domain-rx {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--accent);
    background: var(--accent-soft);
    padding: 3px 8px;
    border-radius: 6px;
    align-self: flex-start;
  }

  /* Radar Card */
  .radar-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: var(--shadow-sm);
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
    font-size: 14.5px;
    font-weight: 700;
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
    padding: 4px 9px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface-subtle);
    font-size: 11.5px;
    font-weight: 600;
    color: var(--ink-2);
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  .radar-leg-item:hover, .radar-leg-item.active {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--ink);
  }
  .radar-poly {
    transition: fill-opacity 0.18s ease, stroke-width 0.18s ease, opacity 0.18s ease;
  }

  /* Badges */
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 650;
    line-height: 1.4;
    border: 1px solid transparent;
    white-space: nowrap;
  }
  .badge-ok { background: var(--ok-bg); color: var(--ok); border-color: var(--ok-border); }
  .badge-warn { background: var(--warn-bg); color: var(--warn); border-color: var(--warn-border); }
  .badge-bad { background: var(--bad-bg); color: var(--bad); border-color: var(--bad-border); }
  .badge-info { background: var(--accent-soft); color: var(--accent); border-color: rgba(37, 99, 235, 0.24); }
  .badge-purple { background: var(--purple-bg); color: var(--purple); border-color: var(--purple-border); }

  .warn {
    background: var(--warn-bg);
    border: 1px solid var(--warn-border);
    padding: 9px 14px;
    border-radius: 10px;
    margin: 12px 0 0;
    font-size: 12.5px;
    color: var(--warn);
    font-weight: 550;
  }

  /* Modernized Matrix Tables */
  .matrix-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
    gap: 14px;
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
    border-radius: 14px;
    overflow: hidden;
    box-shadow: var(--shadow-sm);
  }
  .matrix-card-head {
    padding: 11px 16px;
    background: var(--surface-subtle);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .matrix-card-title {
    font-weight: 700;
    font-size: 13.5px;
    color: var(--ink);
    display: flex;
    align-items: center;
    gap: 7px;
  }
  .table-scroll {
    overflow-x: auto;
  }
  table {
    border-collapse: collapse;
    width: 100%;
    background: var(--surface);
    font-size: 12.8px;
  }
  th, td {
    border-bottom: 1px solid var(--border);
    padding: 9px 11px;
    text-align: right;
  }
  tr:last-child td { border-bottom: none; }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  th {
    background: var(--surface-subtle);
    font-weight: 640;
    font-size: 11.8px;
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
    font-weight: 760;
    color: var(--ink);
  }
  .cell-inner {
    position: relative;
    z-index: 1;
    display: inline-flex;
    align-items: center;
    justify-content: flex-end;
    gap: 5px;
  }
  .cell-bar {
    display: block;
    height: 3px;
    border-radius: 999px;
    background: var(--border);
    margin-top: 4px;
    overflow: hidden;
  }
  .cell-bar > i {
    display: block;
    height: 100%;
    border-radius: 999px;
  }
  .delta-pill {
    display: inline-flex;
    align-items: center;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 680;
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
    border: 1px solid var(--border);
  }
  .base-tag {
    font-size: 10.5px;
    padding: 1px 5px;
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
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: var(--shadow-sm);
    margin-bottom: 16px;
  }
  .fail-row {
    display: grid;
    grid-template-columns: 130px minmax(0, 1fr) 215px;
    gap: 14px;
    align-items: center;
    padding: 9px 0;
    border-bottom: 1px dashed var(--border);
  }
  .fail-row:last-of-type { border-bottom: none; }
  @media (max-width: 780px) {
    .fail-row { grid-template-columns: 1fr; gap: 6px; }
  }
  .fail-pipe {
    display: flex;
    align-items: center;
    gap: 8px;
    font-weight: 680;
    font-size: 13px;
    color: var(--ink);
  }
  .fail-track {
    display: flex;
    width: 100%;
    height: 26px;
    border-radius: 999px;
    overflow: hidden;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    padding: 2px;
    gap: 2px;
  }
  .fail-seg {
    height: 100%;
    border-radius: 999px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    font-size: 11px;
    font-weight: 700;
    cursor: pointer;
    transition: filter 0.14s, transform 0.14s;
    overflow: hidden;
    white-space: nowrap;
  }
  .fail-seg:hover {
    filter: brightness(1.1);
  }
  .rx-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 660;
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
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid var(--border);
    font-size: 12px;
    color: var(--muted);
  }
  .legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .legend-swatch {
    width: 10px;
    height: 10px;
    border-radius: 3px;
    display: inline-block;
  }

  /* Dual SVG Charts */
  .chart-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 16px;
  }
  @media (max-width: 600px) {
    .chart-grid { grid-template-columns: 1fr; }
  }
  .chart-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: var(--shadow-sm);
  }
  .chart-box h3 {
    font-size: 14.5px;
    font-weight: 700;
    margin: 0 0 10px;
    color: var(--ink);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .rd-tip-node {
    cursor: pointer;
    transition: r 0.14s ease, stroke-width 0.14s ease;
  }

  /* Enterprise TCO Calculator */
  .tco-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px 22px;
    box-shadow: var(--shadow-sm);
    margin-bottom: 16px;
  }
  .tco-grid {
    display: grid;
    grid-template-columns: minmax(280px, 0.9fr) minmax(0, 1.4fr);
    gap: 22px;
    align-items: start;
  }
  @media (max-width: 860px) {
    .tco-grid { grid-template-columns: 1fr; }
  }
  .tco-controls {
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 15px 16px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .slider-group label {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 12.5px;
    font-weight: 650;
    color: var(--ink-2);
    margin-bottom: 6px;
  }
  .slider-val {
    font-size: 13.5px;
    font-weight: 750;
    color: var(--accent);
  }
  input[type="range"].rd-slider {
    width: 100%;
    accent-color: var(--accent);
    cursor: pointer;
  }
  .tco-presets {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .preset-btn {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--ink-2);
    font-size: 11.5px;
    padding: 4px 9px;
    border-radius: 7px;
    cursor: pointer;
    transition: border-color 0.14s, color 0.14s;
  }
  .preset-btn:hover {
    border-color: var(--accent);
    color: var(--accent);
  }
  .tco-bars {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .tco-row {
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 11px 14px;
    background: var(--surface);
    transition: border-color 0.16s, box-shadow 0.16s;
  }
  .tco-row.tco-winner {
    border-color: var(--ok-border);
    background: var(--win-card-bg);
    box-shadow: var(--shadow-xs);
  }
  .tco-row-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 7px;
  }
  .tco-bar-track {
    height: 12px;
    border-radius: 999px;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    display: flex;
    overflow: hidden;
  }
  .tco-seg-idx {
    height: 100%;
    background: #64748b;
    transition: width 0.2s ease;
  }
  .tco-seg-q {
    height: 100%;
    transition: width 0.2s ease;
  }
  .tco-row-foot {
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 6px;
    font-size: 11.8px;
    color: var(--muted);
  }

  /* Toolbar & Pills */
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    align-items: center;
    margin: 12px 0 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 10px 14px;
    border-radius: 12px;
    box-shadow: var(--shadow-xs);
  }
  .pill {
    border: 1px solid var(--border);
    background: var(--surface-subtle);
    color: var(--ink-2);
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 12.2px;
    font-weight: 560;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    transition: all 0.14s;
  }
  .pill:hover {
    border-color: var(--accent);
    color: var(--accent);
  }
  .pill.active {
    background: var(--accent);
    border-color: var(--accent);
    color: #ffffff;
    font-weight: 650;
  }
  .pill-cnt {
    font-size: 11px;
    padding: 0 6px;
    border-radius: 999px;
    background: rgba(100, 116, 139, 0.15);
    color: inherit;
  }
  .pill.active .pill-cnt {
    background: rgba(255, 255, 255, 0.24);
    color: #ffffff;
  }
  .search-input {
    border: 1px solid var(--border);
    background: var(--surface-subtle);
    color: var(--ink);
    border-radius: 8px;
    padding: 6px 11px;
    font-size: 12.5px;
    min-width: 220px;
    margin-left: auto;
    outline: none;
    transition: border-color 0.15s, box-shadow 0.15s;
  }
  .search-input:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px var(--ring);
    background: var(--surface);
  }

  /* Side-by-Side Badcase Cards */
  .sbs-list {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .sbs-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 15px 18px;
    box-shadow: var(--shadow-sm);
  }
  .sbs-head {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    margin-bottom: 11px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }
  .qid-chip {
    font-size: 11.5px;
    padding: 2px 7px;
    border-radius: 6px;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    color: var(--ink-2);
  }
  .sbs-q {
    font-weight: 680;
    font-size: 14px;
    color: var(--ink);
  }
  .sbs-ref-bar {
    font-size: 12px;
    color: var(--muted);
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 10px;
    margin-bottom: 11px;
  }
  .sbs-cols {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(255px, 1fr));
    gap: 11px;
  }
  .sbs-col {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 13px;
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
    padding: 1px 6px;
    border-radius: 5px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--ink-2);
    font-weight: 620;
  }
  .sbs-ans {
    margin: 2px 0;
    color: var(--ink);
    white-space: pre-wrap;
    word-break: break-word;
    line-height: 1.62;
  }
  .sbs-judge-note {
    margin-top: auto;
    padding-top: 6px;
    border-top: 1px dashed var(--border);
    font-size: 11.8px;
    color: var(--muted);
  }

  /* Citation Chip Highlight */
  .cite-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 1px 7px;
    margin: 0 2px;
    border-radius: 999px;
    background: var(--cite-bg);
    border: 1px solid var(--cite-border);
    color: var(--cite-ink);
    font-size: 11.5px;
    font-weight: 620;
    vertical-align: baseline;
    white-space: nowrap;
  }
  .cite-pg {
    padding-left: 4px;
    border-left: 1px solid var(--cite-border);
    font-weight: 700;
  }

  .verdict-CORRECT { color: var(--ok); font-weight: 700; font-size: 11.8px; }
  .verdict-PARTIAL { color: var(--warn); font-weight: 700; font-size: 11.8px; }
  .verdict-INCORRECT, .verdict-UNPARSABLE { color: var(--bad); font-weight: 700; font-size: 11.8px; }
  .verdict-ABSTAIN { color: var(--purple); font-weight: 700; font-size: 11.8px; }

  details { margin: 2px 0; }
  summary { cursor: pointer; font-weight: 560; color: var(--ink); }

  /* Floating Custom Tooltip */
  .rd-tooltip {
    position: fixed;
    z-index: 200;
    pointer-events: none;
    max-width: 300px;
    padding: 9px 12px;
    border-radius: 10px;
    background: var(--surface-glass);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border-strong);
    box-shadow: var(--shadow-lg);
    color: var(--ink);
    font-size: 12px;
    line-height: 1.48;
  }
  .rd-tooltip-title {
    font-weight: 720;
    margin-bottom: 3px;
    color: var(--ink);
  }
  .rd-tooltip-body {
    color: var(--ink-2);
  }

  .hidden { display: none !important; }

  footer {
    margin-top: 54px;
    color: var(--muted);
    font-size: 12px;
    border-top: 1px solid var(--border);
    padding-top: 16px;
    line-height: 1.7;
  }
</style>
</head>
<body>

<nav class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="#sec-hero">
      <span class="brand-mark" aria-hidden="true">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
          <path d="M22 12h-4l-3 9L9 3l-3 9H2"/>
        </svg>
      </span>
      <span>RAGDoctor</span>
    </a>
    <span class="meta-chip mono" title="{{ run_dir }}">{{ run_dir }}</span>
    <span class="meta-chip">{% if judge %}judge={{ judge.model }}{% else %}judge=未启用{% endif %}</span>
    <div class="topnav">
      <a href="#sec-hero">核心结论</a>
      <a href="#sec-matrix">雷达与分域矩阵</a>
      <a href="#sec-charts">失败归因与帕累托</a>
      <a href="#sec-tco">TCO 投产测算</a>
      <a href="#sec-badcase">Badcase 诊断台</a>
    </div>
    <button type="button" class="theme-btn" id="rd-theme-btn" onclick="rdToggleTheme()" title="切换深浅色外观">
      <span id="rd-theme-icon">🌙</span>
      <span id="rd-theme-label">深色</span>
    </button>
  </div>
</nav>

<main>
  <section id="sec-hero" class="sec-block">
    <header class="hero">
      <div class="hero-top">
        <div>
          <div class="hero-eyebrow">RAG Diagnostic &amp; Selection Benchmark</div>
          <h1>RAGDoctor 分域体检报告</h1>
          <p class="hero-meta">
            <span>实验目录：<code style="color:#fff">{{ run_dir }}</code></span>
            <span>· {{ manifest.created_at }}</span>
            <span>· ragdoctor {{ manifest.ragdoctor_version }} @ {{ manifest.git_commit }}{% if manifest.git_dirty %}（dirty）{% endif %}</span>
            <span>· {% if judge %}跨家族 Judge：<b>{{ judge.model }}</b> ({{ judge.correctness_prompt_version }}){% else %}跨家族 judge=未启用（仅检索与成本）{% endif %}</span>
          </p>
        </div>
        {% if best_overall %}
        <div class="hero-pipe-pill" style="border-color:rgba(52,211,153,0.45);background:rgba(5,150,105,0.22)">
          <span>🏆 综合领跑：<b>{{ best_overall.name }}</b></span>
          <span style="opacity:0.9">({{ best_overall.metric }} {{ best_overall.score_str }})</span>
        </div>
        {% endif %}
      </div>
      {% if pipe_cards %}
      <div class="hero-pipes">
        {% for p in pipe_cards %}
        <div class="hero-pipe-pill">
          <span class="pipe-dot" style="background:{{ p.color }}"></span>
          <b>{{ p.name }}</b>
          <span style="opacity:0.82">{{ p.headline_label }} {{ p.headline_val }}</span>
          <span style="opacity:0.68">· ¥{{ p.per_query }}/题</span>
        </div>
        {% endfor %}
      </div>
      {% endif %}
    </header>

    {% for warning in warnings %}
    <div class="warn">⚠ {{ warning }}</div>
    {% endfor %}

    <div class="exec-grid">
      <div>
        <div class="kpi-grid">
          <div class="card">
            <div class="k"><span>评测题数</span><span>QA</span></div>
            <div class="v">{{ manifest.qa_count }}</div>
            <div class="sub">分域对偶样本集</div>
          </div>
          <div class="card">
            <div class="k"><span>参评管线</span><span>Pipelines</span></div>
            <div class="v" style="font-size:16px">{{ pipelines|join(' / ') }}</div>
            <div class="sub">共 {{ pipelines|length }} 条候选架构 · 基线 {{ baseline }}</div>
          </div>
          <div class="card">
            <div class="k"><span>跨家族 Judge</span><span>Judge</span></div>
            {% if judge %}
            <div class="v" style="font-size:14.5px">{{ judge.model }}</div>
            <div class="sub">{{ judge.correctness_prompt_version }}</div>
            {% else %}
            <div class="v" style="font-size:14.5px;color:var(--muted)">未启用</div>
            <div class="sub">judge=未启用（仅检索与成本）</div>
            {% endif %}
          </div>
          <div class="card">
            <div class="k"><span>预注册主指标</span><span>Primary</span></div>
            <div class="v" style="font-size:16.5px">{{ main_metric }} ★</div>
            <div class="sub">检索截断 k = {{ manifest.ks|join(', ') }}</div>
          </div>
        </div>

        {% if conclusions %}
        <div class="domain-section-title">
          <span>结论 · 分域选型建议</span>
          <span class="meta">基于配对随机化检验 Holm 校正</span>
        </div>
        <div class="domain-grid">
          {% for c in conclusions %}
          <div class="domain-card">
            <div>
              <div class="d-title">
                <span>{{ c.icon }} {{ c.label }}</span>
                <span class="badge {{ c.badge_cls }}">{{ c.badge_text }}</span>
              </div>
              <div class="d-body" style="margin-top:6px">{{ c.body }}</div>
            </div>
            <div class="domain-rx">💡 {{ c.action }}</div>
          </div>
          {% endfor %}
        </div>
        {% endif %}
      </div>

      <div class="radar-card">
        <div class="radar-head">
          <div>
            <h3>多维能力五边形雷达图</h3>
            <div class="meta">顶点口径：{{ radar.subtitle }}</div>
          </div>
          <span class="badge badge-info">五维覆盖对比</span>
        </div>
        <svg viewBox="0 0 {{ radar.width }} {{ radar.height }}" style="width:100%;max-width:420px;margin:4px auto 0;display:block">
          {% for ring in radar.rings %}
          <polygon points="{{ ring.points }}" fill="none" stroke="var(--chart-grid)" stroke-width="1" {% if not loop.last %}stroke-dasharray="3,3"{% endif %}/>
          {% endfor %}
          {% for axis in radar.axes %}
          <line x1="{{ radar.cx }}" y1="{{ radar.cy }}" x2="{{ axis.x }}" y2="{{ axis.y }}" stroke="var(--chart-grid)" stroke-width="1"/>
          <text x="{{ axis.lx }}" y="{{ axis.ly }}" font-size="11.8" font-weight="650" text-anchor="{{ axis.anchor }}" fill="var(--ink-2)">{{ axis.label }}</text>
          {% endfor %}
          {% for s in radar.series %}
          <g class="radar-poly" data-radar-idx="{{ loop.index0 }}">
            <polygon points="{{ s.poly }}" fill="{{ s.color }}" fill-opacity="0.14" stroke="{{ s.color }}" stroke-width="2.3" stroke-linejoin="round"/>
            {% for pt in s.dots %}
            <circle class="rd-tip-node" cx="{{ pt.x }}" cy="{{ pt.y }}" r="4" fill="var(--surface)" stroke="{{ s.color }}" stroke-width="2.2"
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
      <span class="meta">支持指标速切或平铺对照 · 单元格进度条直观反映分域得分高低</span>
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
          <span class="badge {{ 'badge-info' if table.is_main else 'badge-purple' if table.is_cost else '' }}" {% if not table.is_main and not table.is_cost %}style="background:var(--surface);border-color:var(--border);color:var(--muted)"{% endif %}>{{ table.tag }}</span>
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
                  <span class="cell-bar"><i style="width:{{ cell.bar_pct }}%;background:{{ row.color }};opacity:{{ '0.88' if cell.is_best else '0.45' }}"></i></span>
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
    <p class="meta" style="margin:10px 0 0">▲ = Holm 校正后显著领先 · ▼ = 显著落后 · 无箭头 = 未检出显著差异；主指标（{{ main_metric }} ★）差值为该管线 − 基线（{{ baseline }}）的绝对百分点，次要指标括号内为探索性差值。</p>
  </section>

  <section id="sec-charts" class="sec-block">
    <div class="sec-head">
      <h2>失败归因与检索-成本曲线</h2>
      <span class="meta">悬浮数据点或分段条可查看诊断明细</span>
    </div>

    {% if failure_bars %}
    <div class="failure-card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px">
        <strong style="font-size:14.5px">失败归因三分解（1 − 正确率 = 解析丢失 + 排序丢失 + 命中仍答错）</strong>
        <span class="meta">自动定位管线首要失分环节并开具工程处方</span>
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
          <span class="rx-tag {{ bar.rx_cls }}" data-tip-title="工程处方 · {{ bar.pipeline }}" data-tip-body="{{ bar.rx_desc }}">
            <span>Rx</span>
            <span>{{ bar.rx_text }}</span>
          </span>
        </div>
      </div>
      {% endfor %}
      <div class="legend-strip">
        <span class="legend-item"><i class="legend-swatch" style="background:#059669"></i> 正确率 (Answer Acc)</span>
        <span class="legend-item"><i class="legend-swatch" style="background:#dc2626"></i> 解析丢失 parse_loss（gold 页未进索引 → 换结构化/视觉解析）</span>
        <span class="legend-item"><i class="legend-swatch" style="background:#d97706"></i> 排序丢失 rank_loss（进了索引未进前 5 → 加混合重排）</span>
        <span class="legend-item"><i class="legend-swatch" style="background:#7c3aed"></i> 命中仍答错 PRL（上下文已有依据仍错 → 调生成模型/Prompt）</span>
      </div>
    </div>
    {% endif %}

    <div class="chart-grid">
      <div class="chart-box">
        <h3>
          <span>Recall@k 曲线（总体桶 macro）</span>
          <span class="meta" style="font-weight:500">Top-k 页级召回增益</span>
        </h3>
        <svg viewBox="0 0 {{ svg.width }} {{ svg.height }}" style="width:100%;display:block">
          <defs>
            {% for item in svg.series %}
            <linearGradient id="rd-rc-grad-{{ loop.index0 }}" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="{{ item.color }}" stop-opacity="0.22"/>
              <stop offset="100%" stop-color="{{ item.color }}" stop-opacity="0.0"/>
            </linearGradient>
            {% endfor %}
          </defs>
          {% for label in svg.y_labels %}
          <line x1="46" y1="{{ label.line_y }}" x2="{{ svg.width - 18 }}" y2="{{ label.line_y }}" stroke="var(--chart-grid)" stroke-dasharray="3,3"/>
          <text x="40" y="{{ label.y }}" font-size="11.2" text-anchor="end" fill="var(--muted)">{{ label.text }}</text>
          {% endfor %}
          {% for item in svg.series %}
          <polygon points="{{ item.area_points }}" fill="url(#rd-rc-grad-{{ loop.index0 }})"/>
          <polyline fill="none" stroke="{{ item.color }}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" points="{{ item.points }}"/>
          {% for pt in item.dots %}
          <circle cx="{{ pt.x }}" cy="{{ pt.y }}" r="7" fill="{{ item.color }}" opacity="0.14"/>
          <circle class="rd-tip-node" cx="{{ pt.x }}" cy="{{ pt.y }}" r="4.2" fill="var(--surface)" stroke="{{ item.color }}" stroke-width="2.4"
                  data-tip-title="{{ item.name }} · Recall@{{ pt.k }}"
                  data-tip-body="页级召回率：{{ pt.val_str }}（截断 Top-{{ pt.k }}）">
            <title>{{ item.name }} {{ pt.tip }}</title>
          </circle>
          {% endfor %}
          {% endfor %}
          {% for label in svg.x_labels %}
          <text x="{{ label.x }}" y="{{ svg.height - 10 }}" font-size="11.5" font-weight="600" text-anchor="middle" fill="var(--muted)">{{ label.text }}</text>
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
          <span>成本 vs 效果帕累托分布（单问成本 vs {{ pareto.y_title }}）</span>
          <span class="badge badge-ok">帕累托前沿</span>
        </h3>
        <svg viewBox="0 0 {{ pareto.width }} {{ pareto.height }}" style="width:100%;display:block">
          <rect x="{{ pareto.sweet_x }}" y="{{ pareto.sweet_y }}" width="{{ pareto.sweet_w }}" height="{{ pareto.sweet_h }}" rx="8"
                fill="var(--chart-sweet)" stroke="var(--chart-sweet-stroke)" stroke-dasharray="4,4"/>
          <text x="{{ pareto.sweet_x + 8 }}" y="{{ pareto.sweet_y + 15 }}" font-size="10.8" font-weight="650" fill="var(--ok)">★ 高性价比甜点区</text>
          <line x1="48" y1="{{ pareto.height - 34 }}" x2="{{ pareto.width - 22 }}" y2="{{ pareto.height - 34 }}" stroke="var(--chart-axis)"/>
          <line x1="48" y1="20" x2="48" y2="{{ pareto.height - 34 }}" stroke="var(--chart-axis)"/>
          {% for tick in pareto.y_ticks %}
          <line x1="48" y1="{{ tick.y }}" x2="{{ pareto.width - 22 }}" y2="{{ tick.y }}" stroke="var(--chart-grid)" stroke-dasharray="3,3"/>
          <text x="42" y="{{ tick.y + 4 }}" font-size="11" text-anchor="end" fill="var(--muted)">{{ tick.label }}</text>
          {% endfor %}
          {% if pareto.frontier_path %}
          <path d="{{ pareto.frontier_path }}" fill="none" stroke="var(--ok)" stroke-width="2" stroke-dasharray="6,4" opacity="0.88"/>
          {% endif %}
          {% for pt in pareto.points %}
          <circle cx="{{ pt.x }}" cy="{{ pt.y }}" r="{{ 13 if pt.is_pareto else 9 }}" fill="{{ pt.color }}" opacity="{{ 0.18 if pt.is_pareto else 0.10 }}"/>
          <circle class="rd-tip-node" cx="{{ pt.x }}" cy="{{ pt.y }}" r="{{ 6.2 if pt.is_pareto else 5.2 }}" fill="{{ pt.color }}" stroke="var(--surface)" stroke-width="2"
                  data-tip-title="{{ pt.name }}{% if pt.is_pareto %} ★ 帕累托最优{% endif %}"
                  data-tip-body="单问成本：¥{{ pt.cost_str }}/题 · {{ pareto.y_title }}：{{ pt.score_str }} · 建库：{{ pt.per_1k_str }}/千页">
            <title>{{ pt.name }}：¥{{ pt.cost_str }}/题，{{ pareto.y_title }}={{ pt.score_str }}</title>
          </circle>
          <text x="{{ pt.lx }}" y="{{ pt.ly }}" font-size="11.5" font-weight="680" text-anchor="{{ pt.anchor }}" fill="{{ pt.color }}">{{ pt.name }} (¥{{ pt.cost_str }})</text>
          {% endfor %}
          <text x="{{ pareto.width / 2 }}" y="{{ pareto.height - 8 }}" font-size="11.2" text-anchor="middle" fill="var(--muted)">单问标准成本（元/题，越靠左上角性价比越高）</text>
        </svg>
        <p class="meta" style="margin:8px 0 0">绿色虚线连接帕累托最优解（同成本质量最高 / 同质量成本最低）；标准成本按冷启动 list 价核算。</p>
      </div>
    </div>
  </section>

  <section id="sec-tco" class="sec-block">
    <div class="sec-head">
      <h2>企业生产落地 TCO 预算测算器 &amp; 成本延迟账本</h2>
      <span class="meta">拖动业务规模滑块，实时推演各管线「建库一次性成本 + 月度问答成本 = 首月总预算」</span>
    </div>

    <div class="tco-panel">
      <div class="tco-grid">
        <div class="tco-controls">
          <div class="slider-group">
            <label for="rd-tco-pages">
              <span>📚 文档库规模（千页）</span>
              <span class="slider-val" id="rd-tco-pages-lbl">50 千页 (50,000 页)</span>
            </label>
            <input type="range" class="rd-slider" id="rd-tco-pages" min="1" max="500" step="1" value="50" oninput="rdUpdateTco()">
            <div class="meta" style="display:flex;justify-content:space-between"><span>1 千页</span><span>250 千页</span><span>500 千页</span></div>
          </div>

          <div class="slider-group">
            <label for="rd-tco-qpd">
              <span>💬 日均问答量（次/天）</span>
              <span class="slider-val" id="rd-tco-qpd-lbl">1,000 次/天</span>
            </label>
            <input type="range" class="rd-slider" id="rd-tco-qpd" min="50" max="10000" step="50" value="1000" oninput="rdUpdateTco()">
            <div class="meta" style="display:flex;justify-content:space-between"><span>50 次/天</span><span>5,000 次/天</span><span>10,000 次/天</span></div>
          </div>

          <div>
            <div class="meta" style="margin-bottom:6px;font-weight:600">快速套用企业场景预设：</div>
            <div class="tco-presets">
              <button type="button" class="preset-btn" onclick="rdSetTcoPreset(10, 200)">团队知识库 (10k页 · 200问/天)</button>
              <button type="button" class="preset-btn" onclick="rdSetTcoPreset(50, 1000)">部门级生产 (50k页 · 1k问/天)</button>
              <button type="button" class="preset-btn" onclick="rdSetTcoPreset(200, 5000)">集团级中台 (200k页 · 5k问/天)</button>
            </div>
          </div>
          <div class="meta" id="rd-tco-summary">按每月 30 天核算；质量达标线默认为最高管线效果的 80%。</div>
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
          <div class="legend-strip" style="margin-top:10px">
            <span class="legend-item"><i class="legend-swatch" style="background:#64748b"></i> 建库一次性成本（文档千页 × 元/千页）</span>
            <span class="legend-item"><i class="legend-swatch" style="background:#2563eb"></i> 月度问答成本（日均问答 × 30天 × 元/题）</span>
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
    <div class="matrix-card" style="margin-top:14px">
      <div class="matrix-card-head">
        <span class="matrix-card-title">忠实度与幻觉诊断（Faithfulness · 仅做诊断，不单独排名）</span>
        <span class="badge badge-info">断言级核验</span>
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
      <h2>逐题下钻与按题横向对比（Badcase 诊断台）</h2>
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
      <span style="color:var(--border-strong)">|</span>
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
      <span style="color:var(--border-strong)">|</span>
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
          <span class="meta" style="margin-left:auto">Gold 证据页：<code class="qid-chip">{{ q.gold_pages }}</code></span>
        </div>
        {% if q.reference %}
        <div class="sbs-ref-bar"><b>标准参考答案：</b>{{ q.reference }}</div>
        {% endif %}
        <div class="sbs-cols">
          {% for c in q.cells %}
          <div class="sbs-col {{ 'col-win' if c.label == 'CORRECT' else ('col-bad' if c.label in ('INCORRECT','UNPARSABLE') or c.error else '') }}"
               style="border-top: 3px solid {{ c.pipe_color }}">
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
      <p class="meta" style="margin:0 0 8px">共 {{ drill_rows|length }} 条运行记录。点开题面查看完整答案与 Judge 理由；error 非空行为单题失败隔离记录。</p>
      <div class="matrix-card">
        <div class="table-scroll">
          <table>
            <thead>
              <tr><th>qid</th><th>分域</th><th>管线</th><th>判定</th><th>归因诊断</th><th>nDCG@10</th><th>命中页</th><th>gold 页</th><th>问题 / 答案 / judge</th></tr>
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
                    {% if r.reason %}<p style="margin:3px 0;color:var(--muted)"><b>judge：</b>{{ r.reason }}{% if r.missing %}（缺要点：{{ r.missing }}）{% endif %}</p>{% endif %}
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
    符号 ▲▼ 只认 Holm 校正后的配对随机化检验 p 值；次要指标差值仅供探索性诊断。本报告由确定性模板生成，零外部网络依赖，未经任何 LLM 撰写结论。
  </footer>

  <div id="rd-tooltip" class="rd-tooltip hidden">
    <div class="rd-tooltip-title" id="rd-tip-t"></div>
    <div class="rd-tooltip-body" id="rd-tip-b"></div>
  </div>
</main>

<script>
  var rdTcoData = {{ tco_json|safe }};
  var rdCountsByView = {{ counts_json|safe }};
  var rdState = {
    view: "{{ 'sbs' if sbs_rows and pipelines|length > 1 else 'flat' }}",
    bucket: "all",
    onlyBad: false,
    pinnedRadar: -1
  };

  function rdSyncThemeBtn() {
    var cur = document.documentElement.getAttribute('data-theme') || 'light';
    var icon = document.getElementById('rd-theme-icon');
    var lbl = document.getElementById('rd-theme-label');
    if (icon && lbl) {
      icon.textContent = cur === 'dark' ? '☀️' : '🌙';
      lbl.textContent = cur === 'dark' ? '浅色' : '深色';
    }
  }
  function rdToggleTheme() {
    var cur = document.documentElement.getAttribute('data-theme') || 'light';
    var next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('ragdoctor-theme', next); } catch (e) {}
    rdSyncThemeBtn();
  }

  function rdFocusRadar(idx) {
    var activeIdx = idx >= 0 ? idx : rdState.pinnedRadar;
    document.querySelectorAll('.radar-poly').forEach(function(g) {
      var gIdx = parseInt(g.getAttribute('data-radar-idx'), 10);
      var poly = g.querySelector('polygon');
      if (activeIdx < 0) {
        g.style.opacity = '1';
        if (poly) { poly.setAttribute('fill-opacity', '0.14'); poly.setAttribute('stroke-width', '2.3'); }
      } else if (gIdx === activeIdx) {
        g.style.opacity = '1';
        if (poly) { poly.setAttribute('fill-opacity', '0.30'); poly.setAttribute('stroke-width', '3.2'); }
      } else {
        g.style.opacity = '0.22';
        if (poly) { poly.setAttribute('fill-opacity', '0.06'); poly.setAttribute('stroke-width', '1.6'); }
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
        badges += '<span class="badge badge-ok">★ 最省钱达标管线</span> ';
      } else if (cheapestName === c.d.pipeline && !c.qualified) {
        badges += '<span class="badge badge-warn">低价但效果未达标</span> ';
      }
      if (c.d.score !== null) {
        badges += '<span class="badge badge-info">' + c.d.score_metric + ' ' + c.d.score.toFixed(1) + '%</span>';
      }
      html += '<div class="tco-row' + (isWin ? ' tco-winner' : '') + '">';
      html += '<div class="tco-row-head">';
      html += '<span style="display:inline-flex;align-items:center;gap:7px"><span class="pipe-dot" style="background:' + c.d.color + '"></span><b>' + c.d.pipeline + '</b> ' + badges + '</span>';
      html += '<span style="font-size:15px;font-weight:760;color:var(--ink)">' + (c.hasPrice ? ('首月总预算 ' + rdFmtMoney(c.total)) : '价格待补充 (?)') + '</span>';
      html += '</div>';
      html += '<div class="tco-bar-track">';
      if (c.hasPrice) {
        html += '<div class="tco-seg-idx" style="width:' + idxPct.toFixed(1) + '%" title="建库一次性成本"></div>';
        html += '<div class="tco-seg-q" style="width:' + qPct.toFixed(1) + '%;background:' + c.d.color + '" title="月度问答成本"></div>';
      }
      html += '</div>';
      html += '<div class="tco-row-foot">';
      if (c.hasPrice) {
        html += '<span>建库一次性：<b>' + rdFmtMoney(c.idxCost) + '</b> (¥' + c.d.per_1k.toFixed(4) + '/千页) + 月度问答：<b>' + rdFmtMoney(c.qCost) + '</b> (¥' + c.d.per_query.toFixed(4) + '/题)</span>';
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

  /* Custom Silky Floating Tooltip Delegation */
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
    width, height = 420, 320
    cx, cy, radius = 210.0, 166.0, 102.0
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
    width, height, left, top = 540, 246, 46, 20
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
    width, height, left, top = 540, 246, 48, 22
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

    # 计算帕累托最优集合（成本越低越好，分数越高越好）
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
        ly = round(y + 18, 1) if y < top + 22 else round(y - 11, 1)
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
            ("正确答对", acc, "#059669", "检索命中且 Judge 判定回答正确"),
            ("解析丢失", p_loss, "#dc2626", "Gold 证据页未进入索引，需升级 PDF/OCR/视觉解析"),
            ("排序丢失", r_loss, "#d97706", "证据页在索引中但未进 Top-5，需混合检索与 Rerank"),
            ("命中仍答错", prl, "#7c3aed", "Top-5 已含证据页仍答错，需优化生成模型或 Prompt"),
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
                "换结构化/视觉解析",
                p_loss,
                "rx-bad",
                "首要失分来自解析丢失：建议针对扫描件/复杂表格切换 MinerU 或多模态视觉解析。",
            ),
            (
                "加混合重排",
                r_loss,
                "rx-warn",
                "首要失分来自排序丢失：建议启用稠密+稀疏混合检索并挂载 Cross-Encoder 重排。",
            ),
            (
                "调生成模型",
                prl,
                "rx-purple",
                "首要失分来自命中仍答错 (PRL)：建议升级生成端大模型或强化数值/表格阅读指令。",
            ),
        ]
        top_advice, top_val, rx_cls, rx_desc = max(losses, key=lambda kv: kv[1])
        if top_val >= 0.05:
            rx_text = f"{top_advice} ({top_val * 100:.0f}%)"
        else:
            rx_text = "架构表现稳健"
            rx_cls = "rx-ok"
            rx_desc = "各阶段失分均低于 5%，当前管线整体表现稳健。"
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
        except Exception:
            pass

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


def _domain_icon(bucket: str) -> str:
    return {
        "text": "📄",
        "table": "📊",
        "scan": "🖨️",
        "formula": "∑",
        OVERALL_BUCKET: "🌐",
    }.get(bucket, "📁")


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
        except Exception:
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
        body = sentence[len(prefix) :] if sentence.startswith(prefix) else sentence
        best_in_bkt = None
        best_bkt_score = -1.0
        for p in pipelines:
            sv = _lookup(matrix.get((p, bucket)), main_spec)
            if isinstance(sv, (int, float)) and sv > best_bkt_score:
                best_bkt_score = float(sv)
                best_in_bkt = p

        if "领先" in body:
            badge_text, badge_cls = "显著领先", "badge-ok"
            action = f"推荐该域路由至 {best_in_bkt}" if best_in_bkt else "采纳显著占优管线"
        elif "样本仅" in body or "不足" in body:
            badge_text, badge_cls = "样本较少", "badge-warn"
            action = "建议扩充该域评测集至 ≥10 题"
        else:
            badge_text, badge_cls = "无显著差", "badge-info"
            action = "效果相当，建议优先选低成本管线"
        conclusions.append(
            {
                "icon": _domain_icon(bucket),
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
        tco_json=json.dumps(tco_data, ensure_ascii=False).replace("</", "<\\/"),
        faith_rows=_faith_rows(summary, pipelines, color_map),
        drill_rows=drill_rows,
        sbs_rows=sbs_rows,
        nav_counts=default_cnt,
        counts_json=json.dumps({"sbs": sbs_cnt, "flat": flat_cnt}, ensure_ascii=False),
    ).replace("\x00", "")
