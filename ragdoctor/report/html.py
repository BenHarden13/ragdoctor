"""单文件交互式 HTML 体检报告（M3/M4 交付面，融合 AutoRAG 选型看板 + RAGChecker 失败归因 + Promptfoo 横向对比）。

单文件硬约束：
- **零外部网络请求**：不引任何 CDN JS/CSS/字体（``src="http`` 与 ``href="http`` 恒为 0），双击离线即开；
- **数据源唯一**：全部聚合数字直接读 ``summary.json``，与终端报告严格同源；
- **多维交互诊断**：
  1. 分域选型结论卡片（纯文本 / 表格 / 扫描件 / 公式 谁赢、差多少点）；
  2. RAGChecker 风格「失败归因三分解」堆叠条形图（正确 / 解析丢失 / 排序丢失 / 检索命中仍答错）；
  3. Recall@k 曲线 + 成本-质量帕累托散点图（纯内联矢量 SVG）；
  4. 忠实度与幻觉率对照面板（Faithfulness / Contradiction / Coverage）；
  5. Promptfoo 风格「按题多管线横向对比」与「逐条运行下钻」双视图，支持按文档类型、错题/分歧、失败归因与关键词实时过滤。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment

from ragdoctor.core.schema import load_qa
from ragdoctor.eval.retrieval_metrics import normalize_doc_id
from ragdoctor.eval.runner import OVERALL_BUCKET, load_manifest, load_summary

_TEMPLATE = """\
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAGDoctor 体检报告 · {{ run_dir }}</title>
<style>
  :root {
    --ink:#16202a; --dim:#64748b; --line:#e2e8f0; --bg:#f8fafc; --card:#ffffff;
    --accent:#0f6ea8; --accent-soft:#e0f2fe; --ok:#15803d; --ok-bg:#dcfce7;
    --warn:#b45309; --warn-bg:#fef3c7; --bad:#b91c1c; --bad-bg:#fee2e2;
    --purple:#6d28d9; --purple-bg:#ede9fe;
  }
  * { box-sizing: border-box; }
  body { font: 14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
         color: var(--ink); margin: 0; background: var(--bg); }
  main { max-width: 1180px; margin: 0 auto; padding: 28px 22px 84px; }
  header.hero { background: linear-gradient(135deg, #0f2942 0%, #0f6ea8 100%); color: #fff;
                padding: 24px 28px; border-radius: 12px; box-shadow: 0 6px 20px rgba(15,41,66,0.10); }
  header.hero h1 { font-size: 23px; margin: 0 0 6px; letter-spacing: 0.2px; }
  header.hero .meta { color: rgba(255,255,255,0.82); font-size: 12.5px; margin: 0; }
  h2 { font-size: 17px; margin: 34px 0 12px; border-left: 4px solid var(--accent); padding-left: 10px; }
  .meta { color: var(--dim); font-size: 12.5px; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin: 16px 0; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 16px; }
  .card .k { color: var(--dim); font-size: 12px; }
  .card .v { font-size: 19px; font-weight: 650; margin-top: 2px; }
  .domain-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; margin: 12px 0; }
  .domain-card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }
  .domain-card .d-title { font-weight: 700; font-size: 14px; display: flex; justify-content: space-between; align-items: center; }
  .domain-card .d-body { margin-top: 6px; font-size: 13px; color: #334155; }
  .badge { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }
  .badge-ok { background: var(--ok-bg); color: var(--ok); }
  .badge-warn { background: var(--warn-bg); color: var(--warn); }
  .badge-bad { background: var(--bad-bg); color: var(--bad); }
  .badge-info { background: var(--accent-soft); color: var(--accent); }
  .badge-purple { background: var(--purple-bg); color: var(--purple); }
  table { border-collapse: collapse; width: 100%; background: var(--card); font-size: 13px; border-radius: 8px; overflow: hidden; }
  th, td { border: 1px solid var(--line); padding: 7px 10px; text-align: right; }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  th { background: #f1f5f9; font-weight: 600; color: #1e293b; }
  tr:hover td { background: #f8fafc; }
  .dim, .small-n { color: var(--dim); }
  .up { font-weight: 600; color: var(--ok); }
  .up::after { content: " ▲"; color: var(--ok); }
  .down { font-weight: 600; color: var(--bad); }
  .down::after { content: " ▼"; color: var(--bad); }
  details { margin: 2px 0; }
  summary { cursor: pointer; }
  .verdict-CORRECT { color: var(--ok); font-weight: 600; }
  .verdict-PARTIAL { color: var(--warn); font-weight: 600; }
  .verdict-INCORRECT, .verdict-UNPARSABLE { color: var(--bad); font-weight: 600; }
  .verdict-ABSTAIN { color: var(--purple); font-weight: 600; }
  .warn { background: #fffbeb; border: 1px solid #fde68a; padding: 8px 12px;
          border-radius: 8px; margin: 6px 0; font-size: 12.5px; color: #92400e; }
  .chart-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-top: 12px; }
  .chart-box { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }
  .chart-box h3 { font-size: 14px; margin: 0 0 8px; color: #1e293b; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 12px 0 14px;
             background: var(--card); border: 1px solid var(--line); padding: 10px 14px; border-radius: 10px; }
  .pill { border: 1px solid var(--line); background: #fff; color: #334155; padding: 4px 11px;
          border-radius: 999px; font-size: 12.5px; cursor: pointer; transition: all 0.12s; }
  .pill:hover { border-color: var(--accent); color: var(--accent); }
  .pill.active { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  .search-input { border: 1px solid var(--line); border-radius: 8px; padding: 5px 10px; font-size: 12.5px; min-width: 210px; margin-left: auto; }
  .sbs-list { display: flex; flex-direction: column; gap: 12px; }
  .sbs-card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }
  .sbs-head { display: flex; flex-wrap: wrap; gap: 8px; align-items: baseline; margin-bottom: 8px;
              padding-bottom: 8px; border-bottom: 1px dashed var(--line); }
  .sbs-q { font-weight: 650; font-size: 14px; color: #0f172a; }
  .sbs-cols { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; }
  .sbs-col { border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; background: #fcfdff; font-size: 12.5px; }
  .sbs-col.col-win { border-color: #86efac; background: #f0fdf4; }
  .sbs-col.col-bad { border-color: #fecaca; background: #fef2f2; }
  .sbs-ans { margin: 6px 0; color: #1e293b; white-space: pre-wrap; word-break: break-word; }
  .hidden { display: none !important; }
  footer { margin-top: 50px; color: var(--dim); font-size: 12px; border-top: 1px solid var(--line); padding-top: 14px; }
</style>
</head>
<body>
<main>
  <header class="hero">
    <h1>RAGDoctor 分域体检报告</h1>
    <p class="meta">{{ run_dir }} · {{ manifest.created_at }} · ragdoctor {{ manifest.ragdoctor_version }} @ {{ manifest.git_commit }}{% if manifest.git_dirty %}（dirty）{% endif %}</p>
  </header>

  <div class="cards">
    <div class="card"><div class="k">评测题数</div><div class="v">{{ manifest.qa_count }}</div></div>
    <div class="card"><div class="k">参评管线</div><div class="v" style="font-size:16px">{{ pipelines|join(' / ') }}</div></div>
    {% if judge %}
    <div class="card"><div class="k">跨家族 Judge</div><div class="v" style="font-size:13.5px">{{ judge.model }}<br><span class="dim" style="font-weight:400">{{ judge.correctness_prompt_version }}</span></div></div>
    {% else %}
    <div class="card"><div class="k">Judge</div><div class="v" style="font-size:14px;color:var(--dim)">未启用（仅检索与成本）</div></div>
    {% endif %}
    <div class="card"><div class="k">预注册主指标</div><div class="v" style="font-size:16px">{{ main_metric }} ★</div></div>
    <div class="card"><div class="k">检索截断 k</div><div class="v" style="font-size:16px">{{ manifest.ks|join(', ') }}</div></div>
  </div>

  {% for warning in warnings %}
  <div class="warn">⚠ {{ warning }}</div>
  {% endfor %}

  {% if conclusions %}
  <h2>结论 · 分域选型建议</h2>
  <div class="domain-grid">
    {% for c in conclusions %}
    <div class="domain-card">
      <div class="d-title">
        <span>{{ c.label }}</span>
        <span class="badge {{ c.badge_cls }}">{{ c.badge_text }}</span>
      </div>
      <div class="d-body">{{ c.body }}</div>
    </div>
    {% endfor %}
  </div>
  {% endif %}

  <h2>分域对比矩阵</h2>
  {% for table in tables %}
  <p style="margin:18px 0 6px;font-weight:600">{{ table.label }}</p>
  <table>
    <tr><th>指标</th><th>管线</th>
    {% for b in table.buckets %}<th class="{{ 'small-n' if b.small }}">{{ b.label }} n={{ b.n }}{% if b.small %}（样本少）{% endif %}</th>{% endfor %}
    </tr>
    {% for row in table.rows %}
    <tr>
      <td>{{ row.metric }}</td><td><b>{{ row.pipeline }}</b></td>
      {% for cell in row.cells %}
      <td class="{{ cell.cls }}">{{ cell.text }}</td>
      {% endfor %}
    </tr>
    {% endfor %}
  </table>
  {% endfor %}
  <p class="meta">▲ = Holm 校正后显著领先 · ▼ = 显著落后 · 无箭头 = 未检出显著差异；主指标（{{ main_metric }} ★）差值为该管线 − 基线（{{ baseline }}）的绝对百分点，次要指标括号内为探索性差值。</p>

  {% if failure_bars %}
  <h2>失败归因三分解（1 − 正确率 = 解析丢失 + 排序丢失 + 命中仍答错）</h2>
  <div class="chart-box">
    <svg viewBox="0 0 760 {{ failure_svg_height }}" style="width:100%;max-width:860px;display:block">
      {% for bar in failure_bars %}
      <text x="8" y="{{ bar.y + 16 }}" font-size="13" font-weight="600" fill="#1e293b">{{ bar.pipeline }}</text>
      {% for seg in bar.segments %}
      <rect x="{{ seg.x }}" y="{{ bar.y }}" width="{{ seg.w }}" height="22" fill="{{ seg.color }}" rx="2">
        <title>{{ seg.title }}</title>
      </rect>
      {% if seg.w >= 38 %}
      <text x="{{ seg.x + seg.w / 2 }}" y="{{ bar.y + 15 }}" font-size="11.5" text-anchor="middle" fill="#fff" font-weight="600">{{ seg.label }}</text>
      {% endif %}
      {% endfor %}
      <text x="615" y="{{ bar.y + 15 }}" font-size="12" fill="#475569">{{ bar.advice }}</text>
      {% endfor %}
    </svg>
    <p class="meta" style="margin:10px 0 0">
      <span style="color:#15803d">■</span> 正确率　
      <span style="color:#dc2626">■</span> 解析丢失 parse_loss（gold 页未进索引 → 换 MinerU/视觉管线）　
      <span style="color:#d97706">■</span> 排序丢失 rank_loss（进了索引未进前 5 → 加混合检索/Rerank）　
      <span style="color:#7c3aed">■</span> 命中仍答错 PRL（上下文已有依据仍错 → 调生成模型/Prompt）
    </p>
  </div>
  {% endif %}

  <div class="chart-grid">
    <div class="chart-box">
      <h3>Recall@k 曲线（总体桶 macro）</h3>
      <svg viewBox="0 0 {{ svg.width }} {{ svg.height }}" style="width:100%;background:#fff">
        {% for label in svg.y_labels %}
        <line x1="44" y1="{{ label.line_y }}" x2="{{ svg.width - 16 }}" y2="{{ label.line_y }}" stroke="#eef2f7" stroke-dasharray="3,3"/>
        <text x="38" y="{{ label.y }}" font-size="11.5" text-anchor="end" fill="#64748b">{{ label.text }}</text>
        {% endfor %}
        {% for item in svg.series %}
        <polyline fill="none" stroke="{{ item.color }}" stroke-width="2.4" points="{{ item.points }}"/>
        {% for pt in item.dots %}
        <circle cx="{{ pt.x }}" cy="{{ pt.y }}" r="3.5" fill="{{ item.color }}"><title>{{ item.name }} {{ pt.tip }}</title></circle>
        {% endfor %}
        {% endfor %}
        {% for label in svg.x_labels %}
        <text x="{{ label.x }}" y="{{ svg.height - 10 }}" font-size="11.5" text-anchor="middle" fill="#64748b">{{ label.text }}</text>
        {% endfor %}
      </svg>
      <p class="meta" style="margin:6px 0 0">{% for item in svg.series %}<span style="color:{{ item.color }}">■</span> {{ item.name }}　{% endfor %}</p>
    </div>

    <div class="chart-box">
      <h3>成本 vs 效果帕累托分布（单问成本 vs {{ pareto.y_title }}）</h3>
      <svg viewBox="0 0 {{ pareto.width }} {{ pareto.height }}" style="width:100%;background:#fff">
        <line x1="48" y1="{{ pareto.height - 32 }}" x2="{{ pareto.width - 20 }}" y2="{{ pareto.height - 32 }}" stroke="#cbd5e1"/>
        <line x1="48" y1="18" x2="48" y2="{{ pareto.height - 32 }}" stroke="#cbd5e1"/>
        {% for tick in pareto.y_ticks %}
        <line x1="48" y1="{{ tick.y }}" x2="{{ pareto.width - 20 }}" y2="{{ tick.y }}" stroke="#f1f5f9" stroke-dasharray="3,3"/>
        <text x="42" y="{{ tick.y + 4 }}" font-size="11" text-anchor="end" fill="#64748b">{{ tick.label }}</text>
        {% endfor %}
        {% for pt in pareto.points %}
        <circle cx="{{ pt.x }}" cy="{{ pt.y }}" r="6.5" fill="{{ pt.color }}" opacity="0.9">
          <title>{{ pt.name }}：¥{{ pt.cost_str }}/题，{{ pareto.y_title }}={{ pt.score_str }}</title>
        </circle>
        <text x="{{ pt.x }}" y="{{ pt.y - 10 }}" font-size="12" font-weight="600" text-anchor="middle" fill="{{ pt.color }}">{{ pt.name }}</text>
        {% endfor %}
        <text x="{{ pareto.width / 2 }}" y="{{ pareto.height - 8 }}" font-size="11.5" text-anchor="middle" fill="#64748b">单问标准成本（元/题，越左越省钱）</text>
      </svg>
      <p class="meta" style="margin:6px 0 0">越靠左上角性价比越高（低成本 + 高质量）；标准成本按冷启动 list 价核算。</p>
    </div>
  </div>

  <h2>索引 · 成本 · 延迟（生产选型账本）</h2>
  <table>
    <tr><th>管线</th><th>物理页数</th><th>检索单元数</th><th>索引页覆盖率</th><th>索引总成本(¥)</th><th>元/千页</th><th>元/题</th><th>P50 延迟(ms)</th><th>P95 延迟(ms)</th></tr>
    {% for row in cost_rows %}
    <tr>
      <td><b>{{ row.pipeline }}</b></td>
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

  {% if faith_rows %}
  <h2>忠实度与幻觉诊断（Faithfulness · 仅做诊断，不单独排名）</h2>
  <table>
    <tr><th>管线</th><th>忠实度 (Macro)</th><th>可判覆盖率 Coverage</th><th>平均断言数/题</th><th>拒答数</th><th>无文本代理跳过（扫描页）</th></tr>
    {% for f in faith_rows %}
    <tr>
      <td><b>{{ f.pipeline }}</b></td>
      <td>{{ f.score }}</td>
      <td>{{ f.coverage }}</td>
      <td>{{ f.claims }}</td>
      <td>{{ f.abstained }}</td>
      <td>{{ f.no_ctx }}</td>
    </tr>
    {% endfor %}
  </table>
  {% endif %}

  <h2>逐题下钻与横向对比（Badcase 诊断台）</h2>
  <div class="toolbar">
    {% if sbs_rows and pipelines|length > 1 %}
    <button type="button" class="pill active" data-view="sbs" onclick="rdSetView('sbs', this)">按题横向对比 ({{ sbs_rows|length }} 题)</button>
    <button type="button" class="pill" data-view="flat" onclick="rdSetView('flat', this)">逐条运行明细 ({{ drill_rows|length }} 条)</button>
    <span style="color:var(--line)">|</span>
    {% endif %}
    <button type="button" class="pill active" data-bucket="all" onclick="rdSetBucket('all', this)">全部领域</button>
    <button type="button" class="pill" data-bucket="text" onclick="rdSetBucket('text', this)">纯文本</button>
    <button type="button" class="pill" data-bucket="table" onclick="rdSetBucket('table', this)">表格</button>
    <button type="button" class="pill" data-bucket="scan" onclick="rdSetBucket('scan', this)">扫描件</button>
    <button type="button" class="pill" data-bucket="formula" onclick="rdSetBucket('formula', this)">公式</button>
    <span style="color:var(--line)">|</span>
    <button type="button" class="pill" data-filter="bad" onclick="rdToggleBad(this)">仅看错题/管线分歧</button>
    <input type="search" class="search-input" id="rd-search" placeholder="搜索 qid / 题面 / 答案 / 归因…" oninput="rdApply()">
  </div>

  {% if sbs_rows and pipelines|length > 1 %}
  <div id="rd-view-sbs" class="sbs-list">
    {% for q in sbs_rows %}
    <div class="sbs-card" data-bucket="{{ q.bucket }}" data-bad="{{ '1' if q.has_bad_or_diff else '0' }}">
      <div class="sbs-head">
        <span class="badge badge-info">{{ q.bucket_label }}</span>
        <code>{{ q.qid }}</code>
        <span class="sbs-q">{{ q.question }}</span>
        <span class="meta" style="margin-left:auto">Gold 页：<b>{{ q.gold_pages }}</b>{% if q.reference %} · 标准答案：{{ q.reference }}{% endif %}</span>
      </div>
      <div class="sbs-cols">
        {% for c in q.cells %}
        <div class="sbs-col {{ 'col-win' if c.label == 'CORRECT' else ('col-bad' if c.label in ('INCORRECT','UNPARSABLE') or c.error else '') }}">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <b>{{ c.pipeline }}</b>
            <span>
              {% if c.stage_badge %}<span class="badge {{ c.stage_cls }}">{{ c.stage_badge }}</span>{% endif %}
              <span class="verdict-{{ c.label }}">{{ c.label or '—' }}</span>
            </span>
          </div>
          <div class="meta" style="margin-top:3px">nDCG@10={{ c.ndcg }} · 命中 Top5：{{ c.hit_pages }}</div>
          {% if c.error %}
          <div style="color:var(--bad);margin-top:5px">失败：{{ c.error }}</div>
          {% else %}
          <div class="sbs-ans">{{ c.answer }}</div>
          {% if c.reason %}<div class="meta">Judge：{{ c.reason }}{% if c.missing %}（缺：{{ c.missing }}）{% endif %}</div>{% endif %}
          {% endif %}
        </div>
        {% endfor %}
      </div>
    </div>
    {% endfor %}
  </div>
  {% endif %}

  <div id="rd-view-flat" class="{{ 'hidden' if sbs_rows and pipelines|length > 1 else '' }}">
    <p class="meta">共 {{ drill_rows|length }} 条运行记录。点开题面查看完整答案与 Judge 理由；error 非空行为单题失败隔离记录。</p>
    <table>
      <tr><th>qid</th><th>分域</th><th>管线</th><th>判定</th><th>归因诊断</th><th>nDCG@10</th><th>命中页</th><th>gold 页</th><th>问题 / 答案 / judge</th></tr>
      {% for r in drill_rows %}
      <tr class="rd-flat-row" data-bucket="{{ r.bucket }}" data-bad="{{ '1' if r.is_bad else '0' }}">
        <td><code>{{ r.qid }}</code></td>
        <td>{{ r.bucket_label }}</td>
        <td><b>{{ r.pipeline }}</b></td>
        <td class="verdict-{{ r.label }}">{{ r.label or "—" }}</td>
        <td>{% if r.stage_badge %}<span class="badge {{ r.stage_cls }}">{{ r.stage_badge }}</span>{% else %}—{% endif %}</td>
        <td>{{ r.ndcg }}</td>
        <td>{{ r.hit_pages }}</td>
        <td>{{ r.gold_pages }}</td>
        <td style="max-width:440px;text-align:left">
          {% if r.error %}<span style="color:var(--bad)">失败：{{ r.error }}</span>{% endif %}
          <details {% if not r.label or r.label in ('INCORRECT','UNPARSABLE') %}open{% endif %}>
            <summary style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{{ r.question }}</summary>
            <p style="margin:6px 0 2px"><b>答案：</b>{{ r.answer }}</p>
            {% if r.reference %}<p style="margin:2px 0"><b>参考：</b>{{ r.reference }}</p>{% endif %}
            {% if r.reason %}<p style="margin:2px 0;color:#475569"><b>judge：</b>{{ r.reason }}{% if r.missing %}（缺要点：{{ r.missing }}）{% endif %}</p>{% endif %}
          </details>
        </td>
      </tr>
      {% endfor %}
    </table>
  </div>

  <footer>
    口径版本 {{ manifest.spec_versions.metric }} / {{ manifest.spec_versions.cost }} · 生成器 prompt {{ manifest.generator_prompt_version }}
    · qa_sha256 {{ manifest.qa_sha256[:12] }} · 并发 {{ manifest.concurrency.questions }}
    · seeds {{ manifest.seeds }}<br>
    符号 ▲▼ 只认 Holm 校正后的配对随机化检验 p 值；次要指标差值仅供探索性诊断。本报告由确定性模板生成，未经任何 LLM 撰写结论。
  </footer>
</main>
<script>
  var rdState = { view: "{{ 'sbs' if sbs_rows and pipelines|length > 1 else 'flat' }}", bucket: "all", onlyBad: false };
  function rdSetView(v, btn) {
    rdState.view = v;
    document.querySelectorAll('[data-view]').forEach(function(el){ el.classList.toggle('active', el.getAttribute('data-view') === v); });
    var sbs = document.getElementById('rd-view-sbs');
    var flat = document.getElementById('rd-view-flat');
    if (sbs) sbs.classList.toggle('hidden', v !== 'sbs');
    if (flat) flat.classList.toggle('hidden', v !== 'flat');
  }
  function rdSetBucket(b, btn) {
    rdState.bucket = b;
    document.querySelectorAll('[data-bucket]').forEach(function(el){ if (el.tagName === 'BUTTON') el.classList.toggle('active', el.getAttribute('data-bucket') === b); });
    rdApply();
  }
  function rdToggleBad(btn) {
    rdState.onlyBad = !rdState.onlyBad;
    btn.classList.toggle('active', rdState.onlyBad);
    rdApply();
  }
  function rdApply() {
    var q = (document.getElementById('rd-search').value || '').toLowerCase().trim();
    document.querySelectorAll('.sbs-card, .rd-flat-row').forEach(function(el) {
      var okBucket = rdState.bucket === 'all' || el.getAttribute('data-bucket') === rdState.bucket;
      var okBad = !rdState.onlyBad || el.getAttribute('data-bad') === '1';
      var okText = !q || el.textContent.toLowerCase().indexOf(q) !== -1;
      el.classList.toggle('hidden', !(okBucket && okBad && okText));
    });
  }
</script>
</body>
</html>
"""

_COLORS = ("#0f6ea8", "#d97706", "#15803d", "#7c3aed", "#dc2626", "#475569")
_BUCKET_LABELS = {
    "text": "纯文本",
    "table": "表格",
    "scan": "扫描件",
    "formula": "公式",
    "unknown": "未知",
    OVERALL_BUCKET: "总体",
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
    if group == "citation":
        entry = report.get(key)
        return entry.get("mean") if isinstance(entry, dict) else None
    if group == "cost":
        if report.get("cost_partial"):
            return None
        return report.get(key) if isinstance(report.get(key), (int, float)) else None
    return None


def _table_views(
    summary: dict,
    pipelines: list[str],
    buckets: list[str],
    matrix: dict,
    comparisons: dict,
    main_spec: str,
) -> list[dict]:
    base_specs = [
        ("retrieval:ndcg@10", "nDCG@10"),
        ("retrieval:recall@5", "Page-Recall@5"),
        ("correctness:correctness", "正确率(judge)"),
        ("citation:citation_f1", "出处引用F1"),
        ("cost:mean_cost_rmb", "元/题"),
    ]
    specs = [
        (s, f"{lbl} ★" if s == main_spec else lbl) for s, lbl in base_specs
    ]
    if not any(s == main_spec for s, _ in specs):
        specs.insert(0, (main_spec, f"{main_spec.split(':', 1)[-1]} ★"))
    views: list[dict] = []
    baseline = pipelines[0] if pipelines else ""
    for spec, label in specs:
        is_cost = spec.startswith("cost:")
        if spec.startswith(("correctness", "citation")) and not any(
            _lookup(matrix.get((p, b)), spec) is not None for p in pipelines for b in buckets
        ):
            continue
        rows = []
        for name in pipelines:
            cells = []
            for bucket in buckets:
                report = matrix.get((name, bucket))
                partial_cost = bool(is_cost and report and report.get("cost_partial"))
                value = _lookup(report, spec)
                cell = {"text": "?" if partial_cost else "—", "cls": ""}
                if not partial_cost and value is not None:
                    cell["text"] = f"{value:.4f}" if is_cost else _fmt_pct(value)
                if name != baseline and not partial_cost:
                    if spec == main_spec:
                        cmp = comparisons.get((bucket, name, baseline)) or _flip(
                            comparisons.get((bucket, baseline, name))
                        )
                        if cmp is not None:
                            if cmp.get("significant"):
                                cell["cls"] = "up" if cmp["diff"] > 0 else "down"
                            sign = "+" if cmp["diff"] >= 0 else "-"
                            cell["text"] += f" {sign}{abs(cmp['diff']) * 100:.0f}"
                    elif not is_cost and value is not None:
                        base_val = _lookup(matrix.get((baseline, bucket)), spec)
                        if base_val is not None:
                            diff = value - base_val
                            sign = "+" if diff >= 0 else "-"
                            cell["text"] += f" ({sign}{abs(diff) * 100:.0f})"
                cells.append(cell)
            rows.append({"metric": label, "pipeline": name, "cells": cells})
        views.append(
            {
                "label": label,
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


def _recall_svg(summary: dict, pipelines: list[str], ks: list[int]) -> dict:
    width, height, left, top = 520, 230, 44, 18
    plot_w, plot_h = width - left - 18, height - top - 34
    series = []
    for idx, name in enumerate(pipelines):
        points = []
        dots = []
        for i, k in enumerate(ks):
            value = _lookup(
                _bucket_report(summary, name, OVERALL_BUCKET), f"retrieval:recall@{k}"
            )
            if value is None:
                continue
            x = left + (i / max(1, len(ks) - 1)) * plot_w
            y = top + (1 - value) * plot_h
            points.append(f"{x:.1f},{y:.1f}")
            dots.append({"x": f"{x:.1f}", "y": f"{y:.1f}", "tip": f"Recall@{k}={value*100:.1f}%"})
        if points:
            series.append(
                {
                    "name": name,
                    "color": _COLORS[idx % len(_COLORS)],
                    "points": " ".join(points),
                    "dots": dots,
                }
            )
    return {
        "width": width,
        "height": height,
        "series": series,
        "x_labels": [
            {"x": left + (i / max(1, len(ks) - 1)) * plot_w, "text": f"@{k}"}
            for i, k in enumerate(ks)
        ],
        "y_labels": [
            {
                "line_y": f"{top + (1 - v) * plot_h:.1f}",
                "y": f"{top + (1 - v) * plot_h + 4:.1f}",
                "text": f"{v * 100:.0f}%",
            }
            for v in (0.0, 0.5, 1.0)
        ],
    }


def _pareto_svg(summary: dict, pipelines: list[str], matrix: dict, has_judge: bool) -> dict:
    width, height, left, top = 520, 230, 48, 22
    plot_w, plot_h = width - left - 24, height - top - 34
    spec = "correctness:correctness" if has_judge else "retrieval:ndcg@10"
    y_title = "正确率" if has_judge else "nDCG@10"
    raw_pts = []
    for idx, name in enumerate(pipelines):
        costs = summary.get("costs_by_pipeline", {}).get(name, {})
        c_val = costs.get("mean_rmb") if not costs.get("missing_prices") else None
        s_val = _lookup(matrix.get((name, OVERALL_BUCKET)), spec)
        if c_val is None or s_val is None:
            continue
        raw_pts.append((idx, name, float(c_val), float(s_val)))
    max_cost = max((p[2] for p in raw_pts), default=0.01)
    min_cost = min((p[2] for p in raw_pts), default=0.0)
    span_cost = max(max_cost - min_cost, max_cost * 0.25, 1e-6)
    points = []
    for idx, name, c_val, s_val in raw_pts:
        norm_x = 0.5 if len(raw_pts) == 1 else (c_val - min_cost) / span_cost
        x = left + 24 + norm_x * (plot_w - 48)
        y = top + (1.0 - max(0.0, min(1.0, s_val))) * plot_h
        points.append(
            {
                "name": name,
                "color": _COLORS[idx % len(_COLORS)],
                "x": round(x, 1),
                "y": round(y, 1),
                "cost_str": f"{c_val:.4f}",
                "score_str": f"{s_val * 100:.1f}%",
            }
        )
    return {
        "width": width,
        "height": height,
        "y_title": y_title,
        "points": points,
        "y_ticks": [
            {"y": round(top + (1 - v) * plot_h, 1), "label": f"{v * 100:.0f}%"}
            for v in (0.0, 0.5, 1.0)
        ],
    }


def _failure_bars(pipelines: list[str], matrix: dict) -> list[dict]:
    bars: list[dict] = []
    bar_x, bar_w = 110.0, 490.0
    for idx, name in enumerate(pipelines):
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
            ("正确", acc, "#15803d"),
            ("解析丢失", p_loss, "#dc2626"),
            ("排序丢失", r_loss, "#d97706"),
            ("命中答错", prl, "#7c3aed"),
        ]
        cursor = bar_x
        segs = []
        for title, val, color in parts:
            w = (val / total) * bar_w
            if w >= 1.0:
                segs.append(
                    {
                        "x": round(cursor, 1),
                        "w": round(w, 1),
                        "color": color,
                        "label": f"{val * 100:.0f}%",
                        "title": f"{name} · {title}: {val * 100:.1f}%",
                    }
                )
                cursor += w
        losses = [("换解析/视觉", p_loss), ("调检索/Rerank", r_loss), ("改生成/Prompt", prl)]
        top_advice, top_val = max(losses, key=lambda kv: kv[1])
        bars.append(
            {
                "pipeline": name,
                "y": 12 + idx * 36,
                "segments": segs,
                "advice": f"主因：{top_advice} ({top_val*100:.0f}%)" if top_val >= 0.05 else "表现稳健",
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
            return ("排序未进Top5", "badge-warn")
        return ("", "")
    if label == "CORRECT":
        return ("命中答对", "badge-ok") if (hit_at_5 or 0.0) > 0 else ("参数知识命中", "badge-info")
    if gold_set and not (gold_set <= indexed_set):
        return ("解析丢失", "badge-bad")
    if gold_set and (hit_at_5 or 0.0) == 0.0:
        return ("排序丢失", "badge-warn")
    return ("命中仍答错", "badge-purple")


def _drill_and_sbs(
    run_dir: Path, queries: dict[str, Any], pipelines: list[str]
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
        item = {
            "qid": record.qid,
            "bucket": bucket,
            "bucket_label": _BUCKET_LABELS.get(bucket, bucket),
            "pipeline": record.pipeline,
            "question": record.question,
            "answer": record.answer or "（空）",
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
            "is_bad": bool(record.error or label in ("INCORRECT", "PARTIAL", "ABSTAIN", "UNPARSABLE")),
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
        has_bad_or_diff = any(c["is_bad"] for c in cells) or len(labels) > 1 or len(ndcgs) > 1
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


def _cost_rows(summary: dict, manifest: dict) -> list[dict]:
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


def _faith_rows(summary: dict, pipelines: list[str]) -> list[dict]:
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
                "score": f"{ms * 100:.1f}%" if isinstance(ms, (int, float)) else "n/a",
                "coverage": f"{cov * 100:.0f}%" if isinstance(cov, (int, float)) else "0%",
                "claims": f"{mc:.1f}" if isinstance(mc, (int, float)) else "—",
                "abstained": counts.get("abstained", 0),
                "no_ctx": counts.get("no_judgeable_context", 0),
            }
        )
    return out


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

    conclusions = []
    for bucket, sentence in summary.get("conclusions", {}).items():
        prefix = f"{bucket}："
        body = sentence[len(prefix) :] if sentence.startswith(prefix) else sentence
        if "领先" in body:
            badge_text, badge_cls = "显著差异", "badge-ok"
        elif "样本仅" in body or "不足" in body:
            badge_text, badge_cls = "样本较少", "badge-warn"
        else:
            badge_text, badge_cls = "无显著差", "badge-info"
        conclusions.append(
            {
                "label": _BUCKET_LABELS.get(bucket, bucket),
                "body": body,
                "badge_text": badge_text,
                "badge_cls": badge_cls,
            }
        )

    drill_rows, sbs_rows = _drill_and_sbs(run_dir, queries, pipelines)
    f_bars = _failure_bars(pipelines, matrix)

    env = Environment(autoescape=True)
    template = env.from_string(_TEMPLATE)
    return template.render(
        run_dir=run_dir.as_posix(),
        manifest=manifest,
        main_metric=cmp_key,
        judge=manifest.get("judge"),
        pipelines=pipelines,
        baseline=pipelines[0] if pipelines else "",
        warnings=list(
            dict.fromkeys(list(summary.get("warnings", [])) + list(manifest.get("warnings", [])))
        ),
        tables=_table_views(summary, pipelines, buckets, matrix, comparisons, main_spec),
        conclusions=conclusions,
        failure_bars=f_bars,
        failure_svg_height=max(56, 16 + len(f_bars) * 36),
        svg=_recall_svg(summary, pipelines, list(manifest.get("ks", [1, 3, 5, 10]))),
        pareto=_pareto_svg(summary, pipelines, matrix, bool(manifest.get("judge"))),
        cost_rows=_cost_rows(summary, manifest),
        faith_rows=_faith_rows(summary, pipelines),
        drill_rows=drill_rows,
        sbs_rows=sbs_rows,
    ).replace("\x00", "")
