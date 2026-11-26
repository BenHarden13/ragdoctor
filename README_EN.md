<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img alt="RAGDoctor — Benchmark, Diagnostic & Selection Workbench for Complex Chinese PDFs" src="docs/assets/banner-light.svg" width="100%">
  </picture>

  <p>
    Practical RAG evaluation, side-by-side testing, and pipeline selection workbench for complex Chinese PDFs (multi-column tables, stamped scans, and engineering formulas).
  </p>

  <p>
    <a href="https://github.com/BenHarden13/ragdoctor/actions/workflows/ci.yml"><img src="https://github.com/BenHarden13/ragdoctor/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+"></a>
    <a href="tests/"><img src="https://img.shields.io/badge/Tests-Passed-1a7f37?logo=pytest&logoColor=white" alt="Tests Passed"></a>
    <a href="datasets/cdocrag-mini/README.md"><img src="https://img.shields.io/badge/Dataset-CDocRAG--mini_(CC--BY--4.0)-0969da" alt="CDocRAG-mini"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-57606a" alt="License: MIT"></a>
    <a href="https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html"><img src="https://img.shields.io/badge/Live_Preview-Sample_Report_↗-24292f" alt="Sample Report"></a>
  </p>

  <p>
    <a href="README.md">简体中文</a> ·
    <b>English</b> ·
    <a href="https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html">Sample Report Preview ↗</a> ·
    <a href="docs/GUIDE.md">Design Guide (ZH)</a> ·
    <a href="datasets/cdocrag-mini/README.md">CDocRAG-mini Dataset</a> ·
    <a href="SPEC.md">Specification</a>
  </p>
</div>

---

## Table of Contents

- [Quickstart: 3-Step Daily Workflow](#quickstart-3-step-daily-workflow)
- [Interface & Report Previews](#interface--report-previews)
- [Why RAGDoctor](#why-ragdoctor)
- [Built-In Pipelines & Benchmark Results](#built-in-pipelines--benchmark-results)
- [CLI Workflow & Automation](#cli-workflow--automation)
- [Repository Structure & License](#repository-structure--license)

---

## Quickstart: 3-Step Daily Workflow

Requirements: Python `3.11+` and [`uv`](https://docs.astral.sh/uv/) (or use the included [`Dockerfile`](Dockerfile)).

```bash
git clone https://github.com/BenHarden13/ragdoctor.git
cd ragdoctor
uv sync
```

### Step 1: Start the Local Web Workbench

- **Windows**: Double-click [`start_studio.bat`](start_studio.bat) in the repository root.
- **macOS / Linux / Terminal**: Run `./start_studio.sh` or:

```bash
uv run ragdoctor studio
```

### Step 2: Load Documents & Configure API Keys in Browser

1. **Configure API Keys (Optional)**: Open **Settings & Environment** in the sidebar to save and test `SILICONFLOW_API_KEY` / `DEEPSEEK_API_KEY` directly in the browser without editing `.env` files manually. Without keys, the built-in **Offline Engine** still runs real PDF parsing, indexing, and comparison locally.
2. **Add Your PDFs**: Drag and drop multiple PDF files (with per-file delete) or mount any existing local directory path (e.g., `D:\Contracts\2025`) directly without copying files.

### Step 3: Compare Side-by-Side, Run Batch Evaluations, or Call the REST API

- **Side-by-Side Testing**: Compare `baseline`, `strong`, `visual`, and `smart` on the same question, inspect rendered source PDF pages in a zoomable modal, and copy Markdown summaries for team discussions.
- **Custom Batch Evaluation**: Paste custom test questions (one per line, or `question | reference | doc.pdf#page`) in **Batch Evaluation** to generate archived reports and **export Excel-compatible UTF-8 CSV details**.
- **REST API Integration**: Send `POST http://127.0.0.1:7860/api/v1/ask` from your backend service to query any selected pipeline with page-level citations.

---

## Interface & Report Previews

### 1. Local Web Workbench (`ragdoctor studio`)

<p align="center">
  <img src="docs/assets/studio-arena.png" width="99%" alt="RAGDoctor Studio Workbench">
</p>

### 2. Standalone Diagnostic Report (CSV Export, Print-Ready & Light/Dark Themes)

Open offline in any browser ([Preview sample report online ↗](https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html)):

<p align="center">
  <img src="docs/assets/report-dashboard.png" width="99%" alt="Diagnostic Report Overview">
</p>

<p align="center">
  <img src="docs/assets/report-tco-pareto.png" width="99%" alt="Failure Attribution, Pareto Frontier and TCO Estimator">
</p>

<p align="center">
  <img src="docs/assets/report-badcase.png" width="99%" alt="Side-by-Side Question Diagnostics">
</p>

---

## Why RAGDoctor

> [!IMPORTANT]
> Most LLM evaluation libraries (RAGAS, DeepEval) evaluate pre-retrieved text snippets and cannot test PDF parsers, table extractors, chunkers, or vision-based page retrievers. RAGDoctor evaluates end-to-end from raw `docs/*.pdf` files using unified 1-based physical page `(doc, page)` alignment.

| Dimension | RAGAS / DeepEval | AutoRAG | RAGDoctor |
| :--- | :--- | :--- | :--- |
| **Entrypoint** | Pre-retrieved text chunks | Plain-text corpora | **Raw PDF directories** (multi-column tables, scans, formulas) |
| **Cross-Modal Alignment** | Text-only | Text-only | **1-Based Page `MaxP` Alignment** (`pytrec_eval` verified) |
| **Failure Attribution** | Aggregate score | Grid search | **Exact 3-Way Split**: `1 − Acc = parse_loss + rank_loss + prl` |
| **Cost & Statistics** | No RMB ledger or p-value adjustment | Raw token counts | **`list / billed / if_paid` RMB ledger** + **Paired permutation & Holm correction** |
| **Usability** | Python scripting + paid keys required | CLI-heavy setup | **Local Web Workbench, folder mounting, UI key config & CSV export** |

---

## Built-In Pipelines & Benchmark Results

Measured on [`datasets/cdocrag-mini/`](datasets/cdocrag-mini/README.md) (**8 multi-page PDFs · 39 pages · 40 QAs**, `n = 10` per domain). Cells show `nDCG@10 / Judge Accuracy`; `▲` indicates Holm-adjusted significance (`p < 0.05`) vs. `baseline`:

| Pipeline | Plain Text (`n=10`) | Multi-Col Table (`n=10`) | Stamped Scan (`n=10`) | Math Formula (`n=10`) | Overall Acc (`n=40`) | Citation F1 | Cost / Query (`list`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline` (P1)** | 80 / **95%** | 59 / 0% | 0 / 0% | 66 / 60% | 39% | 18% | ¥0.0034 |
| **`strong` (P2)** | 100 / **95%** | **100 ▲** / **100%** | 0 / 0% | **100 ▲** / 60% | 64% | 75% | **¥0.0019** |
| **`visual` (P3)** | 100 / **95%** | **100 ▲** / **100%** | **100 ▲** / **80%** | **100 ▲** / **100%** | **94%** | **100%** | ¥0.0060 |
| **`smart` (P4)** | 100 / **95%** | **100 ▲** / **100%** | **100 ▲** / **80%** | **100 ▲** / **100%** | **94%** | **100%** | **¥0.0032** |

---

## CLI Workflow & Automation

```bash
# Run offline 4-pipeline benchmark and open standalone report
uv run ragdoctor demo --open

# Synthesize QA set, run pipelines on custom PDFs, and export HTML + Markdown reports
uv run ragdoctor genqa --docs ./my_pdfs --out my_qa.jsonl
uv run ragdoctor run --docs ./my_pdfs --qa my_qa.jsonl --pipelines baseline,strong,visual,smart --out runs/exp1
uv run ragdoctor report runs/exp1 --html runs/exp1/report.html --md runs/exp1/summary.md

# Estimate annual TCO and export recommended production pipeline YAML
uv run ragdoctor tco runs/exp1 --pages 50000 --daily-queries 1000 --export-yaml prod_pipeline.yaml

# Run full offline test suite
uv run pytest -q
```

---

## Repository Structure & License

- `start_studio.bat` / `start_studio.sh` — One-click launchers for Windows, macOS, and Linux.
- `ragdoctor/studio.py` — Local Web Workbench and `POST /api/v1/ask` service.
- `ragdoctor/` — Pluggable parsers, chunkers, embedders, retrievers, rerankers, generators, evaluation engine, and HTML/Markdown/Terminal reporters.
- `datasets/cdocrag-mini/` — 8 complex Chinese PDFs (39 pages) and 40 domain-labeled QAs.

Code is released under the [MIT License](LICENSE); [`datasets/cdocrag-mini/`](datasets/cdocrag-mini/README.md) is released under **CC-BY-4.0**.
