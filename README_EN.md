<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img alt="RAGDoctor — Page-Aligned Cross-Modal Benchmark and Pipeline Selector for Complex Chinese PDFs" src="docs/assets/banner-light.svg" width="100%">
  </picture>

  <p>
    <em>Drop in your raw complex PDFs and questions — automatically benchmark heterogeneous RAG pipelines with paired randomization tests, 3-way failure attribution, and production cost accounting.</em>
  </p>

  <p>
    <a href="https://github.com/BenHarden13/ragdoctor/actions/workflows/ci.yml"><img src="https://github.com/BenHarden13/ragdoctor/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+"></a>
    <a href="tests/"><img src="https://img.shields.io/badge/Offline_Tests-625_Passed-15803d?logo=pytest&logoColor=white" alt="625 Offline Tests Passed"></a>
    <a href="datasets/cdocrag-mini/README.md"><img src="https://img.shields.io/badge/Dataset-CDocRAG--mini_(CC--BY--4.0)-7c3aed" alt="CDocRAG-mini"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-f59e0b" alt="License: MIT"></a>
    <a href="https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html"><img src="https://img.shields.io/badge/Live_Demo-Interactive_Report_↗-0f6ea8" alt="Live Demo Report"></a>
  </p>

  <p>
    <a href="README.md">简体中文</a> ·
    <b>English</b> ·
    <a href="https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html">Live Interactive Report ↗</a> ·
    <a href="docs/GUIDE.md">Design Guide (ZH)</a> ·
    <a href="datasets/cdocrag-mini/README.md">CDocRAG-mini Dataset</a> ·
    <a href="SPEC.md">Specification</a>
  </p>
</div>

---

## 📑 Table of Contents

- [Visual Tour: RAGDoctor in Action](#-visual-tour-ragdoctor-in-action)
- [Why RAGDoctor?](#-why-ragdoctor)
- [30-Second Quickstart (Zero API Key / Zero GPU)](#-30-second-quickstart-zero-api-key--zero-gpu)
- [CDocRAG-mini 4-Domain Benchmark Leaderboard](#-cdocrag-mini-4-domain-benchmark-leaderboard)
- [Architecture & Built-In Pipelines](#-architecture--built-in-pipelines)
- [Evaluate Your Own PDFs](#-evaluate-your-own-pdfs)
- [Core Methodology & Engineering Rigor](#-core-methodology--engineering-rigor)
- [Repository Layout, Citation & License](#-repository-layout-citation--license)

---

## 🎬 Visual Tour: RAGDoctor in Action

### 1. Local Interactive Web Studio & Production REST Microservice (`ragdoctor studio`)

Launch **RAGDoctor Studio** (`uv run ragdoctor studio`) for a zero-CDN local AI Workbench featuring drag-and-drop PDF uploads, a 4-pipeline live side-by-side Arena, real PDF page Lightbox inspection, an enterprise TCO calculator, and a production `POST /api/v1/ask` microservice:

<p align="center">
  <img src="docs/assets/studio-arena.png" width="99%" alt="RAGDoctor Studio Web Workbench and Live Pipeline Arena">
</p>

### 2. One-Command CLI Benchmark & Live Multi-Pipeline REPL

Run `uv run ragdoctor demo` with **zero API keys** to execute real PDF parsing, chunking, hybrid/visual retrieval, and Holm-adjusted permutation tests across 8 complex Chinese PDFs (39 pages, 40 QAs), or hot-swap pipelines interactively via `ragdoctor chat --offline`:

<p align="center">
  <img src="docs/assets/terminal-demo.svg" width="99%" alt="RAGDoctor Animated Terminal Demo">
</p>

### 3. Real Complex PDF Failure Modes Covered Out of the Box

Unlike plain-text QA benchmarks, [`datasets/cdocrag-mini/`](datasets/cdocrag-mini/README.md) directly tests the physical PDF layouts that break production RAG systems (actual rendered pages from the repository shown below):

<p align="center">
  <img src="docs/assets/corpus-challenges.png" width="99%" alt="CDocRAG-mini Real Complex PDF Pages">
</p>

### 4. Zero-CDN Single-File Interactive Diagnostic Report

Every run produces a standalone HTML report (👉 **[Open Live Interactive Demo Report ↗](https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html)**) combining macro statistical significance tables, 3-way failure attribution bars, cost-quality Pareto plots, and a side-by-side per-question Badcase Explorer:

<p align="center">
  <img src="docs/assets/report-dashboard.png" width="99%" alt="RAGDoctor Interactive HTML Report Overview">
</p>

<p align="center">
  <img src="docs/assets/report-tco-pareto.png" width="99%" alt="RAGDoctor Pareto Frontier and Enterprise TCO Calculator">
</p>

<p align="center">
  <img src="docs/assets/report-badcase.png" width="99%" alt="RAGDoctor Side-by-Side Badcase Explorer">
</p>

---

## 💡 Why RAGDoctor?

> [!IMPORTANT]
> Mainstream LLM evaluation libraries (RAGAS, DeepEval, TruLens) start **after** retrieval and generation — PDF parsers, table extractors, chunking strategies, and vision-based page retrievers live completely outside their abstraction. **RAGDoctor starts from raw `docs/*.pdf` files** so you can scientifically compare text, layout-aware, and visual RAG pipelines under one unified yardstick.

| Dimension | RAGAS / DeepEval | AutoRAG | RAGDoctor (Ours) |
| :--- | :--- | :--- | :--- |
| **Evaluation Entrypoint** | Pre-retrieved text strings | Plain-text chunk corpora | **Raw complex PDFs** (multi-column tables, raster scans, formula boxes) |
| **Cross-Modal Alignment** | Cannot compare text chunks vs. page PNGs | Text-only | **1-Based Page `MaxP` Alignment** (`pytrec_eval`-verified `@k` on physical pages) |
| **Failure Attribution** | Aggregate score only | Grid search tuning | **Exact 3-Way Identity**: `1 − Acc ≡ parse_loss + rank_loss + prl` |
| **Chinese Domain Rigor** | English-centric | Default BM25 breaks on CJK | **`jieba + CJK bigram` BM25** + **6 Chinese numerical judge rules** (`%` vs. percentage points) |
| **Cost & Statistical Rigor** | No production cost model or p-value correction | Raw token count | **`list / billed / if_paid` RMB ledger** + **Paired randomization test & Holm correction** |
| **Zero-Key Onboarding** | Requires paid LLM API keys | Heavy setup | **`ragdoctor demo` runs all 3 pipelines offline in 5 seconds** |

---

## 🚀 30-Second Quickstart (Zero API Key / Zero GPU)

> [!TIP]
> You do **not** need any API keys or GPU hardware to try RAGDoctor. The offline demo executes real PDF parsing, chunking, FAISS/BM25/MaxSim indexing, and permutation testing locally on CPU in ~5 seconds.

```bash
git clone https://github.com/BenHarden13/ragdoctor.git
cd ragdoctor
uv sync
```

Pick any of the three interactive entrypoints:

```bash
# 1. Launch the interactive Web Studio & /api/v1/ask microservice
uv run ragdoctor studio

# 2. Run the 40-QA 4-domain benchmark across P1/P2/P3/P4 and open the flagship HTML dashboard
uv run ragdoctor demo --open

# 3. Estimate enterprise production TCO and export the recommended production YAML
uv run ragdoctor tco --pages 50000 --daily-queries 1000 --export-yaml prod_smart.yaml

# 4. Launch the interactive CLI REPL (/switch baseline|strong|visual|smart)
uv run ragdoctor chat --offline
```

---

## 📊 CDocRAG-mini 4-Domain Benchmark Leaderboard

Measured on [`datasets/cdocrag-mini/`](datasets/cdocrag-mini/README.md) (**8 multi-page PDFs · 39 physical pages · 40 human-verified page-grounded QAs**, `n = 10` per domain). Cells show `nDCG@10 / Judge Accuracy`; `▲` denotes statistically significant improvement over `baseline` (`p < 0.05`, paired sign-flip randomization test with within-bucket Holm adjustment):

| Pipeline | Plain Text (`n=10`) | Multi-Col Table (`n=10`) | Stamped Scan (`n=10`) | Math Formula (`n=10`) | Overall Acc (`n=40`) | Citation F1 | Cost / Query (`list`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline` (P1)** | 80 / **95%** | 59 / 0% | 0 / 0% | 66 / 60% | 39% | 18% | ¥0.0034 |
| **`strong` (P2)** | 100 / **95%** | **100 ▲** / **100%** | 0 / 0% | **100 ▲** / 60% | 64% | 75% | **¥0.0019** |
| **`visual` (P3)** | 100 / **95%** | **100 ▲** / **100%** | **100 ▲** / **80%** | **100 ▲** / **100%** | **94%** | **100%** | ¥0.0060 |
| **`smart` (P4 · Recommended)** | 100 / **95%** | **100 ▲** / **100%** | **100 ▲** / **80%** | **100 ▲** / **100%** | **94%** | **100%** | **¥0.0032** |

### Actionable Production Selection Rules

1. **Plain-Text Policies & SOPs**: All three pipelines tie at `95%` accuracy with no statistically significant gap — ship **P1 `baseline`** and avoid unnecessary complexity.
2. **Multi-Column Financial Reports & Ledgers**: P1's stream text extraction scrambles row headers and values (`0%` accuracy). **P2 `strong`** reconstructs `col | val` rows and narrows context via Top-5 reranking, reaching **`100%` accuracy at 44% lower per-query cost** than P1 (strictly Pareto-dominant).
3. **Zero-Text-Layer Stamped Scans**: Text pipelines suffer `100% parse_loss` on pure raster pages — tuning chunk sizes or embeddings cannot recover missing text. Only **P3 `visual`** resolves this (`parse_loss = 0%`).
4. **Rasterized Engineering Formulas**: P2 achieves `100` nDCG@10 via exact symbol matching, while **P3 `visual`** pushes end-to-end answer accuracy to **`100%`** by reading rasterized equation boxes directly.

---

## 🧩 Architecture & Built-In Pipelines

<p align="center">
  <img src="docs/assets/architecture.svg" width="99%" alt="RAGDoctor System Architecture">
</p>

Every pipeline is composed declaratively via YAML (`Pipeline = Parser → Chunker → (Embedder) + Retriever → (Reranker) → Generator`):

| Pipeline | Parser | Chunker | Retriever + Reranker | Generator | Target Workload |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P1 `baseline`** | `pymupdf` stream text | `fixed_window` (`512` tokens) | `bge-m3` dense (`faiss`) | `DeepSeek-V4-Flash` | Fast, low-cost plain-text baseline |
| **P2 `strong`** | `mineru` (auto-fallback to GPU-free `pymupdf_struct`) | `by_heading` (section-anchored continuations) | `bge-m3` + Chinese `jieba / bigram BM25` (`hybrid_rrf`) + `bge-reranker-v2-m3` | `DeepSeek-V4-Flash` | Multi-column tables, SKU codes, legal clauses |
| **P3 `visual`** | `page_image` (`150 dpi` PNG cache) | `by_page` single-page unit | Cloud `vlm_page_embed` or local GPU `ColQwen2.5` (`maxsim`) | `Qwen3-VL-32B-Instruct` | Stamped scans without text layers & formula boxes |
| **P4 `smart` ★** | `smart_hybrid` (per-page text/image router) | `smart_hybrid` (section text + visual scan pages) | `hybrid_multimodal` (on-demand scan VLM captioning) + `hybrid_rrf` + Rerank | `smart_router` (Flash for text/table, VLM when image hit) | **Production enterprise mixed-PDF sweet spot (94% acc at ~50% lower TCO)** |

> [!NOTE]
> **Cross-Family Independent Judge Rule (SPEC J12)**: The default judge (`zai-org/GLM-5.3` in [`ragdoctor/configs/judge.yaml`](ragdoctor/configs/judge.yaml)) is strictly from a **different model vendor and family** than both P1/P2 (`DeepSeek`) and P3 (`Qwen-VL`), preventing correlated table-reading errors. The CLI blocks identical judge/generator models and warns on shared model families.

---

## 🔧 Evaluate Your Own PDFs

### Step 1: Configure `.env` & Run Health Check

Copy `.env.example` to `.env` and add your [SiliconFlow](https://cloud.siliconflow.cn) API key:

```ini
SILICONFLOW_API_KEY=sk-your-api-key
```

Verify dependencies, local tokenizer assets, and live API balance (`doctor --ping` detects invalid keys or `HTTP 402` zero-balance accounts):

```bash
uv run ragdoctor doctor --ping
```

> [!TIP]
> Only have a chat-completion API key without `/embeddings` or `/rerank` endpoints? Pass `--pipeline examples/opencode-hybrid.yaml` to combine local CPU feature-hashed n-gram vectors (`local_ngram`) + Chinese BM25 RRF + Chat Listwise reranking (`llm_rerank`).

### Step 2: End-to-End Evaluation Workflow

```bash
# 1. Synthesize page-grounded QAs from your PDF folder (quote back-mapping + Critic + Round-Trip blind check)
uv run ragdoctor genqa --docs ./my_pdfs --out my_qa.jsonl

# 2. Benchmark multiple pipelines (content-addressed DiskCache + per-query fault isolation + Ctrl-C resume)
uv run ragdoctor run --docs ./my_pdfs --qa my_qa.jsonl --pipelines baseline,strong,visual --out runs/exp1

# 3. Render terminal tables, standalone zero-CDN HTML report, and GFM Markdown summary
uv run ragdoctor report runs/exp1 --html runs/exp1/report.html --md runs/exp1/summary.md

# 4. Re-score with a new Judge without re-running pipelines, compare runs, or audit human κ
uv run ragdoctor rejudge runs/exp1 --judge-config my_judge.yaml
uv run ragdoctor compare runs/exp_v1 runs/exp_v2 --metric correctness
uv run ragdoctor recost runs/exp1 --basis if_paid
uv run ragdoctor agree runs/exp1 --sample 30 --out annotations.jsonl
```

---

## 🔬 Core Methodology & Engineering Rigor

1. **1-Based Physical Page `(doc, page)` Alignment**: Sub-page chunks map to ordered page sets via `MaxP` (`rank(page) = min rank(c)`), and `@k` counts distinct pages rather than chunks — preventing larger chunk sizes from artificially inflating Recall@5. All retrieval metrics are bit-pinned against `pytrec_eval`.
2. **Mutually Exclusive 3-Way Failure Decomposition**: `1 − Correctness ≡ parse_loss + rank_loss + prl` (verified per bucket to `< 1e-9` in tests), turning raw error rates into concrete engineering actions.
3. **De-Anchored Judge, Citation F1 & Negative Rejection**: 4-class rubric (`CORRECT / PARTIAL / INCORRECT / ABSTAIN`) with mandatory `reason → missing_points → label` JSON ordering, zero-cost ALCE-style **Citation Precision / Recall / F1** + phantom page detection, zero-cost unanswerable negative-rejection scoring, and honest `no_judgeable_context` tracking on pure raster scans.
4. **Honest Production Cost Ledger**: `provider:model` pricing keys, cold-start token restoration on local cache hits, and explicit `?` markers (never silent `¥0`) when pricing entries are missing.
5. **625 Deterministic Offline Tests**: Full test suite runs without network access via `httpx.MockTransport` and frozen prompt hash contracts:

```bash
uv run pytest -q
```

---

## 📦 Repository Layout, Citation & License

<details>
<summary><b>📂 Click to expand repository directory tree</b></summary>

```text
ragdoctor/
├── ragdoctor/               # Core package: CLI, pluggable registry, parsers, chunkers, retrievers, eval, genqa, report
├── datasets/cdocrag-mini/   # 8 multi-page Chinese PDFs (39 pages) + 40 4-domain QAs + reproducible generator
├── examples/                # 5 lightweight sample PDFs + single-chat-key hybrid YAML pipeline example
├── docs/                    # Methodology guide (GUIDE.md), M2 design specs, and showcase visual assets
├── tests/                   # 625 offline unit & end-to-end contract tests
└── Dockerfile               # Ready-to-run container image
```

</details>

```bibtex
@software{ragdoctor2026,
  title   = {RAGDoctor: Page-Aligned Cross-Modal Benchmark and Pipeline Selector for Complex Chinese PDFs},
  author  = {RAGDoctor Contributors},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/BenHarden13/ragdoctor}
}
```

Code is released under the [MIT License](LICENSE); the companion [`datasets/cdocrag-mini/`](datasets/cdocrag-mini/README.md) benchmark is released under **CC-BY-4.0**.
