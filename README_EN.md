<div align="center">

# 🩺 RAGDoctor

**Domain-Stratified RAG Benchmark & Pipeline Selection System for Complex Chinese PDFs**

[![CI](https://github.com/BenHarden13/ragdoctor/actions/workflows/ci.yml/badge.svg)](https://github.com/BenHarden13/ragdoctor/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Offline Tests](https://img.shields.io/badge/Offline%20Tests-610%20Passed-15803d)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b)](LICENSE)
[![Live Demo Report](https://img.shields.io/badge/Live%20Report-Interactive%20HTML-0f6ea8)](https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html)

**[简体中文](README.md) · English · [System Spec](SPEC.md) · [Deep-Dive Guide](docs/GUIDE.md) · [Open Live Report ↗](https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html)**

</div>

---

## What is RAGDoctor?

Every team building Document RAG faces the same guesswork: *How big should chunks be? Is heavy PDF layout parsing (like MinerU) worth the latency? Do we need hybrid BM25 + dense RRF and reranking? What happens when users upload scanned PDFs without text layers?*

**RAGDoctor is not another RAG framework — it is an end-to-end diagnostic benchmark and pipeline selection toolkit.** Drop in a folder of PDFs, run multiple heterogeneous pipelines (`Text Baseline` vs `Structured Hybrid + Rerank` vs `Page-Image Vision-Language`), and get a standalone, zero-CDN interactive **Health Report** answering:
1. **Which pipeline wins on which document domain** (`Plain Text` / `Multi-Column Table` / `Raster Scan` / `Math Formula`) with paired randomization tests and Holm-Bonferroni correction;
2. **Exact failure attribution**: decomposes `1 - Accuracy ≡ ParseLoss + RankLoss + PostRetrievalLoss`;
3. **Production unit economics**: CNY cost per 1,000 indexed pages and per query under cold-start list prices vs. billed cache prices.

<p align="center">
  <img src="docs/assets/architecture.svg" width="98%" alt="RAGDoctor Architecture"/>
</p>

---

## Instant Zero-Key Experience (30 Seconds)

You can explore RAGDoctor **without any API key, GPU, or cloud balance**:

```bash
git clone https://github.com/BenHarden13/ragdoctor.git
cd ragdoctor
uv sync

# Option A: Guided interactive wizard (zero flags to memorize)
uv run ragdoctor quickstart

# Option B: Run the 40-question 4-domain benchmark across P1/P2/P3 and open the HTML dashboard
uv run ragdoctor demo --open

# Option C: Interactive REPL — index once, ask questions, and hot-swap pipelines via `/switch`
uv run ragdoctor chat --offline
```

Or click **[👉 Live Interactive Demo Report](https://htmlpreview.github.io/?https://github.com/BenHarden13/ragdoctor/blob/main/runs/demo_report.html)** right in your browser.

<p align="center">
  <img src="docs/assets/report-overview.svg" width="98%" alt="RAGDoctor Interactive Dashboard Overview"/>
</p>

<p align="center">
  <img src="docs/assets/report-sbs.svg" width="98%" alt="Side-by-Side Pipeline Badcase Explorer"/>
</p>

---

## Built-in Pipelines & `CDocRAG-mini` Leaderboard

Unified pluggable contract: `Pipeline = Parser → Chunker → (Embedder) + Retriever → (Reranker) → Generator`.

| Pipeline | Parser | Chunker | Retrieval & Rerank | Generator | Sweet Spot |
|---|---|---|---|---|---|
| **P1 `baseline`** | `PyMuPDF` text stream | 512-token sliding window | `bge-m3` dense (`faiss`) | `DeepSeek-V4-Flash` | Plain text policies & manuals at minimal cost |
| **P2 `strong`** | `MinerU` (auto-fallbacks to zero-GPU `pymupdf_struct`) | Markdown heading sections | `bge-m3` + Chinese `jieba/bigram BM25` (RRF) → `bge-reranker-v2-m3` | `DeepSeek-V4-Flash` | Multi-column financial tables, part numbers, clauses |
| **P3 `visual`** | `page_image` (150 DPI PNG) | 1 page = 1 image unit | VLM visual index / `ColQwen2.5` multi-vector `MaxSim` | `Qwen3-VL-32B-Instruct` | Stamped scans without text layers & rasterized equations |

> **Cross-Family Judge Rule (J12)**: Default judge uses Zhipu's `zai-org/GLM-5.3` (`configs/judge.yaml`), strictly cross-vendor from both DeepSeek (P1/P2) and Qwen-VL (P3) to eliminate correlated table-reading errors.

### Benchmark Results on `CDocRAG-mini` (8 Complex PDFs · 38 Pages · 40 QAs, `n=10` per domain)

| Pipeline | Text (`nDCG@10` / Acc) | Table (`nDCG@10` / Acc) | Scan (`nDCG@10` / Acc) | Formula (`nDCG@10` / Acc) | Overall Acc | Parse Loss | Std Cost / Query |
|---|---|---|---|---|---|---|---|
| `baseline` (P1) | 80 / **95%** | 59 / 0% | 0 / 0% | 66 / 60% | 39% | 25% | ¥0.0035 |
| `strong` (P2) | 100 / **95%** | **100 ▲** / **100%** | 0 / 0% | **100 ▲** / 60% | 64% | 25% | **¥0.0021** |
| `visual` (P3) | 100 / **95%** | **100 ▲** / 90% | **100 ▲** / **85%** | **100 ▲** / **100%** | **92%** | **0%** | ¥0.0063 |

---

## Evaluating Your Own PDFs with Cloud APIs

1. Copy `.env.example` to `.env` and add `SILICONFLOW_API_KEY=sk-...` (verify readiness & balance via `uv run ragdoctor doctor --ping`).
2. Run the 4-step benchmark workflow:

```bash
# 1. Synthesize page-grounded QA pairs (quote back-verification + critic + round-trip check)
uv run ragdoctor genqa --docs ./my_pdfs --out my_qa.jsonl

# 2. Run multi-pipeline evaluation (resumable, query-level fault-isolated, content-hash cached)
uv run ragdoctor run --docs ./my_pdfs --qa my_qa.jsonl --pipelines baseline,strong,visual --out runs/exp1

# 3. Render terminal report + standalone interactive HTML dashboard
uv run ragdoctor report runs/exp1 --html runs/exp1/report.html

# 4. Recompute costs offline or audit human-judge Cohen's Kappa agreement
uv run ragdoctor recost runs/exp1 --basis if_paid
uv run ragdoctor agree runs/exp1 --sample 30 --out annotations.jsonl
```

---

## Key Engineering & Methodological Pillars

- **1-Based Page Alignment (`MaxP`)**: Unifies variable-sized text chunks and whole-page vision patches into ordered `(doc, page)` sets, verified bit-for-bit against `pytrec_eval`.
- **Chinese Numerical Judge Rubric**: Explicitly distinguishes percentage (`%`) vs. percentage points (`百分点`), unit scaling (`亿元` vs `万元`), and significant-figure rounding, using `CoT-then-label` JSON field ordering.
- **Content-Addressed DiskCache & Eval Card**: Hashes provider + endpoint + model + prompt version + payload; every run writes `manifest.json` + `prices.snapshot.yaml` and refuses to render unattributed reports.
- **610 Offline Tests**: 100% deterministic `httpx.MockTransport` test seam — zero API keys or network calls needed in CI.

## License

Released under the [MIT License](LICENSE).
