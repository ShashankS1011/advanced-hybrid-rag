# Advanced Production Hybrid RAG Engine

[![CI](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/ci.yml)
[![CodeQL Analysis](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/codeql.yml/badge.svg)](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/codeql.yml)
[![Lint & Quality](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/lint.yml/badge.svg)](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/lint.yml)
[![Docker Build](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/docker.yml/badge.svg)](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/docker.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Good First Issues](https://img.shields.io/github/issues/ShashankS1011/advanced-hybrid-rag/good%20first%20issue?label=good%20first%20issues&color=7057ff)](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22)

An open-source, production-grade retrieval-augmented generation (RAG) engine built for explainable, page-cited question answering over complex documents (`.pdf`, `.txt`, `.md`, `.csv`, `.tsv`, `.docx`, `.xlsx`).

It combines **table-aware PyMuPDF ingestion**, **SHA-256 isolated hybrid retrieval (BM25 + ChromaDB)**, **query-adaptive dynamic weighting**, **FlashRank cross-encoder reranking**, **multi-layered security guardrails**, and **Groq Llama 3 streaming** via both a **Streamlit Web UI** and a **FastAPI REST / SSE API**.

---

## Self-Hosted & One-Click Cloud Deploy

Run the engine locally via Streamlit, FastAPI, or Docker Compose, or deploy your own private copy on Streamlit Community Cloud using your own `GROQ_API_KEY`:

[![Deploy to Streamlit Cloud](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=ShashankS1011/advanced-hybrid-rag&branch=main&mainModule=app.py)

It preloads `data/financial_report.pdf` (`Acme Corporation Q4 2025`) or lets you upload custom PDFs, Markdown/text notes, and CSV/TSV datasets directly in the sidebar. For Streamlit Cloud deployments, set `GROQ_API_KEY` in **App Settings > Secrets**.

---

## Architecture

```mermaid
flowchart TD
    User([User Question + History]) --> Security[API & Prompt Security Guardrails]
    Security --> Cache{Semantic Query Cache}
    Cache --> |Hit| Response[Cited Response + Telemetry]
    Cache --> |Miss| Condenser[Conversational Query Condenser]
    Condenser --> Decompose[Compound Query Decomposition]
    Decompose --> Retrieval[Adaptive Hybrid Retrieval Engine]

    subgraph Ingestion [Multi-Format Ingestion & Indexing]
        Docs[PDF / TXT / MD / CSV / TSV] --> Parser[PyMuPDF + Table Formatter]
        Parser --> Splitter[Recursive Token-Aware Splitter]
        Splitter --> Chunks[Chunks + SHA-256 Metadata]
        Chunks --> BM25Index[Score-Filtered BM25 Index]
        Chunks --> ChromaDB[Isolated ChromaDB Collection]
    end

    Retrieval --> |Sparse Search| BM25Index
    Retrieval --> |Dense Search| ChromaDB
    BM25Index --> Ensemble[Adaptive Ensemble]
    ChromaDB --> Ensemble
    Ensemble --> Reranker[FlashRank Cross-Encoder]
    Reranker --> Prompt[Grounded Citation Prompt]
    Prompt --> LLM[Groq Llama 3 Streaming LLM]
    LLM --> Response
```

---

## Core Capabilities

- **Multi-Document Workspaces & Table Extraction:** Upload or combine multiple files (`.pdf` with `PyMuPDF` Markdown table reconstruction and optional OCR fallback, `.txt`, `.md`, `.csv`, `.tsv`, `.docx`, `.xlsx`) inside SHA-256 isolated ChromaDB collections with atomic table-preserving chunking and adjacent neighbor context.
- **Compound-Token Hybrid Search + FlashRank Fusion:** Preserves technical identifiers (`15.4.9`, `BART-large`, `42.7%`) in BM25, adjusts Dense vs. Sparse weights per query (`0.3/0.7` vs. `0.7/0.3`), blends hybrid RRF rank priors with `FlashRank` cross-encoder scores, and filters low-confidence chunks via `SCORE_THRESHOLD`.
- **Flexible LLM Providers & LRU/TTL Cache:** Supports `Groq` (`llama-3.1-8b-instant`) plus offline `Ollama` and any OpenAI-compatible `/v1/chat/completions` server (`LLM_PROVIDER`), paired with a thread-safe `OrderedDict` LRU/TTL semantic cache.
- **Dual Interfaces, Streaming Citations & Audit Export:** Streamlit UI (`app.py`) with live telemetry chips, evidence cards, and Markdown/JSON audit export, plus a FastAPI service (`src/api.py`) supporting `/upload`, `/query`, `/stream` (including a final `sources` SSE frame), `/documents/{doc_id}`, `/metrics`, and disk-backed workspace recovery.
- **API & Prompt Security Guardrails:** Enforces prompt-injection regex filters, streaming 50 MB upload size guards, CWE-22 path whitelisting, constant-time opt-in `API_AUTH_TOKEN` verification, per-IP sliding-window RPM rate limits, configurable CORS, and zero stack-trace/secret exposure.
- **Automated Evaluation:** Reproducible 20-query public multi-corpus benchmark (`--suite public`) and custom PDF comparison (`--compare`) in `src/evaluate.py`.

---

## Quick Start

### Prerequisites
- Python 3.11+
- A free [Groq API Key](https://console.groq.com/keys)

### Local Installation

```bash
git clone https://github.com/ShashankS1011/advanced-hybrid-rag.git
cd advanced-hybrid-rag

python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows PowerShell:
.\venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env` (see [`.env.example`](.env.example) for all retrieval, chunking, and security tuning variables).

### Launch Options

**1. Streamlit Web UI**
```bash
streamlit run app.py
```
Open `http://localhost:8501`.

**2. FastAPI REST & SSE Server**
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```
Open `http://localhost:8000/docs` for interactive Swagger documentation, or read the full Python & JavaScript client examples in [`docs/api-examples.md`](docs/api-examples.md).

```bash
# Health check & runtime metrics
curl http://localhost:8000/health
curl http://localhost:8000/metrics

# Upload a document (.pdf, .txt, .md, .csv, .tsv)
curl -X POST "http://localhost:8000/upload" -F "file=@data/financial_report.pdf"

# Synchronous Q&A (add -H "Authorization: Bearer <token>" if API_AUTH_TOKEN is set)
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the total revenue in Q4 2025?", "document_path": "data/financial_report.pdf", "chat_history": []}'

# Streaming SSE
curl -N -X POST "http://localhost:8000/stream" \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize operational risks for FY2026.", "document_path": "data/financial_report.pdf", "chat_history": []}'

# Evict a loaded pipeline from memory
curl -X DELETE "http://localhost:8000/documents/<doc_id>"
```

**3. Docker Compose (UI + API)**
```bash
docker compose up --build
```
Exposes the Streamlit UI on port `8501` and FastAPI on port `8000`.

---

## Evaluation & Retrieval Benchmarks

### Public Multi-Corpus Benchmark (`arXiv:2005.11401` + `IETF RFC 9110`)

Instead of evaluating only on toy 1-page samples, `src/evaluate.py --suite public` downloads and indexes two standard, publicly verifiable documents (**1,030 chunks total**, `top_k=4`, warm CPU execution, zero LLM keys required):

1. **Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*** (`arXiv:2005.11401` — 19 pages, **97 chunks**, 10 queries covering DPR/BERT equations, FAISS indexing, decoding, and Table 1/2/4 metrics)
2. **IETF RFC 9110, *HTTP Semantics*** (`rfc9110.txt` — **933 chunks**, 10 queries covering status codes `308`/`413`/`422`/`426`, section rules `9.2.1`/`13.2.2`, `Retry-After`, and `Vary`)

| Retrieval Strategy | Evidence Recall@4 | Rank-1 Hit@4 | MRR@4 | Missed Queries | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25-Only (Lexical, Compound Tokens) | 75.00% | 60.00% | 0.6667 | 5 / 20 | 3.96 ms |
| Dense-Only (`all-MiniLM-L6-v2` + Chroma) | 60.00% | 45.00% | 0.5000 | 8 / 20 | 33.30 ms |
| Static Hybrid (BM25 + Dense, 0.5 / 0.5) | 75.00% | 45.00% | 0.5292 | 5 / 20 | 31.16 ms |
| **Adaptive Hybrid + FlashRank Fusion** | **80.00%** | **55.00%** | **0.6250** | **4 / 20** | 176.74 ms |

**Key Takeaways & Honest Error Analysis:**
- **Dense-Only** (`all-MiniLM-L6-v2`) struggles on exact HTTP section IDs (`15.4.9`, `13.2.2`), status codes (`308`), and dense paper table numbers, missing **8/20** queries.
- **BM25-Only** achieves strong Rank-1 precision on technical identifiers (`60.00%`), but misses semantic paraphrases and multi-concept questions (`5/20` misses).
- **Adaptive Hybrid + FlashRank Fusion** (blending RRF rank priors with FlashRank cross-encoder scores, atomic table splitting, and compound identifier tokenization) achieves the highest overall **Evidence Recall@4 (`80.00%`)**, cuts misses in half vs. Dense-Only (`8/20 -> 4/20`, +20 pts recall), and lifts MRR@4 over Static Hybrid (`0.5292 -> 0.6250`) and Dense-Only (`0.5000 -> 0.6250`). Remaining misses occur on dense multi-column table figures and deeply nested normative headings.

Reproduce this benchmark locally (downloads and caches public files into `.cache/benchmarks/`):
```bash
python -m src.evaluate --suite public --top-k 4 --output evaluation_report.json
```

Compare retrieval strategies on any custom PDF:
```bash
python -m src.evaluate --compare --pdf path/to/your_document.pdf --top-k 4 --output evaluation_report.json
```

### Plot a saved comparison

After running either command above, render the saved report with Python's standard library. This step works offline and does not rerun retrieval.

```bash
python scripts/plot_benchmarks.py --input evaluation_report.json --output comparison.svg
```

Both charts show Evidence Recall@K and MRR@K. The public benchmark reports Rank-1 Hit, while `--compare` reports Page Hit@K. The chart reads K from the report. Average latency has its own scale in milliseconds, from zero to the slowest strategy in that report. Lower is better.

### Automated Tests, Lint & End-to-End Pipeline Check

Run the automated test suite:
```bash
python -m pytest -v
```

Run Ruff linting and format verification:
```bash
ruff check .
ruff format --check .
```

Run the end-to-end grounded answer check (requires `GROQ_API_KEY` for live generation; `--output` writes JSON metrics):
```bash
python -m src.evaluate --pdf data/financial_report.pdf --output evaluation_report.json
```

---

## Project Layout

```text
.
├── .github/                  # Workflows (CI, CodeQL, Lint, Docker, Security Audit), Dependabot, Templates
├── .streamlit/               # Theme and server configuration
├── data/                     # Sample financial report and document storage
├── scripts/plot_benchmarks.py # Render a saved retrieval comparison as SVG
├── src/
│   ├── api.py                # FastAPI REST and SSE streaming server
│   ├── config.py             # Environment settings and runtime validation
│   ├── evaluate.py           # Citation accuracy, hit-rate, and overlap benchmarks
│   ├── ingest.py             # Multi-format loaders, PDF table parser, and chunker
│   ├── pipeline.py           # RAG orchestration, decomposition, caching, and streaming
│   ├── retriever.py          # Adaptive BM25 + Chroma ensemble and FlashRank reranker
│   └── security.py           # Prompt injection guardrails and error/key sanitization
├── tests/                    # Automated unit, security, API, and integration tests
├── app.py                    # Streamlit web application
├── CODE_OF_CONDUCT.md        # Contributor Covenant Code of Conduct
├── CONTRIBUTING.md           # Contribution guide and local verification workflow
├── Dockerfile                # Production multi-port container image
├── docker-compose.yml        # UI + API service composition
├── LICENSE                   # MIT License
├── pyproject.toml            # Project metadata, pytest, and Ruff configuration
├── requirements.txt          # Runtime dependencies
└── SECURITY.md               # Vulnerability disclosure policy
```

---

## Contributing, Security & License

- **Good First Issues:** Start quickly with newcomer-friendly tasks under [`good first issue`](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22).
- **Contributing:** Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) and abide by our [Code of Conduct](CODE_OF_CONDUCT.md).
- **Security:** Report vulnerabilities privately following [SECURITY.md](SECURITY.md).
- **License:** Released under the [MIT License](LICENSE).
