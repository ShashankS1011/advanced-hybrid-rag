# Advanced Production Hybrid RAG Engine

[![CI](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/ci.yml)
[![CodeQL Analysis](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/codeql.yml/badge.svg)](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/codeql.yml)
[![Lint & Quality](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/lint.yml/badge.svg)](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/lint.yml)
[![Docker Build](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/docker.yml/badge.svg)](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/docker.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/advanced-hybrid-rag)](https://pypi.org/project/advanced-hybrid-rag/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Good First Issues](https://img.shields.io/github/issues/ShashankS1011/advanced-hybrid-rag/good%20first%20issue?label=good%20first%20issues&color=7057ff)](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://shashanks1011-advanced-hybrid-rag-app-sofcpx.streamlit.app/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShashankS1011/advanced-hybrid-rag/blob/main/notebooks/benchmark_colab.ipynb)

An open-source, production-grade retrieval-augmented generation (RAG) engine built for explainable, page-cited question answering over complex documents (`.pdf`, `.txt`, `.md`, `.html`, `.htm`, `.json`, `.jsonl`, `.csv`, `.tsv`, `.docx`, `.xlsx`).

It combines **table-aware PyMuPDF ingestion**, **SHA-256 isolated hybrid retrieval (BM25 + ChromaDB)**, **query-adaptive dynamic weighting**, **FlashRank cross-encoder reranking**, **multi-layered security guardrails**, and **Groq / Ollama streaming** via both a **Streamlit Web UI** and a **FastAPI REST / SSE API**.

![Advanced Production Hybrid RAG Engine banner highlighting page citations, SHA-256 isolated indexing, prompt guardrails, SSE and Prometheus telemetry, and public benchmark Recall@4 from 60.0% Dense-Only to 80.0% Adaptive Hybrid plus FlashRank](docs/assets/social-preview.png)

---

## Live Demo & One-Click Cloud Deploy

Try the live hosted UI or deploy your own private copy on Streamlit Community Cloud, Google Colab, or Docker Compose (even with no API key, **Retrieval-Only** mode works out of the box):

[![Live Streamlit App](https://img.shields.io/badge/Open%20Live%20App-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://shashanks1011-advanced-hybrid-rag-app-sofcpx.streamlit.app/)
[![Deploy to Streamlit Cloud](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=ShashankS1011/advanced-hybrid-rag&branch=main&mainModule=app.py)
[![Launch Live App & Ollama in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShashankS1011/advanced-hybrid-rag/blob/main/notebooks/live_app_colab.ipynb)

It preloads `data/cloud_architecture_handbook.pdf` alongside 14 diverse sample files spanning all 11 supported formats (`.pdf`, `.md`, `.txt`, `.docx`, `.xlsx`, `.html`, `.htm`, `.json`, `.jsonl`, `.csv`, `.tsv`), or lets you upload your own documents directly in the sidebar. Need a free no-card GPU/RAM host? Open [`notebooks/live_app_colab.ipynb`](notebooks/live_app_colab.ipynb) to run the live Streamlit UI, FastAPI server, and local **Ollama** right inside Google Colab. For Streamlit Cloud deployments, set `GROQ_API_KEY` or your Cloudflare proxy URL in **App Settings > Secrets**.

---

## App Screenshots

| Guided home | Sidebar and settings |
| --- | --- |
| ![Guided home with starter questions](docs/assets/screenshots/01-guided-home.png) | ![Sidebar settings and honest provider status](docs/assets/screenshots/02-sidebar-settings.png) |

| SLA evidence | PDF grounding |
| --- | --- |
| ![SLA evidence with verified citation](docs/assets/screenshots/03-sla-evidence.png) | ![Highlighted PDF grounding](docs/assets/screenshots/04-pdf-grounding.png) |

| Honest abstention | Mobile home |
| --- | --- |
| ![Abstention for an unanswerable question](docs/assets/screenshots/05-abstention.png) | ![Mobile guided home](docs/assets/screenshots/06-mobile-home.png) |

![Mobile evidence view](docs/assets/screenshots/07-mobile-evidence.png)

---

The repository also runs a 20 automation suite for live journey recording, deployment version checks, provider health, corpus contracts, retrieval traces, citation grounding, upload safety, secret leakage, accessibility, release assets, contributor operations, and shadow retrieval tuning. See [`docs/automation-suite.md`](docs/automation-suite.md).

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

### Query Lifecycle

```mermaid
sequenceDiagram
    participant Client as Client (UI / CLI / SDK)
    participant API as FastAPI (/stream)
    participant Pipeline as RAGPipeline
    participant Retriever as Hybrid Retriever + FlashRank
    participant LLM as Groq / Ollama / OpenAI-Compatible

    Client->>API: POST /stream (question, chat_history, doc_id)
    API->>API: verify_api_auth, enforce_rate_limit, QueryRequest security check
    API->>Pipeline: get_cached_answer(question, chat_history)
    alt Cache Hit (and no source_files filter)
        Pipeline-->>API: cached answer + sources
        API->>Pipeline: verify_answer_citations(answer, sources)
        API-->>Client: SSE token + sources + citation_verification + [DONE]
    else Cache Miss
        API->>Pipeline: retrieve_chunks(question, chat_history, doc_filter)
        Pipeline->>Pipeline: condense_query (if history) and decompose_query
        Pipeline->>Retriever: apply_query_retrieval_settings + invoke (BM25 + ChromaDB)
        Retriever-->>Pipeline: FlashRank reranked & score-filtered chunks
        API->>Pipeline: astream_answer(question, retrieved_docs, chat_history)
        Pipeline->>Pipeline: _format_docs + QA_SYSTEM_PROMPT
        Pipeline->>LLM: stream prompt
        loop Token Stream
            LLM-->>Pipeline: token chunk
            Pipeline-->>API: yield token
            API-->>Client: SSE {"token": ...}
        end
        API->>Pipeline: store_cached_answer + verify_answer_citations
        API-->>Client: SSE sources, retrieval_meta, citation_verification, [DONE]
    end
```

A submitted query first passes API authentication, rate-limiting, and prompt-injection validation in `src/api.py`, then checks `RAGPipeline.get_cached_answer` for an instant semantic-cache hit. On a cache miss, `RAGPipeline.retrieve_chunks` condenses conversational history and decomposes compound questions before `src/retriever.py` runs adaptive-weight BM25 + ChromaDB retrieval, FlashRank cross-encoder reranking, and score-threshold filtering. Finally, `RAGPipeline.astream_answer` sanitizes and formats the retrieved chunks into `QA_SYSTEM_PROMPT`, streams tokens from the configured LLM provider over Server-Sent Events, caches the result, and appends `verify_answer_citations` provenance metadata before `[DONE]`.

### Dense vs. sparse retrieval

Hybrid search pairs **dense** (semantic) retrieval with **sparse** (lexical) retrieval so neither method's blind spots hide the right chunk:

| Method | Project implementation | Matching style | Where it shines | Where it struggles |
| --- | --- | --- | --- | --- |
| **Dense retrieval** | `all-MiniLM-L6-v2` embeddings in ChromaDB | Cosine similarity over meaning | Synonyms, paraphrases, conceptual questions | Exact IDs (`15.4.9`), status codes (`308`), rare acronyms |
| **Sparse retrieval** | `BM25Okapi` (`BM25RetrieverAdapter`) with compound-token indexing | Exact term, compound-token, and metric frequency | Section numbers (`13.2.2`), model names (`BART-large`), figures (`42.7%`) | Reworded questions with different vocabulary |
| **Hybrid fusion** | Weighted RRF + FlashRank cross-encoder reranking | Combines both ranked lists (`0.7/0.3` conceptual, `0.3/0.7` identifier-heavy) and reranks top candidates | Balances conceptual recall with exact-token precision | Adds a small reranking latency step (~70 ms vs. ~16 ms) |

### Reciprocal rank fusion example

Suppose dense search ranks three chunks by meaning as **A, B, C**, while BM25 ranks them by keyword matches as **B, C, A**.
Before FlashRank reranks the results, the [hybrid retriever](src/retriever.py#L595-L604) combines the lists using [weighted reciprocal rank fusion (RRF)](https://github.com/langchain-ai/langchain/blob/1aa17046de70a3f0fcae8b27c2c09b502368020a/libs/langchain/langchain_classic/retrievers/ensemble.py#L304-L352).

Ranks start at 1. Each list contributes `weight / (60 + rank)` to a chunk's score. The constant 60 softens the gap between ranks. Here both weights are 0.5, though adaptive retrieval can change them for each query.

| Chunk | Dense rank | BM25 rank | Dense contribution + BM25 contribution | RRF score (rounded) |
| --- | ---: | ---: | --- | ---: |
| A | 1 | 3 | 0.5/61 + 0.5/63 | 0.016133229 |
| B | 2 | 1 | 0.5/62 + 0.5/61 | 0.016261237 |
| C | 3 | 2 | 0.5/63 + 0.5/62 | 0.016001024 |

The fused order is **B, A, C**. A and B each have a first-place finish, but B ranks second in the other list while A ranks third.

### Diversity reranking (MMR)

Several nearly identical chunks can fill every slot and crowd out other evidence. `MMR_DIVERSITY_WEIGHT` (0.0 to 1.0) turns on maximal marginal relevance: after reranking, chunks are picked one at a time by `(1 - weight) * relevance - weight * similarity`, where similarity is the largest word overlap (Jaccard index) with a chunk already picked.

| Weight | Effect | When to use it |
| --- | --- | --- |
| `0.0` (default) | Ranks by relevance alone, as before | One document, or questions with a single exact answer |
| `0.2` to `0.3` | A new passage replaces an exact repeat if it scores at most 0.25 to 0.43 lower | Workspaces with drafts, templates, or repeated sections |
| `0.5` and above | A passage with no shared words always beats an exact repeat | Broad comparisons across sources |

Lower the weight if weakly related chunks appear in the sources, or set `SCORE_THRESHOLD` to drop them first. Similarity compares words, so it does not detect paraphrases. For a compound question, each sub-question is diversified separately.

Set the default in `.env` or with the Streamlit slider, or send `diversity_weight` with a single `/query`, `/stream`, or `/compare` request. The weight that was used is returned in `retrieval_meta.diversity_weight`. It stays at 0.0 if the reranking retriever is unavailable.

---

## Core Capabilities

- **Multi-Document Workspaces & Table Extraction:** Upload or combine multiple files (`.pdf` with `PyMuPDF` Markdown table reconstruction and optional OCR fallback, `.txt`, `.md`, `.html`/`.htm`, `.json`/`.jsonl`, `.csv`, `.tsv`, `.docx`, `.xlsx`) inside SHA-256 isolated ChromaDB collections with atomic table-preserving chunking and adjacent neighbor context.
- **Compound-Token Hybrid Search + FlashRank Fusion:** Preserves technical identifiers (`15.4.9`, `BART-large`, `42.7%`) in BM25, adjusts Dense vs. Sparse weights per query (`0.3/0.7` vs. `0.7/0.3`), blends hybrid RRF rank priors with `FlashRank` cross-encoder scores, and filters low-confidence chunks via `SCORE_THRESHOLD`.
- **Flexible LLM Providers, Comparison & LRU/TTL Cache:** Supports `Groq` (`llama-3.1-8b-instant`), offline `Ollama`, and any OpenAI-compatible `/v1/chat/completions` server (`LLM_PROVIDER`), side-by-side multi-model comparison (`/compare` and UI toggle), and a thread-safe `OrderedDict` LRU/TTL semantic cache.
- **Dual Interfaces, Python SDK (`hybrid_rag`), Async Jobs & Audit Export:** Installable Python SDK + `hybrid-rag` CLI (`serve`, `ui`, `query`, `eval`), Streamlit UI (`app.py`) with document-level workspace filtering, live telemetry chips, and Markdown/JSON audit export, plus an async FastAPI service (`src/api.py`) supporting `/upload`, `/upload/async`, `/jobs/{job_id}`, `/query`, `/stream`, `/compare`, `/documents/{doc_id}`, and `/metrics` (JSON & Prometheus).
- **API & Prompt Security Guardrails:** Enforces prompt-injection regex filters, streaming 50 MB upload size guards, CWE-22 path whitelisting, constant-time opt-in `API_AUTH_TOKEN` verification, per-IP sliding-window RPM rate limits, configurable CORS, and zero stack-trace/secret exposure.
- **Automated Evaluation & Faithfulness Scoring:** Reproducible 20-query public multi-corpus benchmark (`--suite public`), custom PDF comparison (`--compare`), and sentence-level faithfulness & hallucination checks (`compute_faithfulness_score`) in `src/evaluate.py`.
- **Trust-First Demo UI:** Provider health is checked before the UI claims generation is connected, weak nearest passages trigger explicit abstention instead of verified citations, matched evidence spans are tied to the supporting chunk, and PDF grounding highlights the cited passage when it can be located.

---

## Quick Start

### Prerequisites & Supported LLM Providers
- **Python 3.11+** (or Docker)
- Pick **any** option below — including **Zero-Key Retrieval-Only Mode** or the **Cloudflare Workers AI Free Proxy** (`docs/cloudflare_worker_proxy.md`):

| Provider | Cost / Key Needed | `.env` Configuration |
| --- | --- | --- |
| **Retrieval-Only Mode** *(built in)* | **$0 / No API key** (BM25 + ChromaDB + FlashRank evidence + PDF page PNGs) | Leave `GROQ_API_KEY` empty or pass `--retrieval-only` |
| **Cloudflare Workers AI** *(shared proxy)* | **$0 / 10k Neurons per day** ([setup guide](docs/cloudflare_worker_proxy.md)) | `LLM_PROVIDER=cloudflare`, `LLM_BASE_URL=https://<worker>.workers.dev/v1` |
| **Groq** *(default LLM)* | Free [Groq API Key](https://console.groq.com/keys) | `LLM_PROVIDER=groq`, `GROQ_API_KEY=gsk_...` |
| **Ollama** *(local / Colab)* | **$0 / No API key** | `LLM_PROVIDER=ollama`, `LLM_MODEL=llama3.2` |
| **OpenAI-Compatible** *(OpenAI, OpenRouter, Together, Gemini, vLLM, LM Studio)* | Your provider key & endpoint | `LLM_PROVIDER=openai_compatible`, `LLM_BASE_URL=https://...`, `LLM_API_KEY=...`, `LLM_MODEL=...` |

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

Configure your chosen LLM provider variables in `.env` (see [`.env.example`](.env.example) for all retrieval, chunking, and security tuning options).

### Launch Options & Python SDK

**1. 3-Line Python SDK & CLI Quickstart (`pip install advanced-hybrid-rag`)**

Install the lean core SDK (`advanced-hybrid-rag`), or add optional `[api]`, `[ui]`, or `[all]` extras:

```bash
pip install advanced-hybrid-rag            # Core RAG SDK + CLI + Eval
pip install "advanced-hybrid-rag[all]"     # Include FastAPI server + Streamlit UI
```

```python
from hybrid_rag import RAGPipeline

pipeline = RAGPipeline("data/cloud_architecture_handbook.pdf")
result = pipeline.generate_answer("What SLA and p99 latency target does NebulaCloud guarantee?")
```

```bash
hybrid-rag query data/cloud_architecture_handbook.pdf -q "What SLA and p99 latency target does NebulaCloud guarantee?" --json
```

For slow local models, add `--timeout 120.5` to allow 120.5 seconds per LLM request. Omit the flag to use `LLM_TIMEOUT_SECONDS`.

<details>
<summary>Sample JSON output (cited answer, sources, retrieval weights, and citation verification)</summary>

```json
{
  "question": "What SLA and p99 latency target does NebulaCloud guarantee?",
  "answer": "NebulaCloud guarantees 99.95% monthly control-plane availability with a p99 read latency target of 180 ms [Page 1].",
  "sources": [
    {
      "file": "cloud_architecture_handbook.pdf",
      "page": 1,
      "score": 0.9412,
      "text": "..."
    }
  ],
  "retrieval_meta": {
    "dense_weight": 0.3,
    "sparse_weight": 0.7,
    "diversity_weight": 0.0,
    "retrieval_ms": 18.4
  },
  "citation_verification": {
    "status": "verified",
    "grounded": true,
    "cited_pages": [1],
    "valid_pages": [1],
    "unverified_pages": []
  }
}
```

</details>

```bash
hybrid-rag health --json       # Verify storage permissions & LLM provider readiness
hybrid-rag ingest data/cloud_architecture_handbook.pdf   # Pre-warm vector, BM25 & chunk caches
hybrid-rag mcp data/cloud_architecture_handbook.pdf      # Start stdio MCP server for IDE / agent tools
hybrid-rag ui                  # Launch Streamlit UI (:8501)
hybrid-rag serve               # Launch FastAPI server (:8000)
```

Set a custom splitter overlap for an ingestion with `--chunk-overlap` (default `50`; must be `0 <= N < CHUNK_SIZE`):

```bash
hybrid-rag ingest data/cloud_architecture_handbook.pdf --chunk-overlap 100 --json
```

Connect Claude Desktop, Cursor, or Antigravity via stdio MCP:
```json
{
  "mcpServers": {
    "hybrid-rag": {
      "command": "hybrid-rag",
      "args": ["mcp", "data/cloud_architecture_handbook.pdf"]
    }
  }
}
```

**2. Streamlit Web UI**
```bash
streamlit run app.py
```
Open `http://localhost:8501`.

**3. FastAPI REST & SSE Server**
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```
Open `http://localhost:8000/docs` for interactive Swagger documentation, inspect [`docs/api-examples.md`](docs/api-examples.md), or visit the [documentation site](https://shashanks1011.github.io/advanced-hybrid-rag/).

```bash
# Health check & runtime metrics
curl http://localhost:8000/health
curl http://localhost:8000/metrics

# Upload a document (.pdf, .txt, .md, .csv, .tsv)
curl -X POST "http://localhost:8000/upload" -F "file=@data/cloud_architecture_handbook.pdf"

# Synchronous Q&A (add -H "Authorization: Bearer <token>" if API_AUTH_TOKEN is set)
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What SLA and p99 latency target does NebulaCloud guarantee?", "document_path": "data/cloud_architecture_handbook.pdf", "chat_history": []}'

# Streaming SSE
curl -N -X POST "http://localhost:8000/stream" \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize operational risks for FY2026.", "document_path": "data/cloud_architecture_handbook.pdf", "chat_history": []}'

# Evict a loaded pipeline from memory
curl -X DELETE "http://localhost:8000/documents/<doc_id>"
```

**4. Prebuilt GHCR Container, Docker Compose & 24/7 Free Cloud Hosting**
```bash
docker pull ghcr.io/shashanks1011/advanced-hybrid-rag:latest
docker run -p 8501:8501 --env-file .env ghcr.io/shashanks1011/advanced-hybrid-rag:latest
# Build UI + API locally, or include an air-gapped Ollama service via Compose profile:
docker compose up --build
LLM_PROVIDER=ollama LLM_BASE_URL=http://ollama:11434/v1 docker compose --profile ollama up --build
```
Exposes the Streamlit UI on port `8501` and FastAPI on port `8000`. Want **always-on \$0/month hosting (12 GB RAM)** with offline Ollama and HTTPS? Follow the [Oracle Cloud Always Free ARM64 Guide](docs/oracle_cloud_deploy.md).

### Choosing Chunk Size and Overlap

The chunker exposes `CHUNK_SIZE` (default `1000` characters) and `CHUNK_OVERLAP` (default `200` characters) in `.env` and `src/config.py` (enforcing `CHUNK_SIZE > 0` and `0 <= CHUNK_OVERLAP < CHUNK_SIZE`). The `hybrid-rag ingest` CLI also accepts `--chunk-overlap N` (default `50` characters) to override the overlap for a single ingestion without changing `.env` or other commands; the supplied value is validated against the configured `CHUNK_SIZE`.

- **Smaller chunks (`500`–`800`):** Sharpen pinpoint matching for exact facts, IDs, and short Q&A, because each embedding vector represents a single focused idea. Too small a value can split a procedure or argument across multiple chunks.
- **Larger chunks (`1200`–`1800`):** Preserve multi-paragraph reasoning, narrative flow, and surrounding context. Too large a value dilutes embedding similarity and fills `MAX_CONTEXT_CHARS` with less relevant text.
- **Chunk overlap (`10%`–`20%` of `CHUNK_SIZE`):** Repeats trailing characters from one chunk at the start of the next so sentences, headings, or numbers sitting on a split boundary stay intact in at least one chunk. (Markdown tables are kept atomic up to `max(CHUNK_SIZE * 1.6, 1600)` characters, and `ENABLE_PARENT_CONTEXT=true` also attaches adjacent chunk snippets.)

| Document type | Starting `CHUNK_SIZE` | Starting `CHUNK_OVERLAP` | Why it works |
| --- | ---: | ---: | --- |
| **Technical manuals & specs** | `800` | `150` | Keeps numbered procedures and exact identifiers focused without mixing sections |
| **Long-form articles & reports** | `1000` | `200` | Matches the default; balances paragraph context with clean top-k precision |
| **Meeting transcripts & chat logs** | `600` | `120` | Separates rapid speaker turns while preserving brief back-and-forth context |
| **Short FAQs & API references** | `500` | `80` | Isolates individual Q&A pairs or endpoints so unrelated entries do not blur together |

Treat these numbers as **starting points to tune**, not fixed rules. Evaluate changes against your own documents with `python -m src.evaluate --compare` and the [Retrieval Evaluation Checklist](docs/retrieval-evaluation-checklist.md).

---

## Evaluation & Retrieval Benchmarks

See [How to read the benchmark metrics](docs/benchmark-metrics.md) for a worked ranking example, score definitions, and how much one query can move each result.

### Public Multi-Corpus Benchmark (`arXiv:2005.11401` + `IETF RFC 9110`)

Instead of evaluating only on toy 1-page samples, `src/evaluate.py --suite public` downloads and indexes two standard, publicly verifiable documents (**1,030 chunks total**, `top_k=4`, warm CPU execution, zero LLM keys required):

1. **Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*** (`arXiv:2005.11401` — 19 pages, **97 chunks**, 10 queries covering DPR/BERT equations, FAISS indexing, decoding, and Table 1/2/4 metrics)
2. **IETF RFC 9110, *HTTP Semantics*** (`rfc9110.txt` — **933 chunks**, 10 queries covering status codes `308`/`413`/`422`/`426`, section rules `9.2.1`/`13.2.2`, `Retry-After`, and `Vary`)

| Retrieval Strategy | Evidence Recall@4 | Rank-1 Hit@4 | MRR@4 | Missed Queries | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25-Only (Lexical, Compound Tokens) | 75.00% | 60.00% | 0.6667 | 5 / 20 | 2.58 ms |
| Dense-Only (`all-MiniLM-L6-v2` + Chroma) | 60.00% | 45.00% | 0.5000 | 8 / 20 | 15.73 ms |
| Static Hybrid (BM25 + Dense, 0.5 / 0.5) | 75.00% | 45.00% | 0.5292 | 5 / 20 | 18.63 ms |
| **Adaptive Hybrid + FlashRank Fusion** | **80.00%** | **55.00%** | **0.6250** | **4 / 20** | 70.41 ms |

![Bar chart comparing public multi-corpus retrieval benchmark at top-4: Adaptive Hybrid plus FlashRank achieves 80.00% Evidence Recall@4 versus 75.00% for Static Hybrid and BM25-Only and 60.00% for Dense-Only](docs/assets/public_benchmark.svg)

**Key Takeaways & Honest Error Analysis:**
- **Dense-Only** (`all-MiniLM-L6-v2`) struggles on exact HTTP section IDs (`15.4.9`, `13.2.2`), status codes (`308`), and dense paper table numbers, missing **8/20** queries.
- **BM25-Only** achieves strong Rank-1 precision on technical identifiers (`60.00%`), but misses semantic paraphrases and multi-concept questions (`5/20` misses).
- **Adaptive Hybrid + FlashRank Fusion** (blending RRF rank priors with FlashRank cross-encoder scores, atomic table splitting, and compound identifier tokenization) achieves the highest overall **Evidence Recall@4 (`80.00%`)**, cuts misses in half vs. Dense-Only (`8/20 -> 4/20`, +20 pts recall), and lifts MRR@4 over Static Hybrid (`0.5292 -> 0.6250`) and Dense-Only (`0.5000 -> 0.6250`). Remaining misses occur on dense multi-column table figures and deeply nested normative headings.

Reproduce this benchmark locally (downloads and caches public files into `.cache/benchmarks/`, and optionally exports a Markdown summary table with `--markdown`):
```bash
python -m src.evaluate --suite public --top-k 4 --output evaluation_report.json --markdown benchmark_table.md
```

Compare retrieval strategies on any custom PDF:
```bash
python -m src.evaluate --compare --pdf path/to/your_document.pdf --top-k 4 --output evaluation_report.json --markdown comparison.md
```

Run the CPU-only retrieval comparison and public multi-corpus benchmark in your browser without cloning or setting any API keys:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShashankS1011/advanced-hybrid-rag/blob/main/notebooks/benchmark_colab.ipynb) — [`notebooks/benchmark_colab.ipynb`](notebooks/benchmark_colab.ipynb)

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

Run the end-to-end grounded answer and custom Q&A evaluation check (requires `GROQ_API_KEY` or `LLM_PROVIDER=ollama` for live generation; `--questions` accepts a JSON array of `{"question": ..., "ground_truth": ...}` items):
```bash
python -m src.evaluate --pdf data/cloud_architecture_handbook.pdf --output evaluation_report.json
python -m src.evaluate --pdf data/cloud_architecture_handbook.pdf --questions custom_qa.json --output evaluation_report.json
```

If answer generation fails, the command exits with a nonzero status and leaves any existing reports unchanged. Use `--compare` to evaluate retrieval without an LLM. The benchmark workflow runs this comparison when `GROQ_API_KEY` is unset.

Read the architecture & reproducible retrieval notes in [`docs/blog_hybrid_rag_benchmark.md`](docs/blog_hybrid_rag_benchmark.md).

---

## Project Layout

```text
.
├── .github/                  # Workflows (CI, CodeQL, Lint, Docker/GHCR, Pages, Release), Dependabot, Templates
├── .streamlit/               # Theme and server configuration
├── data/                     # Sample financial report and document storage
├── docs/                     # Static GitHub Pages docs site, API examples, and benchmark assets
├── hybrid_rag/               # Public Python package namespace, CLI (hybrid-rag), and Streamlit UI module
├── notebooks/                # CPU-only Google Colab retrieval benchmark notebook
├── scripts/plot_benchmarks.py # Render a saved retrieval comparison as SVG
├── src/
│   ├── api.py                # FastAPI REST and SSE streaming server
│   ├── api_jobs.py           # Async background ingestion job state and workspace registry
│   ├── api_metrics.py        # Query latency quantiles and Prometheus telemetry formatter
│   ├── api_schemas.py        # Pydantic request/response schemas and query validators
│   ├── api_security.py       # API auth, RPM rate limiting, and upload validation helpers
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

## Contributors

Thanks to everyone who has contributed code, benchmarks, security hardening, and documentation to **Advanced Production Hybrid RAG Engine**:

[![Grid of repository contributor avatars](https://contrib.rocks/image?repo=ShashankS1011/advanced-hybrid-rag)](https://github.com/ShashankS1011/advanced-hybrid-rag/graphs/contributors)

---

## Contributing, Security & License

- **Good First Issues:** Start quickly with newcomer-friendly tasks under [`good first issue`](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22).
- **Contributing:** Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) and abide by our [Code of Conduct](CODE_OF_CONDUCT.md).
- **Security:** Report vulnerabilities privately following [SECURITY.md](SECURITY.md).
- **License:** Released under the [MIT License](LICENSE).

For a first run, start with a small sample document before indexing a large collection. This makes it easier to confirm that your model provider, API key, and storage settings are working. Never commit a real API key or share one in an issue or pull request.

## Offline answer abstention calibration

The calibration report uses a JSON array of pre-scored questions. Each row needs a finite numeric score and a boolean answerable label; include both answerable and unanswerable examples. A question field may be included for traceability. Higher scores must mean stronger evidence to answer. This tool does not retrieve documents or generate answers.

For a new corpus, freeze the corpus and retrieval configuration, label a representative set of questions against that corpus, and compute one comparable higher-is-better score per question using the same configuration. Keep the corpus version, labeling process, and score provenance with the dataset. Use held-out questions to check any chosen threshold.

The test fixture in tests/abstention_calibration_fixture.json is a toy example. Its labels assume the corpus says the tower is blue and the garden has two trees; its scores are synthetic, not a benchmark or a deployment recommendation.

Run from the repository root, replacing the fixture with your own scored set and choosing candidate thresholds:

    python -m src.abstention_calibration tests/abstention_calibration_fixture.json --thresholds 0.5 0.75 0.9 --json calibration.json --markdown calibration.md

At each threshold, score >= threshold means answer; otherwise abstain. Coverage is the answered fraction. Decision accuracy is the fraction whose answer/abstain decision matches the label, not generated-answer accuracy. False abstention rate is the fraction of answerable questions abstained on.

The recommendation maximizes decision accuracy among the supplied candidates, breaking ties by higher coverage and then lower threshold. Compare the full table: raising a threshold can reduce coverage and increase false abstentions. Choose according to application costs and validate on held-out data.

This is a per-question score surrogate, not an exact simulation of SCORE_THRESHOLD in the pipeline: the pipeline filters scored chunks when the threshold is positive and retains unscored chunks. Validate the mapping and actual abstention behavior before applying a threshold.
