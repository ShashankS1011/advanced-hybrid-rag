# Manual Smoke Test Questions

Use this fixed set of questions to sanity-check retrieval and citation behavior after changing chunking, embeddings, BM25 tokenization, reranking, or prompt assembly. Every question is answerable from the bundled documents in `data/` and `data/demo_corpus/`.

## Question & Expected Source Table

| # | Question | Expected Source Document | Key Fact to Verify |
| --- | --- | --- | --- |
| 1 | What is the typical round-trip storage efficiency for modern grid-scale batteries? | `data/demo_corpus/01_solar_energy.md` | 85% to 92% |
| 2 | How long is a lunar day, and what causes spring tides? | `data/demo_corpus/02_ocean_tides.md` | 24 hours and 50 minutes; Sun, Moon, and Earth align during new and full moons |
| 3 | Which fermentation temperature favors lactic acid production in sourdough? | `data/demo_corpus/03_sourdough_fermentation.md` | Around 26–28 °C |
| 4 | Which request header does a client send with a saved `ETag` to trigger `304 Not Modified`? | `data/demo_corpus/04_http_caching.md` | `If-None-Match` |
| 5 | Around what temperature does first crack occur during coffee roasting? | `data/demo_corpus/05_coffee_roasting.md` | Around 196–205 °C |
| 6 | How many unused PTO days can employees carry over under the 2026 policy? | `data/employee_benefits_faq.md` | Up to 10 unused PTO days, used before March 31 |
| 7 | What is the one-time ergonomic setup stipend for onboarding employees? | `data/employee_benefits_faq.md` | Up to $1,200 one-time budget (plus $400/year for peripherals) |
| 8 | What was the MTTR and root cause of incident `INC-2026-0214`? | `data/incident_postmortem_2026_02.md` | 47 minutes; expired intermediate TLS leaf certificate and Kafka rebalancing / Raft timeouts |
| 9 | Which environment variables should be set to mitigate `OOMKilled` (exit code 137) in FastAPI/FlashRank pods? | `data/kubernetes_runbook.txt` | `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2` |
| 10 | What is the minimum recommended `net.netfilter.nf_conntrack_max` value for CoreDNS stability? | `data/kubernetes_runbook.txt` | `262144` |

## How to Run After a Change

1. Start the API server locally:
   ```bash
   uvicorn src.api:app --host 0.0.0.0 --port 8000
   ```
2. Index the sample documents into a workspace (or query individual files with `document_path`) and run each question with `retrieval_only: true` if no LLM key is configured:
   ```bash
   curl -s -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "Which request header does a client send with a saved ETag to trigger 304 Not Modified?", "document_path": "demo_corpus/04_http_caching.md", "retrieval_only": true}'
   ```
3. Confirm that:
   - The expected source document appears in `sources[0].file` (or top-3 `sources`).
   - The returned chunk text contains the key fact listed in the table.
   - If using full RAG mode (`retrieval_only: false`), the answer cites the expected source without hallucinated claims.
