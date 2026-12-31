# Query Lifecycle

This diagram traces a single streaming query from client submission through API validation, hybrid retrieval, reranking, and Server-Sent Events (SSE) token generation.

```mermaid
sequenceDiagram
    participant Client as Client (UI / CLI / SDK)
    participant API as FastAPI (/stream)
    participant Pipeline as RAGPipeline
    participant Retriever as Hybrid Retriever + FlashRank
    participant LLM as LLM Provider (Groq / Ollama / OpenAI-Compatible)

    Client->>API: POST /stream (question, chat_history, doc_id)
    API->>API: verify_api_auth, enforce_rate_limit, QueryRequest security check
    API->>Pipeline: get_cached_answer(question, chat_history)
    alt Cache Hit (and no source_files filter)
        Pipeline-->>API: cached answer + sources
        API->>Pipeline: verify_answer_citations(answer, sources)
        API-->>Client: SSE token + sources + citation_verification + [DONE]
    else Cache Miss
        API->>Pipeline: retrieve_chunks(question, chat_history, doc_filter)
        Pipeline->>Pipeline: condense_query (if history) & decompose_query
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

## Stage Summary

1. **Interface & API Guardrails**: The client sends a `POST /stream` request, which passes `verify_api_auth`, `enforce_rate_limit`, and `QueryRequest` prompt-security validation in `src/api.py`.
2. **Semantic Cache Check**: For unscoped queries, `RAGPipeline.get_cached_answer` checks for an existing cached response and immediately streams it with citation verification on a hit.
3. **Retrieval & Fusion**: On a cache miss, `RAGPipeline.retrieve_chunks` condenses chat history, decomposes compound questions, and runs adaptive-weight BM25 + ChromaDB retrieval in `src/retriever.py`.
4. **Reranking & Filtering**: FlashRank cross-encoder reranking (with optional MMR diversity) re-scores the fused candidates, followed by `doc_filter` scoping and `SCORE_THRESHOLD` filtering.
5. **Generation & Provenance**: `RAGPipeline.astream_answer` formats the surviving chunks into `QA_SYSTEM_PROMPT`, streams tokens from the configured LLM over SSE, caches the answer, and emits `sources`, `retrieval_meta`, `citation_verification`, and `[DONE]`.
