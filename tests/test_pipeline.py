from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.evaluate import (
    compute_citation_score,
    compute_token_overlap,
    evaluate_rag_pipeline,
)
from src.pipeline import QueryCache, RAGPipeline, verify_answer_citations


@pytest.fixture
def mock_pipeline():
    pipeline = object.__new__(RAGPipeline)
    pipeline.document_path = "data/financial_report.pdf"
    pipeline.doc_id = "test_doc_123"
    pipeline.metrics = {"document_pages": 1, "chunks_created": 3}
    pipeline.cache = QueryCache()

    mock_llm = MagicMock()
    pipeline.llm = mock_llm

    # Mock retriever
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(
            page_content="Acme Corporation recorded total revenue of $12.5M in Q4 2025.",
            metadata={"source_file": "financial_report.pdf", "page_number": 1},
        )
    ]
    pipeline.retriever = mock_retriever
    return pipeline


def test_condense_query_returns_verbatim_when_no_history(mock_pipeline):
    result = mock_pipeline.condense_query("What was total revenue?", chat_history=[])
    assert result == "What was total revenue?"


def test_condense_query_rephrases_with_history(mock_pipeline):
    history = [
        {"role": "user", "content": "Tell me about Acme Corporation."},
        {"role": "assistant", "content": "Acme is a cloud software company."},
    ]

    with patch("langchain_core.prompts.ChatPromptTemplate.__or__") as mock_chain_or:
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "What was Acme Corporation's revenue in Q4 2025?"
        mock_chain_or.return_value.__or__.return_value = mock_chain

        res = mock_pipeline.condense_query("What was its revenue in Q4?", chat_history=history)
        assert "revenue" in res.lower()


def test_retrieve_chunks_delegates_to_retriever(mock_pipeline):
    chunks = mock_pipeline.retrieve_chunks("Acme revenue")
    assert len(chunks) == 1
    assert "Acme Corporation" in chunks[0].page_content
    mock_pipeline.retriever.invoke.assert_called_once_with("Acme revenue")


def test_stream_answer_yields_tokens(mock_pipeline):
    docs = [
        Document(
            page_content="Operating expenses were $7.2 Million.",
            metadata={"source_file": "financial_report.pdf", "page_number": 1},
        )
    ]

    with patch("langchain_core.prompts.ChatPromptTemplate.__or__") as mock_chain_or:
        mock_chain = MagicMock()
        mock_chain.stream.return_value = ["Operating ", "expenses ", "were ", "$7.2M [Page 1]."]
        mock_chain_or.return_value.__or__.return_value = mock_chain

        tokens = list(mock_pipeline.stream_answer("What were expenses?", docs))
        full_text = "".join(tokens)

        assert "Operating expenses were $7.2M [Page 1]." in full_text


def test_stream_answer_handles_empty_docs(mock_pipeline):
    tokens = list(mock_pipeline.stream_answer("Any question", []))
    assert len(tokens) == 1
    assert "couldn't find relevant information" in tokens[0]


def test_generate_answer_returns_structured_dict(mock_pipeline):
    with patch("langchain_core.prompts.ChatPromptTemplate.__or__") as mock_chain_or:
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "Total revenue was $12.5M [Page 1]."
        mock_chain_or.return_value.__or__.return_value = mock_chain

        res = mock_pipeline.generate_answer("Total revenue?")
        assert res["answer"] == "Total revenue was $12.5M [Page 1]."
        assert len(res["sources"]) == 1
        assert res["sources"][0]["page"] == 1


def test_generate_answer_respects_a_doc_filter(mock_pipeline):
    mock_pipeline.retriever.invoke.return_value = [
        Document(
            page_content="Alpha revenue was $10M.",
            metadata={"source_file": "alpha.pdf", "page_number": 1, "doc_id": "doc_a"},
        ),
        Document(
            page_content="Beta revenue was $20M.",
            metadata={"source_file": "beta.pdf", "page_number": 2, "doc_id": "doc_b"},
        ),
    ]

    with patch("langchain_core.prompts.ChatPromptTemplate.__or__") as mock_chain_or:
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "Beta revenue was $20M [Page 2]."
        mock_chain_or.return_value.__or__.return_value = mock_chain

        res = mock_pipeline.generate_answer("Total revenue?", doc_filter=["doc_b"])

    assert [source["file"] for source in res["sources"]] == ["beta.pdf"]
    assert "Beta" in res["answer"]


def test_evaluation_metrics():
    # Citation score
    contexts = ["[Page 1 - financial_report.pdf] Revenue was $12.5M."]
    answer_with_valid_citation = "Revenue reached $12.5M [Page 1]."
    answer_with_invalid_citation = "Revenue was $12.5M [Page 99]."

    assert compute_citation_score(answer_with_valid_citation, contexts) == 1.0
    assert compute_citation_score(answer_with_invalid_citation, contexts) == 0.0

    # Token overlap
    ref = "Acme revenue was 12.5 million dollars"
    hyp = "Acme revenue was 12.5 million"
    overlap = compute_token_overlap(ref, hyp)
    assert overlap > 0.7


def test_evaluate_rag_pipeline_runner(mock_pipeline):
    with patch.object(mock_pipeline, "stream_answer", return_value=["Revenue was $12.5M [Page 1]."]):
        test_cases = [
            {
                "question": "What was the revenue?",
                "ground_truth": "Revenue was $12.5M.",
            }
        ]
        report = evaluate_rag_pipeline(mock_pipeline, test_cases, use_ragas=False)

        assert report.total_samples == 1
        assert report.citation_accuracy == 1.0
        assert report.context_coverage == 1.0
        assert report.lexical_similarity > 0.5


def test_verify_answer_citations_with_empty_sources():
    result = verify_answer_citations("", [])

    assert result == {
        "status": "uncited",
        "grounded": False,
        "cited_pages": [],
        "valid_pages": [],
        "unverified_pages": [],
    }

    cited = verify_answer_citations("Revenue was $12.5M [Page 1].", [])
    assert cited["status"] == "unverified"
    assert cited["grounded"] is False
    assert cited["valid_pages"] == []
    assert cited["unverified_pages"] == [1]


def test_verify_answer_citations_repeated_source_markers():
    sources = [
        {"file": "report.pdf", "page": 1, "text": "Operating margin improved to 22%."},
        {"file": "report.pdf", "page": 3, "text": "Total revenue reached $12.5M in Q4."},
    ]
    repeated_answer = (
        "Total revenue reached $12.5M in Q4 [Page 3]. "
        "Operating margin improved to 22% [Page 1], driven by Q4 revenue of $12.5M [Page 3]."
    )
    result = verify_answer_citations(repeated_answer, sources)
    assert result["status"] == "verified"
    assert result["grounded"] is True
    assert result["cited_pages"] == [3, 1]
    assert result["valid_pages"] == [3, 1]
    assert result["unverified_pages"] == []

    uncited = verify_answer_citations("No citations are present in this answer.", sources)
    assert uncited["status"] == "uncited"
    assert uncited["cited_pages"] == []
    assert uncited["valid_pages"] == []


def test_openai_compatible_native_async_streaming_and_retry(monkeypatch):
    import asyncio

    import httpx
    from langchain_core.messages import HumanMessage

    from src.pipeline import OpenAICompatibleChatModel

    attempts = {"count": 0}

    class _FakeAsyncStreamResponse:
        def __init__(self, status_code: int, lines: list[str]):
            self.status_code = status_code
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def raise_for_status(self):
            if self.status_code >= 400:
                req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
                raise httpx.HTTPStatusError("upstream busy", request=req, response=self)

        async def aiter_lines(self):
            for item in self._lines:
                yield item

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, **kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                return _FakeAsyncStreamResponse(503, [])
            return _FakeAsyncStreamResponse(
                200,
                [
                    'data: {"choices": [{"delta": {"content": "Revenue "}}]}',
                    'data: {"choices": [{"delta": {"content": "$12.5M [Page 1]."}}]}',
                    "data: [DONE]",
                ],
            )

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    model = OpenAICompatibleChatModel(
        model_name="llama3.2",
        base_url="http://localhost:11434/v1",
        max_retries=2,
        retry_backoff_seconds=0.0,
    )

    async def _collect():
        tokens = []
        async for chunk in model._astream([HumanMessage(content="What was revenue?")]):
            tokens.append(chunk.message.content)
        return tokens

    collected = asyncio.run(_collect())
    assert attempts["count"] == 2
    assert "".join(collected) == "Revenue $12.5M [Page 1]."


@pytest.mark.parametrize(
    ("provider", "setting", "before", "after"),
    [
        ("groq", "GROQ_MODEL", "groq-a", "groq-b"),
        ("ollama", "LLM_MODEL", "", "groq-default"),
        ("openai_compatible", "LLM_MODEL", "model-a", "model-b"),
    ],
)
def test_cache_key_tracks_active_model(mock_pipeline, monkeypatch, provider, setting, before, after):
    from src.config import settings

    monkeypatch.setattr(settings, "ENABLE_QUERY_CACHE", True)
    monkeypatch.setattr(settings, "LLM_PROVIDER", provider)
    monkeypatch.setattr(settings, "GROQ_MODEL", "groq-default")
    monkeypatch.setattr(settings, "LLM_MODEL", "other")
    monkeypatch.setattr(settings, setting, before)
    query = "What was total net revenue?"
    key = mock_pipeline._cache_key(query)
    mock_pipeline.store_cached_answer(query, {"answer": "first"})
    assert mock_pipeline._cache_key(query) == key
    assert mock_pipeline.get_cached_answer(query) == {"answer": "first", "cached": True}

    monkeypatch.setattr(settings, setting, after)
    assert mock_pipeline.get_cached_answer(query) is None
    assert mock_pipeline._cache_key(query) != key


@pytest.mark.parametrize(
    ("lookup", "threshold"),
    [("total net revenue", 1.0), ("  TOTAL   net revenue ", 1.0), ("What was total net revenue?", 0.9)],
)
def test_cached_answers_respect_model_case(mock_pipeline, monkeypatch, lookup, threshold):
    from src.config import settings

    monkeypatch.setattr(settings, "ENABLE_QUERY_CACHE", True)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "LLM_MODEL", "Model-A")
    mock_pipeline.cache = QueryCache(ttl_seconds=0, semantic_threshold=threshold)
    mock_pipeline.store_cached_answer("total net revenue", {"answer": "first"})

    assert mock_pipeline.get_cached_answer(lookup) == {"answer": "first", "cached": True}
    monkeypatch.setattr(settings, "LLM_MODEL", "model-a")
    assert mock_pipeline.get_cached_answer(lookup) is None


def test_rag_pipeline_chunk_cache_skips_reingestion_and_invalidates(tmp_path, monkeypatch):
    from src.config import settings

    sample_file = tmp_path / "notes.txt"
    sample_file.write_text("Acme Q4 2025 net revenue was $12.5 Million.", encoding="utf-8")

    monkeypatch.setattr(settings, "CHROMA_DB_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "LLM_MODEL", "llama3.2")

    calls = {"load": 0, "chunk": 0}
    from src.ingest import DocumentIngestor

    orig_load = DocumentIngestor.load_documents
    orig_chunk = DocumentIngestor.chunk_documents

    def _spy_load(self, paths):
        calls["load"] += 1
        return orig_load(self, paths)

    def _spy_chunk(self, docs):
        calls["chunk"] += 1
        return orig_chunk(self, docs)

    monkeypatch.setattr(DocumentIngestor, "load_documents", _spy_load)
    monkeypatch.setattr(DocumentIngestor, "chunk_documents", _spy_chunk)
    with patch("src.retriever.HybridRetrieverBuilder") as mock_builder_cls:
        mock_builder_cls.return_value.get_hybrid_reranked_retriever.return_value = MagicMock()

        pipe1 = RAGPipeline(str(sample_file))
        assert calls == {"load": 1, "chunk": 1}

        pipe2 = RAGPipeline(str(sample_file))
        assert calls == {"load": 1, "chunk": 1}
        assert len(pipe2.chunks) == len(pipe1.chunks)
        assert pipe2.doc_id == pipe1.doc_id

        monkeypatch.setattr(settings, "CHUNK_SIZE", settings.CHUNK_SIZE + 50)
        RAGPipeline(str(sample_file))
        assert calls == {"load": 2, "chunk": 2}


def test_parallel_subquery_retrieval_and_semantic_cache_and_spans(mock_pipeline):
    # 1. Parallel sub-query fusion preserves hits across clauses
    mock_pipeline.retriever.invoke.side_effect = [
        [Document(page_content="Q4 2025 revenue was $12.5M.", metadata={"source_file": "a.pdf", "page_number": 1})],
        [Document(page_content="FY2026 risk is cloud capacity.", metadata={"source_file": "a.pdf", "page_number": 2})],
    ]
    hits = mock_pipeline.retrieve_chunks("What was Q4 2025 revenue? What is FY2026 risk?")
    assert len(hits) == 2

    # 2. Semantic cache matches paraphrased phrasing safely but rejects numeric changes
    cache = QueryCache(max_size=8, semantic_threshold=0.6)
    cache.set("doc_1", "total net revenue recorded Q4 2025", {"answer": "$12.5M", "sources": []})
    assert cache.get("doc_1", "recorded total net revenue in Q4 2025?") is not None
    assert cache.get("doc_1", "total net revenue recorded Q4 2024") is None

    # 3. verify_answer_citations attaches evidence_spans when sources have matching excerpts
    sources = [
        {
            "file": "report.pdf",
            "page": 1,
            "text": "Acme Corporation expanded cloud regions. Total net revenue reached $12.5 Million in Q4 2025.",
        }
    ]
    verified = verify_answer_citations("Total net revenue reached $12.5 Million in Q4 2025 [Page 1].", sources)
    assert verified["grounded"] is True
    assert verified["evidence_spans"][0]["page"] == 1
    assert "$12.5 Million" in verified["evidence_spans"][0]["quote"]


def test_qa_prompt_assembly_with_empty_and_nonempty_sources(mock_pipeline):
    from src.prompts import QA_SYSTEM_PROMPT

    empty_context = mock_pipeline._format_docs([])
    assert empty_context == ""

    empty_prompt = QA_SYSTEM_PROMPT.format(context=empty_context, question="What was Q4 revenue?")
    assert "I cannot find sufficient information in the document to answer this question." in empty_prompt
    assert "<document_evidence>\n\n</document_evidence>" in empty_prompt
    assert "Question: What was Q4 revenue?" in empty_prompt
    assert "[Page " not in empty_prompt.split("<document_evidence>")[1]

    docs = [
        Document(
            page_content="Q4 revenue reached $12.5M.",
            metadata={"source_file": "report.pdf", "page_number": 2},
        )
    ]
    populated_context = mock_pipeline._format_docs(docs)
    populated_prompt = QA_SYSTEM_PROMPT.format(context=populated_context, question="What was Q4 revenue?")
    assert "[Page 2 - report.pdf]" in populated_prompt
    assert "Q4 revenue reached $12.5M." in populated_prompt
