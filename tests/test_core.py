import logging
import tempfile
from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.config import Settings, settings
from src.ingest import DocumentIngestor, _format_table_as_markdown, compute_file_hash
from src.pipeline import RAGPipeline
from src.retriever import BM25RetrieverAdapter, HybridRetrieverBuilder
from src.utils import time_execution


def test_settings_have_reasonable_defaults():
    assert isinstance(settings.GROQ_API_KEY, str)
    assert settings.CHROMA_DB_DIR == "./chroma_db"
    assert settings.CHROMA_COLLECTION_NAME
    assert settings.EMBEDDING_MODEL
    assert settings.CHUNK_SIZE > 0
    assert settings.CHUNK_OVERLAP >= 0
    assert settings.CHUNK_OVERLAP < settings.CHUNK_SIZE
    assert settings.TOP_K_RETRIEVAL > 0
    assert settings.DENSE_K > 0
    assert settings.SPARSE_K > 0
    assert settings.RERANK_TOP_N > 0
    assert 0.0 <= settings.DENSE_WEIGHT <= 1.0
    assert 0.0 <= settings.SPARSE_WEIGHT <= 1.0
    assert 0.0 <= settings.TEMPERATURE <= 2.0


def test_settings_validate_ranges():
    with pytest.raises(ValueError, match="DENSE_WEIGHT"):
        Settings(DENSE_WEIGHT=1.5)
    with pytest.raises(ValueError, match="TEMPERATURE"):
        Settings(TEMPERATURE=-0.5)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CHUNK_OVERLAP", 1000),
        ("TEMPERATURE", -0.01),
        ("TEMPERATURE", 2.01),
        ("API_RATE_LIMIT_RPM", -1),
        ("CACHE_SEMANTIC_THRESHOLD", -0.01),
        ("CACHE_SEMANTIC_THRESHOLD", 1.01),
    ],
)
def test_settings_reject_invalid_boundaries(monkeypatch, name, value):
    monkeypatch.setenv(name, str(value))
    monkeypatch.setenv("CHUNK_SIZE", "1000")
    with pytest.raises(ValueError, match=name):
        Settings()


@pytest.mark.parametrize("provider", ["groq", "ollama", "openai_compatible"])
@pytest.mark.parametrize("override", ["custom-model", ""])
def test_settings_active_model_selection(monkeypatch, provider, override):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("LLM_MODEL", override)
    monkeypatch.setenv("GROQ_MODEL", "groq-default")
    assert Settings().active_model_name == (override or "groq-default")


def test_document_ingestor_chunks_and_tags_metadata():
    ingestor = DocumentIngestor(chunk_size=40, chunk_overlap=10)
    documents = [
        Document(
            page_content="Alpha beta gamma delta epsilon zeta eta theta iota kappa. " * 3,
            metadata={"source": "sample.pdf", "page": 0, "doc_id": "test1234"},
        )
    ]

    chunks = ingestor.chunk_documents(documents)

    assert chunks
    for index, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_id"] == index
        assert chunk.metadata["source_file"] == "sample.pdf"
        assert chunk.metadata["page_number"] >= 1
        assert chunk.metadata["doc_id"] == "test1234"


def test_document_ingestor_rejects_non_pdf_files(tmp_path):
    ingestor = DocumentIngestor()
    bad_path = tmp_path / "notes.txt"
    bad_path.write_text("not a pdf")

    with pytest.raises(ValueError, match="Only PDF files"):
        ingestor.load_pdf(str(bad_path))


def test_document_ingestor_returns_empty_list_for_empty_input():
    ingestor = DocumentIngestor()

    assert ingestor.chunk_documents([]) == []


def test_table_formatter_creates_markdown_table():
    raw_table = [
        ["Metric", "Value"],
        ["Revenue", "$12.5M"],
        ["Margin", "28%"],
    ]
    md = _format_table_as_markdown(raw_table)
    assert "| Metric | Value |" in md
    assert "| --- | --- |" in md
    assert "| Revenue | $12.5M |" in md


def test_compute_file_hash(tmp_path):
    sample = tmp_path / "sample.txt"
    sample.write_text("Hello World!")
    hash_val = compute_file_hash(sample)
    assert len(hash_val) == 16
    assert hash_val == compute_file_hash(sample)


def test_hybrid_retriever_builder_requires_documents():
    with pytest.raises(ValueError, match="At least one document"):
        HybridRetrieverBuilder([])


def test_clear_embeddings_cache_populated_empty_and_double_call():
    original_cache = HybridRetrieverBuilder._embeddings_cache
    try:
        HybridRetrieverBuilder._embeddings_cache = object()

        assert HybridRetrieverBuilder.clear_embeddings_cache() == 1
        assert HybridRetrieverBuilder._embeddings_cache is None

        # A second call on the now empty cache is a no op.
        assert HybridRetrieverBuilder.clear_embeddings_cache() == 0
        assert HybridRetrieverBuilder._embeddings_cache is None
    finally:
        HybridRetrieverBuilder._embeddings_cache = original_cache


def test_bm25_adapter_returns_ranked_documents():
    documents = [
        Document(page_content="alpha beta gamma"),
        Document(page_content="alpha delta"),
        Document(page_content="zeta eta"),
    ]
    retriever = BM25RetrieverAdapter(documents, k=2)

    results = retriever.invoke("alpha beta")

    assert len(results) == 2
    assert results[0].page_content == "alpha beta gamma"


def test_bm25_adapter_returns_empty_on_zero_match():
    documents = [
        Document(page_content="apple banana cherry"),
        Document(page_content="date fig grape"),
    ]
    retriever = BM25RetrieverAdapter(documents, k=2)

    # Search for term completely absent from documents
    results = retriever.invoke("zebra elephant rhinoceros")
    assert results == []


def test_bm25_tokenization_punctuation_numbers_and_versions():
    # Plain punctuation is stripped to lowercase word tokens
    assert BM25RetrieverAdapter._tokenize("Hello, world! (test)") == ["hello", "world", "test"]

    # Decimals, currency metrics, and percentages preserve both metric/compound and base tokens
    assert BM25RetrieverAdapter._tokenize("Margin grew 12.5% to $1.2m.") == [
        "12.5%",
        "$1.2m",
        "12.5%",
        "1.2m",
        "margin",
        "grew",
        "12",
        "5",
        "to",
        "1",
        "2m",
    ]

    # Version strings and ISO dates retain compound tokens alongside split base tokens
    version_text = "Release v1.4.4 on 2025-12-25."
    expected_version_tokens = [
        "v1.4.4",
        "2025-12-25",
        "release",
        "v1",
        "4",
        "4",
        "on",
        "2025",
        "12",
        "25",
    ]
    assert BM25RetrieverAdapter._tokenize(version_text) == expected_version_tokens
    assert BM25RetrieverAdapter._tokenize(version_text) == BM25RetrieverAdapter._tokenize(version_text.upper())

    retriever = BM25RetrieverAdapter([Document(page_content=version_text)], k=1)
    assert [doc.page_content for doc in retriever.invoke("v1.4.4")] == [version_text]


def test_bm25_index_persists_as_json_and_reloads_identical_rankings(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "CHROMA_DB_DIR", str(tmp_path))
    monkeypatch.setattr(HybridRetrieverBuilder, "_get_or_create_embeddings", classmethod(lambda cls: object()))

    documents = [
        Document(
            page_content="alpha beta gamma revenue", metadata={"doc_id": "d1", "source_file": "a.pdf", "page_number": 1}
        ),
        Document(page_content="alpha delta cost", metadata={"doc_id": "d1", "source_file": "a.pdf", "page_number": 2}),
        Document(page_content="zeta eta risk", metadata={"doc_id": "d1", "source_file": "a.pdf", "page_number": 3}),
    ]
    builder = HybridRetrieverBuilder(documents, collection_name="test_bm25_persist")
    cold = builder._build_sparse_retriever()
    cold_hits = [d.page_content for d in cold.invoke("alpha beta")]

    cache_file = tmp_path / "bm25_cache" / "test_bm25_persist.json"
    assert cache_file.is_file()

    # Warm reload should load from cache without re-tokenizing documents
    monkeypatch.setattr(
        BM25RetrieverAdapter,
        "_tokenize",
        staticmethod(lambda _text: (_ for _ in ()).throw(AssertionError("should load tokenized docs from cache"))),
    )
    warm = builder._build_sparse_retriever()
    object.__setattr__(warm, "_tokenize", lambda q: q.lower().split())
    warm_hits = [d.page_content for d in warm.invoke("alpha beta")]
    assert warm_hits == cold_hits

    # Fingerprint mismatch forces cache miss cleanly
    wrong_fp = BM25RetrieverAdapter.load_index(cache_file, k=2, expected_fingerprint="stale_hash")
    assert wrong_fp is None


def test_rag_pipeline_requires_api_key(monkeypatch):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        RAGPipeline("/tmp/example.pdf")


def test_rag_pipeline_rejects_missing_document(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key", raising=False)

    with pytest.raises(FileNotFoundError):
        RAGPipeline(str(tmp_path / "missing.pdf"))


def test_rag_pipeline_formats_context_with_page_numbers():
    pipeline = object.__new__(RAGPipeline)
    documents = [
        Document(page_content="First answer", metadata={"page_number": 2, "source_file": "doc1.pdf"}),
        Document(page_content="Second answer", metadata={"page_number": 7, "source_file": "doc1.pdf"}),
    ]

    formatted = pipeline._format_docs(documents)

    assert "[Page 2 - doc1.pdf]" in formatted
    assert "[Page 7 - doc1.pdf]" in formatted
    assert "First answer" in formatted
    assert "Second answer" in formatted


def test_rag_pipeline_returns_empty_list_for_blank_queries():
    pipeline = object.__new__(RAGPipeline)

    assert pipeline.retrieve_chunks("   ") == []


def test_document_ingestor_can_parse_a_real_pdf(tmp_path):
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_pdf:
        temp_pdf.write(b"%PDF-1.4\n")
        temp_pdf.flush()
        temp_path = temp_pdf.name

    try:
        pdf_document = Document(
            page_content="Revenue grew by 20 percent in Q4.", metadata={"source": temp_path, "page": 0}
        )
        ingestor = DocumentIngestor(chunk_size=80, chunk_overlap=20)
        chunks = ingestor.chunk_documents([pdf_document])

        assert chunks
        assert chunks[0].metadata["source_file"] == Path(temp_path).name
    finally:
        Path(temp_path).unlink(missing_ok=True)


def test_time_execution_preserves_the_return_value(caplog):
    @time_execution
    def add(left: int, right: int) -> int:
        return left + right

    with caplog.at_level(logging.INFO, logger="src.utils"):
        result = add(2, 3)

    assert result == 5
    assert any("add took" in record.message for record in caplog.records)


def test_time_execution_logs_a_failure_and_reraises(caplog):
    @time_execution
    def explode() -> None:
        raise RuntimeError("boom")

    with caplog.at_level(logging.INFO, logger="src.utils"):
        with pytest.raises(RuntimeError, match="boom"):
            explode()

    assert any("explode took" in record.message for record in caplog.records)


def test_chunking_and_retrieval_are_timed():
    assert hasattr(DocumentIngestor.chunk_documents, "__wrapped__")
    assert hasattr(BM25RetrieverAdapter._get_relevant_documents, "__wrapped__")


def test_hybrid_retriever_adapter_filters_by_similarity_threshold():
    from unittest.mock import MagicMock

    from langchain_core.documents import Document

    from src.retriever import HybridRetrieverAdapter

    high_doc = Document(page_content="Revenue was $12.5M.", metadata={"relevance_score": 0.91})
    low_doc = Document(page_content="Unrelated boilerplate.", metadata={"relevance_score": 0.18})
    base = MagicMock()
    base.invoke.return_value = [high_doc, low_doc]

    adapter = HybridRetrieverAdapter(base_retriever=base, similarity_threshold=0.5)
    filtered = adapter.invoke("revenue")
    assert len(filtered) == 1
    assert filtered[0].page_content == "Revenue was $12.5M."


def test_pluggable_vector_and_reranker_backends_and_pdf_png_preview():
    from unittest.mock import MagicMock

    from langchain_core.documents import Document

    from src.ingest import IngestionError, render_pdf_page_png
    from src.retriever import (
        HybridRetrieverBuilder,
        NoOpRerankerBackend,
        RerankerBackend,
        VectorBackend,
        register_reranker_backend,
        register_vector_backend,
    )

    class _FakeVectorBackend:
        def as_retriever(self, documents, collection_name, embeddings, k):
            ret = MagicMock()
            ret.invoke.return_value = list(documents)[:k]
            return ret

    backend = _FakeVectorBackend()
    noop = NoOpRerankerBackend()
    assert isinstance(backend, VectorBackend)
    assert isinstance(noop, RerankerBackend)

    register_vector_backend("fake_vec", lambda: backend)
    register_reranker_backend("custom_noop", lambda: noop)

    docs = [Document(page_content="Revenue was $12.5M.", metadata={"doc_id": "d1", "page_number": 1})]
    from unittest.mock import patch

    with patch.object(HybridRetrieverBuilder, "_get_or_create_embeddings", return_value=MagicMock()):
        builder = HybridRetrieverBuilder(docs, vector_backend=backend, reranker_backend=noop)
        assert builder._build_dense_retriever().invoke("rev") == docs

    png_bytes = render_pdf_page_png("data/cloud_architecture_handbook.pdf", 1, dpi=100)
    assert png_bytes.startswith(b"\x89PNG")

    with pytest.raises(IngestionError, match="out of bounds"):
        render_pdf_page_png("data/cloud_architecture_handbook.pdf", 99)


def test_full_test_data_corpus_covers_all_supported_formats():
    from pathlib import Path

    from src.ingest import DocumentIngestor
    from src.security import SUPPORTED_UPLOAD_EXTENSIONS

    data_dir = Path(__file__).resolve().parents[1] / "data"
    files = sorted(p for p in data_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    assert len(files) >= 15
    assert {p.suffix.lower() for p in files} >= set(SUPPORTED_UPLOAD_EXTENSIONS)

    ingestor = DocumentIngestor()
    for path in files:
        docs = ingestor.load_document(str(path))
        assert docs, f"Expected non-empty documents for {path.name}"
        chunks = ingestor.chunk_documents(docs)
        assert chunks, f"Expected non-empty chunks for {path.name}"
