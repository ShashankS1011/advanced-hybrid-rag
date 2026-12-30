"""MMR diversity selection: the algorithm, the retriever, the pipeline, and the API."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import src.api as api_module
from src.config import Settings, settings
from src.pipeline import QueryCache, RAGPipeline
from src.retriever import HybridFlashrankRetriever, select_with_mmr

REPEATED = "Quarterly revenue reached 12.5 million dollars, driven by enterprise software subscriptions."

# Three near copies of one passage score highest, and two other files hold different evidence.
PASSAGES = [
    ("report.pdf", REPEATED, 0.95),
    ("report.pdf", REPEATED + " Unaudited.", 0.94),
    ("report.pdf", REPEATED + " See appendix.", 0.93),
    ("cloud.pdf", "Cloud hosting income grew because regional customers migrated their databases.", 0.80),
    ("audit.pdf", "Auditors confirmed how licence fees are recognised over each contract term.", 0.75),
]


def _retriever(top_n=3, similarity_threshold=0.0):
    ensemble = MagicMock()
    ensemble.invoke.side_effect = lambda query: [
        Document(page_content=text, metadata={"source_file": name, "relevance_score": score, "page_number": 1})
        for name, text, score in PASSAGES
    ]
    compressor = MagicMock()
    compressor.compress_documents.side_effect = lambda docs, query: docs
    return HybridFlashrankRetriever(
        base_retriever=ensemble,
        base_compressor=compressor,
        top_n=top_n,
        rerank_weight=1.0,
        similarity_threshold=similarity_threshold,
    )


def _pipeline(retriever=None):
    pipe = object.__new__(RAGPipeline)
    pipe.retriever = retriever or _retriever()
    pipe.doc_id = "mmr-doc"
    pipe.cache = QueryCache()
    return pipe


def _files(docs):
    return [doc.metadata["source_file"] for doc in docs]


@pytest.fixture(autouse=True)
def _top_three(monkeypatch):
    monkeypatch.setattr(settings, "RERANK_TOP_N", 3)
    monkeypatch.setattr(settings, "MMR_DIVERSITY_WEIGHT", 0.0)


def test_select_with_mmr_matches_hand_computed_scores():
    a = Document(page_content="alpha beta gamma delta")
    b = Document(page_content="alpha beta gamma omega")  # shares 3 of 5 distinct words with a
    c = Document(page_content="one two three four")
    scored = [(0.9, a), (0.8, b), (0.5, c)]

    # After a, b is worth (1 - w) * 0.8 - w * 0.6 and c is worth (1 - w) * 0.5, which are equal at w = 1/3.
    assert select_with_mmr(scored, 3, 0.32) == [a, b, c]
    assert select_with_mmr(scored, 3, 0.35) == [a, c, b]


def test_select_with_mmr_compares_with_every_selected_document():
    a = Document(page_content="alpha beta gamma delta")
    b = Document(page_content="one two three four")
    copy_of_a = Document(page_content="alpha beta gamma delta")
    c = Document(page_content="red green blue black")
    # b is picked between a and its copy, which must still count as a repeat of a.
    assert select_with_mmr([(0.9, a), (0.8, b), (0.7, copy_of_a), (0.4, c)], 3, 0.5) == [a, b, c]


@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
def test_select_with_mmr_handles_empty_text_and_short_pools(weight):
    docs = [Document(page_content=""), Document(page_content="--")]
    assert select_with_mmr([(0.5, docs[0]), (0.4, docs[1])], 5, weight) == docs
    assert select_with_mmr([], 3, weight) == []


def test_diversity_returns_more_distinct_sources():
    retriever = _retriever()
    assert _files(retriever.invoke("revenue")) == ["report.pdf"] * 3
    assert _files(retriever.invoke("revenue", diversity_weight=0.3)) == ["report.pdf", "cloud.pdf", "audit.pdf"]


def test_diversity_does_not_bring_back_chunks_below_the_threshold():
    docs = _retriever(similarity_threshold=0.78).invoke("revenue", diversity_weight=0.3)
    assert "audit.pdf" not in _files(docs)


def test_pipeline_uses_the_setting_and_a_request_overrides_it(monkeypatch):
    pipe = _pipeline()
    pipe.retrieve_chunks("revenue")
    assert pipe.last_retrieval_meta["diversity_weight"] == 0.0

    monkeypatch.setattr(settings, "MMR_DIVERSITY_WEIGHT", 0.3)
    assert len(set(_files(pipe.retrieve_chunks("revenue")))) == 3
    assert pipe.last_retrieval_meta["diversity_weight"] == 0.3

    assert set(_files(pipe.retrieve_chunks("revenue", diversity_weight=0.0))) == {"report.pdf"}
    assert pipe.last_retrieval_meta["diversity_weight"] == 0.0


@pytest.mark.parametrize(
    "question",
    [
        "What was the revenue? What was the margin?",  # same adaptive weights, so searched in parallel
        "What was the revenue? What drove the growth?",  # different weights, so searched one after the other
    ],
)
def test_pipeline_applies_diversity_to_each_sub_query(question):
    docs = _pipeline().retrieve_chunks(question, diversity_weight=0.3)
    assert len(set(_files(docs))) == 3


def test_diversity_is_reported_as_zero_without_the_reranking_retriever():
    fallback = MagicMock()
    fallback.invoke.return_value = [Document(page_content="text", metadata={})]
    pipe = _pipeline(fallback)
    pipe.retrieve_chunks("revenue", diversity_weight=0.3)
    fallback.invoke.assert_called_once_with("revenue")
    assert pipe.last_retrieval_meta["diversity_weight"] == 0.0


def test_cached_answers_are_kept_apart_by_diversity_weight(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_QUERY_CACHE", True)
    pipe = _pipeline()
    pipe.store_cached_answer("total revenue reported", {"answer": "by relevance"})
    assert pipe.get_cached_answer("total revenue reported", diversity_weight=0.3) is None

    pipe.store_cached_answer("total revenue reported", {"answer": "diverse"}, diversity_weight=0.3)
    assert pipe.get_cached_answer("total revenue reported", diversity_weight=0.3)["answer"] == "diverse"
    assert pipe.get_cached_answer("total revenue reported")["answer"] == "by relevance"


@pytest.mark.parametrize("value", ["-0.1", "1.1", "nan"])
def test_settings_reject_a_weight_outside_the_range(monkeypatch, value):
    monkeypatch.setenv("MMR_DIVERSITY_WEIGHT", value)
    with pytest.raises(ValueError, match="MMR_DIVERSITY_WEIGHT"):
        Settings()


@pytest.mark.parametrize("endpoint", ["/query", "/stream", "/compare"])
def test_api_passes_the_weight_to_retrieval(monkeypatch, endpoint):
    monkeypatch.setattr(settings, "API_AUTH_TOKEN", "")
    monkeypatch.setattr(settings, "ENABLE_QUERY_CACHE", False)
    pipe = _pipeline()
    pipe._build_llm = pipe._get_active_llm = lambda **_: lambda _prompt: "Revenue grew [Page 1]."
    body = {"question": "What was the revenue?", "doc_id": "mmr-doc", "diversity_weight": 0.3}
    if endpoint == "/compare":
        body["targets"] = [{"provider": "ollama", "model": "llama3.2"}]

    with patch.dict(api_module._PIPELINE_REGISTRY, {"mmr-doc": pipe}):
        client = TestClient(api_module.app)
        response = client.post(endpoint, json=body)
        assert response.status_code == 200
        assert '"diversity_weight":0.3' in response.text.replace(" ", "")
        assert "audit.pdf" in response.text

        assert client.post(endpoint, json={**body, "diversity_weight": 1.5}).status_code == 422
