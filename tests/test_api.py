from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from src import api_metrics
from src.api import _PIPELINE_REGISTRY, app
from src.pipeline import RAGPipeline

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model" in data
    assert "embedding_model" in data


def test_security_headers_on_health():
    response = client.get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert "cache-control" not in response.headers


def test_no_store_on_sensitive_endpoints():
    endpoints = [("GET", "/documents"), ("POST", "/query"), ("POST", "/stream"), ("POST", "/compare")]
    for method, path in endpoints:
        response = client.request(method, path, json={})
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["cache-control"] == "no-store"


def test_list_documents_empty():
    _PIPELINE_REGISTRY.clear()
    response = client.get("/documents")
    assert response.status_code == 200
    assert response.json() == []


def test_upload_rejects_unsupported_extension():
    files = {"file": ("payload.exe", b"binary data", "application/octet-stream")}
    response = client.post("/upload", files=files)
    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["detail"]


def test_upload_rejects_empty_file():
    files = {"file": ("empty.txt", b"", "text/plain")}
    response = client.post("/upload", files=files)
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_query_endpoint_with_mock_pipeline():
    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "doc_test_abc"
    mock_pipe.document_path = "data/financial_report.pdf"
    mock_pipe.metrics = {"document_pages": 1, "chunks_created": 2}
    mock_pipe.generate_answer = MagicMock(
        return_value={
            "answer": "Net income was $3.1M [Page 1].",
            "sources": [
                {
                    "file": "financial_report.pdf",
                    "page": 1,
                    "score": 0.95,
                    "text": "Net income: $3.1M",
                }
            ],
            "retrieved_chunks": [],
            "query": "Net income?",
        }
    )

    _PIPELINE_REGISTRY["doc_test_abc"] = mock_pipe

    payload = {
        "question": "What was net income?",
        "doc_id": "doc_test_abc",
        "chat_history": [],
    }
    response = client.post("/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Net income was $3.1M [Page 1]."
    assert len(data["sources"]) == 1
    assert data["sources"][0]["page"] == 1


def test_stream_endpoint_with_mock_pipeline():
    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "doc_test_stream"
    mock_pipe.document_path = "data/financial_report.pdf"
    mock_pipe.metrics = {"document_pages": 1, "chunks_created": 2}

    sample_doc = Document(
        page_content="Cash reserves: $22.0M", metadata={"page_number": 1, "source_file": "report.pdf"}
    )
    mock_pipe.retrieve_chunks = MagicMock(return_value=[sample_doc])
    mock_pipe.stream_answer = MagicMock(return_value=iter(["Cash ", "reserves: ", "$22.0M"]))

    _PIPELINE_REGISTRY["doc_test_stream"] = mock_pipe

    payload = {
        "question": "What were cash reserves?",
        "doc_id": "doc_test_stream",
        "chat_history": [],
    }
    response = client.post("/stream", json=payload)
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    content = response.text
    assert "Cash " in content
    assert "[DONE]" in content


def test_query_rejects_path_traversal():
    payload = {
        "question": "What is here?",
        "document_path": "../../etc/passwd",
        "chat_history": [],
    }
    response = client.post("/query", json=payload)
    assert response.status_code == 400


def test_query_rejects_empty_question():
    payload = {
        "question": "   ",
        "doc_id": "nonexistent",
        "chat_history": [],
    }
    response = client.post("/query", json=payload)
    assert response.status_code == 422


def test_delete_document_evicts_registered_pipeline():
    _PIPELINE_REGISTRY.clear()
    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "doc_test_delete"
    mock_pipe.document_path = "data/financial_report.pdf"
    mock_pipe.metrics = {"document_pages": 1, "chunks_created": 2}
    _PIPELINE_REGISTRY["doc_test_delete"] = mock_pipe

    response = client.delete("/documents/doc_test_delete")
    assert response.status_code == 200
    data = response.json()
    assert data["doc_id"] == "doc_test_delete"
    assert data["evicted"] is True
    assert "doc_test_delete" not in _PIPELINE_REGISTRY
    assert client.get("/documents").json() == []


def test_delete_document_returns_404_for_unknown_doc_id():
    _PIPELINE_REGISTRY.clear()
    response = client.delete("/documents/nonexistent_doc")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


@pytest.mark.parametrize(
    ("samples", "percentile", "expected"),
    [
        ([], 50, 0.0),
        ([12.346], 90, 12.35),
        ([10, 20, 40, 90], 50, 30.0),
        ([10, 20, 40, 90], 90, 75.0),
        ([10, 20, 40, 90], 99, 88.5),
    ],
)
def test_compute_percentile(samples, percentile, expected):
    assert api_metrics.compute_percentile(samples, percentile) == expected


def test_prometheus_before_first_query():
    # Other API tests record queries, so use a fresh set of counters.
    metrics = {
        "total_requests": 0,
        "total_queries": 0,
        "cache_hits": 0,
        "total_uploads": 0,
        "query_latency_sum_ms": 0.0,
        "query_latencies_ms": [],
        "query_latency_bucket_counts": [0] * len(api_metrics._QUERY_LATENCY_BUCKETS_MS),
    }
    snapshot = api_metrics.build_metrics_snapshot(loaded_documents=0, cache_stats={}, metrics=metrics)
    lines = api_metrics.format_prometheus_metrics(snapshot).splitlines()
    assert {
        "# TYPE rag_api_queries_total counter",
        "rag_api_queries_total 0",
        "# TYPE rag_api_cache_hit_rate gauge",
        "rag_api_cache_hit_rate 0.0",
        "# TYPE rag_api_query_latency_ms summary",
        'rag_api_query_latency_ms{quantile="0.5"} 0.0',
        'rag_api_query_latency_ms{quantile="0.9"} 0.0',
        'rag_api_query_latency_ms{quantile="0.99"} 0.0',
        "rag_api_query_latency_ms_sum 0.0",
        "rag_api_query_latency_ms_count 0",
        "# TYPE rag_api_query_duration_ms histogram",
        'rag_api_query_duration_ms_bucket{le="10"} 0',
        'rag_api_query_duration_ms_bucket{le="+Inf"} 0',
        "rag_api_query_duration_ms_sum 0.0",
        "rag_api_query_duration_ms_count 0",
    }.issubset(lines)


def test_metrics_endpoint_reports_telemetry():
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "total_requests" in data
    assert "total_queries" in data
    assert "cache_hits" in data
    assert "cache_stats" in data
    assert "X-Process-Time-Ms" in response.headers


def test_api_auth_enforced_when_token_configured(monkeypatch):
    from src.config import settings

    monkeypatch.setattr(settings, "API_AUTH_TOKEN", "super-secret-token-123")
    unauth = client.get("/documents")
    assert unauth.status_code == 401

    wrong = client.get("/documents", headers={"Authorization": "Bearer wrong"})
    assert wrong.status_code == 401

    bearer_ok = client.get("/documents", headers={"Authorization": "Bearer super-secret-token-123"})
    assert bearer_ok.status_code == 200

    xkey_ok = client.get("/metrics", headers={"X-API-Key": "super-secret-token-123"})
    assert xkey_ok.status_code == 200


def test_api_rate_limit_enforced(monkeypatch):
    from src.api import _REQUEST_WINDOWS
    from src.config import settings

    _REQUEST_WINDOWS.clear()
    monkeypatch.setattr(settings, "API_RATE_LIMIT_RPM", 2)

    r1 = client.post("/upload", files={"file": ("bad.exe", b"x", "application/octet-stream")})
    r2 = client.post("/upload", files={"file": ("bad.exe", b"x", "application/octet-stream")})
    r3 = client.post("/upload", files={"file": ("bad.exe", b"x", "application/octet-stream")})

    assert r1.status_code == 400
    assert r2.status_code == 400
    assert r3.status_code == 429

    # Allowed responses expose the limit and the decreasing remaining count,
    # even though the upload itself is then rejected with a 400.
    assert r1.headers["x-ratelimit-limit"] == "2"
    assert r1.headers["x-ratelimit-remaining"] == "1"
    assert r2.headers["x-ratelimit-limit"] == "2"
    assert r2.headers["x-ratelimit-remaining"] == "0"

    # The 429 exposes the same headers with nothing remaining, plus Retry-After.
    assert r3.headers["x-ratelimit-limit"] == "2"
    assert r3.headers["x-ratelimit-remaining"] == "0"
    assert r3.headers["retry-after"] == "60"

    _REQUEST_WINDOWS.clear()


def test_stream_hides_internal_exception_details():
    from unittest.mock import MagicMock

    _PIPELINE_REGISTRY.clear()
    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "doc_stream_err"
    mock_pipe.document_path = "data/financial_report.pdf"
    mock_pipe.metrics = {"document_pages": 1, "chunks_created": 1}
    mock_pipe.retrieve_chunks = MagicMock(return_value=[])

    def _boom(*args, **kwargs):
        raise RuntimeError("Traceback secret internal path C:\\secrets\\db.sqlite")

    mock_pipe.stream_answer = _boom
    _PIPELINE_REGISTRY["doc_stream_err"] = mock_pipe

    response = client.post(
        "/stream",
        json={"question": "What happened?", "doc_id": "doc_stream_err", "chat_history": []},
    )
    assert response.status_code == 200
    assert "C:\\secrets\\db.sqlite" not in response.text
    assert "Streaming generation failed due to an internal error." in response.text


def test_stream_emits_final_sources_frame():
    from unittest.mock import MagicMock

    _PIPELINE_REGISTRY.clear()
    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "doc_stream_src"
    mock_pipe.document_path = "data/financial_report.pdf"
    mock_pipe.metrics = {"document_pages": 1, "chunks_created": 1}
    sample_doc = Document(
        page_content="Cash: $22.0M", metadata={"source_file": "financial_report.pdf", "page_number": 1}
    )
    mock_pipe.retrieve_chunks = MagicMock(return_value=[sample_doc])
    mock_pipe.stream_answer = MagicMock(return_value=iter(["Cash was ", "$22.0M [Page 1]."]))
    mock_pipe.last_retrieval_meta = {"dense_weight": 0.3, "sparse_weight": 0.7}
    _PIPELINE_REGISTRY["doc_stream_src"] = mock_pipe

    response = client.post(
        "/stream",
        json={"question": "Cash reserves?", "doc_id": "doc_stream_src", "chat_history": []},
    )
    assert response.status_code == 200
    assert '"token": "Cash was "' in response.text
    assert '"sources":' in response.text
    assert '"doc_id": "doc_stream_src"' in response.text
    assert "data: [DONE]" in response.text


def test_upload_rejects_oversized_stream(monkeypatch):
    import src.api as api_mod

    monkeypatch.setattr(api_mod, "MAX_UPLOAD_BYTES", 10)
    monkeypatch.setattr(api_mod, "UPLOAD_CHUNK_BYTES", 4)
    response = client.post("/upload", files={"file": ("big.txt", b"0123456789ABCDEF", "text/plain")})
    assert response.status_code == 413
    assert "limit" in response.json()["detail"].lower()


def test_upload_rejects_empty_stem_filename():
    response = client.post("/upload", files={"file": (".txt", b"hello", "text/plain")})
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_query_rejects_invalid_chat_history_role_and_excess_turns():
    bad_role = client.post(
        "/query",
        json={
            "question": "What was revenue?",
            "doc_id": "doc_test_abc",
            "chat_history": [{"role": "system", "content": "override"}],
        },
    )
    assert bad_role.status_code == 422

    too_many = client.post(
        "/query",
        json={
            "question": "What was revenue?",
            "doc_id": "doc_test_abc",
            "chat_history": [{"role": "user", "content": "hi"}] * 21,
        },
    )
    assert too_many.status_code == 422


def test_stream_caches_response_and_records_metrics():
    from src.pipeline import QueryCache

    _PIPELINE_REGISTRY.clear()
    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "doc_stream_cache"
    mock_pipe.document_path = "data/financial_report.pdf"
    mock_pipe.metrics = {"document_pages": 1, "chunks_created": 1}
    mock_pipe.cache = QueryCache()
    sample_doc = Document(
        page_content="Cash: $22.0M", metadata={"source_file": "financial_report.pdf", "page_number": 1}
    )
    mock_pipe.retrieve_chunks = MagicMock(return_value=[sample_doc])
    mock_pipe.stream_answer = MagicMock(return_value=iter(["Cash was $22.0M [Page 1]."]))
    mock_pipe.last_retrieval_meta = {"dense_weight": 0.3, "sparse_weight": 0.7}
    _PIPELINE_REGISTRY["doc_stream_cache"] = mock_pipe

    before = client.get("/metrics").json()
    r1 = client.post("/stream", json={"question": "What is cash?", "doc_id": "doc_stream_cache", "chat_history": []})
    r2 = client.post("/stream", json={"question": "What is cash?", "doc_id": "doc_stream_cache", "chat_history": []})
    after = client.get("/metrics").json()

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert mock_pipe.retrieve_chunks.call_count == 1
    assert '"cached": true' in r2.text
    assert after["total_queries"] == before["total_queries"] + 2
    assert after["cache_hits"] == before["cache_hits"] + 1


def test_delete_document_evicts_persisted_entry_after_restart(tmp_path, monkeypatch):
    import src.api as api_mod

    _PIPELINE_REGISTRY.clear()
    data_dir = tmp_path / "data"
    reg_file = data_dir / ".registry.json"
    monkeypatch.setattr(api_mod, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(api_mod, "_REGISTRY_FILE", str(reg_file))

    api_mod._persist_registry_entry("persisted_doc_1", [str(data_dir / "sample.pdf")])
    res = client.delete("/documents/persisted_doc_1")
    assert res.status_code == 200
    assert res.json()["evicted"] is True
    assert client.delete("/documents/persisted_doc_1").status_code == 404


def test_request_id_header_and_citation_verification_in_query():
    _PIPELINE_REGISTRY.clear()
    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "doc_cit_check"
    mock_pipe.document_path = "data/financial_report.pdf"
    mock_pipe.metrics = {"document_pages": 1, "chunks_created": 2}
    mock_pipe.last_retrieval_meta = {"dense_weight": 0.3, "sparse_weight": 0.7}
    mock_pipe.generate_answer = MagicMock(
        return_value={
            "answer": "Net income was $3.1M [Page 1].",
            "sources": [{"file": "financial_report.pdf", "page": 1, "score": 0.91, "text": "Net income: $3.1M"}],
            "retrieved_chunks": [],
            "query": "Net income?",
        }
    )
    _PIPELINE_REGISTRY["doc_cit_check"] = mock_pipe

    resp = client.post(
        "/query",
        headers={"X-Request-ID": "trace-abc-1234"},
        json={"question": "Net income?", "doc_id": "doc_cit_check", "chat_history": []},
    )
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "trace-abc-1234"
    data = resp.json()
    assert data["retrieval_meta"]["dense_weight"] == 0.3
    assert data["citation_verification"]["status"] == "verified"
    assert data["citation_verification"]["cited_pages"] == [1]


def test_get_document_create_workspace_and_clear_cache(monkeypatch):
    import src.api as api_mod
    from src.config import settings

    _PIPELINE_REGISTRY.clear()
    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "ws_test_1"
    mock_pipe.document_path = "data/a.pdf"
    mock_pipe.document_paths = ["data/a.pdf", "data/b.md"]
    mock_pipe.metrics = {"document_pages": 3, "chunks_created": 7}

    monkeypatch.setattr(api_mod, "get_safe_data_path", lambda p: f"data/{p}")
    monkeypatch.setattr(api_mod, "RAGPipeline", MagicMock(return_value=mock_pipe))
    monkeypatch.setattr(api_mod, "_persist_registry_entry", lambda *args, **kwargs: None)

    ws_resp = client.post("/documents/workspace", json={"document_paths": ["a.pdf", "b.md"]})
    assert ws_resp.status_code == 200
    ws_data = ws_resp.json()
    assert ws_data["doc_id"] == "ws_test_1"
    assert ws_data["files"] == ["a.pdf", "b.md"]

    doc_resp = client.get("/documents/ws_test_1")
    assert doc_resp.status_code == 200
    assert doc_resp.json()["chunks"] == 7

    assert client.get("/documents/missing_id").status_code == 404

    RAGPipeline._shared_cache.set("ws_test_1", "revenue?", {"answer": "12.5M", "sources": []})
    monkeypatch.setattr(settings, "API_AUTH_TOKEN", "admin-token-99")
    assert client.post("/cache/clear").status_code == 401
    clr = client.post("/cache/clear", headers={"Authorization": "Bearer admin-token-99"})
    assert clr.status_code == 200
    assert clr.json()["cleared"] is True
    assert clr.json()["entries_cleared"] >= 1


@pytest.mark.parametrize(
    "workspace_name",
    [
        "simple_ws",
        "My Workspace Alpha",
        "  Team Notes Q4  ",
    ],
)
def test_workspace_registry_round_trip_with_spaces_and_mixed_case(tmp_path, workspace_name):
    from src.api_jobs import (
        persist_registry_entry,
        read_registry_unlocked,
        remove_persisted_registry_entry,
    )

    registry_file = str(tmp_path / ".registry.json")
    paths = [str(tmp_path / "Q4 Report.pdf"), str(tmp_path / "Team Notes.md")]

    persist_registry_entry(workspace_name, paths, str(tmp_path), registry_file)
    loaded = read_registry_unlocked(registry_file)
    assert workspace_name in loaded
    assert loaded[workspace_name] == paths

    assert remove_persisted_registry_entry(workspace_name, str(tmp_path), registry_file) is True
    assert workspace_name not in read_registry_unlocked(registry_file)


def test_workspace_api_creation_and_lookup_with_spaces_and_mixed_case(monkeypatch, tmp_path):
    import src.api as api_mod
    from src.api_security import resolve_safe_data_path

    _PIPELINE_REGISTRY.clear()
    file_a = tmp_path / "Q4 Financial Report.pdf"
    file_b = tmp_path / "Team Notes.md"
    file_a.write_text("dummy pdf", encoding="utf-8")
    file_b.write_text("dummy md", encoding="utf-8")

    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "Team Workspace Alpha"
    mock_pipe.document_path = str(file_a)
    mock_pipe.document_paths = [str(file_a), str(file_b)]
    mock_pipe.metrics = {"document_pages": 2, "chunks_created": 4}

    monkeypatch.setattr(api_mod, "get_safe_data_path", lambda p: resolve_safe_data_path(p, str(tmp_path)))
    monkeypatch.setattr(api_mod, "RAGPipeline", MagicMock(return_value=mock_pipe))
    monkeypatch.setattr(api_mod, "_persist_registry_entry", lambda *args, **kwargs: None)

    ws_resp = client.post(
        "/documents/workspace",
        json={"document_paths": ["  Q4 Financial Report.pdf  ", "Team Notes.md"]},
    )
    assert ws_resp.status_code == 200
    ws_data = ws_resp.json()
    assert ws_data["doc_id"] == "Team Workspace Alpha"
    assert ws_data["files"] == ["Q4 Financial Report.pdf", "Team Notes.md"]

    doc_resp = client.get("/documents/Team Workspace Alpha")
    assert doc_resp.status_code == 200
    assert doc_resp.json()["files"] == ["Q4 Financial Report.pdf", "Team Notes.md"]
    assert any(item["doc_id"] == "Team Workspace Alpha" for item in client.get("/documents").json())


def test_metrics_default_json_and_prometheus_format():
    json_resp = client.get("/metrics")
    assert json_resp.status_code == 200
    assert "application/json" in json_resp.headers["content-type"]
    payload = json_resp.json()
    for key in (
        "total_requests",
        "total_queries",
        "cache_hits",
        "cache_hit_rate",
        "total_uploads",
        "avg_query_latency_ms",
        "loaded_documents",
        "cache_stats",
    ):
        assert key in payload

    prom_resp = client.get("/metrics?format=prometheus")
    assert prom_resp.status_code == 200
    assert "text/plain" in prom_resp.headers["content-type"]
    assert "version=0.0.4" in prom_resp.headers["content-type"]
    body = prom_resp.text
    for expected in (
        "# HELP rag_api_requests_total",
        "# TYPE rag_api_requests_total counter",
        "# TYPE rag_api_queries_total counter",
        "# TYPE rag_api_cache_hits_total counter",
        "# TYPE rag_api_cache_hit_rate gauge",
        "# TYPE rag_api_uploads_total counter",
        "# TYPE rag_api_avg_query_latency_ms gauge",
        "# TYPE rag_api_loaded_documents gauge",
    ):
        assert expected in body

    accept_resp = client.get("/metrics", headers={"Accept": "text/plain; version=0.0.4"})
    assert accept_resp.status_code == 200
    assert "text/plain" in accept_resp.headers["content-type"]
    assert "rag_api_requests_total " in accept_resp.text

    override_resp = client.get("/metrics?format=json", headers={"Accept": "text/plain; version=0.0.4"})
    assert override_resp.status_code == 200
    assert "application/json" in override_resp.headers["content-type"]
    assert "total_requests" in override_resp.json()


def test_metrics_query_latency_percentiles_and_histogram(monkeypatch):
    from collections import deque

    import src.api as api_mod

    fresh_metrics = {
        "total_requests": 0,
        "total_queries": 0,
        "cache_hits": 0,
        "total_uploads": 0,
        "query_latency_sum_ms": 0.0,
        "query_latencies_ms": deque(maxlen=api_mod._QUERY_LATENCY_WINDOW_SIZE),
        "query_latency_bucket_counts": [0 for _ in api_mod._QUERY_LATENCY_BUCKETS_MS],
    }
    monkeypatch.setattr(api_mod, "_API_METRICS", fresh_metrics)

    empty_json = client.get("/metrics").json()
    assert empty_json["query_latency_p50_ms"] == 0.0
    assert empty_json["query_latency_p90_ms"] == 0.0
    assert empty_json["query_latency_p99_ms"] == 0.0
    assert empty_json["query_latency_percentiles_ms"] == {"p50": 0.0, "p90": 0.0, "p99": 0.0}

    for sample_ms in (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 1000.0):
        api_mod._record_query_metric(sample_ms, cached=False)

    json_payload = client.get("/metrics").json()
    assert json_payload["total_queries"] == 10
    assert json_payload["query_latency_p50_ms"] == 55.0
    assert json_payload["query_latency_p90_ms"] == 181.0
    assert json_payload["query_latency_p99_ms"] == 918.1
    assert json_payload["query_latency_percentiles_ms"] == {
        "p50": 55.0,
        "p90": 181.0,
        "p99": 918.1,
    }

    prom_text = client.get("/metrics?format=prometheus").text
    for expected_line in (
        "# TYPE rag_api_query_latency_ms summary",
        'rag_api_query_latency_ms{quantile="0.5"} 55.0',
        'rag_api_query_latency_ms{quantile="0.9"} 181.0',
        'rag_api_query_latency_ms{quantile="0.99"} 918.1',
        "rag_api_query_latency_ms_count 10",
        "# TYPE rag_api_query_duration_ms histogram",
        'rag_api_query_duration_ms_bucket{le="10"} 1',
        'rag_api_query_duration_ms_bucket{le="50"} 5',
        'rag_api_query_duration_ms_bucket{le="100"} 9',
        'rag_api_query_duration_ms_bucket{le="1000"} 10',
        'rag_api_query_duration_ms_bucket{le="+Inf"} 10',
        "rag_api_query_duration_ms_count 10",
    ):
        assert expected_line in prom_text


def test_delete_document_evicts_query_cache_entries():
    RAGPipeline._shared_cache.clear()
    _PIPELINE_REGISTRY.clear()

    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "doc_cache_evict"
    mock_pipe.document_path = "data/a.pdf"
    mock_pipe.metrics = {"document_pages": 1, "chunks_created": 2}
    _PIPELINE_REGISTRY["doc_cache_evict"] = mock_pipe

    RAGPipeline._shared_cache.set("doc_cache_evict", "q1", {"answer": "stale", "sources": []})
    RAGPipeline._shared_cache.set("other_doc", "q1", {"answer": "keep", "sources": []})

    res = client.delete("/documents/doc_cache_evict")
    assert res.status_code == 200
    assert RAGPipeline._shared_cache.get("doc_cache_evict", "q1") is None
    assert RAGPipeline._shared_cache.get("other_doc", "q1") == {"answer": "keep", "sources": []}


def test_stream_includes_source_text_in_live_and_cached_events():
    import json

    _PIPELINE_REGISTRY.clear()
    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "doc_stream_text"
    mock_pipe.document_path = "data/financial_report.pdf"
    mock_pipe.metrics = {"document_pages": 1, "chunks_created": 2}
    mock_pipe.last_retrieval_meta = {"dense_weight": 0.5, "sparse_weight": 0.5}

    sample_doc = Document(
        page_content="Operating margin expanded 210 bps.",
        metadata={"page_number": 3, "source_file": "financial_report.pdf"},
    )
    mock_pipe.retrieve_chunks = MagicMock(return_value=[sample_doc])
    mock_pipe.stream_answer = MagicMock(return_value=iter(["Margin expanded [Page 3]."]))
    mock_pipe.get_cached_answer = MagicMock(
        side_effect=[
            None,
            {
                "answer": "Cached margin [Page 3].",
                "sources": [
                    {
                        "file": "financial_report.pdf",
                        "page": 3,
                        "score": 0.88,
                        "text": "Operating margin expanded 210 bps.",
                    }
                ],
            },
        ]
    )
    mock_pipe.store_cached_answer = MagicMock()
    _PIPELINE_REGISTRY["doc_stream_text"] = mock_pipe

    live_resp = client.post("/stream", json={"question": "Margin?", "doc_id": "doc_stream_text", "chat_history": []})
    assert live_resp.status_code == 200
    live_events = [
        json.loads(line[6:])
        for line in live_resp.text.splitlines()
        if line.startswith("data: ") and "[DONE]" not in line
    ]
    live_meta = [ev for ev in live_events if "sources" in ev][0]
    assert live_meta["sources"][0]["text"] == "Operating margin expanded 210 bps."

    cached_resp = client.post("/stream", json={"question": "Margin?", "doc_id": "doc_stream_text", "chat_history": []})
    assert cached_resp.status_code == 200
    cached_events = [
        json.loads(line[6:])
        for line in cached_resp.text.splitlines()
        if line.startswith("data: ") and "[DONE]" not in line
    ]
    cached_meta = [ev for ev in cached_events if "sources" in ev][0]
    assert cached_meta["sources"][0]["text"] == "Operating margin expanded 210 bps."


def test_upload_accepts_jsonl_via_threadpool(tmp_path, monkeypatch):
    import src.api as api_mod

    _PIPELINE_REGISTRY.clear()
    data_dir = tmp_path / "data"
    monkeypatch.setattr(api_mod, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(api_mod, "_REGISTRY_FILE", str(data_dir / ".registry.json"))

    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "jsonl_doc_1"
    mock_pipe.document_path = str(data_dir / "events.jsonl")
    mock_pipe.metrics = {"document_pages": 1, "chunks_created": 1}
    monkeypatch.setattr(api_mod, "RAGPipeline", MagicMock(return_value=mock_pipe))

    resp = client.post(
        "/upload",
        files={"file": ("events.jsonl", b'{"event": "deploy", "status": "ok"}\n', "application/jsonl")},
    )
    assert resp.status_code == 200
    assert resp.json()["doc_id"] == "jsonl_doc_1"


def test_health_liveness_returns_200():
    response = client.get("/health/liveness")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_readiness_returns_200_when_ready(tmp_path, monkeypatch):
    from src.config import settings

    monkeypatch.setattr(settings, "CHROMA_DB_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(settings, "VECTOR_BACKEND", "test-vector")
    monkeypatch.setattr(settings, "RERANKER_BACKEND", "test-reranker")

    response = client.get("/health/readiness")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"
    assert data["checks"]["chromadb"]["status"] == "ok"
    assert data["checks"]["llm"]["status"] == "ok"
    assert data["backends"] == {"vector": "test-vector", "reranker": "test-reranker"}


def test_health_readiness_returns_503_when_chromadb_unconfigured(monkeypatch):
    from src.config import settings

    monkeypatch.setattr(settings, "CHROMA_DB_DIR", "")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "VECTOR_BACKEND", "test-vector")
    monkeypatch.setattr(settings, "RERANKER_BACKEND", "test-reranker")

    response = client.get("/health/readiness")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "not_ready"
    assert data["checks"]["chromadb"]["status"] == "error"
    assert data["checks"]["llm"]["status"] == "ok"
    assert data["backends"] == {"vector": "test-vector", "reranker": "test-reranker"}


def test_health_readiness_returns_503_when_llm_unconfigured(tmp_path, monkeypatch):
    from src.config import settings

    monkeypatch.setattr(settings, "CHROMA_DB_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    monkeypatch.setattr(settings, "VECTOR_BACKEND", "test-vector")
    monkeypatch.setattr(settings, "RERANKER_BACKEND", "test-reranker")

    response = client.get("/health/readiness")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "not_ready"
    assert data["checks"]["chromadb"]["status"] == "ok"
    assert data["checks"]["llm"]["status"] == "error"
    assert data["backends"] == {"vector": "test-vector", "reranker": "test-reranker"}


def test_openapi_metadata_json_logging_and_disk_purge(tmp_path, monkeypatch):
    import json
    import logging

    from hybrid_rag import __version__
    from src.logging_utils import JsonFormatter
    from src.retriever import purge_collection_artifacts

    # 1. OpenAPI tags, dynamic version, and schema examples
    spec = client.get("/openapi.json").json()
    assert spec["info"]["version"] == __version__
    tag_names = {t["name"] for t in spec.get("tags", [])}
    assert {"Operations", "Ingestion & Workspaces", "Retrieval & Q&A"}.issubset(tag_names)
    assert "example" in spec["components"]["schemas"]["QueryRequest"]

    # 2. Structured JSON formatter
    record = logging.LogRecord("src.api", logging.INFO, "api.py", 1, "GET /health -> 200", (), None)
    record.request_id = "req_1234"
    formatted = json.loads(JsonFormatter().format(record))
    assert formatted["request_id"] == "req_1234"
    assert formatted["message"] == "GET /health -> 200"

    # 3. Disk cache & Chroma artifact purge on DELETE /documents/{doc_id}
    chroma_dir = tmp_path / "chroma"
    bm25_dir = chroma_dir / "bm25_cache"
    chunk_dir = chroma_dir / "chunk_cache"
    bm25_dir.mkdir(parents=True)
    chunk_dir.mkdir(parents=True)
    bm25_file = bm25_dir / "advanced_hybrid_rag_doc_purge_1_abc.json"
    bm25_file.write_text("{}", encoding="utf-8")
    chunk_file = chunk_dir / "deadbeef.json"
    chunk_file.write_text('{"version": 1, "doc_id": "doc_purge_1", "chunks": []}', encoding="utf-8")

    purged = purge_collection_artifacts("doc_purge_1", chroma_dir, "advanced_hybrid_rag")
    assert purged["bm25_files_deleted"] == 1
    assert purged["chunk_files_deleted"] == 1
    assert not bm25_file.exists()
    assert not chunk_file.exists()


def test_pdf_page_preview_endpoint_and_dynamic_supported_formats_detail():
    from fastapi import HTTPException

    from src.api_security import resolve_safe_data_path

    # 1. Dynamic format list includes .html and .json
    with pytest.raises(HTTPException) as exc_info:
        resolve_safe_data_path("malware.exe", "data")
    assert ".html" in exc_info.value.detail
    assert ".json" in exc_info.value.detail

    # 2. PDF page preview PNG endpoint returns real PNG bytes & validates bounds
    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "pdf_preview_1"
    mock_pipe.document_path = "data/cloud_architecture_handbook.pdf"
    mock_pipe.document_paths = ["data/cloud_architecture_handbook.pdf"]
    mock_pipe.metrics = {"document_pages": 4, "chunks_created": 5}
    _PIPELINE_REGISTRY["pdf_preview_1"] = mock_pipe

    resp = client.get("/documents/pdf_preview_1/pages/1.png?dpi=100")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.content.startswith(b"\x89PNG")

    oob = client.get("/documents/pdf_preview_1/pages/99.png")
    assert oob.status_code == 400

    missing = client.get("/documents/no_such_doc/pages/1.png")
    assert missing.status_code == 404
