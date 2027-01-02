from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import hybrid_rag
from hybrid_rag import cli
from src.api import _INGEST_JOBS, _PIPELINE_REGISTRY, app
from src.evaluate import compute_faithfulness_score, evaluate_rag_pipeline
from src.llm_providers import OpenAICompatibleChatModel, _parse_sse_delta
from src.pipeline import RAGPipeline

client = TestClient(app)


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 400, 401, 404])
def test_llm_retryable_http_status(status):
    request = httpx.Request("POST", "https://example.test/chat/completions")
    response = httpx.Response(status, request=request)
    error = httpx.HTTPStatusError("error", request=request, response=response)
    assert OpenAICompatibleChatModel._is_retryable(error) is (status in {429, 500, 502, 503, 504})


def test_llm_retryable_transport_and_other_errors():
    assert OpenAICompatibleChatModel._is_retryable(httpx.ConnectError("offline"))
    assert not OpenAICompatibleChatModel._is_retryable(ValueError("invalid"))


def test_llm_generation_recovers_after_transient_failures(monkeypatch):
    request = httpx.Request("POST", "https://example.test/chat/completions")
    response = httpx.Response(503, request=request)
    error = httpx.HTTPStatusError("unavailable", request=request, response=response)
    client_mock = MagicMock()
    client_mock.post.side_effect = [
        error,
        httpx.ConnectError("offline"),
        httpx.Response(
            200,
            request=request,
            json={"choices": [{"message": {"content": "recovered"}}]},
        ),
    ]
    sleep_mock = MagicMock()
    monkeypatch.setattr("src.llm_providers._get_pooled_sync_client", lambda _: client_mock)
    monkeypatch.setattr("src.llm_providers.sleep", sleep_mock)
    model = OpenAICompatibleChatModel(
        model_name="test",
        base_url="https://example.test",
        max_retries=2,
    )

    result = model._generate([HumanMessage(content="hello")])

    assert result.generations[0].message.content == "recovered"
    assert client_mock.post.call_count == 3
    assert [call.args[0] for call in sleep_mock.call_args_list] == [0.4, 0.8]


def test_llm_generation_does_not_retry_unauthorized(monkeypatch):
    request = httpx.Request("POST", "https://example.test/chat/completions")
    client_mock = MagicMock()
    client_mock.post.return_value = httpx.Response(401, request=request)
    sleep_mock = MagicMock()
    monkeypatch.setattr("src.llm_providers._get_pooled_sync_client", lambda _: client_mock)
    monkeypatch.setattr("src.llm_providers.sleep", sleep_mock)
    model = OpenAICompatibleChatModel(
        model_name="test",
        base_url="https://example.test",
        max_retries=2,
    )

    with pytest.raises(httpx.HTTPStatusError) as exc:
        model._generate([HumanMessage(content="hello")])
    assert exc.value.response.status_code == 401
    assert client_mock.post.call_count == 1
    sleep_mock.assert_not_called()


def test_public_hybrid_rag_namespace_and_cli_version(capsys, tmp_path, monkeypatch):
    assert hybrid_rag.__version__ == "1.6.0"
    assert hybrid_rag.RAGPipeline is RAGPipeline
    exit_code = cli.main(["version"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "1.6.0" in captured.out

    # Verify CLI UI entrypoint resolves bundled hybrid_rag/streamlit_app.py outside a repo checkout
    monkeypatch.chdir(tmp_path)
    resolved_ui = cli._resolve_streamlit_app()
    assert resolved_ui is not None
    assert resolved_ui.name == "streamlit_app.py"
    assert resolved_ui.is_file()


def test_faithfulness_scoring_detects_hallucinated_numbers_and_abstention():
    contexts = ["Acme Corporation recorded Q4 2025 revenue of $12.5 Million and EBITDA margin of 28.5%."]
    grounded = compute_faithfulness_score(
        "Acme Corporation recorded Q4 2025 revenue of $12.5 Million [Page 1].",
        contexts,
    )
    assert grounded["faithfulness_score"] == 1.0
    assert grounded["hallucination_rate"] == 0.0
    assert grounded["unsupported_claims"] == []

    hallucinated = compute_faithfulness_score(
        "Acme Corporation recorded Q4 2025 revenue of $99.9 Million [Page 1].",
        contexts,
    )
    assert hallucinated["faithfulness_score"] == 0.0
    assert hallucinated["hallucination_rate"] == 1.0
    assert len(hallucinated["unsupported_claims"]) == 1

    abstained = compute_faithfulness_score(
        "I cannot find sufficient information in the document to answer this question.",
        contexts,
    )
    assert abstained["faithfulness_score"] == 1.0
    assert abstained["abstained"] is True


def test_evaluate_rag_pipeline_includes_faithfulness_metrics():
    mock_pipe = MagicMock()
    doc = Document(
        page_content="[Page 1] Acme Corporation revenue was $12.5 Million in Q4 2025.",
        metadata={"page_number": 1, "source_file": "report.pdf"},
    )
    mock_pipe.retrieve_chunks.return_value = [doc]
    mock_pipe.stream_answer.return_value = iter(["Acme Corporation revenue was $12.5 Million [Page 1]."])
    mock_pipe._format_docs.return_value = (
        "[Page 1 - report.pdf]\nAcme Corporation revenue was $12.5 Million in Q4 2025."
    )

    report = evaluate_rag_pipeline(
        mock_pipe,
        [{"question": "What was revenue?", "ground_truth": "Acme Corporation revenue was $12.5 Million"}],
        check_faithfulness=True,
    )
    assert report.metrics["faithfulness_score"] == 1.0
    assert report.metrics["hallucination_rate"] == 0.0
    assert report.details[0]["faithfulness_score"] == 1.0


def test_pipeline_doc_filter_and_compare_models(monkeypatch):
    pipe = object.__new__(RAGPipeline)
    pipe.doc_id = "multi_doc_1"
    doc_a = Document(
        page_content="Alpha revenue was $10M.",
        metadata={"source_file": "alpha.pdf", "page_number": 1, "doc_id": "doc_a"},
    )
    doc_b = Document(
        page_content="Beta revenue was $20M.",
        metadata={"source_file": "beta.pdf", "page_number": 2, "doc_id": "doc_b"},
    )

    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [doc_a, doc_b]
    pipe.retriever = mock_retriever

    filtered = pipe.retrieve_chunks("revenue", doc_filter=["beta.pdf"])
    assert len(filtered) == 1
    assert filtered[0].metadata["source_file"] == "beta.pdf"
    assert pipe.last_retrieval_meta["doc_filter"] == ["beta.pdf"]

    class FakeLLM:
        def __init__(self, tag: str):
            self.tag = tag

        def __ror__(self, other):
            return self

        def __or__(self, other):
            return self

        def invoke(self, _inputs):
            return f"{self.tag} Beta revenue was $20M [Page 2]."

    class FakeChain:
        def __init__(self, text: str):
            self.text = text

        def invoke(self, _inputs):
            return self.text

    monkeypatch.setattr(
        pipe,
        "_build_llm",
        lambda provider=None, model_name=None, base_url=None, api_key=None: FakeLLM(f"{provider}:{model_name}"),
    )
    import src.pipeline as pipeline_mod

    class FakePrompt:
        def __or__(self, llm_obj):
            return FakePromptStage(llm_obj.tag)

    class FakePromptStage:
        def __init__(self, tag: str):
            self.tag = tag

        def __or__(self, _parser):
            return FakeChain(f"{self.tag} Beta revenue was $20M [Page 2].")

    monkeypatch.setattr(pipeline_mod, "QA_SYSTEM_PROMPT", FakePrompt())

    comparison = pipe.compare_models(
        "What was Beta revenue?",
        targets=[
            {"label": "Groq", "provider": "groq", "model": "llama-3.1-8b-instant"},
            {"label": "Ollama", "provider": "ollama", "model": "llama3.2"},
        ],
        doc_filter=["beta.pdf"],
    )
    assert len(comparison["comparisons"]) == 2
    assert "groq:llama-3.1-8b-instant" in comparison["comparisons"][0]["answer"]
    assert "ollama:llama3.2" in comparison["comparisons"][1]["answer"]


def test_async_upload_and_compare_api_endpoints(tmp_path, monkeypatch):
    _INGEST_JOBS.clear()
    _PIPELINE_REGISTRY.clear()

    mock_pipe = object.__new__(RAGPipeline)
    mock_pipe.doc_id = "cmp_doc_1"
    mock_pipe.document_path = "data/financial_report.pdf"
    mock_pipe.metrics = {"document_pages": 1, "chunks_created": 2}
    mock_pipe.compare_models = MagicMock(
        return_value={
            "question": "Compare revenue?",
            "doc_id": "cmp_doc_1",
            "sources": [{"file": "financial_report.pdf", "page": 1, "score": 0.91, "text": "Revenue was $12.5M."}],
            "retrieval_meta": {"dense_weight": 0.5, "sparse_weight": 0.5},
            "comparisons": [
                {
                    "label": "Groq",
                    "provider": "groq",
                    "model": "llama-3.1-8b-instant",
                    "answer": "Revenue was $12.5M [Page 1].",
                    "latency_ms": 112.5,
                    "citation_verification": {"status": "verified", "cited_pages": [1], "valid_pages": [1]},
                    "error": None,
                }
            ],
        }
    )
    _PIPELINE_REGISTRY["cmp_doc_1"] = mock_pipe

    resp = client.post(
        "/compare",
        json={
            "question": "Compare revenue?",
            "doc_id": "cmp_doc_1",
            "targets": [{"label": "Groq", "provider": "groq", "model": "llama-3.1-8b-instant"}],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["doc_id"] == "cmp_doc_1"
    assert data["comparisons"][0]["provider"] == "groq"

    bad_job = client.get("/jobs/job_missing_123")
    assert bad_job.status_code == 404

    import src.api as api_mod

    def _fake_pipeline(path):
        fake = object.__new__(RAGPipeline)
        fake.doc_id = "async_doc_1"
        fake.document_path = str(path)
        fake.document_paths = [str(path)]
        fake.metrics = {"document_pages": 1, "chunks_created": 1}
        return fake

    monkeypatch.setattr(api_mod, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(api_mod, "_REGISTRY_FILE", str(tmp_path / ".registry.json"))
    monkeypatch.setattr(api_mod, "RAGPipeline", _fake_pipeline)

    with TestClient(app) as tc:
        up_resp = tc.post(
            "/upload/async",
            files={"file": ("async_notes.txt", b"Quarterly revenue increased to $15M.", "text/plain")},
        )
        assert up_resp.status_code == 202
        job_data = up_resp.json()
        assert job_data["job_id"].startswith("job_")
        assert job_data["files"] == ["async_notes.txt"]

        jobs_resp = tc.get("/jobs")
        assert jobs_resp.status_code == 200
        assert any(item["job_id"] == job_data["job_id"] for item in jobs_resp.json())

        status_resp = tc.get(f"/jobs/{job_data['job_id']}")
        assert status_resp.status_code == 200
        assert status_resp.json()["status"] in ("queued", "processing", "completed")


def test_delete_job_and_ttl_pruning():
    import time

    from src.api_jobs import prune_expired_jobs

    _INGEST_JOBS.clear()
    now = time.time()
    _INGEST_JOBS["job_old_done"] = {
        "job_id": "job_old_done",
        "status": "completed",
        "files": ["old.pdf"],
        "doc_id": "d_old",
        "filename": "old.pdf",
        "pages": 1,
        "chunks": 1,
        "error": None,
        "created_at": now - 7200,
        "updated_at": now - 7200,
    }
    _INGEST_JOBS["job_recent_done"] = {
        "job_id": "job_recent_done",
        "status": "completed",
        "files": ["recent.pdf"],
        "doc_id": "d_rec",
        "filename": "recent.pdf",
        "pages": 1,
        "chunks": 1,
        "error": None,
        "created_at": now - 30,
        "updated_at": now - 30,
    }
    _INGEST_JOBS["job_active"] = {
        "job_id": "job_active",
        "status": "processing",
        "files": ["active.pdf"],
        "doc_id": None,
        "filename": "active.pdf",
        "pages": 0,
        "chunks": 0,
        "error": None,
        "created_at": now - 7200,
        "updated_at": now - 7200,
    }

    pruned = prune_expired_jobs(max_age_seconds=3600, now=now)
    assert pruned == 1
    assert "job_old_done" not in _INGEST_JOBS
    assert "job_recent_done" in _INGEST_JOBS
    assert "job_active" in _INGEST_JOBS

    conflict = client.delete("/jobs/job_active")
    assert conflict.status_code == 409

    deleted = client.delete("/jobs/job_recent_done")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True

    missing = client.delete("/jobs/job_recent_done")
    assert missing.status_code == 404


def test_cli_health_and_ingest_commands(capsys, tmp_path, monkeypatch):
    from unittest.mock import MagicMock, patch

    from src.config import settings

    monkeypatch.setattr(settings, "CHROMA_DB_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "gsk_test_1234567890")
    assert cli.main(["health", "--json"]) == 0
    healthy_out = capsys.readouterr().out
    assert '"status": "ready"' in healthy_out
    assert "gsk_test" not in healthy_out

    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    assert cli.main(["health"]) == 1
    unhealthy_out = capsys.readouterr().out
    assert "not_ready" in unhealthy_out

    note = tmp_path / "sample.txt"
    note.write_text("Acme financial note", encoding="utf-8")
    fake_pipe = object.__new__(RAGPipeline)
    fake_pipe.doc_id = "ingest_cli_1"
    fake_pipe.metrics = {"document_pages": 1, "chunks_created": 2}
    with patch("src.pipeline.RAGPipeline", MagicMock(return_value=fake_pipe)):
        assert cli.main(["ingest", str(note), "--json"]) == 0
        ingest_out = capsys.readouterr().out
        assert "ingest_cli_1" in ingest_out


def test_cli_ingest_chunk_overlap_default_and_override(capsys, tmp_path, monkeypatch):
    import json

    from src.config import settings

    monkeypatch.setattr(settings, "CHUNK_SIZE", 100)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 30)
    note = tmp_path / "sample.txt"
    note.write_text("Chunk overlap CLI test document.", encoding="utf-8")

    fake_pipe = object.__new__(RAGPipeline)
    fake_pipe.doc_id = "overlap_doc"
    fake_pipe.metrics = {"document_pages": 1, "chunks_created": 4}
    seen_kwargs = []

    def _fake_pipeline(*args, **kwargs):
        seen_kwargs.append(kwargs)
        return fake_pipe

    monkeypatch.setattr("src.pipeline.RAGPipeline", _fake_pipeline)

    assert cli.main(["ingest", str(note), "--json"]) == 0
    assert seen_kwargs[-1] == {"chunk_overlap": 50}
    payload = json.loads(capsys.readouterr().out)
    assert payload["chunks"] == 4
    assert payload["chunk_overlap"] == 50

    assert cli.main(["ingest", str(note), "--chunk-overlap", "15"]) == 0
    assert seen_kwargs[-1] == {"chunk_overlap": 15}
    text_out = capsys.readouterr().out
    assert "overlap=15" in text_out
    assert settings.CHUNK_OVERLAP == 30

    assert cli.main(["ingest", str(note), "--chunk-overlap", "0", "--json"]) == 0
    assert seen_kwargs[-1] == {"chunk_overlap": 0}
    assert json.loads(capsys.readouterr().out)["chunk_overlap"] == 0
    assert settings.CHUNK_OVERLAP == 30


def test_cli_ingest_chunk_overlap_validation(capsys, monkeypatch):
    from src.config import settings

    monkeypatch.setattr(settings, "CHUNK_SIZE", 100)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 30)
    parser = cli.build_parser()

    assert parser.parse_args(["ingest", "note.txt"]).chunk_overlap == 50
    assert parser.parse_args(["ingest", "note.txt", "--chunk-overlap", "0"]).chunk_overlap == 0
    assert parser.parse_args(["ingest", "note.txt", "--chunk-overlap", "99"]).chunk_overlap == 99

    invalid_cases = [
        ("-1", "chunk overlap must be zero or greater"),
        ("100", "chunk overlap must be smaller than the configured chunk size (100)"),
        ("abc", "chunk overlap must be an integer"),
        ("12.5", "chunk overlap must be an integer"),
    ]
    for value, message in invalid_cases:
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["ingest", "note.txt", "--chunk-overlap", value])
        assert exc_info.value.code == 2
        assert message in capsys.readouterr().err

    monkeypatch.setattr(settings, "CHUNK_SIZE", 40)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 10)
    monkeypatch.setattr(
        "src.pipeline.RAGPipeline",
        lambda *args, **kwargs: pytest.fail("RAGPipeline must not be built for invalid overlap"),
    )
    assert cli.main(["ingest", "note.txt"]) == 2
    assert "--chunk-overlap must be between 0 and 39" in capsys.readouterr().err


def test_cli_ui_passes_dark_theme_defaults_outside_clone(tmp_path, monkeypatch):
    captured_cmds = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("hybrid_rag.cli.subprocess.call", lambda cmd: captured_cmds.append(cmd) or 0)
    assert cli.main(["ui", "--port", "8510"]) == 0
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--theme.base=dark" in cmd
    assert "--theme.backgroundColor=#0B1120" in cmd
    assert "--theme.primaryColor=#6366F1" in cmd

    captured_cmds.clear()
    assert cli.main(["ui", "--no-theme-defaults"]) == 0
    assert "--theme.base=dark" not in captured_cmds[0]


def test_hybrid_rag_http_client_sync_and_async():
    import asyncio

    import httpx

    from hybrid_rag import AsyncHybridRAGClient, HybridRAGClient

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/query":
            assert request.headers.get("Authorization") == "Bearer secret_tok"
            return httpx.Response(200, json={"question": "Rev?", "answer": "$12.5M [Page 1].", "doc_id": "d1"})
        if request.url.path == "/stream":
            sse_body = 'data: {"token": "Hello "}\n\ndata: {"token": "world"}\n\ndata: [DONE]\n\n'
            sse_body += 'data: {"token": "ignored"}\n\n'
            return httpx.Response(200, content=sse_body.encode("utf-8"), headers={"content-type": "text/event-stream"})
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    with HybridRAGClient(
        base_url="http://testserver",
        api_token="secret_tok",
        client=httpx.Client(transport=transport),
    ) as sdk:
        assert sdk.health()["status"] == "ok"
        q_res = sdk.query("Rev?", doc_id="d1")
        assert q_res["answer"] == "$12.5M [Page 1]."
        events = list(sdk.stream("Hi?", doc_id="d1"))
        assert "".join(e["token"] for e in events) == "Hello world"

    async def _run_async():
        async with httpx.AsyncClient(transport=transport) as external:
            async with AsyncHybridRAGClient(
                base_url="http://testserver",
                api_token="secret_tok",
                client=external,
            ) as ac:
                res = await ac.query("Rev?", doc_id="d1")
                assert res["doc_id"] == "d1"
                assert [ev async for ev in ac.stream("Hi?", doc_id="d1")] == [
                    {"token": "Hello "},
                    {"token": "world"},
                ]
            assert not external.is_closed

    asyncio.run(_run_async())


def _mock_query_pipeline(monkeypatch, docs):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    pipeline = MagicMock()
    pipeline.doc_id = "test_doc_id"
    pipeline.last_retrieval_meta = {}
    pipeline.retrieve_chunks.return_value = docs
    pipeline.stream_answer.return_value = iter(["Answer ", "[1]"])
    seen = {}

    def fake_pipeline(documents):
        seen["documents"] = documents
        return pipeline

    monkeypatch.setattr("src.pipeline.RAGPipeline", fake_pipeline)
    monkeypatch.setattr(
        "src.pipeline.verify_answer_citations",
        lambda answer, chunks: {"verified": True, "answer": answer},
    )
    doc = SimpleNamespace(
        page_content="Policy text",
        metadata={"source_file": "a.pdf", "page_number": 2},
        relevance_score=0.91,
    )
    return pipeline, seen, doc


def test_cli_query_filter_file_json(monkeypatch, capsys):
    import json
    import os

    from hybrid_rag import cli

    pipeline, seen, doc = _mock_query_pipeline(monkeypatch, [])
    pipeline.retrieve_chunks.return_value = [doc]
    rc = cli.main(
        [
            "query",
            "docs/a.pdf",
            "-q",
            "What?",
            "--filter-file",
            "a.pdf",
            "--filter-file",
            "b.pdf",
            "--json",
        ]
    )
    assert rc == 0
    assert seen["documents"] == os.path.abspath("docs/a.pdf")
    pipeline.retrieve_chunks.assert_called_once_with("What?", doc_filter=["a.pdf", "b.pdf"])
    pipeline.stream_answer.assert_called_once_with("What?", [doc])
    payload = json.loads(capsys.readouterr().out)
    assert payload["answer"] == "Answer [1]"
    assert payload["sources"] == [
        {
            "file": "a.pdf",
            "page": 2,
            "score": 0.91,
            "text": "Policy text",
        }
    ]
    assert payload["citation_verification"]["verified"] is True


def test_cli_query_filter_file_empty_json(monkeypatch, capsys):
    import json

    from hybrid_rag import cli

    pipeline, _seen, _doc = _mock_query_pipeline(monkeypatch, [])
    rc = cli.main(["query", "a.pdf", "-q", "What?", "--filter-file", "a.pdf", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sources"] == []
    assert "couldn't find" in payload["answer"]
    pipeline.stream_answer.assert_not_called()


def test_cli_query_filter_file_text_sources(monkeypatch, capsys):
    from hybrid_rag import cli

    pipeline, _seen, doc = _mock_query_pipeline(monkeypatch, [])
    pipeline.retrieve_chunks.return_value = [doc]
    rc = cli.main(["query", "a.pdf", "-q", "What?", "--filter-file", "a.pdf"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Answer [1]" in out
    assert "Sources: a.pdf#p2" in out


def test_cli_query_parser_filter_file_defaults():
    from hybrid_rag import cli

    parser = cli.build_parser()
    args = parser.parse_args(["query", "a.pdf", "-q", "What?"])
    assert not args.filter_files
    assert args.json is False
    args = parser.parse_args(["query", "a.pdf", "-q", "What?", "--filter-file", "a.pdf"])
    assert args.filter_files == ["a.pdf"]


def test_hybrid_rag_http_client_compare_delete_and_health_requests():
    import json

    from hybrid_rag import HybridRAGClient

    targets = [{"label": "Groq", "provider": "groq", "model": "llama-3.1-8b-instant"}]

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-token"
        if request.url.path == "/health":
            assert request.method == "GET"
            return httpx.Response(200, json={"status": "ready"})
        if request.url.path == "/compare":
            assert request.method == "POST"
            assert request.headers["content-type"] == "application/json"
            assert json.loads(request.content) == {
                "question": "Compare revenue?",
                "doc_id": "doc-1",
                "document_path": None,
                "targets": targets,
            }
            return httpx.Response(200, json={"question": "Compare revenue?", "comparisons": []})
        assert request.method == "DELETE"
        assert request.url.path == "/documents/doc-1"
        return httpx.Response(200, json={"doc_id": "doc-1", "deleted": True})

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        sdk = HybridRAGClient(base_url="http://testserver", api_token="test-token", client=client)
        assert sdk.health() == {"status": "ready"}
        assert sdk.compare("Compare revenue?", targets, doc_id="doc-1") == {
            "question": "Compare revenue?",
            "comparisons": [],
        }
        assert sdk.delete_document("doc-1") == {"doc_id": "doc-1", "deleted": True}


@pytest.mark.parametrize(
    ("operation", "expected_method", "expected_path"),
    [
        (lambda sdk: sdk.health(), "GET", "/health"),
        (lambda sdk: sdk.compare("Compare revenue?", []), "POST", "/compare"),
        (lambda sdk: sdk.delete_document("doc-1"), "DELETE", "/documents/doc-1"),
    ],
)
def test_hybrid_rag_http_client_propagates_http_status_errors(operation, expected_method, expected_path):
    from hybrid_rag import HybridRAGClient

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.method == expected_method
        assert request.url.path == expected_path
        return httpx.Response(503, json={"detail": "Service unavailable"})

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        sdk = HybridRAGClient(base_url="http://testserver", client=client)
        with pytest.raises(httpx.HTTPStatusError, match="503"):
            operation(sdk)


def test_async_sdk_closes_its_own_client():
    import asyncio
    from unittest.mock import patch

    from hybrid_rag import AsyncHybridRAGClient

    async def run():
        owned = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"status": "ok"})))
        with patch("hybrid_rag.client.httpx.AsyncClient", return_value=owned):
            async with AsyncHybridRAGClient(base_url="http://testserver") as sdk:
                assert await sdk.health() == {"status": "ok"}
                assert not owned.is_closed
            assert owned.is_closed

    asyncio.run(run())


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "abc"])
def test_cli_query_rejects_invalid_timeout(value, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["query", "report.pdf", "-q", "revenue", "--timeout", value])
    assert exc.value.code == 2
    assert "--timeout" in capsys.readouterr().err


@pytest.mark.parametrize("options, expected", [([], 45.0), (["--timeout", "120.5"], 120.5)])
def test_cli_query_timeout_is_scoped_to_one_query(monkeypatch, options, expected):
    from src.config import settings

    monkeypatch.setattr(settings, "LLM_TIMEOUT_SECONDS", 45.0)

    def create_pipeline(path):
        assert settings.LLM_TIMEOUT_SECONDS == expected
        pipeline = MagicMock()
        pipeline.generate_answer.return_value = {"answer": "No results", "sources": []}
        return pipeline

    monkeypatch.setattr("src.pipeline.RAGPipeline", create_pipeline)
    assert cli.main(["query", "report.pdf", "-q", "revenue", *options]) == 0
    assert settings.LLM_TIMEOUT_SECONDS == 45.0


def test_cli_query_filter_file_and_json_output(capsys, tmp_path, monkeypatch):
    import json
    from unittest.mock import MagicMock

    import hybrid_rag.cli as cli_mod

    mock_pipeline = MagicMock()
    mock_pipeline.doc_id = "test_doc_id"
    mock_pipeline.last_retrieval_meta = {}
    mock_pipeline.retrieve_chunks.return_value = [
        Document(
            page_content="Policy text",
            metadata={"source_file": "handbook.pdf", "page_number": 2},
        )
    ]
    mock_pipeline.stream_answer.return_value = iter(["Policy answer"])

    monkeypatch.setattr("src.pipeline.RAGPipeline", lambda *args, **kwargs: mock_pipeline)

    doc_path = tmp_path / "handbook.pdf"
    doc_path.write_text("dummy content", encoding="utf-8")

    exit_code = cli_mod.main(["query", str(doc_path), "-q", "policy", "--filter-file", "handbook.pdf", "--json"])

    assert exit_code == 0
    mock_pipeline.retrieve_chunks.assert_called_once_with("policy", doc_filter=["handbook.pdf"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["question"] == "policy"
    assert payload["answer"] == "Policy answer"
    assert payload["sources"][0]["file"] == "handbook.pdf"


def test_cli_query_empty_results_text_and_json(capsys, tmp_path, monkeypatch):
    import json
    from unittest.mock import MagicMock

    import hybrid_rag.cli as cli_mod

    mock_pipeline = MagicMock()
    mock_pipeline.doc_id = "test_doc_id"
    mock_pipeline.last_retrieval_meta = {}
    mock_pipeline.retrieve_chunks.return_value = []

    monkeypatch.setattr("src.pipeline.RAGPipeline", lambda *args, **kwargs: mock_pipeline)

    doc_path = tmp_path / "doc.pdf"
    doc_path.write_text("dummy content", encoding="utf-8")

    assert cli_mod.main(["query", str(doc_path), "-q", "nothing", "--filter-file", "missing.pdf"]) == 0
    assert "couldn't find" in capsys.readouterr().out

    assert cli_mod.main(["query", str(doc_path), "-q", "nothing", "--filter-file", "missing.pdf", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sources"] == []


def test_cli_config_json_output_hides_secret_values(capsys, tmp_path, monkeypatch):
    import json

    from src.config import settings

    secrets = {
        "GROQ_API_KEY": "groq_secret_value_123",
        "LLM_API_KEY": "llm_secret_value_456",
        "API_AUTH_TOKEN": "auth_secret_value_789",
    }
    for name, value in secrets.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value_000")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(settings, "CHROMA_DB_DIR", str(tmp_path / "chroma"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("PLACEHOLDER=1\n", encoding="utf-8")

    assert cli.main(["config", "--json"]) == 0
    out = capsys.readouterr().out
    for value in [*secrets.values(), "hf_secret_value_000"]:
        assert value not in out

    payload = json.loads(out)
    assert payload["provider"] == "groq"
    assert payload["provider_configured"] is True
    assert payload["model"] == settings.active_model_name
    assert payload["groq_model"] == settings.GROQ_MODEL
    assert payload["embedding_model"] == settings.EMBEDDING_MODEL
    assert payload["chroma_db_dir"] == str(tmp_path / "chroma")
    assert payload["chunk_size"] == settings.CHUNK_SIZE
    assert payload["chunk_overlap"] == settings.CHUNK_OVERLAP
    assert payload["top_k_retrieval"] == settings.TOP_K_RETRIEVAL
    assert payload["dense_k"] == settings.DENSE_K
    assert payload["sparse_k"] == settings.SPARSE_K
    assert payload["rerank_top_n"] == settings.RERANK_TOP_N
    assert payload["dense_weight"] == settings.DENSE_WEIGHT
    assert payload["sparse_weight"] == settings.SPARSE_WEIGHT
    assert payload["temperature"] == settings.TEMPERATURE
    assert payload["rate_limit_seconds"] == settings.RATE_LIMIT_SECONDS
    assert payload["api_rate_limit_rpm"] == settings.API_RATE_LIMIT_RPM
    assert payload["auth_configured"] is True
    assert payload["groq_api_key_configured"] is True
    assert payload["llm_api_key_configured"] is True
    assert payload["api_auth_token_configured"] is True
    assert payload["hf_token_configured"] is True
    assert payload["env_file_present"] is True


def test_cli_config_plain_output_hides_secret_values(capsys, tmp_path, monkeypatch):
    from src.config import settings

    secrets = {
        "GROQ_API_KEY": "plain_groq_secret_123",
        "LLM_API_KEY": "plain_llm_secret_456",
        "API_AUTH_TOKEN": "plain_auth_secret_789",
    }
    for name, value in secrets.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setenv("HF_TOKEN", "plain_hf_secret_000")
    monkeypatch.chdir(tmp_path)

    assert cli.main(["config"]) == 0
    out = capsys.readouterr().out
    for value in [*secrets.values(), "plain_hf_secret_000"]:
        assert value not in out
    assert "provider:" in out
    assert "embedding_model:" in out
    assert "chroma_db_dir:" in out
    assert "chunk_size:" in out
    assert "top_k_retrieval:" in out
    assert "temperature:" in out
    assert "rate_limit_seconds:" in out
    assert "auth_configured: True" in out
    assert "groq_api_key_configured: True" in out
    assert "llm_api_key_configured: True" in out
    assert "api_auth_token_configured: True" in out
    assert "hf_token_configured: True" in out
    assert "env_file_present:" in out


def test_cli_config_reports_unconfigured_secrets_as_false(capsys, tmp_path, monkeypatch):
    import json

    from src.config import settings

    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    monkeypatch.setattr(settings, "LLM_API_KEY", "")
    monkeypatch.setattr(settings, "API_AUTH_TOKEN", "")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)

    assert cli.main(["config", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["auth_configured"] is False
    assert payload["groq_api_key_configured"] is False
    assert payload["llm_api_key_configured"] is False
    assert payload["api_auth_token_configured"] is False
    assert payload["hf_token_configured"] is False
    assert payload["env_file_present"] is False


def test_parse_sse_delta_ignores_non_data_lines():
    assert _parse_sse_delta("") is None
    assert _parse_sse_delta(": keep-alive") is None
    assert _parse_sse_delta("data: ") is None


def test_parse_sse_delta_done_marker_returns_empty_string():
    assert _parse_sse_delta("data: [DONE]") == ""


def test_parse_sse_delta_reads_json_delta():
    assert _parse_sse_delta('data: {"choices": [{"delta": {"content": "Hi"}}]}') == "Hi"
    assert _parse_sse_delta('data: {"choices": [{"delta": {}}]}') == ""


def test_openai_compatible_payload_maps_message_roles():
    model = OpenAICompatibleChatModel(model_name="test-model", base_url="http://testserver/v1")
    messages = [SystemMessage(content="Be brief."), HumanMessage(content="Hi"), AIMessage(content="Hello")]

    payload = model._to_payload(messages)

    assert payload["model"] == "test-model"
    assert payload["stream"] is False
    assert payload["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
    ]


def test_openai_compatible_headers_add_authorization_only_with_api_key():
    without_key = OpenAICompatibleChatModel(model_name="m", base_url="http://testserver/v1")
    with_key = OpenAICompatibleChatModel(model_name="m", base_url="http://testserver/v1", api_key="test-key")

    assert "Authorization" not in without_key._headers()
    assert with_key._headers()["Authorization"] == "Bearer test-key"


def test_cloudflare_provider_and_retrieval_only_mode(monkeypatch):
    import json

    from src.config import Settings, settings
    from src.llm_providers import OpenAICompatibleChatModel, build_chat_model
    from src.pipeline import format_retrieval_only_answer

    s_cf = Settings(LLM_PROVIDER="cloudflare", LLM_BASE_URL="https://proxy.example.workers.dev/v1")
    assert s_cf.is_provider_configured() is True
    assert s_cf.active_model_name == "@cf/meta/llama-3.1-8b-instruct"
    s_cf.validate_runtime_configuration()

    s_cf_missing = Settings(LLM_PROVIDER="cloudflare", LLM_BASE_URL="")
    assert s_cf_missing.is_provider_configured() is False

    monkeypatch.setattr(settings, "LLM_PROVIDER", "cloudflare")
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://proxy.example.workers.dev/v1")
    monkeypatch.setattr(settings, "LLM_MODEL", "")
    cf_llm = build_chat_model()
    assert isinstance(cf_llm, OpenAICompatibleChatModel)
    assert cf_llm.model_name == "@cf/meta/llama-3.1-8b-instruct"
    assert cf_llm.base_url == "https://proxy.example.workers.dev/v1"

    doc = Document(
        page_content="Acme Corporation recorded $12.5 Million Q4 revenue.",
        metadata={"source_file": "financial_report.pdf", "page_number": 1, "relevance_score": 0.91},
    )
    ro_text = format_retrieval_only_answer("What was Q4 revenue?", [doc])
    assert "[Page 1]" in ro_text
    assert "financial_report.pdf" in ro_text
    assert "$12.5 Million" in ro_text

    # Unconfigured pipeline falls back to retrieval_only cleanly across /query and /stream
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    pipe = object.__new__(RAGPipeline)
    pipe.doc_id = "ro_doc_1"
    pipe.cache = None
    pipe.retriever = MagicMock()
    pipe.retriever.invoke.return_value = [doc]
    pipe.last_retrieval_meta = {"dense_weight": 0.3, "sparse_weight": 0.7}

    gen = pipe.generate_answer("What was Q4 revenue?")
    assert gen["mode"] == "retrieval_only"
    assert "[Page 1]" in gen["answer"]

    _PIPELINE_REGISTRY.clear()
    _PIPELINE_REGISTRY["ro_doc_1"] = pipe

    resp = client.post(
        "/query", json={"question": "What was Q4 revenue?", "doc_id": "ro_doc_1", "retrieval_only": True}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "retrieval_only"
    assert body["citation_verification"]["status"] == "verified"

    stream_resp = client.post(
        "/stream",
        json={"question": "What was Q4 revenue?", "doc_id": "ro_doc_1", "retrieval_only": True},
    )
    assert stream_resp.status_code == 200
    stream_events = [
        json.loads(line[6:])
        for line in stream_resp.text.splitlines()
        if line.startswith("data: ") and "[DONE]" not in line
    ]
    meta_ev = [ev for ev in stream_events if "sources" in ev][0]
    assert meta_ev["mode"] == "retrieval_only"
    assert meta_ev["citation_verification"]["status"] == "verified"
    _PIPELINE_REGISTRY.clear()


def test_cli_query_retrieval_only_and_sdk_flag(capsys, tmp_path, monkeypatch):
    import json

    import httpx

    from hybrid_rag.client import HybridRAGClient

    doc = Document(
        page_content="EBITDA margin reached 28.5%.",
        metadata={"source_file": "financial_report.pdf", "page_number": 2},
    )
    fake_pipe = MagicMock()
    fake_pipe.doc_id = "cli_ro_1"
    fake_pipe.last_retrieval_meta = {}
    fake_pipe.generate_answer.return_value = {
        "answer": "**Retrieval-Only Mode:**\n- [Page 2] (`financial_report.pdf`): EBITDA margin reached 28.5%.",
        "sources": [{"file": "financial_report.pdf", "page": 2, "score": 0.9, "text": doc.page_content}],
        "mode": "retrieval_only",
    }
    monkeypatch.setattr("src.pipeline.RAGPipeline", MagicMock(return_value=fake_pipe))

    sample_file = tmp_path / "financial_report.pdf"
    sample_file.write_bytes(b"%PDF-1.4")
    exit_code = cli.main(["query", str(sample_file), "-q", "EBITDA margin?", "--retrieval-only", "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "retrieval_only"
    assert payload["citation_verification"]["status"] == "verified"
    fake_pipe.generate_answer.assert_called_once_with("EBITDA margin?", retrieval_only=True)

    seen_payloads = []

    def _sdk_handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200, json={"question": "EBITDA?", "answer": "[Page 2]", "doc_id": "d1", "mode": "retrieval_only"}
        )

    with HybridRAGClient(client=httpx.Client(transport=httpx.MockTransport(_sdk_handler))) as sdk:
        sdk.query("EBITDA?", doc_id="d1", retrieval_only=True)
    assert seen_payloads[0]["retrieval_only"] is True
