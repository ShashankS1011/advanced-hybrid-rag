import json
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from src.evaluate import (
    GRADING_SCALE,
    EvaluationReport,
    _grade_chunk,
    _query_ndcg,
    compare_retrieval_strategies,
    compute_citation_precision,
    compute_citation_score,
    compute_ndcg,
    compute_token_overlap,
    evaluate_rag_pipeline,
    format_markdown_table,
    load_custom_questions,
    validate_benchmark_dataset,
    write_markdown_table,
)
from src.evaluate import main as eval_main
from src.pipeline import RAGPipeline


def test_evaluate_empty_test_cases():
    pipe = object.__new__(RAGPipeline)
    report = evaluate_rag_pipeline(pipe, [], use_ragas=False)
    assert isinstance(report, EvaluationReport)
    assert report.total_samples == 0
    assert report.citation_accuracy == 0.0
    assert report.context_coverage == 0.0


def test_evaluate_propagates_generation_error_instead_of_scoring_reference():
    pipe = MagicMock()
    pipe.retrieve_chunks.return_value = [Document(page_content="Unrelated.", metadata={"page_number": 1})]
    pipe._format_docs.return_value = "[Page 1 - report.pdf]\nUnrelated."
    pipe.stream_answer.side_effect = TimeoutError("generation timed out")

    with pytest.raises(TimeoutError, match="generation timed out"):
        evaluate_rag_pipeline(pipe, [{"question": "What was revenue?", "ground_truth": "Revenue was $12.5M."}])


def test_single_suite_interrupted_stream_does_not_publish_partial_report(tmp_path, monkeypatch):
    def interrupted():
        yield "Partial answer"
        raise TimeoutError("stream interrupted")

    pipe = MagicMock()
    pipe.retrieve_chunks.return_value = [Document(page_content="First answer.", metadata={"page_number": 1})]
    pipe._format_docs.return_value = "[Page 1 - report.pdf]\nFirst answer."
    pipe.stream_answer.side_effect = [iter(["First answer [Page 1]."]), interrupted()]
    monkeypatch.setattr("src.pipeline.RAGPipeline", lambda pdf: pipe)
    output = tmp_path / "report.json"
    output.write_text("{}", encoding="utf-8")
    markdown = tmp_path / "report.md"
    monkeypatch.setattr("sys.argv", ["src.evaluate", "--output", str(output), "--markdown", str(markdown)])

    with pytest.raises(TimeoutError, match="stream interrupted"):
        eval_main()

    assert output.read_text(encoding="utf-8") == "{}"
    assert not markdown.exists()


def test_evaluate_handles_missing_ragas_gracefully(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _mock_import(name, *args, **kwargs):
        if name in ("ragas", "datasets"):
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    pipe = object.__new__(RAGPipeline)
    pipe.retrieve_chunks = MagicMock(
        return_value=[Document(page_content="Revenue was $12.5M.", metadata={"page_number": 1, "source_file": "f.pdf"})]
    )
    pipe.stream_answer = MagicMock(return_value=iter(["Revenue was $12.5M [Page 1]."]))

    monkeypatch.setattr(builtins, "__import__", _mock_import)
    report = evaluate_rag_pipeline(
        pipe,
        [{"question": "What was revenue?", "ground_truth": "Revenue was $12.5M."}],
        use_ragas=True,
    )
    assert report.metrics.get("ragas_status") == "skipped_missing_dependencies"
    assert report.citation_accuracy == 1.0


def test_evaluate_cli_compare_writes_json(tmp_path, monkeypatch):
    out_file = tmp_path / "bench.json"
    fake_result = {
        "document": "data/financial_report.pdf",
        "pages": 1,
        "chunks": 2,
        "top_k": 4,
        "queries": 1,
        "results": [
            {
                "strategy": "Dense-Only (Chroma)",
                "evidence_recall": 1.0,
                "page_hit_rate": 1.0,
                "mrr": 1.0,
                "ndcg": 1.0,
                "avg_latency_ms": 5.0,
            }
        ],
    }
    monkeypatch.setattr("src.evaluate.compare_retrieval_strategies", lambda pdf, top_k=4: fake_result)
    monkeypatch.setattr(
        "sys.argv", ["src.evaluate", "--compare", "--pdf", "data/financial_report.pdf", "--output", str(out_file)]
    )

    eval_main()
    assert out_file.is_file()
    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["document"] == "data/financial_report.pdf"
    assert len(parsed["results"]) == 1


def test_compute_citation_and_overlap_edge_cases():
    assert compute_citation_score("No page reference here", ["[Page 1 - doc.pdf]"]) == 0.0
    assert compute_token_overlap("", "") == 1.0
    assert compute_token_overlap("", "non empty") == 0.0


def test_cli_writes_nonfinite_metrics_as_null(tmp_path, monkeypatch):
    output = tmp_path / "evaluation_report.json"
    report = EvaluationReport(
        total_samples=1,
        citation_accuracy=0.5,
        context_coverage=1.0,
        lexical_similarity=0.0,
        metrics={"missing": float("nan"), "valid": 0.75},
        details=[{"scores": [float("inf"), float("-inf"), 0.0], "answer": "NaN"}],
    )
    monkeypatch.setattr("src.pipeline.RAGPipeline", lambda pdf: object())
    monkeypatch.setattr("src.evaluate.evaluate_rag_pipeline", lambda *args, **kwargs: report)
    monkeypatch.setattr("sys.argv", ["src.evaluate", "--output", str(output)])

    eval_main()

    parsed = json.loads(output.read_text(encoding="utf-8"))
    assert parsed["metrics"] == {"missing": None, "valid": 0.75}
    assert parsed["details"] == [{"scores": [None, None, 0.0], "answer": "NaN"}]


def test_format_markdown_table_renders_strategy_rows():
    report = {
        "suite": "public",
        "top_k": 4,
        "total_queries": 20,
        "results": [
            {
                "strategy": "BM25-Only (Lexical)",
                "evidence_recall": 0.5,
                "rank1_hit_rate": 0.25,
                "mrr": 0.3125,
                "avg_latency_ms": 1.5,
                "missed_queries": 10,
            },
            {
                "strategy": "Adaptive Hybrid + FlashRank",
                "evidence_recall": 0.95,
                "rank1_hit_rate": 0.85,
                "mrr": 0.8891,
                "avg_latency_ms": 12.25,
                "missed_queries": 1,
            },
        ],
    }

    table = format_markdown_table(report)
    lines = table.splitlines()

    assert lines[0] == ("| Strategy | Recall@4 | Rank-1 | MRR@4 | Missed Queries | Avg Latency (ms) |")
    assert lines[1] == "|---|---|---|---|---|---|"
    assert lines[2] == "| BM25-Only (Lexical) | 50.00% | 25.00% | 0.3125 | 10 | 1.50 |"
    assert lines[3] == "| Adaptive Hybrid + FlashRank | 95.00% | 85.00% | 0.8891 | 1 | 12.25 |"
    assert len(lines) == 4


def test_format_markdown_table_uses_page_hit_when_rank1_is_absent():
    report = {
        "top_k": 4,
        "results": [
            {
                "strategy": "Dense-Only (Chroma)",
                "evidence_recall": 1.0,
                "page_hit_rate": 1.0,
                "mrr": 1.0,
                "avg_latency_ms": 5.0,
            }
        ],
    }

    table = format_markdown_table(report)

    assert "| Strategy | Recall@4 | Page Hit@4 | MRR@4 | Avg Latency (ms) |" in table
    assert "Rank-1" not in table
    assert "Missed Queries" not in table


def test_format_markdown_table_falls_back_to_metric_rows():
    report = {
        "total_samples": 2,
        "citation_accuracy": 0.75,
        "metrics": {"ragas_status": "skipped_missing_dependencies"},
        "details": [{"question": "ignored"}],
    }

    table = format_markdown_table(report)

    assert table.splitlines()[0] == "| Metric | Value |"
    assert "| citation_accuracy | 75.00% |" in table
    assert "| ragas_status | skipped_missing_dependencies |" in table
    assert "ignored" not in table


def test_format_markdown_table_escapes_pipes_and_missing_values():
    report = {
        "top_k": 3,
        "results": [{"strategy": "BM25 | Lexical", "evidence_recall": 0.5, "avg_latency_ms": None}],
    }

    table = format_markdown_table(report)

    assert r"| BM25 \| Lexical |" in table
    assert "| n/a |" in table


def test_evaluate_cli_compare_writes_markdown(tmp_path, monkeypatch):
    out_file = tmp_path / "bench.json"
    md_file = tmp_path / "report.md"
    fake_result = {
        "document": "data/financial_report.pdf",
        "pages": 1,
        "chunks": 2,
        "top_k": 4,
        "queries": 1,
        "results": [
            {
                "strategy": "Dense-Only (Chroma)",
                "evidence_recall": 1.0,
                "page_hit_rate": 1.0,
                "mrr": 1.0,
                "ndcg": 1.0,
                "avg_latency_ms": 5.0,
            }
        ],
    }
    monkeypatch.setattr("src.evaluate.compare_retrieval_strategies", lambda pdf, top_k=4: fake_result)
    monkeypatch.setattr(
        "sys.argv",
        [
            "src.evaluate",
            "--compare",
            "--pdf",
            "data/financial_report.pdf",
            "--output",
            str(out_file),
            "--markdown",
            str(md_file),
        ],
    )

    eval_main()

    assert md_file.is_file()
    table = md_file.read_text(encoding="utf-8")
    assert table.startswith("| Strategy | Recall@4 |")
    assert "| Dense-Only (Chroma) | 100.00% |" in table
    assert json.loads(out_file.read_text(encoding="utf-8"))["results"]


def test_write_markdown_table_returns_the_path(tmp_path):
    target = tmp_path / "nested" / "table.md"

    with pytest.raises(FileNotFoundError):
        write_markdown_table(target, {"results": []})

    target.parent.mkdir()
    written = write_markdown_table(target, {"results": []})

    assert written == target
    assert written.read_text(encoding="utf-8").startswith("| Metric | Value |")


@pytest.mark.parametrize("tag", ["[Page 10]", "[Page 10 - report.pdf]"])
def test_citation_requires_an_exact_page_number(tag: str) -> None:
    contexts = [f"{tag} Revenue grew."]
    answer = "Revenue grew [Page 1]. Revenue grew [Page 10]."

    assert compute_citation_score(answer, contexts) == 0.5
    assert compute_citation_score(answer, contexts, per_page_check=True) == 0.5
    missing = compute_citation_precision(answer, contexts)["mismatched_citations"]
    assert [(item["page"], item["reason"]) for item in missing] == [(1, "page_not_in_context")]


def test_citation_with_brackets_in_source_filename() -> None:
    doc = Document(page_content="Revenue grew 12%.", metadata={"page_number": 10, "source_file": "report [draft].pdf"})
    contexts = [object.__new__(RAGPipeline)._format_docs([doc])]

    assert compute_citation_score("Revenue grew 12% [Page 10].", contexts) == 1.0
    assert compute_citation_score("Revenue grew 12% [Page 10].", contexts, per_page_check=True) == 1.0
    assert compute_citation_score("Revenue grew 99% [Page 10].", contexts, per_page_check=True) == 0.0
    assert doc.metadata["source_file"] == "report [draft].pdf"


def test_compute_citation_precision_detects_page_content_mismatch():
    contexts = [
        "[Page 1 - report.pdf]\nAcme Q4 revenue reached $12.5 Million.\n\n"
        "[Page 4 - report.pdf]\nOperating costs fell to $3.1 Million in EMEA."
    ]
    accurate = "Acme Q4 revenue reached $12.5 Million [Page 1]."
    mismatched = "Acme Q4 revenue reached $12.5 Million [Page 4]."

    assert compute_citation_score(accurate, contexts, per_page_check=True) == 1.0
    assert compute_citation_score(mismatched, contexts, per_page_check=True) == 0.0
    # Legacy default mode preserves presence-only check behavior
    assert compute_citation_score(mismatched, contexts) == 1.0

    details = compute_citation_precision(mismatched, contexts)
    assert details["total_citations"] == 1
    assert details["aligned_citations"] == 0
    assert details["mismatched_citations"][0]["reason"] == "number_mismatch_on_page"


def test_load_custom_questions_and_cli_flag(tmp_path, monkeypatch):
    questions_file = tmp_path / "custom_qa.json"
    questions_file.write_text(
        json.dumps([{"question": "What was EBITDA?", "ground_truth": "EBITDA margin was 28.5%."}]),
        encoding="utf-8",
    )
    loaded = load_custom_questions(questions_file)
    assert len(loaded) == 1
    assert loaded[0]["question"] == "What was EBITDA?"

    out_file = tmp_path / "report.json"
    captured_questions = []

    def _fake_eval(pipeline, test_cases, use_ragas=False, check_faithfulness=True):
        captured_questions.extend(test_cases)
        return EvaluationReport(
            total_samples=len(test_cases),
            citation_accuracy=1.0,
            context_coverage=1.0,
            lexical_similarity=1.0,
            metrics={"faithfulness_score": 1.0, "hallucination_rate": 0.0},
            details=[],
        )

    monkeypatch.setattr("src.pipeline.RAGPipeline", lambda pdf: object())
    monkeypatch.setattr("src.evaluate.evaluate_rag_pipeline", _fake_eval)
    monkeypatch.setattr(
        "sys.argv",
        ["src.evaluate", "--questions", str(questions_file), "--output", str(out_file)],
    )

    eval_main()
    assert len(captured_questions) == 1
    assert captured_questions[0]["question"] == "What was EBITDA?"

    bad_file = tmp_path / "invalid.json"
    bad_file.write_text(json.dumps([{"ground_truth": "missing question"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty 'question'"):
        load_custom_questions(bad_file)


def test_validate_benchmark_schema_and_validate_only_cli(tmp_path, monkeypatch, capsys):
    valid = [
        {
            "question": "What was revenue?",
            "ground_truth": "$12.5M",
            "expected_terms": ["$12.5"],
            "expected_page": 1,
        }
    ]
    checked = validate_benchmark_dataset(valid)
    assert checked[0]["expected_page"] == 1

    with pytest.raises(ValueError, match="unexpected keys"):
        validate_benchmark_dataset([{"question": "Q?", "extra_bad_field": 1}])

    with pytest.raises(ValueError, match="expected_page"):
        validate_benchmark_dataset([{"question": "Q?", "expected_page": 0}])

    q_file = tmp_path / "valid_suite.json"
    q_file.write_text(json.dumps(valid), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["src.evaluate", "--questions", str(q_file), "--validate-only"])
    eval_main()
    assert "Validated 1 benchmark question(s)" in capsys.readouterr().out


def test_unknown_corpus_error_lists_sorted_valid_keys(monkeypatch, capsys):
    from src.eval_suites import PUBLIC_BENCHMARK_CORPORA
    from src.evaluate import validate_public_corpus_key

    with pytest.raises(ValueError) as excinfo:
        validate_public_corpus_key("nope")
    for key in sorted(PUBLIC_BENCHMARK_CORPORA):
        assert key in str(excinfo.value)

    monkeypatch.setattr("sys.argv", ["src.evaluate", "--suite", "public", "--corpus", "nope"])
    with pytest.raises(SystemExit) as exit_info:
        eval_main()
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "Unknown corpus 'nope'" in err
    for key in sorted(PUBLIC_BENCHMARK_CORPORA):
        assert key in err


def test_corpus_flag_selects_single_public_corpus(tmp_path, monkeypatch):
    out_file = tmp_path / "bench.json"
    seen = {}

    def fake_benchmark(top_k=4, corpus=None):
        seen.update(top_k=top_k, corpus=corpus)
        return {"suite": "public", "top_k": top_k, "total_queries": 10, "corpora": [], "results": []}

    monkeypatch.setattr("src.evaluate.run_public_benchmark", fake_benchmark)
    monkeypatch.setattr(
        "sys.argv",
        ["src.evaluate", "--suite", "public", "--corpus", "rfc9110", "--output", str(out_file)],
    )
    eval_main()
    assert seen == {"top_k": 4, "corpus": "rfc9110"}
    assert out_file.is_file()


@pytest.mark.parametrize(
    ("grades", "ideal_grades", "k", "expected"),
    [
        pytest.param([3, 2, 1], [1, 2, 3], 3, 1.0, id="perfect"),
        pytest.param([1, 2, 3], [1, 2, 3], 3, 0.6806, id="reversed"),
        pytest.param([], [3], 3, 0.0, id="empty"),
        pytest.param([1, 2, 2], [1, 2, 2], 3, 0.8146, id="ties"),
        pytest.param([0, 3], [3, 0], 2, 0.6309, id="unjudged-chunk-first"),
        pytest.param([1], [3, 1], 2, 0.1310, id="best-chunk-missed"),
        pytest.param([0, 0], [0, 0], 2, 0.0, id="nothing-relevant"),
        pytest.param([0, 0, 3], [3, 0, 0], 2, 0.0, id="relevant-chunk-below-k"),
    ],
)
def test_compute_ndcg_matches_hand_computed_values(grades, ideal_grades, k, expected):
    assert compute_ndcg(grades, ideal_grades, k) == pytest.approx(expected, abs=1e-4)


GRADED_ITEM = {
    "question": "What was revenue?",
    "relevance_judgments": [
        {"terms": ["revenue"], "grade": 1},
        {"terms": ["revenue", "$12.5"], "grade": 3},
    ],
}
BINARY_ITEM = {"question": "What were costs?", "expected_terms": ["$7.2", "28.5%"], "expected_page": 1}


@pytest.mark.parametrize(
    ("item", "text", "page", "expected"),
    [
        pytest.param(GRADED_ITEM, "Revenue was $12.5M.", 1, 3, id="highest-grade-wins"),
        pytest.param(GRADED_ITEM, "Revenue grew this year.", 1, 1, id="lower-grade"),
        pytest.param(GRADED_ITEM, "Office opening hours.", 1, 0, id="unjudged"),
        pytest.param(BINARY_ITEM, "Costs were $7.2M, or 28.5%.", 4, 1, id="binary-all-terms"),
        pytest.param(BINARY_ITEM, "Costs were $7.2M.", 1, 1, id="binary-expected-page"),
        pytest.param(BINARY_ITEM, "Costs were $7.2M.", 2, 0, id="binary-wrong-page"),
    ],
)
def test_grade_chunk(item, text, page, expected):
    doc = Document(page_content=text, metadata={"page_number": page})
    assert _grade_chunk(doc, item) == expected


def test_validate_dataset_keeps_relevance_judgments():
    checked = validate_benchmark_dataset([GRADED_ITEM])
    assert checked[0]["relevance_judgments"] == GRADED_ITEM["relevance_judgments"]


@pytest.mark.parametrize(
    "judgments",
    [
        pytest.param([], id="empty-list"),
        pytest.param([{"terms": [], "grade": 1}], id="empty-terms"),
        pytest.param([{"terms": ["x"], "grade": 4}], id="grade-too-high"),
        pytest.param([{"terms": ["x"], "grade": True}], id="grade-not-integer"),
        pytest.param([{"terms": ["x"]}], id="missing-grade"),
    ],
)
def test_validate_dataset_rejects_bad_judgments(judgments):
    with pytest.raises(ValueError, match="relevance_judgments"):
        validate_benchmark_dataset([{"question": "Q?", "relevance_judgments": judgments}])


def test_query_ndcg_uses_all_chunks_for_ideal():
    item = {"relevance_judgments": [{"terms": ["alpha"], "grade": 3}, {"terms": ["beta"], "grade": 1}]}
    best, partial, other = (Document(page_content=text) for text in ("alpha", "beta", "gamma"))
    chunks = [other, partial, best]

    assert _query_ndcg([best, partial], chunks, item, k=2) == pytest.approx(1.0)
    assert _query_ndcg([partial], chunks, item, k=2) == pytest.approx(0.1310, abs=1e-4)


def test_compare_reports_ndcg_per_strategy(monkeypatch):
    best, partial, other = (
        Document(page_content=text, metadata={"page_number": 1}) for text in ("alpha", "beta", "gamma")
    )
    item = {
        "question": "Q?",
        "relevance_judgments": [{"terms": ["alpha"], "grade": 3}, {"terms": ["beta"], "grade": 1}],
    }
    ingestor, builder, hybrid = MagicMock(), MagicMock(), MagicMock()
    ingestor.load_document.return_value = [best]
    ingestor.chunk_documents.return_value = [other, partial, best]
    dense = builder._build_dense_retriever.return_value.vectorstore.as_retriever.return_value
    dense.invoke.return_value = [partial]
    hybrid.invoke.return_value = [partial, best]
    builder.get_hybrid_reranked_retriever.return_value.invoke.return_value = [best, partial]

    monkeypatch.setattr("src.ingest.DocumentIngestor", lambda: ingestor)
    monkeypatch.setattr("src.retriever.HybridRetrieverBuilder", lambda chunks: builder)
    monkeypatch.setattr("src.retriever.apply_query_retrieval_settings", lambda retriever, question: None)
    monkeypatch.setattr("langchain_classic.retrievers.EnsembleRetriever", lambda **kwargs: hybrid)
    monkeypatch.setattr("src.evaluate.SAMPLE_BENCHMARK", [item])

    report = compare_retrieval_strategies("report.pdf", top_k=2)

    assert [row["ndcg"] for row in report["results"]] == pytest.approx([0.1310, 0.7098, 1.0], abs=1e-4)
    assert report["ndcg_deltas"] == [{"question": "Q?", "baseline": 0.7098, "candidate": 1.0, "delta": 0.2902}]


def test_markdown_report_shows_grading_scale_once():
    rows = [{"strategy": "Dense", "ndcg": 0.5}, {"strategy": "Hybrid", "ndcg": 0.75}]
    table = format_markdown_table({"top_k": 4, "grading_scale": GRADING_SCALE, "results": rows})
    assert "| Dense | 0.5000 |\n| Hybrid | 0.7500 |" in table
    assert table.count("nDCG grading scale") == 1
    assert table.endswith(GRADING_SCALE)


def test_markdown_report_shows_ndcg_deltas():
    deltas = [{"question": "A | B?", "baseline": 1.0, "candidate": 0.6309, "delta": -0.3691}]
    table = format_markdown_table({"top_k": 4, "results": [{"strategy": "Dense", "ndcg": 0.5}], "ndcg_deltas": deltas})
    assert table.endswith(r"| A \| B? | 1.0000 | 0.6309 | -0.3691 |")
