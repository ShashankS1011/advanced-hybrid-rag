from langchain_core.documents import Document

from hybrid_rag.ui_components import build_telemetry_html
from src.ingest import render_pdf_page_png_with_highlights
from src.pipeline import assess_evidence_support, format_retrieval_only_answer, verify_answer_citations


def _doc(text, score=0.3, page=1):
    doc = Document(
        page_content=text,
        metadata={"source_file": "financial_report.pdf", "page_number": page, "relevance_score": score},
    )
    object.__setattr__(doc, "relevance_score", score)
    return doc


def test_unanswerable_question_abstains_instead_of_verified_evidence():
    docs = [_doc("Acme Corporation net revenue was $12.5M in Q4 2025.")]
    support = assess_evidence_support("What is the CEO favorite color?", docs)
    answer = format_retrieval_only_answer("What is the CEO favorite color?", docs)
    check = verify_answer_citations(
        answer,
        [{"file": "financial_report.pdf", "page": 1, "score": 0.3, "text": docs[0].page_content}],
    )

    assert support["supported"] is False
    assert "could not find a clear answer" in answer
    assert "[Page 1]" not in answer
    assert check["status"] == "insufficient"
    assert check["grounded"] is False


def test_retrieval_answer_selects_metric_row_and_cleans_table_pipes():
    docs = [
        _doc(
            "Author: Finance Team\nDate: January 2026\n| Metric | Q4 2025 |\n| Net Revenue | $12.5M |",
            score=0.88,
        )
    ]
    answer = format_retrieval_only_answer("What was net revenue in Q4 2025?", docs)

    assert "$12.5M" in answer
    assert "Author: Finance Team" not in answer
    assert "|" not in answer


def test_citation_span_points_to_supporting_chunk_not_header_chunk():
    sources = [
        {
            "file": "financial_report.pdf",
            "page": 1,
            "score": 1.0,
            "text": "Author: Finance Team. Date: January 2026.",
        },
        {
            "file": "financial_report.pdf",
            "page": 1,
            "score": 0.88,
            "text": "Net revenue reached $12.5 Million in Q4 2025.",
        },
    ]
    check = verify_answer_citations("Net revenue reached $12.5 Million in Q4 2025 [Page 1].", sources)

    assert check["status"] == "verified"
    assert check["evidence_spans"][0]["source_index"] == 1
    assert "$12.5 Million" in check["evidence_spans"][0]["quote"]


def test_citation_on_right_page_with_wrong_claim_is_weak():
    check = verify_answer_citations(
        "The CEO favorite color is blue [Page 1].",
        [{"file": "financial_report.pdf", "page": 1, "text": "Net revenue reached $12.5 Million in Q4 2025."}],
    )

    assert check["status"] == "weak"
    assert check["grounded"] is False


def test_telemetry_labels_insufficient_evidence_and_coverage():
    html = build_telemetry_html(
        {
            "latency_s": 0.2,
            "cache": "Insufficient evidence",
            "chunks": 2,
            "citation_status": "insufficient",
            "evidence_coverage": 0.0,
        }
    )

    assert "Not enough source evidence" in html
    assert "Source match 0%" in html
    assert "Verified" not in html


def test_pdf_grounding_highlights_evidence_text(tmp_path):
    import pymupdf

    pdf_path = tmp_path / "evidence.pdf"
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Net revenue reached $12.5 Million in Q4 2025.")
    document.save(pdf_path)
    document.close()

    png_bytes, highlight_count = render_pdf_page_png_with_highlights(
        pdf_path,
        1,
        highlight_texts=["Net revenue reached $12.5 Million in Q4 2025."],
    )

    assert png_bytes.startswith(b"\x89PNG")
    assert highlight_count >= 1


def test_provider_health_rejects_invalid_credentials_without_exposing_key(monkeypatch):
    from src import llm_providers
    from src.config import settings

    class FakeResponse:
        status_code = 401

    class FakeClient:
        def __init__(self, timeout):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def get(self, url, headers):
            assert url == "https://api.groq.com/openai/v1/models"
            assert headers["Authorization"].startswith("Bearer ")
            return FakeResponse()

    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "invalid-test-key")
    monkeypatch.setattr(llm_providers.httpx, "Client", FakeClient)

    health = llm_providers.check_provider_health()

    assert health["available"] is False
    assert health["status"] == "invalid_credentials"
    assert "invalid-test-key" not in str(health)


def test_retrieval_only_answer_cites_only_supporting_excerpts():
    docs = [
        _doc(
            "NebulaCloud guarantees 99.95% monthly control-plane availability with a p99 read latency target of 180 ms.",
            page=1,
            score=1.0,
        ),
        _doc("Hot NVMe storage costs $0.115 per GB month with target IOPS of 120000.", page=2, score=0.22),
        _doc("Capacity risks include vendor delays and electricity price increases.", page=4, score=0.18),
    ]
    answer = format_retrieval_only_answer(
        "What control-plane availability SLA and p99 read latency target does NebulaCloud guarantee?",
        docs,
    )
    assert "[Page 1]" in answer
    assert "[Page 2]" not in answer
    assert "[Page 4]" not in answer
