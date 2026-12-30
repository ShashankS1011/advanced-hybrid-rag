import argparse
import json
import logging
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

from src.eval_suites import (
    PUBLIC_BENCHMARK_CORPORA,
    RESEARCH_PAPER_BENCHMARK,
    SAMPLE_BENCHMARK,
    ensure_public_corpus,
)
from src.utils import find_page_tag_spans, strip_page_citations

logger = logging.getLogger(__name__)

# (report key, header label, cell formatter). Labels receive {k}, the report's top_k.
_STRATEGY_COLUMNS = (
    ("strategy", "Strategy", str),
    ("evidence_recall", "Recall@{k}", lambda value: f"{float(value):.2%}"),
    ("rank1_hit_rate", "Rank-1", lambda value: f"{float(value):.2%}"),
    ("page_hit_rate", "Page Hit@{k}", lambda value: f"{float(value):.2%}"),
    ("mrr", "MRR@{k}", lambda value: f"{float(value):.4f}"),
    ("ndcg", "nDCG@{k}", lambda value: f"{float(value):.4f}"),
    ("missed_queries", "Missed Queries", lambda value: str(int(value))),
    ("avg_latency_ms", "Avg Latency (ms)", lambda value: f"{float(value):.2f}"),
)


def _markdown_cell(value: object, formatter: object) -> str:
    """Formats one cell, escaping pipes so a value cannot break the table layout."""
    if value is None:
        return "n/a"
    return str(formatter(value)).replace("|", "\\|")


def _format_report_summary(report: dict[str, object]) -> str:
    """Renders a report without per-strategy rows (the single-suite evaluation) as metric rows."""
    rows: list[tuple[str, str]] = []
    for key, value in report.items():
        if key == "details":
            continue
        if isinstance(value, dict):
            rows.extend((str(sub_key), str(sub_value)) for sub_key, sub_value in value.items())
        else:
            rows.append((key, f"{value:.2%}" if isinstance(value, float) else str(value)))

    lines = ["| Metric | Value |", "|---|---|"]
    lines.extend(f"| {_markdown_cell(key, str)} | {_markdown_cell(value, str)} |" for key, value in rows)
    return "\n".join(lines)


def format_markdown_table(report: dict[str, object]) -> str:
    """Renders an evaluation or comparison report as a GitHub-flavoured Markdown table."""
    results = report.get("results") or []
    if not results:
        return _format_report_summary(report)

    top_k = report.get("top_k")
    suffix = str(top_k) if top_k is not None else "K"
    columns = [column for column in _STRATEGY_COLUMNS if any(column[0] in row for row in results)]
    if not columns:
        return _format_report_summary(report)

    header = "| " + " | ".join(column[1].replace("{k}", suffix) for column in columns) + " |"
    separator = "|" + "|".join("---" for _ in columns) + "|"
    lines = [header, separator]
    for row in results:
        cells = [_markdown_cell(row.get(key), formatter) for key, _, formatter in columns]
        lines.append("| " + " | ".join(cells) + " |")
    if report.get("grading_scale"):
        lines.extend(["", f"nDCG grading scale: {report['grading_scale']}"])

    if report.get("ndcg_deltas"):
        lines.extend(["", "| Question | Static Hybrid | Adaptive + FlashRank | nDCG change |", "|---|---|---|---|"])
        for row in report["ndcg_deltas"]:
            scores = f"{row['baseline']:.4f} | {row['candidate']:.4f} | {row['delta']:+.4f}"
            lines.append(f"| {_markdown_cell(row['question'], str)} | {scores} |")
    return "\n".join(lines)


def write_markdown_table(path: str | Path, report: dict[str, object]) -> Path:
    """Writes the Markdown rendering of ``report`` to ``path``."""
    target = Path(path)
    target.write_text(format_markdown_table(report) + "\n", encoding="utf-8")
    return target


@dataclass
class EvaluationSample:
    question: str
    ground_truth: str
    predicted_answer: str = ""
    contexts: list[str] = None
    citations: list[int] = None
    faithfulness_score: float = 0.0
    hallucination_rate: float = 0.0
    unsupported_claims: list[str] = None

    def __post_init__(self):
        if self.contexts is None:
            self.contexts = []
        if self.citations is None:
            self.citations = []
        if self.unsupported_claims is None:
            self.unsupported_claims = []


@dataclass
class EvaluationReport:
    total_samples: int
    citation_accuracy: float
    context_coverage: float
    lexical_similarity: float
    metrics: dict[str, float]
    details: list[dict[str, object]]


_FAITHFULNESS_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)


def compute_faithfulness_score(answer: str, retrieved_contexts: list[str]) -> dict[str, object]:
    """Scores sentence-level groundedness and detects unsupported numeric/factual claims."""
    clean_answer = strip_page_citations(answer or "").strip()
    if not clean_answer:
        return {
            "faithfulness_score": 0.0,
            "hallucination_rate": 1.0,
            "supported_sentences": 0,
            "total_sentences": 0,
            "unsupported_claims": [],
            "abstained": False,
        }

    lowered = clean_answer.lower()
    if "cannot find sufficient information" in lowered or "couldn't find relevant information" in lowered:
        return {
            "faithfulness_score": 1.0,
            "hallucination_rate": 0.0,
            "supported_sentences": 1,
            "total_sentences": 1,
            "unsupported_claims": [],
            "abstained": True,
        }

    context_blob = " ".join(retrieved_contexts or []).lower()
    context_tokens = set(re.findall(r"[a-z0-9]+", context_blob))
    context_numbers = set(re.findall(r"\d+(?:\.\d+)?", context_blob))

    raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", clean_answer) if len(s.strip()) >= 8]
    if not raw_sentences:
        raw_sentences = [clean_answer]

    supported = 0
    unsupported_claims: list[str] = []
    for sentence in raw_sentences:
        sent_numbers = set(re.findall(r"\d+(?:\.\d+)?", sentence))
        if sent_numbers and not sent_numbers.issubset(context_numbers):
            unsupported_claims.append(sentence)
            continue

        content_tokens = [
            tok
            for tok in re.findall(r"[a-z0-9]+", sentence.lower())
            if len(tok) >= 3 and tok not in _FAITHFULNESS_STOPWORDS
        ]
        if not content_tokens:
            supported += 1
            continue

        matched = sum(1 for tok in content_tokens if tok in context_tokens)
        if (matched / len(content_tokens)) >= 0.35:
            supported += 1
        else:
            unsupported_claims.append(sentence)

    total = len(raw_sentences)
    score = round(supported / total, 4) if total else 0.0
    return {
        "faithfulness_score": score,
        "hallucination_rate": round(1.0 - score, 4),
        "supported_sentences": supported,
        "total_sentences": total,
        "unsupported_claims": unsupported_claims,
        "abstained": False,
    }


def _extract_page_blocks(retrieved_contexts: list[str]) -> dict[int, str]:
    """Maps 1-based page numbers to their concatenated retrieved context text blocks."""
    page_texts: dict[int, list[str]] = {}
    for raw_ctx in retrieved_contexts or []:
        text = str(raw_ctx or "")
        spans = find_page_tag_spans(text)
        if not spans:
            continue
        for idx, (_start, end_pos, page_num) in enumerate(spans):
            next_start = spans[idx + 1][0] if idx + 1 < len(spans) else len(text)
            segment = text[end_pos:next_start].strip()
            page_texts.setdefault(page_num, []).append(segment)
    return {pg: "\n".join(parts) for pg, parts in page_texts.items()}


def compute_citation_precision(predicted_answer: str, retrieved_contexts: list[str]) -> dict[str, object]:
    """Verifies both [Page X] presence and per-page lexical/numeric alignment for each cited claim."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", predicted_answer or "") if s.strip()]
    if not sentences:
        sentences = [predicted_answer] if (predicted_answer or "").strip() else []

    page_blocks = _extract_page_blocks(retrieved_contexts)

    total = 0
    aligned = 0
    mismatched: list[dict[str, object]] = []

    for sent in sentences:
        cited = [int(p) for p in re.findall(r"\[Page\s+(\d+)\]", sent, re.IGNORECASE)]
        if not cited:
            continue
        clean_sent = strip_page_citations(sent).strip()
        sent_numbers = set(re.findall(r"\d+(?:\.\d+)?", clean_sent))
        sent_tokens = [
            tok
            for tok in re.findall(r"[a-z0-9]+", clean_sent.lower())
            if len(tok) >= 3 and tok not in _FAITHFULNESS_STOPWORDS
        ]

        for page_num in cited:
            total += 1
            if page_num not in page_blocks:
                mismatched.append({"page": page_num, "reason": "page_not_in_context", "sentence": clean_sent})
                continue

            block = page_blocks[page_num]
            if not block:
                aligned += 1
                continue

            block_lower = block.lower()
            block_tokens = set(re.findall(r"[a-z0-9]+", block_lower))
            block_numbers = set(re.findall(r"\d+(?:\.\d+)?", block_lower))

            if sent_numbers and not sent_numbers.issubset(block_numbers):
                mismatched.append({"page": page_num, "reason": "number_mismatch_on_page", "sentence": clean_sent})
                continue

            if not sent_tokens:
                aligned += 1
                continue

            matched_tokens = sum(1 for tok in sent_tokens if tok in block_tokens)
            if matched_tokens >= 1 and (matched_tokens / len(sent_tokens)) >= 0.25:
                aligned += 1
            else:
                mismatched.append({"page": page_num, "reason": "lexical_mismatch_on_page", "sentence": clean_sent})

    precision = round(aligned / total, 4) if total else 0.0
    return {
        "citation_precision": precision,
        "total_citations": total,
        "aligned_citations": aligned,
        "mismatched_citations": mismatched,
    }


def compute_citation_score(
    predicted_answer: str,
    retrieved_contexts: list[str],
    per_page_check: bool = False,
) -> float:
    """Verifies that [Page X] citations in the answer correspond to extracted context pages."""
    if per_page_check:
        res = compute_citation_precision(predicted_answer, retrieved_contexts)
        return float(res["citation_precision"]) if res["total_citations"] else 0.0

    cited_pages = [int(p) for p in re.findall(r"\[Page\s+(\d+)\]", predicted_answer, re.IGNORECASE)]
    if not cited_pages:
        return 0.0

    pages = {page for context in retrieved_contexts for _, _, page in find_page_tag_spans(context)}
    return sum(page in pages for page in cited_pages) / len(cited_pages)


def compute_token_overlap(reference: str, hypothesis: str) -> float:
    """Calculates word-level Jaccard similarity between ground truth and hypothesis."""
    ref_tokens = set(re.findall(r"\w+", (reference or "").lower()))
    hyp_tokens = set(re.findall(r"\w+", (hypothesis or "").lower()))

    if not ref_tokens:
        return 1.0 if not hyp_tokens else 0.0

    intersection = ref_tokens.intersection(hyp_tokens)
    union = ref_tokens.union(hyp_tokens)
    return len(intersection) / len(union) if union else 0.0


def evaluate_rag_pipeline(
    pipeline: object,
    test_cases: list[dict[str, str]],
    use_ragas: bool = False,
    check_faithfulness: bool = True,
) -> EvaluationReport:
    """Evaluate generated answers against references, propagating generation errors."""
    samples: list[EvaluationSample] = []
    citation_scores = []
    overlap_scores = []
    faithfulness_scores = []

    for item in test_cases:
        question = item["question"]
        ground_truth = item.get("ground_truth", "")

        # Retrieve and generate
        retrieved_docs = pipeline.retrieve_chunks(question)
        contexts = [doc.page_content for doc in retrieved_docs]

        predicted = "".join(pipeline.stream_answer(question, retrieved_docs))

        cited_pages = [int(p) for p in re.findall(r"\[Page\s+(\d+)\]", predicted, re.IGNORECASE)]
        cit_score = compute_citation_score(predicted, [pipeline._format_docs(retrieved_docs)])
        overlap = compute_token_overlap(ground_truth, predicted) if ground_truth else 1.0
        faith_res = (
            compute_faithfulness_score(predicted, contexts)
            if check_faithfulness
            else {"faithfulness_score": 0.0, "hallucination_rate": 0.0, "unsupported_claims": []}
        )

        citation_scores.append(cit_score)
        overlap_scores.append(overlap)
        if check_faithfulness:
            faithfulness_scores.append(faith_res["faithfulness_score"])

        sample = EvaluationSample(
            question=question,
            ground_truth=ground_truth,
            predicted_answer=predicted,
            contexts=contexts,
            citations=cited_pages,
            faithfulness_score=faith_res["faithfulness_score"],
            hallucination_rate=faith_res["hallucination_rate"],
            unsupported_claims=faith_res["unsupported_claims"],
        )
        samples.append(sample)

    avg_citation = sum(citation_scores) / len(citation_scores) if citation_scores else 0.0
    avg_overlap = sum(overlap_scores) / len(overlap_scores) if overlap_scores else 0.0
    avg_coverage = sum(1.0 for s in samples if s.contexts) / len(samples) if samples else 0.0
    avg_faithfulness = (
        sum(faithfulness_scores) / len(faithfulness_scores) if (check_faithfulness and faithfulness_scores) else 0.0
    )

    metrics = {
        "citation_accuracy": round(avg_citation, 4),
        "lexical_overlap": round(avg_overlap, 4),
        "retrieval_hit_rate": round(avg_coverage, 4),
    }
    if check_faithfulness:
        metrics["faithfulness_score"] = round(avg_faithfulness, 4)
        metrics["hallucination_rate"] = round(max(0.0, 1.0 - avg_faithfulness), 4)

    # Optional Ragas evaluation if available
    if use_ragas and samples:
        try:
            from datasets import Dataset
            from ragas import evaluate
            from ragas.metrics import answer_relevancy, context_precision, faithfulness

            ragas_data = {
                "question": [s.question for s in samples],
                "answer": [s.predicted_answer for s in samples],
                "contexts": [s.contexts for s in samples],
                "ground_truth": [s.ground_truth for s in samples],
            }
            dataset = Dataset.from_dict(ragas_data)
            ragas_results = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision])
            metrics.update({k: float(v) for k, v in ragas_results.items()})
        except ImportError:
            logger.warning(
                "Ragas dependencies not installed. Install optional evaluation extras via: pip install -r requirements-eval.txt"
            )
            metrics["ragas_status"] = "skipped_missing_dependencies"
        except Exception as exc:
            logger.warning("Ragas evaluation skipped: %s", exc)

    report = EvaluationReport(
        total_samples=len(samples),
        citation_accuracy=round(avg_citation, 4),
        context_coverage=round(avg_coverage, 4),
        lexical_similarity=round(avg_overlap, 4),
        metrics=metrics,
        details=[asdict(s) for s in samples],
    )
    return report


GRADING_SCALE = "0 = not relevant, 1 = related, 2 = relevant, 3 = best answer (yes/no matches count as 1)"


def _dcg(grades: list[int], k: int) -> float:
    """Sums the discounted gain of the first k grades."""
    total = 0.0
    for rank, grade in enumerate(grades[:k], start=1):
        total += (2**grade - 1) / math.log2(rank + 1)
    return total


def compute_ndcg(grades: list[int], ideal_grades: list[int], k: int) -> float:
    """Returns nDCG@k for retrieved grades against the best possible ordering."""
    ideal = _dcg(sorted(ideal_grades, reverse=True), k)
    if ideal == 0:
        return 0.0
    return _dcg(grades, k) / ideal


# Benchmark suites live in src/eval_suites.py and are re-exported above.


def _score_retrieved_docs(
    docs: list[object], expected_terms: list[str], expected_page: int | None
) -> tuple[bool, bool, float]:
    """Computes evidence recall, expected page hit, and reciprocal rank for top-k retrieved chunks."""
    norm_terms = [t.lower() for t in expected_terms if t]
    combined = " ".join(getattr(d, "page_content", "") for d in docs).lower()
    evidence_hit = all(term in combined for term in norm_terms) if norm_terms else bool(docs)
    pages = [d.metadata.get("page_number") for d in docs]
    page_hit = (expected_page in pages) if expected_page is not None else bool(docs)

    rr = 0.0
    for rank, doc in enumerate(docs, start=1):
        text_low = getattr(doc, "page_content", "").lower()
        doc_page = doc.metadata.get("page_number")
        terms_in_chunk = all(t in text_low for t in norm_terms) if norm_terms else False
        if terms_in_chunk or (
            expected_page is not None
            and doc_page == expected_page
            and norm_terms
            and any(t in text_low for t in norm_terms)
        ):
            rr = 1.0 / rank
            break
    return evidence_hit, page_hit, rr


def _grade_chunk(doc: object, item: dict) -> int:
    """Grades one chunk: the highest matching judgment, or 1/0 for binary questions."""
    judgments = item.get("relevance_judgments")
    if judgments:
        text = getattr(doc, "page_content", "").lower()
        return max((j["grade"] for j in judgments if all(t.lower() in text for t in j["terms"])), default=0)
    _, _, rr = _score_retrieved_docs([doc], item.get("expected_terms", []), item.get("expected_page"))
    return int(rr == 1.0)


def _query_ndcg(hits: list[object], chunks: list[object], item: dict, k: int) -> float:
    """Scores one question's ranking against the best ordering of all document chunks."""
    grades = [_grade_chunk(doc, item) for doc in hits]
    ideal_grades = [_grade_chunk(doc, item) for doc in chunks]
    return compute_ndcg(grades, ideal_grades, k)


def _ndcg_deltas(questions: list[str], baseline: list[float], candidate: list[float]) -> list[dict[str, object]]:
    """Lists the nDCG change per question from the baseline to the candidate strategy."""
    return [
        {"question": q, "baseline": round(b, 4), "candidate": round(c, 4), "delta": round(c - b, 4)}
        for q, b, c in zip(questions, baseline, candidate, strict=True)
    ]


def _print_ndcg_deltas(report: dict[str, object]) -> None:
    """Prints the nDCG change per question, if the report has any."""
    deltas = report.get("ndcg_deltas")
    if not deltas:
        return
    print("\nnDCG change per question (Static Hybrid -> Adaptive Hybrid + FlashRank):")
    for row in deltas:
        print(f"  {row['delta']:+.4f} | {row['question']}")


def validate_public_corpus_key(corpus: str | None) -> str | None:
    """Returns ``corpus`` if valid, otherwise raises listing every valid key."""
    if corpus is None or corpus in PUBLIC_BENCHMARK_CORPORA:
        return corpus
    valid = ", ".join(sorted(PUBLIC_BENCHMARK_CORPORA))
    raise ValueError(f"Unknown corpus {corpus!r}. Valid corpora: {valid}")


def run_public_benchmark(
    top_k: int = 4, cache_dir: str | Path = ".cache/benchmarks", corpus: str | None = None
) -> dict[str, object]:
    """Runs the public comparison, optionally restricted to one corpus key."""
    corpus = validate_public_corpus_key(corpus)
    import tempfile

    from langchain_classic.retrievers import EnsembleRetriever

    from src.config import settings
    from src.ingest import DocumentIngestor
    from src.retriever import HybridRetrieverBuilder, apply_query_retrieval_settings

    paths = ensure_public_corpus(cache_dir=cache_dir, corpus_keys=[corpus] if corpus else None)
    ingestor = DocumentIngestor()

    strategy_totals: dict[str, dict[str, object]] = {
        name: {"ev_hits": 0, "rank1_hits": 0, "mrr_sum": 0.0, "ndcg_scores": [], "latencies": [], "misses": []}
        for name in (
            "BM25-Only (Lexical)",
            "Dense-Only (Chroma)",
            "Static Hybrid (BM25 + Chroma)",
            "Adaptive Hybrid + FlashRank",
        )
    }

    corpus_summaries: list[dict[str, object]] = []
    total_queries = 0
    orig_chroma_dir = settings.CHROMA_DB_DIR

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_chroma_dir:
        settings.CHROMA_DB_DIR = tmp_chroma_dir
        try:
            selected = {corpus: PUBLIC_BENCHMARK_CORPORA[corpus]} if corpus else PUBLIC_BENCHMARK_CORPORA
            for corpus_key, spec in selected.items():
                file_path = paths[corpus_key]
                docs = ingestor.load_document(file_path)
                chunks = ingestor.chunk_documents(docs)
                builder = HybridRetrieverBuilder(chunks, collection_name=f"bench_{corpus_key}")

                dense_base = builder._build_dense_retriever()
                dense_only = dense_base.vectorstore.as_retriever(search_kwargs={"k": top_k})
                bm25_only = builder._build_sparse_retriever()
                bm25_only.k = top_k
                bm25_for_ens = builder._build_sparse_retriever()
                static_hybrid = EnsembleRetriever(
                    retrievers=[dense_base, bm25_for_ens],
                    weights=[settings.DENSE_WEIGHT, settings.SPARSE_WEIGHT],
                )
                adaptive_flashrank = builder.get_hybrid_reranked_retriever()

                _ = adaptive_flashrank.invoke("warmup query")

                queries = spec["queries"]
                total_queries += len(queries)
                corpus_summaries.append({"corpus": spec["title"], "chunks": len(chunks), "queries": len(queries)})

                runners = [
                    ("BM25-Only (Lexical)", bm25_only, False),
                    ("Dense-Only (Chroma)", dense_only, False),
                    ("Static Hybrid (BM25 + Chroma)", static_hybrid, False),
                    ("Adaptive Hybrid + FlashRank", adaptive_flashrank, True),
                ]

                for strat_name, retriever, is_adaptive in runners:
                    bucket = strategy_totals[strat_name]
                    for item in queries:
                        q = item["question"]
                        if is_adaptive:
                            apply_query_retrieval_settings(retriever, q)
                        start = perf_counter()
                        raw_hits = retriever.invoke(q)
                        elapsed_ms = (perf_counter() - start) * 1000
                        hits = raw_hits[:top_k]

                        ev_hit, _, rr = _score_retrieved_docs(hits, item["expected_terms"], expected_page=None)
                        bucket["ev_hits"] += int(ev_hit)
                        bucket["rank1_hits"] += int(rr == 1.0)
                        bucket["mrr_sum"] += rr
                        bucket["ndcg_scores"].append(_query_ndcg(hits, chunks, item, top_k))
                        bucket["latencies"].append(elapsed_ms)
                        if not ev_hit:
                            bucket["misses"].append({"corpus": corpus_key, "question": q})
        finally:
            settings.CHROMA_DB_DIR = orig_chroma_dir

    results = []
    for strat_name, bucket in strategy_totals.items():
        results.append(
            {
                "strategy": strat_name,
                "evidence_recall": round(bucket["ev_hits"] / total_queries, 4),
                "rank1_hit_rate": round(bucket["rank1_hits"] / total_queries, 4),
                "mrr": round(bucket["mrr_sum"] / total_queries, 4),
                "ndcg": round(sum(bucket["ndcg_scores"]) / total_queries, 4),
                "avg_latency_ms": round(sum(bucket["latencies"]) / len(bucket["latencies"]), 2),
                "missed_queries": len(bucket["misses"]),
                "misses": bucket["misses"],
            }
        )

    return {
        "suite": "public",
        "grading_scale": GRADING_SCALE,
        "top_k": top_k,
        "total_queries": total_queries,
        "corpora": corpus_summaries,
        "results": results,
        "ndcg_deltas": _ndcg_deltas(
            [item["question"] for spec in selected.values() for item in spec["queries"]],
            strategy_totals["Static Hybrid (BM25 + Chroma)"]["ndcg_scores"],
            strategy_totals["Adaptive Hybrid + FlashRank"]["ndcg_scores"],
        ),
    }


def compare_retrieval_strategies(pdf_path: str, top_k: int = 4) -> dict[str, object]:
    """Benchmarks Dense-Only vs Static Hybrid vs Adaptive Hybrid + FlashRank on real PDF chunks."""
    from langchain_classic.retrievers import EnsembleRetriever

    from src.config import settings
    from src.ingest import DocumentIngestor
    from src.retriever import HybridRetrieverBuilder, apply_query_retrieval_settings

    ingestor = DocumentIngestor()
    docs = ingestor.load_document(pdf_path)
    chunks = ingestor.chunk_documents(docs)
    if not chunks:
        raise ValueError(f"No chunks extracted from {pdf_path}")

    builder = HybridRetrieverBuilder(chunks)
    dense_base = builder._build_dense_retriever()
    # Evaluate Dense-Only at top_k
    dense_only = dense_base.vectorstore.as_retriever(search_kwargs={"k": top_k})
    sparse_base = builder._build_sparse_retriever()
    static_hybrid = EnsembleRetriever(
        retrievers=[dense_base, sparse_base],
        weights=[settings.DENSE_WEIGHT, settings.SPARSE_WEIGHT],
    )
    adaptive_flashrank = builder.get_hybrid_reranked_retriever()

    # Warm up embeddings + FlashRank once so cold start doesn't skew strategy #1
    _ = adaptive_flashrank.invoke("warmup query")

    benchmark_set = RESEARCH_PAPER_BENCHMARK if "research_paper" in pdf_path.lower() else SAMPLE_BENCHMARK

    strategies = [
        ("Dense-Only (Chroma)", dense_only, False),
        ("Hybrid (BM25 + Chroma)", static_hybrid, False),
        ("Adaptive Hybrid + FlashRank", adaptive_flashrank, True),
    ]

    summary: dict[str, object] = {
        "document": pdf_path,
        "pages": len(docs),
        "chunks": len(chunks),
        "top_k": top_k,
        "queries": len(benchmark_set),
        "grading_scale": GRADING_SCALE,
        "results": [],
    }

    ndcg_by_strategy: dict[str, list[float]] = {}

    for name, retriever, is_adaptive in strategies:
        ev_hits = 0
        pg_hits = 0
        mrr_sum = 0.0
        ndcg_scores: list[float] = []
        latencies_ms: list[float] = []

        for item in benchmark_set:
            q = item["question"]
            if is_adaptive:
                apply_query_retrieval_settings(retriever, q)
            start = perf_counter()
            raw_hits = retriever.invoke(q)
            elapsed = (perf_counter() - start) * 1000
            hits = raw_hits[:top_k]
            latencies_ms.append(elapsed)

            ev_hit, pg_hit, rr = _score_retrieved_docs(
                hits,
                item.get("expected_terms", []),
                item.get("expected_page"),
            )
            ev_hits += int(ev_hit)
            pg_hits += int(pg_hit)
            mrr_sum += rr
            ndcg_scores.append(_query_ndcg(hits, chunks, item, top_k))

        ndcg_by_strategy[name] = ndcg_scores
        n = len(benchmark_set)
        summary["results"].append(
            {
                "strategy": name,
                "evidence_recall": round(ev_hits / n, 4),
                "page_hit_rate": round(pg_hits / n, 4),
                "mrr": round(mrr_sum / n, 4),
                "ndcg": round(sum(ndcg_scores) / n, 4),
                "avg_latency_ms": round(sum(latencies_ms) / n, 2),
            }
        )
    summary["ndcg_deltas"] = _ndcg_deltas(
        [item["question"] for item in benchmark_set],
        ndcg_by_strategy["Hybrid (BM25 + Chroma)"],
        ndcg_by_strategy["Adaptive Hybrid + FlashRank"],
    )

    return summary


def _json_safe(value: object) -> object:
    """Represent unavailable numeric results as JSON null without changing the report."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


BENCHMARK_SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "benchmark_schema.json"


def _validate_judgments(judgments: object, idx: int) -> list[dict[str, object]]:
    """Checks that every judgment has non-empty terms and an integer grade from 0 to 3."""
    error = ValueError(
        f"Question entry at index {idx} has invalid 'relevance_judgments' "
        "(expected a non-empty list of objects with 'terms' and a 'grade' from 0 to 3)."
    )
    if not isinstance(judgments, list) or not judgments:
        raise error
    cleaned: list[dict[str, object]] = []
    for judgment in judgments:
        if not isinstance(judgment, dict) or set(judgment) != {"terms", "grade"}:
            raise error
        terms, grade = judgment["terms"], judgment["grade"]
        if not isinstance(terms, list) or not terms or not all(isinstance(t, str) and t.strip() for t in terms):
            raise error
        if type(grade) is not int or not 0 <= grade <= 3:
            raise error
        cleaned.append({"terms": [t.strip() for t in terms], "grade": grade})
    return cleaned


def validate_benchmark_dataset(payload: object) -> list[dict[str, object]]:
    """Validates an evaluation Q&A dataset against src/schemas/benchmark_schema.json constraints."""
    if not isinstance(payload, list) or not payload:
        raise ValueError("Questions file must contain a non-empty JSON array of Q&A objects.")

    allowed_keys = {"question", "ground_truth", "expected_terms", "expected_page", "relevance_judgments"}
    validated: list[dict[str, object]] = []
    for idx, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Question entry at index {idx} must be a JSON object.")
        unknown_keys = sorted(set(item.keys()) - allowed_keys)
        if unknown_keys:
            raise ValueError(f"Question entry at index {idx} contains unexpected keys: {', '.join(unknown_keys)}")

        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Question entry at index {idx} must have a non-empty 'question' string.")

        ground_truth = item.get("ground_truth", "")
        if not isinstance(ground_truth, str):
            raise ValueError(f"Question entry at index {idx} has non-string 'ground_truth'.")

        normalized: dict[str, object] = {"question": question.strip(), "ground_truth": ground_truth.strip()}

        if "expected_terms" in item:
            terms = item["expected_terms"]
            if not isinstance(terms, list) or not all(isinstance(t, str) and t.strip() for t in terms):
                raise ValueError(
                    f"Question entry at index {idx} has invalid 'expected_terms' (expected non-empty strings)."
                )
            normalized["expected_terms"] = [t.strip() for t in terms]

        if "expected_page" in item:
            page = item["expected_page"]
            if type(page) is not int or page < 1:
                raise ValueError(f"Question entry at index {idx} has invalid 'expected_page' (expected integer >= 1).")
            normalized["expected_page"] = page

        if "relevance_judgments" in item:
            normalized["relevance_judgments"] = _validate_judgments(item["relevance_judgments"], idx)

        validated.append(normalized)
    return validated


def load_custom_questions(path: str | Path) -> list[dict[str, str]]:
    """Loads and validates a JSON list of {"question": ..., "ground_truth": ...} benchmark items."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Questions file not found: {target}")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in questions file '{target}': {exc}") from exc

    validated = validate_benchmark_dataset(payload)
    return [{"question": entry["question"], "ground_truth": entry["ground_truth"]} for entry in validated]


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG Pipeline on sample benchmarks")
    parser.add_argument("--pdf", default="data/cloud_architecture_handbook.pdf", help="Path to evaluation PDF")
    parser.add_argument("--ragas", action="store_true", help="Run Ragas metrics if available")
    parser.add_argument(
        "--no-faithfulness",
        action="store_true",
        help="Disable sentence-level faithfulness and hallucination checks in single-suite evaluation",
    )
    parser.add_argument("--compare", action="store_true", help="Benchmark Dense-Only vs Hybrid vs Adaptive FlashRank")
    parser.add_argument(
        "--suite",
        choices=["single", "public"],
        default="single",
        help="Evaluation suite: 'single' (--pdf) or 'public' (20 queries across arXiv:2005.11401 & RFC 9110)",
    )
    parser.add_argument("--top-k", type=int, default=4, help="Top-K chunks for retrieval comparison")
    parser.add_argument(
        "--corpus",
        default=None,
        help="Public corpus key to benchmark on its own (requires --suite public). "
        f"Valid corpora: {', '.join(sorted(PUBLIC_BENCHMARK_CORPORA))}",
    )
    parser.add_argument("--output", default="evaluation_report.json", help="Path to save evaluation report")
    parser.add_argument(
        "--questions",
        default=None,
        help='Path to a custom JSON array of {"question": ..., "ground_truth": ...} evaluation items',
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the --questions dataset against benchmark_schema.json and exit",
    )
    parser.add_argument(
        "--markdown",
        default=None,
        help="Optional path to also write the results as a GitHub Markdown table",
    )
    args = parser.parse_args()
    try:
        validate_public_corpus_key(args.corpus)
    except ValueError as exc:
        parser.error(str(exc))
    if args.corpus is not None and args.suite != "public":
        parser.error(f"--corpus requires --suite public. Valid corpora: {', '.join(sorted(PUBLIC_BENCHMARK_CORPORA))}")

    def maybe_write_markdown(payload: dict[str, object]) -> None:
        if args.markdown is None:
            return
        print(f"Markdown table written to: {write_markdown_table(args.markdown, payload)}")

    if args.suite == "public":
        print(f"Running public multi-corpus benchmark (top_k={args.top_k})...")
        comp = run_public_benchmark(top_k=args.top_k, corpus=args.corpus)
        for c in comp["corpora"]:
            print(f"  Corpus: {c['corpus']} ({c['chunks']} chunks, {c['queries']} queries)")
        print(f"\nResults across {comp['total_queries']} queries:")
        for row in comp["results"]:
            print(
                f"  {row['strategy']:30s} | Recall@{args.top_k}: {row['evidence_recall']:.2%} | "
                f"Rank-1: {row['rank1_hit_rate']:.2%} | MRR@{args.top_k}: {row['mrr']:.4f} | "
                f"nDCG@{args.top_k}: {row['ndcg']:.4f} | "
                f"Misses: {row['missed_queries']}/{comp['total_queries']} | Avg Latency: {row['avg_latency_ms']:.2f} ms"
            )
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(_json_safe(comp), f, indent=2, allow_nan=False)
        print(f"\nnDCG grading scale: {GRADING_SCALE}")
        _print_ndcg_deltas(comp)
        print(f"\nPublic benchmark report written to: {args.output}")
        maybe_write_markdown(comp)
        return

    if args.compare:
        print(f"Running retrieval strategy comparison on: {args.pdf} (top_k={args.top_k})")
        comp = compare_retrieval_strategies(args.pdf, top_k=args.top_k)
        print(
            f"Document: {comp['document']} ({comp['pages']} pages, {comp['chunks']} chunks, {comp['queries']} queries)"
        )
        for row in comp["results"]:
            print(
                f"  {row['strategy']:30s} | Evidence Recall@{args.top_k}: {row['evidence_recall']:.2%} | "
                f"Page Hit@{args.top_k}: {row['page_hit_rate']:.2%} | MRR@{args.top_k}: {row['mrr']:.4f} | "
                f"nDCG@{args.top_k}: {row['ndcg']:.4f} | "
                f"Avg Latency: {row['avg_latency_ms']:.2f} ms"
            )
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(_json_safe(comp), f, indent=2, allow_nan=False)
        print(f"\nnDCG grading scale: {GRADING_SCALE}")
        _print_ndcg_deltas(comp)
        print(f"\nComparison report written to: {args.output}")
        maybe_write_markdown(comp)
        return

    custom_questions = load_custom_questions(args.questions) if args.questions else SAMPLE_BENCHMARK
    if args.validate_only:
        print(f"Validated {len(custom_questions)} benchmark question(s) against schema.")
        return

    from src.pipeline import RAGPipeline

    print(f"Initializing RAG Pipeline for: {args.pdf}")
    pipeline = RAGPipeline(args.pdf)

    print("Running evaluation on benchmark questions...")
    report = evaluate_rag_pipeline(
        pipeline,
        custom_questions,
        use_ragas=args.ragas,
        check_faithfulness=not args.no_faithfulness,
    )

    print("\n--- Evaluation Results ---")
    print(f"Total Questions Evaluated: {report.total_samples}")
    print(f"Citation Accuracy:        {report.citation_accuracy:.2%}")
    print(f"Retrieval Hit Rate:       {report.context_coverage:.2%}")
    print(f"Lexical Overlap Score:    {report.lexical_similarity:.2%}")
    if "faithfulness_score" in report.metrics:
        print(f"Faithfulness Score:       {report.metrics['faithfulness_score']:.2%}")
        print(f"Hallucination Rate:       {report.metrics['hallucination_rate']:.2%}")
    print(f"Detailed Metrics:         {report.metrics}")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(_json_safe(asdict(report)), f, indent=2, allow_nan=False)
    print(f"\nReport written to: {args.output}")
    maybe_write_markdown(asdict(report))


if __name__ == "__main__":
    main()
