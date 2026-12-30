"""Curated benchmark datasets and public corpus download helpers for retrieval evaluation."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

SAMPLE_BENCHMARK = [
    {
        "question": "What control-plane availability SLA and p99 read latency target does NebulaCloud guarantee?",
        "ground_truth": (
            "NebulaCloud guarantees 99.95% monthly control-plane availability with a p99 read latency target of 180 ms."
        ),
        "expected_terms": ["99.95%", "180 ms"],
        "expected_page": 1,
    },
    {
        "question": "What is the Hot NVMe and Cold Archive storage rate per GB-month?",
        "ground_truth": "Hot NVMe is billed at $0.115/GB-month and Cold Archive at $0.004/GB-month.",
        "expected_terms": ["$0.115", "$0.004"],
        "expected_page": 2,
    },
    {
        "question": "What triggers ERR_RAFT_QUORUM_409 and within how many seconds are stale leader leases fenced?",
        "ground_truth": (
            "ERR_RAFT_QUORUM_409 indicates a Raft consensus split-brain and stale leader leases fence within 12 seconds."
        ),
        "expected_terms": ["ERR_RAFT_QUORUM_409", "12 seconds"],
        "expected_page": 3,
    },
    {
        "question": "What are the primary FY2026 operational and capacity risks for NebulaCloud?",
        "ground_truth": (
            "Primary FY2026 risks include HBM3e GPU foundry supply allocation bottlenecks, "
            "400GbE optical transceiver lead times extending to 18 weeks, and summer peak power grid curtailment."
        ),
        "expected_terms": ["HBM3e", "transceiver"],
        "expected_page": 4,
    },
]

RESEARCH_PAPER_BENCHMARK = [
    {
        "question": "What are the simulated carbon emissions in kg CO2 for Round Robin, Perf-Greedy, and Proposed Model in the 10,000-task simulation?",
        "expected_terms": ["610.5", "420"],
        "expected_page": 5,
    },
    {
        "question": "What percentage average latency increase is projected when buffering delay-tolerant tasks during carbon peaks?",
        "expected_terms": ["14%"],
        "expected_page": 5,
    },
    {
        "question": "How does the paper distinguish Red AI from Green AI?",
        "expected_terms": ["Red AI", "Green AI"],
        "expected_page": 2,
    },
    {
        "question": "What persistent flaw is identified in spatial shifting regarding the Cost of Migration?",
        "expected_terms": ["Cost of Migration"],
        "expected_page": 3,
    },
    {
        "question": "What core limitation makes temporal shifting vulnerable to sudden cloud cover over solar farms?",
        "expected_terms": ["forecasting inaccuracies", "solar farms"],
        "expected_page": 6,
    },
    {
        "question": "What DOI belongs to reference [17] EASE: Energy-Aware Job Scheduling for Vehicular Edge Networks?",
        "expected_terms": ["10.1109/TGCN.2022.3199171"],
        "expected_page": 7,
    },
]

PUBLIC_BENCHMARK_CORPORA = {
    "arxiv_2005_11401": {
        "title": "Lewis et al. (2020) - Retrieval-Augmented Generation (arXiv:2005.11401)",
        "url": "https://arxiv.org/pdf/2005.11401",
        "filename": "arxiv_2005_11401.pdf",
        "queries": [
            {
                "question": "How is the Wikipedia knowledge source split and indexed in FAISS for non-parametric memory?",
                "expected_terms": ["100-word", "21M", "FAISS"],
            },
            {
                "question": "Which pre-trained seq2seq generator and parameter count does RAG use?",
                "expected_terms": ["BART-large", "400M"],
            },
            {
                "question": "How does DPR compute document retrieval probabilities using BERT encoders?",
                "expected_terms": ["bi-encoder", "BERT"],
            },
            {
                "question": "Why can't RAG-Sequence decoding be solved by a single conventional beam search?",
                "expected_terms": ["beam search", "Thorough Decoding"],
            },
            {
                "question": "What exact match test scores did RAG-Sequence achieve on Natural Questions and TriviaQA in Table 1?",
                "expected_terms": ["RAG-Seq", "44.5", "56.8"],
            },
            {
                "question": "In Table 4 human assessments for Jeopardy question generation, what percentage preferred RAG vs BART for factuality?",
                "expected_terms": ["42.7%", "7.1%"],
            },
            {
                "question": "How close were RAG results on FEVER fact verification compared to state-of-the-art supervised pipelines?",
                "expected_terms": ["FEVER", "4.3%"],
            },
            {
                "question": "What does index hot-swapping demonstrate when updating Wikipedia from 2016 to 2018?",
                "expected_terms": ["hot-swap", "non-parametric"],
            },
            {
                "question": "What decoding approximation avoids evaluating hypotheses across every retrieved document in RAG-Sequence?",
                "expected_terms": ["Fast Decoding"],
            },
            {
                "question": "How does Table 2 compare RAG-Token and RAG-Sequence on Jeopardy or MS-MARCO?",
                "expected_terms": ["Table 2", "RAG-Token", "RAG-Seq."],
            },
        ],
    },
    "rfc9110": {
        "title": "IETF RFC 9110 - HTTP Semantics",
        "url": "https://www.rfc-editor.org/rfc/rfc9110.txt",
        "filename": "rfc9110.txt",
        "queries": [
            {
                "question": "What does HTTP status code 422 Unprocessable Content indicate compared to 415 Unsupported Media Type?",
                "expected_terms": ["422", "415", "syntax of the request content is correct"],
            },
            {
                "question": "Which header MUST a server include when returning a 426 Upgrade Required status code?",
                "expected_terms": ["426", "Upgrade header field"],
            },
            {
                "question": "What is the purpose of the 308 Permanent Redirect status code in Section 15.4.9?",
                "expected_terms": ["308", "new permanent URI", "15.4.9"],
            },
            {
                "question": "How are conditional request header fields prioritized in Section 13.2.2 Precedence of Preconditions?",
                "expected_terms": ["13.2.2", "Precedence of Preconditions", "lost update"],
            },
            {
                "question": "When servers return 503 Service Unavailable or 3xx redirects, what does the Retry-After header convey?",
                "expected_terms": ["Retry-After", "503"],
            },
            {
                "question": "What defines Safe Methods in Section 9.2.1 regarding origin server state changes?",
                "expected_terms": ["Safe Methods", "read-only", "9.2.1"],
            },
            {
                "question": "What parts of a request message does the Vary response header describe?",
                "expected_terms": ["Vary", "wildcard member", "origin server"],
            },
            {
                "question": "When should a server return status code 413 Content Too Large and MAY it close the connection?",
                "expected_terms": ["413", "Content Too Large", "willing or able"],
            },
            {
                "question": "Why are HTTP responses to the HEAD method prohibited from including content?",
                "expected_terms": ["HEAD", "never include", "9.3.2"],
            },
            {
                "question": "How does HTTP represent protocol version numbers using major and minor digits?",
                "expected_terms": ["major version", "minor version"],
            },
        ],
    },
}


def ensure_public_corpus(
    cache_dir: str | Path = ".cache/benchmarks", corpus_keys: list[str] | None = None
) -> dict[str, Path]:
    """Downloads public evaluation documents into a local cache directory if not already present."""
    selected = (
        PUBLIC_BENCHMARK_CORPORA if corpus_keys is None else {k: PUBLIC_BENCHMARK_CORPORA[k] for k in corpus_keys}
    )
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}
    for key, spec in selected.items():
        dst = root / spec["filename"]
        if not dst.exists() or dst.stat().st_size == 0:
            logger.info("Downloading public benchmark document: %s", spec["url"])
            req = urllib.request.Request(spec["url"], headers={"User-Agent": "advanced-hybrid-rag-benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                dst.write_bytes(resp.read())
        resolved[key] = dst
    return resolved


__all__ = [
    "SAMPLE_BENCHMARK",
    "RESEARCH_PAPER_BENCHMARK",
    "PUBLIC_BENCHMARK_CORPORA",
    "ensure_public_corpus",
]
