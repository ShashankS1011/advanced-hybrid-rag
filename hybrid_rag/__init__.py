"""Public Python package namespace for Advanced Hybrid RAG Engine."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "1.4.4"

_EXPORTS: dict[str, tuple[str, str]] = {
    "RAGPipeline": ("src.pipeline", "RAGPipeline"),
    "HybridRAGClient": ("hybrid_rag.client", "HybridRAGClient"),
    "AsyncHybridRAGClient": ("hybrid_rag.client", "AsyncHybridRAGClient"),
    "HybridRAGMCPServer": ("hybrid_rag.mcp_server", "HybridRAGMCPServer"),
    "QueryCache": ("src.pipeline", "QueryCache"),
    "verify_answer_citations": ("src.pipeline", "verify_answer_citations"),
    "decompose_query": ("src.pipeline", "decompose_query"),
    "DocumentIngestor": ("src.ingest", "DocumentIngestor"),
    "IngestionError": ("src.exceptions", "IngestionError"),
    "HybridRetrieverBuilder": ("src.retriever", "HybridRetrieverBuilder"),
    "HybridFlashrankRetriever": ("src.retriever", "HybridFlashrankRetriever"),
    "HybridRetrieverAdapter": ("src.retriever", "HybridRetrieverAdapter"),
    "VectorBackend": ("src.retriever", "VectorBackend"),
    "RerankerBackend": ("src.retriever", "RerankerBackend"),
    "register_vector_backend": ("src.retriever", "register_vector_backend"),
    "register_reranker_backend": ("src.retriever", "register_reranker_backend"),
    "Settings": ("src.config", "Settings"),
    "settings": ("src.config", "settings"),
    "EvaluationReport": ("src.evaluate", "EvaluationReport"),
    "EvaluationSample": ("src.evaluate", "EvaluationSample"),
    "evaluate_rag_pipeline": ("src.evaluate", "evaluate_rag_pipeline"),
    "compare_retrieval_strategies": ("src.evaluate", "compare_retrieval_strategies"),
    "run_public_benchmark": ("src.evaluate", "run_public_benchmark"),
    "compute_faithfulness_score": ("src.evaluate", "compute_faithfulness_score"),
}

__all__ = ["__version__", *_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = target
    module = import_module(module_path)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
