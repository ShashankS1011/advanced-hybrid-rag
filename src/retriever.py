from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

# Ensure modern SQLite3 on Linux / Streamlit Community Cloud for ChromaDB
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    from langchain_classic.retrievers import EnsembleRetriever

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from src.config import settings
from src.utils import time_execution

if TYPE_CHECKING:
    from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


def normalize_scores(scores: Sequence[float]) -> list[float]:
    """Min-max normalizes retrieval scores to [0.0, 1.0].

    When all scores are equal (zero span), returns ``0.0`` for each item to
    avoid division by zero. Returns an empty list when ``scores`` is empty.
    """
    values = [float(score) for score in scores]
    if not values:
        return []
    min_score = min(values)
    max_score = max(values)
    span = max_score - min_score
    if span == 0.0:
        return [0.0] * len(values)
    return [(score - min_score) / span for score in values]


def compute_adaptive_weights(
    query: str, default_dense: float = 0.5, default_sparse: float = 0.5
) -> tuple[float, float]:
    """Analyzes query characteristics to dynamically balance dense semantic vs. sparse lexical search.

    - Queries with exact numbers, currency, dates, or tabular financial metrics
      tilt toward BM25 sparse lexical search (e.g. 0.3 dense / 0.7 sparse).
    - Conceptual, explanatory, or thematic questions tilt toward Chroma dense vector search
      (e.g. 0.7 dense / 0.3 sparse).
    - General queries retain default configured weights.
    """
    if not query or not str(query).strip():
        return default_dense, default_sparse

    q_lower = query.lower()

    # Numeric, currency, date, and exact metric indicators
    has_numbers = bool(re.search(r"\b\d+(\.\d+)?%?\b", query))
    has_currency = any(sym in query for sym in ["$", "€", "£", "¥", "usd", "eur", "inr"])
    has_quarters = bool(re.search(r"\bq[1-4]\b|\bfy\d{2,4}\b", q_lower))
    has_exact_metrics = bool(
        re.search(
            r"\b(net income|revenue|ebitda|margin|cash|expenses|balance|table|page|row|total|cost|price|shares)\b",
            q_lower,
        )
    )

    # Conceptual, summary, and strategic indicators
    has_conceptual = bool(
        re.search(
            r"\b(why|how|explain|describe|summarize|summary|overview|strategy|outlook|risks|headwinds|implications|analysis)\b",
            q_lower,
        )
    )

    if (has_numbers or has_currency or has_quarters or has_exact_metrics) and not has_conceptual:
        return 0.3, 0.7
    elif has_conceptual and not (has_numbers or has_currency or has_quarters):
        return 0.7, 0.3

    return default_dense, default_sparse


def apply_query_retrieval_settings(retriever: Any, query: str) -> tuple[float, float]:
    """Dynamically updates ensemble weights and reranker top_n for the given query when supported."""
    if settings.ENABLE_ADAPTIVE_RETRIEVAL and query:
        d_weight, s_weight = compute_adaptive_weights(query, settings.DENSE_WEIGHT, settings.SPARSE_WEIGHT)
    else:
        d_weight, s_weight = settings.DENSE_WEIGHT, settings.SPARSE_WEIGHT

    base_retriever = getattr(retriever, "base_retriever", retriever)
    if isinstance(base_retriever, EnsembleRetriever):
        base_retriever.weights = [d_weight, s_weight]

    if hasattr(retriever, "top_n") and isinstance(getattr(retriever, "top_n", None), int):
        retriever.top_n = max(1, int(settings.RERANK_TOP_N))

    compressor = getattr(retriever, "base_compressor", None)
    if compressor is not None and isinstance(getattr(compressor, "top_n", None), int):
        # Preserve enough reranked candidates for hybrid-rerank fusion unless using plain compression
        if isinstance(retriever, HybridFlashrankRetriever):
            compressor.top_n = max(12, int(settings.RERANK_TOP_N) * 3)
        else:
            compressor.top_n = max(1, int(settings.RERANK_TOP_N))

    return d_weight, s_weight


def select_with_mmr(scored: Sequence[tuple[float, Document]], top_n: int, diversity_weight: float) -> list[Document]:
    """Picks ``top_n`` documents by maximal marginal relevance (MMR).

    ``scored`` holds ``(relevance, document)`` pairs, most relevant first. Each step picks the document with the
    highest ``(1 - diversity_weight) * relevance - diversity_weight * similarity``, where ``similarity`` is the
    largest overlap with a document already picked. Overlap is the Jaccard index of the BM25 tokens, so it needs
    no extra model call and catches repeated wording, not paraphrases. A weight of 0.0 keeps the relevance order.
    """
    if diversity_weight <= 0.0:
        return [doc for _, doc in scored[:top_n]]

    remaining = [(score, doc, set(BM25RetrieverAdapter._tokenize(doc.page_content))) for score, doc in scored]
    similarity = [0.0] * len(remaining)
    selected: list[Document] = []
    while remaining and len(selected) < top_n:
        gains = [
            (1.0 - diversity_weight) * item[0] - diversity_weight * sim for item, sim in zip(remaining, similarity)
        ]
        best = gains.index(max(gains))
        _, doc, tokens = remaining.pop(best)
        similarity.pop(best)
        selected.append(doc)
        for idx, (_, _, other) in enumerate(remaining):
            union = len(tokens | other)
            if union:
                similarity[idx] = max(similarity[idx], len(tokens & other) / union)
    return selected


class HybridFlashrankRetriever(BaseRetriever):
    """Combines EnsembleRetriever candidates with FlashRank reranking and RRF rank-prior fusion.

    ``invoke(query, diversity_weight=...)`` selects the final documents with MMR over the whole reranked pool.
    """

    base_retriever: Any
    base_compressor: Any
    top_n: int = 4
    rerank_weight: float = 0.70
    similarity_threshold: float = 0.0

    @time_execution
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
        diversity_weight: float = 0.0,
    ) -> list[Document]:
        candidates = list(self.base_retriever.invoke(query))
        if not candidates:
            return []

        pool_size = len(candidates)
        if hasattr(self.base_compressor, "top_n"):
            self.base_compressor.top_n = pool_size

        rank_priors: dict[str, float] = {}
        for idx, doc in enumerate(candidates):
            sig = doc.page_content.strip()[:160]
            if sig not in rank_priors:
                rank_priors[sig] = 1.0 / (1.0 + 0.35 * idx)

        reranked = list(self.base_compressor.compress_documents(candidates, query))
        if not reranked:
            return candidates[: self.top_n]

        scored: list[tuple[float, Document]] = []
        prior_weight = max(0.0, 1.0 - self.rerank_weight)
        threshold = float(self.similarity_threshold or 0.0)
        query_terms = {
            token
            for token in BM25RetrieverAdapter._tokenize(query)
            if len(token) >= 3
            and token not in {"what", "were", "was", "the", "and", "for", "with", "from", "that", "this"}
        }
        for doc in reranked:
            sig = doc.page_content.strip()[:160]
            ce_score = float(doc.metadata.get("relevance_score", getattr(doc, "relevance_score", 0.0)) or 0.0)
            prior = rank_priors.get(sig, 0.0)
            doc_terms = set(BM25RetrieverAdapter._tokenize(doc.page_content))
            lexical_coverage = len(query_terms & doc_terms) / len(query_terms) if query_terms else 0.0
            # Split the non-reranker share between ensemble rank and direct
            # query coverage. This stops a title or author chunk outranking
            # the table row that contains the requested metric.
            blended = round(
                (self.rerank_weight * ce_score)
                + (prior_weight * 0.5 * prior)
                + (prior_weight * 0.5 * lexical_coverage),
                4,
            )
            doc.metadata["lexical_coverage"] = round(lexical_coverage, 4)
            if threshold > 0.0 and blended < threshold:
                continue
            doc.metadata["cross_encoder_score"] = round(ce_score, 4)
            doc.metadata["relevance_score"] = blended
            try:
                object.__setattr__(doc, "relevance_score", blended)
            except Exception:
                pass
            scored.append((blended, doc))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return select_with_mmr(scored, max(1, int(self.top_n)), diversity_weight)


class HybridRetrieverAdapter(BaseRetriever):
    """Retriever adapter enforcing an optional minimum similarity_threshold over wrapped results."""

    base_retriever: Any
    similarity_threshold: float = 0.0

    def __init__(
        self,
        base_retriever: Any,
        similarity_threshold: float = 0.0,
        **kwargs: Any,
    ):
        super().__init__(
            base_retriever=base_retriever,
            similarity_threshold=max(0.0, float(similarity_threshold)),
            **kwargs,
        )

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None
    ) -> list[Document]:
        docs = list(self.base_retriever.invoke(query))
        threshold = float(self.similarity_threshold or 0.0)
        if threshold <= 0.0:
            return docs
        kept: list[Document] = []
        for doc in docs:
            score = getattr(doc, "relevance_score", None)
            if score is None and isinstance(getattr(doc, "metadata", None), dict):
                score = doc.metadata.get("relevance_score")
            if isinstance(score, (int, float)) and float(score) < threshold:
                continue
            kept.append(doc)
        return kept


class BM25RetrieverAdapter(BaseRetriever):
    """A lightweight BM25 retriever with score-based filtering."""

    documents: list[Document]
    k: int = 12

    def __init__(
        self,
        documents: Sequence[Document],
        k: int,
        tokenized_docs: Sequence[Sequence[str]] | None = None,
        **kwargs: Any,
    ):
        docs_list = list(documents)
        super().__init__(documents=docs_list, k=max(1, int(k)), **kwargs)
        if tokenized_docs is not None and len(tokenized_docs) == len(docs_list):
            tokens = [list(toks) for toks in tokenized_docs]
        else:
            tokens = [self._tokenize(doc.page_content) for doc in self.documents]
        object.__setattr__(self, "_tokenized_docs", tokens)
        object.__setattr__(self, "_bm25", BM25Okapi(tokens))

    def save_index(self, file_path: str | Path, fingerprint: str = "") -> Path:
        """Persists the tokenized BM25 corpus and documents atomically as safe JSON."""
        target = Path(file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tokens = getattr(self, "_tokenized_docs", None)
        if tokens is None:
            tokens = [self._tokenize(doc.page_content) for doc in self.documents]
        payload = {
            "version": 1,
            "fingerprint": fingerprint,
            "documents": [
                {"page_content": doc.page_content, "metadata": dict(doc.metadata or {})} for doc in self.documents
            ],
            "tokenized_docs": tokens,
        }
        fd, tmp_path = tempfile.mkstemp(prefix=".bm25_", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            os.replace(tmp_path, target)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
        return target

    @classmethod
    def load_index(
        cls,
        file_path: str | Path,
        k: int,
        expected_fingerprint: str | None = None,
    ) -> BM25RetrieverAdapter | None:
        """Loads a persisted JSON BM25 corpus if present and matching the expected fingerprint."""
        target = Path(file_path)
        if not target.is_file():
            return None
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("version") != 1:
            return None
        if expected_fingerprint is not None and data.get("fingerprint") != expected_fingerprint:
            return None

        raw_docs = data.get("documents")
        raw_tokens = data.get("tokenized_docs")
        if (
            not isinstance(raw_docs, list)
            or not isinstance(raw_tokens, list)
            or len(raw_docs) != len(raw_tokens)
            or not raw_docs
        ):
            return None

        docs: list[Document] = []
        for entry in raw_docs:
            if not isinstance(entry, dict) or not isinstance(entry.get("page_content"), str):
                return None
            meta = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
            docs.append(Document(page_content=entry["page_content"], metadata=meta))
        return cls(docs, k=k, tokenized_docs=raw_tokens)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        lower = (text or "").lower()
        base_tokens = re.findall(r"\w+", lower)
        compound_tokens = re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)+%?", lower)
        metric_tokens = re.findall(r"(?:[$€£¥]\d+(?:[.,]\d+)?[kmb]?|\d+(?:\.\d+)?%)", lower)
        return metric_tokens + compound_tokens + base_tokens

    @time_execution
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None
    ) -> list[Document]:
        if not query or not str(query).strip():
            return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        bm25 = getattr(self, "_bm25", None)
        if bm25 is None:
            tokenized_docs = [self._tokenize(doc.page_content) for doc in self.documents]
            bm25 = BM25Okapi(tokenized_docs)
            object.__setattr__(self, "_bm25", bm25)

        scores = bm25.get_scores(tokenized_query)
        scored_pairs = [(idx, score) for idx, score in enumerate(scores) if score > 0.0]
        if not scored_pairs:
            q_set = set(tokenized_query)
            scored_pairs = [
                (idx, 1.0)
                for idx, doc in enumerate(self.documents)
                if q_set.intersection(self._tokenize(doc.page_content))
            ]
        if not scored_pairs:
            return []

        ranked_pairs = sorted(scored_pairs, key=lambda pair: pair[1], reverse=True)[: self.k]
        return [self.documents[idx] for idx, _ in ranked_pairs]


@runtime_checkable
class VectorBackend(Protocol):
    """Protocol for pluggable dense vector backends (e.g. Chroma, Qdrant, pgvector)."""

    def as_retriever(
        self,
        documents: Sequence[Document],
        collection_name: str,
        embeddings: Any,
        k: int,
    ) -> Any: ...


@runtime_checkable
class RerankerBackend(Protocol):
    """Protocol for pluggable cross-encoder or lightweight reranker backends."""

    def build_compressor(self, model_name: str, top_n: int) -> Any: ...


class ChromaVectorBackend:
    """Default local persistent ChromaDB vector backend."""

    def __init__(self, persist_directory: str | None = None) -> None:
        self.persist_directory = persist_directory

    def as_retriever(
        self,
        documents: Sequence[Document],
        collection_name: str,
        embeddings: Any,
        k: int,
    ) -> Any:
        from langchain_chroma import Chroma

        persist_dir = str(Path(self.persist_directory or settings.CHROMA_DB_DIR))
        vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
            collection_name=collection_name,
        )
        docs_list = list(documents)
        if vectorstore._collection.count() == 0:
            batch_size = 500
            for start_idx in range(0, len(docs_list), batch_size):
                vectorstore.add_documents(docs_list[start_idx : start_idx + batch_size])
        return vectorstore.as_retriever(search_kwargs={"k": k})


class FlashrankRerankerBackend:
    """Default FlashRank cross-encoder reranker backend."""

    def build_compressor(self, model_name: str, top_n: int) -> Any:
        from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank

        try:
            from flashrank import Ranker

            FlashrankRerank.model_rebuild(_types_namespace={"Ranker": Ranker})
        except Exception:
            pass
        return FlashrankRerank(model=model_name, top_n=top_n)


class NoOpRerankerBackend:
    """Pass-through reranker backend for latency-sensitive or offline deployments."""

    class _PassThroughCompressor:
        def __init__(self, top_n: int) -> None:
            self.top_n = top_n

        def compress_documents(self, documents: Sequence[Document], query: str) -> list[Document]:
            return list(documents)[: self.top_n]

    def build_compressor(self, model_name: str, top_n: int) -> Any:
        return self._PassThroughCompressor(top_n=top_n)


_VECTOR_BACKENDS: dict[str, Callable[[], VectorBackend]] = {"chroma": ChromaVectorBackend}
_RERANKER_BACKENDS: dict[str, Callable[[], RerankerBackend]] = {
    "flashrank": FlashrankRerankerBackend,
    "none": NoOpRerankerBackend,
    "noop": NoOpRerankerBackend,
}


def register_vector_backend(name: str, factory: Callable[[], VectorBackend]) -> None:
    """Registers a custom VectorBackend factory by name."""
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("Vector backend name cannot be empty.")
    _VECTOR_BACKENDS[key] = factory


def register_reranker_backend(name: str, factory: Callable[[], RerankerBackend]) -> None:
    """Registers a custom RerankerBackend factory by name."""
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("Reranker backend name cannot be empty.")
    _RERANKER_BACKENDS[key] = factory


class HybridRetrieverBuilder:
    """Builds a hybrid retriever with pluggable vector/reranker backends and isolated collections."""

    _embeddings_cache: HuggingFaceEmbeddings | None = None
    _embeddings_lock = threading.Lock()

    def __init__(
        self,
        documents: list[Document],
        collection_name: str | None = None,
        vector_backend: VectorBackend | None = None,
        reranker_backend: RerankerBackend | None = None,
    ):
        if not documents:
            raise ValueError("At least one document is required to build the retriever.")
        self.documents = documents

        # Isolate Chroma collection across workspaces and embedding model dimensions
        unique_doc_ids = sorted({str(d.metadata.get("doc_id")) for d in documents if d.metadata.get("doc_id")})
        embed_tag = hashlib.sha256(settings.EMBEDDING_MODEL.encode("utf-8")).hexdigest()[:6]
        if collection_name:
            self.collection_name = collection_name
        elif len(unique_doc_ids) == 1:
            self.collection_name = f"{settings.CHROMA_COLLECTION_NAME}_{unique_doc_ids[0]}_{embed_tag}"
        elif len(unique_doc_ids) > 1:
            combined_hash = hashlib.sha256("|".join(unique_doc_ids).encode("utf-8")).hexdigest()[:16]
            self.collection_name = f"{settings.CHROMA_COLLECTION_NAME}_ws_{combined_hash}_{embed_tag}"
        else:
            self.collection_name = f"{settings.CHROMA_COLLECTION_NAME}_{embed_tag}"

        if vector_backend is not None:
            self.vector_backend = vector_backend
        else:
            vb_name = (getattr(settings, "VECTOR_BACKEND", "chroma") or "chroma").strip().lower()
            vb_factory = _VECTOR_BACKENDS.get(vb_name)
            if vb_factory is None:
                raise ValueError(f"Unsupported VECTOR_BACKEND: '{vb_name}'. Available: {sorted(_VECTOR_BACKENDS)}")
            self.vector_backend = vb_factory()

        if reranker_backend is not None:
            self.reranker_backend = reranker_backend
        else:
            rb_name = (getattr(settings, "RERANKER_BACKEND", "flashrank") or "flashrank").strip().lower()
            rb_factory = _RERANKER_BACKENDS.get(rb_name)
            if rb_factory is None:
                raise ValueError(f"Unsupported RERANKER_BACKEND: '{rb_name}'. Available: {sorted(_RERANKER_BACKENDS)}")
            self.reranker_backend = rb_factory()

        self.embeddings = self._get_or_create_embeddings()

    @classmethod
    def _get_or_create_embeddings(cls) -> HuggingFaceEmbeddings:
        if cls._embeddings_cache is None:
            with cls._embeddings_lock:
                if cls._embeddings_cache is None:
                    from langchain_huggingface import HuggingFaceEmbeddings

                    cls._embeddings_cache = HuggingFaceEmbeddings(
                        model_name=settings.EMBEDDING_MODEL,
                        model_kwargs={"device": settings.DEVICE},
                        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
                    )
        return cls._embeddings_cache

    @classmethod
    def clear_embeddings_cache(cls) -> int:
        """Clears the cached embeddings singleton.

        Returns 1 if a cached instance was removed, or 0 if the cache was
        already empty. Safe to call repeatedly; the next call to
        ``_get_or_create_embeddings`` creates a fresh instance.
        """
        with cls._embeddings_lock:
            if cls._embeddings_cache is None:
                return 0
            cls._embeddings_cache = None
            return 1

    def _build_dense_retriever(self):
        """Initializes dense vector search via the configured VectorBackend."""
        return self.vector_backend.as_retriever(
            self.documents,
            self.collection_name,
            self.embeddings,
            settings.DENSE_K,
        )

    @staticmethod
    def _compute_chunks_fingerprint(documents: Sequence[Document]) -> str:
        hasher = hashlib.sha256()
        hasher.update(str(len(documents)).encode("utf-8"))
        for doc in documents:
            meta = doc.metadata or {}
            hasher.update(str(meta.get("doc_id", "")).encode("utf-8"))
            hasher.update(str(meta.get("source_file", "")).encode("utf-8"))
            hasher.update(str(meta.get("page_number", "")).encode("utf-8"))
            hasher.update(doc.page_content.encode("utf-8"))
        return hasher.hexdigest()

    def _build_sparse_retriever(self):
        """Initializes a BM25 keyword retriever with safe JSON disk persistence per collection."""
        cache_path = Path(settings.CHROMA_DB_DIR) / "bm25_cache" / f"{self.collection_name}.json"
        fingerprint = self._compute_chunks_fingerprint(self.documents)
        cached = BM25RetrieverAdapter.load_index(cache_path, settings.SPARSE_K, expected_fingerprint=fingerprint)
        if cached is not None:
            logger.info("Loaded persisted BM25 index from cache: %s", cache_path)
            return cached

        adapter = BM25RetrieverAdapter(self.documents, settings.SPARSE_K)
        try:
            adapter.save_index(cache_path, fingerprint=fingerprint)
        except OSError as exc:
            logger.debug("Skipping BM25 index cache write: %s", exc)
        return adapter

    def _build_fallback_retriever(self, query: str = ""):
        """Builds a hybrid ensemble retriever using static or adaptive weights."""
        dense = self._build_dense_retriever()
        sparse = self._build_sparse_retriever()
        if settings.ENABLE_ADAPTIVE_RETRIEVAL and query:
            d_weight, s_weight = compute_adaptive_weights(query, settings.DENSE_WEIGHT, settings.SPARSE_WEIGHT)
            weights = [d_weight, s_weight]
        else:
            weights = [settings.DENSE_WEIGHT, settings.SPARSE_WEIGHT]
        return EnsembleRetriever(retrievers=[dense, sparse], weights=weights)

    def build_adaptive_ensemble(self, query: str = "") -> EnsembleRetriever:
        """Explicitly builds an EnsembleRetriever with weights tuned to the query characteristics."""
        return self._build_fallback_retriever(query)

    def get_hybrid_reranked_retriever(self) -> Any:
        """Combines dense + sparse retrievers and reranks top candidates with the configured RerankerBackend."""
        ensemble = self._build_fallback_retriever()

        if isinstance(self.reranker_backend, FlashrankRerankerBackend):
            try:
                compressor = self.reranker_backend.build_compressor(
                    model_name=settings.RERANK_MODEL,
                    top_n=min(max(12, settings.RERANK_TOP_N * 3), len(self.documents)),
                )
            except ImportError:
                logger.warning("FlashRank reranker is unavailable; using hybrid fallback retriever.")
                return ensemble
        else:
            compressor = self.reranker_backend.build_compressor(
                model_name=settings.RERANK_MODEL,
                top_n=min(max(12, settings.RERANK_TOP_N * 3), len(self.documents)),
            )

        try:
            hybrid_retriever = HybridFlashrankRetriever(
                base_retriever=ensemble,
                base_compressor=compressor,
                top_n=min(settings.RERANK_TOP_N, len(self.documents)),
                similarity_threshold=float(getattr(settings, "SCORE_THRESHOLD", 0.0) or 0.0),
            )
            logger.info(
                "Hybrid + %s retriever initialized successfully for collection: %s",
                type(self.reranker_backend).__name__,
                self.collection_name,
            )
            return hybrid_retriever
        except Exception as exc:  # pragma: no cover - exercised in runtime integration
            logger.warning("Reranking initialization failed, using hybrid fallback retriever. Error: %s", exc)
            return ensemble


def purge_collection_artifacts(
    doc_id: str,
    chroma_dir: str | Path | None = None,
    collection_prefix: str | None = None,
) -> dict[str, int]:
    """Deletes persisted Chroma collections, BM25 cache JSON, and chunk cache JSON for a doc_id."""
    root = Path(chroma_dir or settings.CHROMA_DB_DIR)
    prefix = collection_prefix or settings.CHROMA_COLLECTION_NAME
    counts = {"collections_deleted": 0, "bm25_files_deleted": 0, "chunk_files_deleted": 0}
    if not doc_id or not root.exists():
        return counts

    target_markers = (f"{prefix}_{doc_id}_", f"{prefix}_ws_{doc_id}_")
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(root))
        for col in client.list_collections():
            col_name = getattr(col, "name", str(col))
            if any(col_name.startswith(marker) for marker in target_markers) or col_name == f"{prefix}_{doc_id}":
                client.delete_collection(name=col_name)
                counts["collections_deleted"] += 1
    except Exception as exc:
        logger.debug("Skipping Chroma collection purge for %s: %s", doc_id, exc)

    bm25_dir = root / "bm25_cache"
    if bm25_dir.is_dir():
        for json_file in bm25_dir.glob("*.json"):
            if any(json_file.name.startswith(marker) for marker in target_markers) or doc_id in json_file.stem:
                try:
                    json_file.unlink()
                    counts["bm25_files_deleted"] += 1
                except OSError:
                    pass

    chunk_dir = root / "chunk_cache"
    if chunk_dir.is_dir():
        for json_file in chunk_dir.glob("*.json"):
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("doc_id") == doc_id:
                    json_file.unlink()
                    counts["chunk_files_deleted"] += 1
            except (OSError, ValueError):
                pass

    return counts
