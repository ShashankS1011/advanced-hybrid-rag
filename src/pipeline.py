import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
from collections import OrderedDict
from collections.abc import AsyncGenerator, Generator, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from time import monotonic, perf_counter

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from src.config import settings
from src.llm_providers import OpenAICompatibleChatModel, build_chat_model
from src.prompts import CONDENSE_QUESTION_PROMPT, QA_SYSTEM_PROMPT
from src.security import sanitize_retrieved_context
from src.utils import strip_page_citations

logger = logging.getLogger(__name__)


class QueryCache:
    """Thread-safe LRU in-memory cache with TTL expiration and optional near-duplicate semantic matching."""

    _SEMANTIC_STOPWORDS = frozenset(
        {"the", "a", "an", "is", "was", "were", "are", "what", "when", "where", "how", "which", "of", "in", "on", "to"}
    )

    def __init__(
        self,
        max_size: int = 128,
        ttl_seconds: float | None = None,
        semantic_threshold: float | None = None,
    ):
        self.max_size = max(1, int(max_size))
        self.ttl_seconds = float(settings.CACHE_TTL_SECONDS if ttl_seconds is None else ttl_seconds)
        self.semantic_threshold = float(
            settings.CACHE_SEMANTIC_THRESHOLD if semantic_threshold is None else semantic_threshold
        )
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple[str, str], tuple[float, dict[str, object]]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _normalize(query: str) -> str:
        return " ".join((query or "").strip().lower().split())

    @classmethod
    def _semantic_signature(cls, normalized_key: str) -> tuple[str, set[str], set[str]]:
        base_query, _, scope_suffix = normalized_key.partition("||")
        numbers = set(re.findall(r"\d+(?:\.\d+)?", base_query))
        tokens = {
            tok for tok in re.findall(r"[a-z0-9]+", base_query) if tok not in cls._SEMANTIC_STOPWORDS and len(tok) >= 2
        }
        return scope_suffix, numbers, tokens

    def get(self, doc_id: str, query: str) -> dict[str, object] | None:
        normalized = self._normalize(query)
        key = (doc_id, normalized)
        now = monotonic()
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None:
                expires_at, payload = entry
                if expires_at > 0.0 and now > expires_at:
                    self._cache.pop(key, None)
                    self.misses += 1
                    return None
                self._cache.move_to_end(key)
                self.hits += 1
                return payload

            threshold = float(self.semantic_threshold)
            if 0.0 < threshold < 1.0:
                req_suffix, req_nums, req_tokens = self._semantic_signature(normalized)
                if len(req_tokens) >= 3:
                    best_key: tuple[str, str] | None = None
                    best_score = 0.0
                    expired_keys: list[tuple[str, str]] = []
                    for candidate_key, (expires_at, _) in self._cache.items():
                        if candidate_key[0] != doc_id:
                            continue
                        if expires_at > 0.0 and now > expires_at:
                            expired_keys.append(candidate_key)
                            continue
                        cand_suffix, cand_nums, cand_tokens = self._semantic_signature(candidate_key[1])
                        if cand_suffix != req_suffix or req_nums != cand_nums or not cand_tokens:
                            continue
                        overlap = len(req_tokens.intersection(cand_tokens)) / len(req_tokens.union(cand_tokens))
                        if overlap >= threshold and overlap > best_score:
                            best_score = overlap
                            best_key = candidate_key
                    for exp_k in expired_keys:
                        self._cache.pop(exp_k, None)
                    if best_key is not None:
                        _, payload = self._cache[best_key]
                        self._cache.move_to_end(best_key)
                        self.hits += 1
                        return payload

            self.misses += 1
            return None

    def set(self, doc_id: str, query: str, data: dict[str, object]) -> None:
        key = (doc_id, self._normalize(query))
        expires_at = (monotonic() + self.ttl_seconds) if self.ttl_seconds > 0.0 else 0.0
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = (expires_at, data)
            while len(self._cache) > self.max_size:
                self._cache.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self.hits = 0
            self.misses = 0

    def evict_doc(self, doc_id: str) -> int:
        """Removes all cached entries for a specific document or workspace ID."""
        with self._lock:
            stale_keys = [key for key in self._cache if key[0] == doc_id]
            for key in stale_keys:
                self._cache.pop(key, None)
            return len(stale_keys)

    def stats(self) -> dict[str, object]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._cache),
                "max_size": self.max_size,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total else 0.0,
            }


_INTERROGATIVE_STARTERS = frozenset({"what", "how", "why", "when", "where", "who", "which"})


def _leading_word(token: str) -> str:
    """Extracts the leading alphanumeric/underscore identifier prefix of a token."""
    chars: list[str] = []
    for ch in token.lower():
        if ch.isalnum() or ch == "_":
            chars.append(ch)
        else:
            break
    return "".join(chars)


def _split_interrogative_conjunctions(text: str) -> list[str]:
    """Splits compound clauses at ', and <interrogative>' in O(n) time without regex backtracking."""
    tokens = text.split()
    clauses: list[str] = []
    start = 0
    for idx in range(1, len(tokens) - 1):
        if tokens[idx].lower() == "and" and _leading_word(tokens[idx + 1]) in _INTERROGATIVE_STARTERS:
            left_tokens = tokens[start:idx]
            left_tokens[-1] = left_tokens[-1].rstrip(",")
            clause = " ".join(left_tokens).strip()
            if len(clause) > 8:
                clauses.append(clause)
            start = idx + 1

    if start == 0:
        return []
    tail = " ".join(tokens[start:]).strip()
    if len(tail) > 8:
        clauses.append(tail)
    return clauses


def decompose_query(query: str) -> list[str]:
    """Decomposes compound questions with multiple inquiry clauses into distinct search sub-queries."""
    clean = (query or "").strip()
    if not clean:
        return []

    # Check for multiple question marks
    if clean.count("?") > 1:
        parts = [f"{p.strip()}?" for p in clean.split("?") if p.strip()]
        if len(parts) > 1:
            return parts

    # Check for compound semicolons
    if ";" in clean:
        parts = [p.strip() for p in clean.split(";") if len(p.strip()) > 5]
        if len(parts) > 1:
            return parts

    # Split compound interrogative clauses joined by ", and what/how/why/..."
    conj_parts = _split_interrogative_conjunctions(clean)
    if len(conj_parts) > 1:
        return conj_parts

    return [clean]


_EVIDENCE_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "identified",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "or",
        "please",
        "primary",
        "recorded",
        "show",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "total",
        "versus",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def _stem_evidence_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _evidence_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for raw in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", (text or "").lower()):
        if raw in _EVIDENCE_STOPWORDS or (len(raw) < 3 and not any(ch.isdigit() for ch in raw)):
            continue
        terms.add(_stem_evidence_token(raw))
    return terms


def _evidence_numbers(text: str) -> set[str]:
    return {
        value.rstrip("0").rstrip(".") if "." in value else value for value in re.findall(r"\d+(?:\.\d+)?", text or "")
    }


def _clean_evidence_segment(segment: str) -> str:
    clean = re.sub(r"\s+", " ", segment or "").strip(" \t\r\n|")
    clean = re.sub(r"\s*\|\s*", " · ", clean)
    clean = re.sub(r"(?:\s*·\s*){2,}", " · ", clean)
    return clean.strip(" ·")


def _evidence_segments(text: str) -> list[str]:
    segments: list[str] = []
    for line in re.split(r"\n+", text or ""):
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", line) if part.strip()]
        segments.extend(parts or [line])
    cleaned = [_clean_evidence_segment(segment) for segment in segments]
    cleaned = [segment for segment in cleaned if len(segment) >= 8 and len(re.findall(r"[A-Za-z0-9]", segment)) >= 3]
    # Table headers and value rows are separate lines. Adjacent pairs let the
    # metric label, period, and value compete as one supporting passage.
    pairs = [f"{left} · {right}" for left, right in zip(cleaned, cleaned[1:]) if len(left) + len(right) <= 520]
    return cleaned + pairs


def _best_evidence_segment(query: str, text: str) -> tuple[str, float]:
    query_terms = _evidence_terms(query)
    query_numbers = _evidence_numbers(query)
    candidates = _evidence_segments(text)
    if not candidates:
        compact = _clean_evidence_segment(text)
        return compact[:380], 0.0
    best_segment = candidates[0]
    best_score = -1.0
    for segment in candidates:
        segment_terms = _evidence_terms(segment)
        coverage = len(query_terms & segment_terms) / len(query_terms) if query_terms else 0.0
        number_bonus = 0.0
        if query_numbers:
            number_bonus = 0.15 * (len(query_numbers & _evidence_numbers(segment)) / len(query_numbers))
        value_bonus = 0.05 if re.search(r"[$€£¥]\s?\d|\d+(?:\.\d+)?\s?%", segment) else 0.0
        metadata_penalty = 0.0
        lowered = segment.lower()
        if re.search(r"\b(author|prepared by|date|version|page \d+)\b", lowered) and not re.search(
            r"\b(author|date|version)\b", (query or "").lower()
        ):
            metadata_penalty = 0.35
        length_penalty = min(0.12, max(0, len(segment) - 260) / 3000)
        score = coverage + number_bonus + value_bonus - metadata_penalty - length_penalty
        if score > best_score:
            best_score = score
            best_segment = segment
    return best_segment[:420].rstrip(), max(0.0, best_score)


def assess_evidence_support(user_query: str, retrieved_docs: Sequence[object]) -> dict[str, object]:
    """Estimates whether retrieved passages actually answer the question.

    Retrieval always returns nearest neighbours, even for questions the document
    cannot answer. Term coverage prevents those neighbours being presented as
    verified evidence merely because a page citation exists.
    """
    query_terms = _evidence_terms(user_query)
    if not retrieved_docs:
        return {"supported": False, "coverage": 0.0, "best_score": 0.0, "reason": "no_evidence"}
    combined_terms: set[str] = set()
    scores: list[float] = []
    for doc in retrieved_docs:
        if isinstance(doc, dict):
            text = str(doc.get("text") or "")
            score = doc.get("score")
        else:
            text = str(getattr(doc, "page_content", "") or "")
            score = getattr(doc, "relevance_score", None)
            if score is None and isinstance(getattr(doc, "metadata", None), dict):
                score = doc.metadata.get("relevance_score")
        combined_terms.update(_evidence_terms(text))
        if isinstance(score, (int, float)):
            scores.append(float(score))
    coverage = len(query_terms & combined_terms) / len(query_terms) if query_terms else 0.0
    best_score = max(scores) if scores else 0.0
    if not query_terms:
        supported = bool(retrieved_docs)
        reason = "generic_query"
    elif coverage == 0.0:
        supported = False
        reason = "no_query_terms_in_evidence"
    elif coverage < 0.34 and best_score < 0.72:
        supported = False
        reason = "weak_evidence"
    else:
        supported = True
        reason = "supported"
    return {
        "supported": supported,
        "coverage": round(coverage, 4),
        "best_score": round(best_score, 4),
        "reason": reason,
    }


def _find_best_evidence_span(
    claim_text: str, page_sources: Sequence[tuple[str, str] | tuple[str, str, int]]
) -> dict[str, object] | None:
    """Matches a cited claim to the source segment that best supports it."""
    claim_terms = _evidence_terms(claim_text)
    if not claim_terms:
        return None
    best_score = 0.0
    best_file = "Document"
    best_quote = ""
    best_source_index: int | None = None
    for entry in page_sources:
        src_file, text = entry[0], entry[1]
        source_index = entry[2] if len(entry) > 2 else None
        quote, score = _best_evidence_segment(claim_text, text)
        if quote and score > best_score:
            best_score = score
            best_file = src_file
            best_quote = quote[:320]
            best_source_index = source_index
    if not best_quote or best_score <= 0.0:
        return None
    result: dict[str, object] = {
        "file": best_file,
        "quote": best_quote,
        "overlap_score": round(min(1.0, best_score), 4),
    }
    if best_source_index is not None:
        result["source_index"] = best_source_index
    return result


def verify_answer_citations(answer: str, sources: Sequence[object]) -> dict[str, object]:
    """Verifies that [Page X] citations correspond to retrieved sources and extracts quote spans."""
    cited_pages: list[int] = []
    for raw_page in re.findall(r"\[Page\s+(\d+)", answer or "", re.IGNORECASE):
        page_num = int(raw_page)
        if page_num not in cited_pages:
            cited_pages.append(page_num)

    available_pages: set[int] = set()
    sources_by_page: dict[int, list[tuple[str, str, int]]] = {}
    for source_index, src in enumerate(sources or []):
        page_val = None
        src_file = "Document"
        src_text = ""
        if isinstance(src, dict):
            page_val = src.get("page")
            src_file = str(src.get("file") or "Document")
            src_text = str(src.get("text") or "")
        else:
            meta = getattr(src, "metadata", {}) or {}
            page_val = meta.get("page_number")
            src_file = str(meta.get("source_file") or "Document")
            src_text = str(getattr(src, "page_content", "") or "")
        resolved_page: int | None = None
        if isinstance(page_val, int):
            resolved_page = page_val
        elif isinstance(page_val, str) and page_val.isdigit():
            resolved_page = int(page_val)
        if resolved_page is not None:
            available_pages.add(resolved_page)
            sources_by_page.setdefault(resolved_page, []).append((src_file, src_text, source_index))

    valid_pages = [p for p in cited_pages if p in available_pages]
    unverified_pages = [p for p in cited_pages if p not in available_pages]

    evidence_spans: list[dict[str, object]] = []
    seen_spans: set[tuple[object, object, object]] = set()
    for sent in [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer or "") if s.strip()]:
        sent_pages = [int(p) for p in re.findall(r"\[Page\s+(\d+)", sent, re.IGNORECASE)]
        if not sent_pages:
            continue
        clean_claim = strip_page_citations(sent).strip()
        for pg in sent_pages:
            page_entries = sources_by_page.get(pg, [])
            if not page_entries:
                continue
            matched = _find_best_evidence_span(clean_claim, page_entries)
            if matched:
                span_key = (pg, matched.get("source_index"), matched.get("quote"))
                if span_key not in seen_spans:
                    seen_spans.add(span_key)
                    evidence_spans.append({"page": pg, "claim": clean_claim, **matched})

    lowered_answer = (answer or "").lower()
    abstained = any(
        phrase in lowered_answer
        for phrase in (
            "could not find",
            "couldn't find",
            "cannot find sufficient information",
            "not enough evidence",
            "insufficient evidence",
        )
    )
    strongest_overlap = max((float(span.get("overlap_score", 0.0) or 0.0) for span in evidence_spans), default=0.0)
    if abstained:
        status = "insufficient"
        grounded = False
    elif not cited_pages:
        status = "uncited"
        grounded = False
    elif unverified_pages:
        status = "unverified"
        grounded = False
    elif any(text.strip() for page in valid_pages for _file, text, _index in sources_by_page.get(page, [])) and (
        not evidence_spans or strongest_overlap < 0.18
    ):
        status = "weak"
        grounded = False
    else:
        status = "verified"
        grounded = True

    payload = {
        "status": status,
        "grounded": grounded,
        "cited_pages": cited_pages,
        "valid_pages": valid_pages,
        "unverified_pages": unverified_pages,
    }
    if evidence_spans:
        payload["evidence_spans"] = evidence_spans
    return payload


_OPTIONAL_LLM_INIT: ContextVar[bool] = ContextVar("_OPTIONAL_LLM_INIT", default=False)


@contextmanager
def optional_llm_init() -> Iterator[None]:
    """Allows callers that support retrieval-only fallback to instantiate RAGPipeline without LLM keys."""
    token = _OPTIONAL_LLM_INIT.set(True)
    try:
        yield
    finally:
        _OPTIONAL_LLM_INIT.reset(token)


def format_retrieval_only_answer(
    user_query: str,
    retrieved_docs: Sequence[object],
    notice: str | None = None,
    max_excerpt_chars: int = 380,
) -> str:
    """Builds a deterministic evidence summary when running without an LLM.

    Weak nearest neighbours are labelled as insufficient evidence instead of
    being dressed up as a verified answer.
    """
    if not retrieved_docs:
        return "I couldn't find relevant information in the supplied document."

    support = assess_evidence_support(user_query, retrieved_docs)
    prepared: list[tuple[int, str, float | None, str, float]] = []
    for doc in retrieved_docs:
        if isinstance(doc, dict):
            meta = {}
            page = int(doc.get("page", 1) or 1)
            source_file = os.path.basename(str(doc.get("file", "Document") or "Document"))
            raw_text = str(doc.get("text") or "")
            score = doc.get("score")
        else:
            meta = getattr(doc, "metadata", None) or {}
            if not isinstance(meta, dict):
                meta = {}
            page = int(meta.get("page_number", 1) or 1)
            source_file = os.path.basename(str(meta.get("source_file", "Document") or "Document"))
            raw_text = str(getattr(doc, "page_content", "") or "")
            score = getattr(doc, "relevance_score", None)
            if score is None:
                score = meta.get("relevance_score")
        safe_text = sanitize_retrieved_context(raw_text)
        excerpt, segment_score = _best_evidence_segment(user_query, safe_text)
        if len(excerpt) > max_excerpt_chars:
            excerpt = excerpt[:max_excerpt_chars].rstrip() + "..."
        numeric_score = float(score) if isinstance(score, (int, float)) else None
        prepared.append((page, source_file, numeric_score, excerpt, segment_score))

    if not support["supported"]:
        lines = [
            "**I could not find a clear answer in this document.**",
            "",
            "The closest matching text is below. It does not prove an answer.",
        ]
        for page, source_file, score, excerpt, _segment_score in prepared[:3]:
            score_tag = f" · match {score:.3f}" if score is not None else ""
            lines.append(f"- Closest match in `{source_file}`, page {page}{score_tag}: {excerpt}")
        return "\n".join(lines)

    header = notice.strip() if notice else "What the document says:"
    lines = [f"**{header}**", ""]
    best_segment_score = max((item[4] for item in prepared), default=0.0)
    segment_floor = max(0.34, best_segment_score * 0.55)
    cited = [item for item in prepared if item[4] >= segment_floor] or prepared[:1]
    for page, source_file, score, excerpt, _segment_score in cited:
        score_tag = f" · match {score:.3f}" if score is not None else ""
        lines.append(f"- [Page {page}] (`{source_file}`{score_tag}): {excerpt}")
    return "\n".join(lines)


class RAGPipeline:
    """End-to-End Hybrid RAG Pipeline with Conversational Context, Reranking & Streaming."""

    _shared_cache = QueryCache()

    @staticmethod
    def _compute_chunk_cache_key(
        file_paths: Sequence[str],
        hashes: Sequence[str],
        chunk_size: int,
        chunk_overlap: int,
    ) -> str:
        seen: set[str] = set()
        unique_hashes: list[str] = []
        for h in hashes:
            if h not in seen:
                seen.add(h)
                unique_hashes.append(h)
        payload = {
            "files": unique_hashes,
            "chunk_size": int(chunk_size),
            "chunk_overlap": int(chunk_overlap),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _load_cached_chunks(cache_path: Path, expected_key: str) -> tuple[list[Document], int, str] | None:
        if not cache_path.is_file():
            return None
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("version") != 1 or data.get("fingerprint") != expected_key:
            return None
        raw_chunks = data.get("chunks")
        if not isinstance(raw_chunks, list) or not raw_chunks:
            return None
        chunks: list[Document] = []
        for entry in raw_chunks:
            if not isinstance(entry, dict) or not isinstance(entry.get("page_content"), str):
                return None
            meta = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
            chunks.append(Document(page_content=entry["page_content"], metadata=meta))
        doc_pages = int(data.get("document_pages") or len(chunks))
        doc_id = str(data.get("doc_id") or "default")
        return chunks, doc_pages, doc_id

    @staticmethod
    def _save_cached_chunks(
        cache_path: Path,
        fingerprint: str,
        chunks: Sequence[Document],
        document_pages: int,
        doc_id: str,
    ) -> None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "fingerprint": fingerprint,
                "document_pages": int(document_pages),
                "doc_id": doc_id,
                "chunks": [{"page_content": c.page_content, "metadata": dict(c.metadata or {})} for c in chunks],
            }
            fd, tmp_path = tempfile.mkstemp(prefix=".chunks_", suffix=".tmp", dir=str(cache_path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(payload, handle)
                os.replace(tmp_path, cache_path)
            except Exception:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                raise
        except Exception as exc:
            logger.debug("Skipping chunk cache save: %s", exc)

    def __init__(
        self,
        document_path: str | Sequence[str],
        require_llm: bool | None = None,
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        must_require_llm = (not _OPTIONAL_LLM_INIT.get()) if require_llm is None else require_llm
        if must_require_llm:
            settings.validate_runtime_configuration()
        raw_paths = [document_path] if isinstance(document_path, (str, os.PathLike)) else list(document_path)
        if not raw_paths:
            raise ValueError("At least one document path is required.")

        safe_paths: list[str] = []
        for p in raw_paths:
            safe_p = os.path.normpath(str(p))
            if not os.path.isfile(safe_p):
                raise FileNotFoundError(f"File not found: {safe_p}")
            safe_paths.append(safe_p)

        from src.ingest import DocumentIngestor, compute_file_hash
        from src.retriever import HybridRetrieverBuilder

        ingestor = DocumentIngestor(
            chunk_size=settings.CHUNK_SIZE if chunk_size is None else chunk_size,
            chunk_overlap=settings.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap,
        )

        file_hashes = [compute_file_hash(p) for p in safe_paths]
        cache_key = self._compute_chunk_cache_key(
            safe_paths,
            file_hashes,
            ingestor.chunk_size,
            ingestor.chunk_overlap,
        )
        cache_path = Path(settings.CHROMA_DB_DIR) / "chunk_cache" / f"{cache_key}.json"
        cached = self._load_cached_chunks(cache_path, cache_key)

        if cached is not None:
            self.chunks, doc_pages, resolved_doc_id = cached
            logger.info("Loaded %s cached chunks from %s", len(self.chunks), cache_path.name)
        else:
            docs = ingestor.load_documents(safe_paths)
            self.chunks = ingestor.chunk_documents(docs)
            if not self.chunks:
                raise ValueError("No content could be extracted from the provided document(s).")
            doc_pages = len(docs)
            unique_ids = sorted({str(c.metadata.get("doc_id")) for c in self.chunks if c.metadata.get("doc_id")})
            if len(unique_ids) > 1:
                resolved_doc_id = hashlib.sha256("|".join(unique_ids).encode("utf-8")).hexdigest()[:16]
            elif unique_ids:
                resolved_doc_id = unique_ids[0]
            else:
                resolved_doc_id = "default"
            self._save_cached_chunks(cache_path, cache_key, self.chunks, doc_pages, resolved_doc_id)

        self.document_path = safe_paths[0]
        self.document_paths = safe_paths
        self.doc_id = resolved_doc_id

        builder = HybridRetrieverBuilder(self.chunks)
        self.retriever = builder.get_hybrid_reranked_retriever()
        self.llm = self._build_llm() if settings.is_provider_configured() else None
        self.cache = self._shared_cache
        self.metrics = {
            "document_pages": doc_pages,
            "chunks_created": len(self.chunks),
            "document_count": len(safe_paths),
            "doc_id": self.doc_id,
        }

    def _build_llm(
        self,
        max_tokens: int | None = None,
        provider: str | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> BaseChatModel:
        return build_chat_model(
            max_tokens=max_tokens,
            provider=provider,
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
        )

    def _get_active_llm(self) -> object:
        if self.llm is None:
            settings.validate_runtime_configuration()
            self.llm = self._build_llm()
            return self.llm
        if isinstance(self.llm, (ChatGroq, OpenAICompatibleChatModel)) and (
            getattr(self.llm, "temperature", None) != settings.TEMPERATURE
        ):
            self.llm = self._build_llm()
        return self.llm

    @staticmethod
    def _resolve_diversity_weight(diversity_weight: float | None) -> float:
        """Returns the per-request MMR weight, or the configured default when it is not set."""
        return float(settings.MMR_DIVERSITY_WEIGHT if diversity_weight is None else diversity_weight)

    def _cache_key(
        self,
        user_query: str,
        diversity_weight: float | None = None,
        retrieval_only: bool = False,
    ) -> str:
        # Match build_chat_model without constructing a client on a cache lookup.
        provider = (settings.LLM_PROVIDER or "groq").strip().lower()
        default_models = {
            "ollama": "llama3.2",
            "cloudflare": "@cf/meta/llama-3.1-8b-instruct",
            "openai_compatible": settings.active_model_name,
        }
        model = settings.LLM_MODEL or default_models[provider] if provider in default_models else settings.GROQ_MODEL

        # QueryCache lowercases keys. Hex preserves case-sensitive model names.
        return (
            f"{user_query.strip()}||top_n={settings.RERANK_TOP_N}"
            f"|temp={settings.TEMPERATURE:.2f}|adaptive={int(settings.ENABLE_ADAPTIVE_RETRIEVAL)}"
            f"|thr={settings.SCORE_THRESHOLD:.2f}"
            f"|div={self._resolve_diversity_weight(diversity_weight)}"
            f"|ro={int(retrieval_only)}"
            f"|model={model.encode('utf-8').hex()}"
        )

    def get_cached_answer(
        self,
        user_query: str,
        chat_history: list[dict] | None = None,
        diversity_weight: float | None = None,
        retrieval_only: bool = False,
    ) -> dict[str, object] | None:
        cache = getattr(self, "cache", self._shared_cache)
        doc_id = getattr(self, "doc_id", "default")
        if not (settings.ENABLE_QUERY_CACHE and not chat_history and cache is not None):
            return None
        cached = cache.get(
            doc_id,
            self._cache_key(user_query, diversity_weight=diversity_weight, retrieval_only=retrieval_only),
        )
        if cached is not None:
            cached_res = dict(cached)
            cached_res["cached"] = True
            return cached_res
        return None

    def store_cached_answer(
        self,
        user_query: str,
        res: dict[str, object],
        chat_history: list[dict] | None = None,
        diversity_weight: float | None = None,
        retrieval_only: bool = False,
    ) -> None:
        cache = getattr(self, "cache", self._shared_cache)
        doc_id = getattr(self, "doc_id", "default")
        if settings.ENABLE_QUERY_CACHE and not chat_history and cache is not None:
            cache.set(
                doc_id,
                self._cache_key(user_query, diversity_weight=diversity_weight, retrieval_only=retrieval_only),
                res,
            )

    def _format_docs(self, docs: list[object]) -> str:
        formatted = []
        include_neighbors = bool(getattr(settings, "ENABLE_PARENT_CONTEXT", True))
        max_context_chars = max(500, int(getattr(settings, "MAX_CONTEXT_CHARS", 12000) or 12000))
        running_chars = 0

        for idx, document in enumerate(docs):
            meta = getattr(document, "metadata", {}) or {}
            page = meta.get("page_number", "Unknown")
            # Square brackets in local filenames would break the surrounding page tag.
            source_file = str(meta.get("source_file", "Document")).replace("[", "(").replace("]", ")")
            safe_content = sanitize_retrieved_context(document.page_content)
            block = f"[Page {page} - {source_file}]\n{safe_content}"
            if include_neighbors:
                prev_ctx = sanitize_retrieved_context(meta.get("prev_chunk_snippet", ""))
                next_ctx = sanitize_retrieved_context(meta.get("next_chunk_snippet", ""))
                if prev_ctx:
                    block += f"\n[Preceding Context]: {prev_ctx}"
                if next_ctx:
                    block += f"\n[Following Context]: {next_ctx}"
            if idx > 0 and running_chars + len(block) + 2 > max_context_chars:
                break
            formatted.append(block)
            running_chars += len(block) + 2
        return "\n\n".join(formatted)

    def condense_query(self, user_query: str, chat_history: list[dict] | None = None) -> str:
        """Reformulates conversational follow-up questions into standalone search queries."""
        if not chat_history or (getattr(self, "llm", None) is None and not settings.is_provider_configured()):
            return user_query.strip()

        # Format past turns
        history_lines = []
        for msg in chat_history[-6:]:
            role = "User" if msg.get("role") == "user" else "Assistant"
            content = msg.get("content", "").strip()
            if content:
                history_lines.append(f"{role}: {content}")

        if not history_lines:
            return user_query.strip()

        formatted_history = "\n".join(history_lines)
        try:
            condense_llm = self._build_llm(max_tokens=128)
            chain = CONDENSE_QUESTION_PROMPT | condense_llm | StrOutputParser()
            standalone = chain.invoke({"chat_history": formatted_history, "question": user_query})
            standalone_cleaned = standalone.strip()
            logger.info("Rephrased query from '%s' to '%s'", user_query, standalone_cleaned)
            return standalone_cleaned or user_query.strip()
        except Exception as exc:
            logger.warning("Query condensation failed, using raw query: %s", exc)
            return user_query.strip()

    @staticmethod
    def _filter_docs_by_scope(docs: Sequence[object], doc_filter: Sequence[str] | None) -> list[object]:
        """Filters retrieved chunks to specified source filenames or doc_ids."""
        if not doc_filter:
            return list(docs)
        normalized_targets = {str(item).strip().lower() for item in doc_filter if str(item).strip()}
        if not normalized_targets:
            return list(docs)

        filtered: list[object] = []
        for doc in docs:
            meta = getattr(doc, "metadata", {}) or {}
            source_file = os.path.basename(str(meta.get("source_file", ""))).strip().lower()
            doc_id = str(meta.get("doc_id", "")).strip().lower()
            if (source_file and source_file in normalized_targets) or (doc_id and doc_id in normalized_targets):
                filtered.append(doc)
        return filtered

    def retrieve_chunks(
        self,
        query: str,
        chat_history: list[dict] | None = None,
        doc_filter: Sequence[str] | None = None,
        diversity_weight: float | None = None,
    ) -> list[object]:
        """Retrieve and rerank top matching chunks with metadata.

        ``diversity_weight`` overrides ``MMR_DIVERSITY_WEIGHT`` for this call.
        """
        if not query or not str(query).strip():
            return []

        from src.retriever import HybridFlashrankRetriever, apply_query_retrieval_settings

        search_query = self.condense_query(query, chat_history) if chat_history else query.strip()
        sub_queries = decompose_query(search_query)

        diversity = self._resolve_diversity_weight(diversity_weight)
        if diversity > 0.0 and not isinstance(self.retriever, HybridFlashrankRetriever):
            logger.warning("MMR diversity needs the reranking retriever; ignoring diversity_weight=%.2f", diversity)
            diversity = 0.0
        search = (
            partial(self.retriever.invoke, diversity_weight=diversity) if diversity > 0.0 else self.retriever.invoke
        )

        start = perf_counter()
        dense_w, sparse_w = apply_query_retrieval_settings(self.retriever, search_query)
        if len(sub_queries) > 1:
            per_subquery_weights = [apply_query_retrieval_settings(self.retriever, sub_q) for sub_q in sub_queries]
            dense_w, sparse_w = per_subquery_weights[0]
            can_parallelize = len(set(per_subquery_weights)) == 1
            if can_parallelize:
                with ThreadPoolExecutor(max_workers=min(4, len(sub_queries))) as executor:
                    per_subquery_hits = [list(hits) for hits in executor.map(search, sub_queries)]
            else:
                per_subquery_hits = []
                for sub_q in sub_queries:
                    dense_w, sparse_w = apply_query_retrieval_settings(self.retriever, sub_q)
                    per_subquery_hits.append(list(search(sub_q)))

            # Round-robin fuse hits across every sub-query so early clauses never starve later clauses
            fused: list[object] = []
            seen_sigs: set[str] = set()
            max_depth = max((len(hits) for hits in per_subquery_hits), default=0)
            for rank_idx in range(max_depth):
                for hits in per_subquery_hits:
                    if rank_idx >= len(hits):
                        continue
                    doc = hits[rank_idx]
                    content_sig = doc.page_content.strip()[:160]
                    if content_sig not in seen_sigs:
                        seen_sigs.add(content_sig)
                        fused.append(doc)
            results = fused[: max(1, int(settings.RERANK_TOP_N))]
        else:
            results = search(search_query)

        if doc_filter:
            results = self._filter_docs_by_scope(results, doc_filter)

        threshold = float(getattr(settings, "SCORE_THRESHOLD", 0.0) or 0.0)
        filtered_out = 0
        if threshold > 0.0 and results:
            kept: list[object] = []
            for doc in results:
                score = getattr(doc, "relevance_score", None)
                if score is None and isinstance(getattr(doc, "metadata", None), dict):
                    score = doc.metadata.get("relevance_score")
                if isinstance(score, (int, float)) and float(score) < threshold:
                    filtered_out += 1
                    continue
                kept.append(doc)
            results = kept

        elapsed_ms = (perf_counter() - start) * 1000
        self.last_retrieval_meta = {
            "search_query": search_query,
            "sub_queries": sub_queries,
            "dense_weight": dense_w,
            "sparse_weight": sparse_w,
            "diversity_weight": diversity,
            "retrieval_ms": round(elapsed_ms, 2),
            "filtered_low_confidence": filtered_out,
            "doc_filter": [str(x) for x in doc_filter] if doc_filter else [],
        }
        logger.info(
            "retrieval query='%s' weights=(%.2f/%.2f) sub_queries=%s hits=%s elapsed_ms=%.2f",
            search_query,
            dense_w,
            sparse_w,
            len(sub_queries),
            len(results),
            elapsed_ms,
        )
        return results

    async def aretrieve_chunks(
        self,
        query: str,
        chat_history: list[dict] | None = None,
        doc_filter: Sequence[str] | None = None,
    ) -> list[object]:
        """Async wrapper around retrieve_chunks for non-blocking FastAPI execution."""
        if doc_filter:
            return await asyncio.to_thread(self.retrieve_chunks, query, chat_history, doc_filter)
        return await asyncio.to_thread(self.retrieve_chunks, query, chat_history)

    def stream_answer(
        self,
        user_query: str,
        retrieved_docs: list,
        chat_history: list[dict] | None = None,
    ) -> Generator[str, None, None]:
        """Yields LLM tokens in real time as a generator stream."""
        if not retrieved_docs:
            yield "I couldn't find relevant information in the supplied document."
            logger.warning("No documents were available for generation for query: %s", user_query)
            return
        if not assess_evidence_support(user_query, retrieved_docs)["supported"]:
            yield format_retrieval_only_answer(user_query, retrieved_docs)
            return

        formatted_context = self._format_docs(retrieved_docs)
        llm = self._get_active_llm()
        chain = QA_SYSTEM_PROMPT | llm | StrOutputParser()

        start = perf_counter()
        streamed_response = ""
        for chunk in chain.stream({"context": formatted_context, "question": user_query}):
            streamed_response += chunk
            yield chunk

        elapsed_ms = (perf_counter() - start) * 1000
        logger.info(
            "answer generation query='%s' docs=%s response_chars=%s elapsed_ms=%.2f",
            user_query,
            len(retrieved_docs),
            len(streamed_response),
            elapsed_ms,
        )

    def _has_active_llm(self) -> bool:
        if getattr(self, "llm", None) is not None:
            return True
        if (
            "stream_answer" in getattr(self, "__dict__", {})
            or type(self).stream_answer is not RAGPipeline.stream_answer
        ):
            return True
        return settings.is_provider_configured()

    def generate_answer(
        self,
        user_query: str,
        chat_history: list[dict] | None = None,
        doc_filter: Sequence[str] | None = None,
        diversity_weight: float | None = None,
        retrieval_only: bool = False,
    ) -> dict[str, object]:
        """Synchronous end-to-end generation returning answer text and source metadata.

        ``doc_filter`` restricts retrieval to the named source files or doc_ids,
        the same filter ``retrieve_chunks`` and ``compare_models`` accept.
        Set ``retrieval_only=True`` (or omit LLM credentials) for deterministic
        extractive evidence without calling an external LLM.
        """
        effective_retrieval_only = bool(retrieval_only or not self._has_active_llm())
        cached_res = (
            None
            if doc_filter
            else self.get_cached_answer(
                user_query,
                chat_history,
                diversity_weight=diversity_weight,
                retrieval_only=effective_retrieval_only,
            )
        )
        if cached_res is not None:
            logger.info("Serving query='%s' from semantic cache", user_query)
            return cached_res

        retrieved_docs = self.retrieve_chunks(
            user_query, chat_history, doc_filter=doc_filter, diversity_weight=diversity_weight
        )
        if not retrieved_docs:
            return {
                "answer": "I couldn't find relevant information in the supplied document.",
                "sources": [],
                "retrieved_chunks": [],
                "query": user_query,
                "cached": False,
                "mode": "empty",
            }

        sources = []
        for doc in retrieved_docs:
            sources.append(
                {
                    "file": doc.metadata.get("source_file", "Document"),
                    "page": doc.metadata.get("page_number", 1),
                    "score": getattr(doc, "relevance_score", None),
                    "text": doc.page_content,
                }
            )

        support = assess_evidence_support(user_query, retrieved_docs)
        if not support["supported"]:
            res = {
                "answer": format_retrieval_only_answer(user_query, retrieved_docs),
                "sources": sources,
                "retrieved_chunks": retrieved_docs,
                "query": user_query,
                "cached": False,
                "mode": "insufficient_evidence",
                "evidence_support": support,
            }
        elif effective_retrieval_only:
            notice = "What the document says:"
            res = {
                "answer": format_retrieval_only_answer(user_query, retrieved_docs, notice=notice),
                "sources": sources,
                "retrieved_chunks": retrieved_docs,
                "query": user_query,
                "cached": False,
                "mode": "retrieval_only",
            }
        else:
            formatted_context = self._format_docs(retrieved_docs)
            llm = self._get_active_llm()
            chain = QA_SYSTEM_PROMPT | llm | StrOutputParser()
            answer = chain.invoke({"context": formatted_context, "question": user_query})

            res = {
                "answer": answer.strip(),
                "sources": sources,
                "retrieved_chunks": retrieved_docs,
                "query": user_query,
                "cached": False,
                "mode": "rag",
            }

        if not doc_filter:
            self.store_cached_answer(
                user_query,
                res,
                chat_history,
                diversity_weight=diversity_weight,
                retrieval_only=effective_retrieval_only,
            )

        return res

    async def astream_answer(
        self,
        user_query: str,
        retrieved_docs: list,
        chat_history: list[dict] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Yields LLM tokens asynchronously via native async streaming when supported,
        falling back to a worker thread if sync stream_answer is overridden in tests."""
        use_sync_override = ("stream_answer" in self.__dict__) or (
            type(self).stream_answer is not RAGPipeline.stream_answer
        )
        if not use_sync_override:
            if not retrieved_docs:
                yield "I couldn't find relevant information in the supplied document."
                logger.warning("No documents were available for async generation for query: %s", user_query)
                return

            formatted_context = self._format_docs(retrieved_docs)
            llm = self._get_active_llm()
            chain = QA_SYSTEM_PROMPT | llm | StrOutputParser()
            if hasattr(chain, "astream"):
                start = perf_counter()
                streamed_chars = 0
                async for chunk in chain.astream({"context": formatted_context, "question": user_query}):
                    streamed_chars += len(chunk)
                    yield chunk
                elapsed_ms = (perf_counter() - start) * 1000
                logger.info(
                    "async answer generation query='%s' docs=%s response_chars=%s elapsed_ms=%.2f",
                    user_query,
                    len(retrieved_docs),
                    streamed_chars,
                    elapsed_ms,
                )
                return

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, object]] = asyncio.Queue()

        def _producer() -> None:
            try:
                for token in self.stream_answer(user_query, retrieved_docs, chat_history):
                    loop.call_soon_threadsafe(queue.put_nowait, ("token", token))
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

        worker = threading.Thread(target=_producer, daemon=True)
        worker.start()

        while True:
            kind, payload = await queue.get()
            if kind == "token":
                yield payload
            elif kind == "error":
                raise payload
            else:
                break

    def compare_models(
        self,
        user_query: str,
        targets: Sequence[dict[str, object]],
        chat_history: list[dict] | None = None,
        doc_filter: Sequence[str] | None = None,
        diversity_weight: float | None = None,
    ) -> dict[str, object]:
        """Runs shared hybrid retrieval once and compares generation across multiple model/provider targets."""
        retrieved_docs = self.retrieve_chunks(
            user_query, chat_history, doc_filter=doc_filter, diversity_weight=diversity_weight
        )
        sources = [
            {
                "file": doc.metadata.get("source_file", "Document"),
                "page": doc.metadata.get("page_number", 1),
                "score": getattr(doc, "relevance_score", None),
                "text": doc.page_content,
            }
            for doc in retrieved_docs
        ]

        formatted_context = self._format_docs(retrieved_docs) if retrieved_docs else ""
        comparisons: list[dict[str, object]] = []
        for target in targets:
            provider = str(target.get("provider", settings.LLM_PROVIDER) or settings.LLM_PROVIDER).strip().lower()
            model_name = target.get("model") or (
                settings.GROQ_MODEL if provider == "groq" else (settings.LLM_MODEL or "llama3.2")
            )
            label = str(target.get("label") or f"{provider}:{model_name}")
            base_url = target.get("base_url")
            api_key = target.get("api_key")

            t_start = perf_counter()
            support = assess_evidence_support(user_query, retrieved_docs)
            if retrieved_docs and not support["supported"]:
                answer_text = format_retrieval_only_answer(user_query, retrieved_docs)
                comparisons.append(
                    {
                        "label": label,
                        "provider": provider,
                        "model": str(model_name),
                        "answer": answer_text,
                        "latency_ms": round((perf_counter() - t_start) * 1000, 2),
                        "citation_verification": verify_answer_citations(answer_text, sources),
                        "error": None,
                    }
                )
                continue
            if not retrieved_docs:
                answer_text = "I couldn't find relevant information in the supplied document."
                comparisons.append(
                    {
                        "label": label,
                        "provider": provider,
                        "model": str(model_name),
                        "answer": answer_text,
                        "latency_ms": round((perf_counter() - t_start) * 1000, 2),
                        "citation_verification": verify_answer_citations(answer_text, sources),
                        "error": None,
                    }
                )
                continue

            try:
                target_llm = self._build_llm(
                    provider=provider,
                    model_name=str(model_name),
                    base_url=base_url,
                    api_key=api_key,
                )
                chain = QA_SYSTEM_PROMPT | target_llm | StrOutputParser()
                raw_answer = chain.invoke({"context": formatted_context, "question": user_query})
                answer_text = str(raw_answer).strip()
                comparisons.append(
                    {
                        "label": label,
                        "provider": provider,
                        "model": str(model_name),
                        "answer": answer_text,
                        "latency_ms": round((perf_counter() - t_start) * 1000, 2),
                        "citation_verification": verify_answer_citations(answer_text, sources),
                        "error": None,
                    }
                )
            except Exception as exc:
                comparisons.append(
                    {
                        "label": label,
                        "provider": provider,
                        "model": str(model_name),
                        "answer": "",
                        "latency_ms": round((perf_counter() - t_start) * 1000, 2),
                        "citation_verification": {"status": "error", "cited_pages": [], "valid_pages": []},
                        "error": str(exc),
                    }
                )

        return {
            "question": user_query,
            "doc_id": getattr(self, "doc_id", "default"),
            "sources": sources,
            "retrieval_meta": dict(getattr(self, "last_retrieval_meta", {}) or {}),
            "comparisons": comparisons,
        }
