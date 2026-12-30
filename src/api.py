"""FastAPI REST and Server-Sent Events (SSE) service for Advanced Hybrid RAG Engine."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from hybrid_rag import __version__ as APP_VERSION
from src.api_jobs import (
    _INGEST_JOBS,
    build_document_info,
    create_queued_job,
    delete_job,
    execute_ingestion_job,
    get_job_snapshot,
    list_jobs_snapshot,
    persist_registry_entry,
    read_registry_unlocked,
    remove_persisted_registry_entry,
)
from src.api_metrics import (
    _API_METRICS,
    _METRICS_LOCK,
    _QUERY_LATENCY_BUCKETS_MS,
    _QUERY_LATENCY_WINDOW_SIZE,
    build_metrics_snapshot,
    format_prometheus_metrics,
    record_query_metric,
)
from src.api_schemas import (
    CacheClearResponse,
    CompareRequest,
    CompareResponse,
    DocumentEvictionResponse,
    DocumentInfo,
    IngestionJobInfo,
    JobDeletionResponse,
    ModelComparisonItem,
    QueryRequest,
    QueryResponse,
    SourceItem,
    WorkspaceRequest,
)
from src.api_security import (
    _REQUEST_WINDOWS,
    MAX_UPLOAD_BYTES,
    SUPPORTED_EXTENSIONS,
    UPLOAD_CHUNK_BYTES,
    enforce_rate_limit,
    is_within_dir,
    public_api_error_message,
    rate_limit_headers,
    resolve_safe_data_path,
    save_upload_to_data_dir,
    verify_api_auth,
)
from src.config import settings
from src.ingest import render_pdf_page_png
from src.logging_utils import configure_logging
from src.pipeline import RAGPipeline, format_retrieval_only_answer, optional_llm_init, verify_answer_citations
from src.retriever import HybridRetrieverBuilder, purge_collection_artifacts

configure_logging(settings.LOG_FORMAT)
logger = logging.getLogger(__name__)

__all__ = [
    "app",
    "DATA_DIR",
    "_REGISTRY_FILE",
    "_PIPELINE_REGISTRY",
    "_INGEST_JOBS",
    "_REQUEST_WINDOWS",
    "_METRICS_LOCK",
    "_API_METRICS",
    "_QUERY_LATENCY_BUCKETS_MS",
    "_QUERY_LATENCY_WINDOW_SIZE",
    "_record_query_metric",
    "MAX_UPLOAD_BYTES",
    "SUPPORTED_EXTENSIONS",
    "UPLOAD_CHUNK_BYTES",
    "RAGPipeline",
    "verify_api_auth",
    "enforce_rate_limit",
    "get_safe_data_path",
]


def _prewarm_on_startup() -> None:
    """Optionally pre-loads shared embeddings and rehydrates registered workspaces at server startup."""
    try:
        HybridRetrieverBuilder._get_or_create_embeddings()
    except Exception as exc:
        logger.debug("Skipping startup embedding prewarm: %s", exc)
    try:
        registry = read_registry_unlocked(_REGISTRY_FILE)
        for doc_id in list(registry.keys()):
            if doc_id not in _PIPELINE_REGISTRY:
                _restore_persisted_pipeline(doc_id)
    except Exception as exc:
        logger.debug("Skipping startup workspace rehydration: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if settings.PREWARM_ON_STARTUP:
        await run_in_threadpool(_prewarm_on_startup)
    yield


_OPENAPI_TAGS = [
    {"name": "Operations", "description": "Health probes, runtime metrics, and query cache control."},
    {
        "name": "Ingestion & Workspaces",
        "description": "Upload documents, manage multi-document workspaces, async jobs, and evict stored indexes.",
    },
    {"name": "Retrieval & Q&A", "description": "Grounded synchronous Q&A, SSE token streaming, and model comparison."},
]

app = FastAPI(
    title="Advanced Production Hybrid RAG Engine API",
    description="Open-source REST & SSE Streaming API for document-grounded hybrid Q&A.",
    version=APP_VERSION,
    license_info={"name": "MIT", "url": "https://opensource.org/licenses/MIT"},
    openapi_tags=_OPENAPI_TAGS,
    lifespan=lifespan,
)

_allowed_origins = [o.strip() for o in settings.CORS_ALLOW_ORIGINS.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=_allowed_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory pipeline registry: doc_id -> RAGPipeline
_PIPELINE_REGISTRY: dict[str, RAGPipeline] = {}
_PIPELINE_LOCK = threading.RLock()
DATA_DIR = os.path.normpath(os.path.abspath("data"))
_REGISTRY_FILE = os.path.join(DATA_DIR, ".registry.json")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{4,64}$")


def _is_within_data_dir(candidate_path: str) -> bool:
    return is_within_dir(candidate_path, DATA_DIR)


def _public_api_error_message(exc: Exception, fallback: str) -> str:
    return public_api_error_message(exc, fallback)


def get_safe_data_path(user_input_path: str) -> str:
    return resolve_safe_data_path(user_input_path, DATA_DIR)


def _persist_registry_entry(doc_id: str, paths: list[str]) -> None:
    persist_registry_entry(doc_id, paths, DATA_DIR, _REGISTRY_FILE)


def _remove_persisted_registry_entry(doc_id: str) -> bool:
    return remove_persisted_registry_entry(doc_id, DATA_DIR, _REGISTRY_FILE)


def _register_pipeline(pipeline: RAGPipeline, paths: list[str]) -> None:
    with _PIPELINE_LOCK:
        _PIPELINE_REGISTRY[pipeline.doc_id] = pipeline
    _persist_registry_entry(pipeline.doc_id, paths)


def _restore_persisted_pipeline(doc_id: str) -> RAGPipeline | None:
    try:
        payload = read_registry_unlocked(_REGISTRY_FILE)
        saved_paths = payload.get(doc_id)
        if not saved_paths or not all(os.path.isfile(p) for p in saved_paths):
            return None
        with optional_llm_init():
            restored = RAGPipeline(saved_paths[0] if len(saved_paths) == 1 else saved_paths)
        with _PIPELINE_LOCK:
            _PIPELINE_REGISTRY[restored.doc_id] = restored
        return restored
    except Exception as exc:
        logger.debug("Failed to rehydrate persisted pipeline %s: %s", doc_id, exc)
        return None


def _get_or_create_pipeline(
    doc_id: str | None,
    doc_path: str | None,
    doc_paths: list[str] | None = None,
) -> RAGPipeline:
    if doc_id:
        with _PIPELINE_LOCK:
            if doc_id in _PIPELINE_REGISTRY:
                return _PIPELINE_REGISTRY[doc_id]

    if doc_id and not doc_path and not doc_paths:
        restored = _restore_persisted_pipeline(doc_id)
        if restored is not None:
            return restored

    if doc_paths:
        safe_targets = [get_safe_data_path(p) for p in doc_paths]
        with optional_llm_init():
            pipeline = RAGPipeline(safe_targets)
        _register_pipeline(pipeline, safe_targets)
        return pipeline

    if not doc_path:
        raise HTTPException(
            status_code=400,
            detail="Document not found. Please provide a valid doc_id, document_path, or document_paths.",
        )

    safe_target_path = get_safe_data_path(doc_path)
    with optional_llm_init():
        pipeline = RAGPipeline(safe_target_path)
    _register_pipeline(pipeline, [safe_target_path])
    return pipeline


@app.middleware("http")
async def request_timing_middleware(request: Request, call_next):
    incoming_rid = (request.headers.get("x-request-id") or "").strip()
    request_id = incoming_rid if _REQUEST_ID_RE.match(incoming_rid) else uuid.uuid4().hex[:16]
    start = time.perf_counter()
    with _METRICS_LOCK:
        _API_METRICS["total_requests"] += 1
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    # Reapply rate limit headers recorded by enforce_rate_limit so they also
    # survive direct response returns (streaming) and HTTPException paths
    # (including the 429), where injected response headers are dropped.
    rate_limit_limit = getattr(request.state, "rate_limit_limit", None)
    rate_limit_remaining = getattr(request.state, "rate_limit_remaining", None)
    if rate_limit_limit is not None and rate_limit_remaining is not None:
        response.headers.update(rate_limit_headers(rate_limit_limit, rate_limit_remaining))
    if request.url.path in {"/query", "/stream", "/compare"} or request.url.path.startswith("/documents"):
        response.headers["Cache-Control"] = "no-store"
    logger.info(
        "%s %s -> %s (%.2fms)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "elapsed_ms": round(elapsed_ms, 2),
        },
    )
    return response


@app.get("/health", tags=["Operations"])
def healthcheck():
    with _PIPELINE_LOCK:
        loaded_count = len(_PIPELINE_REGISTRY)
    return {
        "status": "ok",
        "provider": settings.LLM_PROVIDER,
        "model": settings.active_model_name,
        "embedding_model": settings.EMBEDDING_MODEL,
        "chroma_dir": settings.CHROMA_DB_DIR,
        "loaded_documents": loaded_count,
        "supported_formats": sorted(SUPPORTED_EXTENSIONS),
        "adaptive_retrieval": settings.ENABLE_ADAPTIVE_RETRIEVAL,
        "query_cache": settings.ENABLE_QUERY_CACHE,
        "auth_enabled": bool(settings.API_AUTH_TOKEN),
    }


def _check_chroma_ready() -> tuple[bool, str]:
    """Verifies ChromaDB storage path is configured and accessible without mutating disk state."""
    chroma_dir = (settings.CHROMA_DB_DIR or "").strip()
    if not chroma_dir:
        return False, "CHROMA_DB_DIR is not configured"
    if os.path.isdir(chroma_dir):
        if os.access(chroma_dir, os.R_OK | os.W_OK):
            return True, "ok"
        return False, "ChromaDB directory is not readable/writable"
    parent_dir = os.path.dirname(os.path.abspath(chroma_dir)) or "."
    if os.path.isdir(parent_dir) and os.access(parent_dir, os.W_OK):
        return True, "ok"
    return False, "ChromaDB parent directory is not writable"


@app.get("/health/liveness", tags=["Operations"])
def liveness_check():
    """Lightweight liveness probe confirming the API process is responsive."""
    return {"status": "ok"}


@app.get(
    "/health/readiness", tags=["Operations"], responses={503: {"description": "Storage or LLM provider not ready"}}
)
def readiness_check():
    """Readiness probe verifying ChromaDB storage accessibility and LLM provider configuration."""
    chroma_ok, chroma_detail = _check_chroma_ready()
    llm_ok = settings.is_provider_configured()
    llm_detail = "ok" if llm_ok else f"LLM provider '{settings.LLM_PROVIDER}' is not configured"

    is_ready = chroma_ok and llm_ok
    payload = {
        "status": "ready" if is_ready else "not_ready",
        "checks": {
            "chromadb": {"status": "ok" if chroma_ok else "error", "detail": chroma_detail},
            "llm": {"status": "ok" if llm_ok else "error", "detail": llm_detail},
        },
        "backends": {
            "vector": settings.VECTOR_BACKEND,
            "reranker": settings.RERANKER_BACKEND,
        },
    }
    return JSONResponse(status_code=200 if is_ready else 503, content=payload)


def _record_query_metric(elapsed_ms: float, cached: bool) -> None:
    record_query_metric(elapsed_ms, cached, metrics=_API_METRICS)


@app.get("/metrics", tags=["Operations"], dependencies=[Depends(verify_api_auth)])
def get_metrics(request: Request, format: Optional[str] = Query(default=None)):
    with _PIPELINE_LOCK:
        loaded_count = len(_PIPELINE_REGISTRY)
    snapshot = build_metrics_snapshot(loaded_count, RAGPipeline._shared_cache.stats(), metrics=_API_METRICS)
    fmt = (format or "").strip().lower()
    accept = request.headers.get("accept", "").lower()
    wants_prometheus = fmt == "prometheus" or (
        fmt != "json" and ("text/plain" in accept or "application/openmetrics-text" in accept)
    )
    if wants_prometheus:
        return PlainTextResponse(
            content=format_prometheus_metrics(snapshot),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )
    return snapshot


@app.get(
    "/documents",
    response_model=list[DocumentInfo],
    tags=["Ingestion & Workspaces"],
    dependencies=[Depends(verify_api_auth)],
)
def list_documents():
    with _PIPELINE_LOCK:
        items = list(_PIPELINE_REGISTRY.items())
    return [build_document_info(doc_id, pipe) for doc_id, pipe in items]


@app.get(
    "/documents/{doc_id}",
    response_model=DocumentInfo,
    tags=["Ingestion & Workspaces"],
    responses={404: {"description": "Document not found"}},
    dependencies=[Depends(verify_api_auth)],
)
def get_document(doc_id: str):
    with _PIPELINE_LOCK:
        pipe = _PIPELINE_REGISTRY.get(doc_id)
    if pipe is None:
        pipe = _restore_persisted_pipeline(doc_id)
    if pipe is None:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found in pipeline registry.",
        )
    return build_document_info(doc_id, pipe)


@app.get(
    "/documents/{doc_id}/pages/{page_number}.png",
    tags=["Ingestion & Workspaces"],
    responses={
        200: {"content": {"image/png": {}}, "description": "Rendered PNG preview of the requested PDF page"},
        400: {"description": "Invalid page number or non-PDF document"},
        404: {"description": "Document or source file not found"},
    },
    dependencies=[Depends(verify_api_auth)],
)
async def get_document_page_preview(
    doc_id: str,
    page_number: int,
    file: Optional[str] = Query(default=None, description="Optional source filename in multi-file workspaces"),
    dpi: int = Query(default=150, ge=72, le=240, description="Render resolution in DPI (72-240)"),
):
    with _PIPELINE_LOCK:
        pipe = _PIPELINE_REGISTRY.get(doc_id)
    if pipe is None:
        pipe = await run_in_threadpool(_restore_persisted_pipeline, doc_id)
    if pipe is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found in pipeline registry.")

    candidate_paths = list(getattr(pipe, "document_paths", None) or [getattr(pipe, "document_path", "")])
    selected_path: str | None = None
    if file:
        target_name = os.path.basename(file.strip())
        selected_path = next((p for p in candidate_paths if os.path.basename(p) == target_name), None)
        if selected_path is None:
            raise HTTPException(status_code=404, detail=f"Source file '{target_name}' not found in workspace.")
    else:
        selected_path = next(
            (p for p in candidate_paths if p.lower().endswith(".pdf")), candidate_paths[0] if candidate_paths else None
        )

    if not selected_path:
        raise HTTPException(status_code=404, detail=f"No backing document file recorded for '{doc_id}'.")

    try:
        png_bytes = await run_in_threadpool(render_pdf_page_png, selected_path, page_number, dpi)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Backing document file is no longer available on disk.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return Response(content=png_bytes, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post(
    "/documents/workspace",
    response_model=DocumentInfo,
    tags=["Ingestion & Workspaces"],
    responses={400: {"description": "Invalid document path"}, 429: {"description": "Rate limit exceeded"}},
    dependencies=[Depends(verify_api_auth), Depends(enforce_rate_limit)],
)
def create_workspace(req: WorkspaceRequest):
    safe_targets = [get_safe_data_path(p) for p in req.document_paths]
    try:
        pipeline = RAGPipeline(safe_targets[0] if len(safe_targets) == 1 else safe_targets)
    except Exception as exc:
        logger.exception("Failed to build workspace pipeline")
        raise HTTPException(
            status_code=500,
            detail=public_api_error_message(exc, "Failed to initialize document workspace."),
        )
    _register_pipeline(pipeline, safe_targets)
    return build_document_info(pipeline.doc_id, pipeline)


@app.post(
    "/cache/clear", response_model=CacheClearResponse, tags=["Operations"], dependencies=[Depends(verify_api_auth)]
)
def clear_query_cache():
    before_stats = RAGPipeline._shared_cache.stats()
    entries = int(before_stats.get("size", 0))
    RAGPipeline._shared_cache.clear()
    return CacheClearResponse(cleared=True, entries_cleared=entries)


@app.delete(
    "/documents/{doc_id}",
    response_model=DocumentEvictionResponse,
    tags=["Ingestion & Workspaces"],
    responses={404: {"description": "Document not found"}},
    dependencies=[Depends(verify_api_auth)],
)
def delete_document(doc_id: str):
    with _PIPELINE_LOCK:
        in_memory = _PIPELINE_REGISTRY.pop(doc_id, None) is not None
    on_disk = _remove_persisted_registry_entry(doc_id)
    RAGPipeline._shared_cache.evict_doc(doc_id)
    purge_details = purge_collection_artifacts(doc_id, settings.CHROMA_DB_DIR, settings.CHROMA_COLLECTION_NAME)
    had_artifacts = any(v > 0 for v in purge_details.values())
    if not in_memory and not on_disk and not had_artifacts:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found in pipeline registry.",
        )
    return DocumentEvictionResponse(
        doc_id=doc_id,
        evicted=True,
        detail=f"Document '{doc_id}' evicted from pipeline registry and disk caches.",
        purge_details=purge_details,
    )


@app.post(
    "/upload",
    response_model=DocumentInfo,
    tags=["Ingestion & Workspaces"],
    responses={400: {"description": "Unsupported file"}, 413: {"description": "Upload exceeds 50MB"}},
    dependencies=[Depends(verify_api_auth), Depends(enforce_rate_limit)],
)
async def upload_document(file: UploadFile = File(...)):
    destination_path = await save_upload_to_data_dir(
        file,
        DATA_DIR,
        max_upload_bytes=MAX_UPLOAD_BYTES,
        chunk_bytes=UPLOAD_CHUNK_BYTES,
    )
    try:
        pipeline = await run_in_threadpool(RAGPipeline, destination_path)
        _register_pipeline(pipeline, [destination_path])
        with _METRICS_LOCK:
            _API_METRICS["total_uploads"] += 1
        return build_document_info(pipeline.doc_id, pipeline)
    except Exception as exc:
        logger.exception("Failed to process uploaded document")
        raise HTTPException(
            status_code=500,
            detail=public_api_error_message(exc, "Failed to process uploaded document."),
        )


@app.post(
    "/upload/async",
    status_code=202,
    response_model=IngestionJobInfo,
    tags=["Ingestion & Workspaces"],
    dependencies=[Depends(verify_api_auth), Depends(enforce_rate_limit)],
)
async def upload_document_async(file: UploadFile = File(...)):
    destination_path = await save_upload_to_data_dir(
        file,
        DATA_DIR,
        max_upload_bytes=MAX_UPLOAD_BYTES,
        chunk_bytes=UPLOAD_CHUNK_BYTES,
    )
    job = create_queued_job([destination_path])
    asyncio.create_task(
        execute_ingestion_job(
            job["job_id"],
            [destination_path],
            True,
            lambda target: RAGPipeline(target),
            _register_pipeline,
        )
    )
    return IngestionJobInfo(**job)


@app.post(
    "/documents/workspace/async",
    status_code=202,
    response_model=IngestionJobInfo,
    tags=["Ingestion & Workspaces"],
    dependencies=[Depends(verify_api_auth), Depends(enforce_rate_limit)],
)
async def create_workspace_async(req: WorkspaceRequest):
    safe_targets = [get_safe_data_path(p) for p in req.document_paths]
    job = create_queued_job(safe_targets)
    asyncio.create_task(
        execute_ingestion_job(
            job["job_id"],
            safe_targets,
            False,
            lambda target: RAGPipeline(target),
            _register_pipeline,
        )
    )
    return IngestionJobInfo(**job)


@app.get(
    "/jobs",
    response_model=list[IngestionJobInfo],
    tags=["Ingestion & Workspaces"],
    dependencies=[Depends(verify_api_auth)],
)
def list_ingestion_jobs():
    return list_jobs_snapshot()


@app.get(
    "/jobs/{job_id}",
    response_model=IngestionJobInfo,
    tags=["Ingestion & Workspaces"],
    responses={404: {"description": "Job not found"}},
    dependencies=[Depends(verify_api_auth)],
)
def get_ingestion_job(job_id: str):
    job = get_job_snapshot(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.delete(
    "/jobs/{job_id}",
    response_model=JobDeletionResponse,
    tags=["Ingestion & Workspaces"],
    responses={404: {"description": "Job not found"}, 409: {"description": "Job is still active"}},
    dependencies=[Depends(verify_api_auth)],
)
def delete_ingestion_job(job_id: str):
    deleted, status = delete_job(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if not deleted:
        raise HTTPException(
            status_code=409,
            detail=f"Job '{job_id}' is currently '{status}' and cannot be deleted until finished.",
        )
    return JobDeletionResponse(
        job_id=job_id,
        deleted=True,
        detail=f"Job '{job_id}' deleted from tracking history.",
    )


def _retrieval_overrides(diversity_weight: float | None) -> dict[str, float]:
    """Keyword arguments for the retrieval settings that a request overrides."""
    return {} if diversity_weight is None else {"diversity_weight": diversity_weight}


def _pipeline_has_llm(pipeline: object) -> bool:
    if getattr(pipeline, "llm", None) is not None:
        return True
    if "stream_answer" in getattr(pipeline, "__dict__", {}):
        return True
    if isinstance(pipeline, RAGPipeline) and type(pipeline).stream_answer is not RAGPipeline.stream_answer:
        return True
    return settings.is_provider_configured()


def _run_scoped_query_sync(
    pipeline: RAGPipeline,
    question: str,
    history_dicts: list[dict[str, str]],
    source_files: list[str] | None,
    diversity_weight: float | None = None,
    retrieval_only: bool = False,
) -> dict[str, Any]:
    overrides = _retrieval_overrides(diversity_weight)
    effective_ro = bool(retrieval_only or not _pipeline_has_llm(pipeline))
    if not source_files:
        if retrieval_only:
            return pipeline.generate_answer(question, history_dicts, retrieval_only=True, **overrides)
        return pipeline.generate_answer(question, history_dicts, **overrides)

    docs = pipeline.retrieve_chunks(question, history_dicts, doc_filter=source_files, **overrides)
    if not docs:
        return {
            "answer": "I couldn't find relevant information in the supplied document.",
            "sources": [],
            "retrieved_chunks": [],
            "query": question,
            "cached": False,
            "mode": "empty",
        }
    sources = [
        {
            "file": doc.metadata.get("source_file", "Document"),
            "page": doc.metadata.get("page_number", 1),
            "score": getattr(doc, "relevance_score", None),
            "text": doc.page_content,
        }
        for doc in docs
    ]
    if effective_ro:
        answer = format_retrieval_only_answer(question, docs)
        mode = "retrieval_only"
    else:
        answer = "".join(pipeline.stream_answer(question, docs, history_dicts)).strip()
        mode = "rag"
    return {
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": docs,
        "query": question,
        "cached": False,
        "mode": mode,
    }


@app.post(
    "/query",
    response_model=QueryResponse,
    tags=["Retrieval & Q&A"],
    responses={
        400: {"description": "Invalid query or document"},
        429: {"description": "Rate limit exceeded"},
        502: {"description": "LLM upstream failure"},
    },
    dependencies=[Depends(verify_api_auth), Depends(enforce_rate_limit)],
)
async def query_document(req: QueryRequest):
    pipeline = await run_in_threadpool(_get_or_create_pipeline, req.doc_id, req.document_path, req.document_paths)
    history_dicts = [{"role": m.role, "content": m.content} for m in req.chat_history]

    start = time.perf_counter()
    try:
        res = await run_in_threadpool(
            _run_scoped_query_sync,
            pipeline,
            req.question,
            history_dicts,
            req.source_files,
            req.diversity_weight,
            req.retrieval_only,
        )
    except Exception as exc:
        logger.exception("Query execution failed")
        raise HTTPException(
            status_code=502,
            detail=public_api_error_message(exc, "Query processing failed."),
        )

    elapsed_ms = (time.perf_counter() - start) * 1000
    is_cached = bool(res.get("cached", False))
    _record_query_metric(elapsed_ms, is_cached)

    sources = [SourceItem(file=s["file"], page=s["page"], score=s["score"], text=s["text"]) for s in res["sources"]]
    citation_verification = verify_answer_citations(res["answer"], res["sources"])
    return QueryResponse(
        question=req.question,
        answer=res["answer"],
        sources=sources,
        doc_id=pipeline.doc_id,
        cached=is_cached,
        mode=res.get("mode", "rag"),
        retrieval_meta=dict(getattr(pipeline, "last_retrieval_meta", {}) or {}),
        citation_verification=citation_verification,
    )


@app.post(
    "/compare",
    response_model=CompareResponse,
    tags=["Retrieval & Q&A"],
    responses={400: {"description": "Invalid request"}, 502: {"description": "Comparison failure"}},
    dependencies=[Depends(verify_api_auth), Depends(enforce_rate_limit)],
)
async def compare_document_models(req: CompareRequest):
    pipeline = await run_in_threadpool(_get_or_create_pipeline, req.doc_id, req.document_path, req.document_paths)
    history_dicts = [{"role": m.role, "content": m.content} for m in req.chat_history]
    targets = [t.model_dump() for t in req.targets]
    try:
        comp = await run_in_threadpool(
            pipeline.compare_models,
            req.question,
            targets,
            history_dicts,
            req.source_files,
            **_retrieval_overrides(req.diversity_weight),
        )
    except Exception as exc:
        logger.exception("Model comparison failed")
        raise HTTPException(
            status_code=502,
            detail=public_api_error_message(exc, "Model comparison failed."),
        )

    items = []
    for entry in comp["comparisons"]:
        safe_err = (
            public_api_error_message(Exception(entry["error"]), "Target model execution failed.")
            if entry.get("error")
            else None
        )
        items.append(
            ModelComparisonItem(
                label=entry["label"],
                provider=entry["provider"],
                model=entry["model"],
                answer=entry["answer"],
                latency_ms=entry["latency_ms"],
                citation_verification=entry["citation_verification"],
                error=safe_err,
            )
        )

    sources = [
        SourceItem(
            file=s["file"],
            page=int(s.get("page", 1) or 1),
            score=s.get("score"),
            text=s["text"],
        )
        for s in comp["sources"]
    ]
    return CompareResponse(
        question=req.question,
        doc_id=comp["doc_id"],
        sources=sources,
        retrieval_meta=comp["retrieval_meta"],
        comparisons=items,
    )


@app.post(
    "/stream",
    tags=["Retrieval & Q&A"],
    responses={400: {"description": "Invalid query or document"}, 502: {"description": "Retrieval failure"}},
    dependencies=[Depends(verify_api_auth), Depends(enforce_rate_limit)],
)
async def stream_document_query(req: QueryRequest):
    pipeline = await run_in_threadpool(_get_or_create_pipeline, req.doc_id, req.document_path, req.document_paths)
    history_dicts = [{"role": m.role, "content": m.content} for m in req.chat_history]
    overrides = _retrieval_overrides(req.diversity_weight)
    start = time.perf_counter()

    get_cached = getattr(pipeline, "get_cached_answer", None)
    cached_res = (
        get_cached(req.question, history_dicts, **overrides)
        if (callable(get_cached) and not req.source_files)
        else None
    )
    if cached_res is not None:

        async def cached_event_generator():
            answer_text = str(cached_res.get("answer", ""))
            if answer_text:
                yield f"data: {json.dumps({'token': answer_text})}\n\n"
            sources_payload = [
                {
                    "file": s.get("file", "Document"),
                    "page": int(s.get("page", 1) or 1),
                    "score": s.get("score"),
                    "text": s.get("text", ""),
                }
                for s in cached_res.get("sources", [])
            ]
            elapsed_ms = (time.perf_counter() - start) * 1000
            _record_query_metric(elapsed_ms, cached=True)
            cit_verify = verify_answer_citations(answer_text, sources_payload)
            yield f"data: {json.dumps({'sources': sources_payload, 'doc_id': pipeline.doc_id, 'cached': True, 'retrieval_meta': getattr(pipeline, 'last_retrieval_meta', {}), 'citation_verification': cit_verify})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(cached_event_generator(), media_type="text/event-stream")

    try:
        if req.source_files:
            retrieved_docs = await run_in_threadpool(
                pipeline.retrieve_chunks, req.question, history_dicts, doc_filter=req.source_files, **overrides
            )
        else:
            retrieved_docs = await run_in_threadpool(pipeline.retrieve_chunks, req.question, history_dicts, **overrides)
    except Exception as exc:
        logger.exception("Streaming retrieval failed")
        raise HTTPException(
            status_code=502,
            detail=public_api_error_message(exc, "Query retrieval failed."),
        )

    async def event_generator():
        streamed_parts: list[str] = []
        try:
            use_retrieval_only = bool(req.retrieval_only or not _pipeline_has_llm(pipeline))
            if use_retrieval_only:
                ro_text = format_retrieval_only_answer(req.question, retrieved_docs)
                streamed_parts.append(ro_text)
                yield f"data: {json.dumps({'token': ro_text})}\n\n"
            else:
                async for token in pipeline.astream_answer(req.question, retrieved_docs, history_dicts):
                    streamed_parts.append(token)
                    yield f"data: {json.dumps({'token': token})}\n\n"

            sources_payload = []
            structured_sources = []
            for doc in retrieved_docs:
                file_name = doc.metadata.get("source_file", "Document")
                page_num = int(doc.metadata.get("page_number", 1) or 1)
                score = getattr(doc, "relevance_score", None)
                sources_payload.append({"file": file_name, "page": page_num, "score": score, "text": doc.page_content})
                structured_sources.append(
                    {"file": file_name, "page": page_num, "score": score, "text": doc.page_content}
                )

            full_answer = "".join(streamed_parts).strip()
            answer_mode = "retrieval_only" if use_retrieval_only else "rag"
            store_cached = getattr(pipeline, "store_cached_answer", None)
            if retrieved_docs and full_answer and callable(store_cached) and not req.source_files:
                store_cached(
                    req.question,
                    {
                        "answer": full_answer,
                        "sources": structured_sources,
                        "retrieved_chunks": retrieved_docs,
                        "query": req.question,
                        "cached": False,
                        "mode": answer_mode,
                    },
                    history_dicts,
                    **overrides,
                )

            elapsed_ms = (time.perf_counter() - start) * 1000
            _record_query_metric(elapsed_ms, cached=False)
            cit_verify = verify_answer_citations(full_answer, sources_payload)
            yield f"data: {json.dumps({'sources': sources_payload, 'doc_id': pipeline.doc_id, 'cached': False, 'mode': answer_mode, 'retrieval_meta': getattr(pipeline, 'last_retrieval_meta', {}), 'citation_verification': cit_verify})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            logger.exception("Streaming generation failed")
            err_msg = public_api_error_message(exc, "Streaming generation failed due to an internal error.")
            yield f"data: {json.dumps({'error': err_msg})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
