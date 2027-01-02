"""Command-line interface for Advanced Hybrid RAG Engine."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from hybrid_rag import __version__

DEFAULT_INGEST_CHUNK_OVERLAP = 50


def _resolve_streamlit_app(explicit_path: str | None = None) -> Path | None:
    if explicit_path:
        candidate = Path(explicit_path).expanduser().resolve()
        return candidate if candidate.is_file() else None
    for candidate in (
        Path(__file__).resolve().parent / "streamlit_app.py",
        Path.cwd() / "app.py",
        Path(__file__).resolve().parent.parent / "app.py",
    ):
        if candidate.is_file():
            return candidate
    return None


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print(
            'API dependencies are not installed. Run: pip install "advanced-hybrid-rag[api]"',
            file=sys.stderr,
        )
        return 1

    uvicorn.run(
        "src.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print(
            'UI dependencies are not installed. Run: pip install "advanced-hybrid-rag[ui]"',
            file=sys.stderr,
        )
        return 1

    app_path = _resolve_streamlit_app(args.app)
    if app_path is None:
        print(
            "Could not locate app.py. Run this command from the repository root or pass --app /path/to/app.py.",
            file=sys.stderr,
        )
        return 1

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        f"--server.port={args.port}",
        f"--server.address={args.address}",
    ]
    if not (Path.cwd() / ".streamlit" / "config.toml").is_file() and not getattr(args, "no_theme_defaults", False):
        cmd.extend(
            [
                "--theme.base=dark",
                "--theme.primaryColor=#6366F1",
                "--theme.backgroundColor=#0B1120",
                "--theme.secondaryBackgroundColor=#111827",
                "--theme.textColor=#F1F5F9",
            ]
        )
    return subprocess.call(cmd)


def _positive_timeout(value: str) -> float:
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise argparse.ArgumentTypeError("timeout must be a positive finite number of seconds")
    return timeout


def _chunk_overlap(value: str) -> int:
    try:
        overlap = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("chunk overlap must be an integer") from exc
    if overlap < 0:
        raise argparse.ArgumentTypeError("chunk overlap must be zero or greater")
    from src.config import settings

    if overlap >= settings.CHUNK_SIZE:
        raise argparse.ArgumentTypeError(
            f"chunk overlap must be smaller than the configured chunk size ({settings.CHUNK_SIZE})"
        )
    return overlap


def _cmd_query(args: argparse.Namespace) -> int:
    from src.config import settings

    previous_timeout = settings.LLM_TIMEOUT_SECONDS
    if args.timeout is not None:
        settings.LLM_TIMEOUT_SECONDS = args.timeout
    try:
        return _run_query(args)
    finally:
        settings.LLM_TIMEOUT_SECONDS = previous_timeout


def _run_query(args: argparse.Namespace) -> int:
    from src.config import settings
    from src.pipeline import RAGPipeline, format_retrieval_only_answer, optional_llm_init, verify_answer_citations

    if args.provider:
        settings.LLM_PROVIDER = args.provider.strip().lower()
    if args.model:
        if settings.LLM_PROVIDER == "groq":
            settings.GROQ_MODEL = args.model.strip()
        else:
            settings.LLM_MODEL = args.model.strip()

    doc_targets = [os.path.abspath(p) for p in args.documents]
    with optional_llm_init():
        pipeline = RAGPipeline(doc_targets[0] if len(doc_targets) == 1 else doc_targets)
    doc_filter = args.filter_files if args.filter_files else None
    use_retrieval_only = bool(getattr(args, "retrieval_only", False) or getattr(pipeline, "llm", object()) is None)

    if doc_filter:
        docs = pipeline.retrieve_chunks(args.question, doc_filter=doc_filter)
        if not docs:
            payload = {
                "question": args.question,
                "answer": "I couldn't find relevant information in the supplied document.",
                "sources": [],
                "doc_id": pipeline.doc_id,
                "mode": "empty",
                "retrieval_meta": getattr(pipeline, "last_retrieval_meta", {}),
                "citation_verification": {"status": "no_citations", "cited_pages": [], "valid_pages": []},
            }
        else:
            answer = (
                format_retrieval_only_answer(args.question, docs)
                if use_retrieval_only
                else "".join(pipeline.stream_answer(args.question, docs)).strip()
            )
            sources = [
                {
                    "file": d.metadata.get("source_file", "Document"),
                    "page": d.metadata.get("page_number", 1),
                    "score": getattr(d, "relevance_score", None),
                    "text": d.page_content,
                }
                for d in docs
            ]
            payload = {
                "question": args.question,
                "answer": answer,
                "sources": sources,
                "doc_id": pipeline.doc_id,
                "mode": "retrieval_only" if use_retrieval_only else "rag",
                "retrieval_meta": getattr(pipeline, "last_retrieval_meta", {}),
                "citation_verification": verify_answer_citations(answer, sources),
            }
    else:
        res = pipeline.generate_answer(args.question, retrieval_only=use_retrieval_only)
        sources = res.get("sources", [])
        payload = {
            "question": args.question,
            "answer": res.get("answer", ""),
            "sources": sources,
            "doc_id": pipeline.doc_id,
            "mode": res.get("mode", "retrieval_only" if use_retrieval_only else "rag"),
            "retrieval_meta": getattr(pipeline, "last_retrieval_meta", {}),
            "citation_verification": verify_answer_citations(res.get("answer", ""), sources),
        }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(payload["answer"])
        if payload["sources"]:
            cited = ", ".join(f"{s['file']}#p{s['page']}" for s in payload["sources"])
            print(f"\nSources: {cited}")
    return 0


def _cmd_eval(eval_args: Sequence[str]) -> int:
    from src.evaluate import main as eval_main

    saved_argv = sys.argv
    try:
        sys.argv = ["hybrid-rag-eval", *eval_args]
        eval_main()
    finally:
        sys.argv = saved_argv
    return 0


def _check_dir_writable(path_str: str) -> bool:
    target = Path(path_str)
    if target.is_dir():
        return os.access(target, os.R_OK | os.W_OK)
    parent = target.resolve().parent
    return parent.is_dir() and os.access(parent, os.W_OK)


def _cmd_health(args: argparse.Namespace) -> int:
    from src.config import settings

    provider = (settings.LLM_PROVIDER or "groq").strip().lower()
    provider_ok = settings.is_provider_configured()
    chroma_ok = _check_dir_writable(settings.CHROMA_DB_DIR)
    env_present = Path(".env").is_file()

    endpoint_reachable: bool | None = None
    if provider in ("ollama", "openai_compatible"):
        import httpx

        base = (settings.LLM_BASE_URL or ("http://localhost:11434/v1" if provider == "ollama" else "")).rstrip("/")
        if base:
            try:
                resp = httpx.get(f"{base}/models", timeout=2.5)
                endpoint_reachable = resp.status_code < 500
            except Exception:
                endpoint_reachable = False

    healthy = bool(provider_ok and chroma_ok)
    payload = {
        "status": "ready" if healthy else "not_ready",
        "version": __version__,
        "provider": provider,
        "provider_configured": provider_ok,
        "model": settings.active_model_name,
        "embedding_model": settings.EMBEDDING_MODEL,
        "chroma_db_dir": settings.CHROMA_DB_DIR,
        "chroma_writable": chroma_ok,
        "auth_enabled": bool(settings.API_AUTH_TOKEN),
        "env_file_present": env_present,
        "endpoint_reachable": endpoint_reachable,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"status: {payload['status']} (v{__version__})")
        print(f"provider: {provider} | model: {payload['model']} | configured: {provider_ok}")
        print(f"embedding_model: {payload['embedding_model']}")
        print(f"chroma_db_dir: {payload['chroma_db_dir']} (writable: {chroma_ok})")
        print(f"api_auth_enabled: {payload['auth_enabled']} | env_file: {env_present}")
        if endpoint_reachable is not None:
            print(f"endpoint_reachable: {endpoint_reachable}")
    return 0 if healthy else 1


def _sanitize_url(url: str) -> str:
    """Return a URL without credentials, query string, or fragment."""
    from urllib.parse import urlsplit, urlunsplit

    value = (url or "").strip()
    if not value:
        return ""
    try:
        parts = urlsplit(value)
    except ValueError:
        return ""
    if not parts.scheme or not parts.netloc:
        return value.split("?", 1)[0].split("#", 1)[0]
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _sanitized_config() -> dict:
    """Build a view of runtime settings that is safe to print or share.

    Secret values are never included. Each secret is reported only as a
    boolean flag showing whether it is configured.
    """
    from src.config import settings

    env_present = Path(".env").is_file() or (Path(__file__).resolve().parent.parent / ".env").is_file()
    return {
        "version": __version__,
        "provider": (settings.LLM_PROVIDER or "groq").strip().lower(),
        "provider_configured": settings.is_provider_configured(),
        "model": settings.active_model_name,
        "groq_model": settings.GROQ_MODEL,
        "llm_model": settings.LLM_MODEL,
        "llm_base_url": _sanitize_url(settings.LLM_BASE_URL),
        "embedding_model": settings.EMBEDDING_MODEL,
        "rerank_model": settings.RERANK_MODEL,
        "device": settings.DEVICE,
        "vector_backend": settings.VECTOR_BACKEND,
        "reranker_backend": settings.RERANKER_BACKEND,
        "chroma_db_dir": settings.CHROMA_DB_DIR,
        "chroma_collection_name": settings.CHROMA_COLLECTION_NAME,
        "chunk_size": settings.CHUNK_SIZE,
        "chunk_overlap": settings.CHUNK_OVERLAP,
        "top_k_retrieval": settings.TOP_K_RETRIEVAL,
        "dense_k": settings.DENSE_K,
        "sparse_k": settings.SPARSE_K,
        "rerank_top_n": settings.RERANK_TOP_N,
        "dense_weight": settings.DENSE_WEIGHT,
        "sparse_weight": settings.SPARSE_WEIGHT,
        "temperature": settings.TEMPERATURE,
        "score_threshold": settings.SCORE_THRESHOLD,
        "mmr_diversity_weight": settings.MMR_DIVERSITY_WEIGHT,
        "max_output_tokens": settings.MAX_OUTPUT_TOKENS,
        "max_context_chars": settings.MAX_CONTEXT_CHARS,
        "rate_limit_seconds": settings.RATE_LIMIT_SECONDS,
        "api_rate_limit_rpm": settings.API_RATE_LIMIT_RPM,
        "daily_global_query_limit": settings.DAILY_GLOBAL_QUERY_LIMIT,
        "auth_configured": bool((settings.API_AUTH_TOKEN or "").strip()),
        "groq_api_key_configured": bool((settings.GROQ_API_KEY or "").strip()),
        "llm_api_key_configured": bool((settings.LLM_API_KEY or "").strip()),
        "api_auth_token_configured": bool((settings.API_AUTH_TOKEN or "").strip()),
        "hf_token_configured": bool(
            (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
        ),
        "env_file_present": env_present,
    }


def _cmd_config(args: argparse.Namespace) -> int:
    payload = _sanitized_config()
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        for key, value in payload.items():
            print(f"{key}: {value}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from src.config import settings
    from src.pipeline import RAGPipeline, optional_llm_init

    overlap = getattr(args, "chunk_overlap", DEFAULT_INGEST_CHUNK_OVERLAP)
    if overlap < 0 or overlap >= settings.CHUNK_SIZE:
        print(
            f"error: --chunk-overlap must be between 0 and {settings.CHUNK_SIZE - 1} "
            f"(configured CHUNK_SIZE is {settings.CHUNK_SIZE}).",
            file=sys.stderr,
        )
        return 2

    doc_targets = [os.path.abspath(p) for p in args.documents]
    with optional_llm_init():
        pipeline = RAGPipeline(
            doc_targets[0] if len(doc_targets) == 1 else doc_targets,
            chunk_overlap=overlap,
        )

    summary = {
        "doc_id": pipeline.doc_id,
        "documents": [os.path.basename(p) for p in doc_targets],
        "pages": pipeline.metrics.get("document_pages", 0),
        "chunks": pipeline.metrics.get("chunks_created", 0),
        "chunk_overlap": overlap,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Indexed {len(doc_targets)} file(s) -> doc_id={summary['doc_id']} "
            f"({summary['pages']} pages, {summary['chunks']} chunks, overlap={summary['chunk_overlap']})"
        )
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from hybrid_rag.mcp_server import HybridRAGMCPServer

    doc_targets = (
        [os.path.abspath(p) for p in args.documents] if args.documents else ["data/cloud_architecture_handbook.pdf"]
    )
    server = HybridRAGMCPServer(doc_targets)
    server.serve_stdio()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag",
        description="CLI for Advanced Hybrid RAG Engine (API server, Streamlit UI, document queries, and evaluation).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start the FastAPI REST & SSE server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    serve_p.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    serve_p.set_defaults(handler=_cmd_serve)

    ui_p = sub.add_parser("ui", help="Launch the Streamlit interactive workbench")
    ui_p.add_argument("--address", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    ui_p.add_argument("--port", type=int, default=8501, help="Bind port (default: 8501)")
    ui_p.add_argument("--app", default=None, help="Optional path to app.py")
    ui_p.add_argument("--no-theme-defaults", action="store_true", help="Skip default dark palette flags")
    ui_p.set_defaults(handler=_cmd_ui)

    query_p = sub.add_parser("query", help="Run a one-shot RAG query against local document(s)")
    query_p.add_argument("documents", nargs="+", help="One or more supported document paths")
    query_p.add_argument("-q", "--question", required=True, help="Question to answer")
    query_p.add_argument("--provider", choices=["groq", "ollama", "cloudflare", "openai_compatible"], default=None)
    query_p.add_argument("--model", default=None, help="Optional model name override")
    query_p.add_argument(
        "--timeout", type=_positive_timeout, metavar="SECONDS", help="Override LLM_TIMEOUT_SECONDS for this query"
    )
    query_p.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Return page-cited FlashRank evidence chunks without calling an external LLM",
    )
    query_p.add_argument(
        "--filter-file",
        dest="filter_files",
        action="append",
        default=[],
        help="Restrict retrieval to specific filename(s) or doc_id(s)",
    )
    query_p.add_argument("--json", action="store_true", help="Output structured JSON response")
    query_p.set_defaults(handler=_cmd_query)

    sub.add_parser("eval", help="Run retrieval & faithfulness evaluation (delegates to src.evaluate)")

    health_p = sub.add_parser("health", help="Verify local storage, LLM configuration, and endpoint readiness")
    health_p.add_argument("--json", action="store_true", help="Output structured JSON diagnostics")
    health_p.set_defaults(handler=_cmd_health)

    config_p = sub.add_parser("config", help="Print sanitized runtime settings without secret values")
    config_p.add_argument("--json", action="store_true", help="Output structured JSON settings")
    config_p.set_defaults(handler=_cmd_config)

    ingest_p = sub.add_parser("ingest", help="Pre-index document(s) into ChromaDB, BM25, and chunk caches")
    ingest_p.add_argument("documents", nargs="+", help="One or more supported document paths")
    ingest_p.add_argument(
        "--chunk-overlap",
        type=_chunk_overlap,
        default=DEFAULT_INGEST_CHUNK_OVERLAP,
        metavar="N",
        help=(
            f"Character overlap between adjacent chunks for this ingestion (default: {DEFAULT_INGEST_CHUNK_OVERLAP}; "
            "must be non-negative and smaller than CHUNK_SIZE)"
        ),
    )
    ingest_p.add_argument("--json", action="store_true", help="Output structured JSON ingestion summary")
    ingest_p.set_defaults(handler=_cmd_ingest)

    mcp_p = sub.add_parser("mcp", help="Run a Model Context Protocol (MCP) stdio server for the workspace")
    mcp_p.add_argument(
        "documents",
        nargs="*",
        help="Optional document paths to preload (default: data/cloud_architecture_handbook.pdf)",
    )
    mcp_p.set_defaults(handler=_cmd_mcp)

    ver_p = sub.add_parser("version", help="Print installed version")
    ver_p.set_defaults(handler=lambda _args: (print(f"advanced-hybrid-rag {__version__}"), 0)[1])

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arg_list = list(sys.argv[1:] if argv is None else argv)
    if arg_list and arg_list[0] == "eval":
        return _cmd_eval(arg_list[1:])

    parser = build_parser()
    args = parser.parse_args(arg_list)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
