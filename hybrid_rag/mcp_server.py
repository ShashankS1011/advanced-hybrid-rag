"""Zero-dependency Model Context Protocol (MCP) stdio server for Hybrid RAG workspaces."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from typing import Any, TextIO

from hybrid_rag import __version__
from src.config import settings
from src.pipeline import verify_answer_citations
from src.security import check_prompt_security, sanitize_error_message

MCP_PROTOCOL_VERSION = "2024-11-05"

_TOOL_DEFINITIONS = [
    {
        "name": "list_documents",
        "description": (
            "List active documents, chunk/page metrics, and non-sensitive retrieval configuration "
            "loaded in the Hybrid RAG MCP workspace."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "query_documents",
        "description": (
            "Search the active Hybrid RAG workspace and return cited evidence chunks, adaptive retrieval metadata, "
            "and a grounded answer (falls back to retrieval-only evidence if no LLM key is configured)."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["question"],
            "properties": {
                "question": {"type": "string", "description": "Question to answer from loaded documents."},
                "doc_filter": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of source filenames or doc_ids to scope retrieval.",
                },
                "top_n": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Optional top-N reranked chunk count override.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "verify_citations",
        "description": "Audit [Page X] citations in a draft answer against retrieved source pages and quote spans.",
        "inputSchema": {
            "type": "object",
            "required": ["answer", "sources"],
            "properties": {
                "answer": {"type": "string", "description": "Generated or draft answer containing [Page X] citations."},
                "sources": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Retrieved source items containing page, file, and text fields.",
                },
            },
            "additionalProperties": False,
        },
    },
]


class HybridRAGMCPServer:
    """JSON-RPC 2.0 MCP server exposing list_documents, query_documents, and verify_citations tools."""

    def __init__(self, document_paths: str | Sequence[str] | None = None, pipeline: Any = None):
        if pipeline is not None:
            self.pipeline = pipeline
        else:
            from src.pipeline import RAGPipeline, optional_llm_init

            targets = (
                [document_paths]
                if isinstance(document_paths, (str, os.PathLike))
                else list(document_paths or ["data/cloud_architecture_handbook.pdf"])
            )
            with optional_llm_init():
                self.pipeline = RAGPipeline(targets[0] if len(targets) == 1 else targets)

    def _tool_list_documents(self) -> dict[str, Any]:
        paths = list(getattr(self.pipeline, "document_paths", None) or [self.pipeline.document_path])
        return {
            "doc_id": getattr(self.pipeline, "doc_id", "default"),
            "documents": [os.path.basename(str(p)) for p in paths],
            "pages": self.pipeline.metrics.get("document_pages", 0),
            "chunks": self.pipeline.metrics.get("chunks_created", 0),
            "provider": settings.LLM_PROVIDER,
            "vector_backend": settings.VECTOR_BACKEND,
            "reranker_backend": settings.RERANKER_BACKEND,
            "rerank_top_n": settings.RERANK_TOP_N,
        }

    def _tool_query_documents(self, arguments: dict[str, Any]) -> dict[str, Any]:
        question = str(arguments.get("question", "")).strip()
        sec = check_prompt_security(question, max_length=settings.MAX_QUERY_LENGTH)
        if not sec.is_safe:
            raise ValueError(sec.reason)

        doc_filter = arguments.get("doc_filter")
        if doc_filter is not None and not isinstance(doc_filter, list):
            raise ValueError("doc_filter must be an array of filenames or doc_ids.")

        orig_top_n = settings.RERANK_TOP_N
        top_n = arguments.get("top_n")
        if top_n is not None:
            if isinstance(top_n, bool) or not isinstance(top_n, int) or not (1 <= top_n <= 20):
                raise ValueError("top_n must be an integer between 1 and 20.")
            settings.RERANK_TOP_N = top_n

        try:
            docs = self.pipeline.retrieve_chunks(question, doc_filter=doc_filter)
            sources = [
                {
                    "file": doc.metadata.get("source_file", "Document"),
                    "page": int(doc.metadata.get("page_number", 1) or 1),
                    "score": getattr(doc, "relevance_score", None),
                    "text": doc.page_content,
                }
                for doc in docs
            ]
            retrieval_meta = dict(getattr(self.pipeline, "last_retrieval_meta", {}) or {})

            if not docs:
                answer = "I couldn't find relevant information in the supplied document."
                mode = "retrieval_empty"
            elif settings.is_provider_configured():
                try:
                    answer = "".join(self.pipeline.stream_answer(question, docs)).strip()
                    mode = "rag"
                except Exception as exc:
                    answer = f"Retrieval succeeded ({len(sources)} chunks), but LLM generation failed: {sanitize_error_message(exc)}"
                    mode = "retrieval_only"
            else:
                answer = "Retrieval-only mode (no LLM provider configured). Inspect retrieved source chunks below."
                mode = "retrieval_only"

            return {
                "question": question,
                "mode": mode,
                "answer": answer,
                "sources": sources,
                "doc_id": getattr(self.pipeline, "doc_id", "default"),
                "retrieval_meta": retrieval_meta,
                "citation_verification": verify_answer_citations(answer, sources),
            }
        finally:
            settings.RERANK_TOP_N = orig_top_n

    @staticmethod
    def _tool_verify_citations(arguments: dict[str, Any]) -> dict[str, Any]:
        answer = str(arguments.get("answer", ""))
        sources = arguments.get("sources")
        if not isinstance(sources, list):
            raise ValueError("sources must be an array of source objects.")
        return verify_answer_citations(answer, sources)

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Handles a single decoded JSON-RPC 2.0 request and returns a response dict (or None for notifications)."""
        req_id = message.get("id")
        method = str(message.get("method", ""))
        params = message.get("params") or {}

        # Notifications do not carry an id and expect no reply
        if req_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_proto = str(params.get("protocolVersion") or MCP_PROTOCOL_VERSION)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_proto or MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "advanced-hybrid-rag", "version": __version__},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _TOOL_DEFINITIONS}}

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            arguments = params.get("arguments") or {}
            try:
                if tool_name == "list_documents":
                    payload = self._tool_list_documents()
                elif tool_name == "query_documents":
                    payload = self._tool_query_documents(arguments)
                elif tool_name == "verify_citations":
                    payload = self._tool_verify_citations(arguments)
                else:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                    }
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": str(exc)}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        """Runs the newline-delimited JSON-RPC 2.0 MCP loop over stdin/stdout."""
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError as exc:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
                stdout.write(json.dumps(err) + "\n")
                stdout.flush()
                continue
            response = self.handle_request(msg)
            if response is not None:
                stdout.write(json.dumps(response) + "\n")
                stdout.flush()


__all__ = ["HybridRAGMCPServer", "MCP_PROTOCOL_VERSION"]
