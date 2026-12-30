"""Typed synchronous and async HTTP SDK clients for the Hybrid RAG FastAPI service."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx


class _BaseClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_token: str | None = None,
        timeout_seconds: float = 60.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_token = (api_token or "").strip()
        self.timeout_seconds = float(timeout_seconds)

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        return headers

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"


class HybridRAGClient(_BaseClient):
    """Synchronous HTTP client for querying, uploading, and streaming against the Hybrid RAG API."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_token: str | None = None,
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ):
        super().__init__(base_url=base_url, api_token=api_token, timeout_seconds=timeout_seconds)
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=self.timeout_seconds)

    def __enter__(self) -> HybridRAGClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client and not self._client.is_closed:
            self._client.close()

    def health(self) -> dict[str, Any]:
        resp = self._client.get(self._url("/health"), headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    def get_page_preview(self, doc_id: str, page_number: int, *, file: str | None = None, dpi: int = 150) -> bytes:
        """Fetch a rendered PDF page as PNG bytes."""
        params: dict[str, int | str] = {"dpi": dpi}
        if file is not None:
            params["file"] = file
        resp = self._client.get(
            self._url(f"/documents/{doc_id}/pages/{page_number}.png"), params=params, headers=self._headers()
        )
        resp.raise_for_status()
        return resp.content

    def upload(self, file_path: str | Path) -> dict[str, Any]:
        target = Path(file_path)
        with target.open("rb") as handle:
            resp = self._client.post(
                self._url("/upload"),
                files={"file": (target.name, handle)},
                headers=self._headers(),
            )
        resp.raise_for_status()
        return resp.json()

    def query(
        self,
        question: str,
        *,
        doc_id: str | None = None,
        document_path: str | None = None,
        source_files: Sequence[str] | None = None,
        chat_history: Sequence[dict[str, str]] | None = None,
        retrieval_only: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "question": question,
            "doc_id": doc_id,
            "document_path": document_path,
            "chat_history": list(chat_history or []),
            "retrieval_only": bool(retrieval_only),
        }
        if source_files:
            payload["source_files"] = list(source_files)
        resp = self._client.post(self._url("/query"), json=payload, headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    def stream(
        self,
        question: str,
        *,
        doc_id: str | None = None,
        document_path: str | None = None,
        source_files: Sequence[str] | None = None,
        chat_history: Sequence[dict[str, str]] | None = None,
        retrieval_only: bool = False,
    ) -> Iterator[dict[str, Any]]:
        payload: dict[str, Any] = {
            "question": question,
            "doc_id": doc_id,
            "document_path": document_path,
            "chat_history": list(chat_history or []),
            "retrieval_only": bool(retrieval_only),
        }
        if source_files:
            payload["source_files"] = list(source_files)
        with self._client.stream("POST", self._url("/stream"), json=payload, headers=self._headers()) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if raw == "[DONE]":
                    break
                yield json.loads(raw)

    def compare(
        self,
        question: str,
        targets: Sequence[dict[str, Any]],
        *,
        doc_id: str | None = None,
        document_path: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "question": question,
            "doc_id": doc_id,
            "document_path": document_path,
            "targets": list(targets),
        }
        resp = self._client.post(self._url("/compare"), json=payload, headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        resp = self._client.delete(self._url(f"/documents/{doc_id}"), headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    def list_jobs(self) -> list[dict[str, Any]]:
        resp = self._client.get(self._url("/jobs"), headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    def get_job(self, job_id: str) -> dict[str, Any]:
        resp = self._client.get(self._url(f"/jobs/{job_id}"), headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    def delete_job(self, job_id: str) -> dict[str, Any]:
        resp = self._client.delete(self._url(f"/jobs/{job_id}"), headers=self._headers())
        resp.raise_for_status()
        return resp.json()


class AsyncHybridRAGClient(_BaseClient):
    """Asynchronous HTTP client for querying and SSE streaming against the Hybrid RAG API."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_token: str | None = None,
        timeout_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ):
        super().__init__(base_url=base_url, api_token=api_token, timeout_seconds=timeout_seconds)
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=self.timeout_seconds)

    async def __aenter__(self) -> AsyncHybridRAGClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client and not self._client.is_closed:
            await self._client.aclose()

    async def health(self) -> dict[str, Any]:
        resp = await self._client.get(self._url("/health"), headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    async def get_page_preview(
        self, doc_id: str, page_number: int, *, file: str | None = None, dpi: int = 150
    ) -> bytes:
        """Fetch a rendered PDF page as PNG bytes."""
        params: dict[str, int | str] = {"dpi": dpi}
        if file is not None:
            params["file"] = file
        resp = await self._client.get(
            self._url(f"/documents/{doc_id}/pages/{page_number}.png"), params=params, headers=self._headers()
        )
        resp.raise_for_status()
        return resp.content

    async def query(
        self,
        question: str,
        *,
        doc_id: str | None = None,
        document_path: str | None = None,
        source_files: Sequence[str] | None = None,
        chat_history: Sequence[dict[str, str]] | None = None,
        retrieval_only: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "question": question,
            "doc_id": doc_id,
            "document_path": document_path,
            "chat_history": list(chat_history or []),
            "retrieval_only": bool(retrieval_only),
        }
        if source_files:
            payload["source_files"] = list(source_files)
        resp = await self._client.post(self._url("/query"), json=payload, headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    async def stream(
        self,
        question: str,
        *,
        doc_id: str | None = None,
        document_path: str | None = None,
        source_files: Sequence[str] | None = None,
        chat_history: Sequence[dict[str, str]] | None = None,
        retrieval_only: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        payload: dict[str, Any] = {
            "question": question,
            "doc_id": doc_id,
            "document_path": document_path,
            "chat_history": list(chat_history or []),
            "retrieval_only": bool(retrieval_only),
        }
        if source_files:
            payload["source_files"] = list(source_files)
        async with self._client.stream("POST", self._url("/stream"), json=payload, headers=self._headers()) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if raw == "[DONE]":
                    break
                yield json.loads(raw)

    async def list_jobs(self) -> list[dict[str, Any]]:
        resp = await self._client.get(self._url("/jobs"), headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    async def get_job(self, job_id: str) -> dict[str, Any]:
        resp = await self._client.get(self._url(f"/jobs/{job_id}"), headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    async def delete_job(self, job_id: str) -> dict[str, Any]:
        resp = await self._client.delete(self._url(f"/jobs/{job_id}"), headers=self._headers())
        resp.raise_for_status()
        return resp.json()


__all__ = ["HybridRAGClient", "AsyncHybridRAGClient"]
