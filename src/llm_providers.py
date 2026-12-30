"""LLM provider adapters for Groq, Ollama, and OpenAI-compatible endpoints."""

from __future__ import annotations

import asyncio
import atexit
import json
import threading
from collections.abc import AsyncIterator, Iterator
from time import sleep
from typing import Any

import httpx
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_groq import ChatGroq

from src.config import settings

_SYNC_CLIENT_POOL: dict[float, httpx.Client] = {}
_SYNC_POOL_LOCK = threading.Lock()
_REAL_HTTPX_CLIENT_MODULE = getattr(httpx.Client, "__module__", "")
_REAL_HTTPX_ASYNC_CLIENT_MODULE = getattr(httpx.AsyncClient, "__module__", "")


def _close_pooled_clients() -> None:
    with _SYNC_POOL_LOCK:
        for client in _SYNC_CLIENT_POOL.values():
            try:
                client.close()
            except Exception:
                pass
        _SYNC_CLIENT_POOL.clear()


atexit.register(_close_pooled_clients)


def _get_pooled_sync_client(timeout_seconds: float) -> httpx.Client | None:
    """Returns a pooled httpx.Client unless httpx.Client is patched (e.g. unit tests)."""
    if getattr(httpx.Client, "__module__", "") != _REAL_HTTPX_CLIENT_MODULE:
        return None
    timeout = float(timeout_seconds)
    with _SYNC_POOL_LOCK:
        client = _SYNC_CLIENT_POOL.get(timeout)
        if client is None or client.is_closed:
            client = httpx.Client(timeout=timeout)
            _SYNC_CLIENT_POOL[timeout] = client
        return client


def _get_unpatched_async_client(timeout_seconds: float) -> bool:
    """Returns True when httpx.AsyncClient is unpatched and safe for long-lived pooling."""
    return getattr(httpx.AsyncClient, "__module__", "") == _REAL_HTTPX_ASYNC_CLIENT_MODULE


def _parse_sse_delta(line: str) -> str | None:
    """Extracts a delta content string from one SSE line, returning None for control/empty lines."""
    if not line or not line.startswith("data: "):
        return None
    raw = line[6:].strip()
    if not raw or raw == "[DONE]":
        return "" if raw == "[DONE]" else None
    chunk_json = json.loads(raw)
    return chunk_json["choices"][0].get("delta", {}).get("content", "")


class OpenAICompatibleChatModel(BaseChatModel):
    """Lightweight ChatModel for local Ollama or OpenAI-compatible /v1/chat/completions endpoints."""

    model_name: str
    base_url: str
    api_key: str = ""
    temperature: float = 0.1
    max_tokens: int = 1024
    timeout_seconds: float = 60.0
    max_retries: int = 2
    retry_backoff_seconds: float = 0.4

    @property
    def _llm_type(self) -> str:
        return "openai-compatible"

    def _to_payload(self, messages: list[BaseMessage], stream: bool = False) -> dict[str, Any]:
        role_map = {"human": "user", "ai": "assistant", "system": "system"}
        formatted = [{"role": role_map.get(m.type, "user"), "content": str(m.content)} for m in messages]
        return {
            "model": self.model_name,
            "messages": formatted,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": stream,
        }

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        if isinstance(exc, httpx.TransportError):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            return exc.response.status_code in {429, 500, 502, 503, 504}
        return False

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        payload = self._to_payload(messages, stream=False)
        if stop:
            payload["stop"] = stop
        attempts = max(1, int(self.max_retries) + 1)
        last_exc: Exception | None = None
        pooled = _get_pooled_sync_client(self.timeout_seconds)
        for attempt in range(attempts):
            try:
                if pooled is not None:
                    resp = pooled.post(url, json=payload, headers=self._headers())
                    resp.raise_for_status()
                    data = resp.json()
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        resp = client.post(url, json=payload, headers=self._headers())
                        resp.raise_for_status()
                        data = resp.json()
                text = data["choices"][0]["message"]["content"]
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= attempts or not self._is_retryable(exc):
                    raise
                sleep(self.retry_backoff_seconds * (2**attempt))
        raise last_exc  # pragma: no cover

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        payload = self._to_payload(messages, stream=True)
        if stop:
            payload["stop"] = stop
        attempts = max(1, int(self.max_retries) + 1)
        pooled = _get_pooled_sync_client(self.timeout_seconds)
        for attempt in range(attempts):
            emitted_any = False
            try:
                if pooled is not None:
                    with pooled.stream("POST", url, json=payload, headers=self._headers()) as resp:
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if not line or not line.startswith("data: "):
                                continue
                            raw = line[6:].strip()
                            if raw == "[DONE]":
                                break
                            delta = _parse_sse_delta(line)
                            if delta:
                                emitted_any = True
                                chunk = ChatGenerationChunk(message=AIMessageChunk(content=delta))
                                if run_manager:
                                    run_manager.on_llm_new_token(delta)
                                yield chunk
                else:
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        with client.stream("POST", url, json=payload, headers=self._headers()) as resp:
                            resp.raise_for_status()
                            for line in resp.iter_lines():
                                if not line or not line.startswith("data: "):
                                    continue
                                raw = line[6:].strip()
                                if raw == "[DONE]":
                                    break
                                delta = _parse_sse_delta(line)
                                if delta:
                                    emitted_any = True
                                    chunk = ChatGenerationChunk(message=AIMessageChunk(content=delta))
                                    if run_manager:
                                        run_manager.on_llm_new_token(delta)
                                    yield chunk
                return
            except Exception as exc:
                if emitted_any or attempt + 1 >= attempts or not self._is_retryable(exc):
                    raise
                sleep(self.retry_backoff_seconds * (2**attempt))

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """Streams SSE tokens asynchronously using httpx.AsyncClient without blocking worker threads."""
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        payload = self._to_payload(messages, stream=True)
        if stop:
            payload["stop"] = stop
        attempts = max(1, int(self.max_retries) + 1)
        limits = (
            httpx.Limits(max_keepalive_connections=10, max_connections=20)
            if _get_unpatched_async_client(self.timeout_seconds)
            else None
        )
        for attempt in range(attempts):
            emitted_any = False
            try:
                client_kwargs: dict[str, Any] = {"timeout": self.timeout_seconds}
                if limits is not None:
                    client_kwargs["limits"] = limits
                async with httpx.AsyncClient(**client_kwargs) as client:
                    async with client.stream("POST", url, json=payload, headers=self._headers()) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line or not line.startswith("data: "):
                                continue
                            raw = line[6:].strip()
                            if raw == "[DONE]":
                                break
                            delta = _parse_sse_delta(line)
                            if delta:
                                emitted_any = True
                                chunk = ChatGenerationChunk(message=AIMessageChunk(content=delta))
                                if run_manager:
                                    await run_manager.on_llm_new_token(delta)
                                yield chunk
                return
            except Exception as exc:
                if emitted_any or attempt + 1 >= attempts or not self._is_retryable(exc):
                    raise
                await asyncio.sleep(self.retry_backoff_seconds * (2**attempt))


def build_chat_model(
    max_tokens: int | None = None,
    provider: str | None = None,
    model_name: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> BaseChatModel:
    """Instantiates the configured ChatModel for Groq, Ollama, Cloudflare Workers AI, or OpenAI-compatible servers."""
    active_provider = (provider or settings.LLM_PROVIDER or "groq").strip().lower()
    target_tokens = max_tokens or settings.MAX_OUTPUT_TOKENS
    default_models = {
        "ollama": "llama3.2",
        "cloudflare": "@cf/meta/llama-3.1-8b-instruct",
        "openai_compatible": settings.active_model_name,
    }
    if active_provider in default_models:
        resolved_url = (
            base_url or settings.LLM_BASE_URL or ("http://localhost:11434/v1" if active_provider == "ollama" else "")
        ).rstrip("/")
        resolved_key = api_key or settings.LLM_API_KEY or ("ollama" if active_provider == "ollama" else "")
        resolved_model = model_name or settings.LLM_MODEL or default_models[active_provider]
        return OpenAICompatibleChatModel(
            model_name=resolved_model,
            base_url=resolved_url,
            api_key=resolved_key,
            temperature=settings.TEMPERATURE,
            max_tokens=target_tokens,
            timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
            max_retries=settings.LLM_MAX_RETRIES,
        )

    return ChatGroq(
        groq_api_key=api_key or settings.GROQ_API_KEY,
        model_name=model_name or settings.GROQ_MODEL,
        temperature=settings.TEMPERATURE,
        max_tokens=target_tokens,
        timeout=settings.LLM_TIMEOUT_SECONDS,
        max_retries=settings.LLM_MAX_RETRIES,
        streaming=True,
    )


__all__ = ["OpenAICompatibleChatModel", "build_chat_model", "check_provider_health"]


def check_provider_health(timeout_seconds: float = 3.0) -> dict[str, object]:
    """Checks whether the configured generation provider accepts its credentials.

    A present key is not proof that generation works. The UI uses this result
    before claiming a provider is connected. No credential value is returned.
    """
    provider = (settings.LLM_PROVIDER or "groq").strip().lower()
    if not settings.is_provider_configured():
        return {
            "status": "not_configured",
            "available": False,
            "provider": provider,
            "message": "No generation provider is configured.",
        }

    if provider == "groq":
        url = "https://api.groq.com/openai/v1/models"
        headers = {"Authorization": f"Bearer {settings.GROQ_API_KEY}"}
    else:
        base_url = (settings.LLM_BASE_URL or ("http://localhost:11434/v1" if provider == "ollama" else "")).rstrip("/")
        if not base_url:
            return {
                "status": "not_configured",
                "available": False,
                "provider": provider,
                "message": "No generation endpoint is configured.",
            }
        url = f"{base_url}/models"
        api_key = settings.LLM_API_KEY or ("ollama" if provider == "ollama" else "")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    try:
        with httpx.Client(timeout=max(0.5, float(timeout_seconds))) as client:
            response = client.get(url, headers=headers)
        if response.status_code == 200:
            return {
                "status": "available",
                "available": True,
                "provider": provider,
                "message": "Generation provider is available.",
            }
        if response.status_code in {401, 403}:
            return {
                "status": "invalid_credentials",
                "available": False,
                "provider": provider,
                "message": "Generation credentials were rejected. Retrieval Only mode is active.",
            }
        return {
            "status": "unavailable",
            "available": False,
            "provider": provider,
            "message": "Generation provider is temporarily unavailable. Retrieval Only mode is active.",
        }
    except Exception:
        return {
            "status": "unavailable",
            "available": False,
            "provider": provider,
            "message": "Generation provider could not be reached. Retrieval Only mode is active.",
        }
