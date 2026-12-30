"""Pydantic request and response schemas for the Hybrid RAG FastAPI service."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import settings
from src.security import check_prompt_security


def _validate_safe_question(value: str) -> str:
    clean = value.strip()
    if not clean:
        raise ValueError("Question cannot be empty or whitespace.")
    sec_result = check_prompt_security(clean, max_length=settings.MAX_QUERY_LENGTH)
    if not sec_result.is_safe:
        raise ValueError(sec_result.reason)
    return clean


class Message(BaseModel):
    role: Literal["user", "assistant"] = Field(..., description="Role: 'user' or 'assistant'")
    content: str = Field(..., min_length=1, max_length=4000, description="Message text")


class QueryRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "What control-plane SLA and p99 latency target does NebulaCloud guarantee?",
                "document_path": "data/cloud_architecture_handbook.pdf",
                "chat_history": [],
            }
        }
    )

    question: str = Field(..., description="User query about the document")
    doc_id: str | None = Field(None, description="Document ID returned during upload")
    document_path: str | None = Field(None, description="Path or filename inside data/")
    document_paths: list[str] | None = Field(
        None, description="Optional list of filenames inside data/ for multi-doc Q&A"
    )
    source_files: list[str] | None = Field(
        None, description="Optional filenames or doc_ids to restrict retrieval within an active multi-doc workspace"
    )
    diversity_weight: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Optional MMR diversity weight for this request (0.0 = relevance only). Defaults to MMR_DIVERSITY_WEIGHT",
    )
    chat_history: list[Message] = Field(
        default_factory=list,
        max_length=20,
        description="Prior conversation turns (capped at 20 turns)",
    )
    retrieval_only: bool = Field(
        default=False,
        description="When true, return reranked page-cited evidence chunks without calling an external LLM",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, v: str) -> str:
        return _validate_safe_question(v)


class SourceItem(BaseModel):
    file: str
    page: int
    score: Optional[float] = None
    text: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem]
    doc_id: str
    cached: bool = False
    mode: Literal["rag", "retrieval_only", "empty"] = "rag"
    retrieval_meta: dict[str, Any] = Field(default_factory=dict)
    citation_verification: dict[str, Any] = Field(default_factory=dict)


class WorkspaceRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document_paths": ["cloud_architecture_handbook.pdf", "incident_postmortem_2026_02.md"],
            }
        }
    )

    document_paths: list[str] = Field(
        ...,
        min_length=1,
        max_length=25,
        description="List of supported document filenames in data/ to index as one workspace",
    )


class CacheClearResponse(BaseModel):
    cleared: bool
    entries_cleared: int


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    files: list[str] = Field(default_factory=list)
    path: str
    pages: int
    chunks: int


class DocumentEvictionResponse(BaseModel):
    doc_id: str
    evicted: bool
    detail: str
    purge_details: dict[str, int] = Field(default_factory=dict)


class JobDeletionResponse(BaseModel):
    job_id: str
    deleted: bool
    detail: str


class IngestionJobInfo(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    files: list[str] = Field(default_factory=list)
    doc_id: str | None = None
    filename: str | None = None
    pages: int = 0
    chunks: int = 0
    error: str | None = None
    created_at: float
    updated_at: float


class ModelTargetRequest(BaseModel):
    label: str | None = None
    provider: Literal["groq", "ollama", "openai_compatible", "cloudflare"] = "groq"
    model: str | None = None
    base_url: str | None = None


class CompareRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "Summarize the operational risks for FY2026.",
                "document_path": "data/cloud_architecture_handbook.pdf",
                "targets": [
                    {"label": "Groq", "provider": "groq", "model": "llama-3.1-8b-instant"},
                    {"label": "Ollama", "provider": "ollama", "model": "llama3.2"},
                ],
            }
        }
    )

    question: str = Field(..., description="User query to evaluate side-by-side")
    doc_id: str | None = None
    document_path: str | None = None
    document_paths: list[str] | None = None
    source_files: list[str] | None = None
    diversity_weight: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Optional MMR diversity weight for this request (0.0 = relevance only). Defaults to MMR_DIVERSITY_WEIGHT",
    )
    chat_history: list[Message] = Field(default_factory=list, max_length=20)
    targets: list[ModelTargetRequest] = Field(..., min_length=1, max_length=4)

    @field_validator("question")
    @classmethod
    def validate_compare_question(cls, v: str) -> str:
        return _validate_safe_question(v)


class ModelComparisonItem(BaseModel):
    label: str
    provider: str
    model: str
    answer: str
    latency_ms: float
    citation_verification: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class CompareResponse(BaseModel):
    question: str
    doc_id: str
    sources: list[SourceItem]
    retrieval_meta: dict[str, Any] = Field(default_factory=dict)
    comparisons: list[ModelComparisonItem]
