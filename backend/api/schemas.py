"""Pydantic models = the exact shapes of the API contract (docs/API_CONTRACT.md)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Counts(BaseModel):
    text: int
    tables: int
    images: int


class UploadResponse(BaseModel):
    status: Literal["success"] = "success"
    document_id: str
    document_name: str
    pages: int
    message: str
    warnings: list[str]
    counts: Counts


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document_id: Optional[str] = None

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty")
        return value


class Source(BaseModel):
    document_name: str
    page_number: int
    content_type: Literal["text", "table", "image", "chart"]
    item_id: str
    snippet: str
    table_markdown: Optional[str] = None
    image_url: Optional[str] = None  # relative, e.g. "/files/images/abc123"


class AskResponse(BaseModel):
    answer: str
    found: bool
    sources: list[Source]


class DocumentInfo(BaseModel):
    document_id: str
    document_name: str
    pages: int
    uploaded_at: str  # ISO 8601 UTC, e.g. 2026-01-31T09:30:00Z


class DocumentsResponse(BaseModel):
    documents: list[DocumentInfo]


class Providers(BaseModel):
    llm: Literal["offline", "ollama", "gemini"]
    embeddings: Literal["offline", "ollama", "gemini"]
    vision: bool
    ocr: Literal["available", "unavailable"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    providers: Providers


class ErrorResponse(BaseModel):
    detail: str
