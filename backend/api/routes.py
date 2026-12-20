"""HTTP endpoints. Thin layer: validate input, call the pipeline, shape the output."""

from __future__ import annotations

import logging
from dataclasses import asdict

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from backend.api.schemas import (
    AskRequest, AskResponse, DocumentInfo, DocumentsResponse, ErrorResponse,
    HealthResponse, Providers, UploadResponse,
)
from backend.errors import FileTooLargeError, InvalidPdfError
from backend.rag.pipeline import RagPipeline
from backend.storage import safe_filename

log = logging.getLogger(__name__)
router = APIRouter()

PDF_MAGIC = b"%PDF-"
CHUNK = 1024 * 1024


def _pipeline(request: Request) -> RagPipeline:
    return request.app.state.pipeline


async def _read_limited(file: UploadFile, limit: int) -> bytes:
    """Read the upload in pieces and stop as soon as it is bigger than the limit."""
    data = bytearray()
    while True:
        chunk = await file.read(CHUNK)
        if not chunk:
            break
        data += chunk
        if len(data) > limit:
            raise FileTooLargeError(f"The file is larger than the {limit // (1024 * 1024)} MB limit.")
    return bytes(data)


@router.post(
    "/upload", response_model=UploadResponse,
    responses={400: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def upload(request: Request, file: UploadFile = File(...)) -> UploadResponse:
    """Upload one PDF. It is parsed, indexed and stored. The PDF's content is never executed."""
    pipeline = _pipeline(request)
    limit = pipeline.settings.max_upload_bytes
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit + 1024 * 1024:  # +1 MB for form overhead
        raise FileTooLargeError(f"The file is larger than the {pipeline.settings.max_upload_mb} MB limit.")

    name = safe_filename(file.filename or "")
    if not name.lower().endswith(".pdf"):
        raise InvalidPdfError("Only PDF files are accepted (the file name must end with .pdf).")
    data = await _read_limited(file, limit)
    if not data:
        raise InvalidPdfError("The uploaded file is empty.")
    if not data.startswith(PDF_MAGIC):
        raise InvalidPdfError("This file is not a PDF (it does not start with the PDF signature).")

    # Parsing is CPU work; run it in a worker thread so the server stays responsive.
    result = await run_in_threadpool(pipeline.ingest, data, name)
    return UploadResponse(**asdict(result))


@router.post("/ask", response_model=AskResponse, responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}})
async def ask(body: AskRequest, request: Request) -> AskResponse:
    """Answer a question from the uploaded documents (optionally from one document only)."""
    result = await run_in_threadpool(_pipeline(request).ask, body.question, body.document_id)
    return AskResponse(**asdict(result))


@router.get("/documents", response_model=DocumentsResponse)
def documents(request: Request) -> DocumentsResponse:
    docs = _pipeline(request).storage.list_documents()
    return DocumentsResponse(
        documents=[
            DocumentInfo(document_id=d.document_id, document_name=d.document_name, pages=d.pages, uploaded_at=d.uploaded_at)
            for d in docs
        ]
    )


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Which providers are active. Makes no network calls, so it is always fast."""
    pipeline = _pipeline(request)
    return HealthResponse(
        providers=Providers(
            llm=pipeline.llm.provider.name,  # type: ignore[arg-type]
            embeddings=pipeline.embedder.name,  # type: ignore[arg-type]
            vision=pipeline.llm.has_vision,
            ocr="available" if pipeline.ocr_available else "unavailable",
        )
    )


@router.get("/files/images/{image_id}", responses={404: {"model": ErrorResponse}})
def get_image(image_id: str, request: Request) -> FileResponse:
    """Return a stored image. The id is checked so it cannot point outside the images folder."""
    path = _pipeline(request).storage.image_file(image_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Image not found.")
    media = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return FileResponse(path, media_type=media)
