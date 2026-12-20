"""FastAPI application. Start with:  uvicorn backend.main:app --reload"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.api.routes import router
from backend.config import Settings, load_settings
from backend.errors import BackendError
from backend.rag.pipeline import RagPipeline

log = logging.getLogger("backend")


def _error(status: int, message: str) -> JSONResponse:
    """Every error uses FastAPI's shape: {"detail": "message"}."""
    return JSONResponse(status_code=status, content={"detail": message})


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Build the app. Tests pass their own Settings (temporary folders, offline providers)."""
    settings = settings or load_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    pipeline = RagPipeline.from_settings(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        """Log what is configured when the server starts (never crashes on setup problems)."""
        log.info(
            "Backend ready: llm=%s embeddings=%s vision=%s ocr=%s data=%s",
            pipeline.llm.provider.name, pipeline.embedder.name, pipeline.llm.has_vision,
            "available" if pipeline.ocr_available else "unavailable", settings.data_path,
        )
        for problem in pipeline.config_problems():
            log.warning("SETUP PROBLEM: %s", problem)
        if not pipeline.ocr_available:
            log.warning("Tesseract OCR not found: scanned pages will be skipped (everything else works).")
        yield

    app = FastAPI(title="Multimodal RAG for Tables and Images", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.pipeline = pipeline

    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"]
    )
    app.include_router(router)

    @app.exception_handler(BackendError)
    async def backend_error(_: Request, exc: BackendError) -> JSONResponse:
        if exc.status_code >= 500:
            log.error("Request failed: %s", exc.message)
        return _error(exc.status_code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        parts = []
        for err in exc.errors():
            where = ".".join(str(p) for p in err["loc"] if p != "body")
            parts.append(f"{where}: {err['msg']}" if where else err["msg"])
        return _error(422, "Invalid request. " + "; ".join(parts))

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, str(exc.detail))

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        log.exception("Unexpected error")
        return _error(500, "Internal server error. Check the backend log for details.")

    return app


app = create_app()
