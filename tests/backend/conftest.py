"""Shared test fixtures. Every test uses temporary folders and offline providers,
so tests never touch your real data/ folder, never need Tesseract, Ollama or a key."""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

# backend.main builds an app when it is imported: point it at a throw-away folder first.
_IMPORT_DIR = tempfile.mkdtemp(prefix="mmrag_import_")
os.environ.update(
    DATA_DIR=_IMPORT_DIR, CHROMA_PERSIST_DIR=str(Path(_IMPORT_DIR) / "chroma"),
    LLM_PROVIDER="offline", EMBEDDING_PROVIDER="offline",
)

import pymupdf  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from backend.config import Settings  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.processing import image_processor as imgproc  # noqa: E402
from backend.rag.pipeline import RagPipeline  # noqa: E402

SAMPLE_PDF = Path(__file__).resolve().parents[2] / "sample_documents" / "acme_annual_report_sample.pdf"
FAKE_CHART_OCR = "Customer satisfaction score 4.6 4.3 4.0 4.1 3.8 2019 2020 2021 2022 2023"
FAKE_PAGE_OCR = "SAFETY REPORT 2023 During 2023 the company recorded 3 lost-time incidents, down from 5 in 2022."


def make_settings(tmp_path: Path, **extra) -> Settings:
    values = dict(
        data_dir=str(tmp_path / "data"), chroma_persist_dir=str(tmp_path / "chroma"),
        llm_provider="offline", embedding_provider="offline", max_upload_mb=50,
        gemini_api_key="", ollama_vision_model="", min_retrieval_score=None,
    )
    values.update(extra)
    return Settings(_env_file=None, **values)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def fake_ocr(monkeypatch):
    """Pretend Tesseract is installed, so results do not depend on the machine."""

    def _ocr(png, cmd, *, sparse=False, timeout=90):
        if not cmd:
            raise imgproc.OcrUnavailable("no tesseract")
        return FAKE_CHART_OCR if sparse else FAKE_PAGE_OCR

    monkeypatch.setattr(imgproc, "ocr_png", _ocr)
    monkeypatch.setattr(imgproc, "find_tesseract", lambda configured="": "fake-tesseract")


@pytest.fixture
def pipeline(settings, fake_ocr) -> RagPipeline:
    return RagPipeline.from_settings(settings)


@pytest.fixture
def client(settings, fake_ocr) -> TestClient:
    return TestClient(create_app(settings))


@pytest.fixture(scope="session")
def sample_bytes() -> bytes:
    return SAMPLE_PDF.read_bytes()


@pytest.fixture
def sample_doc(pipeline, sample_bytes):
    """The sample PDF, already ingested. Returns (pipeline, UploadResult)."""
    return pipeline, pipeline.ingest(sample_bytes, "report.pdf")


# ---------------------------------------------------------------- PDF builders
def pdf_bytes(draw) -> bytes:
    doc = pymupdf.open()
    draw(doc)
    return doc.tobytes()


def text_pdf(text: str = "Hello world. The cat sat on the mat and looked at the dog.") -> bytes:
    return pdf_bytes(lambda d: d.new_page().insert_textbox(pymupdf.Rect(50, 50, 500, 300), text, fontsize=11))


def draw_grid(page, rows, top=100, widths=None, row_h=24):
    widths = widths or [100] * len(rows[0])
    y = top
    for row in rows:
        x = 50
        for w, cell in zip(widths, row):
            page.draw_rect(pymupdf.Rect(x, y, x + w, y + row_h), color=(0, 0, 0), width=0.8)
            page.insert_text((x + 4, y + 16), cell, fontsize=10)
            x += w
        y += row_h


def table_pdf(rows) -> bytes:
    return pdf_bytes(lambda d: draw_grid(d.new_page(), rows))


def png(width=400, height=300, text="chart") -> bytes:
    img = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(img).text((20, 20), text, fill="black")
    out = io.BytesIO()
    img.save(out, "PNG")
    return out.getvalue()


def image_pdf(pages: int = 2, same_image: bool = True) -> bytes:
    data = png(400, 300)

    def draw(doc):
        for n in range(pages):
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(50, 50, 500, 100), "Some text about the figure below.", fontsize=11)
            page.insert_image(pymupdf.Rect(50, 120, 450, 420), stream=data if same_image else png(400, 300, f"different picture {n}" * 5))

    return pdf_bytes(draw)


def encrypted_pdf() -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 50), "secret text")
    return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="userpw", owner_pw="ownerpw")


def blank_pdf() -> bytes:
    return pdf_bytes(lambda d: d.new_page())
