"""Every endpoint with FastAPI's TestClient: success and every error code."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.errors import ProviderError
from backend.main import create_app
from tests.backend.conftest import blank_pdf, encrypted_pdf, make_settings, text_pdf


def upload(client, data: bytes, name: str = "report.pdf", field: str = "file", ctype: str = "application/pdf"):
    return client.post("/upload", files={field: (name, data, ctype)})


@pytest.fixture
def loaded(client, sample_bytes):
    """A client that already has the sample PDF uploaded."""
    resp = upload(client, sample_bytes)
    assert resp.status_code == 200, resp.text
    return client, resp.json()


# ------------------------------------------------------------------ health and documents
def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "providers": {"llm": "offline", "embeddings": "offline", "vision": False, "ocr": "available"}}


def test_health_reports_unavailable_ocr(settings, monkeypatch):
    from backend.processing import image_processor as imgproc

    monkeypatch.setattr(imgproc, "find_tesseract", lambda configured="": None)
    assert TestClient(create_app(settings)).get("/health").json()["providers"]["ocr"] == "unavailable"


def test_documents_empty_then_listed(client, sample_bytes):
    assert client.get("/documents").json() == {"documents": []}
    doc_id = upload(client, sample_bytes, "my report.pdf").json()["document_id"]
    docs = client.get("/documents").json()["documents"]
    assert len(docs) == 1 and docs[0]["document_id"] == doc_id
    assert docs[0]["document_name"] == "my report.pdf" and docs[0]["pages"] == 5
    assert docs[0]["uploaded_at"].endswith("Z")


# ------------------------------------------------------------------ upload
def test_upload_success_shape(client, sample_bytes):
    resp = upload(client, sample_bytes)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success" and body["pages"] == 5 and body["warnings"] == []
    assert body["counts"] == {"text": 5, "tables": 3, "images": 1} and "5 page" in body["message"]


def test_upload_warns_when_ocr_missing(settings, sample_bytes, monkeypatch):
    from backend.processing import image_processor as imgproc

    monkeypatch.setattr(imgproc, "find_tesseract", lambda configured="": None)
    body = upload(TestClient(create_app(settings)), sample_bytes).json()
    assert body["counts"]["text"] == 4 and any("Page 5" in w for w in body["warnings"])


def test_upload_filename_is_made_safe(client, sample_bytes):
    assert upload(client, sample_bytes, "../../evil<>.pdf").json()["document_name"] == "evil__.pdf"


@pytest.mark.parametrize("name,data,expected", [
    ("notes.txt", b"hello", "Only PDF"),  # wrong extension
    ("fake.pdf", b"hello, I am not a pdf", "not a PDF"),  # wrong magic bytes
    ("empty.pdf", b"", "empty"),
    ("broken.pdf", b"%PDF-1.4\nthis is garbage after a real header", "could not be opened"),
    ("scan.png.pdf", b"\x89PNG\r\n\x1a\n" + b"0" * 50, "not a PDF"),
])
def test_upload_400_cases(client, name, data, expected):
    resp = upload(client, data, name)
    assert resp.status_code == 400 and expected in resp.json()["detail"]


def test_upload_400_encrypted_and_blank(client):
    enc = upload(client, encrypted_pdf())
    assert enc.status_code == 400 and "password" in enc.json()["detail"]
    blank = upload(client, blank_pdf())
    assert blank.status_code == 400 and "No readable content" in blank.json()["detail"]


def test_upload_413_too_large(tmp_path, fake_ocr):
    small = TestClient(create_app(make_settings(tmp_path, max_upload_mb=1)))
    resp = upload(small, b"%PDF-1.4\n" + b"0" * (2 * 1024 * 1024))
    assert resp.status_code == 413 and "1 MB" in resp.json()["detail"]
    assert upload(small, text_pdf()).status_code == 200  # a normal file still works


def test_upload_422_missing_field(client):
    resp = upload(client, b"%PDF-1.4", field="document")
    assert resp.status_code == 422 and isinstance(resp.json()["detail"], str)


# ------------------------------------------------------------------ ask
def test_ask_table_answer(loaded):
    client, doc = loaded
    body = client.post("/ask", json={"question": "What was the net profit in 2023?"}).json()
    assert body["found"] is True and "13,420" in body["answer"]
    src = body["sources"][0]
    assert src["document_name"] == "report.pdf" and src["page_number"] == 2
    assert src["content_type"] == "table" and src["item_id"] == "p2-t1" and src["image_url"] is None
    assert "| Net profit | 10,050 | 13,420 | 33.5% |" in src["table_markdown"]


def test_ask_chart_source_has_relative_image_url_that_serves_the_image(loaded):
    client, doc = loaded
    body = client.post("/ask", json={"question": "What was the customer satisfaction score in 2021?"}).json()
    figure = next(s for s in body["sources"] if s["content_type"] == "chart")
    assert figure["image_url"] == f"/files/images/{doc['document_id']}_p4-i1" and figure["table_markdown"] is None
    image = client.get(figure["image_url"])
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    assert image.content.startswith(b"\x89PNG")


def test_ask_not_found(loaded):
    client, _ = loaded
    body = client.post("/ask", json={"question": "How many moons does Jupiter have?", "document_id": None}).json()
    assert body == {"answer": "I couldn't find this in your documents.", "found": False, "sources": []}


def test_ask_with_document_id_and_404(loaded):
    client, doc = loaded
    ok = client.post("/ask", json={"question": "What was the net profit in 2023?", "document_id": doc["document_id"]})
    assert ok.status_code == 200 and ok.json()["found"]
    missing = client.post("/ask", json={"question": "anything", "document_id": "nope"})
    assert missing.status_code == 404 and isinstance(missing.json()["detail"], str)


@pytest.mark.parametrize("payload", [
    {}, {"question": ""}, {"question": "   "}, {"question": "x" * 2001}, {"question": 5}, {"document_id": "a"},
])
def test_ask_422(client, payload):
    resp = client.post("/ask", json=payload)
    assert resp.status_code == 422 and isinstance(resp.json()["detail"], str)


def test_ask_accepts_limits(loaded):
    client, _ = loaded
    assert client.post("/ask", json={"question": "x"}).status_code == 200
    assert client.post("/ask", json={"question": "n" * 2000}).status_code == 200


def test_ask_500_for_provider_and_unexpected_errors(settings, fake_ocr, monkeypatch):
    app = create_app(settings)
    client = TestClient(app, raise_server_exceptions=False)

    def provider_down(*a, **k):
        raise ProviderError("Could not connect to Ollama. Is Ollama running?")

    monkeypatch.setattr(app.state.pipeline, "ask", provider_down)
    resp = client.post("/ask", json={"question": "q"})
    assert resp.status_code == 500 and resp.json() == {"detail": "Could not connect to Ollama. Is Ollama running?"}

    def crash(*a, **k):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(app.state.pipeline, "ask", crash)
    resp = client.post("/ask", json={"question": "q"})
    assert resp.status_code == 500 and "secret" not in resp.json()["detail"]


# ------------------------------------------------------------------ images, routing, CORS
def test_image_404_and_path_traversal(loaded):
    client, _ = loaded
    for bad in ("does-not-exist", "..%2Fmetadata.db", "%2e%2e%2f%2e%2e%2fetc%2fpasswd", "a.png", "..", "x" * 300):
        resp = client.get(f"/files/images/{bad}")
        assert resp.status_code == 404, bad
        assert isinstance(resp.json()["detail"], str)


def test_unknown_route_and_wrong_method(client):
    assert client.get("/nothing").status_code == 404 and client.get("/nothing").json() == {"detail": "Not Found"}
    assert client.get("/upload").status_code == 405


def test_cors_allows_streamlit_origins_only(client):
    for origin in ("http://localhost:8501", "http://127.0.0.1:8501"):
        resp = client.options("/ask", headers={"Origin": origin, "Access-Control-Request-Method": "POST"})
        assert resp.headers.get("access-control-allow-origin") == origin
    other = client.options("/ask", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in other.headers
    assert client.get("/health", headers={"Origin": "http://localhost:8501"}).headers["access-control-allow-origin"] == "http://localhost:8501"
