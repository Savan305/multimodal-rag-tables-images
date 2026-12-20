"""Contract tests: every response is checked, key by key, against the shapes in docs/API_CONTRACT.md."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.backend.conftest import blank_pdf

ROOT = Path(__file__).resolve().parents[2]
ISO_UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def check(value, spec, path="$"):
    """Tiny schema checker. spec: type | list[spec] (list of) | dict (exact keys) | ('enum', ...) | ('or_none', spec)."""
    if isinstance(spec, tuple) and spec[0] == "enum":
        assert value in spec[1:], f"{path}: {value!r} not in {spec[1:]}"
    elif isinstance(spec, tuple) and spec[0] == "or_none":
        if value is not None:
            check(value, spec[1], path)
    elif isinstance(spec, dict):
        assert isinstance(value, dict), f"{path}: expected object"
        assert set(value) == set(spec), f"{path}: keys {sorted(value)} != {sorted(spec)}"
        for key, sub in spec.items():
            check(value[key], sub, f"{path}.{key}")
    elif isinstance(spec, list):
        assert isinstance(value, list), f"{path}: expected list"
        for i, item in enumerate(value):
            check(item, spec[0], f"{path}[{i}]")
    elif spec is bool:
        assert isinstance(value, bool), f"{path}: expected bool"
    elif spec is int:
        assert isinstance(value, int) and not isinstance(value, bool), f"{path}: expected int"
    else:
        assert isinstance(value, spec), f"{path}: expected {spec}, got {type(value)}"


SOURCE = {
    "document_name": str, "page_number": int, "content_type": ("enum", "text", "table", "image", "chart"),
    "item_id": str, "snippet": str, "table_markdown": ("or_none", str), "image_url": ("or_none", str),
}
UPLOAD = {"status": ("enum", "success"), "document_id": str, "document_name": str, "pages": int, "message": str,
          "warnings": [str], "counts": {"text": int, "tables": int, "images": int}}
ASK = {"answer": str, "found": bool, "sources": [SOURCE]}
DOCS = {"documents": [{"document_id": str, "document_name": str, "pages": int, "uploaded_at": str}]}
HEALTH = {"status": ("enum", "ok"), "providers": {
    "llm": ("enum", "offline", "ollama", "gemini"), "embeddings": ("enum", "offline", "ollama", "gemini"),
    "vision": bool, "ocr": ("enum", "available", "unavailable")}}
ERROR = {"detail": str}


def test_checker_itself_catches_mistakes():
    with pytest.raises(AssertionError):
        check({"answer": "x", "found": "yes", "sources": []}, ASK)
    with pytest.raises(AssertionError):
        check({"answer": "x", "found": True}, ASK)


def test_all_success_shapes(client, sample_bytes):
    up = client.post("/upload", files={"file": ("r.pdf", sample_bytes, "application/pdf")})
    assert up.status_code == 200
    check(up.json(), UPLOAD)
    for question in ("What was the net profit in 2023?", "What was the customer satisfaction score in 2021?",
                     "In what year was the company founded?", "How many moons does Jupiter have?"):
        resp = client.post("/ask", json={"question": question})
        assert resp.status_code == 200
        check(resp.json(), ASK)
    resp = client.get("/documents")
    check(resp.json(), DOCS)
    assert all(ISO_UTC.match(d["uploaded_at"]) for d in resp.json()["documents"])
    check(client.get("/health").json(), HEALTH)


def test_table_sources_fill_table_markdown_and_image_sources_fill_image_url(client, sample_bytes):
    client.post("/upload", files={"file": ("r.pdf", sample_bytes, "application/pdf")})
    for question in ("What was the net profit in 2023?", "What was the customer satisfaction score in 2021?"):
        for src in client.post("/ask", json={"question": question}).json()["sources"]:
            if src["content_type"] == "table":
                assert src["table_markdown"] and src["image_url"] is None
            if src["content_type"] in ("image", "chart"):
                assert src["image_url"].startswith("/files/images/") and src["table_markdown"] is None
            if src["content_type"] == "text":
                assert src["table_markdown"] is None and src["image_url"] is None


def test_every_error_code_uses_detail_string(client, sample_bytes, tmp_path):
    cases = {
        400: client.post("/upload", files={"file": ("a.txt", b"x", "text/plain")}),
        404: client.post("/ask", json={"question": "q", "document_id": "missing"}),
        422: client.post("/ask", json={"question": ""}),
    }
    for status, resp in cases.items():
        assert resp.status_code == status
        check(resp.json(), ERROR)
    assert client.get("/files/images/none").status_code == 404
    check(client.get("/files/images/none").json(), ERROR)
    assert client.post("/upload", files={"file": ("b.pdf", blank_pdf(), "application/pdf")}).status_code == 400


def test_413_and_500_use_detail_string(tmp_path, fake_ocr, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.main import create_app
    from tests.backend.conftest import make_settings

    app = create_app(make_settings(tmp_path, max_upload_mb=1))
    client = TestClient(app, raise_server_exceptions=False)
    big = client.post("/upload", files={"file": ("a.pdf", b"%PDF-" + b"0" * 2_000_000, "application/pdf")})
    assert big.status_code == 413
    check(big.json(), ERROR)
    monkeypatch.setattr(app.state.pipeline, "ask", lambda *a, **k: 1 / 0)
    err = client.post("/ask", json={"question": "q"})
    assert err.status_code == 500
    check(err.json(), ERROR)


def test_contract_document_and_readme_stay_identical():
    contract = (ROOT / "docs" / "API_CONTRACT.md").read_text(encoding="utf-8")
    body = contract.split("<!-- CONTRACT-START -->")[1].split("<!-- CONTRACT-END -->")[0].strip()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert body in readme, "README.md must contain the contract text from docs/API_CONTRACT.md verbatim"
    for endpoint in ("POST /upload", "POST /ask", "GET /documents", "GET /health", "GET /files/images/{image_id}"):
        assert endpoint in body
