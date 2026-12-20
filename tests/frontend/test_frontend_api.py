import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import requests

from frontend.services.api_client import APIClient, APIError


class Handler(BaseHTTPRequestHandler):
    calls = []
    def log_message(self, *_):
        pass
    def do_GET(self):
        type(self).calls.append(("GET", self.path, None))
        if self.path == "/health":
            body = {"status": "healthy", "llm": "offline", "active_providers": []}
        elif self.path == "/documents":
            body = {"documents": []}
        elif self.path == "/files/images/test-image":
            data = b"image-bytes"
            self.send_response(200); self.send_header("Content-Type", "image/png"); self.end_headers(); self.wfile.write(data); return
        else:
            self.send_response(404); self.end_headers(); return
        data = json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(data)
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(length)
        type(self).calls.append(("POST", self.path, self.headers.get("Content-Type")))
        if self.path == "/upload":
            payload = {"document_id": "doc-1", "file_name": "a.pdf"}
        elif self.path == "/ask":
            payload = {"answer": "Found", "found": True, "sources": [{"document_name": "a.pdf", "page_number": 1, "content_type": "text", "item_id": "t1", "snippet": "Evidence"}]}
            assert b'"question": "What?"' in data
            assert b'"document_id": "doc-1"' in data
        else:
            self.send_response(404); self.end_headers(); return
        encoded = json.dumps(payload).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(encoded)


@pytest.fixture
def server():
    Handler.calls = []
    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True); thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown(); thread.join()


def test_api_client_endpoints_and_contract(server):
    client = APIClient(server)
    assert client.health()["llm"] == "offline"
    assert client.list_documents() == {"documents": []}
    upload = client.upload_document("a.pdf", b"%PDF-demo")
    assert upload["document_id"] == "doc-1"
    answer = client.ask("What?", "doc-1")
    assert set(("answer", "found", "sources")).issubset(answer)
    source = answer["sources"][0]
    assert set(("document_name", "page_number", "content_type", "item_id", "snippet")).issubset(source)
    assert client.get_image_bytes("test-image") == b"image-bytes"
    assert [call[:2] for call in Handler.calls] == [
        ("GET", "/health"), ("GET", "/documents"), ("POST", "/upload"), ("POST", "/ask"),
        ("GET", "/files/images/test-image")]
    assert "multipart/form-data" in Handler.calls[2][2]


def test_http_error_handling(server):
    client = APIClient(server)
    with pytest.raises(APIError, match="HTTP 404"):
        client.get_image_bytes("missing")


def test_invalid_json(monkeypatch):
    class FakeResponse:
        def json(self): raise ValueError("bad json")
    with pytest.raises(APIError, match="invalid JSON"):
        APIClient._json(FakeResponse())


def test_connection_error(monkeypatch):
    client = APIClient("http://127.0.0.1:1")

    def connection_failure(*args, **kwargs):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(client.session, "request", connection_failure)

    with pytest.raises(APIError, match="Cannot connect"):
        client.health()


def test_timeout_is_reported_as_api_error(monkeypatch):
    client = APIClient("http://example.invalid")
    def timeout(*args, **kwargs):
        raise requests.Timeout("slow")
    monkeypatch.setattr(client.session, "request", timeout)
    with pytest.raises(APIError, match="timed out"):
        client.health()


def test_ask_rejects_incomplete_contract(server):
    class BadHandler(Handler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            payload = json.dumps({"answer": "missing fields"}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(payload)
    httpd = HTTPServer(("127.0.0.1", 0), BadHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True); thread.start()
    try:
        with pytest.raises(APIError, match="missing required fields"):
            APIClient(f"http://127.0.0.1:{httpd.server_port}").ask("question")
    finally:
        httpd.shutdown(); thread.join()


def test_api_client_rejects_blank_question_without_http_call(monkeypatch):
    client = APIClient("http://example.invalid")
    def unexpected(*args, **kwargs):
        raise AssertionError("HTTP must not be called for a blank question")
    monkeypatch.setattr(client.session, "request", unexpected)
    with pytest.raises(APIError, match="Enter a question"):
        client.ask("  ")
