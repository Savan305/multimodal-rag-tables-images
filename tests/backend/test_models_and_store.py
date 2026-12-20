"""Embeddings, vector store, LLM service (mocked providers), storage and settings."""

from __future__ import annotations

import math

import pytest
import requests

from backend.config import Settings, load_settings
from backend.database.vector_store import VectorStore
from backend.errors import ProviderError
from backend.models import ContextItem
from backend.rag import embeddings as emb
from backend.services import llm_service as llm
from backend.services import http_client
from backend.storage import DocumentRecord, ItemRecord, Storage, safe_filename
from tests.backend.conftest import make_settings, png


# ------------------------------------------------------------ fake HTTP layer
class FakeResponse:
    def __init__(self, status=200, body=None, text=""):
        self.status_code, self._body, self.text = status, body, text

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


@pytest.fixture
def http(monkeypatch):
    """Records calls to requests.post and returns what the test queues up."""

    class Http:
        calls: list = []
        queue: list = []

    def fake_post(url, json=None, headers=None, timeout=None):
        Http.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        item = Http.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    Http.calls, Http.queue = [], []
    monkeypatch.setattr(http_client.requests, "post", fake_post)
    return Http


# ------------------------------------------------------------ offline embeddings
def test_offline_embeddings_are_deterministic_and_normalised():
    e = emb.OfflineEmbedder()
    a, b = e.embed_query("Net profit in 2023"), e.embed_query("Net profit in 2023")
    assert a == b and len(a) == 4096
    assert math.isclose(math.sqrt(sum(v * v for v in a)), 1.0, rel_tol=1e-6)
    assert all(v == 0 for v in e.embed_query("the of and"))  # only stop words: zero vector, no crash


def test_offline_similarity_prefers_matching_text():
    e = emb.OfflineEmbedder()
    q = e.embed_query("What was the net profit in 2023?")
    good, bad = e.embed_documents(["Net profit 2022: 10,050 2023: 13,420", "Offices are located in Pune and Chennai"])

    def cos(x, y):
        return sum(i * j for i, j in zip(x, y))

    assert cos(q, good) > cos(q, bad) + 0.1


def test_tokenizer_rules():
    assert emb.tokenize("1,450.5 units") == ["1450.5", "unit"]
    assert emb.content_terms("What was the CEO's salary?") == ["ceo", "salary"]
    assert "13420" in emb.tokenize("Net profit 13,420")


def test_factory_and_collection_keys(tmp_path):
    assert emb.build_embedding_provider(make_settings(tmp_path)).name == "offline"
    o = emb.build_embedding_provider(make_settings(tmp_path, embedding_provider="ollama"))
    g = emb.build_embedding_provider(make_settings(tmp_path, embedding_provider="gemini", gemini_api_key="k"))
    assert (o.name, g.name) == ("ollama", "gemini")
    assert len({o.collection_key, g.collection_key, emb.OfflineEmbedder().collection_key}) == 3


# ------------------------------------------------------------ Ollama / Gemini embeddings (mocked)
def test_ollama_embedder_request_and_errors(http):
    e = emb.OllamaEmbedder("nomic-embed-text", "http://localhost:11434/", timeout=7)
    http.queue = [FakeResponse(200, {"embeddings": [[1.0, 0.0], [0.0, 1.0]]})]
    assert e.embed_documents(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]
    assert http.calls[0]["url"] == "http://localhost:11434/api/embed" and http.calls[0]["timeout"] == 7

    http.queue = [requests.exceptions.ConnectionError("refused")]
    with pytest.raises(ProviderError, match="Is Ollama running"):
        e.embed_query("q")
    http.queue = [requests.exceptions.ReadTimeout("slow")]
    with pytest.raises(ProviderError, match="did not answer within 7 seconds"):
        e.embed_query("q")
    http.queue = [FakeResponse(404, {"error": "model 'nomic-embed-text' not found"})]
    with pytest.raises(ProviderError, match="not found"):
        e.embed_query("q")
    http.queue = [FakeResponse(200, {"embeddings": [[1.0]]})]
    with pytest.raises(ProviderError, match="unexpected format"):
        e.embed_documents(["a", "b"])


def test_gemini_embedder_key_batches_and_quota(http):
    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        emb.GeminiEmbedder("gemini-embedding-001", "", 10).embed_query("q")
    assert http.calls == []  # a missing key never reaches the network

    e = emb.GeminiEmbedder("gemini-embedding-001", "SECRET-KEY", 10)
    http.queue = [FakeResponse(200, {"embeddings": [{"values": [0.1, 0.2]}] * 50}),
                  FakeResponse(200, {"embeddings": [{"values": [0.1, 0.2]}] * 20})]
    assert len(e.embed_documents(["t"] * 70)) == 70
    assert len(http.calls) == 2  # 70 texts -> batches of 50 + 20
    first = http.calls[0]
    assert first["headers"] == {"x-goog-api-key": "SECRET-KEY"} and "SECRET-KEY" not in first["url"]
    assert first["json"]["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"

    http.queue = [FakeResponse(429, {"error": {"message": "Resource exhausted"}})]
    with pytest.raises(ProviderError) as info:
        e.embed_query("q")
    assert "quota" in info.value.message and "SECRET-KEY" not in info.value.message
    http.queue = [FakeResponse(400, {"error": {"message": "API key not valid"}})]
    with pytest.raises(ProviderError, match="rejected the API key"):
        e.embed_query("q")


# ------------------------------------------------------------ vector store
def test_vector_store_add_query_filter_persist_delete(tmp_path):
    store = VectorStore(tmp_path / "c")
    store.add("k", ["a:1:0", "b:1:0"], [[1.0, 0.0], [0.0, 1.0]], ["alpha", "beta"],
              [{"document_id": "a"}, {"document_id": "b"}])
    hits = store.query("k", [1.0, 0.1], 5)
    assert [h.text for h in hits] == ["alpha", "beta"] and hits[0].score > 0.9 > hits[1].score
    assert [h.text for h in store.query("k", [1.0, 0.1], 5, document_id="b")] == ["beta"]
    assert store.query("other", [1.0, 0.0], 3) == []  # empty collection

    reopened = VectorStore(tmp_path / "c")  # a "restart"
    assert reopened.count("k") == 2
    reopened.delete_document("a")
    assert reopened.count("k") == 1


# ------------------------------------------------------------ LLM providers (mocked)
def test_offline_llm_never_generates():
    with pytest.raises(ProviderError, match="turned off"):
        llm.OfflineLLM().generate("s", "p")
    assert not llm.LLMService(llm.OfflineLLM()).generation_enabled


def test_ollama_uses_vision_model_only_with_images(http):
    p = llm.OllamaLLM("llama3.2", "llava", "http://localhost:11434", 30)
    http.queue = [FakeResponse(200, {"message": {"content": " 42 "}}), FakeResponse(200, {"message": {"content": "chart"}})]
    assert p.generate("sys", "prompt") == "42"
    assert http.calls[0]["json"]["model"] == "llama3.2" and "images" not in http.calls[0]["json"]["messages"][1]
    p.generate("sys", "prompt", [png()])
    assert http.calls[1]["json"]["model"] == "llava" and len(http.calls[1]["json"]["messages"][1]["images"]) == 1
    assert llm.OllamaLLM("m", "", "http://x", 5).supports_vision is False


def test_ollama_errors_and_timeouts_are_readable(http):
    p = llm.OllamaLLM("llama3.2", "", "http://localhost:11434", 5)
    http.queue = [requests.exceptions.ConnectionError("x")]
    with pytest.raises(ProviderError, match="ollama serve"):
        p.generate("s", "p")
    http.queue = [requests.exceptions.ReadTimeout("x")]
    with pytest.raises(ProviderError, match="within 5 seconds"):
        p.generate("s", "p")
    http.queue = [FakeResponse(200, {"message": {"content": "  "}})]
    with pytest.raises(ProviderError, match="empty answer"):
        p.generate("s", "p")
    http.queue = [FakeResponse(500, None, "boom")]
    with pytest.raises(ProviderError, match="HTTP 500"):
        p.generate("s", "p")
    http.queue = [FakeResponse(200, None)]
    with pytest.raises(ProviderError, match="not valid JSON"):
        p.generate("s", "p")


def test_gemini_llm(http):
    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        llm.GeminiLLM("gemini-2.5-flash", "", 5).generate("s", "p")
    p = llm.GeminiLLM("gemini-2.5-flash", "KEY", 5)
    http.queue = [FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "13,420 "}, {"text": "[1]"}]}}]})]
    assert p.generate("sys", "prompt", [png()]) == "13,420 [1]"
    body = http.calls[0]["json"]
    assert body["system_instruction"]["parts"][0]["text"] == "sys"
    assert body["contents"][0]["parts"][1]["inline_data"]["mime_type"] == "image/png"
    http.queue = [FakeResponse(200, {"candidates": []})]
    with pytest.raises(ProviderError, match="no answer"):
        p.generate("s", "p")
    http.queue = [FakeResponse(429, {"error": {"message": "quota"}})]
    with pytest.raises(ProviderError, match="quota"):
        p.generate("s", "p")


class ScriptedProvider(llm.LLMProvider):
    name = "ollama"
    supports_vision = True

    def __init__(self, replies):
        super().__init__()
        self.replies, self.prompts, self.images = list(replies), [], []

    def generate(self, system, prompt, images=None):
        self.prompts.append((system, prompt))
        self.images.append(images)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _ctx(i, kind="table", text="| A | B |\n| --- | --- |\n| x | 1,234 |", image=None):
    return ContextItem(i, "d", "report.pdf", 2, f"p2-t{i}", kind, text, 0.9, "Title", "img", image)


def test_prompt_demands_context_only_exact_numbers_and_not_found():
    s = llm.SYSTEM_PROMPT.lower()
    assert "only from the provided context" in s and "exactly as they appear" in s
    assert "couldn't find this in your documents" in s


def test_answer_parses_citations_and_passes_original_table():
    provider = ScriptedProvider(["The value is 1,234 [2]."])
    text, cited = llm.LLMService(provider).answer("What?", [_ctx(1), _ctx(2)])
    assert text == "The value is 1,234." and cited == [2]
    assert "| x | 1,234 |" in provider.prompts[0][1]  # the ORIGINAL markdown, not a summary


def test_answer_not_found_and_image_passing():
    provider = ScriptedProvider(["I couldn't find this in your documents.", "Score 4.6 [1]"])
    svc = llm.LLMService(provider)
    assert svc.answer("q", [_ctx(1)]) == (llm.NOT_FOUND_TEXT, [])
    svc.answer("q", [_ctx(1, "chart", "bars", image=png())])
    assert provider.images[1] and len(provider.images[1]) == 1


def test_describe_and_summarize_use_provider():
    provider = ScriptedProvider(["CHART: bars 4.6", "Shows sales."])
    svc = llm.LLMService(provider)
    assert svc.describe_image(png(), "Figure 1") == ("chart", "bars 4.6")
    assert svc.summarize_table("| a |", "T") == "Shows sales."


def test_extractive_answer_picks_matching_row_and_names_source():
    md = "| Item | 2022 | 2023 |\n| --- | --- | --- |\n| Revenue | 1 | 2 |\n| Net profit | 10,050 | 13,420 |"
    ctx = ContextItem(1, "d", "r.pdf", 2, "p2-t1", "table", md, 0.5, "Table 1")
    answer = llm.build_extractive_answer("What was the net profit in 2023?", [ctx])
    assert "r.pdf" in answer and "page 2" in answer and "p2-t1" in answer
    assert "13,420" in answer and "| Revenue |" not in answer and "LLM generation is turned off" in answer


# ------------------------------------------------------------ storage and settings
def test_safe_filename():
    assert safe_filename("../../etc/evil.pdf") == "evil.pdf"
    assert safe_filename("C:\\Users\\me\\My Report (final).pdf") == "My Report (final).pdf"
    assert safe_filename("a<b>:c|d.pdf") == "a_b__c_d.pdf"
    assert safe_filename("") == "document.pdf" and len(safe_filename("x" * 500 + ".pdf")) <= 150


def test_storage_persists_and_cleans_up(tmp_path):
    s = make_settings(tmp_path)
    store = Storage(s)
    store.add_document(DocumentRecord("d1", "a.pdf", 3, "2026-01-01T00:00:00Z", "h", "k", {"text": 1}, ["w"]))
    path = store.save_image("d1_p1-i1", png())
    md, csv = store.save_table_files("d1", "p1-t1", "| a |", "a\n")
    store.add_items([ItemRecord("d1", "p1-i1", 0, 1, 1, "image", "desc", "emb", image_id="d1_p1-i1", image_path=path, md_path=md)])
    again = Storage(s)  # new object = restart
    assert again.get_document("d1").warnings == ["w"] and again.find_by_hash("h").document_id == "d1"
    assert again.get_item("d1", "p1-i1").content == "desc"
    assert again.image_file("d1_p1-i1") is not None
    for bad in ("../metadata", "..%2Fx", "a/b", "", "x" * 200, "a.b"):
        assert again.image_file(bad) is None
    again.delete_document("d1")
    assert again.list_documents() == [] and again.image_file("d1_p1-i1") is None and not (again.table_dir / "d1").exists()


def test_settings_defaults_and_validation(monkeypatch, tmp_path):
    s = Settings(_env_file=None, llm_provider=" Ollama ", embedding_provider="")
    assert (s.llm_provider, s.embedding_provider) == ("ollama", "offline")
    assert s.resolved_llm_model == "llama3.2" and s.resolved_embedding_model == "hashing-v1"
    assert Settings(_env_file=None, max_upload_mb=7).max_upload_bytes == 7 * 1024 * 1024
    assert "http://localhost:8501" in Settings(_env_file=None).cors_origins
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_PROVIDER", "chatgpt")
    with pytest.raises(SystemExit, match="LLM_PROVIDER"):
        load_settings()
