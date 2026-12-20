"""Retrieval and the full pipeline (ingest + ask), including failure paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.errors import NotFoundError, ProviderError
from backend.processing import image_processor as imgproc
from backend.processing import table_extractor as te
from backend.rag.pipeline import RagPipeline
from backend.services.llm_service import NOT_FOUND_TEXT, LLMService
from tests.backend.conftest import make_settings, table_pdf, text_pdf
from tests.backend.test_models_and_store import ScriptedProvider


def test_ingest_counts_files_and_metadata(sample_doc):
    pipe, result = sample_doc
    assert result.pages == 5 and result.warnings == []
    assert result.counts == {"text": 5, "tables": 3, "images": 1}  # 4 text pages + OCR'd page 5
    items = {i.item_id: i for i in pipe.storage.list_items(result.document_id)}
    table = items["p2-t1"]
    assert Path(table.md_path).read_text().startswith("| Item | 2022 | 2023 | Change |")  # whole table, Markdown
    assert "Net profit,10050" not in Path(table.csv_path).read_text() and "13,420" in Path(table.csv_path).read_text()
    chart = items["p4-i1"]
    assert chart.content_type == "chart" and Path(chart.image_path).is_file() and chart.image_id.endswith("_p4-i1")
    assert "4.6" in chart.content  # OCR text became the offline description
    # vectors carry the link back to the originals
    hit = pipe.vectors.query(pipe.embedder.collection_key, pipe.embedder.embed_query("net profit"), 3)[0]
    for key in ("document_id", "document_name", "page_number", "content_type", "item_id", "original_path"):
        assert key in hit.metadata
    assert hit.metadata["document_name"] == "report.pdf"


def test_same_file_twice_reuses_document(sample_doc, sample_bytes):
    pipe, first = sample_doc
    again = pipe.ingest(sample_bytes, "other-name.pdf")
    assert again.document_id == first.document_id and "already uploaded" in again.message
    assert len(pipe.storage.list_documents()) == 1


def test_ask_table_question_returns_table_source(sample_doc):
    pipe, result = sample_doc
    res = pipe.ask("What was the net profit in 2023?")
    assert res.found and "13,420" in res.answer and "LLM generation is turned off" in res.answer
    top = res.sources[0]
    assert (top.document_name, top.page_number, top.content_type, top.item_id) == ("report.pdf", 2, "table", "p2-t1")
    assert top.table_markdown.startswith("| Item |") and "| Net profit | 10,050 | 13,420 | 33.5% |" in top.table_markdown
    assert top.image_url is None and top.snippet


def test_ask_chart_and_scanned_questions(sample_doc):
    pipe, result = sample_doc
    chart = pipe.ask("What was the customer satisfaction score in 2021?")
    figure = [s for s in chart.sources if s.content_type == "chart"][0]
    assert figure.page_number == 4 and figure.image_url == f"/files/images/{result.document_id}_p4-i1"
    assert figure.table_markdown is None
    scanned = pipe.ask("How many lost-time incidents were recorded in 2023?")
    assert scanned.found and scanned.sources[0].page_number == 5


@pytest.mark.parametrize("question", [
    "How many moons does Jupiter have?", "What was the CEO's salary in 2023?", "What was the net profit in 2019?",
])
def test_not_found_questions(sample_doc, question):
    res = sample_doc[0].ask(question)
    assert res.found is False and res.sources == [] and res.answer.startswith(NOT_FOUND_TEXT)


def test_no_documents_means_not_found(pipeline):
    assert pipeline.ask("anything").found is False


def test_per_document_filter_and_unknown_document(sample_doc):
    pipe, first = sample_doc
    other = pipe.ingest(table_pdf([["Part", "Cost"], ["Gear", "55"], ["Shaft", "70"]]), "parts.pdf")
    res = pipe.ask("What is the cost of a Gear?", other.document_id)
    assert res.found and {s.document_name for s in res.sources} == {"parts.pdf"}
    # same question limited to the other document finds nothing relevant
    assert pipe.ask("What is the cost of a Gear?", first.document_id).found is False
    with pytest.raises(NotFoundError):
        pipe.ask("q", "doesnotexist")


def test_restart_persistence(settings, fake_ocr, sample_bytes):
    first = RagPipeline.from_settings(settings)
    doc = first.ingest(sample_bytes, "report.pdf")
    second = RagPipeline.from_settings(settings)  # new objects on the same folders = restart
    assert [d.document_id for d in second.storage.list_documents()] == [doc.document_id]
    assert second.ask("What was the net profit in 2023?").sources[0].item_id == "p2-t1"


def test_large_table_is_split_between_rows_but_stored_whole(pipeline, monkeypatch):
    monkeypatch.setattr(te, "TABLE_CHUNK_CHARS", 100)
    rows = [["Name", "Qty"]] + [[f"Part{i}", f"{i * 100:,}"] for i in range(1, 9)]
    doc = pipeline.ingest(table_pdf(rows), "big.pdf")
    assert doc.counts["tables"] == 1  # one logical table
    parts = [i for i in pipeline.storage.list_items(doc.document_id) if i.content_type == "table"]
    assert len(parts) > 1 and all(p.content.startswith("| Name | Qty |") for p in parts)
    assert sum(p.content.count("| Part") for p in parts) == 8  # every row exactly once
    assert all(len(p.content.splitlines()) >= 3 for p in parts)
    whole = Path(parts[0].md_path).read_text()
    assert whole.count("| Part") == 8
    res = pipeline.ask("What is the quantity of Part3?")
    assert res.found and res.sources[0].table_markdown.startswith("| Name | Qty |") and "300" in res.answer


# ------------------------------------------------------------ LLM paths with a scripted provider
def _with_llm(settings, fake_ocr, replies):
    pipe = RagPipeline.from_settings(settings)
    provider = ScriptedProvider(replies)
    pipe.llm = LLMService(provider)
    return pipe, provider


def test_low_scores_never_call_the_llm(settings, fake_ocr, sample_bytes):
    pipe, provider = _with_llm(settings, fake_ocr, ["s1", "s2", "s3", "CHART: c"])  # replies for ingest only
    pipe.ingest(sample_bytes, "r.pdf")
    provider.replies, provider.prompts = [], []
    res = pipe.ask("How many moons does Jupiter have?")
    assert res.found is False and provider.prompts == []


def test_llm_answer_uses_citations_and_original_table(settings, fake_ocr, sample_bytes):
    # ingest calls: 3 table summaries + 1 image description, then the answer
    pipe, provider = _with_llm(settings, fake_ocr, ["Summary one.", "Summary two.", "Summary three.", "CHART: bars", "Net profit was 13,420 [1]."])
    pipe.ingest(sample_bytes, "r.pdf")
    res = pipe.ask("What was the net profit in 2023?")
    assert res.found and res.answer == "Net profit was 13,420."
    assert [s.item_id for s in res.sources] == ["p2-t1"]
    system, prompt = provider.prompts[-1]
    assert "| Net profit | 10,050 | 13,420 | 33.5% |" in prompt and "only from the provided context" in system.lower()


def test_ingest_uses_vision_description_and_sends_image_at_ask_time(settings, fake_ocr, sample_bytes):
    pipe, provider = _with_llm(settings, fake_ocr, ["s1", "s2", "s3", "CHART: Bar chart of satisfaction. 2021: 4.1", "4.1 [1]"])
    doc = pipe.ingest(sample_bytes, "r.pdf")
    chart = next(i for i in pipe.storage.list_items(doc.document_id) if i.item_id == "p4-i1")
    assert chart.content_type == "chart" and "2021: 4.1" in chart.content
    pipe.ask("What was the customer satisfaction score in 2021?")
    assert provider.images[-1] and provider.images[-1][0].startswith(b"\x89PNG")  # original image reached the model


def test_llm_not_found_reply_becomes_found_false(settings, fake_ocr, sample_bytes):
    pipe, _ = _with_llm(settings, fake_ocr, ["s1", "s2", "s3", "CHART: c", "I couldn't find this in your documents."])
    pipe.ingest(sample_bytes, "r.pdf")
    res = pipe.ask("What was the net profit in 2023?")
    assert res.found is False and res.answer == NOT_FOUND_TEXT and res.sources == []


def test_llm_failure_during_ask_falls_back_to_matching_content(settings, fake_ocr, sample_bytes):
    err = ProviderError("Could not connect to Ollama. Is Ollama running?")
    pipe, _ = _with_llm(settings, fake_ocr, ["s1", "s2", "s3", "CHART: c", err])
    pipe.ingest(sample_bytes, "r.pdf")
    res = pipe.ask("What was the net profit in 2023?")
    assert res.found and "13,420" in res.answer and "Is Ollama running" in res.answer


def test_llm_failure_during_ingest_becomes_one_warning(settings, fake_ocr, sample_bytes):
    err = ProviderError("Could not connect to Ollama.")
    pipe, provider = _with_llm(settings, fake_ocr, [err])  # first call fails, none are tried afterwards
    doc = pipe.ingest(sample_bytes, "r.pdf")
    assert doc.counts == {"text": 5, "tables": 3, "images": 1}
    assert len([w for w in doc.warnings if "language model could not be used" in w]) == 1
    assert len(provider.prompts) == 1


# ------------------------------------------------------------ failure clean-up and OCR fallback
def test_embedding_failure_leaves_nothing_behind(settings, fake_ocr, sample_bytes, monkeypatch):
    pipe = RagPipeline.from_settings(settings)

    def boom(texts):
        raise ProviderError("Gemini quota reached")

    monkeypatch.setattr(pipe.embedder, "embed_documents", boom)
    with pytest.raises(ProviderError, match="quota"):
        pipe.ingest(sample_bytes, "r.pdf")
    assert pipe.storage.list_documents() == [] and pipe.storage.stats()["items"] == 0
    assert list(pipe.storage.image_dir.iterdir()) == [] and list(pipe.storage.pdf_dir.iterdir()) == []
    assert pipe.vectors.count(pipe.embedder.collection_key) == 0


def test_missing_tesseract_gives_warning_not_crash(settings, sample_bytes, monkeypatch):
    monkeypatch.setattr(imgproc, "find_tesseract", lambda configured="": None)
    pipe = RagPipeline.from_settings(settings)
    assert pipe.ocr_available is False
    doc = pipe.ingest(sample_bytes, "r.pdf")
    assert doc.counts["text"] == 4 and any("Page 5" in w and "Tesseract" in w for w in doc.warnings)
    assert pipe.ask("How many lost-time incidents were recorded in 2023?").found is False


def test_changed_embedding_provider_triggers_reindex_and_note(settings, fake_ocr, sample_bytes, tmp_path):
    pipe = RagPipeline.from_settings(settings)
    doc = pipe.ingest(sample_bytes, "r.pdf")
    # pretend the document was indexed with another embedding model
    other = RagPipeline.from_settings(make_settings(tmp_path))
    other.embedder.model = "other-model"
    res = other.ask("What was the net profit in 2023?")
    assert res.found is False and "different embedding model" in res.answer
    again = other.ingest(sample_bytes, "r.pdf")
    assert again.document_id != doc.document_id and len(other.storage.list_documents()) == 1
    assert other.ask("What was the net profit in 2023?").found


def test_text_only_pdf(pipeline):
    doc = pipeline.ingest(text_pdf("The warehouse in Chennai stores 4,200 pallets of spare parts."), "t.pdf")
    assert doc.counts == {"text": 1, "tables": 0, "images": 0}
    assert pipeline.ask("How many pallets does the Chennai warehouse store?").sources[0].content_type == "text"
