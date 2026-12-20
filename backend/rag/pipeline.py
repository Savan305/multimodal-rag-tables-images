"""The RAG pipeline: ingest a PDF, then answer questions about it.

INGEST   parse PDF -> items (text / table / image)
         -> describe images, summarise tables -> embed -> store originals + vectors
ASK      embed question -> retrieve best items -> hand the ORIGINAL table or image
         to the LLM -> answer + sources (document, page, table/figure)

If nothing relevant is found the answer is "I couldn't find this in your documents."
and the LLM is not called at all.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from backend.config import Settings
from backend.database.vector_store import VectorStore
from backend.errors import NotFoundError, ProviderError
from backend.models import AskResult, ContextItem, ParsedItem, SourceInfo, UploadResult
from backend.processing import image_processor as imgproc
from backend.processing import table_extractor as tables
from backend.processing.pdf_parser import parse_pdf
from backend.rag.embeddings import EmbeddingProvider, build_embedding_provider
from backend.rag.retrieval import RetrievedItem, Retriever
from backend.services.llm_service import (
    NOT_FOUND_TEXT,
    LLMService,
    build_extractive_answer,
    build_llm_provider,
)
from backend.storage import DocumentRecord, ItemRecord, Storage, utc_now_iso

log = logging.getLogger(__name__)

EMBED_BATCH = 32
SNIPPET_CHARS = 300


class RagPipeline:
    def __init__(
        self,
        settings: Settings,
        storage: Storage,
        vectors: VectorStore,
        embedder: EmbeddingProvider,
        llm: LLMService,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.vectors = vectors
        self.embedder = embedder
        self.llm = llm
        self.retriever = Retriever(settings, storage, vectors, embedder)
        self.tesseract_cmd = imgproc.find_tesseract(settings.tesseract_cmd)
        self._ingest_lock = threading.Lock()  # one upload is processed at a time
        self.last_timings: dict[str, float] = {}  # seconds per phase of the last upload

    @classmethod
    def from_settings(cls, settings: Settings) -> "RagPipeline":
        return cls(
            settings,
            Storage(settings),
            VectorStore(settings.chroma_path),
            build_embedding_provider(settings),
            LLMService(build_llm_provider(settings)),
        )

    @property
    def ocr_available(self) -> bool:
        return self.tesseract_cmd is not None

    def config_problems(self) -> list[str]:
        """Setup problems worth logging at startup (missing key etc.)."""
        problems = [self.llm.provider.check_config(), self.embedder.check_config()]
        return [p for p in problems if p]

    # ======================================================================
    # INGEST
    # ======================================================================

    def ingest(self, data: bytes, filename: str) -> UploadResult:
        """Process one PDF (bytes already validated by the API layer)."""
        sha = hashlib.sha256(data).hexdigest()
        with self._ingest_lock:
            existing = self.storage.find_by_hash(sha)
            if existing and existing.embedding_key == self.embedder.collection_key:
                return UploadResult(
                    existing.document_id, existing.document_name, existing.pages,
                    "This file was already uploaded; using the existing copy.",
                    existing.warnings, existing.counts,
                )
            if existing:  # indexed with another embedding model: rebuild it
                self.vectors.delete_document(existing.document_id)
                self.storage.delete_document(existing.document_id)

            document_id = uuid.uuid4().hex[:12]
            try:
                return self._ingest_new(document_id, data, filename, sha)
            except BaseException:
                self._discard(document_id)
                raise

    def _discard(self, document_id: str) -> None:
        """Undo a half-finished upload so no partial data is left behind."""
        try:
            self.vectors.delete_document(document_id)
        except Exception:  # clean-up must never hide the real error
            log.exception("Could not clean vectors of %s", document_id)
        self.storage.delete_document(document_id)

    def _ingest_new(self, document_id: str, data: bytes, filename: str, sha: str) -> UploadResult:
        timings: dict[str, float] = {}
        pdf_path = self.storage.save_pdf(document_id, data)

        t0 = time.perf_counter()
        parsed = parse_pdf(
            pdf_path,
            tesseract_cmd=self.tesseract_cmd,
            keep_scanned_images=self.llm.has_vision,
            max_seconds=self.settings.max_parse_seconds,
            max_images=self.settings.max_images_per_document,
        )
        timings["parse"] = time.perf_counter() - t0
        warnings = list(parsed.warnings)

        t0 = time.perf_counter()
        llm_state = {"ok": self.llm.generation_enabled, "warned": False}
        records: list[ItemRecord] = []
        for item in parsed.items:
            if item.content_type == "text":
                records.append(ItemRecord(document_id, item.item_id, 0, 1, item.page_number, "text", item.text, item.text))
            elif item.content_type == "table":
                records += self._table_records(document_id, item, llm_state, warnings)
            else:
                records.append(self._image_record(document_id, item, llm_state, warnings))
        timings["describe"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        vectors: list[list[float]] = []
        for start in range(0, len(records), EMBED_BATCH):
            batch = records[start : start + EMBED_BATCH]
            vectors += self.embedder.embed_documents([r.embed_text for r in batch])
        timings["embed"] = time.perf_counter() - t0

        doc_name = self._doc_name(filename)
        metadatas = [
            {
                "document_id": document_id, "document_name": doc_name, "page_number": r.page_number,
                "content_type": r.content_type, "item_id": r.item_id, "part": r.part,
                "original_path": r.md_path or r.image_path, "csv_path": r.csv_path, "image_id": r.image_id,
            }
            for r in records
        ]
        self.storage.add_items(records)
        self.vectors.add(
            self.embedder.collection_key,
            [f"{r.document_id}:{r.item_id}:{r.part}" for r in records],
            vectors, [r.embed_text for r in records], metadatas,
        )

        logical = {(r.item_id, r.content_type) for r in records}  # table parts count once
        counts = {
            "text": sum(1 for _, t in logical if t == "text"),
            "tables": sum(1 for _, t in logical if t == "table"),
            "images": sum(1 for _, t in logical if t in ("image", "chart")),
        }
        self.storage.add_document(
            DocumentRecord(document_id, doc_name, parsed.page_count, utc_now_iso(), sha,
                           self.embedder.collection_key, counts, warnings)
        )
        self.last_timings = timings
        message = (
            f"Processed {parsed.page_count} page(s): {counts['text']} text block(s), "
            f"{counts['tables']} table(s), {counts['images']} image(s)."
        )
        if parsed.skipped_images:
            message += f" Skipped {parsed.skipped_images} decorative image(s)."
        return UploadResult(document_id, doc_name, parsed.page_count, message, warnings, counts)

    @staticmethod
    def _doc_name(filename: str) -> str:
        return filename

    # ---- tables ----------------------------------------------------------
    def _table_records(self, document_id: str, item: ParsedItem, llm_state: dict, warnings: list[str]) -> list[ItemRecord]:
        table = item.table
        assert table is not None
        md_path, csv_path = self.storage.save_table_files(
            document_id, item.item_id, tables.table_markdown(table), tables.to_csv(table)
        )
        parts = tables.split_table(table)
        records = []
        for number, part in enumerate(parts, start=1):
            markdown = tables.table_markdown(part)
            summary = ""
            if llm_state["ok"]:
                try:
                    summary = self.llm.summarize_table(markdown, table.title)
                except ProviderError as exc:
                    self._llm_failed(llm_state, warnings, "table summaries", exc)
            embed_text = tables.build_embed_text(part, item.page_number, item.item_id, summary, number, len(parts))
            records.append(
                ItemRecord(
                    document_id, item.item_id, number - 1, len(parts), item.page_number, "table",
                    markdown, embed_text, title=table.title, md_path=md_path, csv_path=csv_path,
                )
            )
        return records

    # ---- images and charts -----------------------------------------------
    def _image_record(self, document_id: str, item: ParsedItem, llm_state: dict, warnings: list[str]) -> ItemRecord:
        png = item.image_bytes or b""
        kind, description = "", ""
        if llm_state["ok"] and self.llm.has_vision:
            try:
                kind, description = self.llm.describe_image(png, item.caption)
            except ProviderError as exc:
                self._llm_failed(llm_state, warnings, "image descriptions", exc)
        if not description:  # no vision model (or it failed): OCR text + caption + size
            ocr_text = ""
            try:
                ocr_text = imgproc.ocr_png(png, self.tesseract_cmd, sparse=True)
            except imgproc.OcrUnavailable:
                pass
            description = imgproc.offline_description(item.page_number, item.width, item.height, item.caption, ocr_text)
            kind = imgproc.guess_kind(item.caption, ocr_text)
        image_id = f"{document_id}_{item.item_id}"
        image_path = self.storage.save_image(image_id, png)
        label = "Chart" if kind == "chart" else "Image"
        embed_text = f"{label} {item.item_id} on page {item.page_number}. {item.caption} {description}".strip()
        return ItemRecord(
            document_id, item.item_id, 0, 1, item.page_number, kind, description, embed_text,
            title=item.caption, image_id=image_id, image_path=image_path,
        )

    @staticmethod
    def _llm_failed(llm_state: dict, warnings: list[str], what: str, exc: ProviderError) -> None:
        """After the first model failure stop calling it for this upload and warn once."""
        llm_state["ok"] = False
        if not llm_state["warned"]:
            llm_state["warned"] = True
            warnings.append(f"The language model could not be used for {what}, so simpler offline versions were used: {exc.message}")

    # ======================================================================
    # ASK
    # ======================================================================

    def ask(self, question: str, document_id: Optional[str] = None) -> AskResult:
        question = question.strip()
        if document_id:
            doc = self.storage.get_document(document_id)
            if doc is None:
                raise NotFoundError("Document not found. Check the document_id.")
            scope = [doc]
        else:
            scope = self.storage.list_documents()
        stale = [d for d in scope if d.embedding_key != self.embedder.collection_key]
        stale_note = (
            f" Note: {len(stale)} document(s) were indexed with a different embedding model; "
            "upload them again to search them."
            if stale else ""
        )
        if not scope or len(stale) == len(scope):
            return AskResult(NOT_FOUND_TEXT + stale_note, False, [])

        retrieved = self.retriever.search(question, document_id)
        if not retrieved:
            return AskResult(NOT_FOUND_TEXT + stale_note, False, [])

        contexts = [self._context(i, r) for i, r in enumerate(retrieved[: self.settings.max_context_items], start=1)]
        cited: list[int] = []
        if self.llm.generation_enabled:
            try:
                answer, cited = self.llm.answer(question, contexts)
            except ProviderError as exc:
                log.warning("LLM failed during /ask: %s", exc.message)
                answer = build_extractive_answer(
                    question, contexts,
                    note=f"The language model could not be used ({exc.message}) so this is the best matching content, not a written answer.",
                )
            if answer == NOT_FOUND_TEXT:
                return AskResult(NOT_FOUND_TEXT, False, [])
        else:
            answer = build_extractive_answer(question, contexts)

        used = [c for c in contexts if c.index in cited] or contexts
        return AskResult(answer, True, [self._source(c) for c in used])

    def _context(self, index: int, item: RetrievedItem) -> ContextItem:
        record = item.record
        image_bytes = None
        if record.image_path and self.llm.has_vision:
            path = Path(record.image_path)
            image_bytes = path.read_bytes() if path.is_file() else None
        return ContextItem(
            index, record.document_id, item.document_name, record.page_number, record.item_id,
            record.content_type, record.content, item.score, record.title, record.image_id, image_bytes,
        )

    @staticmethod
    def _source(ctx: ContextItem) -> SourceInfo:
        if ctx.content_type == "table":
            first_line = ctx.text.splitlines()[0] if ctx.text else ""
            columns = ", ".join(c.strip() for c in first_line.strip("| ").split("|"))
            snippet = f"{ctx.title + ' - ' if ctx.title else ''}Columns: {columns}"
        else:
            snippet = re.sub(r"\s+", " ", ctx.text).strip()
        return SourceInfo(
            document_name=ctx.document_name,
            page_number=ctx.page_number,
            content_type=ctx.content_type,
            item_id=ctx.item_id,
            snippet=snippet[:SNIPPET_CHARS],
            table_markdown=ctx.text if ctx.content_type == "table" else None,
            image_url=f"/files/images/{ctx.image_id}" if ctx.image_id else None,
        )
