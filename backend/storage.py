"""Persistent storage for documents, items and the stored copies of originals.

Layout inside DATA_DIR (default `data/`):
  metadata.db                  SQLite: one row per document and per stored item
  pdfs/<document_id>.pdf       the uploaded PDF
  tables/<document_id>/p2-t1.md / .csv   whole table as Markdown and as CSV
  images/<image_id>.png        every kept image or chart

The vectors themselves live in ChromaDB (see database/vector_store.py). Each
vector carries the document id and item id, which point back to the rows here.
"""

from __future__ import annotations

import gc
import json
import re
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from backend.config import Settings

IMAGE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,80}$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    document_name TEXT NOT NULL,
    pages INTEGER NOT NULL,
    uploaded_at TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    embedding_key TEXT NOT NULL,
    counts_json TEXT NOT NULL,
    warnings_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS items (
    document_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    part INTEGER NOT NULL,
    part_count INTEGER NOT NULL,
    page_number INTEGER NOT NULL,
    content_type TEXT NOT NULL,
    content TEXT NOT NULL,
    embed_text TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    md_path TEXT NOT NULL DEFAULT '',
    csv_path TEXT NOT NULL DEFAULT '',
    image_id TEXT NOT NULL DEFAULT '',
    image_path TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (document_id, item_id, part)
);
"""


def utc_now_iso() -> str:
    """Current time as ISO 8601 UTC, for example 2026-01-31T09:30:00Z."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def safe_filename(name: str, fallback: str = "document.pdf") -> str:
    """Keep only the file name part, drop odd characters, limit the length."""
    base = re.split(r"[\\/]", name or "")[-1]
    base = re.sub(r"[^\w .()\-]", "_", base, flags=re.UNICODE).strip(" .")
    return base[:150] or fallback


def _delete_file(path: Path, tries: int = 5) -> None:
    """Delete a file if it exists.

    Windows can keep a file locked for a moment after it was used, which makes
    deleting fail with PermissionError. We retry a few times. If it is still
    locked, the file is left behind (harmless) instead of crashing the request.
    """
    for _ in range(tries):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            gc.collect()  # let Python release any handle it still holds
            time.sleep(0.2)


@dataclass
class DocumentRecord:
    document_id: str
    document_name: str
    pages: int
    uploaded_at: str
    sha256: str
    embedding_key: str
    counts: dict[str, int]
    warnings: list[str]


@dataclass
class ItemRecord:
    document_id: str
    item_id: str
    part: int
    part_count: int
    page_number: int
    content_type: str
    content: str  # original: text chunk, table Markdown (this part) or image description
    embed_text: str  # what was embedded
    title: str = ""
    md_path: str = ""  # whole-table Markdown file
    csv_path: str = ""  # whole-table CSV file
    image_id: str = ""
    image_path: str = ""


class Storage:
    """SQLite metadata + files under DATA_DIR. Safe to use from several threads."""

    def __init__(self, settings: Settings) -> None:
        self.root = settings.data_path
        self.db_path = self.root / "metadata.db"
        self.pdf_dir = self.root / "pdfs"
        self.table_dir = self.root / "tables"
        self.image_dir = self.root / "images"
        for folder in (self.root, self.pdf_dir, self.table_dir, self.image_dir):
            folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with closing(self._connect()) as conn, conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    # ---- documents -------------------------------------------------------
    def add_document(self, doc: DocumentRecord) -> None:
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?)",
                (
                    doc.document_id, doc.document_name, doc.pages, doc.uploaded_at, doc.sha256,
                    doc.embedding_key, json.dumps(doc.counts), json.dumps(doc.warnings),
                ),
            )

    @staticmethod
    def _doc_from_row(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            document_id=row["document_id"], document_name=row["document_name"], pages=row["pages"],
            uploaded_at=row["uploaded_at"], sha256=row["sha256"], embedding_key=row["embedding_key"],
            counts=json.loads(row["counts_json"]), warnings=json.loads(row["warnings_json"]),
        )

    def get_document(self, document_id: str) -> Optional[DocumentRecord]:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM documents WHERE document_id=?", (document_id,)).fetchone()
        return self._doc_from_row(row) if row else None

    def find_by_hash(self, sha256: str) -> Optional[DocumentRecord]:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM documents WHERE sha256=?", (sha256,)).fetchone()
        return self._doc_from_row(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY uploaded_at DESC, rowid DESC").fetchall()
        return [self._doc_from_row(r) for r in rows]

    def delete_document(self, document_id: str) -> None:
        """Remove rows and files of one document (used for clean-up and re-indexing)."""
        with self._lock, closing(self._connect()) as conn, conn:
            image_paths = [
                r["image_path"]
                for r in conn.execute(
                    "SELECT image_path FROM items WHERE document_id=? AND image_path!=''", (document_id,)
                )
            ]
            conn.execute("DELETE FROM items WHERE document_id=?", (document_id,))
            conn.execute("DELETE FROM documents WHERE document_id=?", (document_id,))
        for path in image_paths:
            _delete_file(Path(path))
        for leftover in self.image_dir.glob(f"{document_id}_*"):  # images saved before a failed upload
            _delete_file(leftover)
        _delete_file(self.pdf_dir / f"{document_id}.pdf")
        table_folder = self.table_dir / document_id
        if table_folder.is_dir():
            for file in table_folder.iterdir():
                _delete_file(file)
            try:
                table_folder.rmdir()
            except OSError:
                pass  # a file is still locked; the folder is cleaned up next time

    # ---- items -----------------------------------------------------------
    def add_items(self, items: list[ItemRecord]) -> None:
        rows = [
            (
                i.document_id, i.item_id, i.part, i.part_count, i.page_number, i.content_type,
                i.content, i.embed_text, i.title, i.md_path, i.csv_path, i.image_id, i.image_path,
            )
            for i in items
        ]
        with self._lock, closing(self._connect()) as conn, conn:
            conn.executemany("INSERT INTO items VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    def get_item(self, document_id: str, item_id: str, part: int = 0) -> Optional[ItemRecord]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM items WHERE document_id=? AND item_id=? AND part=?",
                (document_id, item_id, part),
            ).fetchone()
        return ItemRecord(**dict(row)) if row else None

    def list_items(self, document_id: str) -> list[ItemRecord]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM items WHERE document_id=? ORDER BY page_number, item_id, part", (document_id,)
            ).fetchall()
        return [ItemRecord(**dict(r)) for r in rows]

    # ---- files -----------------------------------------------------------
    def save_pdf(self, document_id: str, data: bytes) -> Path:
        path = self.pdf_dir / f"{document_id}.pdf"
        path.write_bytes(data)
        return path

    def save_table_files(self, document_id: str, item_id: str, markdown: str, csv_text: str) -> tuple[str, str]:
        folder = self.table_dir / document_id
        folder.mkdir(parents=True, exist_ok=True)
        md_path, csv_path = folder / f"{item_id}.md", folder / f"{item_id}.csv"
        md_path.write_text(markdown, encoding="utf-8")
        csv_path.write_text(csv_text, encoding="utf-8", newline="")
        return str(md_path), str(csv_path)

    def save_image(self, image_id: str, png_bytes: bytes) -> str:
        if not IMAGE_ID_PATTERN.match(image_id):
            raise ValueError("Invalid image id")
        path = self.image_dir / f"{image_id}.png"
        path.write_bytes(png_bytes)
        return str(path)

    def image_file(self, image_id: str) -> Optional[Path]:
        """Return the stored image for an id, or None. Rejects ids that could escape the folder."""
        if not IMAGE_ID_PATTERN.match(image_id or ""):
            return None
        for ext in ("png", "jpg", "jpeg"):
            path = (self.image_dir / f"{image_id}.{ext}").resolve()
            if path.parent == self.image_dir.resolve() and path.is_file():
                return path
        return None

    @staticmethod
    def read_text(path: str) -> str:
        return Path(path).read_text(encoding="utf-8") if path and Path(path).is_file() else ""

    def stats(self) -> dict[str, Any]:
        with closing(self._connect()) as conn:
            docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            items = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        return {"documents": docs, "items": items}