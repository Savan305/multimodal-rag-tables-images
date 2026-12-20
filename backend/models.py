"""Plain data classes shared between the processing, RAG and API layers.

Keeping them here (instead of inside one module) avoids circular imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

CONTENT_TYPES = ("text", "table", "image", "chart")


@dataclass
class Usage:
    """Counts calls and characters sent to a model (used for cost estimates)."""

    calls: int = 0
    chars: int = 0

    def record(self, chars: int) -> None:
        self.calls += 1
        self.chars += chars

    @property
    def est_tokens(self) -> int:
        # Rough rule of thumb: 1 token is about 4 characters.
        return self.chars // 4


@dataclass
class TableData:
    """A table as header + rows of plain strings (numbers keep their original look)."""

    header: list[str]
    rows: list[list[str]]
    title: str = ""


@dataclass
class ParsedItem:
    """One piece of a PDF page: a text chunk, a table or an image."""

    item_id: str  # p{page}-x{n} text, p{page}-t{n} table, p{page}-i{n} image
    page_number: int
    content_type: str  # text | table | image | chart
    text: str = ""  # text chunk, or OCR text for scanned pages
    table: Optional[TableData] = None
    image_bytes: Optional[bytes] = None  # PNG
    width: int = 0
    height: int = 0
    caption: str = ""


@dataclass
class ParsedDocument:
    """Everything the parser found in one PDF."""

    page_count: int
    items: list[ParsedItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    skipped_images: int = 0
    ocr_pages: list[int] = field(default_factory=list)
    skipped_scanned_pages: list[int] = field(default_factory=list)


@dataclass
class ContextItem:
    """One retrieved item, ready to be shown to the LLM (original content)."""

    index: int  # 1-based number used for citations like [1]
    document_id: str
    document_name: str
    page_number: int
    item_id: str
    content_type: str
    text: str  # table Markdown, text chunk or image description
    score: float = 0.0
    title: str = ""
    image_id: str = ""
    image_bytes: Optional[bytes] = None


@dataclass
class SourceInfo:
    document_name: str
    page_number: int
    content_type: str
    item_id: str
    snippet: str
    table_markdown: Optional[str] = None
    image_url: Optional[str] = None


@dataclass
class AskResult:
    answer: str
    found: bool
    sources: list[SourceInfo] = field(default_factory=list)


@dataclass
class UploadResult:
    document_id: str
    document_name: str
    pages: int
    message: str
    warnings: list[str]
    counts: dict[str, int]
