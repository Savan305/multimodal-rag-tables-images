"""Read a PDF page by page and split every page into separate items.

Items are text chunks (p{page}-x{n}), tables (p{page}-t{n}) and images
(p{page}-i{n}) instead of one big text blob. Descriptions of images and
summaries of tables are added later by the pipeline; this file only finds
and extracts things. It uses PyMuPDF (import name `pymupdf`).
"""

from __future__ import annotations

import gc
import logging
import re
import time
from pathlib import Path
from typing import Any, Optional

import pymupdf

from backend.errors import InvalidPdfError
from backend.models import ParsedDocument, ParsedItem
from backend.processing import image_processor as imgproc
from backend.processing.table_extractor import extract_tables

log = logging.getLogger(__name__)

TEXT_CHUNK_CHARS = 900  # target size of one text chunk
MIN_TEXT_CHARS = 12  # shorter chunks (page numbers, stray words) are dropped
SCANNED_TEXT_CHARS = 30  # a page with less text than this AND a big picture is "scanned"
CAPTION_MAX_GAP_PT = 80.0


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _inside(inner: Any, outer: Any, ratio: float = 0.5) -> bool:
    """True when at least `ratio` of the `inner` box lies inside the `outer` box."""
    x0, y0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x1, y1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if x1 <= x0 or y1 <= y0:
        return False
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return ((x1 - x0) * (y1 - y0)) / area >= ratio


def _split_long(text: str, limit: int) -> list[str]:
    """Cut an over-long paragraph at sentence ends (never inside a word)."""
    if len(text) <= limit:
        return [text]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        while len(sentence) > limit:  # a single huge "sentence": cut at a space
            cut = sentence.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + len(sentence) + 1 > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_text(blocks: list[str], limit: int = TEXT_CHUNK_CHARS) -> list[str]:
    """Join neighbouring text blocks into chunks of about `limit` characters."""
    chunks: list[str] = []
    current = ""
    for block in blocks:
        block = re.sub(r"[ \t]+", " ", block).strip()
        for piece in _split_long(block, limit):
            if current and len(current) + len(piece) + 2 > limit:
                chunks.append(current)
                current = piece
            else:
                current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return [c for c in chunks if len(c) >= MIN_TEXT_CHARS]


def _find_caption(blocks: list[tuple[Any, str]], bbox: Any) -> str:
    """Text next to an image that looks like 'Figure 1: ...' (below preferred, then above)."""
    best: Optional[str] = None
    best_gap = CAPTION_MAX_GAP_PT
    for box, text in blocks:
        horizontal = box[2] > bbox[0] and box[0] < bbox[2]
        gap = min(abs(box[1] - bbox[3]), abs(bbox[1] - box[3]))
        vertical_ok = box[1] >= bbox[3] - 2 or box[3] <= bbox[1] + 2
        if horizontal and vertical_ok and gap <= best_gap and imgproc.CAPTION_START.match(text):
            best, best_gap = re.sub(r"\s+", " ", text).strip(), gap
    return (best or "")[:300]


def _render_png(page: Any, clip: Any = None, dpi: int = 150) -> bytes:
    pix = page.get_pixmap(clip=clip, dpi=dpi, alpha=False)
    return pix.tobytes("png")


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------


def parse_pdf(
    path: Path,
    *,
    tesseract_cmd: Optional[str] = None,
    keep_scanned_images: bool = False,
    max_seconds: int = 300,
    max_images: int = 100,
) -> ParsedDocument:
    """Split a PDF into items.

    keep_scanned_images: when OCR is not available but a vision model is, a scanned
        page is kept as an image (the vision model can read it) instead of skipped.
    Raises InvalidPdfError for corrupt, encrypted or empty PDFs.
    """
    doc = None
    try:
        doc = pymupdf.open(str(path))
    except Exception:
        doc = None
    if doc is None:
        # Raise outside the except block so Python lets go of the open file handle.
        # Windows refuses to delete a file that is still open (WinError 32).
        gc.collect()
        raise InvalidPdfError("This file could not be opened as a PDF. It may be corrupt.")
    with doc:
        if doc.needs_pass:
            raise InvalidPdfError("This PDF is password-protected (encrypted). Remove the password and upload it again.")
        if doc.page_count == 0:
            raise InvalidPdfError("This PDF has no pages.")

        result = ParsedDocument(page_count=doc.page_count)
        started = time.monotonic()
        seen_xrefs: set[int] = set()
        image_total = 0
        image_limit_warned = False

        for index in range(doc.page_count):
            if time.monotonic() - started > max_seconds:
                result.warnings.append(
                    f"Stopped after {index} of {doc.page_count} pages because parsing took longer than "
                    f"{max_seconds} seconds. Split the PDF into smaller files to index everything."
                )
                break
            page_no = index + 1
            try:
                page = doc[index]
                tables = extract_tables(page)
                table_boxes = [box for _, box in tables]
                text_blocks = [
                    (b[:4], b[4])
                    for b in page.get_text("blocks", sort=True)
                    if b[6] == 0 and b[4].strip() and not any(_inside(b[:4], tb) for tb in table_boxes)
                ]
                char_count = sum(len(t.strip()) for _, t in text_blocks)
                infos = page.get_image_info(xrefs=True)
                page_area = max(1.0, page.rect.get_area())
                has_big_image = any(
                    pymupdf.Rect(i["bbox"]).get_area() >= 0.5 * page_area for i in infos
                )
                scanned = char_count < SCANNED_TEXT_CHARS and has_big_image and not tables

                # ---- scanned page: OCR it, or skip it with a warning ----
                if scanned:
                    if tesseract_cmd:
                        ocr_text = imgproc.ocr_png(_render_png(page, dpi=200), tesseract_cmd)
                        chunks = chunk_text([ocr_text]) if ocr_text else []
                        if chunks:
                            result.ocr_pages.append(page_no)
                            for n, chunk in enumerate(chunks, start=1):
                                result.items.append(ParsedItem(f"p{page_no}-x{n}", page_no, "text", text=chunk))
                        else:
                            result.warnings.append(f"Page {page_no} looks scanned but OCR found no readable text.")
                        continue
                    if not keep_scanned_images:
                        result.skipped_scanned_pages.append(page_no)
                        result.warnings.append(
                            f"Page {page_no} looks scanned (an image with no text) and was skipped because "
                            "Tesseract OCR is not installed. Install Tesseract (see RUN_BACKEND.md) and upload again."
                        )
                        continue
                    result.warnings.append(
                        f"Page {page_no} looks scanned and Tesseract OCR is not installed; "
                        "it is described by the vision model only (no text search inside it)."
                    )

                # ---- text chunks (outside tables) ----
                for n, chunk in enumerate(chunk_text([t for _, t in text_blocks]), start=1):
                    result.items.append(ParsedItem(f"p{page_no}-x{n}", page_no, "text", text=chunk))

                # ---- tables, kept whole ----
                for n, (table, _) in enumerate(tables, start=1):
                    result.items.append(ParsedItem(f"p{page_no}-t{n}", page_no, "table", table=table))

                # ---- images (skip decorative ones) ----
                image_no = 0
                for info in infos:
                    xref = int(info.get("xref") or 0)
                    if xref and xref in seen_xrefs:
                        result.skipped_images += 1  # same picture repeated on many pages: decoration
                        continue
                    if xref:
                        seen_xrefs.add(xref)
                    box = pymupdf.Rect(info["bbox"])
                    width_px, height_px = int(info.get("width", 0)), int(info.get("height", 0))
                    if imgproc.decorative_reason(width_px, height_px, box.width, box.height):
                        result.skipped_images += 1
                        continue
                    if image_total >= max_images:
                        result.skipped_images += 1
                        if not image_limit_warned:
                            image_limit_warned = True
                            result.warnings.append(
                                f"Only the first {max_images} images were kept; the rest were skipped."
                            )
                        continue
                    dpi = int(min(200, max(72, width_px / max(box.width, 1) * 72)))
                    png, w, h = imgproc.normalise_png(_render_png(page, clip=box, dpi=dpi))
                    image_no += 1
                    image_total += 1
                    result.items.append(
                        ParsedItem(
                            f"p{page_no}-i{image_no}", page_no, "image", image_bytes=png, width=w, height=h,
                            caption=_find_caption(text_blocks, box),
                        )
                    )
            except Exception as exc:  # one bad page must not lose the whole document
                log.warning("Page %s could not be read: %s", page_no, exc)
                result.warnings.append(f"Page {page_no} could not be read and was skipped ({type(exc).__name__}).")

        if not result.items:
            hint = " ".join(result.warnings)
            raise InvalidPdfError(f"No readable content was found in this PDF. {hint}".strip())
        return result