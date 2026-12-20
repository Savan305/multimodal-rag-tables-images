"""Image helpers: skip decorative images, OCR (optional), descriptions.

Tesseract OCR is OPTIONAL. If it is missing, `ocr_png` raises `OcrUnavailable`
and callers skip OCR and carry on; nothing here ever crashes an upload.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from PIL import Image

# Images smaller than these limits are treated as decorative (logos, bullets, lines).
MIN_SIDE_PX = 100
MIN_AREA_PX = 15_000
MAX_ASPECT_RATIO = 8.0  # very wide/tall strips are rules or dividers
MIN_DISPLAY_PT = 36  # image drawn smaller than this on the page (about 0.5 inch)
MAX_SIDE_PX = 1600  # larger images are scaled down before storing

WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
CHART_WORDS = re.compile(
    r"\b(chart|graph|plot|bar|bars|axis|axes|trend|histogram|pie|figure|fig\.|legend|percent|scores?)\b", re.I
)
CAPTION_START = re.compile(r"^\s*(figure|fig\.?|chart|graph|image|exhibit|diagram)\s*[\d.:]", re.I)

VISION_PROMPT = (
    "Describe this image from a PDF document for a search index. "
    "Start your reply with the single word CHART: if it is a chart, graph or plot, "
    "or IMAGE: if it is a photo, diagram or anything else. "
    "Then write 2-4 sentences. For a chart: say what it measures, the axis labels and units, "
    "and list every value you can read exactly as printed (for example 'Q3: 48.2'). "
    "Do not guess values you cannot read."
)


class OcrUnavailable(Exception):
    """Tesseract is not installed (or cannot run)."""


# --------------------------------------------------------------------------
# Decorative image filter
# --------------------------------------------------------------------------


def decorative_reason(width_px: int, height_px: int, display_w_pt: float, display_h_pt: float) -> Optional[str]:
    """Why an image should be skipped, or None if it is worth keeping."""
    if min(width_px, height_px) < MIN_SIDE_PX or width_px * height_px < MIN_AREA_PX:
        return "too small"
    if max(width_px, height_px) / max(1, min(width_px, height_px)) > MAX_ASPECT_RATIO:
        return "thin strip (line or divider)"
    if min(display_w_pt, display_h_pt) < MIN_DISPLAY_PT:
        return "drawn very small on the page"
    return None


def normalise_png(png_bytes: bytes) -> tuple[bytes, int, int]:
    """Re-encode as RGB PNG and scale down very large images. Returns (bytes, width, height)."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        img = img.convert("RGB")
        if max(img.size) > MAX_SIDE_PX:
            img.thumbnail((MAX_SIDE_PX, MAX_SIDE_PX))
        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue(), img.width, img.height


# --------------------------------------------------------------------------
# OCR (optional)
# --------------------------------------------------------------------------


def find_tesseract(configured: str = "") -> Optional[str]:
    """Path to the tesseract program, or None. Order: TESSERACT_CMD, PATH, default Windows folder."""
    if configured.strip():
        candidate = configured.strip().strip('"')
        found = shutil.which(candidate) or (candidate if Path(candidate).is_file() else None)
        return found
    return shutil.which("tesseract") or (WINDOWS_TESSERACT if Path(WINDOWS_TESSERACT).is_file() else None)


def ocr_png(png_bytes: bytes, tesseract_cmd: Optional[str], *, sparse: bool = False, timeout: int = 90) -> str:
    """Run Tesseract on a PNG and return the text.

    `sparse=True` uses a mode that suits charts (scattered labels).
    Raises OcrUnavailable if Tesseract is missing or fails to start.
    """
    if not tesseract_cmd:
        raise OcrUnavailable("Tesseract is not installed.")
    with Image.open(io.BytesIO(png_bytes)) as img:
        img = img.convert("RGB")
        if max(img.size) < 1200:  # small images OCR better when enlarged
            img = img.resize((img.width * 2, img.height * 2), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
    command = [tesseract_cmd, "stdin", "stdout", "--psm", "11" if sparse else "3"]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        result = subprocess.run(
            command, input=buffer.getvalue(), capture_output=True, timeout=timeout, creationflags=flags
        )
    except (FileNotFoundError, PermissionError, OSError) as exc:
        raise OcrUnavailable(f"Tesseract could not be started: {exc}") from exc
    except subprocess.TimeoutExpired:
        return ""  # a slow page just yields no text
    if result.returncode != 0:
        return ""
    return result.stdout.decode("utf-8", errors="replace").strip()


# --------------------------------------------------------------------------
# Descriptions
# --------------------------------------------------------------------------


def parse_vision_reply(reply: str) -> tuple[str, str]:
    """Split 'CHART: ...' / 'IMAGE: ...' into (kind, description). Unknown start -> guess."""
    reply = (reply or "").strip()
    match = re.match(r"^\W*(chart|image)\s*[:\-]\s*(.*)$", reply, re.I | re.S)
    if match:
        return match.group(1).lower(), match.group(2).strip()
    return ("chart" if CHART_WORDS.search(reply) else "image"), reply


def guess_kind(caption: str, text: str) -> str:
    """'chart' or 'image' from a caption and any text we have (offline guess)."""
    if CAPTION_START.match(caption or "") and re.match(r"^\s*(chart|graph)", caption, re.I):
        return "chart"
    return "chart" if CHART_WORDS.search(f"{caption} {text}") else "image"


def offline_description(page: int, width: int, height: int, caption: str, ocr_text: str) -> str:
    """Basic description without a vision model: caption + text found inside the image + size."""
    parts = [f"Image on page {page} ({width}x{height} pixels)."]
    if caption:
        parts.append(f"Caption: {caption}.")
    cleaned = re.sub(r"\s+", " ", ocr_text or "").strip()
    if cleaned:
        parts.append(f"OCR text read from the image: {cleaned[:1200]}")
    elif not caption:
        parts.append("No text could be read from it (no vision model and no OCR available).")
    return " ".join(parts)
