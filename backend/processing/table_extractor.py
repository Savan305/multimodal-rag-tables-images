"""Find tables on a PDF page and turn them into Markdown + CSV.

Rules this file enforces:
  * a table is kept WHOLE (one Markdown file and one CSV copy are stored);
  * when a table is too big for one chunk it is split ONLY between rows, and
    the header row is repeated at the top of every part;
  * numbers are never reformatted - cells keep the text exactly as printed.
"""

from __future__ import annotations

import io
import re
from typing import Any, Optional

import pandas as pd

from backend.models import TableData

# Largest Markdown size (characters) of one embedded/LLM chunk of a table.
TABLE_CHUNK_CHARS = 4000
_NUMERIC_CELL = re.compile(r"^[\s(+\-−$€£₹]*\d[\d,.\s]*%?\)?[A-Za-z%]{0,3}$")


# --------------------------------------------------------------------------
# Cleaning and formatting
# --------------------------------------------------------------------------


def _clean_cell(value: Any) -> str:
    """None -> '', line breaks -> spaces, repeated spaces collapsed."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _unique_header(names: list[str]) -> list[str]:
    """Give empty or repeated column names a unique label (pandas needs this)."""
    seen: dict[str, int] = {}
    result: list[str] = []
    for index, name in enumerate(names, start=1):
        base = name or f"col{index}"
        seen[base] = seen.get(base, 0) + 1
        result.append(base if seen[base] == 1 else f"{base} ({seen[base]})")
    return result


def clean_table(raw_rows: list[list[Any]], title: str = "") -> Optional[TableData]:
    """Raw cell grid -> TableData, or None when it is not a real table.

    Uses pandas to drop completely empty rows and columns.
    """
    rows = [[_clean_cell(c) for c in row] for row in raw_rows if row]
    if len(rows) < 2:
        return None
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    frame = pd.DataFrame(rows).replace("", pd.NA)
    frame = frame.dropna(how="all").dropna(axis=1, how="all").fillna("")
    if frame.shape[0] < 2 or frame.shape[1] < 2:
        return None
    grid = frame.values.tolist()
    header = _unique_header([str(c) for c in grid[0]])
    return TableData(header=header, rows=[[str(c) for c in r] for r in grid[1:]], title=title)


def _escape(cell: str) -> str:
    return cell.replace("|", "\\|")


def to_markdown(header: list[str], rows: list[list[str]]) -> str:
    """Markdown table text (header, separator, rows)."""
    lines = ["| " + " | ".join(_escape(h) for h in header) + " |"]
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in rows:
        lines.append("| " + " | ".join(_escape(c) for c in row) + " |")
    return "\n".join(lines)


def to_csv(table: TableData) -> str:
    """CSV copy of the table (header + rows)."""
    return pd.DataFrame(table.rows, columns=table.header).to_csv(index=False)


def table_markdown(table: TableData) -> str:
    return to_markdown(table.header, table.rows)


def split_table(table: TableData, max_chars: Optional[int] = None) -> list[TableData]:
    """Split a big table into parts. Only splits BETWEEN rows; each part repeats the header.

    A single row that is longer than max_chars is never cut: it becomes its own part.
    A table that fits comes back as a single part (the table itself).
    """
    max_chars = max_chars or TABLE_CHUNK_CHARS
    if len(table_markdown(table)) <= max_chars:
        return [table]
    base = len(to_markdown(table.header, []))
    parts: list[list[list[str]]] = [[]]
    size = base
    for row in table.rows:
        row_len = len(to_markdown(table.header, [row])) - base + 1
        if parts[-1] and size + row_len > max_chars:
            parts.append([])
            size = base
        parts[-1].append(row)
        size += row_len
    return [TableData(table.header, rows, table.title) for rows in parts]


# --------------------------------------------------------------------------
# Text that gets embedded for a table
# --------------------------------------------------------------------------


def key_cells_text(table: TableData, max_chars: int = 1500) -> str:
    """'Row label: column=value; ...' for as many rows as fit. Helps number questions find the table."""
    pieces: list[str] = []
    used = 0
    for row in table.rows:
        label = row[0] if row else ""
        cells = "; ".join(f"{h}={v}" for h, v in zip(table.header[1:], row[1:]) if v)
        piece = f"{label}: {cells}" if cells else label
        if used + len(piece) > max_chars:
            break
        pieces.append(piece)
        used += len(piece) + 2
    return " | ".join(pieces)


def template_summary(table: TableData, page: int, item_id: str, part: int = 1, parts: int = 1) -> str:
    """A short natural-language summary built without any model."""
    name = table.title or "Untitled table"
    labels = ", ".join(r[0] for r in table.rows[:12] if r and r[0])
    part_note = f" (part {part} of {parts})" if parts > 1 else ""
    return (
        f"Table {item_id} on page {page}{part_note}: {name}. "
        f"It has {len(table.rows)} rows and {len(table.header)} columns. "
        f"Columns: {', '.join(table.header)}. Row labels: {labels}."
    )


def build_embed_text(
    table: TableData, page: int, item_id: str, summary: str = "", part: int = 1, parts: int = 1
) -> str:
    """Summary + header + key cells = the text we embed for a table part."""
    summary = summary.strip() or template_summary(table, page, item_id, part, parts)
    return f"{summary}\nHeader: {' | '.join(table.header)}\nKey cells: {key_cells_text(table)}"


# --------------------------------------------------------------------------
# Finding tables with PyMuPDF
# --------------------------------------------------------------------------


def _looks_numeric(table: TableData) -> bool:
    """For 'text strategy' tables: at least 40% of body cells must look like numbers."""
    cells = [c for row in table.rows for c in row[1:] if c]
    if not cells:
        return False
    return sum(1 for c in cells if _NUMERIC_CELL.match(c)) / len(cells) >= 0.4


def _title_above(page: Any, bbox: Any, max_gap: float = 45.0) -> str:
    """Use the text line just above the table (e.g. 'Table 1: Financial summary') as its title."""
    best, best_gap = "", max_gap
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        gap = bbox[1] - y1
        overlaps = x1 > bbox[0] and x0 < bbox[2]
        if overlaps and 0 <= gap <= best_gap and text.strip():
            best, best_gap = re.sub(r"\s+", " ", text).strip(), gap
    return best[:200]


def extract_tables(page: Any) -> list[tuple[TableData, tuple[float, float, float, float]]]:
    """Return [(table, bbox)] for every real table on a PyMuPDF page, top to bottom.

    First tries tables drawn with ruling lines. If none are found it tries
    whitespace-aligned tables, but only keeps those that are mostly numbers,
    so plain paragraphs are not mistaken for tables.
    """
    found: list[tuple[TableData, tuple[float, float, float, float]]] = []

    def run(strategy: str, numeric_only: bool) -> None:
        try:
            finder = page.find_tables(strategy=strategy)
        except Exception:  # a broken page must not stop the whole upload
            return
        for tab in finder.tables:
            table = clean_table(tab.extract(), _title_above(page, tab.bbox))
            if table and (not numeric_only or (len(table.rows) >= 2 and _looks_numeric(table))):
                found.append((table, tuple(tab.bbox)))

    run("lines", numeric_only=False)
    if not found:
        run("text", numeric_only=True)
    found.sort(key=lambda pair: (pair[1][1], pair[1][0]))
    return found


def csv_to_table(csv_text: str) -> TableData:
    """Read a stored CSV copy back into a table (used by tests and the evaluation)."""
    frame = pd.read_csv(io.StringIO(csv_text), dtype=str, keep_default_na=False)
    return TableData(list(frame.columns), frame.values.tolist())
