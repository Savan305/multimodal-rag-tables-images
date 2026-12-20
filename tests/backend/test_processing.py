"""Table extraction, image filtering, OCR fallback and the PDF parser."""

from __future__ import annotations

import re

import pymupdf
import pytest

from backend.errors import InvalidPdfError
from backend.models import TableData
from backend.processing import image_processor as imgproc
from backend.processing import table_extractor as te
from backend.processing.pdf_parser import chunk_text, parse_pdf
from tests.backend.conftest import (
    FAKE_PAGE_OCR, SAMPLE_PDF, blank_pdf, draw_grid, encrypted_pdf, image_pdf, png, table_pdf, text_pdf,
)


# ------------------------------------------------------------------ tables
def test_clean_table_fills_gaps_and_dedupes_header():
    table = te.clean_table([["Item", "", "Item"], ["A", None, "1,450"], ["", "", ""], ["B", "x\ny", "2"]])
    assert table is not None
    assert table.header == ["Item", "col2", "Item (2)"]
    assert table.rows == [["A", "", "1,450"], ["B", "x y", "2"]]


def test_clean_table_rejects_non_tables():
    assert te.clean_table([["only one row", "x"]]) is None
    assert te.clean_table([["a"], ["b"], ["c"]]) is None  # single column


def test_markdown_is_whole_and_escapes_pipes():
    table = TableData(["Name", "Value"], [["a|b", "1,200"], ["c", "(35)"]])
    md = te.table_markdown(table)
    assert md.splitlines()[0] == "| Name | Value |"
    assert md.splitlines()[1] == "| --- | --- |"
    assert "a\\|b" in md and "1,200" in md and "(35)" in md  # numbers untouched


def test_csv_copy_keeps_numbers_exactly():
    table = TableData(["Item", "2023"], [["Revenue", "142,700"], ["Margin", "38%"]])
    back = te.csv_to_table(te.to_csv(table))
    assert back.header == table.header and back.rows == table.rows


def _big_table(n=120) -> TableData:
    return TableData(["Id", "Name", "Amount"], [[str(i), f"Item number {i}", f"{i * 1000:,}"] for i in range(n)])


def test_split_only_between_rows_and_repeat_header():
    table = _big_table()
    parts = te.split_table(table, max_chars=900)
    assert len(parts) > 1
    assert all(p.header == table.header for p in parts)  # header repeated
    assert [row for p in parts for row in p.rows] == table.rows  # nothing lost, nothing cut, same order
    for p in parts:
        md = te.table_markdown(p)
        assert md.splitlines()[0] == te.table_markdown(table).splitlines()[0]
        assert len(md) <= 900
        for line in md.splitlines()[2:]:  # every body line is a complete row with all 3 cells
            assert line.count("|") - line.count("\\|") == 4


def test_small_table_is_one_part_and_oversized_row_is_never_cut():
    small = _big_table(3)
    assert te.split_table(small, 5000) == [small]
    huge = TableData(["A", "B"], [["x", "y" * 3000], ["z", "w"]])
    parts = te.split_table(huge, max_chars=500)
    assert [r for p in parts for r in p.rows] == huge.rows
    assert any(len(p.rows) == 1 and len(p.rows[0][1]) == 3000 for p in parts)


def test_embed_text_has_summary_header_and_key_cells():
    table = TableData(["Item", "2022", "2023"], [["Revenue", "124,300", "142,700"]], title="Table 1: Financial summary")
    text = te.build_embed_text(table, 2, "p2-t1")
    assert "Table 1: Financial summary" in text and "p2-t1" in text and "page 2" in text
    assert "Header: Item | 2022 | 2023" in text
    assert "Revenue: 2022=124,300; 2023=142,700" in text


def test_extract_tables_from_sample_page():
    with pymupdf.open(str(SAMPLE_PDF)) as doc:
        found = te.extract_tables(doc[1])
    assert len(found) == 1
    table, _ = found[0]
    assert table.header == ["Item", "2022", "2023", "Change"]
    assert ["Net profit", "10,050", "13,420", "33.5%"] in table.rows
    assert table.title.startswith("Table 1")


def test_plain_paragraph_is_not_a_table():
    doc = pymupdf.open(stream=text_pdf("Prose sentence. " * 40), filetype="pdf")
    assert te.extract_tables(doc[0]) == []


def test_whitespace_aligned_numeric_table_is_found():
    doc = pymupdf.open()
    page = doc.new_page()
    rows = [["Item", "2022", "2023"], ["Revenue", "1,200", "1,450"], ["Costs", "800", "900"], ["Profit", "400", "550"]]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            page.insert_text((60 + c * 120, 100 + r * 20), cell, fontsize=11)
    found = te.extract_tables(page)
    assert len(found) == 1 and found[0][0].rows[0] == ["Revenue", "1,200", "1,450"]


# ------------------------------------------------------------------ images
def test_decorative_image_filter():
    assert imgproc.decorative_reason(64, 64, 50, 50)  # logo
    assert imgproc.decorative_reason(600, 4, 500, 4)  # thin line
    assert imgproc.decorative_reason(900, 90, 500, 50)  # very wide banner strip
    assert imgproc.decorative_reason(400, 300, 20, 15)  # drawn tiny on the page
    assert imgproc.decorative_reason(900, 560, 450, 280) is None  # a real chart


def test_normalise_png_scales_down_big_images():
    data, w, h = imgproc.normalise_png(png(3200, 1600))
    assert max(w, h) == imgproc.MAX_SIDE_PX and data.startswith(b"\x89PNG")


def test_ocr_missing_is_reported_not_crashed():
    assert imgproc.find_tesseract(r"C:\definitely\not\here\tesseract.exe") is None
    with pytest.raises(imgproc.OcrUnavailable):
        imgproc.ocr_png(png(), None)
    with pytest.raises(imgproc.OcrUnavailable):
        imgproc.ocr_png(png(), "/no/such/tesseract-binary")


def test_vision_reply_parsing_and_offline_description():
    assert imgproc.parse_vision_reply("CHART: Bars of sales. Q3: 48.2") == ("chart", "Bars of sales. Q3: 48.2")
    assert imgproc.parse_vision_reply("image - A photo of a robot arm") == ("image", "A photo of a robot arm")
    assert imgproc.parse_vision_reply("A bar chart showing sales")[0] == "chart"  # no prefix: guessed
    assert imgproc.guess_kind("Figure 1: Score by year", "4.1 4.6 axis")[0:5] == "chart"
    text = imgproc.offline_description(4, 900, 560, "Figure 1: Scores", "4.6 4.3")
    assert "page 4" in text and "Figure 1: Scores" in text and "4.6 4.3" in text


# ------------------------------------------------------------------ parser
def _write(tmp_path, data: bytes):
    path = tmp_path / "x.pdf"
    path.write_bytes(data)
    return path


def test_parse_sample_items_and_ids():
    doc = parse_pdf(SAMPLE_PDF, tesseract_cmd=None)
    assert doc.page_count == 5
    ids = [i.item_id for i in doc.items]
    assert all(re.fullmatch(r"p\d+-[txi]\d+", i) for i in ids)
    tables = [i for i in doc.items if i.content_type == "table"]
    assert [t.item_id for t in tables] == ["p2-t1", "p3-t1", "p4-t1"]
    assert [i.item_id for i in doc.items if i.content_type == "image"] == ["p4-i1"]
    assert doc.skipped_images == 2  # logo and divider line
    chart = next(i for i in doc.items if i.item_id == "p4-i1")
    assert chart.caption.startswith("Figure 1") and chart.image_bytes.startswith(b"\x89PNG")


def test_table_values_are_not_duplicated_into_text_items():
    doc = parse_pdf(SAMPLE_PDF, tesseract_cmd=None)
    texts = " ".join(i.text for i in doc.items if i.content_type == "text")
    assert "13,420" not in texts and "142,700" not in texts and "48,900" not in texts


def test_scanned_page_skipped_with_warning_when_ocr_missing():
    doc = parse_pdf(SAMPLE_PDF, tesseract_cmd=None)
    assert doc.skipped_scanned_pages == [5]
    assert any("Page 5" in w and "Tesseract" in w for w in doc.warnings)
    assert not [i for i in doc.items if i.page_number == 5]


def test_scanned_page_kept_for_vision_model_when_ocr_missing():
    doc = parse_pdf(SAMPLE_PDF, tesseract_cmd=None, keep_scanned_images=True)
    assert [i.item_id for i in doc.items if i.page_number == 5] == ["p5-i1"]
    assert any("vision model" in w for w in doc.warnings)


def test_scanned_page_gets_ocr_text_items(fake_ocr):
    doc = parse_pdf(SAMPLE_PDF, tesseract_cmd="fake-tesseract")
    assert doc.ocr_pages == [5]
    page5 = [i for i in doc.items if i.page_number == 5]
    assert [i.item_id for i in page5] == ["p5-x1"] and "3 lost-time incidents" in page5[0].text
    assert FAKE_PAGE_OCR.startswith("SAFETY")


def test_repeated_image_on_many_pages_is_decoration():
    doc = parse_pdf(_write_tmp(image_pdf(3, same_image=True)))
    assert len([i for i in doc.items if i.content_type == "image"]) == 1


def _write_tmp(data: bytes):
    import tempfile
    from pathlib import Path

    path = Path(tempfile.mkdtemp()) / "t.pdf"
    path.write_bytes(data)
    return path


def test_bad_pdfs_raise_clear_errors(tmp_path):
    with pytest.raises(InvalidPdfError, match="encrypted"):
        parse_pdf(_write(tmp_path, encrypted_pdf()))
    with pytest.raises(InvalidPdfError, match="could not be opened"):
        parse_pdf(_write(tmp_path, b"%PDF-1.4\nthis is not really a pdf at all"))
    with pytest.raises(InvalidPdfError, match="No readable content"):
        parse_pdf(_write(tmp_path, blank_pdf()))


def test_time_limit_stops_parsing_with_message(tmp_path):
    with pytest.raises(InvalidPdfError, match="took longer"):
        parse_pdf(_write(tmp_path, text_pdf()), max_seconds=-1)


def test_image_limit_adds_warning(tmp_path):
    doc = parse_pdf(_write(tmp_path, image_pdf(2, same_image=False)), max_images=1)
    assert len([i for i in doc.items if i.content_type == "image"]) == 1
    assert any("Only the first 1 images" in w for w in doc.warnings)


def test_chunk_text_respects_limit_and_words():
    chunks = chunk_text(["word " * 700, "Short block that is long enough."], limit=300)
    assert all(len(c) <= 300 for c in chunks)
    assert all(not c.endswith("wor") for c in chunks)


def test_table_pdf_roundtrip(tmp_path):
    rows = [["Name", "Qty"], ["Bolt", "1,000"], ["Nut", "2,500"]]
    doc = parse_pdf(_write(tmp_path, table_pdf(rows)))
    table = next(i.table for i in doc.items if i.content_type == "table")
    assert table.header == ["Name", "Qty"] and table.rows == [["Bolt", "1,000"], ["Nut", "2,500"]]
    _ = draw_grid  # imported helper kept for other suites
