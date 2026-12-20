"""Generate the sample PDF used by the evaluation and the smoke test.

The numbers are INVENTED (fictional company) and known exactly, so the 20
questions in evaluation/questions.json have trustworthy ground truth.

The PDF has 5 pages:
  1  text (company facts) + a tiny logo and a thin divider line (decorative images)
  2  Table 1 - financial summary (ruled table)
  3  Table 2 - regional sales (ruled table)
  4  Table 3 - product lines + Figure 1, a bar chart image (known values)
  5  an image-only "scanned" page (text drawn into a picture; needs OCR)

Needs only PyMuPDF and Pillow (both are already in requirements-backend.txt).
Run:  python evaluation/generate_sample_pdf.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

OUTPUT = Path(__file__).resolve().parent.parent / "sample_documents" / "acme_annual_report_sample.pdf"
PAGE_W, PAGE_H = 595, 842
MARGIN = 50

# ----------------------------------------------------------------------------
# The data (ground truth). Keep in sync with evaluation/questions.json.
# ----------------------------------------------------------------------------
TABLE_1 = {
    "title": "Table 1: Financial summary (USD thousands)",
    "header": ["Item", "2022", "2023", "Change"],
    "rows": [
        ["Revenue", "124,300", "142,700", "14.8%"],
        ["Cost of sales", "79,550", "90,880", "14.2%"],
        ["Gross profit", "44,750", "51,820", "15.8%"],
        ["Operating expenses", "31,200", "34,100", "9.3%"],
        ["Net profit", "10,050", "13,420", "33.5%"],
    ],
    "widths": [180, 100, 100, 100],
}
TABLE_2 = {
    "title": "Table 2: Regional sales in 2023 (USD million)",
    "header": ["Region", "Q1", "Q2", "Q3", "Q4", "Total"],
    "rows": [
        ["North", "8.4", "9.1", "9.8", "11.2", "38.5"],
        ["South", "6.2", "6.9", "7.4", "8.0", "28.5"],
        ["East", "7.1", "7.6", "8.3", "9.5", "32.5"],
        ["West", "9.0", "10.2", "11.1", "12.9", "43.2"],
        ["Total", "30.7", "33.8", "36.6", "41.6", "142.7"],
    ],
    "widths": [110, 80, 80, 80, 80, 80],
}
TABLE_3 = {
    "title": "Table 3: Product line performance in 2023",
    "header": ["Product line", "Units sold", "Average price (USD)", "Gross margin"],
    "rows": [
        ["Servo Drive", "12,400", "1,150", "38%"],
        ["Sensor Pack", "48,900", "210", "44%"],
        ["Controller Board", "21,300", "465", "31%"],
        ["Power Supply", "9,800", "780", "27%"],
        ["Cable Kit", "36,500", "95", "22%"],
    ],
    "widths": [150, 100, 130, 100],
}
CHART = {
    "title": "Customer satisfaction score (out of 5)",
    "caption": "Figure 1: Customer satisfaction score by year (out of 5)",
    "labels": ["2019", "2020", "2021", "2022", "2023"],
    "values": [3.8, 4.0, 4.1, 4.3, 4.6],
}
SCANNED_LINES = [
    "SAFETY REPORT 2023",
    "",
    "During 2023 the company recorded 3 lost-time incidents,",
    "down from 5 lost-time incidents in 2022.",
    "No fatalities were recorded. All incidents were reviewed",
    "by the safety committee and corrective actions were closed.",
]


def _font(size: int) -> ImageFont.ImageFont:
    """Pillow's built-in scalable font: works on every OS, nothing to install."""
    return ImageFont.load_default(size=size)


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def make_logo() -> bytes:
    """64x64 logo: a decorative image the backend must skip."""
    image = Image.new("RGB", (64, 64), (20, 90, 160))
    ImageDraw.Draw(image).text((18, 14), "A", fill="white", font=_font(36))
    return _png(image)


def make_divider() -> bytes:
    """Thin grey line image: also decorative."""
    return _png(Image.new("RGB", (600, 4), (150, 150, 150)))


def make_chart() -> bytes:
    """Bar chart with the value printed above every bar."""
    width, height = 900, 560
    left, right, top, bottom = 90, 40, 90, 80
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((width // 2 - 300, 25), CHART["title"], fill="black", font=_font(30))
    plot_h = height - top - bottom
    plot_w = width - left - right
    draw.line([(left, top), (left, top + plot_h), (left + plot_w, top + plot_h)], fill="black", width=2)
    for tick in range(0, 6):
        y = top + plot_h - tick * plot_h / 5
        draw.line([(left - 6, y), (left, y)], fill="black", width=2)
        draw.text((left - 40, y - 12), str(tick), fill="black", font=_font(22))
    slot = plot_w / len(CHART["values"])
    for index, (label, value) in enumerate(zip(CHART["labels"], CHART["values"])):
        x0 = left + index * slot + slot * 0.2
        x1 = left + (index + 1) * slot - slot * 0.2
        y0 = top + plot_h - value / 5 * plot_h
        draw.rectangle([x0, y0, x1, top + plot_h], fill=(40, 120, 200))
        draw.text((x0 + 18, y0 - 34), f"{value:.1f}", fill="black", font=_font(28))
        draw.text((x0 + 12, top + plot_h + 14), label, fill="black", font=_font(26))
    return _png(image)


def make_scanned_page_image() -> bytes:
    """A page of text drawn into a picture, like a scan (no real text in the PDF)."""
    image = Image.new("RGB", (1240, 1754), "white")  # A4 at 150 dpi
    draw = ImageDraw.Draw(image)
    y = 180
    for line in SCANNED_LINES:
        draw.text((120, y), line, fill="black", font=_font(40))
        y += 80
    return _png(image)


def draw_table(page: pymupdf.Page, spec: dict, top: float) -> float:
    """Draw a ruled table (grid lines + text). Returns the y position below it."""
    row_h = 26
    y = top
    for r_index, row in enumerate([spec["header"]] + spec["rows"]):
        x = MARGIN
        for width, cell in zip(spec["widths"], row):
            rect = pymupdf.Rect(x, y, x + width, y + row_h)
            fill = (0.88, 0.92, 0.97) if r_index == 0 else None
            page.draw_rect(rect, color=(0, 0, 0), fill=fill, width=0.8)
            page.insert_text((x + 6, y + 17), cell, fontsize=10.5, fontname="hebo" if r_index == 0 else "helv")
            x += width
        y += row_h
    return y


def build(path: Path = OUTPUT) -> Path:
    doc = pymupdf.open()

    # ---- page 1: text + decorative images ----
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_image(pymupdf.Rect(PAGE_W - MARGIN - 50, 40, PAGE_W - MARGIN, 90), stream=make_logo())
    page.insert_text((MARGIN, 80), "Acme Robotics Ltd. - Annual Report 2023", fontsize=20, fontname="hebo")
    page.insert_text((MARGIN, 100), "SAMPLE DOCUMENT: all names and figures are fictional.", fontsize=10, fontname="heit")
    page.insert_image(pymupdf.Rect(MARGIN, 112, PAGE_W - MARGIN, 116), stream=make_divider())
    body = (
        "About the company\n"
        "Acme Robotics Ltd. was founded in 1998 and designs industrial servo drives, sensors and "
        "controller boards. The company employs 1,250 people across 8 offices worldwide. Its "
        "headquarters are in Pune, India.\n\n"
        "Strategy\n"
        "In 2023 the company focused on raising gross margin and growing its sensor business. "
        "Management expects steady growth in 2024 and plans to open a service centre in Chennai.\n\n"
        "How to read this report\n"
        "Financial figures are in USD thousands unless stated otherwise. Regional sales are in "
        "USD million. The next pages contain the financial summary, regional sales, product "
        "performance, a customer satisfaction chart and a safety report."
    )
    page.insert_textbox(pymupdf.Rect(MARGIN, 140, PAGE_W - MARGIN, 600), body, fontsize=11.5, fontname="helv")

    # ---- page 2: Table 1 ----
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_text((MARGIN, 70), "Financial summary", fontsize=18, fontname="hebo")
    page.insert_textbox(
        pymupdf.Rect(MARGIN, 85, PAGE_W - MARGIN, 150),
        "The table below compares the company's results for 2022 and 2023. "
        "All amounts are in USD thousands.", fontsize=11, fontname="helv")
    page.insert_text((MARGIN, 175), TABLE_1["title"], fontsize=11, fontname="hebo")
    draw_table(page, TABLE_1, 185)

    # ---- page 3: Table 2 ----
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_text((MARGIN, 70), "Sales by region", fontsize=18, fontname="hebo")
    page.insert_textbox(
        pymupdf.Rect(MARGIN, 85, PAGE_W - MARGIN, 150),
        "Sales were reported for four regions. Figures are in USD million and "
        "are split by quarter.", fontsize=11, fontname="helv")
    page.insert_text((MARGIN, 175), TABLE_2["title"], fontsize=11, fontname="hebo")
    draw_table(page, TABLE_2, 185)

    # ---- page 4: Table 3 + chart ----
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_text((MARGIN, 70), "Products and customers", fontsize=18, fontname="hebo")
    page.insert_text((MARGIN, 105), TABLE_3["title"], fontsize=11, fontname="hebo")
    bottom = draw_table(page, TABLE_3, 115)
    page.insert_image(pymupdf.Rect(MARGIN, bottom + 40, MARGIN + 450, bottom + 40 + 280), stream=make_chart())
    page.insert_text((MARGIN, bottom + 340), CHART["caption"], fontsize=10.5, fontname="heit")

    # ---- page 5: image-only page (needs OCR) ----
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_image(page.rect, stream=make_scanned_page_image())

    doc.set_metadata({"title": "Acme Robotics Annual Report 2023 (sample)", "author": "Sample generator"})
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path), deflate=True)
    doc.close()
    return path


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT
    print(f"Wrote {build(target)}")
