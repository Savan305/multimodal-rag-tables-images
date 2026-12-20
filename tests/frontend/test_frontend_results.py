
from contextlib import contextmanager

from frontend.components.results import (
    image_id_from_url,
    parse_markdown_table,
    render_answer,
    render_source,
    source_fields,
)


def test_image_id_from_api_path():
    assert image_id_from_url("/files/images/img-22") == "img-22"


def test_image_id_from_absolute_url():
    assert (
        image_id_from_url(
            "http://localhost:8000/files/images/img-22"
        )
        == "img-22"
    )


def test_image_id_missing():
    assert image_id_from_url("/assets/chart.png") is None
    assert image_id_from_url("") is None
    assert image_id_from_url(None) is None


def test_parse_markdown_table():
    parsed = parse_markdown_table(
        "| Quarter | Usage (MWh) |\n"
        "| --- | ---: |\n"
        "| Q1 | 120 |\n"
        "| Q4 | 210 |"
    )

    assert parsed == (
        ["Quarter", "Usage (MWh)"],
        [["Q1", "120"], ["Q4", "210"]],
    )


def test_parse_markdown_table_with_escaped_newlines():
    parsed = parse_markdown_table(
        "| A | B |\\n| --- | --- |\\n| 1 | 2 |"
    )

    assert parsed == (["A", "B"], [["1", "2"]])


def test_parse_markdown_table_rejects_plain_text():
    assert parse_markdown_table("Just a sentence.") is None
    assert parse_markdown_table("") is None
    assert parse_markdown_table(None) is None


def test_source_fields_use_documented_names():
    fields = source_fields(
        {
            "document_name": "guide.pdf",
            "page_number": 2,
            "content_type": "table",
            "item_id": "tbl-1",
            "snippet": "Quarterly usage",
        }
    )

    assert fields["document_name"] == "guide.pdf"
    assert fields["page_number"] == "2"
    assert fields["type_label"] == "Table"
    assert fields["item_id"] == "tbl-1"


class FakeStreamlit:
    """Minimal stand-in recording what the renderer asked Streamlit to draw."""

    def __init__(self):
        self.markdown_calls = []
        self.writes = []
        self.dataframes = []
        self.images = []
        self.captions = []
        self.warnings = []

    @contextmanager
    def container(self, **kwargs):
        yield

    def markdown(self, value, **kwargs):
        self.markdown_calls.append(str(value))

    def write(self, value):
        self.writes.append(value)

    def dataframe(self, records, **kwargs):
        self.dataframes.append(records)

    def image(self, image, **kwargs):
        self.images.append(image)

    def caption(self, value):
        self.captions.append(value)

    def warning(self, value):
        self.warnings.append(value)


def test_source_rendering_for_text_and_table(monkeypatch):
    import frontend.components.results as results

    fake = FakeStreamlit()
    monkeypatch.setattr(results, "st", fake)

    render_source(
        {
            "document_name": "guide.pdf",
            "page_number": 2,
            "content_type": "text",
            "item_id": "txt-1",
            "snippet": "Evidence excerpt",
        },
        None,
        index=1,
    )

    render_source(
        {
            "document_name": "guide.pdf",
            "page_number": 3,
            "content_type": "table",
            "item_id": "tbl-1",
            "table_markdown": (
                "| A | B |\n"
                "| --- | --- |\n"
                "| 1 | 2 |"
            ),
        },
        None,
        index=2,
    )

    joined = "\n".join(fake.markdown_calls)

    # Text source rendering
    assert "Evidence excerpt" in joined
    assert "guide.pdf" in joined
    assert "Page 2" in joined
    assert "txt-1" in joined

    # HTML table rendering
    assert '<table class="source-table">' in joined
    assert "<th>A</th>" in joined
    assert "<th>B</th>" in joined
    assert '<td class="numeric">1</td>' in joined
    assert '<td class="numeric">2</td>' in joined


def test_source_rendering_retrieves_chart_image(monkeypatch):
    import frontend.components.results as results
    from frontend.services.api_client import MockAPIClient

    class FakeClient:
        def get_image_bytes(self, image_id):
            assert image_id == "demo-chart-001"
            return MockAPIClient().get_image_bytes(image_id)

    fake = FakeStreamlit()
    monkeypatch.setattr(results, "st", fake)

    render_source(
        {
            "document_name": "report.pdf",
            "page_number": 5,
            "content_type": "chart",
            "item_id": "chart-1",
            "snippet": "Quarterly chart",
            "image_url": "/files/images/demo-chart-001",
        },
        FakeClient(),
    )

    assert len(fake.images) == 1
    assert fake.warnings == []


def test_missing_image_shows_warning_not_traceback(monkeypatch):
    import frontend.components.results as results
    from frontend.services.api_client import APIError

    class BrokenClient:
        def get_image_bytes(self, image_id):
            raise APIError("Backend returned HTTP 404.")

    fake = FakeStreamlit()
    monkeypatch.setattr(results, "st", fake)

    render_source(
        {
            "document_name": "report.pdf",
            "page_number": 5,
            "content_type": "image",
            "item_id": "img-9",
            "image_url": "/files/images/missing",
        },
        BrokenClient(),
    )

    assert fake.images == []
    assert any(
        "Unable to display" in warning
        for warning in fake.warnings
    )


def test_not_found_answer_is_clear(monkeypatch):
    import frontend.components.results as results

    fake = FakeStreamlit()
    monkeypatch.setattr(results, "st", fake)

    render_answer(
        {
            "answer": "I could not find this.",
            "found": False,
            "sources": [],
        },
        None,
    )

    assert any(
        "Not found in the documents" in call
        for call in fake.markdown_calls
    )
