from io import BytesIO

import pytest
from PIL import Image

from frontend.services.api_client import APIError, MockAPIClient


def test_mock_client_has_multimodal_sources_and_not_found():
    client = MockAPIClient()
    assert client.health()["status"] == "healthy"

    documents = client.list_documents()["documents"]
    assert documents[0]["document_name"] == "annual_energy_report.pdf"

    uploaded = client.upload_document("sample.pdf", b"%PDF-demo")
    assert uploaded["document_id"]
    assert len(client.list_documents()["documents"]) == 2

    result = client.ask("Summarize the report")
    assert result["found"] is True
    assert {source["content_type"] for source in result["sources"]} == {
        "text",
        "table",
        "chart",
    }
    for source in result["sources"]:
        assert source["document_name"]
        assert source["page_number"]
        assert source["item_id"]

    assert client.ask("unknown value")["found"] is False
    assert client.ask("What salary is mentioned?")["found"] is False

    image = Image.open(BytesIO(client.get_image_bytes("demo-chart-001")))
    assert image.size == (1200, 680)
    with pytest.raises(APIError):
        client.get_image_bytes("missing")


def test_mock_table_and_chart_questions_lead_with_that_source():
    client = MockAPIClient()
    assert client.ask("Show the table")["sources"][0]["content_type"] == "table"
    assert client.ask("What does the chart show?")["sources"][0]["content_type"] == "chart"


def test_mock_rejects_blank_question_and_empty_upload():
    with pytest.raises(APIError, match="Enter a question"):
        MockAPIClient().ask("   ")
    with pytest.raises(APIError, match="empty"):
        MockAPIClient().upload_document("sample.pdf", b"")
