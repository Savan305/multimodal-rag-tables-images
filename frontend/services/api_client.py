"""HTTP client for the fixed Multimodal RAG API, plus a local demo client.

The frontend never imports backend code. ``APIClient`` talks to the FastAPI
service over HTTP only, and ``MockAPIClient`` exposes exactly the same public
methods so the interface can be demonstrated and tested without a backend.
"""

from __future__ import annotations

import io
import os
from typing import Any
from urllib.parse import quote

import requests
from PIL import Image, ImageDraw, ImageFont


class APIError(RuntimeError):
    """A safe, user-displayable API failure. Never contains a stack trace."""


def _safe_detail(payload: Any) -> str:
    """Extract a short human message from a FastAPI style error payload."""
    if not isinstance(payload, dict):
        return ""
    detail = payload.get("detail", payload.get("message", ""))
    if isinstance(detail, list):
        parts = []
        for item in detail:
            if isinstance(item, dict) and item.get("msg"):
                parts.append(str(item["msg"]))
            elif item:
                parts.append(str(item))
        detail = "; ".join(parts)
    elif isinstance(detail, dict):
        detail = detail.get("message") or detail.get("msg") or ""
    return str(detail).strip()[:300]


class APIClient:
    """Client for the fixed backend contract.

    Routes used, and no others:
        GET  /health
        POST /upload                    multipart, field name ``file``
        GET  /documents
        POST /ask                       JSON ``question``, optional ``document_id``
        GET  /files/images/{image_id}
    """

    def __init__(self, base_url: str | None = None, timeout: float = 60.0):
        configured = base_url or os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
        self.base_url = str(configured).strip().rstrip("/") or "http://127.0.0.1:8000"
        self.timeout = max(float(timeout), 1.0)
        self.session = requests.Session()

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        # A health check must fail fast; an upload or an LLM answer may
        # legitimately take much longer, so it gets the full timeout.
        if "timeout" not in kwargs:
            kwargs["timeout"] = min(8.0, self.timeout) if path == "/health" else self.timeout
        try:
            response = self.session.request(
                method, f"{self.base_url}{path}", **kwargs
            )
            response.raise_for_status()
            return response
        except requests.Timeout as exc:
            raise APIError("The backend request timed out. Please try again.") from exc
        except requests.ConnectionError as exc:
            raise APIError(
                "Cannot connect to the backend. Check that the FastAPI server is running."
            ) from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            detail = ""
            if exc.response is not None:
                try:
                    detail = _safe_detail(exc.response.json())
                except (ValueError, requests.RequestException):
                    detail = ""
            raise APIError(detail or f"Backend returned HTTP {status}.") from exc
        except requests.RequestException as exc:
            raise APIError("A network error occurred while contacting the backend.") from exc

    @staticmethod
    def _json(response: requests.Response) -> dict[str, Any] | list[Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise APIError("The backend returned invalid JSON.") from exc
        if not isinstance(payload, (dict, list)):
            raise APIError("The backend returned an unexpected JSON response.")
        return payload

    def health(self) -> dict[str, Any]:
        payload = self._json(self._request("GET", "/health"))
        if not isinstance(payload, dict):
            raise APIError("The backend health response must be a JSON object.")
        return payload

    def upload_document(self, file_name: str, file_bytes: bytes) -> dict[str, Any]:
        if not file_bytes:
            raise APIError("The selected file is empty.")
        response = self._request(
            "POST",
            "/upload",
            files={"file": (file_name, file_bytes, "application/pdf")},
        )
        payload = self._json(response)
        if not isinstance(payload, dict):
            raise APIError("The upload response must be a JSON object.")
        return payload

    def list_documents(self) -> dict[str, Any] | list[Any]:
        return self._json(self._request("GET", "/documents"))

    def ask(self, question: str, document_id: str | None = None) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise APIError("Enter a question before submitting.")
        body: dict[str, Any] = {"question": question.strip()}
        if document_id:
            body["document_id"] = document_id
        payload = self._json(self._request("POST", "/ask", json=body))
        if not isinstance(payload, dict):
            raise APIError("The answer response must be a JSON object.")
        if not all(key in payload for key in ("answer", "found", "sources")):
            raise APIError("The backend answer response is missing required fields.")
        if not isinstance(payload["sources"], list):
            raise APIError("The backend sources field must be a list.")
        return payload

    def get_image_bytes(self, image_id: str) -> bytes:
        if not str(image_id).strip():
            raise APIError("The requested image is unavailable.")
        response = self._request(
            "GET", f"/files/images/{quote(str(image_id), safe='')}"
        )
        if not response.content:
            raise APIError("The requested image was empty or unavailable.")
        return response.content


class MockAPIClient:
    """Deterministic demo data with the same public methods as ``APIClient``.

    Demo Mode is honest about what it is: the sample report below is built in,
    uploaded files are listed but never parsed, and every answer says it came
    from the sample document.
    """

    SAMPLE_DOCUMENT_ID = "demo-annual-energy-report"
    SAMPLE_IMAGE_ID = "demo-chart-001"

    def __init__(self) -> None:
        self._documents: list[dict[str, Any]] = [
            {
                "document_id": self.SAMPLE_DOCUMENT_ID,
                "document_name": "annual_energy_report.pdf",
                "status": "sample",
                "page_count": 5,
            }
        ]
        self._images = {self.SAMPLE_IMAGE_ID: self._make_demo_image()}
        self._upload_counter = 0

    @staticmethod
    def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
        # Pillow ships a scalable default font, so no external font file and
        # no network fetch is needed to draw a clean demo chart.
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # very old Pillow
            return ImageFont.load_default()

    @classmethod
    def _make_demo_image(cls) -> bytes:
        width, height = 1200, 680
        image = Image.new("RGB", (width, height), "#FFFFFF")
        draw = ImageDraw.Draw(image)
        ink = "#1C2420"
        muted = "#5B6660"
        grid = "#E3E7E1"
        teal = "#0F4C4C"
        bronze = "#B7791F"

        draw.rectangle((0, 0, width, 8), fill=bronze)
        draw.text((64, 48), "Quarterly energy consumption", fill=ink, font=cls._font(38))
        draw.text(
            (64, 102),
            "Sample chart from annual_energy_report.pdf, page 5",
            fill=muted,
            font=cls._font(24),
        )

        values = [120, 168, 145, 210]
        labels = ["Q1", "Q2", "Q3", "Q4"]
        left, right, top, baseline = 110, 1120, 190, 560
        max_value = 240
        for tick in range(0, max_value + 1, 60):
            y = baseline - (tick / max_value) * (baseline - top)
            draw.line((left, y, right, y), fill=grid, width=2)
            draw.text((48, y - 13), str(tick), fill=muted, font=cls._font(22))
        draw.line((left, baseline, right, baseline), fill="#9AA39C", width=3)
        draw.text((48, top - 44), "MWh", fill=muted, font=cls._font(22))

        slot = (right - left) / len(values)
        bar_width = 150
        for index, (value, label) in enumerate(zip(values, labels)):
            centre = left + slot * index + slot / 2
            x0, x1 = centre - bar_width / 2, centre + bar_width / 2
            y0 = baseline - (value / max_value) * (baseline - top)
            colour = bronze if value == max(values) else teal
            draw.rectangle((x0, y0, x1, baseline), fill=colour)
            value_text = str(value)
            text_width = draw.textlength(value_text, font=cls._font(28))
            draw.text(
                (centre - text_width / 2, y0 - 42),
                value_text,
                fill=ink,
                font=cls._font(28),
            )
            label_width = draw.textlength(label, font=cls._font(26))
            draw.text(
                (centre - label_width / 2, baseline + 20),
                label,
                fill=muted,
                font=cls._font(26),
            )

        draw.text(
            (64, height - 48),
            "Demo data generated locally with Pillow. Not a real measurement.",
            fill=muted,
            font=cls._font(21),
        )
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()

    def health(self) -> dict[str, Any]:
        return {
            "status": "healthy",
            "llm": "demo",
            "active_providers": ["Demo provider"],
        }

    def upload_document(self, file_name: str, file_bytes: bytes) -> dict[str, Any]:
        if not file_bytes:
            raise APIError("The selected file is empty.")
        self._upload_counter += 1
        document = {
            "document_id": f"demo-upload-{self._upload_counter}",
            "document_name": file_name,
            "status": "listed in demo mode",
        }
        self._documents.append(document)
        return dict(document)

    def list_documents(self) -> dict[str, Any]:
        return {"documents": [dict(item) for item in self._documents]}

    def ask(self, question: str, document_id: str | None = None) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise APIError("Enter a question before submitting.")
        lowered = question.strip().lower()
        if any(
            term in lowered
            for term in ("unknown", "not in", "not found", "unavailable", "salary", "weather")
        ):
            return {
                "answer": "I could not find this information in the uploaded documents.",
                "found": False,
                "sources": [],
            }

        text_source = {
            "document_name": "annual_energy_report.pdf",
            "page_number": 3,
            "content_type": "text",
            "item_id": "txt-003",
            "snippet": (
                "Energy consumption increased across the reporting period, "
                "with the highest recorded value in Q4."
            ),
        }
        table_source = {
            "document_name": "annual_energy_report.pdf",
            "page_number": 4,
            "content_type": "table",
            "item_id": "tbl-001",
            "snippet": "Quarterly energy usage",
            "table_markdown": (
                "| Quarter | Usage (MWh) | Change |\n"
                "| --- | ---: | --- |\n"
                "| Q1 | 120 | Baseline |\n"
                "| Q2 | 168 | +48 |\n"
                "| Q3 | 145 | -23 |\n"
                "| Q4 | 210 | +65 |"
            ),
        }
        chart_source = {
            "document_name": "annual_energy_report.pdf",
            "page_number": 5,
            "content_type": "chart",
            "item_id": "img-001",
            "snippet": "Quarterly energy consumption chart",
            "image_url": f"/files/images/{self.SAMPLE_IMAGE_ID}",
        }

        if "table" in lowered:
            sources = [table_source, text_source]
            answer = (
                "The table on page 4 reports usage of 120 MWh in Q1, 168 MWh in Q2, "
                "145 MWh in Q3 and 210 MWh in Q4. Q4 is the highest quarter."
            )
        elif any(term in lowered for term in ("chart", "graph", "image", "figure", "visual")):
            sources = [chart_source, text_source]
            answer = (
                "The chart on page 5 shows the same pattern as the text on page 3: "
                "usage rises overall and reaches its highest value in Q4."
            )
        else:
            sources = [text_source, table_source, chart_source]
            answer = (
                "The sample report shows a steady rise in energy consumption, "
                "reaching its highest value in Q4 at 210 MWh. The text, table and "
                "chart sources below show where that answer came from."
            )
        return {"answer": answer, "found": True, "sources": sources}

    def get_image_bytes(self, image_id: str) -> bytes:
        try:
            return self._images[str(image_id)]
        except KeyError as exc:
            raise APIError("The requested demonstration image was not found.") from exc
