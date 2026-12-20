
"""Answer and multimodal source rendering.

Every answer is shown with the evidence behind it. A source card always
states the document name, page number, content type and item ID, then renders
the actual content: a text excerpt, a real table, or the retrieved image.
"""

from __future__ import annotations

import html
import re
from io import BytesIO
from urllib.parse import unquote, urlparse

try:
    import streamlit as st
except ModuleNotFoundError:  # allows helper tests in minimal environments
    st = None  # type: ignore[assignment]

from PIL import Image

from frontend.services.api_client import APIError

_TYPE_LABELS = {
    "text": "Text",
    "table": "Table",
    "image": "Image",
    "chart": "Chart",
    "figure": "Figure",
}


def image_id_from_url(image_url: str | None) -> str | None:
    """Return the image ID from a ``/files/images/{image_id}`` URL or path."""
    if not image_url:
        return None

    path = urlparse(str(image_url)).path.rstrip("/")
    marker = "/files/images/"

    if marker in path:
        candidate = path.split(marker, 1)[1].strip("/")
        return unquote(candidate) if candidate else None

    return None


# Backwards compatible private name used by the earlier test suite.
_image_id = image_id_from_url


def parse_markdown_table(
    markdown: str | None,
) -> tuple[list[str], list[list[str]]] | None:
    """Parse a GitHub style Markdown table into headers and rows.

    Returns None when the text is not a recognisable table, so the caller
    can fall back to rendering the Markdown itself instead of losing content.
    """
    if not markdown:
        return None

    text = str(markdown).strip()

    if "\\n" in text and "\n" not in text:
        text = text.replace("\\n", "\n")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    table_lines = [line for line in lines if "|" in line]

    if len(table_lines) < 2:
        return None

    def cells(line: str) -> list[str]:
        stripped = line.strip().strip("|")
        return [cell.strip().strip("*`") for cell in stripped.split("|")]

    headers = cells(table_lines[0])
    separator = cells(table_lines[1])

    if not headers or len(separator) != len(headers):
        return None

    if not all(
        re.fullmatch(r":?-{2,}:?", cell.replace(" ", ""))
        for cell in separator
    ):
        return None

    rows: list[list[str]] = []

    for line in table_lines[2:]:
        row = cells(line)

        if len(row) < len(headers):
            row = row + [""] * (len(headers) - len(row))

        rows.append(row[:len(headers)])

    if not rows:
        return None

    return headers, rows


def table_html(headers: list[str], rows: list[list[str]]) -> str:
    """Render parsed table data as a styled HTML table.

    A hand-built table is used instead of st.dataframe on purpose:
    the dataframe canvas follows the viewer's Streamlit theme, so in dark
    theme it renders as a black grid inside this light design. An HTML table
    keeps the same colours for every viewer and is still a real, readable table.
    """

    def cell(tag: str, value: str) -> str:
        text = str(value).strip()
        numeric = bool(
            re.fullmatch(r"[+-]?[0-9][0-9,]*\.?[0-9]*%?", text)
        )
        css = ' class="numeric"' if numeric else ""

        return f"<{tag}{css}>{html.escape(text)}</{tag}>"

    head = "".join(cell("th", header) for header in headers)

    body = "".join(
        "<tr>" + "".join(cell("td", value) for value in row) + "</tr>"
        for row in rows
    )

    return (
        '<div class="table-wrap"><table class="source-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody>"
        "</table></div>"
    )


def source_fields(source: dict) -> dict[str, str]:
    """Normalise the documented source fields for display."""
    if not isinstance(source, dict):
        source = {}

    content_type = str(
        source.get("content_type") or source.get("type") or "text"
    ).lower()

    page = source.get("page_number", source.get("page", ""))

    return {
        "document_name": str(
            source.get("document_name")
            or source.get("document")
            or "Unknown document"
        ),
        "page_number": str(page) if page not in ("", None) else "Not reported",
        "content_type": content_type,
        "type_label": _TYPE_LABELS.get(
            content_type,
            content_type.title() or "Text",
        ),
        "item_id": str(
            source.get("item_id") or source.get("id") or "Not reported"
        ),
        "snippet": str(
            source.get("snippet") or source.get("text") or ""
        ).strip(),
    }


def _source_header(index: int, fields: dict[str, str]) -> None:
    """Render source metadata."""
    st.markdown(
        f"""
        <div class="source-head">
          <span class="source-index">Source {index:02d}</span>
          <span class="source-type source-type-{html.escape(fields['content_type'])}">
            {html.escape(fields['type_label'])}
          </span>
        </div>
        <div class="source-meta">
          <span><strong>{html.escape(fields['document_name'])}</strong></span>
          <span>Page {html.escape(fields['page_number'])}</span>
          <span>Item <code>{html.escape(fields['item_id'])}</code></span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_source(source: dict, client, index: int = 1) -> None:
    """Render one citation as a card with its real content."""
    if not isinstance(source, dict):
        return

    fields = source_fields(source)

    with st.container(border=True):
        _source_header(index, fields)

        content_type = fields["content_type"]

        # Table source
        if content_type == "table":
            table_markdown = (
                source.get("table_markdown")
                or source.get("markdown")
                or ""
            )

            parsed = parse_markdown_table(str(table_markdown))

            if parsed is not None:
                headers, rows = parsed

                st.markdown(
                    table_html(headers, rows),
                    unsafe_allow_html=True,
                )

            elif table_markdown:
                st.markdown(str(table_markdown))

            elif fields["snippet"]:
                st.write(fields["snippet"])

            else:
                st.caption(
                    "The table content was not returned by the backend."
                )

            if fields["snippet"] and parsed is not None:
                st.caption(fields["snippet"])

        # Image, chart and figure sources
        elif content_type in {"image", "chart", "figure"}:
            image_id = (
                image_id_from_url(source.get("image_url"))
                or source.get("image_id")
            )

            if image_id and client is not None:
                try:
                    raw = client.get_image_bytes(str(image_id))
                    image = Image.open(BytesIO(raw))
                    image.load()

                    st.image(
                        image,
                        caption=fields["snippet"] or fields["item_id"],
                        use_container_width=True,
                    )

                except (APIError, OSError, ValueError) as exc:
                    st.warning(
                        f"Unable to display this source image. {exc}"
                    )

            else:
                st.warning(
                    "This source image could not be retrieved."
                )

                if fields["snippet"]:
                    st.caption(fields["snippet"])

        # Text source
        else:
            if fields["snippet"]:
                st.markdown(
                    f'<div class="source-quote">'
                    f'{html.escape(fields["snippet"])}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.caption(
                    "No text excerpt was returned for this source."
                )


def render_sources(sources: list, client) -> None:
    """Render all valid source citations."""
    valid = [
        source
        for source in sources
        if isinstance(source, dict)
    ]

    if not valid:
        st.caption(
            "No source citations were returned for this answer."
        )
        return

    noun = "source" if len(valid) == 1 else "sources"

    st.markdown(
        f'<div class="sources-title">'
        f'Evidence <span>{len(valid)} {noun}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    for position, source in enumerate(valid, start=1):
        render_source(source, client, index=position)


def render_answer(result: dict, client) -> None:
    """Render an answer, or a clear not-found state, with its sources."""
    if not isinstance(result, dict):
        st.error(
            "The backend returned an unreadable answer."
        )
        return

    answer = str(result.get("answer") or "").strip()

    sources = (
        result.get("sources")
        if isinstance(result.get("sources"), list)
        else []
    )

    if not result.get("found", False):
        st.markdown(
            """
            <div class="not-found">
              <div class="not-found-title">Not found in the documents</div>
              <p>The uploaded documents do not contain a supported answer to
              this question. Try rephrasing it, or check that the correct
              document is selected in the sidebar.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if answer:
            st.write(answer)

        if sources:
            render_sources(sources, client)

        return

    st.markdown(
        '<div class="answer-label">Answer</div>',
        unsafe_allow_html=True,
    )

    if answer:
        st.markdown(answer)
    else:
        st.write(
            "The backend reported an answer but returned no answer text."
        )

    render_sources(sources, client)
