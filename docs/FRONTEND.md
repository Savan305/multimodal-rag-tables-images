# Multimodal RAG Frontend

A Streamlit frontend for **Multimodal RAG for Tables and Images**. Users
upload PDFs, ask questions about them, and check every answer against its
sources: text excerpts, extracted tables rendered as real tables, and chart
or image citations retrieved from the backend.

The frontend is developed independently of the FastAPI backend. It never
imports backend code and communicates over HTTP only.

## Extracting this package

Extract `part-frontend.zip` **in the project root**, next to `README.md` and
`.gitignore`. Do not extract it inside an existing `frontend` folder, or the
result is a nested `frontend/frontend` layout and the imports will not work.

Correct layout after extraction:

```text
multimodal-rag-tables-images/
  README.md
  .gitignore
  RUN_FRONTEND.md
  requirements-frontend.txt
  docs/
    FRONTEND.md
  frontend/
    app.py
    components/
      upload.py
      chat.py
      results.py
    services/
      api_client.py
  tests/
    frontend/
      test_frontend_*.py
```

## Architecture

| File | Responsibility |
| --- | --- |
| `frontend/app.py` | Page shell, visual design, sidebar, connection status, document library, search scope |
| `frontend/components/upload.py` | PDF selection, validation, upload progress and per-file results |
| `frontend/components/chat.py` | Conversation history, empty state, suggested questions, question input |
| `frontend/components/results.py` | Answer and not-found states, source cards for text, table, chart and image |
| `frontend/services/api_client.py` | `APIClient` for the fixed HTTP contract and `MockAPIClient` for Demo Mode |

`APIClient` and `MockAPIClient` expose identical methods: `health()`,
`upload_document()`, `list_documents()`, `ask()` and `get_image_bytes()`.

## Interface

- **Sidebar:** project title, Demo Mode toggle, backend health and active
  provider information, multi-PDF uploader with per-file validation,
  document library, search-scope selector and Clear chat.
- **Main area:** workspace summary, an empty state with starting
  questions, then the conversation.
- **Answers:** labelled answer text, followed by numbered evidence cards.
  Each card states the document name, page number, content type and item ID.
  Tables render as real tables, images and charts are fetched through the
  API and displayed, and text sources show the exact excerpt.
- **Not found:** a distinct state explaining that the documents do not
  contain a supported answer, with a suggestion to rephrase or check the
  selected document.
- **Offline mode:** when the backend reports `llm=offline`, a warning in the
  sidebar and above the conversation states that answers are document
  excerpts rather than AI-generated responses.

Design rules: warm off-white background, charcoal text, deep teal and bronze
accents, rectangular buttons, no gradients, no emoji icons, no invented
metrics or claims. Every number on screen comes from the backend response or
the document list.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `BACKEND_URL` | `http://127.0.0.1:8000` | FastAPI base URL |
| `MAX_UPLOAD_MB` | `20` | Maximum size of one PDF, in megabytes |

Values are read from the process environment. A local `.env` file in the
working directory is loaded only if it already exists. This package does not
create or modify `.env.example`.

## API contract used

No endpoint names or response fields were invented or changed.

| Route | Use |
| --- | --- |
| `GET /health` | Backend status and active providers |
| `POST /upload` | Multipart upload, field name `file`, PDF only |
| `GET /documents` | Uploaded document information |
| `POST /ask` | JSON `question` and optional `document_id`; returns `answer`, `found`, `sources` |
| `GET /files/images/{image_id}` | Image bytes for a chart or image source |

Each source is rendered from `document_name`, `page_number`, `content_type`
and `item_id`, plus `snippet` for text, `table_markdown` for tables and
`image_url` for images and charts. The document list is read as a list, or
an object containing a `documents` list; entries need the `document_id` used
by `/ask`, and `document_name` is the visible label when present.

Assumption: the complete response schemas from the original project
specification were not included with this frontend package, so the fields
above, taken from the specification text, are treated as the contract. If
the backend returns additional fields they are ignored, except that
`status`, `page_count` and `chunk_count` on a document, and provider fields
on `/health`, are displayed when present.

## Demo Mode

Demo Mode is on by default so the interface can be shown before the backend
is running. It uses a built-in sample report,
`annual_energy_report.pdf`, with one text source, one table source and one
chart source, plus a deterministic not-found response. The chart image is
generated locally with Pillow; no external image file or network access is
needed.

Demo Mode is labelled honestly in the sidebar: files added in Demo Mode are
listed but not parsed, and sample answers always cite the sample report.
Turn Demo Mode off to connect to the FastAPI backend. Switching mode clears
the conversation, because sources from one mode cannot be retrieved by the
other.

## Validation and failure behaviour

Before upload, each file is checked for a `.pdf` extension, a `%PDF` header,
non-empty content and size within `MAX_UPLOAD_MB`. Invalid files are marked
in the sidebar and are not sent. Questions must be non-empty and are limited
to 2000 characters.

Connection failures, timeouts, HTTP errors, invalid JSON, missing answer
fields and missing images are converted into short user-facing messages.
Stack traces are never shown in the interface. A health check fails fast,
while uploads and questions get a longer timeout because document processing
and answer generation can legitimately take time.

## Tests

```powershell
python -m pytest tests/frontend -v
```

The suite covers PDF validation, the exact HTTP contract against a tiny
local HTTP server (routes, multipart field, JSON body), HTTP error,
connection, timeout and invalid-JSON handling, the mock client including
table, chart and not-found responses, Markdown table parsing, source
rendering for text, table, chart and missing images, document and provider
normalisation, and Streamlit `AppTest` startup in Demo Mode including
clicking a suggested question and the not-found state.
