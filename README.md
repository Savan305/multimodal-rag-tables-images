# Multimodal RAG for Tables and Images

Ask questions about PDFs that contain **tables, charts and images** (annual reports, manuals) and get an answer together with
the **document name and the exact page, table or figure** it came from. If the answer is not in the documents, the system says
*"I couldn't find this in your documents."* and does not invent anything.

This repository has two parts that talk only over HTTP: the **backend** (FastAPI, this part) and the **frontend** (Streamlit, built by a teammate).

## What the evaluation shows (read this before believing any claim)

The sample report (`sample_documents/`) and 20 questions (`evaluation/questions.json`) were run through a plain-text RAG baseline
and through the multimodal pipeline, **in offline mode (no language model)**. The full, auto-generated numbers are in
[`evaluation/results/report.md`](evaluation/results/report.md). In the run shipped with this repo:

| | text-only baseline | multimodal |
| --- | --- | --- |
| all 20 questions, correct behaviour | 15/20 | 17/20 |
| chart and scanned-page questions (4) | 0/4 | 4/4 |
| table questions (10) | 10/10 | 8/10 |
| not-in-document questions (3) | 3/3 | 3/3 |
| first source on the right page AND of the right kind (17 answerable) | 2/17 | 13/17 |

What this does and does not mean:

* **Supported:** a text-only pipeline cannot see charts or scanned pages at all, and it cannot report *which table* it used. The multimodal pipeline finds them (charts through OCR text and captions in offline mode) and returns the table Markdown / image link as the source.
* **NOT supported by this run:** the story "plain-text RAG failed on tables, so I kept tables whole". In offline mode the baseline did *not* fail on tables (10/10), because offline its "answer" is the whole retrieved text chunk, which contains the number. The multimodal offline answer shows only the matching rows and missed two table questions (a "combined / total" wording and a "which is highest" comparison). Whether flattened table text confuses a real LLM (columns lost, numbers on separate lines) can only be measured with a real LLM, which was **not** run. Run `python evaluation/run_evaluation.py --llm-provider ollama --embedding-provider ollama` (or `gemini`) to find out on your own machine, and update this section with what you see.
* One small synthetic document and 20 questions is a demonstration, not a benchmark.

## Architecture

```text
                        PDF upload                                   question
                            |                                            |
                  POST /upload (validate: .pdf, %PDF- magic bytes, size)  POST /ask
                            |                                            |
                  +---------v----------+                       +--------v---------+
                  |  pdf_parser (PyMuPDF)                      |  embed question   |
                  |  per page -> items:                        +--------+---------+
                  |   x text chunks   p{n}-x{k}                         |
                  |   t tables        p{n}-t{k} (table finder)   +------v-------+
                  |   i images        p{n}-i{k} (tiny ones skipped) |  retrieval   |  vector search (ChromaDB)
                  |  scanned page? -> OCR (Tesseract, optional)  |  + relevance |  too low -> found=false,
                  +---------+----------+                       |    gate       |  LLM is NOT called
                            |                                  +------+-------+
        +-------------------+-------------------+                     |
        |                   |                   |            original table (Markdown) / text /
   text chunk        table kept WHOLE      image/chart         image (to a vision model if available)
        |           Markdown + CSV files   description                |
        |           + summary + header     (vision model, or   +------v-------+
        |             + key cells          OCR + caption)      |  LLM service |  ollama | gemini | offline
        |                   |                   |            |  "answer only from context,           |
        +-------------------+-------------------+            |   quote exact numbers, else not found"|
                            |                                +------+-------+
                  embed (offline | ollama | gemini)                  |
                            |                                answer + sources (document, page,
                  +---------v----------+                       table_markdown / image_url)
                  | ChromaDB vectors   |  metadata -> document id/name, page, type, item id, original file
                  | SQLite metadata    |  originals: data/tables/*.md|csv, data/images/*.png, data/pdfs/*.pdf
                  +--------------------+
```

Key rules: a table is never cut in the middle of a row (big tables split only between rows and repeat the header);
every embedded item links back to its original; the same code path serves all three providers.

## Technologies

Python 3.13 (built and tested on 3.13.18), FastAPI, Pydantic, pydantic-settings, Uvicorn, PyMuPDF, pandas, Pillow,
ChromaDB (persistent), SQLite (stdlib), requests (REST calls to Ollama/Gemini, no heavy SDKs), pytest, httpx.
Optional: Tesseract OCR (scanned pages, text inside charts), Ollama (free local models), Google Gemini free tier.

## Providers (set in `.env`)

| Setting | Values | Notes |
| --- | --- | --- |
| `LLM_PROVIDER` | `offline` (default), `ollama`, `gemini` | offline: no model, the answer is the matching table rows / text with page numbers |
| `EMBEDDING_PROVIDER` | `offline` (default), `ollama`, `gemini` | offline: local hashing vectors, no download. Matches words, not meaning |
| `OLLAMA_VISION_MODEL` | e.g. `llava` | lets Ollama describe charts/images and read them at question time |
| `GEMINI_API_KEY` | your key | Gemini models are vision-capable |

Switching the embedding provider later is safe: documents indexed with another model are re-indexed when you upload them again
and are never mixed into one search. Advanced optional variables (defaults in `backend/config.py`): `MIN_RETRIEVAL_SCORE`, `TOP_K`, `MAX_CONTEXT_ITEMS`,
`LLM_TIMEOUT_SECONDS`, `EMBEDDING_TIMEOUT_SECONDS`, `MAX_PARSE_SECONDS`, `MAX_IMAGES_PER_DOCUMENT`.

## Setup (short version; full Windows steps in [RUN_BACKEND.md](RUN_BACKEND.md))

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements-backend.txt
Copy-Item .env.example .env
uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000/docs. Run the tests with `pytest`, the live check with `python scripts/smoke_test.py`,
and the evaluation with `python evaluation/run_evaluation.py`.

## API contract (fixed)

Also in [docs/API_CONTRACT.md](docs/API_CONTRACT.md).

```text
Errors always use FastAPI's format {"detail": "message"} with HTTP codes: 400 invalid/corrupt/empty/encrypted/non-PDF file, 413 file too large, 404 not found, 422 validation error, 500 server error.

POST /upload   multipart form, field name "file" (PDF only)
  200 -> { "status": "success", "document_id": str, "document_name": str, "pages": int,
           "message": str, "warnings": [str], "counts": {"text": int, "tables": int, "images": int} }

POST /ask   JSON { "question": str (1-2000 chars), "document_id": str or null (optional) }
  200 -> { "answer": str, "found": bool,
           "sources": [ { "document_name": str, "page_number": int,
                          "content_type": "text" | "table" | "image" | "chart",
                          "item_id": str, "snippet": str,
                          "table_markdown": str or null,
                          "image_url": str or null (RELATIVE path such as "/files/images/abc123") } ] }
  found=false means "I couldn't find this in your documents".

GET /documents -> { "documents": [ { "document_id": str, "document_name": str, "pages": int, "uploaded_at": ISO 8601 UTC string } ] }

GET /health -> { "status": "ok", "providers": { "llm": "offline"|"ollama"|"gemini", "embeddings": "offline"|"ollama"|"gemini", "vision": bool, "ocr": "available"|"unavailable" } }

GET /files/images/{image_id} -> the image bytes (PNG or JPEG); 404 if missing. Validate image_id (no path traversal).
```

## Evaluation: how to read the results

`python evaluation/run_evaluation.py` writes four files into `evaluation/results/`: `results_per_question.csv`, `results_summary.csv`,
`results_performance.csv` and `report.md`. Nothing in them is typed by hand: they are produced by running the script.

* **accuracy** - right behaviour: answerable questions contain the ground-truth value; not-in-document questions return `found=false`.
* **exact number match** - the expected number appears as a whole token in the answer text.
* **source correctness** - the first returned source is on the right page (and of the right kind: table / figure / text).
* **parse time per document and per page** - median of 3 runs; "parse" is PDF reading only, "index total" adds descriptions and embedding.
* **cost per page** - estimated tokens (characters / 4) and calls per page; offline and local (Ollama) runs cost no money.

Which metrics need a real LLM to mean something:

| Metric | Offline mode | Needs real LLM |
| --- | --- | --- |
| Retrieval, source page / type correctness, not-found gate | valid | - |
| Exact number match | only means "the number is inside the retrieved content" | yes, to show a model reads the right number |
| Questions marked `needs_llm` (comparisons) | not meaningful | yes |
| Charts | only text printed on the chart (OCR + caption) | yes (vision model) to read bars and lines |
| Cost per page | zero by definition | yes, for real token counts |

Honest caveats: the offline relevance rules (word coverage, "a year in the question must appear in the item") and the score
threshold were tuned while looking at these questions, so offline not-found results are optimistic. The Gemini and Ollama code paths are tested
with mocked HTTP only (see RUN_BACKEND.md); they have not been run against real services.

## Known limitations

* Offline retrieval matches words, not meaning: "employees" does not match "employs", "combined" does not match "Total".
* Vector charts (drawn with PDF graphics rather than embedded as pictures) are not detected as images; only embedded pictures are.
* Offline chart reading uses OCR: it sees the printed labels but cannot map a bar to a year; a vision model can.
* Tables without ruling lines are found only when they are mostly numbers.
* Scanned pages need Tesseract; without it they are skipped and the upload response carries a warning.

## Team

| Part | Developer | Branch |
| --- | --- | --- |
| Frontend (Streamlit) | Teammate | `feature/frontend` |
| Backend (FastAPI, RAG, evaluation) | Charmi | `feature/backend` |

Frontend documentation: [docs/FRONTEND.md](docs/FRONTEND.md) (added by the frontend developer).

## Git rules

* Never work directly on `main`; work on your own branch and merge through a pull request.
* Never force-push (`git push --force`).
* Never commit `.env` (it can hold API keys). Only `.env.example` is committed.
* Do not edit files owned by the other part (backend: `backend/`, `tests/backend/`, `evaluation/`, `scripts/`; frontend: `frontend/`, `tests/frontend/`, `requirements-frontend.txt`).

## Project layout

```text
backend/        main.py, config.py, storage.py, errors.py, models.py
  api/          routes.py, schemas.py
  processing/   pdf_parser.py, table_extractor.py, image_processor.py
  rag/          embeddings.py, retrieval.py, pipeline.py
  database/     vector_store.py
  services/     llm_service.py, http_client.py
evaluation/     generate_sample_pdf.py, questions.json, run_evaluation.py, results/
sample_documents/  acme_annual_report_sample.pdf (fictional data)
scripts/        smoke_test.py, run_backend.py
tests/backend/  pytest suite
docs/           API_CONTRACT.md
```
