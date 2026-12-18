# multimodal-rag-tables-images
A multimodal RAG application for answering questions from PDF text, tables, charts and images.

## Purpose
Users upload a PDF (including scanned ones) and ask questions about its text, tables, charts and images. The app retrieves the relevant content and an LLM writes an answer with the source document name and page number. If the answer is not in the document, the app must say so instead of inventing one.

## Architecture
The frontend and backend are independent. The frontend talks to the backend only over HTTP and never imports backend code.

    User -> Streamlit frontend -> FastAPI backend
    FastAPI backend -> document processing (PDF text, tables, images/charts, OCR)
                    -> embeddings -> ChromaDB -> retrieval -> LLM
                    -> answer + source references -> Streamlit frontend

## Technologies
- Frontend: Python, Streamlit, Requests
- Backend: FastAPI, Pydantic, Uvicorn
- Processing: PyMuPDF, Pandas, Pillow, Tesseract OCR
- RAG: ChromaDB, configurable embedding and LLM providers
- Testing: Pytest

## Project Structure
    frontend/    Streamlit app (app.py, components/, services/api_client.py)
    backend/     FastAPI app (api/, processing/, rag/, database/, services/)
    tests/       Automated tests
    sample_documents/   PDFs for testing

## Setup (Windows PowerShell)
1. Clone the repository and open the project folder.
2. Create and activate a virtual environment:
       python -m venv venv
       venv\Scripts\Activate.ps1
3. Install dependencies:
       pip install -r requirements.txt
4. Install Tesseract OCR (separate Windows installer) and set its path in .env.
5. Copy .env.example to .env and fill in your own values. Never commit .env.

## Running (once implemented)
    uvicorn backend.main:app --reload
    streamlit run frontend/app.py

## API Contract (DRAFT - both developers must agree before changing)
- POST /upload     multipart PDF file
                   -> { status, document_id, document_name, pages, message }
- POST /ask        { question, document_id (optional) }
                   -> { answer, sources: [ { document_name, page_number, content_type, snippet } ] }
- GET  /documents  -> { documents: [ { document_id, document_name, pages, uploaded_at } ] }
- GET  /health     -> { status: "ok" }

## Team and Git Workflow
| Developer | Branch | Area |
|---|---|---|
| Charmi | feature/frontend | frontend/ : Streamlit UI, API client, frontend tests |
| Teammate | feature/backend | backend/ : FastAPI, extraction, OCR, ChromaDB, RAG, backend tests |

Rules: never work on main, push only to your own branch, merge through Pull Requests, pull the latest main before starting new work, never force-push, and agree before editing shared files (requirements.txt, README.md, .env.example, .gitignore, API schemas).

## Status
Stage 1 (initial configuration) complete. Application features are not implemented yet.
