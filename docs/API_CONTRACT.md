# API contract (fixed)

The frontend (Streamlit) and the backend (FastAPI) talk ONLY over HTTP, using exactly this contract.
Base URL: `http://127.0.0.1:8000` (interactive docs at `/docs`).

<!-- CONTRACT-START -->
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
<!-- CONTRACT-END -->

## Notes for the frontend developer

* `image_url` is relative: build the full address as `BACKEND_URL + image_url` (for example `http://127.0.0.1:8000/files/images/abc123_p4-i1`).
* `table_markdown` is a Markdown table; show it with `st.markdown(...)`.
* `warnings` in the upload response can contain messages such as "Page 5 looks scanned ... Tesseract OCR is not installed". Show them to the user.
* When `found` is `false`, `sources` is an empty list and `answer` starts with "I couldn't find this in your documents."
* Validation errors (422) also use a plain string in `detail`, not FastAPI's default list.
* Uploading the same PDF twice returns the existing `document_id` (message says "already uploaded").
* With `LLM_PROVIDER=offline` the `answer` is the matching table rows / text with page numbers and a note that LLM generation is off.
