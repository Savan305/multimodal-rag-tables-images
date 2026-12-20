# Run the backend on Windows (PowerShell)

Everything below is run from the project folder, for example `C:\Users\charmi\Documents\Projects\multimodal-rag-tables-images`.
Python 3.13 is expected (`python --version`).

## 1. Create and activate a virtual environment

```powershell
cd C:\Users\charmi\Documents\Projects\multimodal-rag-tables-images
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell says scripts are disabled, run this once and activate again:
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

## 2. Install the backend requirements

```powershell
python -m pip install --upgrade pip
pip install -r requirements-backend.txt
```

(`pip install -r requirements.txt` also works once the teammate's `requirements-frontend.txt` is in the repo.)

## 3. Copy the settings file

```powershell
Copy-Item .env.example .env
```

The defaults (`offline` everywhere) work immediately: no model, no key. Edit `.env` only when you want Ollama or Gemini (steps 6 and 7).

## 4. Start the server

```powershell
uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000/docs to try every endpoint in the browser. Stop with `Ctrl+C`.
Optional launcher that explains a busy port: `python scripts/run_backend.py`.

## 5. Optional: Tesseract OCR (scanned pages and text inside charts)

Without it everything works, but scanned pages are skipped and the upload response shows a warning.

1. Install Tesseract for Windows (for example the UB Mannheim installer, https://github.com/UB-Mannheim/tesseract/wiki) with the English language data.
2. The backend finds `C:\Program Files\Tesseract-OCR\tesseract.exe` automatically or finds `tesseract` on PATH. Otherwise set it in `.env`:
   `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe`
3. Restart the server. `http://127.0.0.1:8000/health` should show `"ocr": "available"`.

## 6. Optional: Ollama (free, local language and embedding models)

1. Install Ollama from https://ollama.com and make sure it is running.
2. Download models (names are examples; any compatible model works):
   ```powershell
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ollama pull llava          # optional: a vision model that can read charts
   ```
3. Edit `.env`:
   ```text
   LLM_PROVIDER=ollama
   EMBEDDING_PROVIDER=ollama
   OLLAMA_VISION_MODEL=llava
   ```
4. Restart the server and upload your PDFs again (documents indexed with another embedding model are re-indexed on upload).

## 7. Optional: Gemini free tier

Get a key at https://aistudio.google.com/apikey, then in `.env`:
```text
LLM_PROVIDER=gemini
EMBEDDING_PROVIDER=gemini
GEMINI_API_KEY=paste-your-key-here
```
Never commit `.env`.

## 8. Run the tests

```powershell
pytest
```

The tests use temporary folders and offline providers; they need no Tesseract, Ollama or key.

## 9. Run the smoke test (server must be running in another terminal)

```powershell
python scripts/smoke_test.py
```

After restarting the server, `python scripts/smoke_test.py --list-only` confirms that documents survived.

## 10. Run the evaluation

```powershell
python evaluation/run_evaluation.py
```

Results appear in `evaluation\results\` (`report.md`, three CSV files). It uses a temporary data folder, not your real `data\`.
To regenerate the sample PDF: `python evaluation/generate_sample_pdf.py`. With real models:
`python evaluation/run_evaluation.py --llm-provider ollama --embedding-provider ollama`.

## Troubleshooting

| Problem | Likely cause | Fix |
| --- | --- | --- |
| `Port 8000 is already in use` / `[WinError 10048]` | Backend already running, or another program uses the port | Close the other terminal, or set `BACKEND_PORT` (and `BACKEND_URL`) in `.env`, or run `uvicorn backend.main:app --port 8001` |
| `Invalid settings in your environment or .env file -> LLM_PROVIDER` | Typo in `.env` | Use `offline`, `ollama` or `gemini` |
| Upload warning: "Page N looks scanned ... Tesseract OCR is not installed" | Tesseract missing | Step 5, or ignore (those pages are skipped) |
| 500: "Could not connect to Ollama. Is Ollama running ..." | Ollama not started, wrong `OLLAMA_BASE_URL`, or model not pulled | Start Ollama, run the `ollama pull` commands, check `.env` |
| 500: "... GEMINI_API_KEY is empty" | Key missing | Put the key in `.env`, restart |
| 500: "Gemini quota or rate limit reached (HTTP 429)" | Free tier limit | Wait, or switch provider |
| 500: "... did not answer within N seconds" | Model slow or still loading | Try again; raise `LLM_TIMEOUT_SECONDS` |
| Answers say "LLM generation is turned off" | `LLM_PROVIDER=offline` (the default) | Expected. Use Ollama or Gemini for written answers |
| Everything returns "I couldn't find this in your documents" | No upload yet, or documents indexed with another embedding model | Upload again; check `/documents` |
| Answer says documents "were indexed with a different embedding model" | You changed `EMBEDDING_PROVIDER` or `EMBEDDING_MODEL` | Upload the PDFs again |
| 400 "password-protected" / "not a PDF" / "No readable content" | Encrypted, wrong or empty file | Remove the password, upload a real PDF with text, tables or images |
| 413 file too large | File over `MAX_UPLOAD_MB` | Raise `MAX_UPLOAD_MB` in `.env` or split the PDF |
| "Stopped after N of M pages" warning | Parsing exceeded `MAX_PARSE_SECONDS` (300) | Split the PDF or raise the limit |
| Frontend cannot connect (CORS error) | Frontend not on port 8501 | The backend allows `http://localhost:8501` and `http://127.0.0.1:8501` only |
| `ModuleNotFoundError: backend` | Started from the wrong folder | `cd` to the project root first |
| `data\` folder grows | It stores PDFs, tables, images and vectors | Delete `data\` to reset everything (it is git-ignored) |
