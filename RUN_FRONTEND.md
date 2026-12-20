# Run the Multimodal RAG Frontend (Windows PowerShell)

Extract `part-frontend.zip` in the **project root**, next to `README.md`.
Do not extract it inside the `frontend` folder. Then run these four commands
from the project root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-frontend.txt
python -m streamlit run frontend/app.py
```

Streamlit prints a local URL, normally `http://localhost:8501`. Open it in
your browser.

Demo Mode is on by default and needs no backend: it uses a built-in sample
report with text, table and chart sources. Turn Demo Mode off in the sidebar
to connect to the FastAPI backend at `http://127.0.0.1:8000`.

Optional configuration, in the environment or an existing local `.env` file:

```powershell
$env:BACKEND_URL = "http://127.0.0.1:8000"
$env:MAX_UPLOAD_MB = "20"
```

Run the frontend tests from the project root:

```powershell
python -m pytest tests/frontend -v
```

If PowerShell refuses to run the activation script, allow local scripts for
your user account once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
