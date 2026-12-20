"""Streamlit entry point for Multimodal RAG for Tables and Images.

Run from the project root:

    python -m streamlit run frontend/app.py

The frontend talks to the separately developed FastAPI backend over HTTP
only. It never imports backend code.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

# Streamlit puts the script folder on sys.path, not always the project root.
# Adding the root makes ``frontend...`` imports work from any launch folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from frontend.components.chat import render_chat  # noqa: E402
from frontend.components.upload import render_upload_panel  # noqa: E402
from frontend.services.api_client import APIClient, APIError, MockAPIClient  # noqa: E402

_env_file = Path.cwd() / ".env"
if _env_file.is_file():
    load_dotenv(_env_file, override=False)

st.set_page_config(
    page_title="Multimodal RAG",
    page_icon=":material/menu_book:",
    layout="wide",
    initial_sidebar_state="auto",
)

CSS = """
<style>
:root {
  --paper: #FEFDF8;
  --sidebar: #F4F0E6;
  --card: #FFFFFF;
  --ink: #1C2420;
  --muted: #5B6660;
  --line: #DDD8CB;
  --line-soft: #E8E3D6;
  --teal: #0F4C4C;
  --teal-dark: #0A3838;
  --teal-tint: #E7F0EE;
  --bronze: #A96F14;
  --bronze-tint: #FBF3E2;
  --danger: #9B2C2C;
  --success: #1E7A46;
}
html, body, [class*="css"] {
  font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: var(--ink);
}
.stApp { background: var(--paper); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], footer { display: none; }
.block-container {
  max-width: 1180px;
  padding: 1.6rem 2rem 7rem 2rem;
}
h1, h2, h3 { color: var(--ink); letter-spacing: -0.01em; }
p, li { line-height: 1.65; }
a { color: var(--teal); }

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--sidebar);
  border-right: 1px solid var(--line);
  min-width: 330px;
  max-width: 360px;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
[data-testid="stSidebar"] .block-container { padding: 0 1.15rem 2rem 1.15rem; }
.brand-eyebrow, .header-eyebrow, .empty-eyebrow {
  color: var(--bronze);
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}
.brand-title {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.85rem;
  font-weight: 700;
  line-height: 1.12;
  margin: 0.35rem 0 0.45rem 0;
}
.brand-subtitle { color: var(--muted); font-size: 0.92rem; line-height: 1.55; }
.side-section { margin-top: 1.05rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.55rem; }
.side-heading {
  color: var(--teal);
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  margin-bottom: 0.35rem;
}
.side-note { color: var(--muted); font-size: 0.84rem; line-height: 1.55; margin: 0 0 0.7rem 0; }
.status-card, .document-card, .selected-file {
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 0.8rem 0.9rem;
  margin-bottom: 0.55rem;
}
.status-line { display: flex; align-items: center; gap: 0.5rem; font-weight: 700; font-size: 0.95rem; }
.status-dot { width: 9px; height: 9px; border-radius: 50%; flex: 0 0 auto; }
.status-dot-ok { background: var(--success); }
.status-dot-bad { background: var(--danger); }
.status-row {
  display: flex; justify-content: space-between; gap: 1rem;
  border-top: 1px solid var(--line-soft);
  padding-top: 0.45rem; margin-top: 0.55rem;
  font-size: 0.84rem;
}
.status-row span:first-child { color: var(--muted); }
.status-row span:last-child { font-weight: 600; text-align: right; overflow-wrap: anywhere; }
.backend-url { color: var(--muted); font-family: ui-monospace, Consolas, monospace; font-size: 0.76rem; overflow-wrap: anywhere; }
.document-card-selected { border-color: var(--teal); background: var(--teal-tint); }
.document-name, .selected-file-name {
  display: block; font-weight: 650; font-size: 0.92rem;
  line-height: 1.4; overflow-wrap: anywhere;
}
.document-meta, .selected-file-meta { color: var(--muted); display: block; font-size: 0.8rem; margin-top: 0.2rem; }
.file-ready { color: var(--success); font-weight: 650; }
.file-error { color: var(--danger); font-weight: 650; }
.empty-library {
  border: 1px dashed #C9C2AF; border-radius: 8px;
  color: var(--muted); font-size: 0.88rem; line-height: 1.55;
  padding: 0.85rem 0.9rem; background: rgba(255,255,255,0.55);
}

/* Controls: rectangular, never pill shaped */
.stButton > button, [data-testid="stFileUploader"] button {
  border-radius: 6px !important;
  border: 1px solid #B9B2A0 !important;
  background: var(--card) !important;
  color: var(--ink) !important;
  font-weight: 650 !important;
  min-height: 2.65rem;
  box-shadow: none !important;
}
.stButton > button:hover, [data-testid="stFileUploader"] button:hover {
  border-color: var(--bronze) !important;
  color: var(--teal-dark) !important;
}
.stButton > button:focus-visible, [data-testid="stFileUploader"] button:focus-visible {
  outline: 3px solid rgba(169, 111, 20, 0.35) !important;
  outline-offset: 2px;
}
.stButton > button[kind="primary"] {
  background: var(--teal) !important;
  border-color: var(--teal) !important;
  color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:hover { background: var(--teal-dark) !important; }
.stButton > button:disabled { opacity: 0.48; }
[data-testid="stFileUploader"] section {
  background: var(--card);
  border: 1.5px dashed #B9B2A0;
  border-radius: 8px;
  padding: 0.9rem;
}
[data-testid="stSelectbox"] > div > div,
[data-testid="stChatInput"] > div {
  border-radius: 6px !important;
  border-color: #B9B2A0 !important;
  background: var(--card) !important;
}
[data-testid="stChatInput"] {
  background: var(--paper);
  padding-bottom: 1rem;
}
[data-testid="stChatInput"] > div { box-shadow: 0 8px 28px rgba(28, 36, 32, 0.10); }
[data-testid="stAlert"] { border-radius: 8px; }
[data-testid="stCheckbox"] label > div:first-of-type { background: #B9B2A0 !important; }
[data-testid="stCheckbox"][data-selected="true"] label > div:first-of-type {
  background: var(--teal) !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
[data-testid="stMain"] .stButton > button {
  justify-content: flex-start !important;
  text-align: left !important;
  padding-left: 1rem !important;
}
[data-testid="stProgress"] > div > div { background: var(--teal); }

/* Main header */
.stMarkdown h1.app-title {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 2.75rem;
  font-weight: 700;
  line-height: 1.08;
  margin: 0.4rem 0 0.6rem 0;
  padding-top: 0;
}
.app-subtitle { color: var(--muted); font-size: 1.04rem; line-height: 1.65; max-width: 720px; }
.header-status {
  background: var(--card); border: 1px solid var(--line);
  border-top: 4px solid var(--teal); border-radius: 8px;
  padding: 1rem 1.1rem; margin-top: 0.4rem;
}
.header-status-title {
  color: var(--muted); font-size: 0.72rem; font-weight: 700;
  letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 0.55rem;
}
.header-status-row { display: flex; justify-content: space-between; gap: 1rem; font-size: 0.9rem; padding: 0.22rem 0; }
.header-status-row span:first-child { color: var(--muted); }
.header-status-row span:last-child { font-weight: 700; text-align: right; }
.step-card {
  background: var(--card); border: 1px solid var(--line-soft);
  border-radius: 8px; padding: 1rem 1.05rem; height: 100%;
}
.step-number { color: var(--bronze); font-family: Georgia, serif; font-size: 1.25rem; font-weight: 700; }
.step-title { font-weight: 750; margin: 0.3rem 0 0.25rem 0; }
.step-body { color: var(--muted); font-size: 0.9rem; line-height: 1.55; }
.header-rule { border-top: 1px solid var(--line); margin: 1.5rem 0 1.35rem 0; }

/* Empty state and suggestions */
.empty-state {
  background: var(--card); border: 1px solid var(--line);
  border-top: 4px solid var(--bronze); border-radius: 8px;
  padding: 1.8rem 2rem 1.55rem 2rem;
}
.empty-state h2 {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 1.85rem; margin: 0.45rem 0 0.55rem 0;
}
.empty-state p { color: var(--muted); max-width: 760px; margin: 0; }
.suggestions-label, .scope-line {
  color: var(--muted); font-size: 0.8rem; font-weight: 700;
  letter-spacing: 0.1em; text-transform: uppercase;
  margin: 1.25rem 0 0.6rem 0;
}
.scope-line { letter-spacing: 0; text-transform: none; font-weight: 500; margin-top: 0; }
.scope-line strong { color: var(--ink); }

/* Chat and evidence */
[data-testid="stChatMessage"] {
  background: var(--card);
  border: 1px solid var(--line-soft);
  border-radius: 10px;
  padding: 1.05rem 1.15rem;
  margin-bottom: 0.9rem;
  box-shadow: 0 2px 10px rgba(28, 36, 32, 0.035);
}
.answer-label {
  color: var(--teal); font-size: 0.74rem; font-weight: 800;
  letter-spacing: 0.13em; text-transform: uppercase; margin-bottom: 0.45rem;
}
.sources-title {
  border-top: 1px solid var(--line-soft);
  font-weight: 800; margin-top: 1.15rem; padding-top: 0.9rem;
}
.sources-title span { color: var(--muted); font-weight: 600; margin-left: 0.35rem; }
[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFFFF;
  border: 1px solid var(--line-soft) !important;
  border-radius: 8px !important;
  padding: 0.35rem 0.55rem;
  margin-bottom: 0.75rem;
}
.source-head { display: flex; align-items: center; justify-content: space-between; gap: 1rem; }
.source-index {
  color: var(--bronze); font-size: 0.74rem; font-weight: 800;
  letter-spacing: 0.12em; text-transform: uppercase;
}
.source-type {
  background: var(--teal-tint); color: var(--teal-dark);
  border: 1px solid #C8DAD6; border-radius: 4px;
  font-size: 0.76rem; font-weight: 750; padding: 0.18rem 0.5rem;
}
.source-type-table { background: var(--bronze-tint); border-color: #E8D3A8; color: #7A520D; }
.source-type-chart, .source-type-image, .source-type-figure {
  background: #EEF2E8; border-color: #D4DEC6; color: #43551F;
}
.source-meta {
  display: flex; flex-wrap: wrap; gap: 0.45rem 1.1rem;
  color: var(--muted); font-size: 0.88rem;
  border-bottom: 1px solid var(--line-soft);
  padding: 0.55rem 0 0.75rem 0; margin-bottom: 0.8rem;
}
.source-meta strong { color: var(--ink); overflow-wrap: anywhere; }
.source-meta code {
  background: #F1EEE4; border-radius: 4px; color: var(--ink);
  font-size: 0.82rem; padding: 0.08rem 0.32rem;
}
.source-quote {
  background: #FBF7EE; border-left: 4px solid var(--bronze);
  border-radius: 0 6px 6px 0; line-height: 1.7;
  padding: 0.9rem 1rem; white-space: pre-wrap;
}
.not-found {
  background: #FFF6E8; border: 1px solid #E5C07B;
  border-left: 5px solid var(--bronze); border-radius: 8px;
  padding: 1rem 1.1rem; margin-bottom: 0.8rem;
}
.not-found-title { font-weight: 800; margin-bottom: 0.35rem; }
.not-found p { color: #5E4A24; margin: 0; }
[data-testid="stDataFrame"] { border: 1px solid var(--line-soft); border-radius: 6px; overflow: hidden; }
table { border-collapse: collapse; width: 100%; }
th { background: var(--teal-tint); color: var(--teal-dark); text-align: left; }
th, td { border: 1px solid var(--line-soft); padding: 0.55rem 0.7rem; }
.table-wrap { overflow-x: auto; border: 1px solid var(--line-soft); border-radius: 6px; }
.source-table { background: #FFFFFF; font-size: 0.94rem; margin: 0; }
.source-table th {
  background: var(--teal-tint) !important; color: var(--teal-dark) !important;
  font-weight: 750; white-space: nowrap;
}
.source-table td { background: #FFFFFF; color: var(--ink) !important; }
.source-table tbody tr:nth-child(even) td { background: #FAF7EF; }
.source-table th.numeric, .source-table td.numeric { text-align: right; }
.app-footer {
  border-top: 1px solid var(--line-soft); color: var(--muted);
  font-size: 0.86rem; line-height: 1.6; margin-top: 2rem; padding-top: 1rem;
}

/* Force the light design in both Streamlit themes.
   Without this, a user whose Streamlit is set to dark gets white headings,
   labels and answer text on the off-white background, plus a black chat bar
   and a black data table. The design is light by intention, so every text
   and surface colour is stated explicitly instead of inherited. */
:root { color-scheme: light; }
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main {
  background: var(--paper) !important;
  color: var(--ink) !important;
}
[data-testid="stSidebar"] {
  background: var(--sidebar) !important;
  color: var(--ink) !important;
}
h1, h2, h3, h4, h5, h6,
.brand-title, .stMarkdown h1.app-title, .empty-state h2,
strong, b,
.status-line, .document-name, .selected-file-name,
.sources-title, .source-quote, .not-found-title,
.header-status-row span:last-child,
.status-row span:last-child,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stChatMessage"],
[data-testid="stChatMessage"] p,
[data-testid="stMarkdownContainer"] > p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stSpinner"] p {
  color: var(--ink) !important;
}
[data-testid="stMarkdownContainer"] p.app-subtitle,
[data-testid="stMarkdownContainer"] p.side-note,
.brand-subtitle, .empty-state p,
.app-footer, .document-meta, .selected-file-meta,
.header-status-row span:first-child,
.status-row span:first-child,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
  color: var(--muted) !important;
}
[data-testid="stBottom"],
[data-testid="stBottomBlockContainer"],
[data-testid="stChatInput"] {
  background: var(--paper) !important;
  color: var(--ink) !important;
}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] input,
input, textarea {
  background: #FFFFFF !important;
  color: var(--ink) !important;
  caret-color: var(--teal);
}
[data-testid="stChatInput"] textarea::placeholder,
input::placeholder, textarea::placeholder {
  color: #7A857F !important;
  opacity: 1 !important;
}
[data-baseweb="select"] > div {
  background: #FFFFFF !important;
  color: var(--ink) !important;
  border-color: #B9B2A0 !important;
}
[data-baseweb="select"] span { color: var(--ink) !important; }
[data-baseweb="popover"], [data-baseweb="menu"],
[role="listbox"], [role="option"] {
  background: #FFFFFF !important;
  color: var(--ink) !important;
}
[role="option"]:hover { background: var(--teal-tint) !important; }
[data-testid="stFileUploader"] section {
  background: #FFFFFF !important;
  color: var(--ink) !important;
}
[data-testid="stFileUploaderFile"] {
  background: #FFFFFF !important;
  color: var(--ink) !important;
}
[data-testid="stAlert"] {
  background: #F3F7F2 !important;
  color: var(--ink) !important;
  border: 1px solid var(--line) !important;
}
[data-testid="stAlert"] p { color: var(--ink) !important; }
[data-testid="stToast"] {
  background: #FFFFFF !important;
  color: var(--ink) !important;
}
code {
  background: #F1EEE4 !important;
  color: var(--ink) !important;
}
th, td { color: var(--ink) !important; }
[data-testid="stDataFrame"] {
  --gdg-bg-cell: #FFFFFF;
  --gdg-bg-cell-medium: #F7F5EE;
  --gdg-bg-header: #E7F0EE;
  --gdg-bg-header-has-focus: #DCE9E5;
  --gdg-bg-header-hovered: #DCE9E5;
  --gdg-text-dark: #1C2420;
  --gdg-text-medium: #5B6660;
  --gdg-text-light: #5B6660;
  --gdg-text-header: #0A3838;
  --gdg-border-color: #E8E3D6;
  --gdg-horizontal-border-color: #E8E3D6;
  --gdg-accent-color: #0F4C4C;
  --gdg-accent-light: #E7F0EE;
  background: #FFFFFF !important;
  color: var(--ink) !important;
}
.stButton > button[kind="primary"],
.stButton > button[kind="primary"] p {
  color: #FFFFFF !important;
}
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"] {
  color: var(--ink) !important;
  background: var(--sidebar) !important;
}

@media (max-width: 760px) {
  .block-container { padding: 1.4rem 1rem 6rem 1rem; }
  .stMarkdown h1.app-title { font-size: 2.15rem; }
  .empty-state { padding: 1.35rem 1.15rem; }
  [data-testid="stSidebar"] { min-width: 285px; }
  .header-status { display: none; }
  .app-subtitle { display: none; }
  .app-footer { display: none; }
  .header-rule { margin: 0.9rem 0 1rem 0; }
  .block-container { padding-bottom: 5rem; }
  .empty-state { padding: 1.1rem 1rem; }
  .empty-state h2 { font-size: 1.45rem; }
  .suggestions-label { margin-top: 0.9rem; }
  .header-eyebrow, .title-second { display: none; }
  .stMarkdown h1.app-title { font-size: 1.7rem; }
  .empty-state p { display: none; }
}
</style>
"""


def normalize_documents(payload) -> list[dict]:
    """Return document dictionaries from the documented list response.

    The primary shape is a list, or an object containing a ``documents`` list.
    A few obvious envelope names are tolerated so a small backend naming
    difference does not blank the library, without changing the API contract.
    """
    items: list = []
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        for key in ("documents", "items", "results", "data"):
            if isinstance(payload.get(key), list):
                items = payload[key]
                break

    documents: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        document_id = item.get("document_id") or item.get("id")
        if not document_id:
            continue
        name = (
            item.get("document_name")
            or item.get("filename")
            or item.get("file_name")
            or item.get("name")
            or str(document_id)
        )
        documents.append(
            {
                "document_id": str(document_id),
                "document_name": str(name),
                "status": str(item.get("status") or ""),
                "page_count": item.get("page_count", item.get("pages")),
                "chunk_count": item.get("chunk_count", item.get("chunks")),
            }
        )
    return documents


def provider_rows(health: dict) -> list[tuple[str, str]]:
    """Build display rows from whatever provider fields health reports."""
    rows: list[tuple[str, str]] = []
    if not isinstance(health, dict):
        return rows
    llm = health.get("llm")
    if llm:
        rows.append(("Language model", str(llm)))
    providers = health.get("active_providers", health.get("providers"))
    if isinstance(providers, dict):
        for name, value in providers.items():
            if value:
                rows.append((str(name).replace("_", " ").title(), str(value)))
    elif isinstance(providers, list) and providers:
        rows.append(("Active providers", ", ".join(str(item) for item in providers)))
    elif isinstance(providers, str) and providers.strip():
        rows.append(("Active providers", providers.strip()))
    for key, label in (
        ("embedding_model", "Embeddings"),
        ("embeddings", "Embeddings"),
        ("vector_store", "Vector store"),
    ):
        value = health.get(key)
        if value and all(existing != label for existing, _ in rows):
            rows.append((label, str(value)))
    return rows


def is_offline(health: dict) -> bool:
    if not isinstance(health, dict):
        return False
    if str(health.get("llm", "")).strip().lower() == "offline":
        return True
    providers = health.get("active_providers", health.get("providers", []))
    values = providers.values() if isinstance(providers, dict) else providers
    if isinstance(values, (list, tuple)):
        return any(str(value).strip().lower() == "offline" for value in values)
    return str(values).strip().lower() == "offline"


def _client_for_mode(demo_mode: bool):
    key = "mock_client" if demo_mode else "api_client"
    if key not in st.session_state:
        st.session_state[key] = MockAPIClient() if demo_mode else APIClient()
    return st.session_state[key]


def _render_sidebar(client, demo_mode: bool):
    """Render the sidebar. Returns health, documents, selected ID and label."""
    st.markdown(
        """
        <div class="brand-eyebrow">College project</div>
        <div class="brand-title">Multimodal RAG</div>
        <div class="brand-subtitle">
          Questions over PDFs, answered from text, tables, charts and images,
          with the source shown for every answer.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="side-section"><div class="side-heading">Mode</div></div>',
        unsafe_allow_html=True,
    )
    st.toggle(
        "Demo Mode",
        key="demo_mode",
        help="Use the built-in sample report without a running backend.",
    )
    if demo_mode:
        st.caption(
            "Sample answers come from annual_energy_report.pdf. Files you add "
            "are listed, but Demo Mode does not parse them."
        )

    health: dict = {}
    health_error = ""
    try:
        health = client.health()
    except APIError as exc:
        health_error = str(exc)
    backend_ready = not health_error

    st.markdown(
        '<div class="side-section"><div class="side-heading">Connection</div></div>',
        unsafe_allow_html=True,
    )
    if backend_ready:
        status_text = "Demo service ready" if demo_mode else "Backend connected"
        rows = [("Status", str(health.get("status") or "Available"))]
        rows.extend(provider_rows(health))
        rows_html = "".join(
            f'<div class="status-row"><span>{html.escape(name)}</span>'
            f"<span>{html.escape(value)}</span></div>"
            for name, value in rows
        )
        st.markdown(
            f"""
            <div class="status-card">
              <div class="status-line">
                <span class="status-dot status-dot-ok"></span>{html.escape(status_text)}
              </div>
              {rows_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if is_offline(health):
            st.warning(
                "Offline mode is active. Answers are document excerpts, "
                "not AI-generated responses."
            )
    else:
        st.markdown(
            """
            <div class="status-card">
              <div class="status-line">
                <span class="status-dot status-dot-bad"></span>Backend unavailable
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.error(health_error)
        st.caption("Start the FastAPI backend, then refresh the connection.")

    if not demo_mode:
        st.markdown(
            f'<div class="backend-url">{html.escape(client.base_url)}</div>',
            unsafe_allow_html=True,
        )
        if st.button("Refresh connection", use_container_width=True, key="refresh_connection"):
            st.rerun()

    render_upload_panel(client, disabled=not backend_ready)

    documents: list[dict] = []
    documents_error = ""
    if backend_ready:
        try:
            documents = normalize_documents(client.list_documents())
        except APIError as exc:
            documents_error = str(exc)

    st.markdown(
        """
        <div class="side-section">
          <div class="side-heading">Document library</div>
          <p class="side-note">Choose one document to limit the search,
          or search across every processed PDF.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if documents_error:
        st.caption(f"Could not load documents. {documents_error}")

    labels = ["All documents"] + [doc["document_name"] for doc in documents]
    ids: list[str | None] = [None] + [doc["document_id"] for doc in documents]
    previous_id = st.session_state.get("selected_document_id")
    selected_index = ids.index(previous_id) if previous_id in ids else 0
    chosen_label = st.selectbox(
        "Search scope",
        labels,
        index=selected_index,
        key="search_scope",
        disabled=not documents,
    )
    chosen_index = labels.index(chosen_label)
    selected_id = ids[chosen_index]
    st.session_state["selected_document_id"] = selected_id

    if documents:
        for document in documents:
            meta_parts = []
            if document["status"]:
                meta_parts.append(document["status"])
            if document["page_count"] not in (None, ""):
                meta_parts.append(f"{document['page_count']} pages")
            if document["chunk_count"] not in (None, ""):
                meta_parts.append(f"{document['chunk_count']} chunks")
            if selected_id == document["document_id"]:
                meta_parts.append("selected for search")
            card_class = (
                "document-card document-card-selected"
                if selected_id == document["document_id"]
                else "document-card"
            )
            st.markdown(
                f"""
                <div class="{card_class}">
                  <span class="document-name">{html.escape(document['document_name'])}</span>
                  <span class="document-meta">{html.escape(' · '.join(meta_parts))}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<div class="empty-library">No documents yet. Process a PDF above '
            "and it will appear here.</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="side-section"><div class="side-heading">Conversation</div></div>',
        unsafe_allow_html=True,
    )
    if st.button(
        "Clear chat",
        use_container_width=True,
        disabled=not st.session_state.get("messages"),
        key="clear_chat",
    ):
        st.session_state["messages"] = []
        st.session_state.pop("pending_question", None)
        st.rerun()

    return health, documents, selected_id, chosen_label, backend_ready


def _render_header(demo_mode: bool, documents: list[dict], scope_label: str, backend_ready: bool):
    mode_text = "Demo" if demo_mode else "Backend"
    state_text = "Ready" if backend_ready else "Unavailable"
    left, right = st.columns([3.1, 1.25], gap="large")
    with left:
        st.markdown(
            """
            <div class="header-eyebrow">Tables and images included</div>
            <h1 class="app-title">Ask the document.<br><span class="title-second">Check the evidence.</span></h1>
            <p class="app-subtitle">
              Upload PDFs and ask questions about their text, tables, charts
              and images. Each answer names the document, page and item it
              came from, and says clearly when the answer is not there.
            </p>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            f"""
            <div class="header-status">
              <div class="header-status-title">Workspace</div>
              <div class="header-status-row"><span>Mode</span><span>{mode_text}</span></div>
              <div class="header-status-row"><span>Service</span><span>{state_text}</span></div>
              <div class="header-status-row"><span>Documents</span><span>{len(documents)}</span></div>
              <div class="header-status-row"><span>Scope</span><span>{html.escape(scope_label)}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="header-rule"></div>', unsafe_allow_html=True)


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("demo_mode", True)

    # Answers from one mode cite sources the other mode cannot retrieve,
    # so switching mode starts a clean conversation.
    previous_mode = st.session_state.get("active_demo_mode")
    if previous_mode is not None and previous_mode != st.session_state.demo_mode:
        st.session_state["messages"] = []
        st.session_state.pop("pending_question", None)
        st.session_state.pop("selected_document_id", None)
    st.session_state["active_demo_mode"] = st.session_state.demo_mode

    demo_mode = bool(st.session_state.demo_mode)
    client = _client_for_mode(demo_mode)

    with st.sidebar:
        health, documents, selected_id, scope_label, backend_ready = _render_sidebar(
            client, demo_mode
        )

    _render_header(demo_mode, documents, scope_label, backend_ready)

    if not demo_mode and backend_ready and is_offline(health):
        st.warning(
            "Offline mode: answers below are document excerpts rather than "
            "AI-generated responses."
        )
    if not demo_mode and not backend_ready:
        st.error(
            "The backend is not reachable. Start the FastAPI server and use "
            "Refresh connection in the sidebar, or turn on Demo Mode."
        )

    render_chat(
        client,
        selected_id,
        demo_mode=demo_mode,
        has_documents=bool(documents),
        backend_ready=backend_ready,
        scope_label=scope_label,
    )

    st.markdown(
        """
        <div class="app-footer">
          Answers are limited to the uploaded documents. Always check the
          cited document and page before relying on an answer.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
