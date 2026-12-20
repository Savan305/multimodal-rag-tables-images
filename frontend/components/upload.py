"""PDF selection, validation and upload controls."""

from __future__ import annotations

import html
import os

try:
    import streamlit as st
except ModuleNotFoundError:  # allows validation tests in minimal environments
    st = None  # type: ignore[assignment]

from frontend.services.api_client import APIError

DEFAULT_MAX_UPLOAD_MB = 20.0


def max_upload_mb() -> float:
    try:
        value = float(os.getenv("MAX_UPLOAD_MB", str(DEFAULT_MAX_UPLOAD_MB)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_UPLOAD_MB
    return value if value > 0 else DEFAULT_MAX_UPLOAD_MB


def format_file_size(size_bytes: int) -> str:
    size = float(max(size_bytes, 0))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def validate_pdf(
    file_name: str, file_bytes: bytes, max_mb: float | None = None
) -> str | None:
    """Return a validation message, or ``None`` when the file is acceptable."""
    limit = max_upload_mb() if max_mb is None else float(max_mb)
    if limit <= 0:
        limit = DEFAULT_MAX_UPLOAD_MB
    if not str(file_name).lower().endswith(".pdf"):
        return "Only PDF files are accepted."
    if not file_bytes:
        return "The selected file is empty."
    if not file_bytes.startswith(b"%PDF"):
        return "This file does not have a valid PDF header."
    if len(file_bytes) > limit * 1024 * 1024:
        return f"File exceeds the maximum upload size of {limit:g} MB."
    return None


def render_upload_panel(client, disabled: bool = False) -> None:
    """Render the multi-PDF uploader and process the selected files."""
    limit = max_upload_mb()
    st.markdown(
        f"""
        <div class="side-section">
          <div class="side-heading">Add documents</div>
          <p class="side-note">PDF only, up to {limit:g} MB per file.
          Tables, charts and images are indexed with the text.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # A changing key clears the uploader after a successful batch, so the
    # same files are not uploaded again by an accidental second click.
    uploader_key = f"pdf_uploads_{st.session_state.get('uploader_version', 0)}"
    files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key=uploader_key,
        disabled=disabled,
        label_visibility="collapsed",
        help=f"Select one or more PDF files, each up to {limit:g} MB.",
    )

    selected: list[tuple[str, bytes]] = []
    if files:
        for uploaded in files:
            content = uploaded.getvalue()
            selected.append((uploaded.name, content))
            error = validate_pdf(uploaded.name, content, limit)
            status = (
                f'<span class="file-error">{html.escape(error)}</span>'
                if error
                else '<span class="file-ready">Ready</span>'
            )
            st.markdown(
                f"""
                <div class="selected-file">
                  <span class="selected-file-name">{html.escape(uploaded.name)}</span>
                  <span class="selected-file-meta">
                    {format_file_size(len(content))} &middot; {status}
                  </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    valid_count = sum(
        1 for name, content in selected if validate_pdf(name, content, limit) is None
    )
    button_label = (
        f"Process {valid_count} PDF{'s' if valid_count != 1 else ''}"
        if selected
        else "Process PDFs"
    )
    if st.button(
        button_label,
        type="primary",
        disabled=disabled or valid_count == 0,
        use_container_width=True,
        key="process_pdfs",
    ):
        progress = st.progress(0, text="Preparing uploads")
        successes: list[str] = []
        errors: list[str] = []
        for position, (name, content) in enumerate(selected, start=1):
            error = validate_pdf(name, content, limit)
            if error:
                errors.append(f"{name}: {error}")
            else:
                try:
                    client.upload_document(name, content)
                    successes.append(name)
                except APIError as exc:
                    errors.append(f"{name}: {exc}")
            progress.progress(
                position / len(selected),
                text=f"Processed {position} of {len(selected)}",
            )
        progress.empty()
        st.session_state["upload_notice"] = {"successes": successes, "errors": errors}
        if successes:
            st.session_state["uploader_version"] = (
                st.session_state.get("uploader_version", 0) + 1
            )
        st.rerun()

    notice = st.session_state.pop("upload_notice", None)
    if notice:
        successes = notice.get("successes", [])
        if successes:
            noun = "PDF" if len(successes) == 1 else "PDFs"
            st.success(f"Processed {len(successes)} {noun}: {', '.join(successes)}")
        for error in notice.get("errors", []):
            st.error(error)
