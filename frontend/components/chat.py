"""Conversation history, empty state and question submission."""

from __future__ import annotations

import html

try:
    import streamlit as st
except ModuleNotFoundError:  # allows helper tests in minimal environments
    st = None  # type: ignore[assignment]

from frontend.components.results import render_answer
from frontend.services.api_client import APIError

MAX_QUESTION_LENGTH = 2000

DEMO_QUESTIONS = [
    "What does the report say about energy consumption?",
    "Show the quarterly usage table.",
    "What does the chart show?",
    "What salary does the report mention?",
]

GENERAL_QUESTIONS = [
    "Summarise the main findings of this document.",
    "Which tables are in this document, and what do they show?",
    "Describe the charts and images in this document.",
]


def validate_question(question: str) -> str | None:
    """Return a validation message, or ``None`` when the question is usable."""
    cleaned = str(question or "").strip()
    if not cleaned:
        return "Enter a question before submitting."
    if len(cleaned) > MAX_QUESTION_LENGTH:
        return f"Questions are limited to {MAX_QUESTION_LENGTH} characters."
    return None


def _ask_and_store(client, question: str, selected_document_id: str | None) -> dict:
    """Ask the backend and append both turns to the conversation."""
    messages = st.session_state.setdefault("messages", [])
    messages.append({"role": "user", "content": question})
    try:
        result = client.ask(question, selected_document_id)
        messages.append({"role": "assistant", "result": result})
        return {"result": result}
    except APIError as exc:
        messages.append({"role": "assistant", "content": str(exc), "is_error": True})
        return {"error": str(exc)}


def _render_empty_state(demo_mode: bool, has_documents: bool, backend_ready: bool) -> None:
    if demo_mode:
        heading = "Try the sample report"
        body = (
            "Demo Mode uses a built-in sample report, so you can see a text "
            "excerpt, a real table and a chart citation before the backend is "
            "connected. Pick a question or write your own below."
        )
        questions = DEMO_QUESTIONS
        label = "Demo questions"
    elif not backend_ready:
        heading = "Backend not connected"
        body = (
            "Start the FastAPI backend, or turn on Demo Mode in the sidebar "
            "to explore the interface with sample data."
        )
        questions = []
        label = ""
    elif not has_documents:
        heading = "Add a PDF to begin"
        body = (
            "Upload one or more PDFs from the sidebar and process them. "
            "Then ask a question and check the answer against its sources."
        )
        questions = []
        label = ""
    else:
        heading = "Ask your documents"
        body = (
            "Ask about the text, a table, a chart or an image. Every answer "
            "is shown with the document, page and item it came from."
        )
        questions = GENERAL_QUESTIONS
        label = "Starting points"

    st.markdown(
        f"""
        <div class="empty-state">
          <div class="empty-eyebrow">Document question answering</div>
          <h2>{heading}</h2>
          <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if questions:
        st.markdown(f'<div class="suggestions-label">{label}</div>', unsafe_allow_html=True)
        columns = st.columns(2)
        for position, question in enumerate(questions):
            with columns[position % 2]:
                if st.button(question, key=f"suggestion_{position}", use_container_width=True):
                    st.session_state["pending_question"] = question
                    st.rerun()


def render_chat(
    client,
    selected_document_id: str | None = None,
    *,
    demo_mode: bool = False,
    has_documents: bool = False,
    backend_ready: bool = True,
    scope_label: str = "All documents",
) -> None:
    """Render the conversation and the question input."""
    st.session_state.setdefault("messages", [])

    pending = st.session_state.pop("pending_question", None)
    if pending:
        error = validate_question(pending)
        if error:
            st.warning(error)
        else:
            with st.spinner("Searching the documents and checking sources"):
                _ask_and_store(client, pending.strip(), selected_document_id)
            st.rerun()

    if not st.session_state.messages:
        _render_empty_state(demo_mode, has_documents, backend_ready)
    else:
        st.markdown(
            f'<div class="scope-line">Searching: <strong>{html.escape(scope_label)}</strong></div>',
            unsafe_allow_html=True,
        )
        for message in st.session_state.messages:
            if message.get("role") == "user":
                with st.chat_message("user", avatar=":material/person:"):
                    st.write(message.get("content", ""))
            else:
                with st.chat_message("assistant", avatar=":material/menu_book:"):
                    if "result" in message:
                        render_answer(message["result"], client)
                    elif message.get("is_error"):
                        st.error(message.get("content", "Something went wrong."))
                    else:
                        st.write(message.get("content", ""))

    can_ask = demo_mode or (backend_ready and has_documents)
    placeholder = (
        "Ask a question about your documents"
        if can_ask
        else "Upload and process a PDF before asking a question"
        if backend_ready
        else "Connect the backend or turn on Demo Mode to ask a question"
    )
    question = st.chat_input(
        placeholder,
        disabled=not can_ask,
        max_chars=MAX_QUESTION_LENGTH,
        key="question_input",
    )
    if question is None:
        return
    error = validate_question(question)
    if error:
        st.warning(error)
        return

    cleaned = question.strip()
    with st.chat_message("user", avatar=":material/person:"):
        st.write(cleaned)
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        with st.spinner("Searching the documents and checking sources"):
            outcome = _ask_and_store(client, cleaned, selected_document_id)
        if "result" in outcome:
            render_answer(outcome["result"], client)
        else:
            st.error(outcome["error"])
