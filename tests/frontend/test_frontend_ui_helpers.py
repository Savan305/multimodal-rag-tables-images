"""Pure UI helper tests: document normalisation, providers, validation."""

import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_app_helpers():
    """Load app.py helpers without executing the Streamlit page body.

    ``main()`` only runs under ``__main__``, but ``st.set_page_config`` runs at
    import time, so the module is loaded once and reused.
    """
    if "frontend_app_under_test" in sys.modules:
        return sys.modules["frontend_app_under_test"]
    spec = importlib.util.spec_from_file_location(
        "frontend_app_under_test", PROJECT_ROOT / "frontend" / "app.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["frontend_app_under_test"] = module
    spec.loader.exec_module(module)
    return module


def test_normalize_documents_from_envelope():
    app = _load_app_helpers()
    documents = app.normalize_documents(
        {
            "documents": [
                {
                    "document_id": "doc-1",
                    "document_name": "report.pdf",
                    "status": "processed",
                    "page_count": 12,
                },
                {"document_name": "missing-id.pdf"},
                "not-a-document",
            ]
        }
    )
    assert documents == [
        {
            "document_id": "doc-1",
            "document_name": "report.pdf",
            "status": "processed",
            "page_count": 12,
            "chunk_count": None,
        }
    ]


def test_normalize_documents_from_plain_list():
    app = _load_app_helpers()
    documents = app.normalize_documents([{"document_id": 7, "filename": "a.pdf"}])
    assert documents[0]["document_id"] == "7"
    assert documents[0]["document_name"] == "a.pdf"
    assert app.normalize_documents({"unexpected": True}) == []
    assert app.normalize_documents(None) == []


def test_provider_rows_and_offline_detection():
    app = _load_app_helpers()
    health = {"status": "healthy", "llm": "offline", "active_providers": ["local"]}
    rows = dict(app.provider_rows(health))
    assert rows["Language model"] == "offline"
    assert rows["Active providers"] == "local"
    assert app.is_offline(health) is True
    assert app.is_offline({"llm": "demo"}) is False
    assert app.is_offline({}) is False


def test_question_validation():
    from frontend.components.chat import MAX_QUESTION_LENGTH, validate_question

    assert validate_question("  What is in the table?  ") is None
    assert "Enter a question" in validate_question("   ")
    assert "limited" in validate_question("x" * (MAX_QUESTION_LENGTH + 1))


def test_file_size_formatting():
    from frontend.components.upload import format_file_size

    assert format_file_size(512) == "512 B"
    assert format_file_size(2048) == "2.0 KB"
    assert format_file_size(5 * 1024 * 1024) == "5.0 MB"
