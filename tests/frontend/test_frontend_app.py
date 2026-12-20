from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_PATH = PROJECT_ROOT / "frontend" / "app.py"


def _demo_app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(APP_PATH), default_timeout=15)
    app.session_state["demo_mode"] = True
    app.run()
    return app


def test_demo_mode_application_startup():
    app = _demo_app()
    assert not app.exception
    markdown = "\n".join(str(element.value) for element in app.markdown)
    assert "Multimodal RAG" in markdown
    assert "Ask the document" in markdown
    assert "Try the sample report" in markdown
    assert "annual_energy_report.pdf" in markdown


def test_demo_suggestion_question_produces_answer_with_sources():
    app = _demo_app()
    assert not app.exception
    suggestion = next(
        button for button in app.button if "energy consumption" in button.label
    )
    suggestion.click().run()
    assert not app.exception
    markdown = "\n".join(str(element.value) for element in app.markdown)
    assert "Evidence" in markdown
    assert "Source 01" in markdown
    assert "annual_energy_report.pdf" in markdown
    messages = app.session_state["messages"]
    assert messages[0]["role"] == "user"
    assert messages[1]["result"]["found"] is True
    assert len(messages[1]["result"]["sources"]) == 3


def test_demo_not_found_question_shows_not_found_state():
    app = _demo_app()
    suggestion = next(button for button in app.button if "salary" in button.label)
    suggestion.click().run()
    assert not app.exception
    markdown = "\n".join(str(element.value) for element in app.markdown)
    assert "Not found in the documents" in markdown
