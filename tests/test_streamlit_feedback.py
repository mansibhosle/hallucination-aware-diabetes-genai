from pathlib import Path

import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src.api import main


def test_feedback_survives_streamlit_rerun(monkeypatch, tmp_path):
    """Exercise real Streamlit forms with the FastAPI TestClient as transport."""
    from src.storage.sqlite import log_interaction

    db = tmp_path / "ui.sqlite"
    monkeypatch.setattr(main.SETTINGS, "db_path", db)

    class SamplePlatform:
        def answer(self, question, user_role):
            result = {
                "trace_id": "test-ui", "question": question, "decision": "ANSWER",
                "answer": "Example answer", "confidence": 0.8, "risk_class": "general_education",
                "evidence": [],
            }
            log_interaction(db, result)
            return result

    monkeypatch.setattr(main, "system", lambda: SamplePlatform())
    client = TestClient(main.app)

    class ResponseAdapter:
        def __init__(self, result):
            self.result = result

        def raise_for_status(self):
            if self.result.status_code >= 400:
                raise requests.HTTPError("test error")

        def json(self):
            return self.result.json()

    def post(url, json, timeout):
        route = "/" + url.split("/", 3)[3]
        return ResponseAdapter(client.post(route, json=json))

    monkeypatch.setattr(requests, "post", post)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src/ui/streamlit_app.py")).run()
    app.text_area[0].set_value("What is prediabetes?")
    app.button[0].click().run()
    assert not app.exception
    assert app.subheader[0].value == "ANSWER"
    app.button[1].click().run()
    assert not app.exception
    assert any(x.value == "Feedback saved. Thank you." for x in app.success)
    assert app.subheader[0].value == "ANSWER"
