import sqlite3

from fastapi.testclient import TestClient

from src.api import main
from src.storage.sqlite import log_interaction


def test_validation_and_safe_failures(monkeypatch):
    client = TestClient(main.app)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/v1/answer", json={"question": " "}).status_code == 422
    invalid = client.post("/v1/answer", json={"question": "private text", "user_role": "invalid"})
    assert invalid.status_code == 422 and "private text" not in invalid.text

    def fail():
        raise RuntimeError("private path / secret")
    monkeypatch.setattr(main, "system", fail)
    for result in (client.get("/ready"), client.post("/v1/answer", json={"question": "demo"})):
        assert result.status_code == 503
        assert "secret" not in result.text

    class BrokenPlatform:
        def answer(self, *args):
            raise RuntimeError("private question")
    monkeypatch.setattr(main, "system", lambda: BrokenPlatform())
    result = client.post("/v1/answer", json={"question": "demo"})
    assert result.status_code == 500 and "private question" not in result.text


def test_feedback_and_empty_monitoring(monkeypatch, tmp_path):
    db = tmp_path / "demo.sqlite"
    monkeypatch.setattr(main.SETTINGS, "db_path", db)
    client = TestClient(main.app)
    assert client.get("/v1/monitoring").json() == {"count": 0}
    payload = {"trace_id": "trace-1", "rating": "helpful", "comment": ""}
    assert client.post("/v1/feedback", json=payload).status_code == 404
    log_interaction(db, {"trace_id": "trace-1", "question": "sample", "decision": "ANSWER"})
    for _ in range(2):
        assert client.post("/v1/feedback", json=payload).json() == {"saved": True}
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 1
