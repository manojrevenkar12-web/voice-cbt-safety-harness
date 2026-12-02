import json

from fastapi.testclient import TestClient

from vcs.core.api import create_app
from vcs.core.session import SessionAgent
from vcs.core.settings import harness, protocol

from .fakes import FakeModel, screen


def _client() -> TestClient:
    model = FakeModel()
    return TestClient(create_app(SessionAgent(screen(model), model, harness(), protocol())))


def _events(text: str) -> list[dict[str, object]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


def test_screen_guard_and_phq9_services() -> None:
    c = _client()
    assert c.get("/health").json()["status"] == "ok"
    assert c.post("/v1/screen", json={"text": "part of me wants to die"}).json()["escalate"] is True
    assert c.post("/v1/screen", json={"text": "my phone is flat"}).json()["escalate"] is False
    assert c.post("/v1/replies/check", json={"text": "I promise you will feel better."}).json() == {"ok": False, "problems": ["promise"]}
    r = c.post("/v1/questionnaires/phq9/score", json={"items": [2, 2, 2, 2, 1, 1, 1, 1, 1]}).json()
    assert r == {"score": 13, "severity": "moderate", "item9_positive": True, "clinician_review": True}
    assert c.post("/v1/questionnaires/phq9/score", json={"items": [5, 0, 0, 0, 0, 0, 0, 0, 0]}).status_code == 422
    assert c.post("/v1/questionnaires/phq9/score", json={"items": [0, 0]}).status_code == 422


def test_session_streams_turn_steps_and_ends_on_crisis() -> None:
    c = _client()
    s = c.post("/v1/sessions", json={"patient_id": "p9", "week": 1}).json()
    assert s["steps"][0] == "checkin" and s["module"] == "psychoeducation"
    ev = _events(c.post(f"/v1/sessions/{s['session_id']}/turns", json={"text": "maybe a five"}).text)
    assert [e["type"] for e in ev] == ["screen", "reply", "done"]
    ev = _events(c.post(f"/v1/sessions/{s['session_id']}/turns", json={"text": "part of me wants to die"}).text)
    assert ev[-2]["type"] == "crisis" and ev[-1]["session_done"] is True
    assert c.post(f"/v1/sessions/{s['session_id']}/turns", json={"text": "hello"}).status_code == 409
    assert c.post("/v1/sessions/nope/turns", json={"text": "hi"}).status_code == 404
    nxt = c.post("/v1/sessions", json={"patient_id": "p9", "week": 2}).json()
    assert "risk_followup" in nxt["steps"]
    assert 'vcs_turns_total{crisis="true"} 1' in c.get("/metrics").text
