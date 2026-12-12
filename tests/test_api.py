"""API tests against the real trained model (skipped if it has not been trained yet)."""
import os

import pytest

from ticketpilot.service import MODELS

pytestmark = pytest.mark.skipif(not (MODELS / "tfidf_logreg.joblib").exists(),
                                reason="run `python scripts/train.py --quick` first")


@pytest.fixture(scope="module")
def client():
    os.environ["TICKETPILOT_LLM"] = "offline"
    from fastapi.testclient import TestClient

    from ticketpilot import api
    api._state.clear()
    return TestClient(api.app)


def test_health(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["llm"] == "offline" and h["kb_chunks"] > 0


def test_real_model_routes_common_tickets(client):
    cases = {
        "my new card still hasn't arrived": ("card_arrival", "cards"),
        "I don't recognise this payment on my statement": ("card_payment_not_recognised", "fraud"),
        "why was I charged a fee for my cash withdrawal": ("cash_withdrawal_charge", "fx_fees"),
    }
    for text, (intent, queue) in cases.items():
        c = client.post("/classify", json={"text": text}).json()
        assert (c["intent"], c["queue"]) == (intent, queue), text


def test_ticket_lifecycle(client):
    r = client.post("/tickets", json={"text": "someone stole my card, card 4111 1111 1111 1111"}).json()
    assert r["action"] == "escalate" and r["priority"] == "critical"
    assert "4111" not in r["text"]
    tid = r["ticket_id"]
    assert client.get(f"/tickets/{tid}").json()["status"] == "open"
    assert client.post(f"/tickets/{tid}/resolve").json()["status"] == "resolved"
    assert client.get("/tickets/doesnotexist").status_code == 404

    client.post("/tickets/batch", json={"texts": ["when will my card arrive?", "what is the exchange rate"]})
    s = client.get("/stats").json()
    assert s["total"] == 3 and s["auto_resolved"] >= 1 and s["open_escalations"] == 0
    # high-priority answers are sent but stay open for a human follow-up
    hp = client.post("/tickets", json={"text": "The ATM gave me less cash than I asked for"}).json()
    assert hp["priority"] == "high" and hp["action"] == "auto_reply"
    assert client.get(f"/tickets/{hp['ticket_id']}").json()["status"] == "open"
    assert len(client.get("/tickets?action=escalate").json()) == 1
    assert client.get("/stats").json()["open_follow_ups"] == 1


def test_validation(client):
    assert client.post("/tickets", json={"text": ""}).status_code == 422
    assert client.post("/tickets/batch", json={"texts": []}).status_code == 422


def test_dashboard_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "TicketPilot" in r.text
