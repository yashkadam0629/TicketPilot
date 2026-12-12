"""FastAPI service.

    uvicorn ticketpilot.api:app --reload      then open http://127.0.0.1:8000
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .service import build_agent
from .store import TicketStore

WEB = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(title="TicketPilot", version="1.0.0",
              description="AI helpdesk assistant: classifies, routes and answers support tickets.")
_state: dict = {}


def agent():
    if "agent" not in _state:
        _state["agent"] = build_agent()
    return _state["agent"]


def store() -> TicketStore:
    if "store" not in _state:
        _state["store"] = TicketStore(os.getenv("TICKETPILOT_DB", ":memory:"))
    return _state["store"]


class TicketIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=2000,
                      examples=["I was charged twice for my coffee this morning"])


class BatchIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(WEB / "index.html")


@app.get("/health")
def health():
    a = agent()
    return {"status": "ok", "model": getattr(a.model, "name", "model"),
            "llm": a.provider.name if a.provider else "offline", "threshold": a.threshold,
            "kb_chunks": len(a.kb.chunks)}


@app.post("/classify")
def classify(t: TicketIn):
    c = agent().classify(t.text)
    return c.__dict__


@app.post("/tickets")
def create_ticket(t: TicketIn):
    result = agent().handle(t.text).to_dict()
    store().add(result)
    return result


@app.post("/tickets/batch")
def create_batch(b: BatchIn):
    out = []
    for text in b.texts:
        if len(text.strip()) < 3:
            raise HTTPException(422, "every ticket needs at least 3 characters")
        r = agent().handle(text).to_dict()
        store().add(r)
        out.append(r)
    return {"count": len(out), "results": out}


@app.get("/tickets")
def list_tickets(limit: int = 50, action: str | None = None):
    return store().recent(limit=min(limit, 500), action=action)


@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: str):
    t = store().get(ticket_id)
    if not t:
        raise HTTPException(404, "ticket not found")
    return t


@app.post("/tickets/{ticket_id}/resolve")
def resolve_ticket(ticket_id: str):
    if not store().resolve(ticket_id):
        raise HTTPException(404, "ticket not found")
    return {"ticket_id": ticket_id, "status": "resolved"}


@app.get("/stats")
def stats():
    return store().stats()
