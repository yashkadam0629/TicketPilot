"""SQLite ticket log, used by the dashboard and the /stats endpoint."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path


class TicketStore:
    def __init__(self, path: str | Path = ":memory:"):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("""CREATE TABLE IF NOT EXISTS tickets (
            ticket_id TEXT PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            intent TEXT, queue TEXT, priority TEXT, action TEXT, confidence REAL,
            latency_ms INTEGER, payload TEXT, status TEXT DEFAULT 'open')""")
        self.db.commit()

    def add(self, result: dict):
        # high-priority tickets get an instant answer but stay open until a human checks them
        closed = result["action"] == "auto_reply" and result["priority"] == "normal"
        status = "resolved" if closed else "open"
        with self.lock:
            self.db.execute(
                "INSERT INTO tickets (ticket_id, intent, queue, priority, action, confidence,"
                " latency_ms, payload, status) VALUES (?,?,?,?,?,?,?,?,?)",
                (result["ticket_id"], result["intent"], result["queue"], result["priority"],
                 result["action"], result["confidence"], result["latency_ms"],
                 json.dumps(result), status))
            self.db.commit()

    def get(self, ticket_id: str) -> dict | None:
        row = self.db.execute("SELECT payload, status FROM tickets WHERE ticket_id=?",
                              (ticket_id,)).fetchone()
        if not row:
            return None
        return {**json.loads(row["payload"]), "status": row["status"]}

    def recent(self, limit: int = 50, action: str | None = None) -> list[dict]:
        sql = "SELECT payload, status FROM tickets"
        args: tuple = ()
        if action:
            sql += " WHERE action=?"
            args = (action,)
        sql += " ORDER BY rowid DESC LIMIT ?"
        rows = self.db.execute(sql, args + (limit,)).fetchall()
        return [{**json.loads(r["payload"]), "status": r["status"]} for r in rows]

    def resolve(self, ticket_id: str) -> bool:
        with self.lock:
            cur = self.db.execute("UPDATE tickets SET status='resolved' WHERE ticket_id=?",
                                  (ticket_id,))
            self.db.commit()
        return cur.rowcount > 0

    def stats(self) -> dict:
        q = self.db.execute
        total = q("SELECT COUNT(*) FROM tickets").fetchone()[0]
        auto = q("SELECT COUNT(*) FROM tickets WHERE action='auto_reply'").fetchone()[0]
        return {
            "total": total,
            "auto_resolved": auto,
            "escalated": total - auto,
            "open_escalations": q("SELECT COUNT(*) FROM tickets WHERE status='open' AND action='escalate'").fetchone()[0],
            "open_follow_ups": q("SELECT COUNT(*) FROM tickets WHERE status='open' AND action='auto_reply'").fetchone()[0],
            "automation_rate": round(auto / total, 4) if total else 0.0,
            "avg_latency_ms": round(q("SELECT AVG(latency_ms) FROM tickets").fetchone()[0] or 0, 1),
            "by_queue": {r[0]: r[1] for r in q("SELECT queue, COUNT(*) FROM tickets GROUP BY queue")},
            "by_priority": {r[0]: r[1] for r in
                            q("SELECT priority, COUNT(*) FROM tickets GROUP BY priority")},
        }
