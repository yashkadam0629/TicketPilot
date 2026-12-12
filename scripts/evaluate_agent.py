"""End-to-end evaluation of the agent on the held-out test set (offline mode).

Measures what a support manager cares about, not just model accuracy:
how many tickets are closed automatically, how often those answers are on the
right topic, and whether every critical ticket reaches a human.

    python scripts/evaluate_agent.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ticketpilot.data import load_split  # noqa: E402
from ticketpilot.service import build_agent  # noqa: E402
from ticketpilot.taxonomy import CRITICAL  # noqa: E402


def main():
    test = load_split("test")
    agent = build_agent(llm_mode="offline")
    t0 = time.perf_counter()
    rows = [agent.handle(t) for t in test["text"]]
    secs = time.perf_counter() - t0

    true = test["intent"].tolist()
    auto = [i for i, r in enumerate(rows) if r.action == "auto_reply"]
    esc = [i for i, r in enumerate(rows) if r.action == "escalate"]
    crit = [i for i, y in enumerate(true) if y in CRITICAL]
    grounded = [i for i in auto if any(true[i] in agent.kb.chunks_by_article_intents(s["article_id"])
                                       for s in rows[i].sources)]

    report = {
        "tickets": len(rows),
        "automation_rate": round(len(auto) / len(rows), 4),
        "escalation_rate": round(len(esc) / len(rows), 4),
        "auto_reply_intent_accuracy": round(sum(rows[i].intent == true[i] for i in auto) / len(auto), 4),
        "auto_reply_queue_accuracy": round(sum(rows[i].queue == test["queue"][i] for i in auto) / len(auto), 4),
        "auto_reply_grounded_in_right_article": round(len(grounded) / len(auto), 4),
        "critical_tickets": len(crit),
        "critical_reaching_human": round(sum(rows[i].action == "escalate" for i in crit) / len(crit), 4),
        "escalation_reasons": {
            "critical": sum(rows[i].priority == "critical" for i in esc),
            "low_confidence": sum("confidence" in rows[i].reason for i in esc),
        },
        "avg_latency_ms": round(1000 * secs / len(rows), 2),
        "threshold": agent.threshold,
    }
    (ROOT / "reports" / "agent_eval.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
