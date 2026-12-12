"""The TicketPilot agent: classify -> retrieve -> decide -> reply or escalate.

With an LLM configured, the model drives the workflow through function calling:
it decides when to call the classifier, what to search for in the knowledge base,
and whether to answer or hand the ticket to a human. Without an LLM, a
deterministic planner runs the same tools in the same order.

Either way, business guardrails are enforced in code, not left to the model:

* critical tickets (fraud, lost or stolen cards) always go to a human;
* low-confidence classifications always go to a human;
* a reply must be grounded in at least one knowledge-base article;
* customer data is redacted before anything is sent to an external LLM.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field

import numpy as np

from .kb import KnowledgeBase
from .pii import redact
from .taxonomy import QUEUES, SLA_HOURS, humanize, priority_for, queue_for

SYSTEM_PROMPT = """You are TicketPilot, a support assistant for a digital bank.
For every customer ticket:
1. Call classify_ticket to get the intent, queue, priority and model confidence.
2. Call search_knowledge_base with a focused query to find the relevant policy.
3. If the knowledge base answers the question, call send_reply with a short, friendly
   reply (under 120 words) based ONLY on the retrieved articles. Never invent fees,
   timelines or policies. Never ask for full card numbers, PINs, CVVs or OTPs.
4. Otherwise call escalate_to_human with a one-line reason, and include a suggested
   reply for the human agent.
Fraud, lost or stolen cards and unrecognised transactions must always be escalated."""

TOOLS = [
    {"type": "function", "function": {
        "name": "classify_ticket",
        "description": "Predict the ticket's intent, support queue, priority and confidence.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                       "required": ["text"]}}},
    {"type": "function", "function": {
        "name": "search_knowledge_base",
        "description": "Search help-centre articles. Returns the most relevant passages.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "intent": {"type": "string", "description": "intent from classify_ticket"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "send_reply",
        "description": "Resolve the ticket by sending this reply to the customer.",
        "parameters": {"type": "object", "properties": {"message": {"type": "string"}},
                       "required": ["message"]}}},
    {"type": "function", "function": {
        "name": "escalate_to_human",
        "description": "Hand the ticket to a human agent.",
        "parameters": {"type": "object", "properties": {
            "reason": {"type": "string"},
            "suggested_reply": {"type": "string"}},
            "required": ["reason"]}}},
]

QUEUE_OPENERS = {
    "cards": "Thanks for getting in touch about your card.",
    "payments": "Thanks for reaching out about this payment.",
    "transfers": "Thanks for getting in touch about your transfer.",
    "top_up": "Thanks for reaching out about your top-up.",
    "cash_atm": "Sorry for the trouble at the ATM.",
    "fx_fees": "Thanks for your question about exchange rates and fees.",
    "account": "Thanks for getting in touch about your account.",
    "fraud": "Thank you for telling us straight away. Your security is our priority.",
}


@dataclass
class Classification:
    intent: str
    confidence: float
    queue: str
    priority: str
    alternatives: list[dict]


@dataclass
class TicketResult:
    ticket_id: str
    text: str
    redacted: list[str]
    intent: str
    intent_label: str
    confidence: float
    alternatives: list[dict]
    queue: str
    queue_label: str
    priority: str
    sla_hours: int
    action: str                      # "auto_reply" | "escalate"
    reason: str
    reply: str                       # what the customer receives now
    draft_for_agent: str | None      # suggested reply for the human, when escalated
    sources: list[dict]
    trace: list[dict] = field(default_factory=list)
    provider: str = "offline"
    latency_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class TicketAgent:
    def __init__(self, model, kb: KnowledgeBase, provider=None, threshold: float = 0.65,
                 max_steps: int = 6):
        self.model, self.kb, self.provider = model, kb, provider
        self.threshold, self.max_steps = threshold, max_steps

    # ------------------------------------------------------------------ tools
    def classify(self, text: str) -> Classification:
        proba = self.model.predict_proba([text])[0]
        order = np.argsort(proba)[::-1]
        classes = self.model.classes_
        intent = classes[order[0]]
        alts = [{"intent": classes[i], "label": humanize(classes[i]),
                 "confidence": round(float(proba[i]), 4)} for i in order[1:4]]
        return Classification(intent, round(float(proba[order[0]]), 4), queue_for(intent),
                              priority_for(intent), alts)

    def search(self, query: str, intent: str | None = None, k: int = 3):
        return [h.as_dict() for h in self.kb.search(query, intent=intent, k=k)]

    # ------------------------------------------------------------- guardrails
    def policy(self, c: Classification, sources: list[dict]) -> tuple[bool, str]:
        """Returns (must_escalate, reason). Applied after the planner or LLM has run."""
        if c.priority == "critical":
            return True, f"{humanize(c.intent)} is a critical, security-sensitive issue"
        if c.confidence < self.threshold:
            return True, (f"low model confidence ({c.confidence:.0%} < {self.threshold:.0%}); "
                          "a human should confirm the intent")
        if not any(c.intent in self.kb.chunks_by_article_intents(s["article_id"]) for s in sources):
            return True, "no knowledge-base article covers this intent"
        return False, ""

    # ------------------------------------------------------------- main entry
    def handle(self, text: str) -> TicketResult:
        start = time.perf_counter()
        safe_text, found = redact(text)
        if self.provider is not None:
            try:
                result = self._run_llm(safe_text)
            except Exception as exc:  # network errors, quota, bad output -> still answer
                result = self._run_offline(safe_text)
                result.trace.insert(0, {"step": "llm_error", "detail": str(exc)[:200]})
        else:
            result = self._run_offline(safe_text)
        result.redacted = found
        result.latency_ms = int((time.perf_counter() - start) * 1000)
        return result

    # ------------------------------------------------------- offline planner
    def _run_offline(self, text: str) -> TicketResult:
        trace = []
        c = self.classify(text)
        trace.append({"step": "classify_ticket", "output": {"intent": c.intent,
                                                            "confidence": c.confidence}})
        sources = self.search(text, intent=c.intent)
        trace.append({"step": "search_knowledge_base",
                      "output": [s["article_id"] for s in sources]})
        draft = self._compose(c, sources)
        escalate, reason = self.policy(c, sources)
        trace.append({"step": "escalate_to_human" if escalate else "send_reply",
                      "output": reason or "answered from knowledge base"})
        return self._result(text, c, sources, escalate, reason, draft, trace, "offline")

    def _compose(self, c: Classification, sources: list[dict]) -> str:
        relevant = [s for s in sources
                    if c.intent in self.kb.chunks_by_article_intents(s["article_id"])] or sources
        body = " ".join(s["text"] for s in relevant[:2])
        return (f"Hi! {QUEUE_OPENERS[c.queue]} {body} "
                "If anything is still unclear, just reply to this message.")

    def _holding_reply(self, c: Classification, sources: list[dict]) -> str:
        msg = (f"Hi! {QUEUE_OPENERS[c.queue]} I've passed your message to our "
               f"{QUEUES[c.queue]} team, who will reply within {SLA_HOURS[c.priority]} "
               f"hour{'s' if SLA_HOURS[c.priority] > 1 else ''}.")
        if c.priority == "critical":
            msg += (" In the meantime, please freeze your card in the app under Cards > Freeze. "
                    "It is instant and can be undone. We will never ask for your PIN, CVV or OTP.")
        return msg

    def _result(self, text, c, sources, escalate, reason, draft, trace, provider) -> TicketResult:
        return TicketResult(
            ticket_id=uuid.uuid4().hex[:10], text=text, redacted=[], intent=c.intent,
            intent_label=humanize(c.intent), confidence=c.confidence, alternatives=c.alternatives,
            queue=c.queue, queue_label=QUEUES[c.queue], priority=c.priority,
            sla_hours=SLA_HOURS[c.priority], action="escalate" if escalate else "auto_reply",
            reason=reason or ("answered from knowledge base; kept open for a same-day human check"
                              if c.priority == "high" else "answered from knowledge base"),
            reply=self._holding_reply(c, sources) if escalate else draft,
            draft_for_agent=draft if escalate else None, sources=sources, trace=trace,
            provider=provider,
        )

    # ----------------------------------------------------------- LLM planner
    def _run_llm(self, text: str) -> TicketResult:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Customer ticket:\n{text}"}]
        trace, c, sources = [], None, []
        final_reply, llm_escalate, llm_reason = None, False, ""

        for _ in range(self.max_steps):
            reply = self.provider.chat(messages, TOOLS)
            if not reply.tool_calls:
                final_reply = final_reply or reply.content
                break
            messages.append({"role": "assistant", "content": reply.content, "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                for tc in reply.tool_calls]})
            done = False
            for tc in reply.tool_calls:
                if tc.name == "classify_ticket":
                    c = self.classify(text)  # always classify the real ticket text
                    out = {"intent": c.intent, "queue": c.queue, "priority": c.priority,
                           "confidence": c.confidence}
                elif tc.name == "search_knowledge_base":
                    hits = self.search(tc.arguments.get("query") or text,
                                       intent=tc.arguments.get("intent") or (c.intent if c else None))
                    sources.extend(h for h in hits if h["text"] not in {s["text"] for s in sources})
                    out = hits
                elif tc.name == "send_reply":
                    final_reply, done = tc.arguments.get("message", ""), True
                    out = {"status": "queued"}
                elif tc.name == "escalate_to_human":
                    llm_escalate, done = True, True
                    llm_reason = tc.arguments.get("reason", "escalated by assistant")
                    final_reply = tc.arguments.get("suggested_reply") or final_reply
                    out = {"status": "escalated"}
                else:
                    out = {"error": f"unknown tool {tc.name}"}
                trace.append({"step": tc.name, "input": tc.arguments,
                              "output": out if tc.name != "search_knowledge_base"
                              else [h["article_id"] for h in out]})
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(out)})
            if done:
                break

        # The model may skip steps; the guardrails still need both of these.
        if c is None:
            c = self.classify(text)
            trace.append({"step": "classify_ticket", "output": {"intent": c.intent},
                          "note": "enforced by guardrail"})
        if not sources:
            sources = self.search(text, intent=c.intent)
            trace.append({"step": "search_knowledge_base",
                          "output": [s["article_id"] for s in sources],
                          "note": "enforced by guardrail"})
        escalate, reason = self.policy(c, sources)
        if llm_escalate and not escalate:
            escalate, reason = True, llm_reason
        draft = final_reply or self._compose(c, sources)
        return self._result(text, c, sources, escalate, reason, draft, trace, self.provider.name)
