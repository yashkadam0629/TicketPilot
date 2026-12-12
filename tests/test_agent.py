"""Agent behaviour: guardrails, offline planner, and the LLM tool-calling loop."""
from ticketpilot.agent import TicketAgent
from ticketpilot.llm import LLMReply, ToolCall


def make(stub_model, kb, provider=None):
    return TicketAgent(stub_model, kb, provider=provider, threshold=0.65)


def test_confident_routine_ticket_is_auto_answered(stub_model, kb):
    r = make(stub_model, kb).handle("my card did not arrive")
    assert r.action == "auto_reply"
    assert r.queue == "cards" and r.priority == "normal"
    assert any(s["article_id"] == "KB-001" for s in r.sources)
    assert "working days" in r.reply
    assert [s["step"] for s in r.trace] == ["classify_ticket", "search_knowledge_base", "send_reply"]


def test_critical_ticket_always_escalates_with_safety_advice(stub_model, kb):
    r = make(stub_model, kb).handle("my card was stolen")
    assert r.action == "escalate" and r.priority == "critical" and r.sla_hours == 1
    assert "freeze" in r.reply.lower()
    assert r.draft_for_agent  # the human gets a suggested answer


def test_low_confidence_escalates(stub_model, kb):
    r = make(stub_model, kb).handle("hmm something about money")
    assert r.action == "escalate"
    assert "confidence" in r.reason


def test_pii_never_reaches_the_record(stub_model, kb):
    r = make(stub_model, kb).handle("my card 4111 1111 1111 1111 did not arrive")
    assert "4111" not in r.text and "CARD" in r.redacted


class ScriptedLLM:
    """Plays back a fixed list of replies and records what it was sent."""
    name = "scripted"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, tools):
        self.calls.append(messages)
        return self.replies.pop(0)


def test_llm_tool_loop_answers_from_kb(stub_model, kb):
    llm = ScriptedLLM([
        LLMReply(tool_calls=[ToolCall("1", "classify_ticket", {"text": "x"})]),
        LLMReply(tool_calls=[ToolCall("2", "search_knowledge_base",
                                      {"query": "atm withdrawal fee", "intent": "cash_withdrawal_charge"})]),
        LLMReply(tool_calls=[ToolCall("3", "send_reply", {"message": "Hi! Fees depend on your plan."})]),
    ])
    r = make(stub_model, kb, llm).handle("why is there a fee on my cash withdrawal")
    assert r.action == "auto_reply" and r.provider == "scripted"
    assert r.reply == "Hi! Fees depend on your plan."
    assert any(s["article_id"] == "KB-008" for s in r.sources)
    # tool results are fed back to the model
    assert any(m.get("role") == "tool" for m in llm.calls[-1])


def test_guardrail_overrides_llm_on_critical_ticket(stub_model, kb):
    llm = ScriptedLLM([LLMReply(tool_calls=[ToolCall("1", "send_reply", {"message": "No worries!"})])])
    r = make(stub_model, kb, llm).handle("my card was stolen")
    assert r.action == "escalate"
    assert "freeze" in r.reply.lower()          # customer gets the safe holding reply
    assert r.draft_for_agent == "No worries!"     # the LLM text only goes to the human
    notes = [s.get("note") for s in r.trace]
    assert "enforced by guardrail" in notes      # classify + search were forced


def test_llm_can_choose_to_escalate(stub_model, kb):
    llm = ScriptedLLM([
        LLMReply(tool_calls=[ToolCall("1", "classify_ticket", {"text": "x"})]),
        LLMReply(tool_calls=[ToolCall("2", "escalate_to_human", {"reason": "customer is upset"})]),
    ])
    r = make(stub_model, kb, llm).handle("my card did not arrive and I am furious")
    assert r.action == "escalate" and r.reason == "customer is upset"


def test_llm_failure_falls_back_to_offline(stub_model, kb):
    class Broken:
        name = "broken"

        def chat(self, *a):
            raise TimeoutError("network down")

    r = make(stub_model, kb, Broken()).handle("my card did not arrive")
    assert r.action == "auto_reply" and r.provider == "offline"
    assert r.trace[0]["step"] == "llm_error"


def test_llm_receives_redacted_text(stub_model, kb):
    llm = ScriptedLLM([LLMReply(content="done")])
    make(stub_model, kb, llm).handle("card 4111 1111 1111 1111 did not arrive")
    sent = " ".join(str(m.get("content")) for m in llm.calls[0])
    assert "4111" not in sent and "[CARD]" in sent
