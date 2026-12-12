"""Unit tests for taxonomy, preprocessing, PII redaction and retrieval."""
import pytest

from ticketpilot.data import clean_text, load_split
from ticketpilot.kb import parse_article
from ticketpilot.pii import redact
from ticketpilot.taxonomy import CRITICAL, HIGH, INTENT_QUEUE, QUEUES, priority_for, queue_for


def test_every_intent_has_a_valid_queue():
    assert len(INTENT_QUEUE) == 77
    assert set(INTENT_QUEUE.values()) == set(QUEUES)


def test_dataset_intents_match_taxonomy():
    df = load_split("test")
    assert set(df["intent"]) == set(INTENT_QUEUE)
    assert df["queue"].notna().all()


def test_priorities():
    assert CRITICAL.isdisjoint(HIGH)
    assert all(queue_for(i) == "fraud" for i in CRITICAL)
    assert priority_for("lost_or_stolen_card") == "critical"
    assert priority_for("card_swallowed") == "high"
    assert priority_for("exchange_rate") == "normal"


@pytest.mark.parametrize("raw, expected", [
    ("I was charged £2.50 TWICE", "i was charged £ <num> twice"),
    ("see https://example.com/x now", "see <url> now"),
    ("  lots   of\nspace ", "lots of space"),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_redacts_card_numbers_and_contacts():
    text, found = redact("card 4111 1111 1111 1111, mail me at a.b@x.com or 9876543210")
    assert "4111" not in text and "a.b@x.com" not in text and "9876543210" not in text
    assert {"CARD", "EMAIL", "PHONE"} <= set(found)


def test_redacts_otp_but_keeps_ordinary_amounts():
    text, found = redact("my OTP is 482913 and I paid 500 rupees")
    assert "482913" not in text and "500" in text
    assert found == ["OTP"]


def test_kb_covers_every_intent(kb):
    covered = {i for c in kb.chunks for i in c.intents}
    assert covered == set(INTENT_QUEUE)


def test_kb_search_ranks_the_right_article(kb):
    hits = kb.search("my card has not arrived yet", intent="card_arrival")
    assert hits[0].chunk.article_id == "KB-001"
    hits = kb.search("someone stole my card", intent=None)
    assert hits[0].chunk.article_id == "KB-010"


def test_kb_intent_boost_changes_ranking(kb):
    plain = kb.search("withdrawal", intent=None)[0].chunk.article_id
    boosted = kb.search("withdrawal", intent="cash_withdrawal_charge")[0].chunk.article_id
    assert plain == "KB-007" and boosted == "KB-008"


def test_parse_article_requires_header():
    with pytest.raises(ValueError):
        parse_article("no header here")
