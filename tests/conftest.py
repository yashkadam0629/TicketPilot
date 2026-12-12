import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ticketpilot.kb import KnowledgeBase  # noqa: E402
from ticketpilot.taxonomy import INTENT_QUEUE  # noqa: E402


class StubModel:
    """Deterministic classifier for agent tests: keyword -> (intent, confidence)."""
    name = "stub"

    RULES = [
        ("stolen", "lost_or_stolen_card", 0.97),
        ("arrive", "card_arrival", 0.92),
        ("fee", "cash_withdrawal_charge", 0.88),
        ("hmm", "exchange_rate", 0.30),
    ]

    def __init__(self):
        self.classes_ = sorted(INTENT_QUEUE)

    def predict_proba(self, texts):
        out = np.full((len(texts), len(self.classes_)), 0.0)
        for row, t in enumerate(texts):
            intent, conf = "card_arrival", 0.5
            for kw, i, c in self.RULES:
                if kw in t.lower():
                    intent, conf = i, c
                    break
            rest = (1 - conf) / (len(self.classes_) - 1)
            out[row, :] = rest
            out[row, self.classes_.index(intent)] = conf
        return out


@pytest.fixture(scope="session")
def kb():
    return KnowledgeBase.from_folder()


@pytest.fixture
def stub_model():
    return StubModel()
