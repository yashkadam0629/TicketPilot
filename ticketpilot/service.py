"""Builds a ready-to-use agent from the trained models on disk."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .agent import TicketAgent
from .kb import KnowledgeBase
from .llm import get_provider
from .models import EnsembleIntentModel, NeuralIntentModel, TfidfIntentModel

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
METRICS = ROOT / "reports" / "metrics.json"


def load_model(kind: str | None = None):
    kind = (kind or os.getenv("TICKETPILOT_MODEL", "tfidf")).lower()
    tfidf_path, neural_path = MODELS / "tfidf_logreg.joblib", MODELS / "pytorch_fasttext"
    if not tfidf_path.exists():
        raise FileNotFoundError("No trained model found. Run: python scripts/train.py")
    if kind == "tfidf":
        return TfidfIntentModel.load(tfidf_path)
    if kind == "neural":
        return NeuralIntentModel.load(neural_path)
    if kind == "ensemble":
        return EnsembleIntentModel([TfidfIntentModel.load(tfidf_path),
                                    NeuralIntentModel.load(neural_path)])
    raise ValueError(f"unknown model kind: {kind}")


def default_threshold() -> float:
    if os.getenv("TICKETPILOT_THRESHOLD"):
        return float(os.environ["TICKETPILOT_THRESHOLD"])
    if METRICS.exists():
        return json.loads(METRICS.read_text())["auto_resolve"]["threshold_from_validation"]
    return 0.65


def build_agent(model_kind: str | None = None, llm_mode: str | None = None) -> TicketAgent:
    return TicketAgent(load_model(model_kind), KnowledgeBase.from_folder(),
                       provider=get_provider(llm_mode), threshold=default_threshold())
