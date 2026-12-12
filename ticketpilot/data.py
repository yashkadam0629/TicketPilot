"""Loading and cleaning the ticket data."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .taxonomy import INTENT_QUEUE, priority_for

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

_URL = re.compile(r"https?://\S+")
_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, mask URLs and numbers (amounts, dates, card digits), squash whitespace.

    Masking numbers matters: "I was charged 2.50" and "I was charged 40" are the
    same intent, and card digits are personal data we never want a model to memorise.
    """
    text = str(text).lower().strip()
    text = _URL.sub(" <url> ", text)
    text = _NUM.sub(" <num> ", text)
    text = text.replace("’", "'")
    return _SPACE.sub(" ", text).strip()


def load_split(split: str) -> pd.DataFrame:
    df = pd.read_csv(RAW / f"banking77_{split}.csv")
    df = df.rename(columns={"category": "intent"})
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip().str.len() > 0]
    df["clean"] = df["text"].map(clean_text)
    df["queue"] = df["intent"].map(INTENT_QUEUE)
    df["priority"] = df["intent"].map(priority_for)
    if df["queue"].isna().any():
        missing = sorted(df.loc[df["queue"].isna(), "intent"].unique())
        raise ValueError(f"intents without a queue: {missing}")
    return df.reset_index(drop=True)


def load_train_val_test(val_size: float = 0.1, seed: int = 42):
    """Train/validation split stratified by intent; the official test set is kept untouched."""
    from sklearn.model_selection import train_test_split

    train = load_split("train")
    test = load_split("test")
    train = train.drop_duplicates(subset=["clean", "intent"])
    tr, va = train_test_split(train, test_size=val_size, stratify=train["intent"], random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True), test
