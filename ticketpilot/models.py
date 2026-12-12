"""Intent classifiers: a TF-IDF + scikit-learn model and a PyTorch neural model.

Both expose the same interface, ``predict_proba(texts) -> (n, n_classes)``, so the
agent and the API do not care which one is loaded.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from .data import clean_text

# --------------------------------------------------------------------------- #
# Classic ML: TF-IDF features + logistic regression
# --------------------------------------------------------------------------- #


def build_tfidf_pipeline(C: float = 10.0):
    """Word 1-2 grams catch phrases ("top up"), char 2-5 grams catch typos ("recieved")."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, Pipeline

    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    clf = LogisticRegression(C=C, max_iter=3000)
    return Pipeline([("features", features), ("clf", clf)])


class TfidfIntentModel:
    name = "tfidf_logreg"

    def __init__(self, pipeline=None):
        self.pipeline = pipeline

    @property
    def classes_(self) -> list[str]:
        return list(self.pipeline.classes_)

    def fit(self, texts, labels, C: float = 10.0):
        self.pipeline = build_tfidf_pipeline(C)
        self.pipeline.fit([clean_text(t) for t in texts], labels)
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.pipeline.predict_proba([clean_text(t) for t in texts])

    def save(self, path: Path):
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path: Path) -> "TfidfIntentModel":
        return cls(joblib.load(path))


# --------------------------------------------------------------------------- #
# Deep learning: fastText-style neural classifier in PyTorch
# --------------------------------------------------------------------------- #

_TOKEN = re.compile(r"<num>|<url>|[a-z']+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(clean_text(text))


@dataclass
class Vocab:
    """Word vocabulary plus hashed bigram buckets (the fastText trick)."""
    itos: list[str] = field(default_factory=lambda: ["<pad>", "<unk>"])
    bigram_buckets: int = 50_000

    def __post_init__(self):
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, texts, min_freq: int = 1, bigram_buckets: int = 50_000) -> "Vocab":
        from collections import Counter

        counts = Counter(tok for t in texts for tok in tokenize(t))
        words = sorted(w for w, c in counts.items() if c >= min_freq)
        return cls(itos=["<pad>", "<unk>"] + words, bigram_buckets=bigram_buckets)

    def __len__(self):
        return len(self.itos) + self.bigram_buckets

    def encode(self, text: str) -> list[int]:
        toks = tokenize(text)
        ids = [self.stoi.get(t, 1) for t in toks]
        base = len(self.itos)
        for a, b in zip(toks, toks[1:]):
            # stable hash (Python's hash() is salted per process)
            h = 0
            for ch in f"{a} {b}":
                h = (h * 31 + ord(ch)) % self.bigram_buckets
            ids.append(base + h)
        return ids or [1]


def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def make_net(vocab_size: int, n_classes: int, dim: int = 128, dropout: float = 0.3):
    torch, nn = _torch()

    class FastTextNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.EmbeddingBag(vocab_size, dim, mode="mean")
            self.drop = nn.Dropout(dropout)
            self.hidden = nn.Linear(dim, dim)
            self.out = nn.Linear(dim, n_classes)

        def forward(self, flat_ids, offsets):
            x = self.emb(flat_ids, offsets)
            x = self.drop(torch.relu(self.hidden(self.drop(x))))
            return self.out(x)

    return FastTextNet()


def _batch(encoded: list[list[int]]):
    torch, _ = _torch()
    offsets = [0]
    for ids in encoded[:-1]:
        offsets.append(offsets[-1] + len(ids))
    flat = torch.tensor([i for ids in encoded for i in ids], dtype=torch.long)
    return flat, torch.tensor(offsets, dtype=torch.long)


class NeuralIntentModel:
    name = "pytorch_fasttext"

    def __init__(self, vocab: Vocab | None = None, classes: list[str] | None = None, net=None,
                 config: dict | None = None):
        self.vocab, self.classes_, self.net = vocab, classes, net
        self.config = config or {}
        self.history: list[dict] = []

    def fit(self, texts, labels, val_texts, val_labels, epochs: int = 40, lr: float = 3e-3,
            batch_size: int = 64, dim: int = 128, patience: int = 5, seed: int = 42):
        torch, nn = _torch()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        self.classes_ = sorted(set(labels))
        idx = {c: i for i, c in enumerate(self.classes_)}
        self.vocab = Vocab.build(texts)
        self.config = {"dim": dim, "bigram_buckets": self.vocab.bigram_buckets}
        self.net = make_net(len(self.vocab), len(self.classes_), dim)

        X = [self.vocab.encode(t) for t in texts]
        y = np.array([idx[l] for l in labels])
        Xv = [self.vocab.encode(t) for t in val_texts]
        yv = np.array([idx[l] for l in val_labels])

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        best, best_state, bad = -1.0, None, 0

        for epoch in range(1, epochs + 1):
            self.net.train()
            order = rng.permutation(len(X))
            total = 0.0
            for s in range(0, len(order), batch_size):
                b = order[s:s + batch_size]
                flat, offs = _batch([X[i] for i in b])
                opt.zero_grad()
                loss = loss_fn(self.net(flat, offs), torch.tensor(y[b]))
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            val_acc = float((self._proba_encoded(Xv).argmax(1) == yv).mean())
            self.history.append({"epoch": epoch, "train_loss": total / len(X), "val_acc": val_acc})
            if val_acc > best:
                best, bad = val_acc, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    def _proba_encoded(self, encoded) -> np.ndarray:
        torch, _ = _torch()
        self.net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(encoded), 512):
                flat, offs = _batch(encoded[s:s + 512])
                out.append(torch.softmax(self.net(flat, offs), dim=1).numpy())
        return np.vstack(out)

    def predict_proba(self, texts) -> np.ndarray:
        return self._proba_encoded([self.vocab.encode(t) for t in texts])

    def save(self, folder: Path):
        torch, _ = _torch()
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "weights.pt")
        meta = {"classes": self.classes_, "itos": self.vocab.itos, "config": self.config}
        (folder / "meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, folder: Path) -> "NeuralIntentModel":
        torch, _ = _torch()
        meta = json.loads((folder / "meta.json").read_text())
        vocab = Vocab(itos=meta["itos"], bigram_buckets=meta["config"]["bigram_buckets"])
        net = make_net(len(vocab), len(meta["classes"]), meta["config"]["dim"])
        net.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu"))
        net.eval()
        return cls(vocab, meta["classes"], net, meta["config"])


class EnsembleIntentModel:
    """Averages the probabilities of both models (they make different mistakes)."""
    name = "ensemble"

    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights or [1 / len(models)] * len(models)
        self.classes_ = list(models[0].classes_)
        for m in models[1:]:
            assert list(m.classes_) == self.classes_, "models must share the label order"

    def predict_proba(self, texts) -> np.ndarray:
        return sum(w * m.predict_proba(texts) for w, m in zip(self.weights, self.models))
