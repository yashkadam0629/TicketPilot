"""Knowledge-base retrieval (the "R" in RAG).

Articles are Markdown files with a small front-matter header. Each article is
split into paragraph chunks and indexed with BM25. Retrieval is boosted for
articles tagged with the intent the classifier predicted, which keeps answers
on-topic even when the customer's wording is vague.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"
_WORD = re.compile(r"[a-z0-9]+")
_STOP = set("""a an the and or of to in on for is are was be been it its this that with as at by
from can if not my me i we our you your they their do does did have has had will would should
how what when why where which who there here so than then them about up out into just""".split())


def _stem(t: str) -> str:
    """Very light suffix stripping so "arrived"/"arrive" and "cards"/"card" match."""
    for suf in ("ing", "ed", "es", "s"):
        if len(t) > len(suf) + 2 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def _tokens(text: str) -> list[str]:
    return [_stem(t) for t in _WORD.findall(text.lower()) if t not in _STOP]


@dataclass
class Chunk:
    article_id: str
    title: str
    queue: str
    intents: tuple[str, ...]
    text: str
    keywords: str = ""


@dataclass
class Hit:
    chunk: Chunk
    score: float

    def as_dict(self) -> dict:
        return {"article_id": self.chunk.article_id, "title": self.chunk.title,
                "text": self.chunk.text, "score": round(self.score, 3)}


def parse_article(raw: str) -> tuple[dict, str]:
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if not m:
        raise ValueError("article is missing its front-matter header")
    meta = {}
    for line in m.group(1).splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    meta["intents"] = tuple(i.strip() for i in meta.get("intents", "").split(",") if i.strip())
    return meta, m.group(2).strip()


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [_tokens(f"{c.title} {c.keywords} {c.text}") for c in chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.avgdl = sum(map(len, self.docs)) / max(len(self.docs), 1)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_folder(cls, folder: Path = KB_DIR) -> "KnowledgeBase":
        chunks = []
        for path in sorted(folder.glob("*.md")):
            meta, body = parse_article(path.read_text(encoding="utf-8"))
            for para in re.split(r"\n\s*\n", body):
                if para.strip():
                    chunks.append(Chunk(meta["id"], meta["title"], meta["queue"],
                                        meta["intents"], " ".join(para.split()),
                                        meta.get("keywords", "")))
        return cls(chunks)

    def _bm25(self, q: list[str], i: int) -> float:
        tf, dl, s = self.tf[i], len(self.docs[i]), 0.0
        for t in q:
            if t in tf:
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def search(self, query: str, intent: str | None = None, k: int = 3,
               intent_boost: float = 3.0) -> list[Hit]:
        q = _tokens(query)
        hits = []
        for i, c in enumerate(self.chunks):
            s = self._bm25(q, i)
            if intent and intent in c.intents:
                s += intent_boost
            if s > 0:
                hits.append(Hit(c, s))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]

    def chunks_by_article_intents(self, article_id: str) -> tuple[str, ...]:
        """Intents covered by an article (empty if the id is unknown)."""
        for c in self.chunks:
            if c.article_id == article_id:
                return c.intents
        return ()

    def articles_for_intent(self, intent: str) -> list[str]:
        return sorted({c.article_id for c in self.chunks if intent in c.intents})
