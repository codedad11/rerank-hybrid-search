"""BM25 keyword search (offline stub)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field


@dataclass
class BM25Result:
    doc_id: str
    score: float


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: dict[str, str] = {}
        self._tokenized: dict[str, list[str]] = {}
        self._df: dict[str, int] = {}
        self._avgdl: float = 0.0

    def add(self, doc_id: str, text: str) -> None:
        self.docs[doc_id] = text
        self._build()

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def _build(self) -> None:
        self._tokenized = {did: self._tokenize(t) for did, t in self.docs.items()}
        self._df = {}
        total_len = 0
        for tokens in self._tokenized.values():
            total_len += len(tokens)
            for tok in set(tokens):
                self._df[tok] = self._df.get(tok, 0) + 1
        self._avgdl = total_len / max(len(self._tokenized), 1)

    def search(self, query: str, top_k: int = 5) -> list[BM25Result]:
        if not self.docs:
            return []
        q_tokens = self._tokenize(query)
        scores: dict[str, float] = {}
        for did, tokens in self._tokenized.items():
            score = 0.0
            dl = len(tokens)
            for tok in q_tokens:
                tf = tokens.count(tok)
                if tf == 0:
                    continue
                df = self._df.get(tok, 0)
                idf = math.log((len(self._tokenized) - df + 0.5) / (df + 0.5) + 1.0)
                score += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
            scores[did] = score
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [BM25Result(doc_id=did, score=s) for did, s in ranked[:top_k]]
