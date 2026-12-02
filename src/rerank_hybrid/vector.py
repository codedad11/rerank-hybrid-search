from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass
class VectorResult:
    doc_id: str
    score: float


class StubVectorStore:
    def __init__(self, dim: int = 8):
        self.dim = dim
        self.docs: dict[str, str] = {}
        self._vectors: dict[str, list[float]] = {}

    def add(self, doc_id: str, text: str) -> None:
        self.docs[doc_id] = text
        h = hashlib.sha256(text.encode()).digest()
        self._vectors[doc_id] = [(b / 255.0) - 0.5 for b in h[: self.dim]]

    def search(self, query: str, top_k: int = 5) -> list[VectorResult]:
        if not self.docs:
            return []
        q_h = hashlib.sha256(query.encode()).digest()
        q_vec = [(b / 255.0) - 0.5 for b in q_h[: self.dim]]
        scored: list[tuple[str, float]] = []
        for did, vec in self._vectors.items():
            dot = sum(a * b for a, b in zip(q_vec, vec))
            nq = sum(x * x for x in q_vec) ** 0.5
            nv = sum(y * y for y in vec) ** 0.5
            sim = dot / (nq * nv) if nq and nv else 0.0
            scored.append((did, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [VectorResult(doc_id=did, score=s) for did, s in scored[:top_k]]
