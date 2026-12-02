from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Candidate:
    doc_id: str
    text: str
    score: float


class CrossEncoderReranker:
    def rerank(self, query: str, candidates: list[Candidate], top_k: int = 5) -> list[Candidate]:
        raise NotImplementedError


class StubReranker(CrossEncoderReranker):
    def rerank(self, query: str, candidates: list[Candidate], top_k: int = 5) -> list[Candidate]:
        q_terms = set(query.lower().split())
        for c in candidates:
            c_text = c.text.lower()
            boost = sum(1 for t in q_terms if t in c_text) / max(len(q_terms), 1)
            c.score = c.score + boost * 1.0
        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:top_k]
