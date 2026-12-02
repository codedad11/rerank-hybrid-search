from __future__ import annotations

from dataclasses import dataclass

from .reranker import Candidate


@dataclass
class SearchResult:
    doc_id: str
    text: str
    bm25_score: float
    vector_score: float
    final_score: float


class HybridSearch:
    def __init__(self, bm25, vector, reranker, alpha: float = 0.5):
        self.bm25 = bm25
        self.vector = vector
        self.reranker = reranker
        self.alpha = alpha

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        bm25_res = {r.doc_id: r.score for r in self.bm25.search(query, top_k=20)}
        vec_res = {r.doc_id: r.score for r in self.vector.search(query, top_k=20)}

        all_ids = set(bm25_res) | set(vec_res)
        results: list[SearchResult] = []
        for did in all_ids:
            b = bm25_res.get(did, 0.0)
            v = vec_res.get(did, 0.0)
            final = self.alpha * b + (1 - self.alpha) * v
            results.append(
                SearchResult(
                    doc_id=did,
                    text=self.bm25.docs.get(did, self.vector.docs.get(did, "")),
                    bm25_score=b,
                    vector_score=v,
                    final_score=final,
                )
            )

        results.sort(key=lambda r: r.final_score, reverse=True)
        candidates = [Candidate(doc_id=r.doc_id, text=r.text, score=r.final_score) for r in results]
        reranked = self.reranker.rerank(query, candidates, top_k=top_k)
        return [
            SearchResult(
                doc_id=c.doc_id,
                text=c.text,
                bm25_score=next((r.bm25_score for r in results if r.doc_id == c.doc_id), 0.0),
                vector_score=next((r.vector_score for r in results if r.doc_id == c.doc_id), 0.0),
                final_score=c.score,
            )
            for c in reranked
        ]
