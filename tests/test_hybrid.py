from __future__ import annotations

from rerank_hybrid import BM25, Candidate, HybridSearch, StubReranker, StubVectorStore


class RecordingReranker:
    def __init__(self):
        self.calls = 0

    def rerank(self, query, candidates, top_k=5):
        self.calls += 1
        return candidates[:top_k]


def test_hybrid_search_returns_ranked():
    bm25 = BM25()
    vec = StubVectorStore()
    reranker = RecordingReranker()
    hyb = HybridSearch(bm25, vec, reranker)

    docs = {
        "d1": "The capital of France is Paris.",
        "d2": "Python is a programming language.",
        "d3": "Paris is known for the Eiffel Tower.",
    }
    for did, text in docs.items():
        bm25.add(did, text)
        vec.add(did, text)

    results = hyb.search("capital of France", top_k=3)
    assert len(results) == 3
    assert reranker.calls == 1
    assert results[0].doc_id == "d1"


def test_stub_reranker_boosts_query_terms():
    reranker = StubReranker()
    c1 = Candidate(doc_id="a", text="Paris is the capital of France", score=0.1)
    c2 = Candidate(doc_id="b", text="Python programming language", score=0.9)
    ranked = reranker.rerank("capital of France", [c1, c2], top_k=2)
    assert ranked[0].doc_id == "a"
