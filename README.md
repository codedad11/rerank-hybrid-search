# rerank-hybrid-search

Reranking and hybrid search: BM25 keyword search + vector similarity + cross-encoder reranking.

> Pilot project — offline-first stubs. Real embedding/reranking models can be swapped in later.

## Pipeline

1. **BM25** — keyword-based scoring (term frequency + inverse document frequency).
2. **Vector** — stub semantic similarity (hash-based; swap for real embeddings).
3. **Hybrid fusion** — weighted combination of BM25 + vector scores.
4. **Reranker** — cross-encoder style boost for query-term matches (stub).

## Install

```bash
pip install -e .
```

## Quick start

```python
from rerank_hybrid import BM25, HybridSearch, StubReranker, StubVectorStore

bm25 = BM25()
vec = StubVectorStore()
hyb = HybridSearch(bm25, vec, StubReranker())

for did, text in {"d1": "Paris is the capital of France.", "d2": "Python is a language."}.items():
    bm25.add(did, text)
    vec.add(did, text)

results = hyb.search("capital of France", top_k=3)
for r in results:
    print(r.doc_id, round(r.final_score, 3), r.text)
```

## Run tests

```bash
pip install pytest
pytest
```

## Roadmap

- Real embedding model (sentence-transformers, Ollama)
- Real cross-encoder (colBERT, BGE-reranker)
- Persistent index (LanceDB, Qdrant, Chroma)
- Reciprocal Rank Fusion (RRF) alternative to weighted sum
