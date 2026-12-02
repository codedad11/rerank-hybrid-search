"""Reranking and hybrid search.

Offline-first scaffold: BM25 keyword search, stub vector similarity,
hybrid fusion, and cross-encoder reranking. Swap in real models for production.
"""

from .bm25 import BM25
from .hybrid import HybridSearch, SearchResult
from .reranker import Candidate, CrossEncoderReranker, StubReranker
from .vector import StubVectorStore

__all__ = ["BM25", "Candidate", "HybridSearch", "SearchResult", "CrossEncoderReranker", "StubReranker", "StubVectorStore"]
__version__ = "0.1.0"
