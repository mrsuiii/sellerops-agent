"""Semantic retrieval for the buyer FAQ: dense embeddings, and BM25 + dense fused with RRF.

The embedder is injected (``Embedder``), so the index does not depend on a provider
(``embeddings.make_embedder`` builds the NVIDIA one).

Reciprocal Rank Fusion: each ranking contributes ``1 / (k + rank)`` per document.
A document that several rankings place high wins even if no single ranking puts it first.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Protocol

from .docs import Doc, DocIndex, Hit, chunk_doc

RRF_K = 60


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class DenseIndex:
    """Cosine similarity between the query and each chunk; documents ranked by best chunk."""

    def __init__(self, docs: Iterable[Doc], embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunks = [chunk for doc in docs for chunk in chunk_doc(doc)]
        texts = [f"{c.title}\n{c.heading}\n{c.text}" for c in self.chunks]
        self.vectors = [_normalize(v) for v in embedder.embed_documents(texts)] if texts else []

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if not self.chunks or not query.strip():
            return []
        q = _normalize(self.embedder.embed_query(query))
        best: dict[str, Hit] = {}
        for chunk, vector in zip(self.chunks, self.vectors, strict=True):
            score = _dot(q, vector)
            current = best.get(chunk.doc_id)
            if current is None or score > current.score:
                best[chunk.doc_id] = Hit(chunk.doc_id, score, chunk.heading, chunk.text)
        return sorted(best.values(), key=lambda hit: hit.score, reverse=True)[:k]


def rrf_fuse(rankings: Sequence[Sequence[Hit]], k: int = RRF_K, top: int = 5) -> list[Hit]:
    """Fuse rankings of documents. The score of a fused hit is its RRF score."""
    fused: dict[str, float] = {}
    first: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            fused[hit.doc_id] = fused.get(hit.doc_id, 0.0) + 1.0 / (k + rank)
            first.setdefault(hit.doc_id, hit)
    hits = [Hit(doc_id, score, first[doc_id].heading, first[doc_id].text) for doc_id, score in fused.items()]
    return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top]


class HybridIndex:
    """BM25 (lexical) and dense (semantic) fused with RRF."""

    def __init__(self, docs: Sequence[Doc], embedder: Embedder, pool: int = 20) -> None:
        self.lexical = DocIndex(docs)
        self.dense = DenseIndex(docs, embedder)
        self.chunks = self.dense.chunks  # same chunking as the lexical index
        self.docs = self.lexical.docs  # known document ids (citation checks)
        self.pool = pool

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return rrf_fuse([self.lexical.search(query, self.pool), self.dense.search(query, self.pool)], top=k)
