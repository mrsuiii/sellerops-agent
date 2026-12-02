"""Metrics for document retrieval (``scripts/evaluate_retrieval.py``).

Answerable questions carry the id of the one document that answers them.
Unanswerable questions carry ``None``; a good system abstains on them (no hit,
or a top score below the threshold).
"""

from __future__ import annotations

from collections.abc import Sequence

from ..store.docs import Hit


def recall_at_k(ranked_doc_ids: Sequence[str], gold: str, k: int) -> float:
    return 1.0 if gold in ranked_doc_ids[:k] else 0.0


def reciprocal_rank(ranked_doc_ids: Sequence[str], gold: str) -> float:
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id == gold:
            return 1.0 / rank
    return 0.0


def abstains(hits: Sequence[Hit], threshold: float) -> bool:
    """No hit, or the best hit scores below ``threshold``."""
    return not hits or hits[0].score < threshold


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
