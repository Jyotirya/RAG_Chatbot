"""Retrieval metric utilities."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Set



def precision_at_k(retrieved_doc_ids: Sequence[str], expected_doc_ids: Set[str], k: int) -> float:
    top = list(retrieved_doc_ids[:k])
    if not top:
        return 0.0
    hits = sum(1 for d in top if d in expected_doc_ids)
    return hits / len(top)



def recall_at_k(retrieved_doc_ids: Sequence[str], expected_doc_ids: Set[str], k: int) -> float:
    if not expected_doc_ids:
        return 0.0
    top = list(retrieved_doc_ids[:k])
    hits = len({d for d in top if d in expected_doc_ids})
    return hits / len(expected_doc_ids)



def hit_rate_at_k(retrieved_doc_ids: Sequence[str], expected_doc_ids: Set[str], k: int) -> float:
    return 1.0 if any(d in expected_doc_ids for d in retrieved_doc_ids[:k]) else 0.0



def reciprocal_rank(retrieved_doc_ids: Sequence[str], expected_doc_ids: Set[str]) -> float:
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected_doc_ids:
            return 1.0 / rank
    return 0.0



def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0
