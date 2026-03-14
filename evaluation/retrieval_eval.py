"""Per-query retrieval evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from .dataset import EvalQuery
from .metrics import hit_rate_at_k, precision_at_k, recall_at_k, reciprocal_rank


@dataclass
class RetrievalEvalResult:
    query: str
    retrieved_chunk_ids: List[str]
    retrieved_doc_ids: List[str]
    retrieved_scores: List[float]
    precision_at_k: float
    recall_at_k: float
    hit_rate: float
    reciprocal_rank: float



def _safe_float(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return 0.0



def parse_retrieval_payload(pipeline_output: Dict[str, Any]) -> tuple[List[str], List[str], List[float]]:
    """Extract chunk_ids, doc_ids, scores from pipeline output.

    Expected keys:
    - retrieved_chunks: list of dicts with optional keys chunk_id/document_id/score
    - sources: optional list of source doc ids
    """
    retrieved_chunks = pipeline_output.get("retrieved_chunks", []) or []

    chunk_ids: List[str] = []
    doc_ids: List[str] = []
    scores: List[float] = []

    for idx, item in enumerate(retrieved_chunks):
        if not isinstance(item, dict):
            continue
        chunk_id = str(item.get("chunk_id") or item.get("id") or f"chunk_{idx}")
        doc_id = str(item.get("document_id") or item.get("doc_id") or item.get("source") or "")
        score = _safe_float(item.get("score", item.get("retrieval_score", 0.0)))

        chunk_ids.append(chunk_id)
        if doc_id:
            doc_ids.append(doc_id)
        scores.append(score)

    if not doc_ids:
        doc_ids = [str(s) for s in (pipeline_output.get("sources", []) or []) if str(s).strip()]

    return chunk_ids, doc_ids, scores



def evaluate_retrieval(sample: EvalQuery, pipeline_output: Dict[str, Any], k: int = 5) -> RetrievalEvalResult:
    chunk_ids, doc_ids, scores = parse_retrieval_payload(pipeline_output)
    expected = {d.strip() for d in sample.expected_documents if d.strip()}

    return RetrievalEvalResult(
        query=sample.query,
        retrieved_chunk_ids=chunk_ids,
        retrieved_doc_ids=doc_ids,
        retrieved_scores=scores,
        precision_at_k=precision_at_k(doc_ids, expected, k=k),
        recall_at_k=recall_at_k(doc_ids, expected, k=k),
        hit_rate=hit_rate_at_k(doc_ids, expected, k=k),
        reciprocal_rank=reciprocal_rank(doc_ids, expected),
    )
