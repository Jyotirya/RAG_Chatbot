"""Per-query retrieval evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import re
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


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(text or "").lower())).strip()


def _title_tokens(text: str) -> List[str]:
    stop = {"the", "and", "for", "with", "from", "into", "that", "this", "are", "was", "model", "models"}
    toks = re.findall(r"[a-z0-9]{3,}", _norm(text))
    return [t for t in toks if t not in stop]


def _map_chunk_to_expected_by_content(chunk_text: str, expected_docs: Sequence[str]) -> str:
    """Map a retrieved chunk to the closest expected document title using content overlap."""
    tx = _norm(chunk_text)
    if not tx:
        return ""

    best = ""
    best_score = 0.0
    for exp in expected_docs:
        exp_norm = _norm(exp)
        if not exp_norm:
            continue
        if exp_norm in tx:
            return exp

        toks = _title_tokens(exp)
        if not toks:
            continue
        hit = sum(1 for t in toks if t in tx)
        score = hit / max(1, len(toks))
        if score > best_score:
            best_score = score
            best = exp

    return best if best_score >= 0.6 else ""



def parse_retrieval_payload(pipeline_output: Dict[str, Any]) -> tuple[List[str], List[str], List[float], List[str]]:
    """Extract chunk_ids, doc_ids, scores from pipeline output.

    Expected keys:
    - retrieved_chunks: list of dicts with optional keys chunk_id/document_id/score
    - sources: optional list of source doc ids
    """
    retrieved_chunks = pipeline_output.get("retrieved_chunks", []) or []

    chunk_ids: List[str] = []
    doc_ids: List[str] = []
    scores: List[float] = []
    texts: List[str] = []

    for idx, item in enumerate(retrieved_chunks):
        if not isinstance(item, dict):
            continue
        chunk_id = str(item.get("chunk_id") or item.get("id") or f"chunk_{idx}")
        doc_id = str(
            item.get("document_title")
            or item.get("document_id")
            or item.get("doc_id")
            or item.get("source")
            or ""
        )
        score = _safe_float(item.get("score", item.get("retrieval_score", 0.0)))
        text = str(item.get("text") or "")

        chunk_ids.append(chunk_id)
        if doc_id:
            doc_ids.append(doc_id)
        scores.append(score)
        texts.append(text)

    if not doc_ids:
        doc_ids = [str(s) for s in (pipeline_output.get("sources", []) or []) if str(s).strip()]

    return chunk_ids, doc_ids, scores, texts



def evaluate_retrieval(sample: EvalQuery, pipeline_output: Dict[str, Any], k: int = 5) -> RetrievalEvalResult:
    chunk_ids, doc_ids, scores, texts = parse_retrieval_payload(pipeline_output)
    expected_list = [d.strip() for d in sample.expected_documents if d.strip()]
    expected = set(expected_list)

    # If direct label matching fails due to internal-id vs title mismatch,
    # map retrieved chunks to expected document titles using chunk content.
    norm_expected = {_norm(x) for x in expected}
    has_direct_match = any(_norm(d) in norm_expected for d in doc_ids)
    if expected and not has_direct_match:
        mapped_doc_ids: List[str] = []
        for i, d in enumerate(doc_ids):
            d_norm = _norm(d)
            if d_norm in norm_expected:
                mapped_doc_ids.append(next(x for x in expected if _norm(x) == d_norm))
                continue
            chunk_text = texts[i] if i < len(texts) else ""
            mapped = _map_chunk_to_expected_by_content(chunk_text, expected_list)
            mapped_doc_ids.append(mapped if mapped else d)
        doc_ids = mapped_doc_ids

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
