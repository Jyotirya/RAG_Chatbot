"""Generation quality evaluation for RAG outputs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


LLMScoreFn = Callable[[str, str, str, List[str]], Tuple[float, str]]


@dataclass
class GenerationEvalResult:
    query: str
    answer: str
    evidence_notes: List[str]
    retrieved_sources: List[str]
    grounding_score: float
    keyword_overlap_score: float
    llm_score: Optional[float]
    llm_comment: Optional[str]



def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_\-]+", (text or "").lower())



def _keyword_overlap(answer: str, expected_keywords: Iterable[str]) -> float:
    expected = [k.lower().strip() for k in expected_keywords if k and k.strip()]
    if not expected:
        return 0.0

    ans = answer.lower()
    hits = sum(1 for k in expected if k in ans)
    return hits / len(expected)



def _grounding_score(answer: str, retrieved_chunks: List[Dict[str, Any]]) -> float:
    """Heuristic grounding: fraction of answer tokens appearing in retrieved context."""
    if not answer.strip() or not retrieved_chunks:
        return 0.0

    context_text = " ".join(str(c.get("text", "")) for c in retrieved_chunks if isinstance(c, dict))
    context_vocab = set(_tokenize(context_text))
    answer_tokens = _tokenize(answer)
    if not answer_tokens:
        return 0.0

    overlap = sum(1 for tok in answer_tokens if tok in context_vocab)
    return overlap / len(answer_tokens)



def evaluate_generation(
    query: str,
    pipeline_output: Dict[str, Any],
    expected_keywords: List[str],
    llm_scorer: Optional[LLMScoreFn] = None,
) -> GenerationEvalResult:
    answer = str(pipeline_output.get("answer", "") or "")
    sources = [str(s) for s in (pipeline_output.get("sources", []) or []) if str(s).strip()]
    retrieved_chunks = pipeline_output.get("retrieved_chunks", []) or []

    evidence_notes_raw = pipeline_output.get("evidence_notes", []) or []
    evidence_notes = [str(x) for x in evidence_notes_raw if str(x).strip()]

    grounding = _grounding_score(answer, retrieved_chunks)
    keyword_score = _keyword_overlap(answer, expected_keywords)

    llm_score: Optional[float] = None
    llm_comment: Optional[str] = None
    if llm_scorer is not None:
        context_text = "\n".join(str(c.get("text", "")) for c in retrieved_chunks if isinstance(c, dict))
        llm_score, llm_comment = llm_scorer(query, answer, context_text, expected_keywords)

    return GenerationEvalResult(
        query=query,
        answer=answer,
        evidence_notes=evidence_notes,
        retrieved_sources=sources,
        grounding_score=grounding,
        keyword_overlap_score=keyword_score,
        llm_score=llm_score,
        llm_comment=llm_comment,
    )
