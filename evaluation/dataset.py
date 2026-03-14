"""Dataset models and loader for RAG evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List


@dataclass
class EvalQuery:
    """One evaluation sample."""

    query: str
    expected_documents: List[str]
    expected_keywords: List[str]


@dataclass
class EvalDataset:
    """Container for all evaluation samples."""

    samples: List[EvalQuery]



def _normalize_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    return [str(value).strip()] if str(value).strip() else []



def load_eval_dataset(path: str | Path) -> EvalDataset:
    """Load dataset from JSON file.

    Expected schema:
    [
      {
        "query": "...",
        "expected_documents": ["doc_id_1"],
        "expected_keywords": ["k1", "k2"]
      }
    ]
    """
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))

    # Support legacy project schema: {"qa_pairs": [{"question": ..., "documents": [...]}]}
    if isinstance(raw, dict) and isinstance(raw.get("qa_pairs"), list):
        raw = [
            {
                "query": item.get("question", ""),
                "expected_documents": item.get("documents", []),
                "expected_keywords": item.get("expected_keywords", []),
            }
            for item in raw["qa_pairs"]
        ]

    if not isinstance(raw, list):
        raise ValueError("Evaluation dataset must be a JSON array (or legacy qa_pairs object).")

    samples: List[EvalQuery] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset row {i} must be an object.")

        query = str(item.get("query", "")).strip()
        if not query:
            raise ValueError(f"Dataset row {i} missing non-empty 'query'.")

        samples.append(
            EvalQuery(
                query=query,
                expected_documents=_normalize_str_list(item.get("expected_documents")),
                expected_keywords=_normalize_str_list(item.get("expected_keywords")),
            )
        )

    return EvalDataset(samples=samples)
