"""LlamaIndex adapter that returns output schema expected by evaluator.

Returned schema:
{
  "answer": "...",
  "sources": [...],
  "retrieved_chunks": [
      {"chunk_id": ..., "document_id": ..., "score": ..., "text": ...}
  ]
}
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from chain_of_note import ChainOfNoteConfig, ChainOfNoteGenerator
from llama_retrieval import LlamaHybridRetriever, TranslatedLlamaRetriever
from llm_adapters import make_openai_adapter
from query_translator import QueryTranslator


@dataclass
class LlamaPipelineConfig:
    similarity_top_k: int = 8
    fusion_top_k: int = 8
    neighbor_window: int = 2
    translated_queries: int = 4
    per_query_top_k: int = 4
    enable_answer_generation: bool = True
    skip_self_verification: bool = False
    answer_model: Optional[str] = None
    use_precomputed_notes: bool = False


class LlamaPipelineRunner:
    """Callable pipeline runner used by ExperimentRunner."""

    def __init__(self, index, cfg: LlamaPipelineConfig):
        self.index = index
        self.cfg = cfg

        self.hybrid = LlamaHybridRetriever(
            index=index,
            similarity_top_k=cfg.similarity_top_k,
            fusion_top_k=cfg.fusion_top_k,
            neighbor_window=cfg.neighbor_window,
        )

        # Query translation is mandatory.
        self.translated = TranslatedLlamaRetriever(
            hybrid_retriever=self.hybrid,
            query_translator=QueryTranslator(),
            translated_queries=cfg.translated_queries,
            per_query_top_k=cfg.per_query_top_k,
        )

        self.answer_generator: Optional[ChainOfNoteGenerator] = None
        if cfg.enable_answer_generation:
            try:
                llm_fn = make_openai_adapter(model=cfg.answer_model)
                self.answer_generator = ChainOfNoteGenerator(
                    llm_fn=llm_fn,
                    config=ChainOfNoteConfig(
                        skip_verification=cfg.skip_self_verification,
                        include_raw_outputs=False,
                        allow_precomputed_evidence=cfg.use_precomputed_notes,
                    ),
                )
            except Exception:
                # If model setup fails, keep retrieval-only behavior.
                self.answer_generator = None

    def __call__(self, query: str) -> Dict[str, Any]:
        nodes = self.translated.retrieve(query)

        retrieved_chunks: List[Dict[str, Any]] = []
        sources: List[str] = []
        context_chunks: List[Dict[str, str]] = []
        precomputed_notes: List[Dict[str, str]] = []
        for i, n in enumerate(nodes):
            node = getattr(n, "node", None)
            meta = getattr(node, "metadata", {}) if node is not None else {}
            doc_id = str(meta.get("document_id") or meta.get("doc_id") or meta.get("source") or "")
            doc_title = str(meta.get("title") or "")
            section_title = str(meta.get("section_title") or meta.get("section") or "chunk")
            text = (node.get_content() if node is not None else "") or ""
            pre_note = str(meta.get("precomputed_note") or "").strip()

            if doc_id:
                sources.append(doc_id)

            retrieved_chunks.append(
                {
                    "chunk_id": str(getattr(node, "node_id", f"chunk_{i}")),
                    "document_id": doc_id,
                    "document_title": doc_title,
                    "score": float(getattr(n, "score", 0.0) or 0.0),
                    "text": text,
                }
            )
            context_chunks.append(
                {
                    "document_id": doc_id or str(getattr(node, "node_id", f"chunk_{i}")),
                    "section_title": section_title,
                    "text": text,
                }
            )
            if pre_note:
                precomputed_notes.append(
                    {
                        "note_id": f"PN{i+1}",
                        "text": pre_note,
                        "source_id": doc_id or str(getattr(node, "node_id", f"chunk_{i}")),
                        "section": section_title,
                    }
                )

        answer = ""
        evidence_notes: List[str] = []
        confidence = ""
        was_revised = False

        if self.answer_generator is not None and context_chunks:
            try:
                result = self.answer_generator.generate(
                    query,
                    context_chunks,
                    precomputed_notes=precomputed_notes,
                )
                answer = result.answer
                evidence_notes = [n.text for n in result.evidence_notes]
                confidence = result.confidence
                was_revised = result.was_revised
                sources = list(dict.fromkeys((sources or []) + (result.sources or [])))
            except Exception:
                # Keep retrieval output even if generation fails.
                pass

        return {
            "answer": answer,
            "sources": list(dict.fromkeys(sources)),
            "retrieved_chunks": retrieved_chunks,
            "evidence_notes": evidence_notes,
            "confidence": confidence,
            "was_revised": was_revised,
        }


def make_llama_pipeline_factory(index):
    """Factory compatible with ExperimentRunner(pipeline_factory=...)."""

    def _factory(params: Dict[str, Any]):
        cfg = LlamaPipelineConfig(
            similarity_top_k=int(params.get("similarity_top_k", 8)),
            fusion_top_k=int(params.get("fusion_top_k", 8)),
            neighbor_window=int(params.get("neighbor_window", 2)),
            translated_queries=int(params.get("translated_queries", 4)),
            per_query_top_k=int(params.get("per_query_top_k", 4)),
            enable_answer_generation=bool(params.get("enable_answer_generation", True)),
            skip_self_verification=bool(params.get("skip_self_verification", False)),
            answer_model=params.get("answer_model"),
            use_precomputed_notes=bool(params.get("use_precomputed_notes", False)),
        )
        return LlamaPipelineRunner(index=index, cfg=cfg)

    return _factory
