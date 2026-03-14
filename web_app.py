"""Streamlit web app for the local RAG workflow.

Covers the terminal workflow in a UI:
- Parse PDFs -> JSON
- Build chunk index (chunks + embeddings + precomputed notes)
- Ask a query and view final answer + retrieved chunks
- Run evaluation and inspect summary metrics
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from document_loader import load_documents
from evaluation import ExperimentConfig, ExperimentRunner, load_eval_dataset
from evaluation.llama_pipeline_adapter import make_llama_pipeline_factory
from evaluation.reporting import write_reports
from llama_vector_store import EMBEDDING_MODEL_PRESETS, LlamaVectorIndexManager
from pdf_parser import parse_pdf_folder


ROOT = Path(__file__).parent


def _manager_from_ui(
    persist_dir: str,
    embedding_model: str,
    chunking_strategy: str,
    flat_chunk_size: int,
) -> LlamaVectorIndexManager:
    manager = LlamaVectorIndexManager(
        persist_dir=ROOT / persist_dir,
        embed_model_name=embedding_model,
        chunking_strategy=chunking_strategy,
    )
    manager.flat_chunking.chunk_size = max(50, int(flat_chunk_size))
    return manager


def _index_status(manager: LlamaVectorIndexManager) -> str:
    try:
        count = int(manager.chroma_collection.count())
    except Exception:
        count = 0
    return f"existing_index={count > 0}, vector_count={count}"


def _run_query(
    manager: LlamaVectorIndexManager,
    query: str,
    similarity_top_k: int,
    fusion_top_k: int,
    neighbor_window: int,
    translated_queries: int,
    per_query_top_k: int,
    enable_answer_generation: bool,
    skip_self_verification: bool,
    answer_model: str,
    reuse_index: bool,
) -> Dict[str, Any]:
    docs = load_documents(ROOT, prefer_json=True)

    if reuse_index and manager.has_existing_index():
        index = manager.load_index()
        if neighbor_window > 0 and manager.chunking_strategy == "parent_child":
            # Hierarchy data is only attached when building in-memory in current session.
            neighbor_window = 0
    else:
        index = manager.build_index(docs)

    pipeline = make_llama_pipeline_factory(index=index)(
        {
            "similarity_top_k": int(similarity_top_k),
            "fusion_top_k": int(fusion_top_k),
            "neighbor_window": int(max(0, neighbor_window)),
            "translated_queries": int(translated_queries),
            "per_query_top_k": int(per_query_top_k),
            "enable_answer_generation": bool(enable_answer_generation),
            "skip_self_verification": bool(skip_self_verification),
            "answer_model": (answer_model.strip() or None),
        }
    )
    return pipeline(query)


def _run_evaluation(
    manager: LlamaVectorIndexManager,
    dataset_path: str,
    output_dir: str,
    neighbor_window: int,
    disable_answer_generation: bool,
    skip_self_verification: bool,
    reuse_index: bool,
) -> List[Dict[str, Any]]:
    docs = load_documents(ROOT, prefer_json=True)

    if reuse_index and manager.has_existing_index():
        index = manager.load_index()
    else:
        index = manager.build_index(docs)

    dataset = load_eval_dataset(ROOT / dataset_path)
    runner = ExperimentRunner(
        dataset=dataset,
        pipeline_factory=make_llama_pipeline_factory(index=index),
        output_dir=ROOT / output_dir,
    )

    configs = [
        ExperimentConfig(
            name="baseline_translation",
            params={
                "similarity_top_k": 8,
                "fusion_top_k": 8,
                "neighbor_window": int(max(0, neighbor_window)),
                "translated_queries": 4,
                "per_query_top_k": 4,
                "enable_answer_generation": not disable_answer_generation,
                "skip_self_verification": bool(skip_self_verification),
            },
        ),
        ExperimentConfig(
            name="translation_wider_per_query",
            params={
                "similarity_top_k": 8,
                "fusion_top_k": 8,
                "neighbor_window": int(max(0, neighbor_window)),
                "translated_queries": 4,
                "per_query_top_k": 6,
                "enable_answer_generation": not disable_answer_generation,
                "skip_self_verification": bool(skip_self_verification),
            },
        ),
        ExperimentConfig(
            name="higher_topk_translation",
            params={
                "similarity_top_k": 12,
                "fusion_top_k": 12,
                "neighbor_window": int(max(0, neighbor_window)),
                "translated_queries": 5,
                "per_query_top_k": 5,
                "enable_answer_generation": not disable_answer_generation,
                "skip_self_verification": bool(skip_self_verification),
            },
        ),
    ]

    results = runner.run_many(configs=configs, k=5, llm_scorer=None)
    write_reports(results, output_dir=ROOT / output_dir)

    return [
        {
            "experiment_name": r.experiment_name,
            "precision_at_5": r.precision_at_5,
            "recall_at_5": r.recall_at_5,
            "hit_rate": r.hit_rate,
            "mrr": r.mrr,
            "avg_grounding_score": r.avg_grounding_score,
            "avg_keyword_overlap": r.avg_keyword_overlap,
            "average_answer_score": r.average_answer_score,
        }
        for r in results
    ]


def main() -> None:
    st.set_page_config(page_title="RAG Pipeline UI", layout="wide")
    st.title("AI Research RAG Pipeline")
    st.caption("PDF -> JSON -> chunks+notes -> retrieval -> Chain-of-Note -> evaluation")

    with st.sidebar:
        st.header("Global Options")
        chunking_strategy = st.selectbox("Chunking strategy", ["parent_child", "flat"], index=0)
        embedding_model = st.selectbox("Embedding model", list(EMBEDDING_MODEL_PRESETS.keys()), index=0)
        flat_chunk_size = st.number_input("Flat chunk size", min_value=50, value=400, step=50)
        persist_dir = st.text_input("Persist directory", value="data/vector_store")
        reuse_index = st.checkbox("Reuse existing index", value=True)

        st.divider()
        st.subheader("Retrieval/Generation")
        similarity_top_k = st.number_input("similarity_top_k", min_value=1, value=8)
        fusion_top_k = st.number_input("fusion_top_k", min_value=1, value=8)
        default_neighbor = 2 if chunking_strategy == "parent_child" else 0
        neighbor_window = st.number_input("neighbor_window", min_value=0, value=default_neighbor)
        translated_queries = st.number_input("translated_queries", min_value=1, value=4)
        per_query_top_k = st.number_input("per_query_top_k", min_value=1, value=4)
        enable_answer_generation = st.checkbox("Enable answer generation", value=True)
        skip_self_verification = st.checkbox("Skip self verification", value=False)
        answer_model = st.text_input("Answer model override (optional)", value="")

    manager = _manager_from_ui(
        persist_dir=persist_dir,
        embedding_model=embedding_model,
        chunking_strategy=chunking_strategy,
        flat_chunk_size=int(flat_chunk_size),
    )

    tab_parse, tab_index, tab_query, tab_eval = st.tabs(
        ["1) Parse PDFs", "2) Build Chunks + Notes", "3) Ask Query", "4) Evaluation"]
    )

    with tab_parse:
        st.subheader("Parse PDFs to JSON")
        in_dir = st.text_input("PDF folder", value="ai_rag_papers")
        out_dir = st.text_input("JSON output folder", value="parsed_papers")
        if st.button("Parse PDFs"):
            with st.spinner("Parsing PDFs..."):
                docs = parse_pdf_folder(ROOT / in_dir, output_folder=ROOT / out_dir)
            st.success(f"Parsed {len(docs)} PDF(s) -> {out_dir}")

    with tab_index:
        st.subheader("Build chunk index (chunks + embeddings + precomputed notes)")
        st.info(f"Index status: {_index_status(manager)}")
        if st.button("Build/Rebuild Index"):
            with st.spinner("Building index..."):
                docs = load_documents(ROOT, prefer_json=True)
                idx = manager.build_index(docs)
            st.success("Index build complete")
            st.write(
                {
                    "documents": len(docs),
                    "chunking_strategy": chunking_strategy,
                    "embedding_model": manager.embed_model_name,
                    "vector_count": int(manager.chroma_collection.count()),
                    "hierarchy_enabled": bool(getattr(idx, "_rag_hierarchy", {})),
                    "precomputed_notes": True,
                }
            )

    with tab_query:
        st.subheader("Ask a query")
        query = st.text_area("Query", value="What are key limitations of retrieval augmented generation?")
        if st.button("Run Query"):
            with st.spinner("Running pipeline..."):
                output = _run_query(
                    manager=manager,
                    query=query,
                    similarity_top_k=int(similarity_top_k),
                    fusion_top_k=int(fusion_top_k),
                    neighbor_window=int(neighbor_window),
                    translated_queries=int(translated_queries),
                    per_query_top_k=int(per_query_top_k),
                    enable_answer_generation=bool(enable_answer_generation),
                    skip_self_verification=bool(skip_self_verification),
                    answer_model=answer_model,
                    reuse_index=bool(reuse_index),
                )

            st.markdown("### Final Answer")
            st.write(output.get("answer", "") or "(No answer generated)")
            st.write({
                "confidence": output.get("confidence", ""),
                "was_revised": output.get("was_revised", False),
                "sources": output.get("sources", []),
                "evidence_notes_count": len(output.get("evidence_notes", []) or []),
            })

            chunks = output.get("retrieved_chunks", []) or []
            if chunks:
                st.markdown("### Retrieved Chunks")
                st.dataframe(chunks)

            notes = output.get("evidence_notes", []) or []
            if notes:
                st.markdown("### Evidence Notes")
                for i, n in enumerate(notes, start=1):
                    st.write(f"{i}. {n}")

    with tab_eval:
        st.subheader("Run Evaluation")
        dataset_path = st.text_input("Dataset path", value="queries.json")
        output_dir = st.text_input("Evaluation output dir", value="evaluation_results")
        disable_answer_generation = st.checkbox("Disable answer generation (retrieval-only eval)", value=False)
        if st.button("Run Evaluation"):
            with st.spinner("Running evaluation..."):
                summary_rows = _run_evaluation(
                    manager=manager,
                    dataset_path=dataset_path,
                    output_dir=output_dir,
                    neighbor_window=int(neighbor_window),
                    disable_answer_generation=bool(disable_answer_generation),
                    skip_self_verification=bool(skip_self_verification),
                    reuse_index=bool(reuse_index),
                )
            st.success(f"Evaluation complete. Results written to {output_dir}/")
            st.dataframe(summary_rows)

        if st.button("Load Latest Evaluation Summary"):
            summary_path = ROOT / output_dir / "summary.json"
            if not summary_path.exists():
                st.warning(f"No summary found at {summary_path}")
            else:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
                st.dataframe(payload)


if __name__ == "__main__":
    main()
