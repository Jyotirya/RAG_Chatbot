"""Run evaluation/benchmark experiments for the RAG pipeline.

This script supports the project requirement:
- retrieval metrics (P@k, R@k, HitRate, MRR)
- generation metrics (grounding, keyword overlap, optional LLM scoring)
- multi-config experiment comparisons
"""

from __future__ import annotations

import argparse
from pathlib import Path

from document_loader import load_documents
from evaluation import ExperimentConfig, ExperimentRunner, load_eval_dataset
from evaluation.llama_pipeline_adapter import make_llama_pipeline_factory
from evaluation.reporting import write_reports
from llama_vector_store import EMBEDDING_MODEL_PRESETS, LlamaVectorIndexManager



def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation experiments")
    parser.add_argument(
        "--chunking-strategy",
        type=str,
        default="parent_child",
        choices=["parent_child", "flat"],
        help="Chunking strategy: parent_child or flat",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="mini_lm",
        choices=list(EMBEDDING_MODEL_PRESETS.keys()),
        help="Embedding model preset",
    )
    parser.add_argument(
        "--flat-chunk-size",
        type=int,
        default=400,
        help="Chunk size for flat chunking strategy",
    )
    args = parser.parse_args()

    root = Path(__file__).parent

    dataset_path = root / "queries.json"
    dataset = load_eval_dataset(dataset_path)

    # Build/load LlamaIndex vector index
    docs = load_documents(root, prefer_json=True)
    manager = LlamaVectorIndexManager(
        persist_dir=root / "data" / "vector_store",
        embed_model_name=args.embedding_model,
        chunking_strategy=args.chunking_strategy,
    )
    manager.flat_chunking.chunk_size = max(50, int(args.flat_chunk_size))
    index = manager.build_index(docs)

    pipeline_factory = make_llama_pipeline_factory(index=index)

    runner = ExperimentRunner(
        dataset=dataset,
        pipeline_factory=pipeline_factory,
        output_dir=root / "evaluation_results",
    )

    configs = [
        ExperimentConfig(
            name="baseline_translation",
            params={
                "similarity_top_k": 8,
                "fusion_top_k": 8,
                "neighbor_window": 2 if args.chunking_strategy == "parent_child" else 0,
                "translated_queries": 4,
                "per_query_top_k": 4,
                "enable_answer_generation": True,
                "skip_self_verification": False,
            },
        ),
        ExperimentConfig(
            name="translation_wider_per_query",
            params={
                "similarity_top_k": 8,
                "fusion_top_k": 8,
                "neighbor_window": 2 if args.chunking_strategy == "parent_child" else 0,
                "translated_queries": 4,
                "per_query_top_k": 6,
                "enable_answer_generation": True,
                "skip_self_verification": False,
            },
        ),
        ExperimentConfig(
            name="higher_topk_translation",
            params={
                "similarity_top_k": 12,
                "fusion_top_k": 12,
                "neighbor_window": 2 if args.chunking_strategy == "parent_child" else 0,
                "translated_queries": 5,
                "per_query_top_k": 5,
                "enable_answer_generation": True,
                "skip_self_verification": False,
            },
        ),
    ]

    results = runner.run_many(configs=configs, k=5, llm_scorer=None)
    write_reports(results, output_dir=root / "evaluation_results")

    print(
        f"Evaluation complete. See evaluation_results/ "
        f"(chunking={args.chunking_strategy}, embedding={manager.embed_model_name})"
    )


if __name__ == "__main__":
    main()
