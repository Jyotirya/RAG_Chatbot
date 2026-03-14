"""Run full RAG pipeline: query translation + hybrid retrieval + final answer."""

from __future__ import annotations

import argparse
from pathlib import Path

from document_loader import load_documents
from evaluation.llama_pipeline_adapter import make_llama_pipeline_factory
from llama_vector_store import EMBEDDING_MODEL_PRESETS, LlamaVectorIndexManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full RAG QA pipeline")
    parser.add_argument(
        "--query",
        type=str,
        default="limitations of retrieval augmented generation",
        help="User question",
    )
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
    parser.add_argument(
        "--neighbor-window",
        type=int,
        default=None,
        help="Neighbor expansion window for parent_child strategy (default 2).",
    )
    parser.add_argument(
        "--reuse-index",
        action="store_true",
        help="Load existing persisted index if available (faster startup).",
    )
    args = parser.parse_args()

    project_root = Path(__file__).parent
    docs = load_documents(project_root, prefer_json=True)
    print(f"Loaded {len(docs)} document(s) for indexing")

    neighbor_window = args.neighbor_window
    if neighbor_window is None:
        neighbor_window = 2 if args.chunking_strategy == "parent_child" else 0

    manager = LlamaVectorIndexManager(
        persist_dir=project_root / "data" / "vector_store",
        embed_model_name=args.embedding_model,
        chunking_strategy=args.chunking_strategy,
    )
    manager.flat_chunking.chunk_size = max(50, int(args.flat_chunk_size))
    if args.reuse_index and manager.has_existing_index():
        index = manager.load_index()
        if args.chunking_strategy == "parent_child" and neighbor_window > 0:
            # Loaded index does not include runtime hierarchy reconstruction.
            neighbor_window = 0
            print("Loaded persisted index; disabling neighbor expansion for this run.")
    else:
        index = manager.build_index(docs)

    pipeline = make_llama_pipeline_factory(index=index)(
        {
            "similarity_top_k": 8,
            "fusion_top_k": 8,
            "neighbor_window": max(0, int(neighbor_window)),
            "translated_queries": 4,
            "per_query_top_k": 4,
            "enable_answer_generation": True,
            "skip_self_verification": False,
        }
    )

    print(
        f"Using chunking={args.chunking_strategy}, "
        f"embedding={manager.embed_model_name}, neighbor_window={max(0, int(neighbor_window))}"
    )

    output = pipeline(args.query)

    print(f"\nQuery: {args.query}\n")
    print("Final Answer:")
    print(output.get("answer", "") or "(No answer generated)")
    print(f"\nSources: {output.get('sources', [])}")
    print(f"Confidence: {output.get('confidence', '')}")
    print(f"Self-verified revision applied: {output.get('was_revised', False)}")

    chunks = output.get("retrieved_chunks", []) or []
    if chunks:
        print("\nTop retrieved chunks:")
        for i, c in enumerate(chunks[:5], start=1):
            text = str(c.get("text", "")).strip().replace("\n", " ")
            score = float(c.get("score", 0.0) or 0.0)
            doc = c.get("document_id", "")
            print(f"[{i}] score={score:.4f} | doc={doc} | {text[:200]}...")


if __name__ == "__main__":
    main()
