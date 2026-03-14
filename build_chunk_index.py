"""Pre-build chunked vector index for faster query-time runs.

This script prepares chunks + embeddings once and stores them in Chroma.
It also writes precomputed extractive notes into chunk metadata so query-time
Chain-of-Note can skip expensive Stage-1 evidence extraction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from document_loader import load_documents
from llama_vector_store import EMBEDDING_MODEL_PRESETS, LlamaVectorIndexManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Build chunk index ahead of querying")
    parser.add_argument(
        "--chunking-strategy",
        type=str,
        default="parent_child",
        choices=["parent_child", "flat"],
        help="Chunking strategy",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="mini_lm",
        choices=list(EMBEDDING_MODEL_PRESETS.keys()),
        help="Embedding preset",
    )
    parser.add_argument(
        "--flat-chunk-size",
        type=int,
        default=400,
        help="Chunk size for flat mode",
    )
    parser.add_argument(
        "--persist-dir",
        type=str,
        default="data/vector_store",
        help="Chroma persist directory",
    )
    args = parser.parse_args()

    root = Path(__file__).parent
    docs = load_documents(root, prefer_json=True)

    manager = LlamaVectorIndexManager(
        persist_dir=root / args.persist_dir,
        embed_model_name=args.embedding_model,
        chunking_strategy=args.chunking_strategy,
    )
    manager.flat_chunking.chunk_size = max(50, int(args.flat_chunk_size))
    index = manager.build_index(docs)

    print(f"Indexed {len(docs)} documents")
    print(f"chunking={args.chunking_strategy}")
    print(f"embedding={manager.embed_model_name}")
    print(f"persist_dir={root / args.persist_dir}")
    print(f"hierarchy_enabled={bool(getattr(index, '_rag_hierarchy', {}))}")


if __name__ == "__main__":
    main()
