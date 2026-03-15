"""LlamaIndex vector store helpers (Chroma-backed).

Supported chunking strategies:
- parent_child: hierarchical parent/child chunks (+ neighbor expansion support)
- flat: normal fixed-size chunks (default ~400 tokens)

Supported embedding presets:
- mini_lm: sentence-transformers/all-MiniLM-L6-v2
- bge_base: BAAI/bge-base-en-v1.5
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
import time
from typing import Dict, List, Tuple

import chromadb
from llama_index.core import Document
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore


logger = logging.getLogger(__name__)


@dataclass
class ChunkingConfig:
    """Config for hierarchical (parent-child) chunking."""

    parent_chunk_size: int = 1200
    parent_chunk_overlap: int = 120
    child_chunk_size: int = 320
    child_chunk_overlap: int = 40


@dataclass
class FlatChunkingConfig:
    """Config for standard flat chunking."""

    chunk_size: int = 400
    chunk_overlap: int = 40


EMBEDDING_MODEL_PRESETS: Dict[str, str] = {
    "mini_lm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge_base": "BAAI/bge-base-en-v1.5",
}


def resolve_embedding_model_name(embed_model_name: str) -> str:
    """Resolve preset name to full HF model id; pass-through custom names."""
    key = (embed_model_name or "").strip()
    return EMBEDDING_MODEL_PRESETS.get(key, key or EMBEDDING_MODEL_PRESETS["mini_lm"])


class LlamaVectorIndexManager:
    """Build/load a LlamaIndex `VectorStoreIndex` over PDF documents."""

    def __init__(
        self,
        persist_dir: str | Path = "data/vector_store",
        collection_name: str = "rag_papers",
        embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunking_strategy: str = "parent_child",
        chunking: ChunkingConfig | None = None,
        flat_chunking: FlatChunkingConfig | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir).resolve()
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.chunking_strategy = (chunking_strategy or "parent_child").strip().lower()
        self.chunking = chunking or ChunkingConfig()
        self.flat_chunking = flat_chunking or FlatChunkingConfig()

        if self.chunking_strategy not in {"parent_child", "flat"}:
            raise ValueError("chunking_strategy must be one of: parent_child, flat")

        self.embed_model_name = resolve_embedding_model_name(embed_model_name)

        self.embed_model = HuggingFaceEmbedding(model_name=self.embed_model_name)
        Settings.embed_model = self.embed_model

        # Chroma can occasionally throw KeyError in shared client registry
        # under rapid reruns (e.g., Streamlit). Retry once.
        self.chroma_client = None
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                self.chroma_client = chromadb.PersistentClient(path=str(self.persist_dir))
                break
            except KeyError as e:
                last_error = e
                logger.warning("PersistentClient init KeyError on attempt %s: %s", attempt + 1, e)
                time.sleep(0.15)

        if self.chroma_client is None:
            raise RuntimeError(f"Failed to initialize Chroma PersistentClient: {last_error}")

        self.chroma_collection = self.chroma_client.get_or_create_collection(collection_name)
        self.vector_store = ChromaVectorStore(chroma_collection=self.chroma_collection)
        self.storage_context = StorageContext.from_defaults(vector_store=self.vector_store)

    def _refresh_handles(self) -> None:
        """Rebind collection/vector-store handles (for stale Streamlit sessions)."""
        self.chroma_collection = self.chroma_client.get_or_create_collection(self.collection_name)
        self.vector_store = ChromaVectorStore(chroma_collection=self.chroma_collection)
        self.storage_context = StorageContext.from_defaults(vector_store=self.vector_store)

    def _reconnect_client_and_refresh(self) -> None:
        """Recreate Chroma client and rebind handles after NotFound-like errors."""
        self.chroma_client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._refresh_handles()

    def _reset_collection(self) -> None:
        """Recreate collection to avoid duplicate-ID insertion during full rebuilds."""
        try:
            self.chroma_client.delete_collection(self.collection_name)
        except Exception:
            # Collection may not exist yet; safe to ignore.
            pass
        self._refresh_handles()

    @staticmethod
    def _resolve_doc_id(doc: Document, fallback_index: int) -> str:
        metadata = getattr(doc, "metadata", {}) or {}
        base = str(
            metadata.get("document_id")
            or metadata.get("doc_id")
            or metadata.get("file_name")
            or f"doc_{fallback_index + 1}"
        )
        safe = base.replace("/", "_").replace("\\", "_").strip()
        return f"d{fallback_index + 1}_{safe}"

    @staticmethod
    def _set_node_id(node: BaseNode, node_id: str) -> None:
        """Set node ID across LlamaIndex versions."""
        if hasattr(node, "id_"):
            node.id_ = node_id
        elif hasattr(node, "node_id"):
            setattr(node, "node_id", node_id)

    def _build_parent_child_nodes(
        self,
        documents,
    ) -> Tuple[List[BaseNode], Dict[str, Dict[str, object]]]:
        """Create child nodes for indexing + hierarchy metadata for retrieval expansion."""
        parent_splitter = SentenceSplitter(
            chunk_size=self.chunking.parent_chunk_size,
            chunk_overlap=self.chunking.parent_chunk_overlap,
        )
        child_splitter = SentenceSplitter(
            chunk_size=self.chunking.child_chunk_size,
            chunk_overlap=self.chunking.child_chunk_overlap,
        )

        child_nodes: List[BaseNode] = []
        node_lookup: Dict[str, BaseNode] = {}
        child_to_parent: Dict[str, str] = {}
        parent_to_children: Dict[str, List[str]] = {}
        child_position: Dict[str, int] = {}

        for doc_idx, doc in enumerate(documents):
            doc_id = self._resolve_doc_id(doc, doc_idx)
            doc_meta = getattr(doc, "metadata", {}) or {}
            doc_title = str(doc_meta.get("title") or "")
            doc_source = str(doc_meta.get("source") or "")
            parent_nodes = parent_splitter.get_nodes_from_documents([doc])

            for p_idx, parent_node in enumerate(parent_nodes):
                parent_id = f"{doc_id}::p{p_idx}"
                parent_text = parent_node.get_content() or ""

                parent_doc = Document(
                    text=parent_text,
                    metadata={
                        "document_id": doc_id,
                        "title": doc_title,
                        "source": doc_source,
                        "section_title": f"parent_{p_idx}",
                        "parent_id": parent_id,
                    },
                )
                children = child_splitter.get_nodes_from_documents([parent_doc])

                child_ids: List[str] = []
                for c_idx, child_node in enumerate(children):
                    child_id = f"{parent_id}::c{c_idx}"
                    self._set_node_id(child_node, child_id)
                    child_text = (child_node.get_content() or "").strip()

                    md = dict(getattr(child_node, "metadata", {}) or {})
                    md.update(
                        {
                            "document_id": doc_id,
                            "title": str(md.get("title") or doc_title),
                            "source": str(md.get("source") or doc_source),
                            "section_title": f"parent_{p_idx}",
                            "parent_id": parent_id,
                            "child_index": c_idx,
                            "precomputed_note": self._precompute_note(child_text),
                        }
                    )
                    child_node.metadata = md

                    child_nodes.append(child_node)
                    node_lookup[child_id] = child_node
                    child_to_parent[child_id] = parent_id
                    child_position[child_id] = c_idx
                    child_ids.append(child_id)

                parent_to_children[parent_id] = child_ids

        hierarchy_meta = {
            "node_lookup": node_lookup,
            "child_to_parent": child_to_parent,
            "parent_to_children": parent_to_children,
            "child_position": child_position,
        }
        return child_nodes, hierarchy_meta

    def _build_flat_nodes(self, documents) -> List[BaseNode]:
        """Create standard fixed-size chunks without parent-child hierarchy."""
        splitter = SentenceSplitter(
            chunk_size=self.flat_chunking.chunk_size,
            chunk_overlap=self.flat_chunking.chunk_overlap,
        )

        flat_nodes: List[BaseNode] = []
        for doc_idx, doc in enumerate(documents):
            doc_id = self._resolve_doc_id(doc, doc_idx)
            doc_meta = getattr(doc, "metadata", {}) or {}
            doc_title = str(doc_meta.get("title") or "")
            doc_source = str(doc_meta.get("source") or "")
            nodes = splitter.get_nodes_from_documents([doc])

            for c_idx, node in enumerate(nodes):
                node_id = f"{doc_id}::flat::c{c_idx}"
                self._set_node_id(node, node_id)
                node_text = (node.get_content() or "").strip()

                md = dict(getattr(node, "metadata", {}) or {})
                md.update(
                    {
                        "document_id": doc_id,
                        "title": str(md.get("title") or doc_title),
                        "source": str(md.get("source") or doc_source),
                        "section_title": f"chunk_{c_idx}",
                        "precomputed_note": self._precompute_note(node_text),
                    }
                )
                node.metadata = md
                flat_nodes.append(node)

        return flat_nodes

    def build_index(self, documents):
        self._reset_collection()
        try:
            if self.chunking_strategy == "parent_child":
                child_nodes, hierarchy_meta = self._build_parent_child_nodes(documents)
                index = VectorStoreIndex(
                    nodes=child_nodes,
                    storage_context=self.storage_context,
                    embed_model=self.embed_model,
                )
                # Attach retrieval metadata for neighbor expansion (runtime use).
                setattr(index, "_rag_hierarchy", hierarchy_meta)
            else:
                flat_nodes = self._build_flat_nodes(documents)
                index = VectorStoreIndex(
                    nodes=flat_nodes,
                    storage_context=self.storage_context,
                    embed_model=self.embed_model,
                )
                # No hierarchy for flat chunks.
                setattr(index, "_rag_hierarchy", {})
        except Exception as e:
            msg = str(e).lower()
            if "collection" in msg and "does not exist" in msg:
                logger.warning("Chroma collection handle stale during build; reconnecting and retrying once.")
                self._reconnect_client_and_refresh()
                if self.chunking_strategy == "parent_child":
                    child_nodes, hierarchy_meta = self._build_parent_child_nodes(documents)
                    index = VectorStoreIndex(
                        nodes=child_nodes,
                        storage_context=self.storage_context,
                        embed_model=self.embed_model,
                    )
                    setattr(index, "_rag_hierarchy", hierarchy_meta)
                else:
                    flat_nodes = self._build_flat_nodes(documents)
                    index = VectorStoreIndex(
                        nodes=flat_nodes,
                        storage_context=self.storage_context,
                        embed_model=self.embed_model,
                    )
                    setattr(index, "_rag_hierarchy", {})
            else:
                raise

        setattr(index, "_rag_chunking_strategy", self.chunking_strategy)
        setattr(index, "_rag_embedding_model", self.embed_model_name)
        return index

    def load_index(self):
        try:
            index = VectorStoreIndex.from_vector_store(
                vector_store=self.vector_store,
                embed_model=self.embed_model,
            )
        except Exception as e:
            msg = str(e).lower()
            if "collection" in msg and "does not exist" in msg:
                logger.warning("Chroma collection handle stale during load; reconnecting and retrying once.")
                self._reconnect_client_and_refresh()
                index = VectorStoreIndex.from_vector_store(
                    vector_store=self.vector_store,
                    embed_model=self.embed_model,
                )
            else:
                raise
        # Hierarchy metadata is not reconstructed on load; retrieval falls back
        # to standard hybrid retrieval without neighbor expansion.
        setattr(index, "_rag_hierarchy", {})
        return index

    def has_existing_index(self) -> bool:
        """Return True if the configured Chroma collection already has vectors."""
        try:
            return int(self.chroma_collection.count()) > 0
        except Exception as e:
            msg = str(e).lower()
            if "collection" in msg and "does not exist" in msg:
                try:
                    self._reconnect_client_and_refresh()
                    return int(self.chroma_collection.count()) > 0
                except Exception:
                    return False
            return False

    @staticmethod
    def _precompute_note(text: str, max_chars: int = 240) -> str:
        """Create a compact extractive note from a chunk for query-time reuse."""
        t = re.sub(r"\s+", " ", (text or "").strip())
        if not t:
            return ""
        # First sentence heuristic; fallback to leading span.
        first_sentence = re.split(r"(?<=[.!?])\s+", t, maxsplit=1)[0].strip()
        note = first_sentence if first_sentence else t
        if len(note) > max_chars:
            note = note[: max_chars - 1].rstrip() + "…"
        return note
