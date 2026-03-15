"""Hybrid retrieval with LlamaIndex (vector + BM25 + optional query translation)."""

from __future__ import annotations

import importlib
import math
import re
from typing import List

from llama_index.core.schema import NodeWithScore

from query_translator import QueryTranslator


class LlamaHybridRetriever:
    """Hybrid retriever wrapper for the project."""

    def __init__(
        self,
        index,
        similarity_top_k: int = 8,
        fusion_top_k: int = 8,
        neighbor_window: int = 2,
        num_generated_queries: int = 1,
    ) -> None:
        bm25_module = importlib.import_module("llama_index.retrievers.bm25")
        BM25Retriever = getattr(bm25_module, "BM25Retriever")

        self.index = index
        self.similarity_top_k = similarity_top_k
        self.fusion_top_k = fusion_top_k
        self.neighbor_window = max(0, int(neighbor_window))
        self.num_generated_queries = num_generated_queries
        self.hierarchy = getattr(index, "_rag_hierarchy", {}) or {}

        self.vector_retriever = index.as_retriever(similarity_top_k=similarity_top_k)

        self.bm25_retriever = None
        try:
            self.bm25_retriever = BM25Retriever.from_defaults(
                index=index,
                similarity_top_k=similarity_top_k,
            )
        except Exception:
            # Some corpora/index configs may not expose nodes for BM25.
            # In that case, continue with vector retrieval only.
            self.bm25_retriever = None

    def retrieve(self, query: str):
        vector_nodes = self.vector_retriever.retrieve(query)
        vector_nodes = [n for n in vector_nodes if math.isfinite(float(getattr(n, "score", 0.0) or 0.0))]
        if self.bm25_retriever is None:
            base_nodes = vector_nodes[: self.fusion_top_k]
            return self._expand_with_neighbors(base_nodes)

        try:
            bm25_nodes = self.bm25_retriever.retrieve(query)
        except Exception:
            bm25_nodes = []
        bm25_nodes = [n for n in bm25_nodes if math.isfinite(float(getattr(n, "score", 0.0) or 0.0))]

        # If BM25 has no usable output (common when only persisted vectors are
        # loaded), prefer dense retrieval instead of injecting noisy fusion.
        if not bm25_nodes:
            base_nodes = vector_nodes[: self.fusion_top_k]
            return self._expand_with_neighbors(base_nodes)

        fused = self._rrf_fuse(vector_nodes, bm25_nodes, top_k=self.fusion_top_k)
        return self._expand_with_neighbors(fused)

    def _expand_with_neighbors(self, nodes):
        """Expand retrieved child nodes with ±window siblings from same parent."""
        if self.neighbor_window <= 0:
            return nodes

        node_lookup = self.hierarchy.get("node_lookup", {})
        child_to_parent = self.hierarchy.get("child_to_parent", {})
        parent_to_children = self.hierarchy.get("parent_to_children", {})
        child_position = self.hierarchy.get("child_position", {})
        if not (node_lookup and child_to_parent and parent_to_children):
            return nodes

        expanded: List[NodeWithScore] = []
        seen = set()

        for n in nodes:
            node_id = getattr(n.node, "node_id", None)
            if not node_id:
                continue

            if node_id not in seen:
                expanded.append(n)
                seen.add(node_id)

            parent_id = child_to_parent.get(node_id)
            siblings = parent_to_children.get(parent_id, [])
            pos = child_position.get(node_id)
            if pos is None or not siblings:
                continue

            left = max(0, pos - self.neighbor_window)
            right = min(len(siblings) - 1, pos + self.neighbor_window)

            for idx in range(left, right + 1):
                sib_id = siblings[idx]
                if sib_id in seen:
                    continue
                sib_node = node_lookup.get(sib_id)
                if sib_node is None:
                    continue
                expanded.append(NodeWithScore(node=sib_node, score=float(getattr(n, "score", 0.0) or 0.0) * 0.98))
                seen.add(sib_id)

        return expanded

    @staticmethod
    def _rrf_fuse(vector_nodes, bm25_nodes, top_k: int, k: int = 60):
        """Reciprocal Rank Fusion over two NodeWithScore ranked lists."""
        score_map = {}
        node_map = {}

        for rank, n in enumerate(vector_nodes, start=1):
            node_id = getattr(n.node, "node_id", None)
            if not node_id:
                continue
            score_map[node_id] = score_map.get(node_id, 0.0) + (1.0 / (k + rank))
            node_map[node_id] = n

        for rank, n in enumerate(bm25_nodes, start=1):
            node_id = getattr(n.node, "node_id", None)
            if not node_id:
                continue
            score_map[node_id] = score_map.get(node_id, 0.0) + (1.0 / (k + rank))
            node_map[node_id] = n

        sorted_ids = sorted(score_map.keys(), key=lambda x: score_map[x], reverse=True)
        fused = [node_map[i] for i in sorted_ids[:top_k]]
        return fused


class TranslatedLlamaRetriever:
    """Apply query translation first, then run Llama hybrid retrieval per query."""

    def __init__(
        self,
        hybrid_retriever: LlamaHybridRetriever,
        query_translator: QueryTranslator,
        translated_queries: int = 4,
        per_query_top_k: int = 4,
        final_top_k: int | None = None,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.query_translator = query_translator
        self.translated_queries = translated_queries
        self.per_query_top_k = per_query_top_k
        self.final_top_k = final_top_k

    @staticmethod
    def _is_usable_query(q: str) -> bool:
        text = re.sub(r"\s+", " ", str(q or "")).strip()
        if len(text) < 4:
            return False
        if text.lower() in {"json", "```", "```json", "[", "]", "{", "}"}:
            return False
        return bool(re.search(r"[a-zA-Z0-9]", text))

    @staticmethod
    def _node_id(node_with_score) -> str:
        node = getattr(node_with_score, "node", None)
        return str(getattr(node, "node_id", "") or "")

    def retrieve(self, query: str):
        queries = self.query_translator.translate(query, num_queries=self.translated_queries)
        # Keep only usable translated queries; always include original query first.
        usable = [q for q in queries if self._is_usable_query(q)]
        if not usable or usable[0].strip().lower() != query.strip().lower():
            usable = [query] + [q for q in usable if q.strip().lower() != query.strip().lower()]

        merged_by_id = {}
        for q in usable:
            nodes = self.hybrid_retriever.retrieve(q)
            for n in nodes[: self.per_query_top_k]:
                node_id = self._node_id(n)
                if not node_id:
                    continue
                prev = merged_by_id.get(node_id)
                score = float(getattr(n, "score", 0.0) or 0.0)
                if prev is None:
                    merged_by_id[node_id] = n
                else:
                    prev_score = float(getattr(prev, "score", 0.0) or 0.0)
                    if score > prev_score:
                        merged_by_id[node_id] = n

        merged = list(merged_by_id.values())
        merged.sort(key=lambda x: float(getattr(x, "score", 0.0) or 0.0), reverse=True)

        if self.final_top_k is not None:
            keep = max(1, int(self.final_top_k))
        else:
            keep = max(
                int(self.hybrid_retriever.fusion_top_k),
                int(self.per_query_top_k * 2),
            )
        return merged[:keep]
