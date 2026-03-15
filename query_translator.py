"""Query translation module for RAG retrieval.

This module expands a single user query into multiple semantically related
queries to improve retrieval recall from a vector database.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import List, Optional

from openai import OpenAI

try:
    # Optional dependency. If unavailable, environment variables still work.
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass


logger = logging.getLogger(__name__)


class QueryTranslator:
    """Generate retrieval-friendly query variations using an LLM."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.2,
    ) -> None:
        """Initialize client and configuration.

        Environment variables used by default:
        - OPENROUTER_API_KEY
        - OPENROUTER_BASE_URL (default: https://openrouter.ai/api/v1)
        - QUERY_TRANSLATOR_MODEL (preferred)
        - OPENROUTER_MODEL (fallback, default: openai/gpt-4o-mini)
        """
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Missing API key. Set OPENROUTER_API_KEY."
            )

        self.base_url = (
            base_url
            or os.getenv("OPENROUTER_BASE_URL")
            or "https://openrouter.ai/api/v1"
        )
        self.model = (
            model
            or os.getenv("QUERY_TRANSLATOR_MODEL")
            or os.getenv("OPENROUTER_MODEL")
            or "openai/gpt-4o-mini"
        )
        self.temperature = temperature

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.cache_path = Path(os.getenv("QUERY_TRANSLATION_CACHE_PATH", ".cache/query_translations.json"))
        self._cache = self._load_cache()

    def _load_cache(self) -> dict:
        try:
            if self.cache_path.exists():
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {}

    def _save_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _cache_key(self, original: str, num_queries: int) -> str:
        norm = re.sub(r"\s+", " ", original).strip().lower()
        return f"{self.model}|{num_queries}|{norm}"

    @staticmethod
    def _heuristic_alternatives(user_query: str, max_count: int) -> List[str]:
        """Offline fallback when translation API is rate-limited/unavailable."""
        q = user_query.strip()
        if max_count <= 0:
            return []
        variants = [
            f"{q} challenges and limitations",
            f"failure modes of {q}",
            f"{q} empirical weaknesses",
            q.replace("retrieval augmented generation", "RAG"),
            q.replace("RAG", "retrieval augmented generation"),
        ]
        out = []
        seen = set()
        for v in variants:
            nv = re.sub(r"\s+", " ", v).strip()
            key = nv.lower()
            if nv and key not in seen and key != q.lower():
                seen.add(key)
                out.append(nv)
            if len(out) >= max_count:
                break
        return out

    def _call_llm(self, user_query: str, num_queries: int) -> str:
        """Call the LLM and request concise search-query rewrites."""
        system_prompt = (
            "You are a query rewriting assistant for academic retrieval. "
            "Generate semantically equivalent query variations that improve recall "
            "for AI research paper search."
        )

        user_prompt = (
            "Given the user query below, generate alternative retrieval queries.\n"
            "Requirements:\n"
            f"- Return {max(1, num_queries - 1)} alternatives (do not include original).\n"
            "- Preserve meaning.\n"
            "- Use research-paper terminology and concise phrasing.\n"
            "- Output ONLY JSON array of strings.\n\n"
            f"User query: {user_query}"
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=300,
        )

        return response.choices[0].message.content or ""

    @staticmethod
    def _parse_queries(raw_output: str) -> List[str]:
        """Parse LLM output into a list, handling JSON and list-like text."""
        text = raw_output.strip()
        if not text:
            return []

        # Many providers wrap JSON in markdown fences. Remove them first.
        unfenced = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        unfenced = re.sub(r"\s*```$", "", unfenced).strip()

        parse_candidates = [text, unfenced]

        # Try extracting a JSON list/object substring as an additional candidate.
        # Example:
        # ```json
        # ["q1", "q2"]
        # ```
        bracket_match = re.search(r"\[[\s\S]*\]", unfenced)
        if bracket_match:
            parse_candidates.append(bracket_match.group(0))
        obj_match = re.search(r"\{[\s\S]*\}", unfenced)
        if obj_match:
            parse_candidates.append(obj_match.group(0))

        # Prefer strict JSON parsing.
        for candidate in parse_candidates:
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
                if isinstance(parsed, dict) and "queries" in parsed and isinstance(parsed["queries"], list):
                    return [str(x).strip() for x in parsed["queries"] if str(x).strip()]
            except Exception:
                continue

        # Fallback: parse bullet/numbered lines.
        lines = [ln.strip() for ln in unfenced.splitlines() if ln.strip()]
        cleaned: List[str] = []
        for ln in lines:
            ln = re.sub(r"^[-*•]\s+", "", ln)
            ln = re.sub(r"^\d+[\).:-]?\s*", "", ln)
            ln = ln.rstrip(",").strip(" \"'")
            # Skip markdown/code-fence artifacts and punctuation-only lines.
            if not ln or ln.lower() in {"json", "[", "]", "{" , "}"}:
                continue
            if not re.search(r"[a-zA-Z0-9]", ln):
                continue
            if ln:
                cleaned.append(ln)
        return cleaned

    @staticmethod
    def _normalize_query_text(query: str) -> str:
        q = re.sub(r"\s+", " ", str(query or "")).strip()
        # Remove common LLM formatting artifacts.
        q = q.strip("\"'` ")
        q = re.sub(r"^[\[\]\{\},:;]+", "", q).strip()
        q = re.sub(r"[\[\]\{\},:;]+$", "", q).strip()
        q = q.strip("\"'` ")
        return q

    @staticmethod
    def _is_meaningful_query(query: str) -> bool:
        q = QueryTranslator._normalize_query_text(query)
        if len(q) < 4:
            return False
        if q in {"[", "]", "{", "}", "json", "```", "```json"}:
            return False
        # Must contain enough alphanumeric signal to be a search query.
        if len(re.findall(r"[A-Za-z0-9]", q)) < 3:
            return False
        return True

    @staticmethod
    def _dedupe_keep_order(queries: List[str]) -> List[str]:
        """Deduplicate while preserving original order."""
        seen = set()
        unique: List[str] = []
        for q in queries:
            cleaned = QueryTranslator._normalize_query_text(q)
            normalized = cleaned.lower()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            unique.append(cleaned)
        return unique

    def translate(self, user_query: str, num_queries: int = 4) -> List[str]:
        """Return final query list, always including the original query."""
        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("user_query must be a non-empty string")

        if num_queries < 1:
            raise ValueError("num_queries must be >= 1")

        original = re.sub(r"\s+", " ", user_query).strip()
        cache_key = self._cache_key(original, num_queries)
        cached = self._cache.get(cache_key)
        if isinstance(cached, list) and cached:
            cached_queries = self._dedupe_keep_order([str(x) for x in cached])
            cached_queries = [q for q in cached_queries if self._is_meaningful_query(q)]
            if original not in cached_queries:
                cached_queries = [original] + cached_queries
            return cached_queries[:num_queries]

        try:
            llm_output = self._call_llm(original, num_queries=num_queries)
            alternatives = self._parse_queries(llm_output)
        except Exception as e:
            logger.warning(f"Query translation API failed, using heuristic fallback: {e}")
            alternatives = self._heuristic_alternatives(original, max_count=max(1, num_queries - 1))

        combined = [original] + alternatives
        final_queries = self._dedupe_keep_order(combined)
        final_queries = [q for q in final_queries if self._is_meaningful_query(q)]
        if original not in final_queries:
            final_queries = [original] + final_queries
        final_queries = final_queries[:num_queries]

        self._cache[cache_key] = final_queries
        self._save_cache()
        return final_queries


def translate_query(user_query: str, num_queries: int = 4) -> List[str]:
    """Convenience function for pipeline integration."""
    translator = QueryTranslator()
    return translator.translate(user_query=user_query, num_queries=num_queries)


if __name__ == "__main__":
    # Example run
    sample_query = "What are the limitations of retrieval augmented generation?"
    translator = QueryTranslator()
    for i, q in enumerate(translator.translate(sample_query, num_queries=5), start=1):
        print(f"{i}. {q}")