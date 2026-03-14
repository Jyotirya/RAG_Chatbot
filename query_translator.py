"""Query translation module for RAG retrieval.

This module expands a single user query into multiple semantically related
queries to improve retrieval recall from a vector database.
"""

from __future__ import annotations

import json
import os
import re
from typing import List, Optional

from openai import OpenAI

try:
    # Optional dependency. If unavailable, environment variables still work.
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass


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
        - GITHUB_MODELS_API_KEY (or GITHUB_TOKEN)
        - GITHUB_MODELS_ENDPOINT (default: https://models.inference.ai.azure.com)
        - QUERY_TRANSLATOR_MODEL (preferred)
        - GITHUB_MODELS_MODEL (fallback, default: gpt-4o-mini)
        """
        self.api_key = api_key or os.getenv("GITHUB_MODELS_API_KEY") or os.getenv("GITHUB_TOKEN")
        if not self.api_key:
            raise ValueError(
                "Missing API key. Set GITHUB_MODELS_API_KEY (or GITHUB_TOKEN)."
            )

        self.base_url = (
            base_url
            or os.getenv("GITHUB_MODELS_ENDPOINT")
            or "https://models.inference.ai.azure.com"
        )
        self.model = (
            model
            or os.getenv("QUERY_TRANSLATOR_MODEL")
            or os.getenv("GITHUB_MODELS_MODEL")
            or "gpt-4o-mini"
        )
        self.temperature = temperature

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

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

        # Prefer strict JSON parsing.
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
            if isinstance(parsed, dict) and "queries" in parsed and isinstance(parsed["queries"], list):
                return [str(x).strip() for x in parsed["queries"] if str(x).strip()]
        except Exception:
            pass

        # Fallback: parse bullet/numbered lines.
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        cleaned: List[str] = []
        for ln in lines:
            ln = re.sub(r"^[-*•]\s+", "", ln)
            ln = re.sub(r"^\d+[\).:-]?\s*", "", ln)
            ln = ln.strip(" \"'")
            if ln:
                cleaned.append(ln)
        return cleaned

    @staticmethod
    def _dedupe_keep_order(queries: List[str]) -> List[str]:
        """Deduplicate while preserving original order."""
        seen = set()
        unique: List[str] = []
        for q in queries:
            normalized = re.sub(r"\s+", " ", q).strip().lower()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            unique.append(re.sub(r"\s+", " ", q).strip())
        return unique

    def translate(self, user_query: str, num_queries: int = 4) -> List[str]:
        """Return final query list, always including the original query."""
        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("user_query must be a non-empty string")

        if num_queries < 1:
            raise ValueError("num_queries must be >= 1")

        original = re.sub(r"\s+", " ", user_query).strip()

        llm_output = self._call_llm(original, num_queries=num_queries)
        alternatives = self._parse_queries(llm_output)

        combined = [original] + alternatives
        final_queries = self._dedupe_keep_order(combined)

        return final_queries[:num_queries]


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