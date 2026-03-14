"""
llm_adapters.py — Ready-made LLM adapter functions for ChainOfNoteGenerator.

Each function returns a LLMCallable (system: str, user: str) → str
that can be passed directly to ChainOfNoteGenerator(llm_fn=...).

Supported backends:
  - OpenAI (GPT-4o, GPT-4-turbo, etc.)
  - Anthropic Claude
  - Ollama (local models: llama3, mistral, etc.)
  - Mock adapter (for testing without an API key)

Install dependencies for the backend you use:
  pip install openai          # for OpenAI
  pip install anthropic       # for Anthropic
  pip install ollama          # for Ollama
"""

import json
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass


# ─────────────────────────────────────────────────────────────────────────────
# OpenAI adapter
# ─────────────────────────────────────────────────────────────────────────────

def make_openai_adapter(
    model: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
):
    """
    Create a LLMCallable backed by the OpenAI Chat Completions API.

    Args:
        model:       OpenAI model name (e.g. "gpt-4o", "gpt-4-turbo").
        temperature: 0.0 for deterministic, factual outputs (recommended for RAG).
        max_tokens:  Maximum tokens in the response.
        api_key:     Optional API key override; defaults to OPENAI_API_KEY env var.

    Returns:
        LLMCallable: (system_prompt, user_prompt) → response string.
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("OpenAI adapter requires: pip install openai")

    resolved_model = (
        model
        or os.getenv("CHAIN_OF_NOTE_MODEL")
        or os.getenv("GITHUB_MODELS_MODEL")
        or "gpt-4o-mini"
    )

    resolved_api_key = (
        api_key
        or os.getenv("GITHUB_MODELS_API_KEY")
        or os.getenv("GITHUB_TOKEN")
        or os.getenv("OPENAI_API_KEY")
    )
    resolved_base_url = base_url or os.getenv("GITHUB_MODELS_ENDPOINT")

    if resolved_api_key and resolved_base_url:
        client = OpenAI(api_key=resolved_api_key, base_url=resolved_base_url)
    elif resolved_api_key:
        client = OpenAI(api_key=resolved_api_key)
    else:
        client = OpenAI()

    def call(system_prompt: str, user_prompt: str) -> str:
        response = client.chat.completions.create(
            model=resolved_model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system",  "content": system_prompt},
                {"role": "user",    "content": user_prompt},
            ],
        )
        return response.choices[0].message.content

    logger.info(
        f"OpenAI adapter created: model={resolved_model}, using_custom_base={bool(resolved_base_url)}"
    )
    return call


# ─────────────────────────────────────────────────────────────────────────────
# Anthropic adapter
# ─────────────────────────────────────────────────────────────────────────────

def make_anthropic_adapter(
    model: str = "claude-opus-4-6",
    temperature: float = 0.0,
    max_tokens: int = 2048,
    api_key: Optional[str] = None,
):
    """
    Create a LLMCallable backed by the Anthropic Messages API.

    Args:
        model:       Anthropic model name.
        temperature: 0.0 recommended for grounded RAG.
        max_tokens:  Maximum tokens in the response.
        api_key:     Optional API key override; defaults to ANTHROPIC_API_KEY env var.

    Returns:
        LLMCallable: (system_prompt, user_prompt) → response string.
    """
    try:
        import anthropic
    except ImportError:
        raise ImportError("Anthropic adapter requires: pip install anthropic")

    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def call(system_prompt: str, user_prompt: str) -> str:
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.content[0].text

    logger.info(f"Anthropic adapter created: model={model}")
    return call


# ─────────────────────────────────────────────────────────────────────────────
# Ollama adapter (local models)
# ─────────────────────────────────────────────────────────────────────────────

def make_ollama_adapter(
    model: str = "llama3",
    temperature: float = 0.0,
    host: str = "http://localhost:11434",
):
    """
    Create a LLMCallable backed by a local Ollama model.

    Requires Ollama to be running locally: https://ollama.com
    Pull the model first: `ollama pull llama3`

    Args:
        model:       Ollama model name (e.g. "llama3", "mistral", "phi3").
        temperature: 0.0 recommended for deterministic outputs.
        host:        Ollama server address.

    Returns:
        LLMCallable: (system_prompt, user_prompt) → response string.
    """
    try:
        import ollama
    except ImportError:
        raise ImportError("Ollama adapter requires: pip install ollama")

    def call(system_prompt: str, user_prompt: str) -> str:
        response = ollama.chat(
            model=model,
            options={"temperature": temperature},
            messages=[
                {"role": "system",  "content": system_prompt},
                {"role": "user",    "content": user_prompt},
            ],
        )
        return response["message"]["content"]

    logger.info(f"Ollama adapter created: model={model}, host={host}")
    return call


# ─────────────────────────────────────────────────────────────────────────────
# Mock adapter (for testing without an API key)
# ─────────────────────────────────────────────────────────────────────────────

def make_mock_adapter(stage_responses: Optional[dict] = None):
    """
    Create a deterministic mock LLMCallable for unit testing.

    Returns canned JSON responses for each pipeline stage so the full
    Chain-of-Note flow can be tested without any API credentials.

    Args:
        stage_responses: Optional dict mapping stage keywords → JSON string.
                         Falls back to built-in defaults if not provided.

    Returns:
        LLMCallable: (system_prompt, user_prompt) → canned JSON string.
    """
    # Default canned responses covering all four stages
    default_responses = {
        "extract":  json.dumps({
            "notes": [
                {
                    "note_id":   "N1",
                    "text":      "The Transformer uses scaled dot-product attention.",
                    "source_id": "vaswani_2017",
                    "section":   "3. Model Architecture",
                },
                {
                    "note_id":   "N2",
                    "text":      "The model was trained using the Adam optimizer with beta1=0.9.",
                    "source_id": "vaswani_2017",
                    "section":   "5. Training",
                },
                {
                    "note_id":   "N3",
                    "text":      "The big Transformer achieved 28.4 BLEU on WMT 2014 English-German.",
                    "source_id": "vaswani_2017",
                    "section":   "6. Results",
                },
            ]
        }),
        "reason": json.dumps({
            "reasoning": (
                "The evidence directly addresses the query. N1 explains the core "
                "attention mechanism, N2 covers the optimizer, and N3 gives the "
                "quantitative result. Coverage is full."
            ),
            "coverage": "full",
            "gaps":     [],
        }),
        "answer": json.dumps({
            "answer": (
                "The Transformer architecture uses scaled dot-product attention "
                "[vaswani_2017]. It was trained with the Adam optimizer (beta1=0.9) "
                "[vaswani_2017] and achieved 28.4 BLEU on WMT 2014 English-German "
                "translation [vaswani_2017]."
            ),
            "sources_used": ["vaswani_2017"],
            "confidence":   "high",
            "has_gaps":     False,
        }),
        "verify": json.dumps({
            "claim_checks": [
                {
                    "claim":              "The Transformer uses scaled dot-product attention.",
                    "status":             "supported",
                    "supporting_note_id": "N1",
                    "comment":            "Directly stated in N1.",
                },
                {
                    "claim":              "Trained with Adam optimizer (beta1=0.9).",
                    "status":             "supported",
                    "supporting_note_id": "N2",
                    "comment":            "Directly stated in N2.",
                },
                {
                    "claim":              "Achieved 28.4 BLEU on WMT 2014 English-German.",
                    "status":             "supported",
                    "supporting_note_id": "N3",
                    "comment":            "Directly stated in N3.",
                },
            ],
            "verification_passed": True,
            "revised_answer":      None,
            "uncertainty_flags":   [],
        }),
    }

    responses = {**default_responses, **(stage_responses or {})}

    def call(system_prompt: str, user_prompt: str) -> str:
        # Route to the right canned response based on system prompt keywords.
        # Ordered from most-specific to least-specific to avoid false matches.
        system_lower = system_prompt.lower()

        # Stage 4: "strict fact-checker"
        if "fact-checker" in system_lower or "fact-check" in system_lower:
            return responses["verify"]

        # Stage 1: "precise research assistant" + "extract"
        if "precise" in system_lower and "extract" in system_lower:
            return responses["extract"]

        # Stage 2: "analytical research assistant"
        if "analytical" in system_lower:
            return responses["reason"]

        # Stage 3: "grounded research assistant"
        if "grounded" in system_lower:
            return responses["answer"]

        # Fallback: return a minimal valid JSON
        return json.dumps({"result": "mock response", "text": "No mock matched."})

    logger.info("Mock LLM adapter created (for testing).")
    return call
