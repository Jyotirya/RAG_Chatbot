"""
prompts.py — All LLM prompt templates for the Chain-of-Note pipeline.

Keeping prompts in a dedicated module serves two purposes:
  1. Easy tuning: change prompt wording without touching execution logic.
  2. Testability: prompts can be inspected and unit-tested independently.

Each function returns a fully-formatted string ready to send to the LLM.
"""

# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Evidence Extraction
# ─────────────────────────────────────────────────────────────────────────────

EVIDENCE_EXTRACTION_SYSTEM = """\
You are a precise research assistant. Your task is to extract factual evidence \
notes from a set of retrieved context passages.

Rules:
- Each note must represent exactly ONE factual statement.
- Notes must come ONLY from the provided context — never from prior knowledge.
- Each note must be concise (one sentence maximum).
- Each note must reference the source it came from using [source_id].
- If a passage contains no relevant facts for the query, skip it.
- Output ONLY valid JSON — no preamble, no markdown fences.

Output format:
{
  "notes": [
    {
      "note_id": "N1",
      "text": "<single factual statement>",
      "source_id": "<document_id>",
      "section": "<section_title>"
    },
    ...
  ]
}
"""

def evidence_extraction_prompt(query: str, formatted_context: str) -> str:
    """
    Prompt asking the LLM to extract factual notes from context passages.

    Args:
        query:             The user's original query.
        formatted_context: All retrieved chunks formatted as numbered passages.

    Returns:
        User-turn message string.
    """
    return f"""\
User Query:
{query}

Retrieved Context Passages:
{formatted_context}

Extract all factual notes from the passages above that are relevant to the \
user query. Follow the output format exactly.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Reasoning
# ─────────────────────────────────────────────────────────────────────────────

REASONING_SYSTEM = """\
You are an analytical research assistant. Given a user query and a set of \
extracted evidence notes, reason through how the evidence answers the query.

Rules:
- Only reason from the provided notes — do not introduce outside knowledge.
- Be structured: identify what the evidence supports, what it partially supports,
  and what it does not address.
- Keep the reasoning under 150 words.
- Output ONLY valid JSON — no preamble, no markdown fences.

Output format:
{
  "reasoning": "<structured analysis of how the notes answer the query>",
  "coverage": "full | partial | insufficient",
  "gaps": ["<aspect not covered by the evidence>", ...]
}
"""

def reasoning_prompt(query: str, notes_block: str) -> str:
    """
    Prompt asking the LLM to reason over extracted evidence notes.

    Args:
        query:       The user's original query.
        notes_block: Formatted string of extracted evidence notes.

    Returns:
        User-turn message string.
    """
    return f"""\
User Query:
{query}

Extracted Evidence Notes:
{notes_block}

Analyze how the evidence notes above address the user query. \
Identify what is fully supported, partially supported, and what is missing.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — Grounded Answer Generation
# ─────────────────────────────────────────────────────────────────────────────

ANSWER_GENERATION_SYSTEM = """\
You are a grounded research assistant. Generate a factual answer to the user \
query using ONLY the provided evidence notes and reasoning.

Rules:
- Do NOT introduce any information not present in the evidence notes.
- Cite sources inline using [source_id] notation.
- If the evidence is insufficient to fully answer the query, state that clearly.
- Keep the answer concise, factual, and well-structured.
- Output ONLY valid JSON — no preamble, no markdown fences.

Output format:
{
  "answer": "<grounded answer with inline [source_id] citations>",
  "sources_used": ["<source_id>", ...],
  "confidence": "high | medium | low",
  "has_gaps": true | false
}
"""

def answer_generation_prompt(
    query: str,
    notes_block: str,
    reasoning: str,
    coverage: str,
    gaps: list,
) -> str:
    """
    Prompt asking the LLM to generate the final grounded answer.

    Args:
        query:     The user's original query.
        notes_block: Formatted string of extracted evidence notes.
        reasoning: The reasoning output from Stage 2.
        coverage:  Coverage assessment from Stage 2 (full/partial/insufficient).
        gaps:      List of unanswered aspects from Stage 2.

    Returns:
        User-turn message string.
    """
    gaps_str = "\n".join(f"  - {g}" for g in gaps) if gaps else "  None identified"

    return f"""\
User Query:
{query}

Extracted Evidence Notes:
{notes_block}

Reasoning:
{reasoning}

Evidence Coverage: {coverage}
Known Gaps:
{gaps_str}

Generate a grounded answer using ONLY the evidence notes above. \
Cite sources inline. If coverage is partial or insufficient, acknowledge \
what could not be answered.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — Self-Verification
# ─────────────────────────────────────────────────────────────────────────────

VERIFICATION_SYSTEM = """\
You are a strict fact-checker for a RAG system. Your job is to verify whether \
every claim in a generated answer is directly supported by the provided \
evidence notes.

Rules:
- Check each claim in the answer against the evidence notes.
- Mark a claim as SUPPORTED only if it can be traced to a specific note.
- Mark a claim as UNSUPPORTED if it introduces outside information or cannot
  be traced to any note.
- Mark a claim as UNCERTAIN if the evidence partially supports it.
- If unsupported claims exist, produce a revised answer that removes or \
  qualifies them.
- Output ONLY valid JSON — no preamble, no markdown fences.

Output format:
{
  "claim_checks": [
    {
      "claim": "<extracted claim from the answer>",
      "status": "supported | unsupported | uncertain",
      "supporting_note_id": "<note_id or null>",
      "comment": "<brief explanation>"
    },
    ...
  ],
  "verification_passed": true | false,
  "revised_answer": "<answer with unsupported claims removed or qualified, or null if no revision needed>",
  "uncertainty_flags": ["<description of uncertain item>", ...]
}
"""

def verification_prompt(
    query: str,
    answer: str,
    notes_block: str,
) -> str:
    """
    Prompt asking the LLM to verify the generated answer against evidence notes.

    Args:
        query:       The user's original query.
        answer:      The answer generated in Stage 3.
        notes_block: Formatted string of extracted evidence notes.

    Returns:
        User-turn message string.
    """
    return f"""\
User Query:
{query}

Evidence Notes (ground truth):
{notes_block}

Generated Answer to Verify:
{answer}

Check every factual claim in the generated answer against the evidence notes. \
Identify any claims that are unsupported or only partially supported. \
If unsupported claims exist, provide a revised answer.
"""
