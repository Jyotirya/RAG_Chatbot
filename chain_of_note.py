"""
chain_of_note.py — Grounded answer generation via Chain-of-Note + self-verification.

Four-stage pipeline:
  Stage 1 │ Evidence Extraction  — extract factual notes from retrieved context
  Stage 2 │ Reasoning            — analyze how notes answer the query
  Stage 3 │ Answer Generation    — produce a grounded, cited answer
  Stage 4 │ Self-Verification    — check every claim; revise if unsupported

The module is intentionally decoupled from any specific LLM provider.
Pass any callable that matches the LLMCallable signature:
    fn(system_prompt: str, user_prompt: str) -> str

Compatible with OpenAI, Anthropic, local models (Ollama), etc.

Dependencies: standard library only (json, logging, dataclasses).
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Any

try:
    from .prompts import (
        # System prompts (role definitions for the LLM)
        EVIDENCE_EXTRACTION_SYSTEM,
        REASONING_SYSTEM,
        ANSWER_GENERATION_SYSTEM,
        VERIFICATION_SYSTEM,
        # User-turn prompt builders
        evidence_extraction_prompt,
        reasoning_prompt,
        answer_generation_prompt,
        verification_prompt,
    )
except ImportError:
    from prompts import (
        EVIDENCE_EXTRACTION_SYSTEM,
        REASONING_SYSTEM,
        ANSWER_GENERATION_SYSTEM,
        VERIFICATION_SYSTEM,
        evidence_extraction_prompt,
        reasoning_prompt,
        answer_generation_prompt,
        verification_prompt,
    )

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Type alias for LLM callable
# ─────────────────────────────────────────────────────────────────────────────

# Any function that accepts (system_prompt, user_prompt) and returns a string.
# Examples:
#   OpenAI:    lambda sys, usr: openai_client.chat(...).choices[0].message.content
#   Anthropic: lambda sys, usr: anthropic_client.messages.create(...).content[0].text
#   Ollama:    lambda sys, usr: ollama.chat(model="llama3", ...)["message"]["content"]
LLMCallable = Callable[[str, str], str]


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvidenceNote:
    """A single factual note extracted from a retrieved context chunk."""
    note_id:    str
    text:       str
    source_id:  str
    section:    str


@dataclass
class ReasoningResult:
    """Output of the reasoning stage."""
    reasoning: str
    coverage:  str          # "full" | "partial" | "insufficient"
    gaps:      List[str]


@dataclass
class AnswerResult:
    """Output of the answer generation stage."""
    answer:       str
    sources_used: List[str]
    confidence:   str       # "high" | "medium" | "low"
    has_gaps:     bool


@dataclass
class ClaimCheck:
    """Verification result for a single claim extracted from the answer."""
    claim:                str
    status:               str   # "supported" | "unsupported" | "uncertain"
    supporting_note_id:   Optional[str]
    comment:              str


@dataclass
class VerificationResult:
    """Output of the self-verification stage."""
    claim_checks:        List[ClaimCheck]
    verification_passed: bool
    revised_answer:      Optional[str]    # None if no revision was needed
    uncertainty_flags:   List[str]


@dataclass
class ChainOfNoteResult:
    """
    Final structured output of the full Chain-of-Note pipeline.

    This is what callers receive after running .generate().
    """
    query:               str
    evidence_notes:      List[EvidenceNote]
    reasoning:           ReasoningResult
    answer:              str               # final answer (revised if needed)
    sources:             List[str]         # unique source document IDs cited
    confidence:          str
    verification:        VerificationResult
    was_revised:         bool              # True if self-verification triggered a revision
    raw_stages:          Dict[str, Any] = field(default_factory=dict)  # raw LLM outputs

    def to_dict(self) -> dict:
        """Serialize to a plain dict for JSON output or API responses."""
        return {
            "query":          self.query,
            "evidence_notes": [
                {
                    "note_id":   n.note_id,
                    "text":      n.text,
                    "source_id": n.source_id,
                    "section":   n.section,
                }
                for n in self.evidence_notes
            ],
            "reasoning":      self.reasoning.reasoning,
            "coverage":       self.reasoning.coverage,
            "gaps":           self.reasoning.gaps,
            "answer":         self.answer,
            "sources":        self.sources,
            "confidence":     self.confidence,
            "was_revised":    self.was_revised,
            "verification": {
                "passed":           self.verification.verification_passed,
                "uncertainty_flags": self.verification.uncertainty_flags,
                "claim_checks": [
                    {
                        "claim":   c.claim,
                        "status":  c.status,
                        "note_id": c.supporting_note_id,
                        "comment": c.comment,
                    }
                    for c in self.verification.claim_checks
                ],
            },
        }


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ChainOfNoteConfig:
    """
    Tuning configuration for the Chain-of-Note generator.

    Attributes:
        max_retries:          Number of JSON parse retries per LLM call.
        skip_verification:    Set True to skip Stage 4 (faster, less safe).
        min_notes_required:   Minimum evidence notes before proceeding.
                              If fewer are extracted, answer will flag low confidence.
        include_raw_outputs:  Store raw LLM JSON in ChainOfNoteResult.raw_stages
                              for debugging.
        allow_precomputed_evidence:
                              If True, caller-provided notes can be used to
                              skip Stage 1 LLM evidence extraction.
    """
    max_retries:         int  = 2
    skip_verification:   bool = False
    min_notes_required:  int  = 1
    include_raw_outputs: bool = False
    allow_precomputed_evidence: bool = True


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class ChainOfNoteGenerator:
    """
    Generates grounded, verified answers from retrieved RAG context using
    the Chain-of-Note strategy.

    Usage:
        def my_llm(system: str, user: str) -> str:
            # call your LLM API here
            ...

        generator = ChainOfNoteGenerator(llm_fn=my_llm)
        result = generator.generate(
            user_query="What optimizer was used to train the Transformer?",
            context_chunks=[
                {"document_id": "vaswani_2017", "section_title": "Training",
                 "text": "We used the Adam optimizer with beta1=0.9 ..."}
            ]
        )
        print(result.answer)
        print(result.to_dict())
    """

    def __init__(
        self,
        llm_fn: LLMCallable,
        config: Optional[ChainOfNoteConfig] = None,
    ):
        """
        Args:
            llm_fn: Any callable matching (system_prompt: str, user_prompt: str) → str.
            config: Optional ChainOfNoteConfig for tuning behavior.
        """
        self.llm_fn = llm_fn
        self.config = config or ChainOfNoteConfig()

    # ─────────────────────────────────────────────────────────────────────────
    # Public API: main pipeline orchestrator
    # ─────────────────────────────────────────────────────────────────────────

    def generate(
        self,
        user_query: str,
        context_chunks: List[Dict[str, str]],
        precomputed_notes: Optional[List[Dict[str, str]]] = None,
    ) -> ChainOfNoteResult:
        """
        Run the full four-stage Chain-of-Note pipeline.

        Args:
            user_query:     The user's original question.
            context_chunks: List of chunk dicts, each with keys:
                            document_id, section_title, text.
                            (Additional metadata keys are preserved but not required.)

        Returns:
            ChainOfNoteResult with evidence, reasoning, answer, and verification.
        """
        logger.info(
            f"Chain-of-Note starting | query='{user_query[:60]}' | "
            f"chunks={len(context_chunks)}"
        )

        raw_stages: Dict[str, Any] = {}

        # ── Format context into a single string for prompts ───────────────────
        formatted_context = self._format_context(context_chunks)

        # ── Stage 1: Evidence extraction (or precomputed evidence) ────────────
        if self.config.allow_precomputed_evidence and precomputed_notes:
            notes = [
                EvidenceNote(
                    note_id=n.get("note_id", f"PN{i+1}"),
                    text=n.get("text", ""),
                    source_id=n.get("source_id", "unknown"),
                    section=n.get("section", ""),
                )
                for i, n in enumerate(precomputed_notes)
                if isinstance(n, dict) and str(n.get("text", "")).strip()
            ]
            raw_notes = {"notes": [
                {
                    "note_id": n.note_id,
                    "text": n.text,
                    "source_id": n.source_id,
                    "section": n.section,
                }
                for n in notes
            ]}
            logger.info(f"Stage 1 skipped: using {len(notes)} precomputed evidence notes.")

            # Safety net: refresh when precomputed notes are weakly aligned to query.
            if self._should_refresh_precomputed_evidence(user_query, notes):
                logger.info("Precomputed notes appear weak for this query; refreshing evidence via LLM extraction.")
                refreshed_notes, refreshed_raw = self._extract_evidence(user_query, formatted_context)
                if refreshed_notes:
                    notes, raw_notes = refreshed_notes, refreshed_raw
        else:
            notes, raw_notes = self._extract_evidence(user_query, formatted_context)
        if self.config.include_raw_outputs:
            raw_stages["evidence_extraction"] = raw_notes

        logger.info(f"Stage 1 complete: {len(notes)} evidence notes extracted.")

        # Format notes as a string for subsequent prompts
        notes_block = self._format_notes(notes)

        # ── Stage 2: Reasoning ────────────────────────────────────────────────
        reasoning_result, raw_reasoning = self._reason(user_query, notes_block)
        if self.config.include_raw_outputs:
            raw_stages["reasoning"] = raw_reasoning

        logger.info(
            f"Stage 2 complete: coverage={reasoning_result.coverage}, "
            f"gaps={len(reasoning_result.gaps)}"
        )

        # ── Stage 3: Grounded answer generation ───────────────────────────────
        answer_result, raw_answer = self._generate_answer(
            user_query, notes_block, reasoning_result
        )
        if self.config.include_raw_outputs:
            raw_stages["answer_generation"] = raw_answer

        logger.info(
            f"Stage 3 complete: confidence={answer_result.confidence}, "
            f"sources={answer_result.sources_used}"
        )

        # ── Stage 4: Self-verification ────────────────────────────────────────
        if self.config.skip_verification:
            # Create a trivially-passing verification result
            verification = VerificationResult(
                claim_checks=[],
                verification_passed=True,
                revised_answer=None,
                uncertainty_flags=[],
            )
            was_revised = False
            logger.info("Stage 4 skipped (skip_verification=True).")
        else:
            verification, raw_verification = self._verify_answer(
                user_query, answer_result.answer, notes_block
            )
            if self.config.include_raw_outputs:
                raw_stages["verification"] = raw_verification

            was_revised = (
                not verification.verification_passed
                and verification.revised_answer is not None
            )
            logger.info(
                f"Stage 4 complete: passed={verification.verification_passed}, "
                f"revised={was_revised}"
            )

        # ── Determine final answer ─────────────────────────────────────────────
        # Use the revised answer if verification flagged unsupported claims
        final_answer = (
            verification.revised_answer
            if was_revised
            else answer_result.answer
        )

        # Collect all unique source document IDs from cited notes
        cited_source_ids = list({
            note.source_id
            for note in notes
            if note.source_id in answer_result.sources_used
               or any(note.source_id in answer_result.answer for _ in [None])
        })
        # Fallback: use sources_used directly if citation matching yields nothing
        if not cited_source_ids:
            cited_source_ids = list(set(answer_result.sources_used))

        return ChainOfNoteResult(
            query=user_query,
            evidence_notes=notes,
            reasoning=reasoning_result,
            answer=final_answer,
            sources=cited_source_ids,
            confidence=answer_result.confidence,
            verification=verification,
            was_revised=was_revised,
            raw_stages=raw_stages,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Context formatting
    # ─────────────────────────────────────────────────────────────────────────

    def _format_context(self, chunks: List[Dict[str, str]]) -> str:
        """
        Format retrieved context chunks into a numbered string block
        that is easy for the LLM to reference.

        Each passage is labeled with its source document_id and section_title
        so the LLM can cite them in notes.

        Args:
            chunks: List of chunk dicts.

        Returns:
            Formatted multi-line string.
        """
        if not chunks:
            return "(No context passages retrieved.)"

        parts = []
        for i, chunk in enumerate(chunks, start=1):
            doc_id  = chunk.get("document_id",   f"doc_{i}")
            section = chunk.get("section_title",  "Unknown Section")
            text    = chunk.get("text",            "").strip()

            parts.append(
                f"[Passage {i}]\n"
                f"Source: {doc_id} | Section: {section}\n"
                f"{text}"
            )

        return "\n\n".join(parts)

    def _format_notes(self, notes: List[EvidenceNote]) -> str:
        """
        Format extracted evidence notes into a numbered string block
        for use in reasoning, answer, and verification prompts.
        """
        if not notes:
            return "(No evidence notes extracted.)"

        return "\n".join(
            f"[{n.note_id}] ({n.source_id} — {n.section}) {n.text}"
            for n in notes
        )

    @staticmethod
    def _tokenize_for_matching(text: str) -> set[str]:
        """Tokenize text for lightweight lexical relevance checks."""
        stop = {
            "what", "which", "when", "where", "why", "how", "that", "this",
            "with", "from", "into", "about", "their", "there", "have", "has",
            "were", "been", "being", "than", "then", "they", "them", "those",
            "these", "your", "you", "for", "and", "the", "are", "was", "were",
            "will", "would", "could", "should", "can", "may", "might", "not",
            "but", "use", "using", "used", "model", "models", "paper", "papers",
            "generation", "retrieval", "augmented", "rag",
        }
        toks = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", (text or "").lower())
        return {t for t in toks if t not in stop}

    @staticmethod
    def _is_noisy_precomputed_note(text: str) -> bool:
        """Heuristic check for low-quality precomputed notes."""
        t = str(text or "").strip()
        if not t:
            return True

        low = t.lower()

        # Code/template artifacts often pollute extracted first-sentence notes.
        code_markers = [
            "def ", "return ", "class ", "import ", "self.",
            "config.", "=>", "{product}", "{type}",
        ]
        if any(m in low for m in code_markers):
            return True

        # Excessive symbol density usually indicates equations/snippets, not notes.
        symbol_count = len(re.findall(r"[^a-zA-Z0-9\s]", t))
        if symbol_count / max(1, len(t)) > 0.28:
            return True

        # Very low natural-language word count is usually not useful evidence.
        words = re.findall(r"[A-Za-z]{3,}", t)
        if len(words) < 6:
            return True

        return False

    def _should_refresh_precomputed_evidence(self, query: str, notes: List[EvidenceNote]) -> bool:
        """Decide whether to replace precomputed notes with fresh extraction."""
        if not notes:
            return True

        q_tokens = self._tokenize_for_matching(query)
        if not q_tokens:
            return False

        note_texts = [str(n.text or "").lower() for n in notes if str(n.text or "").strip()]
        if not note_texts:
            return True

        noisy_count = sum(1 for n in notes if self._is_noisy_precomputed_note(n.text))
        noisy_ratio = noisy_count / max(1, len(notes))
        if noisy_ratio >= 0.3:
            return True

        matched_notes = 0
        for nt in note_texts:
            if any(tok in nt for tok in q_tokens):
                matched_notes += 1

        coverage_ratio = matched_notes / max(1, len(note_texts))

        # For "limitations/challenges"-type questions, precomputed first-sentence
        # notes are often too generic. Force refresh if cues are missing.
        limitation_cues = {
            "limitation", "limitations", "challenge", "challenges", "drawback",
            "drawbacks", "weakness", "weaknesses", "failure", "failures", "problem", "problems",
        }
        query_has_limitation_intent = any(c in (query or "").lower() for c in limitation_cues)
        notes_have_limitation_cues = any(any(c in nt for c in limitation_cues) for nt in note_texts)
        if query_has_limitation_intent and not notes_have_limitation_cues:
            return True

        # If most notes do not mention query-specific terms, refresh.
        return coverage_ratio < 0.35

    # ─────────────────────────────────────────────────────────────────────────
    # LLM call wrapper
    # ─────────────────────────────────────────────────────────────────────────

    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        stage_name: str,
    ) -> str:
        """
        Call the LLM with retry logic.

        All LLM calls go through this single method so logging, error
        handling, and retry behavior are centralized.

        Args:
            system_prompt: The role/instruction system message.
            user_prompt:   The user-turn content.
            stage_name:    Human-readable label for logging.

        Returns:
            Raw LLM response string.

        Raises:
            RuntimeError: If all retries are exhausted.
        """
        last_error: Optional[Exception] = None

        for attempt in range(1, self.config.max_retries + 2):  # +2: 1 base + retries
            try:
                logger.debug(f"[{stage_name}] LLM call attempt {attempt}")
                response = self.llm_fn(system_prompt, user_prompt)
                logger.debug(f"[{stage_name}] Response received ({len(response)} chars)")
                return response

            except Exception as e:
                last_error = e
                logger.warning(f"[{stage_name}] LLM call failed (attempt {attempt}): {e}")

        raise RuntimeError(
            f"[{stage_name}] LLM call failed after {self.config.max_retries + 1} "
            f"attempts. Last error: {last_error}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # JSON parsing helper
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_json(raw: str, stage_name: str) -> dict:
        """
        Robustly parse a JSON string from an LLM response.

        LLMs sometimes wrap JSON in markdown fences (```json ... ```) even
        when instructed not to. This method strips them before parsing.

        Args:
            raw:        Raw LLM response string.
            stage_name: Used in error messages for traceability.

        Returns:
            Parsed dict.

        Raises:
            ValueError: If parsing fails after cleanup attempts.
        """
        # Strip markdown code fences if present
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned.strip())

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            raise ValueError(
                f"[{stage_name}] Failed to parse LLM response as JSON: {e}\n"
                f"Raw response: {raw[:300]}"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 1: Evidence extraction
    # ─────────────────────────────────────────────────────────────────────────

    def _extract_evidence(
        self,
        query: str,
        formatted_context: str,
    ) -> tuple[List[EvidenceNote], dict]:
        """
        Stage 1: Call the LLM to extract factual notes from context passages.

        Returns:
            (list of EvidenceNote, raw parsed dict)
        """
        user_prompt = evidence_extraction_prompt(query, formatted_context)
        raw_response = self._call_llm(
            EVIDENCE_EXTRACTION_SYSTEM,
            user_prompt,
            stage_name="EvidenceExtraction",
        )

        parsed = self._parse_json(raw_response, "EvidenceExtraction")

        raw_notes = parsed.get("notes", [])
        notes = [
            EvidenceNote(
                note_id=  n.get("note_id",  f"N{i+1}"),
                text=     n.get("text",     ""),
                source_id=n.get("source_id","unknown"),
                section=  n.get("section",  ""),
            )
            for i, n in enumerate(raw_notes)
            if n.get("text", "").strip()  # skip empty notes
        ]

        # Warn if we got fewer notes than the minimum threshold
        if len(notes) < self.config.min_notes_required:
            logger.warning(
                f"Only {len(notes)} evidence note(s) extracted "
                f"(minimum expected: {self.config.min_notes_required}). "
                f"Answer confidence will be low."
            )

        return notes, parsed

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 2: Reasoning
    # ─────────────────────────────────────────────────────────────────────────

    def _reason(
        self,
        query: str,
        notes_block: str,
    ) -> tuple[ReasoningResult, dict]:
        """
        Stage 2: Call the LLM to reason over extracted notes and assess coverage.

        Returns:
            (ReasoningResult, raw parsed dict)
        """
        user_prompt = reasoning_prompt(query, notes_block)
        raw_response = self._call_llm(
            REASONING_SYSTEM,
            user_prompt,
            stage_name="Reasoning",
        )

        parsed = self._parse_json(raw_response, "Reasoning")

        # Validate and normalize the coverage field
        coverage = parsed.get("coverage", "partial").lower()
        if coverage not in ("full", "partial", "insufficient"):
            logger.warning(
                f"Unexpected coverage value '{coverage}' — defaulting to 'partial'."
            )
            coverage = "partial"

        result = ReasoningResult(
            reasoning=parsed.get("reasoning", ""),
            coverage=coverage,
            gaps=parsed.get("gaps", []),
        )

        return result, parsed

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 3: Grounded answer generation
    # ─────────────────────────────────────────────────────────────────────────

    def _generate_answer(
        self,
        query: str,
        notes_block: str,
        reasoning_result: ReasoningResult,
    ) -> tuple[AnswerResult, dict]:
        """
        Stage 3: Call the LLM to generate a grounded, cited answer.

        Returns:
            (AnswerResult, raw parsed dict)
        """
        user_prompt = answer_generation_prompt(
            query=query,
            notes_block=notes_block,
            reasoning=reasoning_result.reasoning,
            coverage=reasoning_result.coverage,
            gaps=reasoning_result.gaps,
        )
        raw_response = self._call_llm(
            ANSWER_GENERATION_SYSTEM,
            user_prompt,
            stage_name="AnswerGeneration",
        )

        parsed = self._parse_json(raw_response, "AnswerGeneration")

        # Validate confidence field
        confidence = parsed.get("confidence", "medium").lower()
        if confidence not in ("high", "medium", "low"):
            confidence = "medium"

        # Override confidence to "low" if evidence coverage was insufficient
        if reasoning_result.coverage == "insufficient":
            confidence = "low"

        result = AnswerResult(
            answer=      parsed.get("answer", ""),
            sources_used=parsed.get("sources_used", []),
            confidence=  confidence,
            has_gaps=    parsed.get("has_gaps", False),
        )

        return result, parsed

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 4: Self-verification
    # ─────────────────────────────────────────────────────────────────────────

    def _verify_answer(
        self,
        query: str,
        answer: str,
        notes_block: str,
    ) -> tuple[VerificationResult, dict]:
        """
        Stage 4: Call the LLM to verify every claim in the answer against notes.
        If unsupported claims are found, a revised answer is requested.

        Returns:
            (VerificationResult, raw parsed dict)
        """
        user_prompt = verification_prompt(query, answer, notes_block)
        raw_response = self._call_llm(
            VERIFICATION_SYSTEM,
            user_prompt,
            stage_name="SelfVerification",
        )

        parsed = self._parse_json(raw_response, "SelfVerification")

        # Parse individual claim checks
        raw_checks = parsed.get("claim_checks", [])
        claim_checks = [
            ClaimCheck(
                claim=              c.get("claim", ""),
                status=             c.get("status", "uncertain"),
                supporting_note_id= c.get("supporting_note_id"),
                comment=            c.get("comment", ""),
            )
            for c in raw_checks
        ]

        # Determine if any claim failed verification
        has_unsupported = any(
            c.status == "unsupported" for c in claim_checks
        )

        verification_passed = parsed.get("verification_passed", not has_unsupported)

        # Only use the revised answer if there were actual failures
        revised_answer = parsed.get("revised_answer")
        if verification_passed and revised_answer:
            # LLM said it passed but also provided a revision — ignore revision
            revised_answer = None

        result = VerificationResult(
            claim_checks=       claim_checks,
            verification_passed=verification_passed,
            revised_answer=     revised_answer,
            uncertainty_flags=  parsed.get("uncertainty_flags", []),
        )

        # Log a summary of verification outcomes
        status_counts = {}
        for c in claim_checks:
            status_counts[c.status] = status_counts.get(c.status, 0) + 1
        logger.info(f"Verification claim statuses: {status_counts}")

        return result, parsed
