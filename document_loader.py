"""Document loading helpers for indexing.

Preference order:
1) Structured JSON docs from parsed_papers/ (produced by parse_all_pdfs.py)
2) Raw PDFs from ai_rag_papers/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from llama_index.core import Document, SimpleDirectoryReader


def _build_text_from_parsed_json(payload: dict) -> str:
    title = str(payload.get("title", "") or "").strip()
    abstract = str(payload.get("abstract", "") or "").strip()
    sections = payload.get("sections", {}) or {}

    parts: List[str] = []
    if title:
        parts.append(f"Title: {title}")
    if abstract:
        parts.append(f"Abstract: {abstract}")

    if isinstance(sections, dict) and sections:
        for section_title, section_text in sections.items():
            st = str(section_title or "").strip()
            sx = str(section_text or "").strip()
            if not sx:
                continue
            if st:
                parts.append(f"\nSection: {st}\n{sx}")
            else:
                parts.append(sx)

    full_text = str(payload.get("full_text", "") or "").strip()
    if not parts and full_text:
        parts.append(full_text)

    return "\n\n".join(parts).strip()


def load_documents(project_root: str | Path, prefer_json: bool = True):
    """Load LlamaIndex documents from parsed JSON, falling back to PDFs."""
    root = Path(project_root)

    if prefer_json:
        parsed_dir = root / "parsed_papers"
        json_files = sorted(parsed_dir.glob("*.json"))
        if json_files:
            documents = []
            for jf in json_files:
                payload = json.loads(jf.read_text(encoding="utf-8"))
                text = _build_text_from_parsed_json(payload)
                if not text:
                    continue

                metadata = {
                    "document_id": str(payload.get("document_id") or jf.stem),
                    "source": str(payload.get("metadata", {}).get("source") or jf.name),
                    "title": str(payload.get("title") or ""),
                    "from_json": True,
                }
                documents.append(Document(text=text, metadata=metadata))

            if documents:
                return documents

    pdf_dir = root / "ai_rag_papers"
    return SimpleDirectoryReader(input_dir=str(pdf_dir), recursive=False).load_data()
