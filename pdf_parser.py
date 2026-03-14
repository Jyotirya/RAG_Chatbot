"""
pdf_parser.py — PDF → StructuredDocument pipeline stage.

Responsibilities:
  1. Open a PDF using PyMuPDF (fitz).
  2. Extract raw text page-by-page.
  3. Detect section boundaries via heading heuristics.
  4. Clean extracted text (strip references, figure captions, excess whitespace).
  5. Return a StructuredDocument (or serialize it to JSON).

Dependencies:
    pip install pymupdf
"""

import re
import json
import hashlib
import logging
from pathlib import Path
from typing import List, Optional
from llama_index.core import SimpleDirectoryReader

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None  # type: ignore  # Raise a clear error at parse-time, not import-time

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Regex patterns for text cleaning
# ---------------------------------------------------------------------------

# Matches lines that look like bibliography entries, e.g. "[1] Smith et al..."
_RE_REFERENCE_ENTRY = re.compile(r"^\[\d+\]\s+.+", re.MULTILINE)

# Matches "Figure N." / "Fig. N." / "Table N." captions
_RE_FIGURE_CAPTION = re.compile(
    r"(Figure|Fig\.|Table)\s+\d+[.:].{0,200}", re.IGNORECASE
)

# Collapses 3+ consecutive newlines into exactly two (paragraph break)
_RE_EXCESS_NEWLINES = re.compile(r"\n{3,}")

# Strips page headers/footers: lines that are purely numeric (page numbers)
_RE_PAGE_NUMBER = re.compile(r"^\s*\d+\s*$", re.MULTILINE)

# Heuristic: a line is a section heading if it is short (≤80 chars),
# does not end with a period, and either starts with a digit+dot pattern
# (e.g. "1. Introduction") or is written in title/ALL-CAPS style.
_RE_NUMBERED_HEADING = re.compile(r"^\s*(\d+\.?)+\s+[A-Z].{2,60}$")
_RE_CAPS_HEADING = re.compile(r"^\s*[A-Z][A-Z\s]{4,60}$")


class PDFParser:
    """
    Parses a single PDF file into a structured dictionary.

    Usage:
        parser = PDFParser()
        doc = parser.parse("attention_is_all_you_need.pdf")
        json_str = json.dumps(doc)
    """

    def __init__(self, min_section_chars: int = 100):
        """
        Args:
            min_section_chars: Sections shorter than this are merged with the
                               previous section rather than kept standalone.
                               Helps discard stray heading-only pages.
        """
        self.min_section_chars = min_section_chars

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, pdf_path: str | Path) -> dict:
        """Parse one PDF into a structured dictionary."""
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        docs = SimpleDirectoryReader(input_files=[str(pdf_path)]).load_data()
        if not docs:
            raise ValueError(f"No content extracted from: {pdf_path}")

        full_text = "\n".join((d.text or "") for d in docs).strip()

        if fitz is not None:
            blocks = self._extract_blocks(pdf_path)
            title = self._extract_title(blocks)
            sections = self._clean_sections(self._segment_into_sections(blocks))
            section_map = {s["section_title"]: s["text"] for s in sections}
        else:
            title = pdf_path.stem
            section_map = {"full_text": full_text}

        abstract_match = re.search(
            r"(?is)\babstract\b\s*[:\-–—]*\s*(.+?)(?=\n\s*(?:1\.?\s+|introduction\b|keywords\b))",
            full_text,
        )
        abstract = re.sub(r"\s+", " ", abstract_match.group(1)).strip() if abstract_match else ""

        return {
            "document_id": self._make_document_id(pdf_path),
            "title": title,
            "abstract": abstract,
            "sections": section_map,
            "full_text": full_text,
            "metadata": {
                "source": pdf_path.name,
                "parser": "llamaindex_simple_directory_reader",
            },
        }

    def parse_to_json(self, pdf_path: str | Path, output_path: Optional[str | Path] = None) -> str:
        """
        Parse a PDF and serialize the result to a JSON string.
        Optionally write the JSON to output_path.

        Returns:
            JSON string representation of the parsed document.
        """
        result = self.parse(pdf_path)
        json_str = json.dumps(result, indent=2, ensure_ascii=False)

        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json_str, encoding="utf-8")

        return json_str

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _make_document_id(self, pdf_path: Path) -> str:
        """Generate a stable document_id from the PDF filename (not full path)."""
        stem = pdf_path.stem  # filename without extension
        # Append a short hash of the full path for uniqueness
        path_hash = hashlib.md5(str(pdf_path.resolve()).encode()).hexdigest()[:8]
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", stem)
        return f"{safe_stem}_{path_hash}"

    def _extract_blocks(self, pdf_path: Path) -> List[dict]:
        """
        Use PyMuPDF to extract text blocks with font size metadata.

        Each block dict contains:
            - text: raw text of the block
            - font_size: average font size (used for heading detection)
            - page: page number (0-indexed)
            - is_bold: whether any span in the block is bold
        """
        blocks = []
        with fitz.open(str(pdf_path)) as doc:
            for page_num, page in enumerate(doc):
                # get_text("dict") gives structured JSON-like output with
                # line/span detail including font sizes
                page_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)

                for block in page_dict.get("blocks", []):
                    # Only process text blocks (type 0); skip image blocks (type 1)
                    if block.get("type") != 0:
                        continue

                    block_text_parts = []
                    font_sizes = []
                    is_bold = False

                    for line in block.get("lines", []):
                        for span in line.get("spans", []):
                            span_text = span.get("text", "").strip()
                            if span_text:
                                block_text_parts.append(span_text)
                                font_sizes.append(span.get("size", 12))
                                # PyMuPDF encodes bold as bit flag 16 in font flags
                                if span.get("flags", 0) & 16:
                                    is_bold = True

                    text = " ".join(block_text_parts).strip()
                    if not text:
                        continue

                    avg_font_size = sum(font_sizes) / len(font_sizes) if font_sizes else 12.0

                    blocks.append({
                        "text": text,
                        "font_size": avg_font_size,
                        "page": page_num,
                        "is_bold": is_bold,
                    })

        return blocks

    def _extract_title(self, blocks: List[dict]) -> str:
        """
        Heuristic: the title is the largest-font text block on the first page.
        Falls back to "Unknown Title" if nothing is found.
        """
        first_page_blocks = [b for b in blocks if b["page"] == 0]
        if not first_page_blocks:
            return "Unknown Title"

        # The title is typically the block with the largest font on page 0
        title_block = max(first_page_blocks, key=lambda b: b["font_size"])
        title = title_block["text"].strip()

        # Truncate at 200 chars to avoid grabbing an entire abstract
        return title[:200]

    def _is_section_heading(self, block: dict, body_font_size: float) -> bool:
        """
        Decide whether a block is a section heading using three signals:
          1. Font size is noticeably larger than the body font.
          2. The text matches a numbered-heading pattern (e.g. "2. Methods").
          3. The text is short, bold, and matches an ALL-CAPS pattern.
        """
        text = block["text"].strip()
        font_size = block["font_size"]

        # Signal 1: font noticeably larger than body text
        if font_size >= body_font_size * 1.15:
            return True

        # Signal 2: numbered heading (e.g. "1 Introduction", "3.2 Results")
        if _RE_NUMBERED_HEADING.match(text):
            return True

        # Signal 3: bold + all-caps short line
        if block["is_bold"] and _RE_CAPS_HEADING.match(text):
            return True

        return False

    def _estimate_body_font_size(self, blocks: List[dict]) -> float:
        """
        Estimate the dominant (body text) font size by taking the median
        font size across all blocks, ignoring very small (<8pt) footnotes.
        """
        sizes = [b["font_size"] for b in blocks if b["font_size"] >= 8]
        if not sizes:
            return 11.0
        sizes.sort()
        return sizes[len(sizes) // 2]  # median

    def _segment_into_sections(self, blocks: List[dict]) -> List[dict]:
        """
        Walk through blocks in order. Each time a heading is detected, start
        a new section. Accumulate body text blocks under the current heading.
        """
        body_font_size = self._estimate_body_font_size(blocks)

        sections: List[dict] = []
        current_title = "Introduction"  # default for text before first heading
        current_text_parts: List[str] = []

        for block in blocks:
            if self._is_section_heading(block, body_font_size):
                # Flush the current section before starting a new one
                if current_text_parts:
                    sections.append(
                        {
                            "section_title": current_title,
                            "text": " ".join(current_text_parts),
                        }
                    )
                current_title = block["text"].strip()
                current_text_parts = []
            else:
                current_text_parts.append(block["text"])

        # Don't forget the last section
        if current_text_parts:
            sections.append(
                {
                    "section_title": current_title,
                    "text": " ".join(current_text_parts),
                }
            )

        return sections

    def _clean_sections(self, sections: List[dict]) -> List[dict]:
        """
        Apply text cleaning to each section:
          - Remove reference list entries ([1] Smith et al. ...)
          - Remove figure/table captions
          - Remove standalone page numbers
          - Normalize whitespace
        """
        cleaned = []
        for section in sections:
            # Skip the References / Bibliography section entirely
            if re.match(r"^(references|bibliography|works cited)", section["section_title"], re.I):
                continue

            text = section["text"]

            # Remove reference entries and figure captions
            text = _RE_REFERENCE_ENTRY.sub("", text)
            text = _RE_FIGURE_CAPTION.sub("", text)
            text = _RE_PAGE_NUMBER.sub("", text)

            # Normalize whitespace
            text = _RE_EXCESS_NEWLINES.sub("\n\n", text)
            text = re.sub(r" {2,}", " ", text)
            text = text.strip()

            cleaned.append(
                {"section_title": section["section_title"], "text": text}
            )

        return cleaned


# ---------------------------------------------------------------------------
# Convenience: batch-parse a folder of PDFs
# ---------------------------------------------------------------------------

def parse_pdf_folder(
    folder: str | Path,
    output_folder: Optional[str | Path] = None,
) -> List[dict]:
    """
    Parse all PDFs in a folder and optionally save each as a JSON file.

    Args:
        folder: Directory containing .pdf files.
        output_folder: If provided, save each document's JSON here.

    Returns:
        List of parsed document dicts.
    """
    folder = Path(folder)
    parser = PDFParser()
    documents = []

    pdf_files = sorted(folder.glob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDF(s) in {folder}")

    for pdf_path in pdf_files:
        try:
            doc = parser.parse(pdf_path)

            if output_folder:
                out_path = Path(output_folder) / f"{pdf_path.stem}.json"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
                logger.info(f"Saved JSON to {out_path}")

            documents.append(doc)
        except Exception as e:
            logger.error(f"Failed to parse {pdf_path.name}: {e}")

    return documents


# LlamaIndex-first naming alias
LlamaPDFParser = PDFParser
