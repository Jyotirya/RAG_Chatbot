"""CLI helper to convert all PDFs in ai_rag_papers/ into JSON objects."""

from pathlib import Path

from pdf_parser import parse_pdf_folder


def main() -> None:
    project_root = Path(__file__).parent
    input_dir = project_root / "ai_rag_papers"
    output_dir = project_root / "parsed_papers"

    docs = parse_pdf_folder(input_dir, output_folder=output_dir)
    print(f"Converted {len(docs)} PDF(s) -> {output_dir}")


if __name__ == "__main__":
    main()
