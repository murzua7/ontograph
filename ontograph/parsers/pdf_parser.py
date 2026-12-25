"""PDF document parser (optional dependency: pdfplumber)."""

from __future__ import annotations

from pathlib import Path

from ontograph.parsers import ParsedDocument, Section


def parse_pdf(path: Path) -> ParsedDocument:
    """Parse a PDF file into sections with DocAnchor-compatible char offsets.

    Uses pdfplumber for text extraction. Prefers `pdf.metadata["Title"]` when
    present, falling back to the first non-empty line of page 1 or the file stem.
    """
    try:
        import pdfplumber
    except ImportError:
        raise ImportError(
            "PDF parsing requires pdfplumber. Install with: uv add pdfplumber"
        )

    sections: list[Section] = []
    full_text_parts: list[str] = []
    pdf_title = ""

    with pdfplumber.open(path) as pdf:
        meta = getattr(pdf, "metadata", None) or {}
        if isinstance(meta, dict):
            raw_title = meta.get("Title") or meta.get("title") or ""
            if isinstance(raw_title, str):
                pdf_title = raw_title.strip()

        cursor = 0
        for i, page in enumerate(pdf.pages):
            if i > 0:
                cursor += 2  # "\n\n" separator used when joining full_text_parts
            text = page.extract_text() or ""
            full_text_parts.append(text)
            stripped = text.strip()
            if stripped:
                leading_ws = len(text) - len(text.lstrip())
                sections.append(Section(
                    heading=f"Page {i + 1}",
                    text=stripped,
                    page=i + 1,
                    char_offset=cursor + leading_ws,
                ))
            cursor += len(text)

    full_text = "\n\n".join(full_text_parts)
    title = pdf_title or path.stem

    # Fallback: try to extract title from first page when PDF metadata has none
    if not pdf_title and sections:
        first_lines = sections[0].text.split("\n")
        if first_lines and first_lines[0].strip():
            title = first_lines[0][:100].strip()

    return ParsedDocument(
        title=title,
        sections=sections,
        full_text=full_text,
        source_path=str(path),
    )
