"""HTML document parser."""

from __future__ import annotations

import re
from pathlib import Path

from bs4 import BeautifulSoup, Comment, FeatureNotFound, NavigableString, Tag

from ontograph.parsers import ParsedDocument, Section

_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_STRIP_TAGS = ("script", "style", "noscript", "svg")
_CONTAINER_TAGS = {
    "html", "body", "main", "article", "section", "div", "header", "footer",
    "aside", "nav", "ul", "ol", "dl", "table", "thead", "tbody", "tfoot",
    "tr", "figure", "details", "form", "fieldset",
}


def _make_soup(html: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(html, "lxml")
    except FeatureNotFound:
        return BeautifulSoup(html, "html.parser")


def _clean_text(raw: str) -> str:
    return re.sub(r"\s+", " ", raw).strip()


def parse_html(path: Path) -> ParsedDocument:
    """Parse an HTML file into sections with DocAnchor-compatible char offsets.

    Strips `<script>`, `<style>`, `<noscript>`, and `<svg>` elements before
    text extraction, walks the DOM in document order so wrapped headings
    (e.g. inside `<header>`/`<section>`/`<div>`) and intro paragraphs before
    the first heading are preserved, and populates each section's `char_offset`
    against `full_text`.
    """
    html = path.read_text(encoding="utf-8", errors="replace")
    soup = _make_soup(html)

    # Extract title before removing non-content elements
    title_tag = soup.find("title")
    h1_tag = soup.find("h1")
    title = (
        _clean_text(title_tag.get_text()) if title_tag and _clean_text(title_tag.get_text())
        else _clean_text(h1_tag.get_text()) if h1_tag and _clean_text(h1_tag.get_text())
        else path.stem
    )

    # Remove non-content elements (scripts, styles, noscript, svg)
    for junk in soup.find_all(list(_STRIP_TAGS)):
        junk.decompose()

    root = soup.body if soup.body is not None else soup
    has_headings = root.find(list(_HEADING_TAGS)) is not None

    sections: list[Section] = []
    current_heading = "Introduction" if has_headings else "Full Text"
    current_level = 1
    current_parts: list[str] = []

    def _flush() -> None:
        body = "\n".join(p for p in current_parts if p).strip()
        if body:
            sections.append(Section(
                heading=current_heading,
                text=body,
                level=current_level,
            ))

    def _walk(node: Tag | NavigableString) -> None:
        nonlocal current_heading, current_level, current_parts
        if isinstance(node, Comment):
            return
        if isinstance(node, NavigableString):
            txt = _clean_text(str(node))
            if txt:
                current_parts.append(txt)
            return
        if not isinstance(node, Tag):
            return
        name = (node.name or "").lower()
        if name in _HEADING_TAGS:
            _flush()
            current_heading = _clean_text(node.get_text()) or current_heading
            current_level = int(name[1])
            current_parts = []
            return
        if name == "head" or name == "title":
            return

        # Recurse into containers or any tag that wraps headings/containers
        if name in _CONTAINER_TAGS or node.find(list(_HEADING_TAGS)) is not None:
            for child in node.children:
                _walk(child)
            return

        # Leaf block element (e.g. <p>, <li>, <td>, <blockquote>, <pre>)
        txt = _clean_text(node.get_text())
        if txt:
            current_parts.append(txt)

    _walk(root)
    _flush()

    # Assemble full_text deterministically from sections so every section's
    # char_offset points to the exact start of section.text inside full_text.
    full_parts: list[str] = []
    cursor = 0
    for sec in sections:
        if full_parts:
            sep = "\n\n"
            full_parts.append(sep)
            cursor += len(sep)
        if sec.heading and sec.heading not in ("Full Text", "Introduction"):
            hdr = f"{sec.heading}\n"
            full_parts.append(hdr)
            cursor += len(hdr)
        sec.char_offset = cursor
        full_parts.append(sec.text)
        cursor += len(sec.text)

    full_text = "".join(full_parts)

    return ParsedDocument(
        title=title,
        sections=sections,
        full_text=full_text,
        source_path=str(path),
    )
