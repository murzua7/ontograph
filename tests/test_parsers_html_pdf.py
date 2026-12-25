"""Unit tests for HTML, PDF, and unknown-extension document parsers."""

from __future__ import annotations

import sys
import types
from pathlib import Path

from ontograph.llm_extractor import _locate_passage
from ontograph.parsers import parse_document
from ontograph.parsers.html_parser import parse_html
from ontograph.parsers.pdf_parser import parse_pdf


class TestHtmlParser:
    def test_strips_script_style_noscript_svg_and_handles_wrapped_headings(self, tmp_path: Path):
        html = """<!doctype html>
        <html>
          <head>
            <title>Macro Liquidity Notes</title>
            <style>body { color: red; } .secret-css { display: none; }</style>
            <script>var secretJs = "should_not_appear";</script>
          </head>
          <body>
            <noscript>Enable JavaScript warning</noscript>
            <svg><text>SVG_LABEL_NOISE</text></svg>
            <p>Opening lead paragraph before any heading.</p>
            <section>
              <header><h1>Transmission Channels</h1></header>
              <p>Higher <b>policy rates</b> tighten bank funding.</p>
            </section>
            <div class="wrapper">
              <div class="hdr"><h2>Credit Supply</h2></div>
              <div class="body">
                <p>Tighter funding constrains credit supply.</p>
                <script>console.log("inline_js_noise");</script>
              </div>
            </div>
          </body>
        </html>
        """
        p = tmp_path / "notes.html"
        p.write_text(html, encoding="utf-8")

        doc = parse_html(p)
        assert doc.title == "Macro Liquidity Notes"

        # Non-content elements must never leak into full_text or sections
        for junk in ("should_not_appear", "secret-css", "Enable JavaScript", "SVG_LABEL_NOISE", "inline_js_noise"):
            assert junk not in doc.full_text
            assert all(junk not in s.text for s in doc.sections)

        headings = [s.heading for s in doc.sections]
        assert headings == ["Introduction", "Transmission Channels", "Credit Supply"]
        assert "Opening lead paragraph" in doc.sections[0].text
        assert "Higher policy rates tighten bank funding." in doc.sections[1].text
        assert "Tighter funding constrains credit supply." in doc.sections[2].text

        # Every section's char_offset must point verbatim into full_text
        for sec in doc.sections:
            assert sec.char_offset >= 0
            assert doc.full_text[sec.char_offset : sec.char_offset + len(sec.text)] == sec.text

        # DocAnchor passage lookup must round-trip cleanly
        passage = "Tighter funding constrains credit supply."
        cs, ce, _ = _locate_passage(doc.sections[2], passage)
        assert cs >= 0
        assert doc.full_text[cs:ce] == passage

    def test_html_without_headings_produces_single_full_text_section(self, tmp_path: Path):
        p = tmp_path / "flat.html"
        p.write_text("<html><body><p>Alpha clause.</p><p>Beta clause.</p></body></html>", encoding="utf-8")
        doc = parse_document(p)
        assert len(doc.sections) == 1
        sec = doc.sections[0]
        assert sec.heading == "Full Text"
        assert sec.char_offset == 0
        assert doc.full_text[sec.char_offset : sec.char_offset + len(sec.text)] == sec.text


class TestPdfParser:
    def _install_fake_pdfplumber(self, monkeypatch, pages_text: list[str], metadata: dict | None):
        class _FakePage:
            def __init__(self, txt: str):
                self._txt = txt

            def extract_text(self):
                return self._txt

        class _FakePDF:
            def __init__(self):
                self.pages = [_FakePage(t) for t in pages_text]
                self.metadata = metadata

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        fake_mod = types.ModuleType("pdfplumber")
        fake_mod.open = lambda path: _FakePDF()
        monkeypatch.setitem(sys.modules, "pdfplumber", fake_mod)

    def test_prefers_metadata_title_and_populates_exact_char_offsets(self, tmp_path: Path, monkeypatch):
        self._install_fake_pdfplumber(
            monkeypatch,
            pages_text=[
                "  First page opening line.\nMore details on page one.  ",
                "",  # blank page
                "\nThird page discusses credit rationing.",
            ],
            metadata={"Title": "Systemic Liquidity Dynamics"},
        )
        p = tmp_path / "paper.pdf"
        p.write_bytes(b"%PDF-1.4 stub")

        doc = parse_pdf(p)
        assert doc.title == "Systemic Liquidity Dynamics"
        assert len(doc.sections) == 2
        assert doc.sections[0].page == 1
        assert doc.sections[1].page == 3

        for sec in doc.sections:
            assert sec.char_offset >= 0
            assert doc.full_text[sec.char_offset : sec.char_offset + len(sec.text)] == sec.text

        passage = "Third page discusses credit rationing."
        cs, ce, _ = _locate_passage(doc.sections[1], passage)
        assert cs >= 0
        assert doc.full_text[cs:ce] == passage

    def test_falls_back_to_first_line_when_metadata_title_missing(self, tmp_path: Path, monkeypatch):
        self._install_fake_pdfplumber(
            monkeypatch,
            pages_text=["Working Paper Headline\nBody sentence."],
            metadata={},
        )
        p = tmp_path / "fallback.pdf"
        p.write_bytes(b"%PDF-1.4 stub")

        doc = parse_document(p)
        assert doc.title == "Working Paper Headline"
        assert doc.sections[0].char_offset == 0


class TestUnknownExtensionFallback:
    def test_unknown_xyz_extension_reads_as_plain_text_with_offsets(self, tmp_path: Path):
        content = "Central bank sets policy rate.\nInflation responds with a lag.\n"
        p = tmp_path / "notes.xyz"
        p.write_text(content, encoding="utf-8")

        doc = parse_document(p)
        assert doc.title == "notes"
        assert doc.full_text == content
        assert len(doc.sections) == 1
        sec = doc.sections[0]
        assert sec.heading == "Full Text"
        assert sec.char_offset == 0
        assert sec.line == 1
        cs, ce, ln = _locate_passage(sec, "Inflation responds with a lag.")
        assert doc.full_text[cs:ce] == "Inflation responds with a lag."
        assert ln == 2
