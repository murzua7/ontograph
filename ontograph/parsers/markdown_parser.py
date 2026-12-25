"""Markdown document parser."""

from __future__ import annotations

import re
from pathlib import Path

from ontograph.parsers import ParsedDocument, Section


def _frontmatter_end_line(lines: list[str]) -> int:
    """Return 1-indexed closing line number of YAML frontmatter, or 0 if absent.

    YAML frontmatter must open on line 1 with `---` (optional trailing spaces)
    and close on a subsequent line with `---` or `...`.
    """
    if not lines or not re.match(r"^---\s*$", lines[0]):
        return 0
    for idx in range(1, len(lines)):
        if re.match(r"^(?:---|\.\.\.)\s*$", lines[idx]):
            return idx + 1  # 1-indexed line number of closing delimiter
    return 0


def parse_markdown(path: Path) -> ParsedDocument:
    """Parse a Markdown file into sections.

    Tracks two extra fields on each Section for DocAnchor use:
      • `char_offset` — byte offset (in chars) of the section body's first
        character in the raw `full_text`.
      • `line` — 1-indexed source line where the section begins.

    Both are computed from the raw text, not the `\\n`-joined rebuild, so
    they're stable reproducible pointers even when YAML frontmatter is
    skipped or fenced code blocks contain `#` comments.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.split("\n")

    # Precompute the char offset at the start of each line (1-indexed by line).
    # line_offsets[i] = char offset where line i+1 begins in `text`.
    line_offsets: list[int] = [0]
    running = 0
    for ln in lines:
        running += len(ln) + 1  # +1 for the stripped "\n"
        line_offsets.append(running)

    fm_end = _frontmatter_end_line(lines)
    metadata: dict = {}
    if fm_end > 0:
        fm_raw = "\n".join(lines[1 : fm_end - 1])
        try:
            import yaml
            parsed_fm = yaml.safe_load(fm_raw)
            if isinstance(parsed_fm, dict):
                metadata["frontmatter"] = parsed_fm
        except Exception:
            pass

    sections: list[Section] = []
    current_heading = "Introduction"
    current_level = 1
    current_body_lines: list[str] = []
    current_body_start_line: int = fm_end + 1  # 1-indexed

    title = path.stem

    def _flush(end_line: int) -> None:
        body = "\n".join(current_body_lines).strip()
        if not body:
            return
        # Find the char offset of the first non-blank body line (and any
        # leading whitespace stripped by `.strip()`), so `full_text[char_offset:]`
        # starts verbatim with `body`.
        start_line = current_body_start_line
        leading_ws = 0
        for offset, raw in enumerate(current_body_lines):
            if raw.strip():
                start_line = current_body_start_line + offset
                leading_ws = len(raw) - len(raw.lstrip())
                break
        char_offset = (
            line_offsets[start_line - 1] + leading_ws
            if start_line - 1 < len(line_offsets)
            else -1
        )
        sections.append(Section(
            heading=current_heading,
            text=body,
            level=current_level,
            char_offset=char_offset,
            line=start_line,
        ))

    # Track fenced code blocks (``` or ~~~) so `# comments` inside code blocks
    # are never misclassified as Markdown section headings.
    in_fence: tuple[str, int] | None = None

    for idx in range(fm_end + 1, len(lines) + 1):
        line = lines[idx - 1]
        if in_fence is not None:
            fence_char, fence_len = in_fence
            current_body_lines.append(line)
            if re.match(rf"^\s{{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$", line):
                in_fence = None
            continue

        fence_open = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if fence_open:
            fence_str = fence_open.group(1)
            fence_char = fence_str[0]
            rest = line[fence_open.end():]
            # Per CommonMark, backtick fence info strings cannot contain backticks.
            if not (fence_char == "`" and "`" in rest):
                in_fence = (fence_char, len(fence_str))
                current_body_lines.append(line)
                continue

        heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading_match:
            _flush(idx - 1)
            current_heading = heading_match.group(2).strip()
            current_level = len(heading_match.group(1))
            current_body_lines = []
            current_body_start_line = idx + 1

            if current_level == 1 and title == path.stem:
                title = current_heading
        else:
            current_body_lines.append(line)

    _flush(len(lines))

    return ParsedDocument(
        title=title,
        sections=sections,
        full_text=text,
        source_path=str(path),
        metadata=metadata,
    )
