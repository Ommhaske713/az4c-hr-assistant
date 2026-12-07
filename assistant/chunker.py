"""Handbook chunking utilities.

Splits the Markdown handbook by `###` section headings, preserving chapter
context, section identifiers, and whether a section is a superseded policy
(Appendix A). Also provides a fixed-size overlapping chunker for comparison.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

SECTION_ID_RE = re.compile(r"^([A-Z]\.\d+|\d+\.\d+)\b")


@dataclass(frozen=True)
class Chunk:
    """A single handbook section chunk with metadata."""

    section: str
    section_id: str
    chapter: str
    text: str
    is_superseded: bool = False


def chunk_by_heading(markdown_text: str) -> list[Chunk]:
    """Split handbook Markdown into section-level Chunks using `###` headings.

    Skips the `## Contents` section and tags Appendix A / superseded sections
    so retrieval can exclude outdated policies.
    """
    chunks: list[Chunk] = []
    current_chapter = ""
    current_section = ""
    current_lines: list[str] = []
    in_contents = False

    def flush() -> None:
        if not current_section:
            return
        body = "\n".join(current_lines).strip()
        if not body:
            return
        match = SECTION_ID_RE.match(current_section)
        section_id = match.group(1) if match else current_section
        is_superseded = (
            current_chapter.lower().startswith("appendix a")
            or "superseded" in current_chapter.lower()
            or "superseded" in current_section.lower()
        )
        chunks.append(
            Chunk(
                section=current_section,
                section_id=section_id,
                chapter=current_chapter,
                text=body,
                is_superseded=is_superseded,
            )
        )

    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        if line.startswith("## "):
            flush()
            current_section = ""
            current_lines = []
            current_chapter = line[3:].strip()
            in_contents = current_chapter.lower() == "contents"
            continue

        if in_contents:
            continue

        if line.startswith("### "):
            flush()
            current_section = line[4:].strip()
            current_lines = []
            continue

        if current_section:
            current_lines.append(line)

    flush()
    return chunks


def chunk_fixed_size(
    markdown_text: str, words_per_chunk: int = 150, overlap: int = 30
) -> list[str]:
    """Split text into fixed-size word windows with overlap (for benchmarking)."""
    words = markdown_text.split()
    if not words:
        return []
    step = max(1, words_per_chunk - overlap)
    return [
        " ".join(words[i : i + words_per_chunk])
        for i in range(0, len(words), step)
    ]
