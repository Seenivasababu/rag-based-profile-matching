"""Section-aware document chunking.

Resumes have a strong sectional structure (Summary, Skills, Experience,
Education, ...). Splitting on those boundaries keeps each chunk semantically
coherent, which improves retrieval quality compared to naive fixed-size splits.
Oversized sections are further divided into overlapping character windows.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

import config


@dataclass
class Chunk:
    """A section-scoped piece of a resume ready for embedding."""

    text: str
    section: str
    order: int


# Pre-compile a single regex that matches any known section header at the start
# of a line. Headers may be followed by an optional colon and are matched
# case-insensitively. Longer headers are listed first so they win over
# substrings (e.g. "Work Experience" before "Experience").
_SORTED_HEADERS = sorted(config.SECTION_HEADERS, key=len, reverse=True)
# Headers may be plain ("Skills"), colon-suffixed ("Skills:"), Markdown
# ("## Skills") or bold ("**Skills**"). Match all of these forms on their own
# line, case-insensitively.
_HEADER_PATTERN = re.compile(
    r"^\s*#{0,6}\s*\*{0,2}("
    + "|".join(re.escape(h) for h in _SORTED_HEADERS)
    + r")\*{0,2}\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def _normalise_header(raw: str) -> str:
    """Map a matched header to its canonical title-cased form."""
    raw_lower = raw.strip().lower()
    for header in _SORTED_HEADERS:
        if header.lower() == raw_lower:
            return header
    return raw.strip().title()


def split_into_sections(text: str) -> List[tuple[str, str]]:
    """Split raw resume text into ``(section_name, section_body)`` tuples.

    Any content appearing before the first recognised header is grouped under a
    synthetic ``"Header"`` section (typically the name / contact block).
    """
    matches = list(_HEADER_PATTERN.finditer(text))
    if not matches:
        return [("Header", text.strip())]

    sections: List[tuple[str, str]] = []

    # Content before the first header (name, contact info, etc.).
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("Header", preamble))

    for index, match in enumerate(matches):
        name = _normalise_header(match.group(1))
        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        if body:
            sections.append((name, body))

    return sections


def _window_split(text: str) -> List[str]:
    """Split an oversized section into overlapping character windows."""
    max_chars = config.MAX_CHUNK_CHARS
    overlap = config.CHUNK_OVERLAP_CHARS
    if len(text) <= max_chars:
        return [text]

    windows: List[str] = []
    start = 0
    while start < len(text):
        end = start + max_chars
        windows.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [w for w in windows if w]


def chunk_document(text: str) -> List[Chunk]:
    """Turn a full resume into an ordered list of section-aware chunks."""
    chunks: List[Chunk] = []
    order = 0
    for section_name, body in split_into_sections(text):
        for window in _window_split(body):
            # Prefix each chunk with its section so the embedding captures the
            # section context even when retrieved in isolation.
            chunk_text = f"{section_name}: {window}" if section_name != "Header" else window
            chunks.append(Chunk(text=chunk_text, section=section_name, order=order))
            order += 1
    return chunks
