"""Document loading utilities (file-system tools from Milestone 1).

Loads resumes from the local file system, supporting ``.txt``, ``.md`` and
``.pdf`` files. PDF parsing is optional and only imported when needed so the
rest of the pipeline works even without ``pypdf`` installed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import config


@dataclass
class LoadedDocument:
    """A raw resume pulled from disk before chunking."""

    path: str          # Absolute path on disk.
    rel_path: str      # Path relative to the resume directory (for output).
    filename: str      # File name without extension.
    text: str          # Full extracted plain-text content.


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf_file(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - clear runtime guidance
        raise RuntimeError(
            f"Cannot read PDF '{path.name}': install pypdf (pip install pypdf)."
        ) from exc

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def load_document(path: Path) -> LoadedDocument:
    """Load a single resume file into a :class:`LoadedDocument`."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = _read_pdf_file(path)
    else:
        text = _read_text_file(path)

    try:
        rel = str(path.relative_to(config.RESUME_DIR))
    except ValueError:
        rel = path.name

    return LoadedDocument(
        path=str(path),
        rel_path=rel.replace("\\", "/"),
        filename=path.stem,
        text=text.strip(),
    )


def load_resumes(resume_dir: Path | str | None = None) -> List[LoadedDocument]:
    """Load every supported resume file from ``resume_dir``.

    Uses recursive globbing so nested folders are handled transparently.
    """
    directory = Path(resume_dir) if resume_dir else config.RESUME_DIR
    if not directory.exists():
        raise FileNotFoundError(
            f"Resume directory not found: {directory}. "
            "Add resume files (.txt/.md/.pdf) there first."
        )

    documents: List[LoadedDocument] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in config.SUPPORTED_EXTENSIONS:
            doc = load_document(path)
            if doc.text:
                documents.append(doc)
    return documents
