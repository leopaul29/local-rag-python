"""Phase 1 - turn files on disk into raw text units.

Each loader yields RawDocument objects. Keeping the source and the page
number here is what makes citations possible at the very end of the chain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}

# CJK punctuation, kana, kanji and full-width forms
_CJK_CHAR = (
    r"[\u3000-\u303f\u3040-\u309f\u30a0-\u30ff"
    r"\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]"
)


@dataclass
class RawDocument:
    """One logical piece of a file: a PDF page, or a whole text file."""

    source: str  # file name, shown to the user in citations
    page: int | None  # 1-based page number, None for non-paginated formats
    text: str


# Headings must never absorb the text that follows them, and must never be
# absorbed by the text above.
_HEADING = re.compile(
    r"^\s*("
    r"第\s*[0-9０-９一二三四五六七八九十百]+\s*[条章節編]"
    r"|#{1,6}\s"
    r")"
)

# Lines that start a new block and must never be glued to the previous line:
# headings, plus list markers.
_NEW_BLOCK = re.compile(
    r"^\s*("
    r"第\s*[0-9０-９一二三四五六七八九十百]+\s*[条章節編項]"
    r"|#{1,6}\s"
    r"|[・※○●◯▪■□◆-]"
    r"|\(?[0-9０-９]+\s*[).）．、]"
    r"|[（(][0-9０-９一二三四五六七八九十]+[）)]"
    r")"
)

# A line ending here is a finished thought, so the break is meaningful.
_LINE_END_STOPS = "。！？!?:："


def _join_wrapped_lines(text: str) -> str:
    """Undo hard wrapping inside a paragraph, without destroying structure.

    Japanese PDFs break lines mid-sentence, and those breaks carry no
    meaning. But joining blindly would also glue 第１条 headings onto the
    paragraph above them, which is exactly the structure the chunker needs.
    So a line is only joined when the previous line looks unfinished and the
    current one does not start a new block.
    """
    output: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if (
            output
            and output[-1]
            and stripped
            and output[-1][-1] not in _LINE_END_STOPS
            and not _HEADING.match(output[-1])
            and not _NEW_BLOCK.match(stripped)
            and re.match(_CJK_CHAR + r"|[0-9A-Za-z]", stripped)
            and re.search(_CJK_CHAR + r"$|[0-9A-Za-z]$", output[-1])
        ):
            output[-1] += stripped
        else:
            output.append(stripped)
    return "\n".join(output)


def _clean(text: str) -> str:
    """Normalize whitespace without destroying paragraph boundaries."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines into a clean paragraph separator
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Repair words split across line breaks by PDF extraction ("exam-\nple")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = _join_wrapped_lines(text)
    return text.strip()


def load_pdf(path: Path) -> Iterator[RawDocument]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PDF support requires 'pypdf' (pip install pypdf)") from exc

    reader = PdfReader(str(path))
    for index, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        if text:
            yield RawDocument(source=path.name, page=index, text=text)


def load_docx(path: Path) -> Iterator[RawDocument]:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover
        raise ImportError("DOCX support requires 'python-docx'") from exc

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs]

    # Tables often hold the most valuable facts, so flatten them too
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    text = _clean("\n\n".join(p for p in parts if p.strip()))
    if text:
        yield RawDocument(source=path.name, page=None, text=text)


def load_text(path: Path) -> Iterator[RawDocument]:
    text = _clean(path.read_text(encoding="utf-8", errors="replace"))
    if text:
        yield RawDocument(source=path.name, page=None, text=text)


LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_text,
    ".md": load_text,
    ".markdown": load_text,
}


def iter_document_paths(directory: Path) -> list[Path]:
    """List every file in the tree that we know how to read."""
    if not directory.exists():
        raise FileNotFoundError(f"Documents directory not found: {directory}")

    paths: list[Path] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in LOADERS:
            print(f"  skipped (unsupported format): {path.name}")
            continue
        paths.append(path)
    return paths


def load_file(path: Path) -> Iterator[RawDocument]:
    """Read a single file. Raises if the extension is unsupported."""
    yield from LOADERS[path.suffix.lower()](path)


def load_directory(directory: Path) -> Iterator[RawDocument]:
    """Walk a directory recursively and yield every readable document."""
    for path in iter_document_paths(directory):
        try:
            yield from load_file(path)
        except Exception as exc:  # keep going, one broken file is not fatal
            print(f"  failed to read {path.name}: {exc}")
