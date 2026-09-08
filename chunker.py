"""Phase 2 - split documents into retrievable chunks.

Strategy: never cut in the middle of a paragraph if it can be avoided.
Paragraphs are accumulated until the size limit is reached; only oversized
paragraphs are split further, on sentence boundaries.

Japanese-aware: Japanese sentences end with 。！？ and are NOT followed by
whitespace, and Japanese has no spaces between words. Both the sentence
splitter and the overlap logic handle that explicitly, while still working
on Latin-script text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Iterable

from loaders import RawDocument

# Japanese sentence terminators. Note that 、 is a comma, not a terminator.
JA_SENTENCE_END = "。．！？"
# Closing marks that belong to the sentence they follow: 「これだ。」
CLOSING_MARKS = "」』）】〉》＞”’\"')"
# Latin terminators only end a sentence when whitespace follows, so that
# "3.5" or "M. Dupont" is not treated as a sentence break.
LATIN_SENTENCE_END = ".!?;:"

# Chunks shorter than this are dropped as noise. Japanese is information
# dense, so the floor is low on purpose.
MIN_CHUNK_CHARS = 20

# --- Structural headings ---------------------------------------------------
# 第1条 / 第１条 / 第一条 / 第3条の2 all appear in Japanese regulations.
_NUM = r"[0-9０-９一二三四五六七八九十百]"
_ARTICLE_RE = re.compile(
    rf"^\s*(第\s*{_NUM}+\s*条(?:\s*の\s*{_NUM}+)?)\s*[.．、:：]?\s*(.*)$"
)
# 章 / 節 / 編 group articles together; they become context, not chunks.
_CHAPTER_RE = re.compile(rf"^\s*(第\s*{_NUM}+\s*[章節編])\s*[.．、:：]?\s*(.*)$")
_MD_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")


@dataclass
class Section:
    """One structural unit of a document: an article, or a markdown section."""

    title: str  # 第1条 目的
    context: str  # 第2章 総則
    body: str
    offset: int  # character offset in the joined document, for page lookup

    def as_text(self) -> str:
        """Text handed to the embedding model. The heading is included on
        purpose: 「十日間付与される」 is ambiguous alone, but not under
        「第8条 年次有給休暇」."""
        parts = [p for p in (self.context, self.title, self.body) if p]
        return "\n".join(parts)

    def label(self) -> str:
        return " / ".join(p for p in (self.context, self.title) if p)


def detect_structure(text: str) -> str | None:
    """Return which heading style this document uses, if any.

    Two headings are required so that a stray 第1条 quoted inside prose does
    not turn an unstructured document into a badly sectioned one. Chapter
    lines count, which covers a short regulation holding a single article.
    """
    lines = text.split("\n")
    articles = sum(1 for line in lines if _ARTICLE_RE.match(line))
    chapters = sum(
        1
        for line in lines
        if _CHAPTER_RE.match(line) and not _ARTICLE_RE.match(line)
    )
    if articles >= 2 or (articles >= 1 and chapters >= 1):
        return "article"
    if sum(1 for line in lines if _MD_RE.match(line)) >= 2:
        return "markdown"
    return None


def split_sections(text: str, style: str) -> list[Section]:
    """Cut a document at its headings. Text before the first heading is kept
    as a preamble section so nothing is silently dropped."""
    sections: list[Section] = []
    context = ""
    title = ""
    body: list[str] = []
    start = 0
    offset = 0

    def flush() -> None:
        content = "\n".join(body).strip()
        if title or content:
            sections.append(Section(title, context, content, start))

    for line in text.split("\n"):
        line_length = len(line) + 1
        stripped = line.strip()

        if style == "article":
            chapter = _CHAPTER_RE.match(stripped)
            if chapter and not _ARTICLE_RE.match(stripped):
                flush()
                body, title, start = [], "", offset + line_length
                context = " ".join(p for p in chapter.groups() if p).strip()
                offset += line_length
                continue

            article = _ARTICLE_RE.match(stripped)
            if article:
                flush()
                title = " ".join(p for p in article.groups() if p).strip()
                body, start = [], offset
                offset += line_length
                continue
        else:
            heading = _MD_RE.match(stripped)
            if heading:
                level, text_part = heading.groups()
                if len(level) <= 2:
                    # Top-level headings act as breadcrumbs for what follows
                    flush()
                    context = text_part.strip()
                    body, title, start = [], "", offset + line_length
                    offset += line_length
                    continue
                flush()
                title = text_part.strip()
                body, start = [], offset
                offset += line_length
                continue

        body.append(line)
        offset += line_length

    flush()
    return [s for s in sections if s.as_text().strip()]


@dataclass
class Chunk:
    id: int
    source: str
    page: int | None
    text: str
    # Path relative to the documents directory. Unlike `source` (a bare file
    # name) this is unique, so two files called invoice.pdf in different
    # folders do not collide. Defaults to "" so older indexes still load.
    key: str = ""
    # Structural heading this chunk came from, e.g. "第2章 総則 / 第1条 目的".
    # Empty when the document had no detectable structure.
    section: str = ""

    def label(self) -> str:
        """Short human-readable origin, used in the prompt and in citations."""
        parts = [self.source]
        if self.page:
            parts.append(f"p.{self.page}")
        if self.section:
            parts.append(self.section)
        return " ".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, Japanese and Latin alike.

    Each returned sentence keeps its own trailing whitespace, so the caller
    can concatenate sentences back together without inserting spaces that
    do not belong in Japanese.
    """
    sentences: list[str] = []
    start = 0
    index = 0
    length = len(text)

    while index < length:
        char = text[index]

        # Japanese: terminator alone is enough, no whitespace required
        if char in JA_SENTENCE_END:
            end = index + 1
            # Keep trailing quotes and brackets attached: 「そうだ。」
            while end < length and text[end] in CLOSING_MARKS:
                end += 1
            while end < length and text[end].isspace():
                end += 1
            sentences.append(text[start:end])
            start = index = end
            continue

        # Latin: terminator must be followed by whitespace
        if char in LATIN_SENTENCE_END and index + 1 < length and text[index + 1].isspace():
            end = index + 1
            while end < length and text[end].isspace():
                end += 1
            sentences.append(text[start:end])
            start = index = end
            continue

        index += 1

    if start < length:
        sentences.append(text[start:])

    return [s for s in sentences if s.strip()]


def _split_oversized(paragraph: str, chunk_size: int) -> list[str]:
    """Break a paragraph longer than chunk_size into groups of sentences."""
    pieces: list[str] = []
    buffer = ""

    for sentence in split_sentences(paragraph):
        # A single sentence longer than the limit gets a hard character cut
        if len(sentence) > chunk_size:
            if buffer.strip():
                pieces.append(buffer.strip())
                buffer = ""
            for start in range(0, len(sentence), chunk_size):
                pieces.append(sentence[start : start + chunk_size].strip())
            continue

        if buffer and len(buffer) + len(sentence) > chunk_size:
            pieces.append(buffer.strip())
            buffer = sentence
        else:
            # No separator added: sentences already carry their own spacing
            buffer += sentence

    if buffer.strip():
        pieces.append(buffer.strip())
    return pieces


def _tail(text: str, overlap: int) -> str:
    """Take the last `overlap` characters to prepend to the next chunk.

    Preference order: restart at a sentence boundary, then at a word
    boundary, then anywhere. Japanese has no spaces, so the raw cut is the
    normal outcome there and is harmless.
    """
    if overlap <= 0 or len(text) <= overlap:
        return text

    tail = text[-overlap:]

    for index, char in enumerate(tail[:-1]):
        if char in JA_SENTENCE_END:
            candidate = tail[index + 1 :].lstrip("".join(CLOSING_MARKS)).lstrip()
            if candidate:
                return candidate

    space = tail.find(" ")
    if space != -1:
        return tail[space + 1 :]

    return tail


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Turn one document's text into overlapping chunks."""
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) > chunk_size:
            units.extend(_split_oversized(paragraph, chunk_size))
        else:
            units.append(paragraph)

    chunks: list[str] = []
    buffer = ""

    for unit in units:
        if buffer and len(buffer) + len(unit) + 2 > chunk_size:
            chunks.append(buffer.strip())
            # Carry the tail of the previous chunk so context is not lost
            # at the seam between two chunks.
            buffer = f"{_tail(buffer, overlap)}\n\n{unit}"
        else:
            buffer = f"{buffer}\n\n{unit}".strip()

    if buffer.strip():
        chunks.append(buffer.strip())

    return [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]


def chunk_documents(
    documents: Iterable[RawDocument],
    chunk_size: int,
    overlap: int,
    key: str = "",
) -> list[Chunk]:
    """Chunk one file. Uses its heading structure when it has one, and falls
    back to size-based splitting when it does not. Ids are local to this
    call; the caller renumbers them when merging several files."""
    documents = list(documents)
    if not documents:
        return []

    # Join the pages so an article spanning a page break stays one section,
    # while remembering where each page started so citations stay accurate.
    joined = "\n".join(d.text for d in documents)
    page_starts: list[tuple[int, int | None]] = []
    offset = 0
    for document in documents:
        page_starts.append((offset, document.page))
        offset += len(document.text) + 1

    def page_at(position: int) -> int | None:
        page = page_starts[0][1]
        for start, candidate in page_starts:
            if start > position:
                break
            page = candidate
        return page

    style = detect_structure(joined)
    source = documents[0].source

    if style:
        chunks: list[Chunk] = []
        for section in split_sections(joined, style):
            page = page_at(section.offset)
            text = section.as_text()
            if len(text) <= chunk_size:
                pieces = [text]
            else:
                # An oversized article is split further, but every piece keeps
                # the heading so it stays interpretable on its own.
                heading = " ".join(p for p in (section.context, section.title) if p)
                pieces = [
                    f"{heading}\n{piece}" if heading else piece
                    for piece in split_text(section.body, chunk_size, overlap)
                ]
            for piece in pieces:
                chunks.append(
                    Chunk(
                        id=len(chunks),
                        source=source,
                        page=page,
                        text=piece,
                        key=key,
                        section=section.label(),
                    )
                )
        if chunks:
            return chunks

    # No structure detected: original size-based behaviour, page by page
    chunks = []
    for document in documents:
        for piece in split_text(document.text, chunk_size, overlap):
            chunks.append(
                Chunk(
                    id=len(chunks),
                    source=document.source,
                    page=document.page,
                    text=piece,
                    key=key,
                )
            )
    return chunks
