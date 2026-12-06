"""Word-based chunking of Markdown guides that preserves section headings."""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import List, Sequence

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[A-Za-z0-9]+")


@dataclass
class Chunk:
    """One indexed passage."""

    chunk_id: str
    source: str
    heading: str
    text: str
    start_word: int
    end_word: int

    def as_dict(self) -> dict:
        return asdict(self)

    def embed_text(self) -> str:
        """Text used for the embedding: heading breadcrumb plus passage body."""
        if self.heading:
            return self.heading + "\n" + self.text
        return self.text


def _sections(markdown_text: str) -> List[dict]:
    """Split Markdown into sections, each carrying its heading breadcrumb."""
    sections: List[dict] = []
    stack: List[tuple] = []
    current = {"heading": "", "lines": []}
    in_fence = False
    for line in markdown_text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else HEADING_RE.match(line)
        if match:
            if any(l.strip() for l in current["lines"]):
                sections.append(current)
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2).strip()))
            current = {"heading": " > ".join(title for _, title in stack), "lines": []}
        else:
            current["lines"].append(line)
    if any(l.strip() for l in current["lines"]):
        sections.append(current)
    return sections


def _has_content(words: Sequence[str]) -> bool:
    return any(WORD_RE.search(w) for w in words)


def _units(body: str) -> List[str]:
    """Split a section body into sentence-sized units.

    Prose is split on sentence punctuation so a chunk never starts or ends in
    the middle of a sentence. Table rows, list items and fenced code are kept
    whole, because splitting them would destroy their meaning.
    """
    units: List[str] = []
    in_fence = False
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if not stripped:
            continue
        if in_fence or stripped.startswith("|") or stripped.startswith("-") or stripped.startswith("*"):
            units.append(stripped)
            continue
        for sentence in SENTENCE_RE.split(stripped):
            sentence = sentence.strip()
            if sentence:
                units.append(sentence)
    return units


def chunk_markdown(
    text: str,
    source: str,
    chunk_size: int = 100,
    overlap: int = 20,
) -> List[Chunk]:
    """Chunk one Markdown document into overlapping, sentence-aligned windows.

    Chunks are packed from whole sentences until the next sentence would push
    the window past ``chunk_size`` words. The next window restarts with the
    trailing sentences whose combined length is at most ``overlap`` words, so
    consecutive chunks overlap by roughly ``overlap`` words without ever
    cutting a sentence in half. The heading breadcrumb is stored on every chunk
    and is not part of the chunk text, so no text is duplicated.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks: List[Chunk] = []
    index = 0
    for section in _sections(text):
        body = "\n".join(section["lines"])
        units = _units(body)
        if not units:
            continue
        start = 0
        while start < len(units):
            window: List[str] = []
            words = 0
            cursor = start
            while cursor < len(units):
                unit_words = len(units[cursor].split())
                if window and words + unit_words > chunk_size:
                    break
                window.append(units[cursor])
                words += unit_words
                cursor += 1
            window_words = " ".join(window).split()
            if _has_content(window_words):
                chunks.append(
                    Chunk(
                        chunk_id=f"{source}::{index:04d}",
                        source=source,
                        heading=section["heading"],
                        text=" ".join(window),
                        start_word=len(" ".join(units[:start]).split()),
                        end_word=len(" ".join(units[:cursor]).split()),
                    )
                )
                index += 1
            if cursor >= len(units):
                break
            # restart with trailing whole sentences that fit the overlap budget
            back = cursor - 1
            overlap_words = 0
            while back > start:
                candidate = len(units[back].split())
                if overlap_words + candidate > overlap:
                    break
                overlap_words += candidate
                back -= 1
            start = max(back, start + 1)
    return chunks


def chunk_documents(
    documents: Sequence[dict],
    chunk_size: int = 100,
    overlap: int = 20,
) -> List[Chunk]:
    """Chunk a list of ``{"source": str, "text": str}`` documents."""
    chunks: List[Chunk] = []
    for doc in documents:
        chunks.extend(
            chunk_markdown(doc["text"], doc["source"], chunk_size=chunk_size, overlap=overlap)
        )
    return chunks
