"""Split sections into overlapping, roughly equal-sized chunks.

Chunks never cross a section boundary (a PDF page or an HTML heading), so every chunk
has a single page number or heading to cite. Within a section we pack whole sentences
and only cut mid-sentence when a sentence alone is too long.
"""

from __future__ import annotations

import re

from kwrag.models import Chunk, Section, Source

# A sentence ends at . ! or ? followed by a capitalized word. Digits don't count, so
# abbreviations like "Sep. 2026" stay inside one sentence.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")


def chunk_sections(
    sections: list[Section],
    source: Source,
    max_words: int = 220,
    overlap_words: int = 40,
) -> list[Chunk]:
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")

    chunks: list[Chunk] = []
    for section in sections:
        for text in split_text(section.text, max_words, overlap_words):
            chunks.append(
                Chunk(
                    id=f"{source.id}#{len(chunks):04d}",
                    source_id=source.id,
                    title=source.title,
                    publisher=source.publisher,
                    url=source.url,
                    text=text,
                    page=section.page,
                    heading=section.heading,
                )
            )
    return chunks


def split_text(text: str, max_words: int, overlap_words: int) -> list[str]:
    units = _units(text, max_words)
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    new_units = 0  # units in `current` that are not overlap carried from the previous chunk

    for unit in units:
        n = len(unit.split())
        if new_units and current_words + n > max_words:
            chunks.append(" ".join(current))
            current = _tail(current, overlap_words)
            current_words = sum(len(u.split()) for u in current)
            new_units = 0
            # Drop overlap that would push the next chunk past max_words.
            while current and current_words + n > max_words:
                current_words -= len(current.pop(0).split())
        current.append(unit)
        current_words += n
        new_units += 1

    if new_units:
        chunks.append(" ".join(current))
    return chunks


def _units(text: str, max_words: int) -> list[str]:
    """Sentences, split per paragraph; a sentence longer than max_words is cut into windows.

    Packing sentences (not paragraphs) keeps chunk sizes even and lets the overlap carry
    whole sentences into the next chunk.
    """
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        for sentence in _SENTENCE_END.split(paragraph):
            words = sentence.split()
            for start in range(0, len(words), max_words):
                units.append(" ".join(words[start : start + max_words]))
    return units


def _tail(units: list[str], overlap_words: int) -> list[str]:
    """The trailing units of a chunk that fit in the overlap budget."""
    if overlap_words <= 0:
        return []
    tail: list[str] = []
    words = 0
    for unit in reversed(units):
        n = len(unit.split())
        if words + n > overlap_words:
            break
        tail.insert(0, unit)
        words += n
    return tail
