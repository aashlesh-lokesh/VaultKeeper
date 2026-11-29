"""Split extracted blocks into bounded, overlapping chunks, each with an exact citation.

A chunk's text is exactly block.text[char_start:char_end]: nothing is rewritten, so the same file and
settings always give the same chunks, and a citation can be checked against the file. Chunks never
cross a block, so a PDF chunk always cites exactly one page.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from vaultkeeper.common.config import RagSettings
from vaultkeeper.rag.extract import Block


@dataclass(frozen=True)
class Citation:
    path: str  # canonical absolute path, forward slashes
    kind: str  # "page" | "paragraph" | "line"
    start: int  # 1-based, inclusive
    end: int

    def label(self) -> str:
        if self.start == self.end:
            return f"{self.kind} {self.start}"
        return f"{self.kind}s {self.start}-{self.end}"


@dataclass(frozen=True)
class Chunk:
    text: str
    citation: Citation
    ordinal: int  # 0-based position in the file
    char_start: int  # offsets in the block's text; they tell apart chunks of one long page/line
    char_end: int


def chunk_blocks(blocks: Iterable[Block], path: Path, settings: RagSettings) -> Iterator[Chunk]:
    """Lazily, so a caller can embed and store chunks in batches."""
    size, overlap = settings.chunk_chars, settings.chunk_overlap_chars
    ordinal = 0
    for block in blocks:
        text = block.text
        length = len(text.rstrip())
        position = 0
        emitted_to = 0
        while position < length:
            if text[position].isspace():  # before sizing, so a chunk is never mostly trimmed away
                position += 1
                continue
            cut = _cut(text, position, length, size, overlap)
            end = position + len(text[position:cut].rstrip())
            if end > emitted_to:  # else: only whitespace beyond what was already emitted
                first, last = _unit(block, position), _unit(block, end - 1)
                citation = Citation(path.as_posix(), block.kind, first, last)
                yield Chunk(text[position:end], citation, ordinal, position, end)
                ordinal += 1
                emitted_to = end
            if cut == length:
                break
            position = cut - overlap


def _unit(block: Block, offset: int) -> int:
    return block.first + bisect_right(block.starts, offset) - 1


def _cut(text: str, position: int, length: int, size: int, overlap: int) -> int:
    """Where the chunk starting at `position` ends: after the last line break in its tail, else after
    the last space or tab there, else at the hard limit. The tail starts past the overlap (which is at
    most half a chunk), so every step advances by at least about a quarter of a chunk."""
    limit = position + size
    if limit >= length:
        return length
    floor = position + overlap + (size - overlap) // 2
    cut = text.rfind("\n", floor, limit)
    if cut < 0:
        cut = max(text.rfind(" ", floor, limit), text.rfind("\t", floor, limit))
    return limit if cut < 0 else cut + 1
