"""Tests for vaultkeeper.rag.chunk: bounds, overlap, and exact citations."""

from __future__ import annotations

import itertools
import random
from pathlib import Path

import pytest

from test_rag_extract import docx, make_scope, pdf
from vaultkeeper.common.config import RagSettings
from vaultkeeper.rag.chunk import Chunk, chunk_blocks
from vaultkeeper.rag.extract import Block, extract, line_block
from vaultkeeper.rag.sources import discover


def chunks(text: str, size: int = 20, overlap: int = 5, kind: str = "line") -> list[Chunk]:
    blocks = [line_block(text)] if kind == "line" else [Block(text, kind, 1, (0,))]
    return list(chunk_blocks(blocks, Path("/d/a.txt"), RagSettings(chunk_chars=size, chunk_overlap_chars=overlap)))


def test_short_text_is_one_chunk():
    (only,) = chunks("hello\nworld")
    assert only.text == "hello\nworld" and only.ordinal == 0
    assert (only.citation.path, only.citation.kind, only.citation.start, only.citation.end) == ("/d/a.txt", "line", 1, 2)


def test_overlap_is_exact_when_there_is_nothing_to_trim():
    text = "".join(chr(97 + i % 26) for i in range(60))
    found = chunks(text, size=20, overlap=5)
    assert [(c.char_start, c.char_end) for c in found] == [(0, 20), (15, 35), (30, 50), (45, 60)]
    assert all(a.text[-5:] == b.text[:5] for a, b in itertools.pairwise(found))
    assert [c.ordinal for c in found] == [0, 1, 2, 3]


def test_zero_overlap():
    found = chunks("abcdefghij" * 3, size=10, overlap=0)
    assert [c.text for c in found] == ["abcdefghij"] * 3


def test_text_of_exactly_one_chunk_and_one_more():
    assert len(chunks("x" * 20, size=20)) == 1
    assert [len(c.text) for c in chunks("x" * 21, size=20)] == [20, 6]


def test_prefers_a_line_break_then_a_space_then_a_hard_cut():
    assert chunks("aaaa bbbb cccc\ndddd eeee ffff", size=20, overlap=0)[0].text == "aaaa bbbb cccc"
    assert chunks("aaaa bbbb cccc dddd eeee ffff", size=20, overlap=0)[0].text == "aaaa bbbb cccc dddd"
    assert chunks("a" * 50, size=20, overlap=0)[0].text == "a" * 20


def test_line_citations_point_at_exactly_the_lines_the_chunk_came_from():
    lines = [f"line {i:03d} " + "x" * (i % 17) for i in range(1, 60)]
    lines[10] = lines[30] = ""
    for c in chunks("\n".join(lines), size=90, overlap=30):
        cited = lines[c.citation.start - 1 : c.citation.end]
        assert c.text in "\n".join(cited)
        # ... and no line at either end is cited without contributing.
        assert c.text not in "\n".join(cited[1:]) and c.text not in "\n".join(cited[:-1])


def test_blank_edges_are_trimmed_so_blank_lines_are_not_cited():
    (only,) = chunks("\n\n  hello  \n\n\n")
    assert (only.text, only.citation.start, only.citation.end) == ("hello", 3, 3)


def test_long_single_line_keeps_citing_that_line_with_distinct_offsets():
    found = chunks("first\n" + "x" * 100, size=20, overlap=5)
    assert {(c.citation.start, c.citation.end) for c in found[1:]} == {(2, 2)}
    assert len({c.char_start for c in found}) == len(found)


def test_whitespace_runs_produce_no_empty_or_repeated_chunks():
    found = chunks("start" + " " * 500 + "end" + "\n" * 500, size=20, overlap=10)
    assert [c.text for c in found if c.text.strip()] == [c.text for c in found]
    assert len({c.char_end for c in found}) == len(found)
    assert found[0].text == "start" and found[-1].text == "end"


@pytest.mark.parametrize("seed", range(25))
def test_invariants_on_random_text(seed: int):
    rng = random.Random(seed)
    text = "".join(rng.choice("abcdef é😀  \n\t") for _ in range(rng.randrange(1, 900)))
    size = rng.randrange(1, 60)
    overlap = rng.randrange(0, size // 2 + 1)
    found = chunks(text, size, overlap)
    covered: set[int] = set()
    for c in found:
        assert 0 < len(c.text) <= size
        assert c.text == text[c.char_start : c.char_end]
        covered.update(range(c.char_start, c.char_end))
    assert all(i in covered for i, ch in enumerate(text) if not ch.isspace())  # nothing is lost
    for a, b in itertools.pairwise(found):
        assert a.char_start < b.char_start and a.char_end < b.char_end
        assert a.char_end - b.char_start <= overlap


def test_chunks_are_produced_lazily():
    produced = chunk_blocks([line_block("x" * 1_000_000)], Path("a.txt"), RagSettings())
    assert len(next(produced).text) == 1200


def test_reproducible():
    text = "Some words here.\n" * 80
    assert chunks(text, 70, 20) == chunks(text, 70, 20)


# --- end to end, per format ----------------------------------------------------------------------


def chunked(tmp_path: Path, name: str, data: bytes, **rag) -> tuple[list[Chunk], Path]:
    folder = tmp_path / "Dokümente 日本"
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(data)
    scope = make_scope(folder, **rag)
    (source,) = [f for f in discover(scope).files if f.rel == name]
    result = extract(scope, source)
    assert result.status == "ok"
    return list(chunk_blocks(result.blocks, source.path, scope.settings)), path.resolve()


def test_pdf_chunks_never_cross_a_page_and_cite_it(tmp_path: Path):
    found, path = chunked(tmp_path, "a.pdf", pdf("alpha " * 12, "", "gamma " * 12), chunk_chars=40, chunk_overlap_chars=10)
    assert {c.citation.start for c in found} == {1, 3}
    for c in found:
        assert c.citation.start == c.citation.end and c.citation.kind == "page"
        assert ("alpha" in c.text) != ("gamma" in c.text) and (("alpha" in c.text) == (c.citation.start == 1))
        assert c.citation.path == path.as_posix()
    assert found[0].citation.label() == "page 1"
    assert len(found) > 2  # each page really was split


def test_docx_chunks_cite_paragraph_numbers(tmp_path: Path):
    paragraphs = [f"paragraph number {i}" for i in range(1, 11)]
    paragraphs[3] = ""
    found, path = chunked(tmp_path, "文書.docx", docx(*paragraphs), chunk_chars=60, chunk_overlap_chars=15)
    assert found[0].citation.start == 1 and found[-1].citation.end == 10
    for c in found:
        assert c.text in "\n".join(paragraphs[c.citation.start - 1 : c.citation.end])
        assert c.citation.kind == "paragraph" and c.citation.path == path.as_posix()
    assert found[0].citation.label() == f"paragraphs 1-{found[0].citation.end}"


@pytest.mark.parametrize("name", ["a.txt", "a.md"])
def test_text_chunks_cite_lines_of_the_original_file(tmp_path: Path, name: str):
    data = "\r\n".join(f"original line {i}" for i in range(1, 30)).encode()
    found, path = chunked(tmp_path, name, data, chunk_chars=70, chunk_overlap_chars=20)
    original = data.decode().split("\r\n")
    for c in found:
        assert c.text in "\n".join(original[c.citation.start - 1 : c.citation.end])
    assert found[0].citation.label() == f"lines 1-{found[0].citation.end}"


def test_single_line_label():
    (only,) = chunks("x")
    assert only.citation.label() == "line 1"
