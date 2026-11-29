"""Tests for vaultkeeper.rag.extract. Every document is generated under tmp_path."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf
import pytest

from vaultkeeper.common.config import Config, RagSettings
from vaultkeeper.rag import extract as X
from vaultkeeper.rag import sources as S
from vaultkeeper.rag.extract import Extraction, extract
from vaultkeeper.rag.sources import IndexScope, discover

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W_STRICT = "http://purl.oclc.org/ooxml/wordprocessingml/main"
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"


# --- fixtures ---------------------------------------------------------------------------------


def make_scope(folder: Path, **rag) -> IndexScope:
    return IndexScope(
        Config(
            config_path=folder.parent / "c.yaml",
            allowed_roots=(folder.parent / "elsewhere",),
            db_path=folder.parent / "data" / "vk.db",
            index_folders=(folder.resolve(),),
            rag=RagSettings(**rag),
        )
    )


@pytest.fixture
def run(tmp_path: Path):
    """run("a.txt", data, **rag settings) -> Extraction, through the real discovery and open."""
    folder = tmp_path / "docs"
    folder.mkdir()

    def _run(name: str, data: bytes | str, **rag) -> Extraction:
        (folder / name).write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
        scope = make_scope(folder, **rag)
        (source,) = discover(scope).files
        return extract(scope, source)

    return _run


def pdf(*pages: str, **save) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes(**save)
    doc.close()
    return data


def p(*texts: str) -> str:
    return "<w:p>" + "".join(f'<w:r><w:t xml:space="preserve">{escape(t)}</w:t></w:r>' for t in texts) + "</w:p>"


def document_xml(body: str, ns: str = W, prolog: str = '<?xml version="1.0" encoding="UTF-8"?>') -> str:
    return f'{prolog}<w:document xmlns:w="{ns}" xmlns:mc="{MC}"><w:body>{body}</w:body></w:document>'


def zipped(entries: dict[str, str | bytes], compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return out.getvalue()


def docx(*paragraphs: str, **kw) -> bytes:
    return zipped({"word/document.xml": document_xml("".join(p(t) for t in paragraphs), **kw)})


def docx_body(body: str, **kw) -> bytes:
    return zipped({"word/document.xml": document_xml(body, **kw)})


def units(result: Extraction) -> list[tuple[int, str]]:
    """Every (citation number, text) unit, rebuilt from the blocks."""
    found = []
    for block in result.blocks:
        ends = [*[s - 1 for s in block.starts[1:]], len(block.text)]
        found += [(block.first + i, block.text[a:b]) for i, (a, b) in enumerate(zip(block.starts, ends))]
    return found


# --- plain text and Markdown --------------------------------------------------------------------


@pytest.mark.parametrize("name", ["a.txt", "a.md", "A.MD"])
def test_text_lines_are_numbered_from_one(run, name: str):
    result = run(name, "# one\n\nthree\n")
    assert result.status == "ok" and not result.lossy
    assert [b.kind for b in result.blocks] == ["line"]
    assert units(result)[:3] == [(1, "# one"), (2, ""), (3, "three")]


def test_every_newline_style_counts_the_same(run):
    assert units(run("a.txt", "a\r\nb\rc\nd")) == [(1, "a"), (2, "b"), (3, "c"), (4, "d")]


def test_unicode_separators_are_not_line_breaks(run):
    """Editors number lines by newline only; str.splitlines() would split here."""
    assert units(run("a.txt", "a\u2028b\x0bc\x85d\nnext")) == [(1, "a\u2028b\x0bc\x85d"), (2, "next")]


def test_bom_is_stripped_and_unicode_kept(run):
    result = run("a.txt", b"\xef\xbb\xbf" + "naïve 日本語 😀".encode())
    assert units(result) == [(1, "naïve 日本語 😀")] and not result.lossy


def test_invalid_utf8_is_replaced_and_flagged(run):
    result = run("a.txt", b"caf\xe9")
    assert units(result) == [(1, "caf\ufffd")] and result.lossy and result.status == "ok"


@pytest.mark.parametrize("data", [b"a\0b", "utf-16".encode("utf-16"), b"\x89PNG\r\n\x1a\n\0\0"])
def test_binary_text_file(run, data: bytes):
    result = run("a.txt", data)
    assert result.status == "not_text" and result.blocks == ()


@pytest.mark.parametrize("name", ["a.txt", "a.md", "a.pdf", "a.docx"])
def test_zero_byte_file_is_empty_in_every_format(run, name: str):
    result = run(name, b"")
    assert result.status == "empty" and result.blocks == ()


@pytest.mark.parametrize("data", [" \n\t\r\n ", b"\xef\xbb\xbf"])
def test_blank_text_is_empty(run, data):
    assert run("a.txt", data).status == "empty"


# --- PDF -----------------------------------------------------------------------------------------


def test_pdf_pages_are_numbered_from_one_and_blank_pages_keep_their_number(run):
    result = run("a.pdf", pdf("first page", "", "third page"))
    assert result.status == "ok" and not result.lossy
    assert [(b.kind, b.first, b.text.strip()) for b in result.blocks] == [("page", 1, "first page"), ("page", 3, "third page")]


def test_handwritten_pdf_from_the_sandbox_generator(run):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import make_sandbox

    result = run("a.pdf", make_sandbox.make_pdf(["Sandbox Title", "body line"]))
    assert result.status == "ok" and "body line" in result.blocks[0].text


@pytest.mark.parametrize("data", [b"not a pdf" * 50, b"%PDF-1.7\njunk", b"<html><body>hi</body></html>", b"\x89PNG\r\n\x1a\n" + b"x" * 99])
def test_malformed_pdf(run, data: bytes):
    """Includes HTML: PyMuPDF opens that as an HTML document even when told it is a PDF."""
    result = run("a.pdf", data)
    assert result.status == "malformed" and result.blocks == ()


# Cut where MuPDF "repairs" the file into 0 pages (15 %), or one page without text (55 %, 60 %).
DAMAGED = [15, 55, 60]


@pytest.mark.parametrize("percent", DAMAGED)
def test_damaged_pdf_without_recoverable_text_is_malformed_not_empty(run, percent: int):
    data = pdf("hello")
    result = run("a.pdf", data[: len(data) * percent // 100])
    assert result.status == "malformed" and "damaged" in result.detail


def test_repaired_pdf_with_text_is_ok_but_flagged(run):
    data = pdf("hello world")
    result = run("a.pdf", data[: data.rindex(b"startxref")])
    assert result.status == "ok" and result.lossy and "hello world" in result.blocks[0].text


def test_pdf_without_text_is_empty(run):
    result = run("a.pdf", pdf("", ""))
    assert result.status == "empty" and "OCR" in result.detail


def test_password_protected_pdf_is_explicit(run):
    data = pdf("secret", encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o")
    assert run("a.pdf", data).status == "encrypted"


def test_pdf_page_limit(run):
    assert run("a.pdf", pdf("a", "b"), max_pdf_pages=2).status == "ok"
    assert run("a.pdf", pdf("a", "b", "c"), max_pdf_pages=2).status == "too_large"


def test_pdf_text_limit_stops_early(run, monkeypatch):
    read: list[int] = []
    original = X._page_text
    monkeypatch.setattr(X, "_page_text", lambda page: (read.append(page.number), original(page))[1])
    result = run("a.pdf", pdf("x" * 40, "y" * 40, "z" * 40), max_extracted_chars=50)
    assert result.status == "too_large" and result.blocks == () and read == [0, 1]


def test_pdf_ligatures_are_expanded_for_keyword_search(run, monkeypatch):
    assert X._PDF_FLAGS & pymupdf.TEXT_PRESERVE_LIGATURES == 0


def test_pdf_text_is_always_storable_as_utf8(run, monkeypatch):
    monkeypatch.setattr(X, "_page_text", lambda page: "ok \ud800 \0 end")
    result = run("a.pdf", pdf("x"))
    assert result.blocks[0].text == "ok \ufffd \ufffd end"


def test_pdf_parser_failure_in_the_middle_is_malformed(run, monkeypatch):
    def boom(page):
        raise RuntimeError("secret detail from the document")

    monkeypatch.setattr(X, "_page_text", boom)
    result = run("a.pdf", pdf("x"))
    assert result.status == "malformed" and "RuntimeError" in result.detail and "secret" not in result.detail


def test_damaged_pdf_prints_nothing(tmp_path: Path):
    """stdout will carry the MCP protocol later; the parser must not write to it (or to stderr).
    In a fresh process, because pytest's capture hides what MuPDF prints."""
    data = pdf("hello")
    (tmp_path / "a.pdf").write_bytes(data[: len(data) * 55 // 100])
    code = """\
import sys, pymupdf
from pathlib import Path
from vaultkeeper.common.config import RagSettings
from vaultkeeper.rag import extract as X
data = Path(sys.argv[2]).read_bytes()
if sys.argv[1] == 'raw':
    [page.get_text() for page in pymupdf.open(stream=data, filetype='pdf')]
else:
    try:
        X._pdf(data, RagSettings())
    except X._Stop:
        pass
"""

    def output(mode: str) -> str:
        done = subprocess.run([sys.executable, "-c", code, mode, str(tmp_path / "a.pdf")], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return done.stdout + done.stderr

    assert "MuPDF" in output("raw")  # the fixture really does provoke output
    assert output("extract") == ""


# --- DOCX ----------------------------------------------------------------------------------------


def test_docx_paragraphs_are_numbered_from_one_including_empty_ones(run):
    result = run("a.docx", docx("First", "", "Third & <last> 日本語"))
    assert result.status == "ok"
    assert [b.kind for b in result.blocks] == ["paragraph"]
    assert units(result) == [(1, "First"), (2, ""), (3, "Third & <last> 日本語")]


def test_docx_strict_namespace_stored_entry_and_utf16_xml(run):
    xml = document_xml(p("strict"), ns=W_STRICT)
    assert units(run("a.docx", zipped({"word/document.xml": xml}, zipfile.ZIP_STORED))) == [(1, "strict")]
    utf16 = document_xml(p("wide ☃"), prolog='<?xml version="1.0" encoding="UTF-16"?>').encode("utf-16")
    assert units(run("a.docx", zipped({"word/document.xml": utf16}))) == [(1, "wide ☃")]


def test_docx_runs_tabs_breaks_and_tab_stops(run):
    body = (
        "<w:p><w:pPr><w:tabs><w:tab/></w:tabs></w:pPr><w:r><w:t>a</w:t><w:tab/><w:t>b</w:t><w:br/><w:t>c</w:t>"
        "<w:noBreakHyphen/><w:t>d</w:t></w:r><w:hyperlink><w:r><w:t>link</w:t></w:r></w:hyperlink></w:p>" + p("next")
    )
    result = run("a.docx", docx_body(body))
    # A break inside a paragraph is a newline in its text, but not a new paragraph number.
    assert result.blocks[0].text == "a\tb\nc-dlink\nnext"
    assert result.blocks[0].starts == (0, len("a\tb\nc-dlink\n"))


def test_docx_deleted_moved_and_field_code_text_is_left_out(run):
    body = (
        "<w:p><w:del><w:r><w:delText>gone</w:delText></w:r></w:del><w:moveFrom><w:r><w:t>moved</w:t></w:r></w:moveFrom>"
        "<w:ins><w:r><w:t>kept</w:t></w:r></w:ins><w:r><w:instrText>PAGE</w:instrText></w:r></w:p>"
    )
    assert units(run("a.docx", docx_body(body))) == [(1, "kept")]


def test_docx_tables_and_text_boxes_number_in_document_order_without_duplicates(run):
    box = "<w:txbxContent>" + p("boxed") + "</w:txbxContent>"
    body = (
        p("before")
        + f"<w:p><w:r><w:t>anchor</w:t></w:r><w:r><mc:AlternateContent><mc:Choice>{box}</mc:Choice>"
        + f"<mc:Fallback>{box}</mc:Fallback></mc:AlternateContent></w:r><w:r><w:t> tail</w:t></w:r></w:p>"
        + f"<w:tbl><w:tr><w:tc>{p('cell')}</w:tc></w:tr></w:tbl>"
    )
    assert units(run("a.docx", docx_body(body))) == [(1, "before"), (2, "anchor tail"), (3, "boxed"), (4, "cell")]


def test_docx_numbering_follows_the_extracted_order_and_skips_ignored_paragraphs(run):
    """Paragraphs in fallback content, tracked deletions and moved-away text take no number."""
    body = (
        p("one")
        + f"<w:p><w:r><mc:AlternateContent><mc:Choice/><mc:Fallback>{p('f1')}{p('f2')}</mc:Fallback></mc:AlternateContent></w:r>"
        + "<w:r><w:t>two</w:t></w:r></w:p>"
        + f"<w:del>{p('deleted')}</w:del><w:moveFrom>{p('moved')}</w:moveFrom>"
        + p("three")
    )
    assert units(run("a.docx", docx_body(body))) == [(1, "one"), (2, "two"), (3, "three")]


def test_docx_without_text_is_empty(run):
    assert run("a.docx", docx("", "  ")).status == "empty"


@pytest.mark.parametrize(
    "data",
    [
        b"not a zip at all",
        b"PK\x03\x04 truncated",
        b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"x" * 600,  # legacy .doc / password-protected container
        zipped({"hello.txt": "no document part"}),
        zipped({"word/document.xml": "<w:document"}),
        zipped({"word/document.xml": "<html><body>wrong root</body></html>"}),
        zipped({"word/document.xml": b""}),
        zipped({"word/document.xml": document_xml(p("x"))})[:-30],
        zipped({"word/document.xml": document_xml("<w:p>" * 400 + "</w:p>" * 400)}),  # absurd nesting
        zipped({"word/document.xml": document_xml(p("x"))}, zipfile.ZIP_LZMA),
    ],
)
def test_malformed_docx(run, data: bytes):
    result = run("a.docx", data)
    assert result.status == "malformed" and result.blocks == ()


def test_docx_corrupt_compressed_data(run):
    data = bytearray(docx("hello " * 200))
    start = data.index(b"word/document.xml") + len("word/document.xml")
    data[start + 5 : start + 25] = b"\xff" * 20
    assert run("a.docx", bytes(data)).status == "malformed"


def test_docx_with_two_main_parts_is_malformed(run):
    """Readers disagree about which duplicate wins, so the text indexed might not be the text seen."""
    with pytest.warns(UserWarning):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as zf:
            zf.writestr("word/document.xml", document_xml(p("one")))
            zf.writestr("word/document.xml", document_xml(p("two")))
    assert run("a.docx", out.getvalue()).status == "malformed"


@pytest.mark.parametrize(
    "dtd",
    [
        '<!DOCTYPE d [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;">]>',  # entity expansion
        '<!DOCTYPE d [<!ENTITY x SYSTEM "file:///etc/passwd">]>',  # external entity
        "<!DOCTYPE d>",
    ],
)
def test_docx_with_a_dtd_is_refused(run, dtd: str):
    body = "<w:p><w:r><w:t>hi</w:t></w:r></w:p>"
    xml = document_xml(body, prolog=f'<?xml version="1.0"?>{dtd}')
    result = run("a.docx", zipped({"word/document.xml": xml}))
    assert result.status == "malformed" and "DTD" in result.detail


def test_docx_decompression_bomb_is_refused_from_its_declared_size(run, monkeypatch):
    data = docx_body(" " * 300_000)
    assert len(data) < 5_000
    monkeypatch.setattr(zipfile.ZipFile, "open", lambda *a, **k: pytest.fail("must not decompress"))
    assert run("a.docx", data, max_docx_xml_bytes=100_000).status == "too_large"


def test_docx_that_lies_about_its_size_is_still_bounded(run):
    """The declared size says 10 bytes; the stream holds far more than the limit."""
    data = bytearray(docx_body(" " * 300_000))
    central = data.rindex(b"PK\x01\x02")
    data[central + 24 : central + 28] = (10).to_bytes(4, "little")
    assert run("a.docx", bytes(data), max_docx_xml_bytes=100_000).status in ("malformed", "too_large")


def test_docx_with_an_absurd_number_of_entries_is_refused_before_they_are_parsed(run, monkeypatch):
    data = zipped({f"f{i}": b"" for i in range(X.MAX_DOCX_ENTRIES + 1)})
    monkeypatch.setattr(zipfile, "ZipFile", lambda *a, **k: pytest.fail("must not parse the directory"))
    assert run("a.docx", data).status == "too_large"


def test_docx_text_limit(run):
    result = run("a.docx", docx("x" * 12), max_extracted_chars=11)
    assert result.status == "too_large" and result.blocks == ()
    # Empty paragraphs count too: each one after the first adds a separator.
    assert run("a.docx", docx(*[""] * 50), max_extracted_chars=20).status == "too_large"


@pytest.mark.parametrize(
    "paragraphs, text",
    [
        (["x"], "x"),  # one character, no separator
        (["xyz"], "xyz"),
        (["x", "y"], "x\ny"),
        (["", "x"], "\nx"),
        (["x", ""], "x\n"),
        (["a", "", "bc"], "a\n\nbc"),
        (["日本", "😀"], "日本\n😀"),
    ],
)
def test_docx_text_limit_counts_exactly_the_text_produced(run, paragraphs: list[str], text: str):
    exact = run("a.docx", docx(*paragraphs), max_extracted_chars=len(text))
    assert exact.status == "ok" and exact.blocks[0].text == text
    if len(text) > 1:  # the same document is one character over a limit one lower
        assert run("a.docx", docx(*paragraphs), max_extracted_chars=len(text) - 1).status == "too_large"


def test_docx_one_character_over_a_limit_of_one(run):
    assert run("a.docx", docx("x"), max_extracted_chars=1).status == "ok"
    assert run("a.docx", docx("xy"), max_extracted_chars=1).status == "too_large"
    assert run("a.docx", docx("x", ""), max_extracted_chars=1).status == "too_large"


def test_docx_limit_counts_separators_of_nested_paragraphs_and_no_ignored_text(run):
    body = (
        "<w:p><w:r><w:t>a</w:t></w:r><w:r><mc:AlternateContent><mc:Choice><w:txbxContent>" + p("b") + "</w:txbxContent></mc:Choice>"
        "<mc:Fallback>" + p("ignored") * 5 + "</mc:Fallback></mc:AlternateContent></w:r></w:p>"
    )
    result = run("a.docx", docx_body(body), max_extracted_chars=3)
    assert result.status == "ok" and result.blocks[0].text == "a\nb"
    assert run("a.docx", docx_body(body), max_extracted_chars=2).status == "too_large"


def test_encrypted_docx_entry(run):
    data = bytearray(docx("x"))
    central = data.rindex(b"PK\x01\x02")
    data[central + 8] |= 1
    assert run("a.docx", bytes(data)).status == "encrypted"


# --- limits and availability, all formats --------------------------------------------------------


def test_text_limit_for_plain_text(run):
    assert run("a.txt", "x" * 10, max_extracted_chars=10).status == "ok"
    assert run("a.txt", "x" * 11, max_extracted_chars=10).status == "too_large"


@pytest.mark.parametrize("name", ["a.txt", "a.md", "a.pdf", "a.docx"])
def test_oversized_file_is_never_opened(run, monkeypatch, name: str):
    monkeypatch.setattr(S, "_os_open", lambda *a, **k: pytest.fail("must not open"))
    result = run(name, b"x" * 101, max_file_bytes=100)
    assert result.status == "too_large" and result.blocks == ()


def test_changed_source_is_an_outcome_not_an_exception(tmp_path: Path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.txt").write_text("x")
    scope = make_scope(folder)
    (source,) = discover(scope).files
    (folder / "a.txt").unlink()
    result = extract(scope, source)
    assert result.status == "unavailable" and result.detail.startswith("NOT_FOUND")


def test_unicode_path_in_every_format(tmp_path: Path):
    folder = tmp_path / "Ünïcode 日本"
    folder.mkdir()
    for name, data in {"é.txt": b"x", "ñ 😀.md": b"x", "ü.pdf": pdf("x"), "文書.docx": docx("x")}.items():
        (folder / name).write_bytes(data)
    scope = make_scope(folder)
    found = discover(scope).files
    assert len(found) == 4 and {extract(scope, f).status for f in found} == {"ok"}


def test_extraction_changes_nothing_on_disk(tmp_path: Path):
    folder = tmp_path / "docs"
    folder.mkdir()
    for name, data in {"a.txt": b"x", "a.pdf": pdf("x"), "a.docx": docx("x")}.items():
        (folder / name).write_bytes(data)
    before = {f.name: (f.read_bytes(), os.stat(f).st_mtime_ns) for f in folder.iterdir()}
    scope = make_scope(folder)
    for source in discover(scope).files:
        extract(scope, source)
    assert {f.name: (f.read_bytes(), os.stat(f).st_mtime_ns) for f in folder.iterdir()} == before
    assert sorted(f.name for f in tmp_path.iterdir()) == ["docs"]
