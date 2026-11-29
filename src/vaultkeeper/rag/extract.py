"""Turn one source file into text blocks that remember where each piece came from.

extract() never raises for a bad document: every file gets an explicit outcome (see the statuses).
A file yields all of its text or none of it; a limit that is hit is an outcome, not a silent cut.

Documents are untrusted input, so each parser is bounded:
  - the file itself is read through read_source() (rag.max_file_bytes);
  - extracted text is counted as it is produced (rag.max_extracted_chars);
  - PDFs are limited in pages; a DOCX is limited in ZIP entries and in the decompressed size of the one
    part that is read, and its XML is streamed (no tree) with DTDs refused, so entities cannot expand.
Error details name the exception type only. They never repeat text from the document.

Line numbers count \\n, \\r\\n and \\r, as editors do. DOCX paragraph numbers are 1-based and follow the
extracted document order, see _DocxParser.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any
from xml.parsers import expat

import pymupdf

from vaultkeeper.common.config import RagSettings
from vaultkeeper.common.errors import VaultError
from vaultkeeper.rag.sources import SOURCE_TOO_LARGE, IndexScope, SourceFile, read_source

# Outcomes.
OK = "ok"
EMPTY = "empty"  # valid, but there is no text to index
MALFORMED = "malformed"  # not a readable document of its type
NOT_TEXT = "not_text"  # a .txt/.md file that is binary (or UTF-16/32)
ENCRYPTED = "encrypted"  # needs a password
TOO_LARGE = "too_large"  # a configured limit was exceeded
UNAVAILABLE = "unavailable"  # could not be opened safely (vanished, replaced, excluded, unreadable, ...)

MAX_DOCX_ENTRIES = 2_000
MAX_XML_DEPTH = 256
_ZIP_CENTRAL_ENTRY = b"PK\x01\x02"
_DOCX_MAIN_PART = "word/document.xml"
_STREAM_BYTES = 1 << 16

# Part of what the index remembers about each file: bump it when extraction or chunking changes, so
# unchanged files are processed again. A PyMuPDF upgrade can change PDF text, so its version is included.
EXTRACTION_VERSION = f"1/pymupdf-{pymupdf.VersionBind}"

# The default text flags keep ligatures as single characters, which would hide "office" from keyword search.
_PDF_FLAGS = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES
_NEWLINES = re.compile(r"\r\n?")
_UNSTORABLE = re.compile("[\0\ud800-\udfff]")  # NUL and lone surrogates


@dataclass(frozen=True)
class Block:
    """Text that chunks may span. Units are numbered consecutively: unit i (a page, paragraph or
    line) is number first + i and begins at text[starts[i]]."""

    text: str
    kind: str  # "page" | "paragraph" | "line"
    first: int
    starts: tuple[int, ...]


@dataclass(frozen=True)
class Extraction:
    status: str
    blocks: tuple[Block, ...] = ()
    detail: str = ""  # why, for anything but a clean OK
    lossy: bool = False  # text is usable but may be incomplete (invalid UTF-8 replaced, PDF repaired)


class _Stop(Exception):
    """Ends an extraction with a given outcome."""

    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def extract(scope: IndexScope, source: SourceFile) -> Extraction:
    try:
        data = read_source(scope, source)
    except VaultError as exc:
        return Extraction(TOO_LARGE if exc.code == SOURCE_TOO_LARGE else UNAVAILABLE, detail=str(exc))
    return extract_bytes(data, PurePath(source.path).suffix, scope.settings)


def extract_bytes(data: bytes, suffix: str, settings: RagSettings) -> Extraction:
    """Parse bytes already read. A pure function of its arguments, so a hash of `data` identifies the result."""
    if not data:
        return Extraction(EMPTY, detail="the file is empty")
    suffix = suffix.lower()
    parse = {".pdf": _pdf, ".docx": _docx, ".md": _text, ".txt": _text}.get(suffix)
    if parse is None:
        return Extraction(UNAVAILABLE, detail=f"unsupported file type '{suffix}'")
    try:
        return parse(data, settings)
    except _Stop as stop:
        return Extraction(stop.status, detail=stop.detail)


def _too_much_text(settings: RagSettings) -> _Stop:
    return _Stop(TOO_LARGE, f"more than rag.max_extracted_chars ({settings.max_extracted_chars:,}) characters of text")


# ---------------------------------------------------------------------------------------------
# Plain text and Markdown
# ---------------------------------------------------------------------------------------------


def line_block(text: str) -> Block:
    text = _NEWLINES.sub("\n", text)
    starts = (0, *(m.end() for m in re.finditer("\n", text)))
    return Block(text, "line", 1, starts)


def _text(data: bytes, settings: RagSettings) -> Extraction:
    if b"\0" in data:  # same rule as read_text_file (D11): UTF-8 text never contains NUL
        return Extraction(NOT_TEXT, detail="contains NUL bytes (binary or UTF-16/32); only UTF-8 is supported")
    try:
        text, lossy = data.decode("utf-8-sig"), False
    except UnicodeDecodeError:
        text, lossy = data.decode("utf-8-sig", errors="replace"), True
    if len(text) > settings.max_extracted_chars:
        raise _too_much_text(settings)
    if not text.strip():
        return Extraction(EMPTY, detail="the file contains only whitespace")
    return Extraction(OK, (line_block(text),), "invalid UTF-8 was replaced" if lossy else "", lossy)


# ---------------------------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------------------------


def _page_text(page: pymupdf.Page) -> str:
    return page.get_text("text", flags=_PDF_FLAGS)


def _pdf(data: bytes, settings: RagSettings) -> Extraction:
    # MuPDF prints diagnostics by default; stdout/stderr belong to the MCP server that will host this.
    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if not doc.is_pdf:  # content sniffing can override filetype (HTML, images, ...)
                raise _Stop(MALFORMED, "not a PDF")
            if doc.needs_pass:
                raise _Stop(ENCRYPTED, "the PDF needs a password")
            if doc.page_count > settings.max_pdf_pages:
                raise _Stop(TOO_LARGE, f"more than rag.max_pdf_pages ({settings.max_pdf_pages:,}) pages")
            blocks: list[Block] = []
            total = 0
            for index in range(doc.page_count):
                text = _UNSTORABLE.sub("\ufffd", _page_text(doc[index]))
                total += len(text)
                if total > settings.max_extracted_chars:
                    raise _too_much_text(settings)
                if text.strip():
                    blocks.append(Block(text, "page", index + 1, (0,)))
            repaired = bool(doc.is_repaired)
    except (_Stop, MemoryError):
        raise
    except Exception as exc:  # whatever the native parser raises for a bad document
        raise _Stop(MALFORMED, f"the PDF could not be read ({type(exc).__name__})") from exc
    if not blocks and repaired:
        raise _Stop(MALFORMED, "the PDF is damaged and no text could be recovered")
    if not blocks:
        return Extraction(EMPTY, detail="no extractable text (a scanned PDF would need OCR)")
    return Extraction(OK, tuple(blocks), "the PDF was damaged and repaired; text may be missing" if repaired else "", repaired)


# ---------------------------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------------------------


def _docx(data: bytes, settings: RagSettings) -> Extraction:
    # zipfile builds an object per central-directory entry before we could count them. Every such
    # entry carries this signature, so counting it first is a true upper bound.
    if data.count(_ZIP_CENTRAL_ENTRY) > MAX_DOCX_ENTRIES:
        raise _Stop(TOO_LARGE, f"more than {MAX_DOCX_ENTRIES:,} ZIP entries")
    parser = _DocxParser(settings)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for piece in _main_part(archive, settings):
                parser.feed(piece, final=False)
        parser.feed(b"", final=True)
    except (_Stop, MemoryError):
        raise
    except Exception as exc:  # BadZipFile, zlib.error, ExpatError, EOFError, ValueError, ...
        raise _Stop(MALFORMED, f"the DOCX could not be read ({type(exc).__name__})") from exc
    paragraphs = ["".join(parts) for parts in parser.paragraphs]
    if not any(text.strip() for text in paragraphs):
        return Extraction(EMPTY, detail="no text in the document body")
    starts: list[int] = []
    position = 0
    for text in paragraphs:
        starts.append(position)
        position += len(text) + 1
    return Extraction(OK, (Block("\n".join(paragraphs), "paragraph", 1, tuple(starts)),))


def _main_part(archive: zipfile.ZipFile, settings: RagSettings) -> Iterator[bytes]:
    """The decompressed main part, in pieces, never more than rag.max_docx_xml_bytes in total."""
    found = [info for info in archive.infolist() if info.filename == _DOCX_MAIN_PART]
    if len(found) != 1:  # none, or an ambiguous duplicate that readers would resolve differently
        raise _Stop(MALFORMED, f"expected exactly one {_DOCX_MAIN_PART}, found {len(found)}")
    (info,) = found
    if info.flag_bits & 0x1:
        raise _Stop(ENCRYPTED, "the DOCX is encrypted")
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise _Stop(MALFORMED, "unsupported ZIP compression")
    limit = settings.max_docx_xml_bytes
    too_large = _Stop(TOO_LARGE, f"{_DOCX_MAIN_PART} is larger than rag.max_docx_xml_bytes ({limit:,})")
    if info.file_size > limit:
        raise too_large
    total = 0
    with archive.open(info) as part:
        while piece := part.read(_STREAM_BYTES):
            total += len(piece)
            if total > limit:  # the declared size is only a claim
                raise too_large
            yield piece


_WORD = {
    "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "http://purl.oclc.org/ooxml/wordprocessingml/main",  # ISO "strict"
}
_COMPATIBILITY = "http://schemas.openxmlformats.org/markup-compatibility/2006"
# Tracked deletions and the old place of tracked moves are not part of the document's current text.
_SKIPPED = {"del", "moveFrom"}
_RUN_CHARACTERS = {"tab": "\t", "br": "\n", "cr": "\n", "noBreakHyphen": "-"}


class _DocxParser:
    """Streams document.xml and collects paragraph texts, in the order the paragraphs start.

    Citation numbering: paragraph N is the Nth collected <w:p>, counting from 1, in the order their
    start tags appear. Empty paragraphs and those in table cells and text boxes count; a text box's
    paragraphs come right after the paragraph it is anchored in. Paragraphs inside ignored content take
    NO number: mc:Fallback (a duplicate of mc:Choice for old readers), w:del and w:moveFrom. So N can
    differ from a raw count of <w:p> elements in the XML. It is not a number Word displays.
    """

    def __init__(self, settings: RagSettings):
        self.paragraphs: list[list[str]] = []
        self._settings = settings
        self._total = 0
        self._path: list[str] = []  # open elements: the local name for Word elements, "" for others
        self._open: list[int] = []  # open paragraphs (a text box nests one inside another)
        self._skip_depth: int | None = None  # inside an ignored element that opened at this depth
        self._parser = expat.ParserCreate(namespace_separator=" ")
        self._parser.buffer_text = True
        self._parser.StartDoctypeDeclHandler = self._doctype
        self._parser.StartElementHandler = self._start
        self._parser.EndElementHandler = self._end
        self._parser.CharacterDataHandler = self._characters

    def feed(self, data: bytes, *, final: bool) -> None:
        self._parser.Parse(data, final)

    def _doctype(self, *_: Any) -> None:
        raise _Stop(MALFORMED, "the XML contains a DTD, which a DOCX never needs")

    def _start(self, name: str, _attributes: dict[str, str]) -> None:
        namespace, _, local = name.rpartition(" ")
        word = local if namespace in _WORD else ""
        if not self._path and word != "document":
            raise _Stop(MALFORMED, f"{_DOCX_MAIN_PART} is not a Word document")
        if len(self._path) >= MAX_XML_DEPTH:
            raise _Stop(MALFORMED, "the XML is nested too deeply")
        in_run = bool(self._path) and self._path[-1] == "r"
        self._path.append(word)
        if self._skip_depth is not None:
            return
        # AlternateContent carries the same content twice: Choice, and Fallback for old readers.
        if word in _SKIPPED or (namespace == _COMPATIBILITY and local == "Fallback"):
            self._skip_depth = len(self._path)
        elif word == "p":
            if self.paragraphs:
                self._add_chars(1)  # the separator from the paragraph before it
            self._open.append(len(self.paragraphs))
            self.paragraphs.append([])
        elif in_run and word in _RUN_CHARACTERS:  # not w:pPr/w:tabs/w:tab, which defines a tab stop
            self._append(_RUN_CHARACTERS[word])

    def _end(self, _name: str) -> None:
        if self._skip_depth is not None:
            if self._skip_depth == len(self._path):
                self._skip_depth = None
        elif self._path[-1] == "p":
            self._open.pop()
        self._path.pop()

    def _characters(self, text: str) -> None:
        if self._skip_depth is None and self._path[-1] == "t":
            self._append(text)

    def _append(self, text: str) -> None:
        if self._open:
            self._add_chars(len(text))
            self.paragraphs[self._open[-1]].append(text)

    def _add_chars(self, count: int) -> None:
        self._total += count
        if self._total > self._settings.max_extracted_chars:
            raise _too_much_text(self._settings)
