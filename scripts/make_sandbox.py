"""Generate a reproducible, deliberately messy test folder for VaultKeeper.

Usage (from the project root):
    uv run python scripts/make_sandbox.py           # create ./sandbox (refuses if it exists)
    uv run python scripts/make_sandbox.py --reset   # delete ./sandbox and rebuild it from scratch

Determinism: every byte and every mtime comes from a fixed seed and a fixed time window, so
every run produces an identical tree. The Phase 5 eval relies on this to rebuild the same sandbox.

Safety (three independent layers):
  1. The CLI always targets <project>/sandbox; build_sandbox() refuses any folder not named "sandbox".
  2. Every single write is checked to land inside the target folder.
  3. --reset only deletes a folder that contains the marker file this script writes.

Only the standard library is used. TXT/MD/CSV/JSON/PY/LOG, PDF, DOCX, ZIP, TAR.GZ, PNG and GIF
files are real, valid files. JPG, MP3, MP4, XLSX, PPTX, BIN and the Office lock file are
placeholders: right extension and magic bytes, random payload.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import random
import shutil
import struct
import sys
import tarfile
import textwrap
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

SEED = 42
MARKER_NAME = ".vaultkeeper_sandbox"
REQUIRED_DIR_NAME = "sandbox"

# Fake mtimes come from a FIXED window (not "the last 3 years from now"), so rebuilds match.
TIME_START = int(datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp())
TIME_END = int(datetime(2026, 6, 30, tzinfo=timezone.utc).timestamp())

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGET = PROJECT_ROOT / REQUIRED_DIR_NAME

# Fixed timestamp stored inside zip/tar archives so their bytes are reproducible.
ARCHIVE_DATE = (2024, 1, 1, 0, 0, 0)
ARCHIVE_EPOCH = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp())


class SandboxError(Exception):
    """Raised when the generator refuses to act (unsafe target, existing folder, ...)."""


# --------------------------------------------------------------------------------------------
# Content generators (all deterministic given the rng state)
# --------------------------------------------------------------------------------------------

SENTENCES = [
    "The quarterly numbers look better than expected after the pricing change.",
    "Remember to back up the project folder before the semester ends.",
    "Gradient descent converges faster when the features are normalized.",
    "The client asked for the revised proposal by Friday afternoon.",
    "Lecture slides for week five cover decision trees and random forests.",
    "We should rename the old reports so they are easier to find later.",
    "The invoice was paid in full; no further action is required.",
    "Meeting moved to Thursday because half the team is travelling.",
    "Database normalization removes redundancy but can slow down reads.",
    "Photos from the trip still need to be sorted into albums.",
    "The scraper fails when the site returns a rate-limit response.",
    "Draft the summary first, then add charts once the data is final.",
    "Budget for the next quarter includes two new laptops.",
    "Exam schedule has been published on the department notice board.",
    "Keep receipts for anything above five hundred rupees.",
]

NAMES = ["Asha", "Ravi", "Meera", "Kiran", "Dev", "Priya", "Arjun", "Neha"]


def _prose(rng: random.Random, sentences: int) -> str:
    return " ".join(rng.choice(SENTENCES) for _ in range(sentences))


def _text(rng: random.Random, paragraphs: int, per_paragraph: int) -> bytes:
    body = "\n\n".join(_prose(rng, per_paragraph) for _ in range(paragraphs))
    return (body + "\n").encode("utf-8")


def _markdown(rng: random.Random, title: str, sections: int) -> bytes:
    parts = [f"# {title}", ""]
    for i in range(1, sections + 1):
        parts += [f"## Section {i}", "", _prose(rng, 3), "", f"- {rng.choice(SENTENCES)}", ""]
    return "\n".join(parts).encode("utf-8")


def _csv(rng: random.Random, rows: int) -> bytes:
    lines = ["id,name,amount,date"]
    for i in range(1, rows + 1):
        lines.append(
            f"{i},{rng.choice(NAMES)},{rng.randint(100, 9999)}.{rng.randint(0, 99):02d},"
            f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _log(rng: random.Random, lines: int) -> bytes:
    levels = ["INFO", "INFO", "INFO", "WARNING", "ERROR"]
    out = []
    for i in range(lines):
        out.append(
            f"2025-02-{1 + i % 28:02d} 10:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d} "
            f"{rng.choice(levels)} {rng.choice(SENTENCES)}"
        )
    return ("\n".join(out) + "\n").encode("utf-8")


def make_pdf(lines: list[str]) -> bytes:
    """A minimal but valid one-page PDF (Helvetica text), written by hand.

    PDF is a text-based format: numbered objects plus an 'xref' table of their byte offsets.
    """

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    wrapped: list[str] = []
    for line in lines:
        wrapped.extend(textwrap.wrap(line, 90) or [""])
    ops = ["BT", "/F1 11 Tf", "14 TL", "72 740 Td"]
    ops += [f"({esc(line)}) Tj T*" for line in wrapped[:48]]  # 48 lines fit on one page
    ops.append("ET")
    stream = "\n".join(ops).encode("ascii", "replace")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 %d\n" % (len(objects) + 1)
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset  # each xref entry is exactly 20 bytes
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref_at)
    return bytes(out)


def make_zip(members: list[tuple[str, bytes | str]]) -> bytes:
    """A zip archive with fixed timestamps, so the same input always gives the same bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members:
            info = zipfile.ZipInfo(name, date_time=ARCHIVE_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)
    return buf.getvalue()


_DOCX_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" '
    'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
    "</Types>"
)
_DOCX_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" '
    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
    'Target="word/document.xml"/>'
    "</Relationships>"
)


def make_docx(paragraphs: list[str]) -> bytes:
    """A minimal valid .docx: a zip holding three XML parts (opens in Word / LibreOffice)."""
    body = "".join(
        f'<w:p><w:r><w:t xml:space="preserve">{escape(p)}</w:t></w:r></w:p>' for p in paragraphs
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    return make_zip(
        [
            ("[Content_Types].xml", _DOCX_CONTENT_TYPES),
            ("_rels/.rels", _DOCX_RELS),
            ("word/document.xml", document),
        ]
    )


def make_png(rng: random.Random, width: int, height: int, noisy: bool) -> bytes:
    """A valid RGB PNG. noisy=True looks like a photo (incompressible, larger file)."""
    rows = []
    if noisy:
        for _ in range(height):
            rows.append(b"\x00" + rng.randbytes(width * 3))
    else:
        r, g, b = rng.randrange(256), rng.randrange(256), rng.randrange(256)
        for y in range(height):
            rows.append(b"\x00" + bytes(((r + y) % 256, g, b)) * width)
    raw = b"".join(rows)

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


# The classic 1x1 GIF89a (43 bytes).
GIF_1X1 = bytes.fromhex(
    "47494638396101000100800000ffffff00000021f90401000000002c00000000010001000002024401003b"
)


def make_targz(members: list[tuple[str, bytes]]) -> bytes:
    """A real .tar.gz with fixed mtimes/owners so the bytes are reproducible."""
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = ARCHIVE_EPOCH
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    return gzip.compress(tar_buf.getvalue(), mtime=0)


def placeholder(rng: random.Random, magic: bytes, size: int, trailer: bytes = b"") -> bytes:
    """Correct magic bytes + random payload. Not a real media file."""
    return magic + rng.randbytes(max(0, size - len(magic) - len(trailer))) + trailer


def fake_jpg(rng: random.Random, size: int) -> bytes:
    return placeholder(rng, b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00", size, b"\xff\xd9")


# --------------------------------------------------------------------------------------------
# The sandbox layout
# --------------------------------------------------------------------------------------------

LONG_NAME = (
    "Meeting notes from the quarterly planning session with the extended team "
    "and stakeholders - final version"
)

EMPTY_DIRS = [
    "Desktop/New folder (2)",
    "Misc/empty",
    "Projects/old/2019/backup/final",
]

SCRAPER_MAIN = '''"""Tiny scraper that collects article titles."""
import json

from utils import fetch, parse_titles

URLS = ["https://example.com/news", "https://example.com/blog"]


def main():
    titles = []
    for url in URLS:
        titles.extend(parse_titles(fetch(url)))
    with open("data/results.json", "w") as f:
        json.dump(titles, f, indent=2)


if __name__ == "__main__":
    main()
'''

SCRAPER_UTILS = '''import re
import urllib.request


def fetch(url):
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.read().decode("utf-8", "replace")


def parse_titles(html):
    return re.findall(r"<h2>(.*?)</h2>", html)
'''

ASSIGNMENT_SEM5 = '''"""Assignment 1: linear regression with plain Python."""


def fit(xs, ys, lr=0.01, epochs=1000):
    w, b = 0.0, 0.0
    n = len(xs)
    for _ in range(epochs):
        dw = sum((w * x + b - y) * x for x, y in zip(xs, ys)) / n
        db = sum((w * x + b - y) for x, y in zip(xs, ys)) / n
        w, b = w - lr * dw, b - lr * db
    return w, b


print(fit([1, 2, 3, 4], [2, 4, 6, 8]))
'''

ASSIGNMENT_SEM6 = '''"""Assignment 1: k-means clustering on 2-D points."""
import random


def kmeans(points, k, iters=20):
    centers = random.sample(points, k)
    for _ in range(iters):
        groups = [[] for _ in range(k)]
        for p in points:
            i = min(range(k), key=lambda c: (p[0] - centers[c][0]) ** 2 + (p[1] - centers[c][1]) ** 2)
            groups[i].append(p)
        centers = [
            (sum(x for x, _ in g) / len(g), sum(y for _, y in g) / len(g)) if g else centers[i]
            for i, g in enumerate(groups)
        ]
    return centers
'''

OLD_SCRIPT = '''# 2019: rename photos by date (never finished)
import os

for name in os.listdir("."):
    print(name)
'''


def _invoice_lines(rng: random.Random, number: str) -> list[str]:
    amount = rng.randint(1000, 50000)
    return [
        f"INVOICE {number}",
        "Acme Stationery Pvt Ltd",
        f"Date: 2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        f"Amount due: Rs. {amount}.00",
        "Thank you for your business.",
    ]


def _layout(rng: random.Random) -> list[tuple[str, bytes]]:
    """Return (relative posix path, content) for every file, in a fixed order."""
    files: list[tuple[str, bytes]] = []

    def add(rel: str, data: bytes) -> None:
        files.append((rel, data))

    # Loose files at the root: the classic messy desktop.
    add("todo list.txt", b"- buy groceries\n- finish ML assignment\n- call the bank\n- sort photos\n")
    add("Untitled.md", _markdown(rng, "Untitled", 1))
    add("Screenshot 2025-03-14 at 10.15.32.png", make_png(rng, 320, 200, noisy=False))
    add("TODO", _text(rng, 1, 3))  # no extension
    add(".hidden_note", _text(rng, 1, 2))  # dotfile

    # Downloads: duplicates, odd characters, every kind of file.
    invoice = make_pdf(_invoice_lines(rng, "INV-2024-0117"))
    add("Downloads/invoice_2024.pdf", invoice)
    add("Downloads/invoice_2024 (1).pdf", invoice)  # identical content
    add("Downloads/invoice_2024 - Copy.pdf", make_pdf(_invoice_lines(rng, "INV-2024-0118")))  # different
    add("Downloads/report.pdf", make_pdf(["Annual report (downloaded copy)", _prose(rng, 4)]))
    add(
        "Downloads/résumé.pdf",
        make_pdf(["Resume", "B.Tech Computer Science (AI/ML)", "Skills: Python, SQL, ML", _prose(rng, 2)]),
    )
    add("Downloads/report FINAL (v2).docx", make_docx([_prose(rng, 3) for _ in range(4)]))
    add("Downloads/~$port FINAL (v2).docx", rng.randbytes(162))  # Office lock-file placeholder
    add("Downloads/IMG_0042.JPG", fake_jpg(rng, rng.randint(60_000, 120_000)))
    add("Downloads/photo.PNG", make_png(rng, 200, 150, noisy=True))
    add("Downloads/budget & plan.xlsx", placeholder(rng, b"PK\x03\x04", 9_000))
    add("Downloads/song – remix.mp3", placeholder(rng, b"ID3\x04\x00\x00\x00\x00\x00\x00", 400_000))
    add("Downloads/[draft] proposal.md", _markdown(rng, "Project proposal (draft)", 3))
    add("Downloads/notes #1.txt", _text(rng, 2, 3))
    data_csv = _csv(rng, 40)
    add("Downloads/data.csv", data_csv)
    add("Downloads/data (copy).csv", data_csv)
    add(
        "Downloads/project-archive.zip",
        make_zip([("project/README.md", _markdown(rng, "Archived project", 1)), ("project/main.py", SCRAPER_MAIN)]),
    )
    add("Downloads/backup.tar.gz", make_targz([("backup/notes.txt", _text(rng, 1, 4))]))
    add("Downloads/empty.txt", b"")  # 0-byte file
    add("Downloads/UPPERCASE.TXT", _text(rng, 1, 2))
    add(f"Downloads/{LONG_NAME}.txt", _text(rng, 3, 4))

    # Desktop
    add("Desktop/New folder/untitled.txt", _text(rng, 1, 1))
    add("Desktop/shortcut ideas.md", _markdown(rng, "Shortcut ideas", 2))
    add("Desktop/📸 vacation.png", make_png(rng, 240, 160, noisy=True))
    add("Desktop/cat.gif", GIF_1X1)
    add("Desktop/Report.pdf", make_pdf(["Report (desktop copy)", _prose(rng, 3)]))  # case-clash with Downloads/report.pdf

    # Documents
    add("Documents/config.json", json.dumps({"theme": "dark", "autosave": True, "recent": ["a.txt"]}, indent=2).encode())
    add("Documents/Work/report.docx", make_docx([_prose(rng, 4) for _ in range(6)]))
    add("Documents/Work/meeting notes.md", _markdown(rng, "Meeting notes", 3))
    add("Documents/Work/Q3 summary.pdf", make_pdf(["Q3 summary"] + [_prose(rng, 2) for _ in range(6)]))
    add("Documents/Work/clients.csv", _csv(rng, 120))
    add("Documents/Personal/journal 2024.txt", _text(rng, 8, 5))
    add("Documents/Personal/naïve recipes.md", _markdown(rng, "Naïve recipes", 2))
    add("Documents/Personal/日本語メモ.txt", "買い物リスト: 牛乳、卵、パン\nMeeting at 3pm\n".encode("utf-8"))
    add("Documents/Personal/receipt scan.jpg", fake_jpg(rng, rng.randint(40_000, 90_000)))

    # School: same file names in different folders.
    add("School/Sem 5/ML/notes.txt", _text(rng, 4, 4))
    add("School/Sem 5/ML/assignment1.py", ASSIGNMENT_SEM5.encode())
    add("School/Sem 5/ML/lecture 01.pdf", make_pdf(["Lecture 01: Introduction to ML"] + [_prose(rng, 2) for _ in range(10)]))
    add("School/Sem 6/ML/notes.txt", _text(rng, 3, 4))
    add("School/Sem 6/ML/assignment1.py", ASSIGNMENT_SEM6.encode())
    add("School/Sem 6/ML/project report.docx", make_docx([_prose(rng, 4) for _ in range(8)]))
    add("School/Sem 6/DBMS/er diagram.png", make_png(rng, 400, 300, noisy=False))
    add("School/Sem 6/DBMS/notes.md", _markdown(rng, "DBMS notes", 4))

    # Projects
    add("Projects/scraper/main.py", SCRAPER_MAIN.encode())
    add("Projects/scraper/utils.py", SCRAPER_UTILS.encode())
    add("Projects/scraper/README.md", _markdown(rng, "Scraper", 2))
    add("Projects/scraper/requirements.txt", b"requests\nbeautifulsoup4\n")
    add("Projects/scraper/output.log", _log(rng, 60))
    add("Projects/scraper/data/results.json", json.dumps(["Title A", "Title B", "Title C"], indent=2).encode())
    add("Projects/old/report.docx", make_docx([_prose(rng, 3) for _ in range(3)]))
    add("Projects/old/2019/old_script.py", OLD_SCRIPT.encode())

    # Phone Backup: a pile of photos plus one large video.
    add("Phone Backup/img_0042.jpg", fake_jpg(rng, rng.randint(60_000, 120_000)))  # case-variant of Downloads/IMG_0042.JPG
    for n in range(43, 59):
        add(f"Phone Backup/IMG_{n:04d}.jpg", fake_jpg(rng, rng.randint(20_000, 120_000)))
    add("Phone Backup/VID_0001.mp4", placeholder(rng, b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom", 2_000_000))

    # Misc
    add("Misc/notes.txt", _text(rng, 1, 3))  # a third notes.txt
    add("Misc/random.bin", rng.randbytes(4_096))
    add("Misc/slides.pptx", placeholder(rng, b"PK\x03\x04", 15_000))

    return files


# --------------------------------------------------------------------------------------------
# Safety checks and building
# --------------------------------------------------------------------------------------------


def _is_link_like(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)  # Python 3.12+
    return bool(is_junction and is_junction())


def _check_target(target: Path) -> None:
    if target.name != REQUIRED_DIR_NAME:
        raise SandboxError(f"refusing to write to {target}: the target folder must be named '{REQUIRED_DIR_NAME}'")
    if _is_link_like(target):
        raise SandboxError(f"refusing to write to {target}: it is a symlink or junction")


def _ensure_inside(target: Path, path: Path) -> None:
    """Every write goes through this: the final path must be inside the target folder."""
    root = os.path.normcase(os.path.abspath(target))
    candidate = os.path.normcase(os.path.abspath(path))
    if os.path.commonpath([root, candidate]) != root or candidate == root:
        raise SandboxError(f"refusing to write outside the sandbox: {path}")


def _write_file(target: Path, rel: str, data: bytes) -> Path:
    path = target / rel
    _ensure_inside(target, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _make_dir(target: Path, rel: str) -> Path:
    path = target / rel
    _ensure_inside(target, path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _apply_mtimes(target: Path, rng: random.Random) -> None:
    """Files get a seeded mtime in the fixed window; each folder gets its newest child's mtime."""
    files: list[Path] = []
    dirs: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(target):
        dirs.extend(Path(dirpath) / d for d in dirnames)
        files.extend(Path(dirpath) / f for f in filenames)

    def key(p: Path) -> str:
        return p.relative_to(target).as_posix()

    mtimes: dict[Path, int] = {}
    for f in sorted(files, key=key):  # sorted: independent of filesystem listing order
        t = rng.randint(TIME_START, TIME_END)
        os.utime(f, ns=(t * 10**9, t * 10**9))
        mtimes[f] = t

    # Deepest folders first, so a parent sees its children's final mtimes.
    for d in sorted(dirs, key=lambda p: (-len(p.relative_to(target).parts), key(p))) + [target]:
        children = [mtimes[c] for c in d.iterdir() if c in mtimes]
        t = max(children) if children else rng.randint(TIME_START, TIME_END)
        os.utime(d, ns=(t * 10**9, t * 10**9))
        mtimes[d] = t


def build_sandbox(target: Path, *, reset: bool = False) -> Path:
    """Create the messy sandbox at `target` (which must be a folder named 'sandbox')."""
    target = Path(os.path.abspath(target))
    _check_target(target)

    if target.exists():
        if not reset:
            raise SandboxError(f"{target} already exists; use --reset to rebuild it")
        if not (target / MARKER_NAME).is_file():
            raise SandboxError(
                f"refusing to delete {target}: it has no {MARKER_NAME} marker, so it was not created by this script"
            )
        shutil.rmtree(target)

    target.mkdir()  # no parents=True: never create unexpected folders above the sandbox
    rng = random.Random(SEED)
    _write_file(target, MARKER_NAME, b"Created by scripts/make_sandbox.py. Safe to delete with --reset.\n")
    for rel, data in _layout(rng):
        _write_file(target, rel, data)
    for rel in EMPTY_DIRS:
        _make_dir(target, rel)
    _apply_mtimes(target, rng)
    return target


# --------------------------------------------------------------------------------------------
# Tree printing and CLI
# --------------------------------------------------------------------------------------------


def _human(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB"):
        if value < 1024 or unit == "MB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def format_tree(target: Path) -> str:
    lines = [f"{target.name}/"]
    counts = {"files": 0, "dirs": 0, "empty": 0, "bytes": 0}

    def walk(folder: Path, prefix: str) -> None:
        entries = sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        for i, entry in enumerate(entries):
            last = i == len(entries) - 1
            branch = "└── " if last else "├── "
            if entry.is_dir():
                counts["dirs"] += 1
                empty = not any(entry.iterdir())
                counts["empty"] += empty
                lines.append(f"{prefix}{branch}{entry.name}/" + ("  (empty)" if empty else ""))
                walk(entry, prefix + ("    " if last else "│   "))
            else:
                st = entry.stat()
                counts["files"] += 1
                counts["bytes"] += st.st_size
                date = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d")
                lines.append(f"{prefix}{branch}{entry.name}  [{_human(st.st_size)}, {date}]")

    walk(target, "")
    lines.append(
        f"\n{counts['files']} files, {counts['dirs']} folders ({counts['empty']} empty), "
        f"{_human(counts['bytes'])} total"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    # Unicode names (emoji, Japanese) must not crash printing to a cp1252 pipe on Windows.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Create the VaultKeeper test sandbox at ./sandbox.")
    parser.add_argument("--reset", action="store_true", help="delete the existing sandbox and rebuild it")
    args = parser.parse_args(argv)
    try:
        build_sandbox(DEFAULT_TARGET, reset=args.reset)
    except SandboxError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(format_tree(DEFAULT_TARGET))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
