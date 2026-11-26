"""Tests for scripts/make_sandbox.py. Everything runs under tmp_path, never the real sandbox."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import struct
import zipfile
import zlib
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_sandbox", PROJECT_ROOT / "scripts" / "make_sandbox.py")
ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms)


def manifest(root: Path) -> list[tuple]:
    """Everything that must be identical between two builds: paths, sizes, mtimes, content hashes."""
    rows = []
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            st = p.stat()
            digest = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
            rows.append((p.relative_to(root).as_posix(), p.is_dir(), st.st_size if p.is_file() else 0, st.st_mtime_ns, digest))
    return sorted(rows)


def all_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file()]


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    return ms.build_sandbox(tmp_path / "sandbox")


# --- structure and variety ----------------------------------------------------------------


def test_creates_expected_structure(sandbox: Path):
    expected = [
        ms.MARKER_NAME,
        "Downloads/invoice_2024 (1).pdf",
        "Downloads/résumé.pdf",
        "Downloads/song – remix.mp3",
        "Documents/Personal/日本語メモ.txt",
        "Desktop/📸 vacation.png",
        "School/Sem 5/ML/notes.txt",
        "School/Sem 6/ML/notes.txt",
        "Projects/scraper/data/results.json",
        "TODO",
    ]
    for rel in expected:
        assert (sandbox / rel).is_file(), rel


def test_empty_folders_exist_and_are_empty(sandbox: Path):
    for rel in ms.EMPTY_DIRS:
        folder = sandbox / rel
        assert folder.is_dir(), rel
        assert not any(folder.iterdir()), rel


def test_covers_required_file_types(sandbox: Path):
    suffixes = {p.suffix.lower() for p in all_files(sandbox)}
    assert {".pdf", ".md", ".txt", ".docx", ".png", ".jpg", ".gif", ".py", ".zip"} <= suffixes


def test_duplicate_names_in_different_folders(sandbox: Path):
    folders_by_name = defaultdict(set)
    for p in all_files(sandbox):
        folders_by_name[p.name.casefold()].add(p.parent)
    duplicated = {name for name, folders in folders_by_name.items() if len(folders) > 1}
    assert {"notes.txt", "report.docx", "assignment1.py", "img_0042.jpg"} <= duplicated


def test_case_only_clash_across_folders(sandbox: Path):
    # Merging these into one folder must trigger a case-insensitive conflict later.
    assert (sandbox / "Downloads/report.pdf").is_file()
    assert "Report.pdf" in os.listdir(sandbox / "Desktop")


def test_names_with_spaces_special_chars_and_unicode(sandbox: Path):
    names = [p.name for p in sandbox.rglob("*")]
    assert any(" " in n for n in names)
    assert any(not n.isascii() for n in names)
    assert any(c in n for n in names for c in "&#[]()")
    assert any(len(n) > 100 for n in names)


def test_sizes_vary(sandbox: Path):
    sizes = [p.stat().st_size for p in all_files(sandbox)]
    assert 0 in sizes
    assert max(sizes) >= 1_000_000
    assert len(set(sizes)) > len(sizes) // 2


def test_mtimes_are_in_fixed_window_and_spread_over_years(sandbox: Path):
    files = all_files(sandbox)
    mtimes = [p.stat().st_mtime for p in files]
    assert all(ms.TIME_START <= t <= ms.TIME_END for t in mtimes)
    years = {datetime.fromtimestamp(t).year for t in mtimes}
    assert len(years) >= 3


# --- determinism -----------------------------------------------------------------------------


def test_two_builds_are_identical(tmp_path: Path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = ms.build_sandbox(tmp_path / "a" / "sandbox")
    b = ms.build_sandbox(tmp_path / "b" / "sandbox")
    assert manifest(a) == manifest(b)


# --- real file formats are valid --------------------------------------------------------------


def test_pdf_is_structurally_valid(sandbox: Path):
    data = (sandbox / "Documents/Work/Q3 summary.pdf").read_bytes()
    assert data.startswith(b"%PDF-1.4")
    assert data.rstrip().endswith(b"%%EOF")
    xref_offset = int(data.rsplit(b"startxref", 1)[1].split()[0])
    assert data[xref_offset : xref_offset + 4] == b"xref"
    # every object offset in the xref table must point at "<n> 0 obj"
    table = data[xref_offset:].split(b"\n")
    for number, entry in enumerate(table[3:8], start=1):
        offset = int(entry[:10])
        assert data[offset:].startswith(b"%d 0 obj" % number)


def test_docx_is_valid_zip_with_text(sandbox: Path):
    with zipfile.ZipFile(sandbox / "Documents/Work/report.docx") as zf:
        assert zf.testzip() is None
        assert {"[Content_Types].xml", "_rels/.rels", "word/document.xml"} <= set(zf.namelist())
        assert b"<w:t" in zf.read("word/document.xml")


def test_zip_and_targz_are_valid(sandbox: Path):
    with zipfile.ZipFile(sandbox / "Downloads/project-archive.zip") as zf:
        assert zf.testzip() is None
    import tarfile

    with tarfile.open(sandbox / "Downloads/backup.tar.gz") as tar:
        assert tar.getnames() == ["backup/notes.txt"]


def test_png_decodes(sandbox: Path):
    data = (sandbox / "Desktop/📸 vacation.png").read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", data[16:24])
    idat_len = struct.unpack(">I", data[33:37])[0]
    raw = zlib.decompress(data[41 : 41 + idat_len])
    assert len(raw) == height * (1 + 3 * width)


def test_gif_is_well_formed(sandbox: Path):
    data = (sandbox / "Desktop/cat.gif").read_bytes()
    assert len(data) == 43
    assert data.startswith(b"GIF89a") and data.endswith(b";")
    assert struct.unpack("<HH", data[6:10]) == (1, 1)  # 1x1 logical screen
    assert data[10] == 0x80  # global color table with 2 entries (6 bytes)
    assert data[19:21] == b"\x21\xf9"  # graphic control extension right after the color table
    assert data[27] == 0x2C  # image descriptor


# --- safety ------------------------------------------------------------------------------------


def test_refuses_existing_sandbox_without_reset(sandbox: Path):
    before = manifest(sandbox)
    with pytest.raises(ms.SandboxError, match="already exists"):
        ms.build_sandbox(sandbox)
    assert manifest(sandbox) == before


def test_reset_recreates_from_scratch(tmp_path: Path):
    (tmp_path / "ref").mkdir()
    reference = manifest(ms.build_sandbox(tmp_path / "ref" / "sandbox"))
    target = ms.build_sandbox(tmp_path / "sandbox")
    (target / "stray.txt").write_text("not part of the sandbox")
    (target / "TODO").unlink()

    ms.build_sandbox(target, reset=True)

    assert not (target / "stray.txt").exists()
    assert manifest(target) == reference


def test_reset_refuses_folder_without_marker(tmp_path: Path):
    target = tmp_path / "sandbox"
    target.mkdir()
    (target / "precious.txt").write_text("do not delete")
    with pytest.raises(ms.SandboxError, match="marker"):
        ms.build_sandbox(target, reset=True)
    assert (target / "precious.txt").read_text() == "do not delete"


def test_refuses_target_not_named_sandbox(tmp_path: Path):
    target = tmp_path / "Documents"
    with pytest.raises(ms.SandboxError, match="must be named"):
        ms.build_sandbox(target)
    assert not target.exists()


@pytest.mark.parametrize("rel", ["../escape.txt", "a/../../escape.txt"])
def test_individual_writes_cannot_escape_target(tmp_path: Path, rel: str):
    target = tmp_path / "sandbox"
    target.mkdir()
    with pytest.raises(ms.SandboxError, match="outside"):
        ms._write_file(target, rel, b"x")
    assert not (tmp_path / "escape.txt").exists()


def test_absolute_write_path_is_refused(tmp_path: Path):
    target = tmp_path / "sandbox"
    target.mkdir()
    outside = tmp_path / "outside.txt"
    with pytest.raises(ms.SandboxError, match="outside"):
        ms._write_file(target, str(outside), b"x")
    assert not outside.exists()


def test_cli_target_matches_config_allowed_root():
    config_path = PROJECT_ROOT / "config" / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    configured = (config_path.parent / config["allowed_roots"][0]).resolve()
    assert ms.DEFAULT_TARGET.resolve() == configured
