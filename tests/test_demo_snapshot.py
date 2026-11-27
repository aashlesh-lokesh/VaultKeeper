"""scripts/demo_snapshot.py (D20): the record/compare helper used to verify the acceptance demo."""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("demo_snapshot", PROJECT_ROOT / "scripts" / "demo_snapshot.py")
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)

TRASH = ".vaultkeeper_trash"


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "sandbox"
    (root / "Docs").mkdir(parents=True)
    (root / "Docs" / "report.pdf").write_bytes(b"p" * 100)
    (root / "Photos").mkdir()
    (root / "Photos" / "IMG_1.jpg").write_bytes(b"j" * 10)
    return root


@pytest.fixture
def baseline(tree: Path, tmp_path: Path) -> Path:
    path = tmp_path / "baseline.json"
    assert ds.main(["record", str(tree), str(path)]) == 0
    return path


def compare(tree: Path, baseline: Path, capsys) -> tuple[int, str]:
    code = ds.main(["compare", str(tree), str(baseline)])
    return code, capsys.readouterr().out


def test_an_untouched_tree_is_identical(tree, baseline, capsys):
    code, out = compare(tree, baseline, capsys)
    assert code == 0 and "IDENTICAL" in out


def test_an_empty_trash_folder_created_by_the_tool_is_allowed(tree, baseline, capsys):
    (tree / TRASH).mkdir()  # what remains after an undo of a batch that trashed something
    code, out = compare(tree, baseline, capsys)
    assert code == 0 and "IDENTICAL" in out


@pytest.mark.parametrize("leftover", ["file", "empty-slot", "nested"])
def test_anything_left_in_the_trash_is_a_difference(tree, baseline, capsys, leftover):
    """An earlier draft reported IDENTICAL and exited 0 with files still in the trash."""
    slot = tree / TRASH / "20261127-000000-abcd" / "1"
    if leftover == "file":
        slot.mkdir(parents=True)
        (slot / "IMG_1.jpg").write_bytes(b"j" * 10)
    elif leftover == "empty-slot":
        slot.mkdir(parents=True)
    else:
        (slot / "deep").mkdir(parents=True)
    code, out = compare(tree, baseline, capsys)
    assert code == 1 and "DIFFERENT" in out and f"added: {TRASH}/20261127-000000-abcd" in out


def test_trash_must_match_a_baseline_that_had_one(tree, tmp_path, capsys):
    (tree / TRASH / "old").mkdir(parents=True)
    (tree / TRASH / "old" / "x.txt").write_text("kept", encoding="utf-8")
    base = tmp_path / "with-trash.json"
    assert ds.main(["record", str(tree), str(base)]) == 0
    assert compare(tree, base, capsys)[0] == 0
    (tree / TRASH / "old" / "x.txt").unlink()  # emptied: a difference against THIS baseline
    code, out = compare(tree, base, capsys)
    assert code == 1 and f"removed: {TRASH}/old/x.txt" in out


def test_a_trash_path_that_is_a_file_is_a_difference(tree, baseline, capsys):
    (tree / TRASH).write_text("not a folder", encoding="utf-8")
    assert compare(tree, baseline, capsys)[0] == 1


def test_user_file_changes_are_reported(tree, baseline, capsys):
    (tree / "Docs" / "report.pdf").write_bytes(b"q" * 100)  # same size, different content
    (tree / "Photos" / "IMG_1.jpg").rename(tree / "IMG_1.jpg")
    code, out = compare(tree, baseline, capsys)
    assert code == 1
    assert "changed: Docs/report.pdf" in out and "added: IMG_1.jpg" in out and "removed: Photos/IMG_1.jpg" in out


@pytest.mark.parametrize("command", ["record", "compare"])
def test_a_missing_root_is_a_usage_error(tmp_path, capsys, command):
    """An earlier draft snapshotted a missing folder as empty, so it 'matched' an empty baseline."""
    empty = tmp_path / "empty"
    empty.mkdir()
    base = tmp_path / "empty.json"
    assert ds.main(["record", str(empty), str(base)]) == 0
    capsys.readouterr()
    missing = tmp_path / "gone"
    assert ds.main([command, str(missing), str(base)]) == 2
    assert "is not an existing ordinary folder" in capsys.readouterr().err


def test_a_file_as_the_root_is_a_usage_error(tmp_path, capsys):
    target = tmp_path / "file.txt"
    target.write_text("x", encoding="utf-8")
    assert ds.main(["record", str(target), str(tmp_path / "b.json")]) == 2
    assert not (tmp_path / "b.json").exists()


@pytest.mark.parametrize("where", ["top", "nested", "dotdot"])
def test_a_baseline_inside_the_scanned_tree_is_rejected_before_writing(tree, capsys, where):
    """An earlier draft wrote the baseline into the fixture, changing the tree it recorded."""
    before = sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*"))
    target = {
        "top": tree / "baseline.json",
        "nested": tree / "Docs" / "baseline.json",
        "dotdot": tree / "Photos" / ".." / "Docs" / "b.json",
    }[where]
    assert ds.main(["record", str(tree), str(target)]) == 2
    assert "must be outside the folder being scanned" in capsys.readouterr().err
    assert sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*")) == before  # nothing written


def test_compare_without_a_baseline_is_a_usage_error(tree, tmp_path, capsys):
    assert ds.main(["compare", str(tree), str(tmp_path / "none.json")]) == 2
    assert "run 'record' first" in capsys.readouterr().err


def test_bad_usage(capsys):
    assert ds.main(["snapshot", "a"]) == 2
    assert "usage:" in capsys.readouterr().err



# --- hard links and junctions ------------------------------------------------------------------------


def make_junction(link: Path, target: Path) -> None:
    if os.name != "nt":
        pytest.skip("junctions are Windows-only")
    result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
    if result.returncode != 0:
        pytest.skip("could not create a junction on this machine")


def test_a_baseline_hard_linked_to_a_scanned_file_does_not_overwrite_it(tree, tmp_path, capsys):
    """An earlier draft wrote through the existing baseline file, so a hard link outside the tree
    overwrote the scanned file inside it."""
    inside = tree / "Docs" / "report.pdf"
    original = inside.read_bytes()
    link = tmp_path / "baseline.json"
    try:
        os.link(inside, link)
    except OSError:
        pytest.skip("hard links are not supported here")
    assert ds.main(["record", str(tree), str(link)]) == 0
    assert inside.read_bytes() == original  # the scanned file keeps its original bytes
    assert link.read_text(encoding="utf-8").lstrip().startswith("{")  # the baseline is a new, separate file
    assert os.stat(inside).st_nlink == 1  # the link was replaced, not written through
    capsys.readouterr()
    assert compare(tree, link, capsys)[0] == 0
    assert not list(tmp_path.glob(".demo_snapshot-*.tmp"))  # no temporary file left behind


def test_record_replaces_an_existing_baseline_atomically(tree, baseline, tmp_path, capsys):
    (tree / "new.txt").write_text("n", encoding="utf-8")
    assert ds.main(["record", str(tree), str(baseline)]) == 0
    assert "new.txt" in baseline.read_text(encoding="utf-8")
    assert not list(tmp_path.glob(".demo_snapshot-*.tmp"))


def test_a_baseline_that_is_a_folder_is_a_usage_error(tree, tmp_path, capsys):
    (tmp_path / "dir.json").mkdir()
    assert ds.main(["record", str(tree), str(tmp_path / "dir.json")]) == 2
    assert "is not a file" in capsys.readouterr().err


def test_a_trash_junction_to_an_empty_folder_is_not_an_empty_trash(tree, baseline, tmp_path, capsys):
    """An earlier draft followed the junction and accepted it as the tool's empty trash folder."""
    outside = tmp_path / "outside-empty"
    outside.mkdir()
    make_junction(tree / TRASH, outside)
    code, out = compare(tree, baseline, capsys)
    assert code == 1 and f"added: {TRASH}" in out


def test_a_junction_is_recorded_as_an_entry_and_never_scanned_through(tree, tmp_path, capsys):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("not part of the tree", encoding="utf-8")
    make_junction(tree / "Docs" / "jump", outside)
    base = tmp_path / "with-junction.json"
    assert ds.main(["record", str(tree), str(base)]) == 0
    recorded = __import__("json").loads(base.read_text(encoding="utf-8"))
    assert recorded["Docs/jump"]["type"] == "reparse"
    assert not any(k.startswith("Docs/jump/") for k in recorded)  # nothing read through it
    assert str(outside).lower() in (recorded["Docs/jump"]["target"] or "").lower()
    capsys.readouterr()
    (outside / "secret.txt").write_text("changed outside", encoding="utf-8")
    assert compare(tree, base, capsys)[0] == 0  # outside changes are not the tree's


def test_a_root_that_is_a_junction_is_a_usage_error(tree, tmp_path, capsys):
    root_link = tmp_path / "root-link"
    make_junction(root_link, tree)
    assert ds.main(["record", str(root_link), str(tmp_path / "b.json")]) == 2
    assert "not a link or junction" in capsys.readouterr().err
    assert not (tmp_path / "b.json").exists()


def test_kind_does_not_follow_a_junction(tree, tmp_path):
    target = tmp_path / "t"
    target.mkdir()
    make_junction(tree / "j", target)
    assert (tree / "j").is_dir()  # what pathlib (and the earlier draft) saw
    assert ds.kind(tree / "j") == "reparse" and ds.kind(tree / "Docs") == "dir" and ds.kind(tree / "Docs" / "report.pdf") == "file"
