"""Tests for vaultkeeper.fileops.readonly. Everything lives under tmp_path; limits are tiny on purpose."""

from __future__ import annotations

import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from vaultkeeper.common.config import Config, Limits
from vaultkeeper.common.errors import VaultError
from vaultkeeper.common.paths import MARKER_NAME, PathGuard
from vaultkeeper.fileops import readonly as ro
from vaultkeeper.fileops.readonly import ReadOnlyOps

ISO_LOCAL = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$")


# --- helpers -----------------------------------------------------------------------------------


def stamp(path: Path, when: str) -> None:
    """Set mtime from a LOCAL ISO date-time, exactly (whole seconds)."""
    ts = datetime.fromisoformat(when).astimezone().timestamp()
    os.utime(path, (ts, ts))


def write(path: Path, data: bytes | str, when: str = "2024-01-01T00:00:00") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    stamp(path, when)
    return path


def make_dir_link(link: Path, target: Path) -> None:
    """A directory link: a junction on Windows (no privilege needed), a symlink elsewhere."""
    if os.name == "nt":
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        if result.returncode != 0:
            pytest.skip("could not create a junction")
    else:
        os.symlink(target, link, target_is_directory=True)


def make_ops(root: Path, tmp_path: Path, **limits) -> ReadOnlyOps:
    config = Config(
        config_path=tmp_path / "config.yaml",
        allowed_roots=(root.resolve(),),
        db_path=tmp_path / "data" / "vk.db",
        limits=Limits(**limits),
    )
    return ReadOnlyOps(config, PathGuard.from_config(config))


def code(fn, *args, **kwargs) -> str:
    with pytest.raises(VaultError) as info:
        fn(*args, **kwargs)
    return info.value.code


def names(result: dict) -> list[str]:
    key = "entries" if "entries" in result else "matches"
    return [e["rel"] for e in result[key]]


def fail_for(monkeypatch, func_name: str, name: str, exc: OSError) -> None:
    """Make os.<func_name> raise `exc` for paths whose last component is `name`."""
    original = getattr(os, func_name)

    def fake(path, *args, **kwargs):
        if os.path.basename(os.fspath(path)) == name:
            raise exc
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, func_name, fake)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "sandbox"
    write(root / "Docs" / "report.pdf", b"p" * 100, "2024-01-10T09:00:00")
    write(root / "Docs" / "notes.txt", b"n" * 10, "2024-02-01T00:00:00")
    write(root / "Docs" / "Sub" / "deep.TXT", b"d" * 50, "2024-03-01T12:00:00")
    write(root / "Photos" / "IMG_1.jpg", b"j" * 1000, "2023-06-01T08:00:00")
    write(root / "Photos" / "archive.tar.gz", b"g" * 300, "2024-05-05T05:05:05")
    (root / "empty").mkdir()
    write(root / "README", b"hello", "2022-12-31T23:59:59")
    write(root / MARKER_NAME, b"marker", "2023-01-01T00:00:00")
    write(root / ".vaultkeeper_trash" / "1" / "secret-report.pdf", b"s" * 100, "2024-01-10T09:00:00")
    write(tmp_path / "outside" / "report.pdf", b"o" * 100, "2024-01-10T09:00:00")
    for d in ("Docs/Sub", "Docs", "Photos"):
        stamp(root / d, "2024-06-01T00:00:00")
    return root


@pytest.fixture
def ops(tree: Path, tmp_path: Path) -> ReadOnlyOps:
    return make_ops(tree, tmp_path)


# --- list_directory --------------------------------------------------------------------------------


def test_list_root_folders_first_then_names_and_trash_hidden(ops: ReadOnlyOps):
    result = ops.list_directory()
    assert names(result) == ["Docs", "empty", "Photos", MARKER_NAME, "README"]
    assert result["rel"] == "." and result["truncated"] is False and result["returned"] == 5
    assert result["skipped"]["protected"] == 1  # the trash folder


def test_list_entry_shape(ops: ReadOnlyOps, tree: Path):
    entries = {e["name"]: e for e in ops.list_directory("Docs")["entries"]}
    pdf = entries["report.pdf"]
    assert set(pdf) == {"name", "path", "rel", "type", "size", "modified"}
    assert pdf["type"] == "file" and pdf["size"] == 100 and pdf["rel"] == "Docs/report.pdf"
    assert pdf["path"] == (tree.resolve() / "Docs" / "report.pdf").as_posix()
    assert ISO_LOCAL.match(pdf["modified"])
    assert entries["Sub"]["type"] == "dir" and entries["Sub"]["size"] is None


def test_list_truncates_at_limit(tree: Path, tmp_path: Path):
    result = make_ops(tree, tmp_path, max_list_entries=2).list_directory()
    assert result["returned"] == 2 and result["truncated"] is True and result["limit"] == 2


def test_list_exactly_at_limit_is_not_truncated(tree: Path, tmp_path: Path):
    result = make_ops(tree, tmp_path, max_list_entries=3).list_directory("Docs")  # notes, report, Sub
    assert result["returned"] == 3 and result["truncated"] is False


def test_hidden_trash_does_not_count_toward_limit(tree: Path, tmp_path: Path):
    result = make_ops(tree, tmp_path, max_list_entries=5).list_directory()  # 5 visible + trash
    assert result["returned"] == 5 and result["truncated"] is False


def test_list_empty_folder(ops: ReadOnlyOps):
    result = ops.list_directory("empty")
    assert result["entries"] == [] and result["truncated"] is False


@pytest.mark.parametrize(
    "path, expected",
    [("README", "NOT_A_DIRECTORY"), ("../outside", "PATH_OUTSIDE_ROOTS"), (".vaultkeeper_trash", "PROTECTED_PATH"), ("nope", "NOT_FOUND")],
)
def test_list_rejects(ops: ReadOnlyOps, path: str, expected: str):
    assert code(ops.list_directory, path) == expected


def test_list_reports_links_without_following_them(ops: ReadOnlyOps, tree: Path, tmp_path: Path):
    make_dir_link(tree / "elsewhere", tmp_path / "outside")
    link = {e["name"]: e for e in ops.list_directory()["entries"]}["elsewhere"]
    assert link["type"] == "link" and link["size"] is None


def test_list_skips_vanished_and_inaccessible_children(ops: ReadOnlyOps, monkeypatch):
    original = os.lstat

    def fake(path, *args, **kwargs):
        name = os.path.basename(os.fspath(path))
        if name == "README":
            raise FileNotFoundError(2, "gone")
        if name == "Photos":
            raise PermissionError(13, "denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", fake)
    result = ops.list_directory()
    assert "README" not in names(result) and "Photos" not in names(result)
    assert result["skipped"]["vanished"] == 1 and result["skipped"]["inaccessible"] == 1


def test_list_unreadable_requested_folder_is_an_error(ops: ReadOnlyOps, monkeypatch):
    fail_for(monkeypatch, "scandir", "Docs", PermissionError(13, "denied"))
    assert code(ops.list_directory, "Docs") == "PATH_INACCESSIBLE"


# --- get_file_info ----------------------------------------------------------------------------------


def test_info_matches_list_entry(ops: ReadOnlyOps):
    listed = {e["name"]: e for e in ops.list_directory("Docs")["entries"]}["report.pdf"]
    assert ops.get_file_info("Docs/report.pdf") == listed


def test_info_folder(ops: ReadOnlyOps):
    info = ops.get_file_info("Docs")
    assert info["type"] == "dir" and info["size"] is None and info["rel"] == "Docs"


def test_info_follows_link_to_in_root_target(ops: ReadOnlyOps, tree: Path):
    make_dir_link(tree / "docs-alias", tree / "Docs")
    assert ops.get_file_info("docs-alias/report.pdf")["rel"] == "Docs/report.pdf"


def test_info_link_to_outside_is_rejected(ops: ReadOnlyOps, tree: Path, tmp_path: Path):
    make_dir_link(tree / "elsewhere", tmp_path / "outside")
    assert code(ops.get_file_info, "elsewhere/report.pdf") == "PATH_OUTSIDE_ROOTS"


@pytest.mark.parametrize("path, expected", [("nope.txt", "NOT_FOUND"), (5, "INVALID_ARGUMENT"), ("", "PATH_INVALID")])
def test_info_errors(ops: ReadOnlyOps, path, expected: str):
    assert code(ops.get_file_info, path) == expected


def test_timestamps_are_local_iso_with_offset(ops: ReadOnlyOps):
    modified = ops.get_file_info("Docs/report.pdf")["modified"]
    assert ISO_LOCAL.match(modified)
    assert datetime.fromisoformat(modified) == datetime.fromisoformat("2024-01-10T09:00:00").astimezone()


# --- search_files: matching and filters ---------------------------------------------------------------


def test_query_is_case_insensitive_substring_of_names(ops: ReadOnlyOps):
    assert names(ops.search_files("REPORT")) == ["Docs/report.pdf"]  # not the trashed copy


def test_empty_query_matches_everything_visible(ops: ReadOnlyOps):
    found = set(names(ops.search_files()))
    assert {"Docs", "Docs/Sub", "Docs/Sub/deep.TXT", "empty", MARKER_NAME, "README", "Photos/IMG_1.jpg"} <= found
    assert not any(".vaultkeeper_trash" in r for r in found)


@pytest.mark.parametrize(
    "exts, expected",
    [
        (["pdf"], ["Docs/report.pdf"]),
        ([".PDF"], ["Docs/report.pdf"]),
        (["txt"], ["Docs/notes.txt", "Docs/Sub/deep.TXT"]),
        ([".tar.gz"], ["Photos/archive.tar.gz"]),
        (["gz"], ["Photos/archive.tar.gz"]),
        (["jpg", "pdf"], ["Docs/report.pdf", "Photos/IMG_1.jpg"]),
    ],
)
def test_extensions(ops: ReadOnlyOps, exts, expected):
    assert sorted(names(ops.search_files(extensions=exts))) == sorted(expected)


def test_extension_and_size_filters_exclude_folders(ops: ReadOnlyOps):
    assert "Docs" not in names(ops.search_files("doc", min_size=0))
    assert "Docs" in names(ops.search_files("doc"))


def test_size_bounds_are_inclusive(ops: ReadOnlyOps):
    assert names(ops.search_files(min_size=100, max_size=100)) == ["Docs/report.pdf"]
    assert "Docs/report.pdf" not in names(ops.search_files(min_size=101))
    assert "Docs/report.pdf" not in names(ops.search_files(max_size=99))
    assert "Docs/Sub/deep.TXT" in names(ops.search_files(max_size=50))


def test_date_window_is_half_open(ops: ReadOnlyOps):
    exact = "2024-01-10T09:00:00"  # report.pdf's mtime
    assert "Docs/report.pdf" in names(ops.search_files(extensions=["pdf"], modified_after=exact))  # inclusive
    assert "Docs/report.pdf" not in names(ops.search_files(extensions=["pdf"], modified_before=exact))  # exclusive
    assert "Docs/report.pdf" in names(ops.search_files(extensions=["pdf"], modified_before="2024-01-10T09:00:01"))


def test_date_only_means_local_midnight(ops: ReadOnlyOps):
    # notes.txt is stamped exactly at local midnight on 2024-02-01.
    assert "Docs/notes.txt" in names(ops.search_files(extensions=["txt"], modified_after="2024-02-01"))
    assert "Docs/notes.txt" not in names(ops.search_files(extensions=["txt"], modified_before="2024-02-01"))


def test_utc_suffix_is_honored(ops: ReadOnlyOps):
    local = datetime.fromisoformat("2024-01-10T09:00:00").astimezone()
    utc = local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert "Docs/report.pdf" in names(ops.search_files(extensions=["pdf"], modified_after=utc))
    assert "Docs/report.pdf" not in names(ops.search_files(extensions=["pdf"], modified_before=utc))


def test_all_filters_combine(ops: ReadOnlyOps):
    result = ops.search_files(
        "e",  # notes, deep
        extensions=["txt"],
        modified_after="2024-02-01",
        modified_before="2024-03-01T12:00:01",
        min_size=10,
        max_size=50,
    )
    assert sorted(names(result)) == ["Docs/Sub/deep.TXT", "Docs/notes.txt"]


def test_no_matches_is_complete(ops: ReadOnlyOps):
    result = ops.search_files("no-such-name")
    assert result["matches"] == [] and result["complete"] is True and result["stopped_by"] is None


def test_scoped_search(ops: ReadOnlyOps):
    result = ops.search_files(extensions=["txt", "jpg"], path="Docs")
    assert sorted(names(result)) == ["Docs/Sub/deep.TXT", "Docs/notes.txt"]
    assert result["rel"] == "Docs"


@pytest.mark.parametrize(
    "path, expected",
    [("README", "NOT_A_DIRECTORY"), ("../outside", "PATH_OUTSIDE_ROOTS"), (".vaultkeeper_trash", "PROTECTED_PATH")],
)
def test_bad_search_scope(ops: ReadOnlyOps, path: str, expected: str):
    assert code(ops.search_files, "x", path=path) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": 5},
        {"extensions": "pdf"},
        {"extensions": []},
        {"extensions": ["."]},
        {"extensions": ["*.pdf"]},
        {"modified_after": "yesterday"},
        {"modified_before": ""},
        {"modified_after": "2024-02-01", "modified_before": "2024-01-01"},
        {"modified_after": "2024-01-01", "modified_before": "2024-01-01"},
        {"min_size": -1},
        {"max_size": True},
        {"min_size": "10"},
        {"min_size": 10, "max_size": 5},
    ],
)
def test_invalid_search_arguments(ops: ReadOnlyOps, kwargs):
    assert code(ops.search_files, **kwargs) == "INVALID_ARGUMENT"


# --- search_files: traversal and limits -------------------------------------------------------------


def test_result_cap_reports_truncation(tree: Path, tmp_path: Path):
    result = make_ops(tree, tmp_path, max_search_results=2).search_files()
    assert result["returned"] == 2 and result["complete"] is False and result["stopped_by"] == "max_search_results"


def test_exactly_cap_matches_is_complete(tree: Path, tmp_path: Path):
    result = make_ops(tree, tmp_path, max_search_results=2).search_files(extensions=["txt"])
    assert result["returned"] == 2 and result["complete"] is True and result["stopped_by"] is None


def test_scan_budget_stops_walk_even_with_zero_matches(tmp_path: Path, monkeypatch):
    root = tmp_path / "sandbox"
    for i in range(20):
        write(root / f"dir{i:02d}" / "a.txt", "a")
        write(root / f"dir{i:02d}" / "b.txt", "b")
    ops = make_ops(root, tmp_path, max_search_scanned=7)

    opened: list[str] = []
    original = os.scandir

    def spy(path, *args, **kwargs):
        opened.append(os.path.basename(os.fspath(path)))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", spy)
    result = ops.search_files("no-such-name")
    assert result["matches"] == []
    assert result["scanned"] == 7
    assert result["complete"] is False and result["stopped_by"] == "max_search_scanned"
    assert len(opened) == 1  # 20 top-level folders exceed the budget: no subfolder is ever opened


def test_scan_budget_counts_non_matching_entries_across_folders(tmp_path: Path):
    root = tmp_path / "sandbox"
    write(root / "a" / "1.txt", "x")
    write(root / "a" / "2.txt", "x")
    write(root / "b" / "3.txt", "x")
    # entries: a, b (root) + 1.txt, 2.txt (a) + 3.txt (b) = 5
    result = make_ops(root, tmp_path, max_search_scanned=3).search_files("zzz")
    assert result["scanned"] == 3 and result["stopped_by"] == "max_search_scanned"


def test_scan_budget_exactly_equal_to_entries_is_complete(tmp_path: Path):
    root = tmp_path / "sandbox"
    write(root / "a" / "1.txt", "x")
    write(root / "a" / "2.txt", "x")
    write(root / "b" / "3.txt", "x")
    result = make_ops(root, tmp_path, max_search_scanned=5).search_files("zzz")
    assert result["scanned"] == 5 and result["complete"] is True


def test_trash_is_neither_matched_nor_descended(ops: ReadOnlyOps):
    result = ops.search_files("secret")
    assert result["matches"] == [] and result["skipped"]["protected"] == 1


def test_links_are_not_descended(ops: ReadOnlyOps, tree: Path, tmp_path: Path):
    make_dir_link(tree / "Docs" / "elsewhere", tmp_path / "outside")  # outside has report.pdf
    result = ops.search_files("report")
    assert names(result) == ["Docs/report.pdf"]
    assert result["skipped"]["links"] == 1


def test_link_cycle_terminates_without_duplicates(ops: ReadOnlyOps, tree: Path):
    make_dir_link(tree / "Docs" / "Sub" / "loop", tree)  # points back at the root
    result = ops.search_files()
    rels = names(result)
    assert len(rels) == len(set(rels)) and result["complete"] is True
    assert not any("loop" in r for r in rels)


def test_scope_through_link_searches_the_target(ops: ReadOnlyOps, tree: Path):
    make_dir_link(tree / "docs-alias", tree / "Docs")
    result = ops.search_files(extensions=["pdf"], path="docs-alias")
    assert names(result) == ["Docs/report.pdf"] and result["rel"] == "Docs"


def test_unreadable_subfolder_is_skipped_not_fatal(ops: ReadOnlyOps, monkeypatch):
    fail_for(monkeypatch, "scandir", "Sub", PermissionError(13, "denied"))
    result = ops.search_files(extensions=["txt"])
    assert names(result) == ["Docs/notes.txt"]
    assert result["skipped"]["inaccessible"] == 1


def test_vanished_subfolder_is_skipped(ops: ReadOnlyOps, monkeypatch):
    fail_for(monkeypatch, "scandir", "Photos", FileNotFoundError(2, "gone"))
    result = ops.search_files(extensions=["jpg"])
    assert result["matches"] == [] and result["skipped"]["vanished"] == 1


def test_unreadable_scope_is_an_error(ops: ReadOnlyOps, monkeypatch):
    fail_for(monkeypatch, "scandir", "Docs", PermissionError(13, "denied"))
    assert code(ops.search_files, "x", path="Docs") == "PATH_INACCESSIBLE"


def test_search_result_entries_match_info(ops: ReadOnlyOps):
    found = ops.search_files("report")["matches"][0]
    assert found == ops.get_file_info("Docs/report.pdf")


# --- read_text_file --------------------------------------------------------------------------------


def test_read_whole_small_file(ops: ReadOnlyOps, tree: Path):
    write(tree / "hello.txt", "hello world")
    result = ops.read_text_file("hello.txt")
    assert result["content"] == "hello world" and result["chars"] == 11 and result["truncated"] is False
    assert result["encoding"] == "utf-8" and result["replaced_invalid_bytes"] is False and result["size"] == 11


def test_default_limit_is_used_when_omitted(tree: Path, tmp_path: Path):
    write(tree / "long.txt", "abcdefghij")
    result = make_ops(tree, tmp_path, read_default_chars=4, read_max_chars=8).read_text_file("long.txt")
    assert result["content"] == "abcd" and result["max_chars"] == 4 and result["truncated"] is True


def test_requests_above_the_cap_are_clamped(tree: Path, tmp_path: Path):
    write(tree / "long.txt", "abcdefghij")
    result = make_ops(tree, tmp_path, read_default_chars=4, read_max_chars=8).read_text_file("long.txt", 1000)
    assert result["content"] == "abcdefgh" and result["max_chars"] == 8 and result["truncated"] is True


UNICODE = "aé日😀b"  # 5 characters of 1, 2, 3, 4 and 1 bytes


@pytest.mark.parametrize(
    "limit, content, truncated",
    [(4, "aé日😀", True), (5, UNICODE, False), (6, UNICODE, False)],  # below, exactly at, above
)
def test_unicode_boundaries(ops: ReadOnlyOps, tree: Path, limit: int, content: str, truncated: bool):
    write(tree / "uni.txt", UNICODE)
    result = ops.read_text_file("uni.txt", limit)
    assert result["content"] == content and result["chars"] == len(content) and result["truncated"] is truncated


@pytest.mark.parametrize("length, truncated", [(9_999, False), (10_000, False), (10_001, True)])
def test_exact_limit_on_a_file_larger_than_the_sniff_window(tree: Path, tmp_path: Path, length: int, truncated: bool):
    write(tree / "big.txt", "x" * length)
    result = make_ops(tree, tmp_path, read_max_chars=10_000).read_text_file("big.txt", 10_000)
    assert result["chars"] == min(length, 10_000) and result["truncated"] is truncated


@pytest.mark.parametrize("count, truncated", [(2_499, False), (2_500, False), (2_501, True)])
def test_four_byte_characters_fill_the_read_window_exactly(tree: Path, tmp_path: Path, count: int, truncated: bool):
    write(tree / "emoji.txt", "😀" * count)
    result = make_ops(tree, tmp_path, read_max_chars=2_500).read_text_file("emoji.txt", 2_500)
    assert result["content"] == "😀" * min(count, 2_500) and result["truncated"] is truncated


def test_bom_is_stripped(ops: ReadOnlyOps, tree: Path):
    write(tree / "bom.txt", b"\xef\xbb\xbfhi")
    result = ops.read_text_file("bom.txt")
    assert result["content"] == "hi" and result["chars"] == 2


def test_invalid_utf8_is_replaced_and_flagged(ops: ReadOnlyOps, tree: Path):
    write(tree / "latin1.txt", "café".encode("latin-1"))
    result = ops.read_text_file("latin1.txt")
    assert result["content"] == "caf�" and result["replaced_invalid_bytes"] is True


def test_multibyte_character_cut_by_window_is_not_flagged(tree: Path, tmp_path: Path):
    write(tree / "cut.txt", "😀" * 5000)  # the window ends inside a character
    result = make_ops(tree, tmp_path, read_max_chars=3).read_text_file("cut.txt", 3)
    assert result["replaced_invalid_bytes"] is False and result["truncated"] is True


@pytest.mark.parametrize("data", [b"\x00\x01\x02binary", "hi".encode("utf-16")])
def test_binary_or_utf16_is_not_text(ops: ReadOnlyOps, tree: Path, data: bytes):
    write(tree / "blob.bin", data)
    assert code(ops.read_text_file, "blob.bin") == "NOT_TEXT"


def test_nul_past_the_requested_chars_but_inside_the_sniff_window(ops: ReadOnlyOps, tree: Path):
    write(tree / "late-nul.bin", b"a" * 100 + b"\x00")
    assert code(ops.read_text_file, "late-nul.bin", 5) == "NOT_TEXT"


def test_directory_is_not_a_file(ops: ReadOnlyOps):
    assert code(ops.read_text_file, "Docs") == "NOT_A_FILE"


def test_empty_file(ops: ReadOnlyOps, tree: Path):
    write(tree / "empty.txt", b"")
    result = ops.read_text_file("empty.txt")
    assert result["content"] == "" and result["truncated"] is False


@pytest.mark.parametrize("value", [0, -1, True, "5", 2.5])
def test_invalid_max_chars(ops: ReadOnlyOps, value):
    assert code(ops.read_text_file, "README", value) == "INVALID_ARGUMENT"


def test_read_pulls_only_a_bounded_number_of_bytes(ops: ReadOnlyOps, tree: Path, monkeypatch):
    write(tree / "huge.txt", b"y" * 3_000_000)
    requested: list[int] = []
    original = ro._open

    def spying_open(path, mode="r", *args, **kwargs):
        f = original(path, mode, *args, **kwargs)
        real_read = f.read

        def read(n=-1):
            requested.append(n)
            return real_read(n)

        f.read = read
        return f

    monkeypatch.setattr(ro, "_open", spying_open)
    result = ops.read_text_file("huge.txt", 10)
    assert result["content"] == "y" * 10 and result["truncated"] is True
    assert requested == [ro.BINARY_SNIFF_BYTES]  # one bounded read, never the whole 3 MB


@pytest.mark.parametrize("path, expected", [(".vaultkeeper_trash/1/secret-report.pdf", "PROTECTED_PATH"), ("../outside/report.pdf", "PATH_OUTSIDE_ROOTS")])
def test_read_respects_path_guard(ops: ReadOnlyOps, path: str, expected: str):
    assert code(ops.read_text_file, path) == expected


def test_marker_is_readable(ops: ReadOnlyOps):
    assert ops.read_text_file(MARKER_NAME)["content"] == "marker"


def test_read_through_link_to_in_root_file(ops: ReadOnlyOps, tree: Path):
    make_dir_link(tree / "docs-alias", tree / "Docs")
    assert ops.read_text_file("docs-alias/notes.txt")["rel"] == "Docs/notes.txt"


def test_read_failure_is_inaccessible(ops: ReadOnlyOps, tree: Path, monkeypatch):
    def deny(*args, **kwargs):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(ro, "_open", deny)
    assert code(ops.read_text_file, "README") == "PATH_INACCESSIBLE"


# --- correction pass: matches are evaluated during traversal --------------------------------------


def test_extra_match_stops_the_walk_immediately(tmp_path: Path):
    root = tmp_path / "sandbox"
    for i in range(6):
        write(root / f"match{i}.txt", "m")
    result = make_ops(root, tmp_path, max_search_results=1, max_search_scanned=8).search_files("match")
    assert result["returned"] == 1
    assert result["scanned"] == 2  # the second scanned entry already proves truncation
    assert result["stopped_by"] == "max_search_results" and result["complete"] is False


def test_matches_are_sorted_for_display(ops: ReadOnlyOps):
    rels = names(ops.search_files(extensions=["txt", "pdf", "jpg", "gz"]))
    assert rels == sorted(rels, key=lambda r: (r.casefold(), r))


# --- correction pass: queued folders are revalidated before descent -------------------------------


def mutate_before_descent(monkeypatch, ops: ReadOnlyOps, folder_name: str, action) -> None:
    """Run `action` once, right before the walk revalidates the queued folder `folder_name`."""
    real = ops.guard.resolve_read
    fired: list[bool] = []

    def spy(raw):
        if not fired and os.path.basename(os.fspath(raw)) == folder_name:
            fired.append(True)
            action()
        return real(raw)

    monkeypatch.setattr(ops.guard, "resolve_read", spy)


def test_queued_folder_that_vanished_is_skipped(ops: ReadOnlyOps, tree: Path, tmp_path: Path, monkeypatch):
    mutate_before_descent(monkeypatch, ops, "Docs", lambda: (tree / "Docs").rename(tmp_path / "moved-away"))
    result = ops.search_files("report")
    assert result["matches"] == [] and result["skipped"]["vanished"] == 1


def test_queued_folder_replaced_by_a_file_is_skipped(ops: ReadOnlyOps, tree: Path, tmp_path: Path, monkeypatch):
    def swap():
        (tree / "Docs").rename(tmp_path / "moved-away")
        (tree / "Docs").write_text("now a file")

    mutate_before_descent(monkeypatch, ops, "Docs", swap)
    result = ops.search_files("report")
    assert result["matches"] == [] and result["skipped"]["changed"] == 1


def test_queued_folder_replaced_by_another_folder_is_skipped(ops: ReadOnlyOps, tree: Path, tmp_path: Path, monkeypatch):
    def swap():
        (tree / "Docs").rename(tmp_path / "moved-away")
        write(tree / "Docs" / "report-impostor.pdf", "x")

    mutate_before_descent(monkeypatch, ops, "Docs", swap)
    result = ops.search_files("report")
    assert result["matches"] == [] and result["skipped"]["changed"] == 1


def test_queued_folder_replaced_by_link_to_outside_is_skipped(ops: ReadOnlyOps, tree: Path, tmp_path: Path, monkeypatch):
    def swap():
        (tree / "Docs").rename(tmp_path / "moved-away")
        make_dir_link(tree / "Docs", tmp_path / "outside")  # outside/ has report.pdf

    mutate_before_descent(monkeypatch, ops, "Docs", swap)
    result = ops.search_files("report")
    assert result["matches"] == [] and result["skipped"]["changed"] == 1


def test_queued_folder_whose_ancestor_became_a_link_is_skipped(ops: ReadOnlyOps, tree: Path, tmp_path: Path, monkeypatch):
    def swap():
        (tree / "Docs").rename(tree / "Docs-real")
        make_dir_link(tree / "Docs", tree / "Docs-real")  # Docs/Sub now resolves to Docs-real/Sub

    mutate_before_descent(monkeypatch, ops, "Sub", swap)
    result = ops.search_files("deep")
    assert result["matches"] == [] and result["skipped"]["changed"] == 1


def test_queued_folder_that_became_inaccessible_is_skipped(ops: ReadOnlyOps, monkeypatch):
    def deny():
        raise VaultError("PATH_INACCESSIBLE", "denied")

    mutate_before_descent(monkeypatch, ops, "Docs", deny)
    result = ops.search_files("report")
    assert result["matches"] == [] and result["skipped"]["inaccessible"] == 1


# --- correction pass: every returned entry round-trips through the public tools -------------------


def test_returned_entries_identify_the_same_object(ops: ReadOnlyOps):
    returned = ops.search_files()["matches"] + ops.list_directory("Docs")["entries"]
    assert returned
    for entry in returned:
        assert entry["type"] in ("file", "dir")
        assert ops.get_file_info(entry["path"]) == entry
        assert ops.get_file_info(entry["rel"]) == entry


@pytest.mark.skipif(os.name == "nt", reason="POSIX allows names that Windows rules reject")
def test_posix_backslash_name_is_skipped_not_confused_with_nested_path(tmp_path: Path):
    root = tmp_path / "sandbox"
    write(root / "a\\b.txt", "literal backslash name")  # ONE file whose name contains a backslash
    write(root / "a" / "b.txt", "nested file")  # the path the tools would read "a\b.txt" as
    write(root / "x\\y" / "z.txt", "inside an unrepresentable folder")
    assert len(os.listdir(root)) == 3  # sanity: the backslash names really are single entries
    write(root / "trailing " / "t.txt", "inside a name with a trailing space")
    ops = make_ops(root, tmp_path)

    listing = ops.list_directory()
    assert names(listing) == ["a"]
    assert listing["skipped"]["unrepresentable"] == 3

    result = ops.search_files()
    assert names(result) == ["a", "a/b.txt"]  # z.txt and t.txt are never reached
    assert result["skipped"]["unrepresentable"] == 3
    assert result["scanned"] == 5  # a\b.txt, a, x\y, "trailing ", a/b.txt

    for entry in result["matches"]:
        assert ops.get_file_info(entry["path"]) == entry
    assert ops.read_text_file("a/b.txt")["content"] == "nested file"


# --- correction pass: huge but valid read limits --------------------------------------------------


def test_huge_configured_limit_reads_a_tiny_file(tmp_path: Path):
    root = tmp_path / "sandbox"
    write(root / "tiny.txt", "hi")
    ops = make_ops(root, tmp_path, read_default_chars=10**30, read_max_chars=10**30)
    for result in (ops.read_text_file("tiny.txt"), ops.read_text_file("tiny.txt", 10**30)):
        assert result["content"] == "hi" and result["truncated"] is False and result["max_chars"] == 10**30


def test_huge_limit_keeps_bom_and_invalid_byte_handling(tmp_path: Path):
    root = tmp_path / "sandbox"
    write(root / "legacy.txt", b"\xef\xbb\xbfcaf\xe9")
    result = make_ops(root, tmp_path, read_max_chars=10**30).read_text_file("legacy.txt", 10**30)
    assert result["content"] == "caf�" and result["replaced_invalid_bytes"] is True and result["truncated"] is False


def test_huge_limit_never_requests_more_than_a_chunk(tmp_path: Path, monkeypatch):
    root = tmp_path / "sandbox"
    write(root / "medium.txt", "z" * 3_000_000)
    requested: list[int] = []
    original = ro._open

    def spying_open(path, mode="r", *args, **kwargs):
        f = original(path, mode, *args, **kwargs)
        real_read = f.read
        f.read = lambda n=-1: (requested.append(n), real_read(n))[1]
        return f

    monkeypatch.setattr(ro, "_open", spying_open)
    result = make_ops(root, tmp_path, read_max_chars=10**30).read_text_file("medium.txt", 10**30)
    assert result["chars"] == 3_000_000 and result["truncated"] is False
    assert requested and max(requested) <= ro.READ_CHUNK_BYTES


@pytest.mark.parametrize("length, truncated", [(299_999, False), (300_000, False), (300_001, True)])
def test_exact_truncation_across_multiple_chunks(tmp_path: Path, length: int, truncated: bool):
    root = tmp_path / "sandbox"
    write(root / "multi.txt", "é" * length)  # 2-byte chars; window ~1.2 MB spans two chunks
    result = make_ops(root, tmp_path, read_max_chars=300_000).read_text_file("multi.txt", 300_000)
    assert result["chars"] == min(length, 300_000) and result["truncated"] is truncated
