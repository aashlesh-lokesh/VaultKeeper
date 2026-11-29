"""Tests for vaultkeeper.rag.sources: index scope, discovery, and the verified open.
Everything lives under tmp_path; nothing outside it is read."""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest

from vaultkeeper.common import paths as P
from vaultkeeper.common.config import Config, RagSettings, load_config
from vaultkeeper.common.errors import VaultError
from vaultkeeper.common.exclude import DEFAULT_EXCLUDES
from vaultkeeper.common.paths import PathGuard
from vaultkeeper.fileops.readonly import ReadOnlyOps
from vaultkeeper.rag import sources as S
from vaultkeeper.rag.sources import IndexScope, SourceFile, discover, read_source


def put(path: Path, data: bytes | str = "text") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    return path


def make_dir_link(link: Path, target: Path) -> None:
    if os.name == "nt":
        if subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True).returncode:
            pytest.skip("could not create a junction")
    else:
        os.symlink(target, link, target_is_directory=True)


def make_file_link(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("symlinks are not permitted on this machine")


def make_config(tmp: Path, *folders: Path, allowed: Path | None = None, exclude: tuple[str, ...] = (), **rag) -> Config:
    return Config(
        config_path=tmp / "config.yaml",
        allowed_roots=((allowed or tmp / "fileops").resolve(),),
        db_path=tmp / "data" / "vk.db",
        index_folders=tuple(f.resolve() for f in folders),
        index_exclude=(*DEFAULT_EXCLUDES, *exclude),
        rag=RagSettings(**rag),
    )


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder


def scope_for(tmp: Path, *folders: Path, **kw) -> IndexScope:
    return IndexScope(make_config(tmp, *folders, **kw))


def rels(result: S.Discovery) -> list[str]:
    return [f.rel for f in result.files]


def code(fn, *args, **kwargs) -> str:
    with pytest.raises(VaultError) as info:
        fn(*args, **kwargs)
    return info.value.code


def only(scope: IndexScope) -> SourceFile:
    (source,) = discover(scope).files
    return source


def claim(path: Path, root: Path, rel: str) -> SourceFile:
    """A SourceFile that discovery did not produce, with the file's true metadata."""
    return S._source_file(path, root.resolve(), rel, os.lstat(path))


def age(path: Path) -> Path:
    """An old mtime, so any later write visibly changes it whatever the clock's granularity."""
    os.utime(path, (1_000_000_000, 1_000_000_000))
    return path


@pytest.fixture
def opened(monkeypatch) -> list[str]:
    """Base names of every file read_source actually opens."""
    names: list[str] = []
    original = S._os_open

    def spy(path, *args, **kwargs):
        names.append(os.path.basename(os.fspath(path)))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(S, "_os_open", spy)
    return names


# --- scope ------------------------------------------------------------------------------------


def test_no_index_folders_means_disabled(tmp_path: Path):
    assert code(IndexScope, make_config(tmp_path)) == "INDEX_DISABLED"


def test_missing_index_folder_is_reported(tmp_path: Path):
    assert code(scope_for, tmp_path, tmp_path / "nope") == P.ROOT_UNAVAILABLE


def test_rag_scope_is_independent_of_file_ops_scope(tmp_path: Path, docs: Path):
    """A file can be eligible for RAG while File Ops refuses it, and the other way round."""
    fileops = tmp_path / "fileops"
    mine = put(fileops / "mine.txt")
    paper = put(docs / "paper.txt", "only RAG may read this")
    config = make_config(tmp_path, docs, allowed=fileops)

    scope = IndexScope(config)
    assert read_source(scope, only(scope)) == b"only RAG may read this"
    ops = ReadOnlyOps(config)
    assert code(ops.read_text_file, str(paper)) == P.PATH_OUTSIDE_ROOTS
    assert code(PathGuard.from_config(config).resolve_source, str(paper)) == P.PATH_OUTSIDE_ROOTS
    # ... and File Ops' own file is not in RAG's scope.
    assert code(read_source, scope, claim(mine.resolve(), fileops, "mine.txt")) == P.PATH_OUTSIDE_ROOTS


@pytest.fixture
def replaced_root(tmp_path: Path):
    """A loaded config whose index folder `papers` was then replaced by a link to a sibling folder."""

    def _replace(yaml_folder: str = "papers", swap: str = "papers") -> tuple[Config, Path]:
        put(tmp_path / "papers" / "inner" / "mine.txt")
        sibling = tmp_path / "sibling"
        put(sibling / "SENTINEL.txt", "never read me"), put(sibling / "inner" / "SENTINEL.txt", "never read me")
        yaml = put(tmp_path / "vk.yaml", f"allowed_roots: [fileops]\ndb_path: data/vk.db\nindex_folders: [{yaml_folder}]\n")
        config = load_config(yaml)
        (tmp_path / swap).rename(tmp_path / "moved")
        make_dir_link(tmp_path / swap, sibling)
        return config, sibling

    return _replace


@pytest.mark.parametrize("yaml_folder", ["papers", "papers/inner"])
def test_root_replaced_by_a_link_after_load_config_is_rejected(replaced_root, opened, monkeypatch, yaml_folder: str):
    """The root itself, or a folder above it. Nothing in the link's target is ever listed or opened."""
    config, sibling = replaced_root(yaml_folder)
    listed: list[str] = []
    real = os.scandir
    monkeypatch.setattr(os, "scandir", lambda p: (listed.append(os.path.realpath(p)), real(p))[1])

    def index_everything():
        scope = IndexScope(config)
        return [read_source(scope, f) for f in discover(scope).files]

    assert code(index_everything) == P.ROOT_UNAVAILABLE
    assert listed == [] and opened == []
    assert (sibling / "SENTINEL.txt").read_text() == "never read me"


def test_one_replaced_root_among_several_rejects_the_scope(tmp_path: Path, docs: Path):
    good = tmp_path / "good"
    put(good / "a.txt")
    config = make_config(tmp_path, good, docs)
    docs.rename(tmp_path / "moved")
    make_dir_link(docs, good)  # even onto another configured folder
    assert code(IndexScope, config) == P.ROOT_UNAVAILABLE


def test_a_replaced_index_root_does_not_affect_file_ops(tmp_path: Path, docs: Path):
    fileops = tmp_path / "fileops"
    mine = put(fileops / "mine.txt")
    config = make_config(tmp_path, docs, allowed=fileops)
    docs.rename(tmp_path / "moved")
    make_dir_link(docs, fileops)
    assert code(IndexScope, config) == P.ROOT_UNAVAILABLE
    assert ReadOnlyOps(config).read_text_file(str(mine))["content"] == "text"


def test_root_that_was_a_link_when_the_config_was_loaded_is_its_target(tmp_path: Path):
    """load_config resolves it, so the target is what was configured; that is not a replacement."""
    put(tmp_path / "real" / "a.txt")
    make_dir_link(tmp_path / "papers", tmp_path / "real")
    yaml = put(tmp_path / "vk.yaml", "allowed_roots: [fileops]\ndb_path: data/vk.db\nindex_folders: [papers]\n")
    assert rels(discover(IndexScope(load_config(yaml)))) == ["a.txt"]


def test_root_created_after_load_config_is_accepted(tmp_path: Path):
    yaml = put(tmp_path / "vk.yaml", "allowed_roots: [fileops]\ndb_path: data/vk.db\nindex_folders: [papers]\n")
    config = load_config(yaml)
    put(tmp_path / "papers" / "a.txt")
    assert rels(discover(IndexScope(config))) == ["a.txt"]


# --- discovery ----------------------------------------------------------------------------------


def test_finds_supported_formats_case_insensitively_in_stable_order(tmp_path: Path, docs: Path):
    for name in ["b.TXT", "a.md", "sub/c.pdf", "sub/deep/d.DocX", "e.png", "noext", "f.txt.zip"]:
        put(docs / name)
    result = discover(scope_for(tmp_path, docs))
    assert rels(result) == ["a.md", "b.TXT", "sub/c.pdf", "sub/deep/d.DocX"]
    assert result.complete and result.stopped_by is None
    assert result.skipped["unsupported"] == 3
    assert result.files[0].path == (docs / "a.md").resolve()
    assert result.files[0].size == 4


def test_unicode_names_are_found_and_read(tmp_path: Path, docs: Path):
    names = ["Résumé – draft.txt", "日本語/メモ.md", "emoji 😀.txt"]
    for name in names:
        put(docs / name, name)
    scope = scope_for(tmp_path, docs)
    found = discover(scope).files
    assert sorted(f.rel for f in found) == sorted(names)
    assert all(read_source(scope, f).decode("utf-8") == f.rel for f in found)


def test_several_index_folders(tmp_path: Path, docs: Path):
    other = tmp_path / "other"
    put(docs / "a.txt"), put(other / "b.txt")
    found = discover(scope_for(tmp_path, docs, other)).files
    assert [(f.root.name, f.rel) for f in found] == [("docs", "a.txt"), ("other", "b.txt")]


def test_exclusions_at_root_and_nested(tmp_path: Path, docs: Path):
    for base in ["", "deep/er/"]:
        for name in [".ssh/k.txt", "node_modules/p/R.md", "AppData/x.txt", ".env/y.txt", "drafts/z.txt", "keep.txt", "n.old.txt"]:
            put(docs / (base + name))
    result = discover(scope_for(tmp_path, docs, exclude=("drafts", "*.old.txt")))
    assert rels(result) == ["deep/er/keep.txt", "keep.txt"]
    assert result.skipped["excluded"] == 12


def test_excluded_folders_are_pruned_before_descent_and_never_inspected(tmp_path: Path, docs: Path, monkeypatch):
    put(docs / "node_modules" / "a.txt"), put(docs / "sub" / ".ssh" / "b.txt"), put(docs / "ok.txt")
    scanned: list[str] = []
    inspected: list[str] = []
    real_scandir, real_lstat = os.scandir, os.lstat
    scope = scope_for(tmp_path, docs)
    monkeypatch.setattr(os, "scandir", lambda p: (scanned.append(os.path.basename(p)), real_scandir(p))[1])
    monkeypatch.setattr(os, "lstat", lambda p, **k: (inspected.append(os.path.basename(p)), real_lstat(p, **k))[1])
    result = discover(scope)
    assert rels(result) == ["ok.txt"]
    assert sorted(scanned) == ["docs", "sub"]
    assert "node_modules" not in inspected and ".ssh" not in inspected


def test_trash_is_skipped_in_every_scope_relationship(tmp_path: Path, docs: Path):
    """The index folder's own trash, and the trash of an allowed root nested inside it."""
    put(docs / ".vaultkeeper_trash" / "a.txt")
    put(docs / "sandbox" / ".VaultKeeper_Trash" / "b.txt")
    put(docs / "sandbox" / "ok.txt")
    result = discover(scope_for(tmp_path, docs, allowed=docs / "sandbox"))
    assert rels(result) == ["sandbox/ok.txt"]
    assert result.skipped["protected"] == 2


def test_folder_links_are_never_followed(tmp_path: Path, docs: Path):
    outside = tmp_path / "outside"
    put(outside / "secret.txt"), put(docs / "ok.txt")
    make_dir_link(docs / "escape", outside)
    make_dir_link(docs / "cycle", docs)
    result = discover(scope_for(tmp_path, docs))
    assert rels(result) == ["ok.txt"] and result.skipped["links"] == 2


def test_file_symlinks_are_skipped(tmp_path: Path, docs: Path):
    outside = put(tmp_path / "outside" / "secret.txt")
    make_file_link(docs / "link.txt", outside)
    result = discover(scope_for(tmp_path, docs))
    assert rels(result) == [] and result.skipped["links"] == 1


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs are POSIX-only")
def test_special_entries_are_skipped(tmp_path: Path, docs: Path):
    os.mkfifo(docs / "pipe.txt")
    result = discover(scope_for(tmp_path, docs))
    assert rels(result) == [] and result.skipped["other"] == 1


def test_other_reparse_points_are_skipped(tmp_path: Path, docs: Path, monkeypatch):
    put(docs / "cloud.txt")
    monkeypatch.setattr(S, "is_ordinary_stat", lambda st: False)
    result = discover(scope_for(tmp_path, docs))
    assert rels(result) == [] and result.skipped["other"] == 1


def test_folder_replaced_by_a_link_before_descent_is_not_walked(tmp_path: Path, docs: Path, monkeypatch):
    outside = tmp_path / "outside"
    put(outside / "secret.txt"), put(docs / "sub" / "a.txt")
    scope = scope_for(tmp_path, docs)
    original = S.still_expected_folder

    def swap_then_check(guard, folder, *args):
        os.rename(folder, tmp_path / "moved")
        make_dir_link(folder, outside)
        return original(guard, folder, *args)

    monkeypatch.setattr(S, "still_expected_folder", swap_then_check)
    result = discover(scope)
    assert rels(result) == []


def test_index_folder_swapped_for_a_link_after_the_scope_was_built_is_not_listed(tmp_path: Path, docs: Path, monkeypatch):
    outside = tmp_path / "outside"
    put(outside / "secret.txt")
    scope = scope_for(tmp_path, docs)
    docs.rename(tmp_path / "moved")
    make_dir_link(docs, outside)
    listed: list[str] = []
    real = os.scandir
    monkeypatch.setattr(os, "scandir", lambda p: (listed.append(str(p)), real(p))[1])
    assert code(discover, scope) == P.PATH_OUTSIDE_ROOTS
    assert listed == []


def test_unreadable_subfolder_is_counted_and_makes_the_result_incomplete(tmp_path: Path, docs: Path, monkeypatch):
    put(docs / "bad" / "a.txt"), put(docs / "ok.txt")
    real = os.scandir

    def deny(path):
        if os.path.basename(path) == "bad":
            raise PermissionError(13, "denied")
        return real(path)

    monkeypatch.setattr(os, "scandir", deny)
    result = discover(scope_for(tmp_path, docs))
    assert rels(result) == ["ok.txt"] and result.skipped["inaccessible"] == 1
    assert not result.complete and result.stopped_by is None


@pytest.mark.parametrize("files, limit, complete", [(3, 3, True), (4, 3, False)])
def test_max_files(tmp_path: Path, docs: Path, files: int, limit: int, complete: bool):
    for i in range(files):
        put(docs / f"{i}.txt")
    result = discover(scope_for(tmp_path, docs, max_files=limit))
    assert len(result.files) == limit and result.complete is complete
    assert result.stopped_by == (None if complete else "max_files")


def test_scan_budget_is_shared_by_all_folders_and_stops_the_walk(tmp_path: Path, docs: Path):
    other = tmp_path / "other"
    for i in range(4):
        put(docs / f"{i}.png"), put(other / f"{i}.txt")
    result = discover(scope_for(tmp_path, docs, other, max_scanned_entries=5, max_files=5))
    assert result.scanned == 5 and len(result.files) == 1
    assert result.stopped_by == "max_scanned_entries" and not result.complete


# --- the verified open --------------------------------------------------------------------------


def test_oversized_file_is_never_opened(tmp_path: Path, docs: Path, opened: list[str]):
    put(docs / "big.txt", "x" * 11)
    scope = scope_for(tmp_path, docs, max_file_bytes=10)
    assert code(read_source, scope, only(scope)) == "SOURCE_TOO_LARGE"
    assert opened == []


def test_file_of_exactly_the_limit_is_read(tmp_path: Path, docs: Path):
    put(docs / "ok.txt", "x" * 10)
    scope = scope_for(tmp_path, docs, max_file_bytes=10)
    assert read_source(scope, only(scope)) == b"x" * 10


OLD, NEW = b"aaaaaaaa11111111", b"bbbbbbbb22222222"


@pytest.fixture
def writes_during_read(monkeypatch):
    """Read 8 bytes at a time, and run `action` once, between the first read and the second."""

    def _arm(action) -> list[bytes]:
        pieces: list[bytes] = []
        original = S._os_read

        def spy(fd, count):
            if len(pieces) == 1:
                action()
            piece = original(fd, count)
            pieces.append(piece)
            return piece

        monkeypatch.setattr(S, "READ_CHUNK_BYTES", 8)
        monkeypatch.setattr(S, "_os_read", spy)
        return pieces

    return _arm


def overwrite(path: Path, data: bytes) -> None:
    with open(path, "r+b") as f:
        f.write(data)


def test_stable_file_is_read_in_pieces(tmp_path: Path, docs: Path, writes_during_read):
    path = age(put(docs / "a.txt", OLD))
    scope = scope_for(tmp_path, docs)
    pieces = writes_during_read(lambda: None)
    assert read_source(scope, only(scope)) == OLD
    assert pieces == [OLD[:8], OLD[8:], b""]
    assert path.read_bytes() == OLD


def test_stable_fresh_and_empty_files_are_read_repeatedly(tmp_path: Path, docs: Path):
    put(docs / "fresh.txt", NEW), put(docs / "zero.txt", b"")
    scope = scope_for(tmp_path, docs)
    for source in discover(scope).files:
        assert read_source(scope, source) == read_source(scope, source)


def test_in_place_change_between_two_reads_never_returns_a_mixture(tmp_path: Path, docs: Path, writes_during_read):
    path = age(put(docs / "a.txt", OLD))
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    pieces = writes_during_read(lambda: overwrite(path, NEW))
    assert code(read_source, scope, source) == "SOURCE_CHANGED"
    assert pieces[:2] == [OLD[:8], NEW[8:]]  # the reviewer's interleaving really happened


def test_in_place_change_through_a_still_open_handle_is_detected(tmp_path: Path, docs: Path, writes_during_read):
    path = age(put(docs / "a.txt", OLD))
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    with open(path, "r+b", buffering=0) as writer:
        writes_during_read(lambda: writer.write(NEW))
        assert code(read_source, scope, source) == "SOURCE_CHANGED"


def test_change_during_the_read_is_detected_even_if_mtime_is_put_back(tmp_path: Path, docs: Path, writes_during_read):
    path = age(put(docs / "a.txt", OLD))
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    # Not the same tick as the file's creation, whatever the clock's granularity.
    time.sleep(0.05)
    writes_during_read(lambda: (overwrite(path, NEW), age(path)))
    assert code(read_source, scope, source) == "SOURCE_CHANGED"


@pytest.mark.parametrize("data", [NEW + b"more", NEW[:12], b"x" * 500], ids=["grows", "shrinks", "grows past the limit"])
def test_size_change_during_the_read(tmp_path: Path, docs: Path, writes_during_read, data: bytes):
    path = age(put(docs / "a.txt", OLD))
    scope = scope_for(tmp_path, docs, max_file_bytes=100)
    source = only(scope)
    pieces = writes_during_read(lambda: path.write_bytes(data))
    assert code(read_source, scope, source) == "SOURCE_CHANGED"
    assert sum(map(len, pieces)) <= len(OLD) + 8  # a growing file is not followed


def test_in_place_change_after_discovery_is_refused_before_opening(tmp_path: Path, docs: Path, opened):
    path = age(put(docs / "a.txt", OLD))
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    overwrite(path, NEW)
    assert code(read_source, scope, source) == "SOURCE_CHANGED"
    assert opened == []
    assert read_source(scope, only(scope)) == NEW  # retryable: a fresh discovery succeeds


def test_in_place_change_between_the_last_check_and_the_open(tmp_path: Path, docs: Path, monkeypatch):
    path = age(put(docs / "a.txt", OLD))
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    original = S._os_open
    monkeypatch.setattr(S, "_os_open", lambda p, *a, **k: (overwrite(path, NEW), original(p, *a, **k))[1])
    assert code(read_source, scope, source) == "SOURCE_CHANGED"


@pytest.mark.skipif(os.name == "nt", reason="Windows lstat reports creation time, not change time")
def test_change_after_discovery_with_mtime_put_back_is_detected_by_ctime(tmp_path: Path, docs: Path):
    path = age(put(docs / "a.txt", OLD))
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    time.sleep(0.05)
    overwrite(path, NEW)
    age(path)
    assert code(read_source, scope, source) == "SOURCE_CHANGED"


def test_a_failed_read_closes_the_handle(tmp_path: Path, docs: Path, writes_during_read):
    path = age(put(docs / "a.txt", OLD))
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    writes_during_read(lambda: overwrite(path, NEW))
    assert code(read_source, scope, source) == "SOURCE_CHANGED"
    path.rename(docs / "b.txt")  # blocked on Windows while a handle is open


def test_excluded_and_trash_files_are_not_opened_even_when_asked_directly(tmp_path: Path, docs: Path, opened):
    scope = scope_for(tmp_path, docs)
    for rel, expected in [(".ssh/a.txt", "SOURCE_EXCLUDED"), ("x/.env", "SOURCE_EXCLUDED"), ("s/.vaultkeeper_trash/a.txt", P.PROTECTED_PATH)]:
        path = put(docs / rel).resolve()
        # A lying `rel`/`root` must not help: the real location decides.
        assert code(read_source, scope, claim(path, docs, "innocent.txt")) == expected
    assert opened == []


@pytest.mark.parametrize("spelling", ["..", "sub/../.."])
def test_escaping_paths_are_refused_before_opening(tmp_path: Path, docs: Path, opened, spelling: str):
    (docs / "sub").mkdir()
    secret = put(tmp_path / "secret.txt")
    scope = scope_for(tmp_path, docs)
    source = replace(claim(secret, docs, "secret.txt"), path=docs.resolve() / spelling / "secret.txt")
    assert code(read_source, scope, source) == P.PATH_OUTSIDE_ROOTS
    assert opened == []


def test_ancestor_swapped_for_a_link_out_of_scope_is_refused(tmp_path: Path, docs: Path, opened):
    put(docs / "sub" / "a.txt", "inside")
    outside = tmp_path / "outside"
    put(outside / "a.txt", "secret")
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    os.rename(docs / "sub", tmp_path / "moved")
    make_dir_link(docs / "sub", outside)
    assert code(read_source, scope, source) == P.PATH_OUTSIDE_ROOTS
    assert opened == []


def test_ancestor_swapped_for_a_link_within_scope_is_refused(tmp_path: Path, docs: Path, opened):
    put(docs / "sub" / "a.txt"), put(docs / "zzz" / "a.txt")
    scope = scope_for(tmp_path, docs)
    source = next(f for f in discover(scope).files if f.rel == "sub/a.txt")
    os.rename(docs / "sub", tmp_path / "moved")
    make_dir_link(docs / "sub", docs / "zzz")
    assert code(read_source, scope, source) == "SOURCE_CHANGED"
    assert opened == []


def test_same_file_reached_through_a_link_now_is_refused(tmp_path: Path, docs: Path, opened):
    """Same identity, still in scope, but the citation path would no longer be canonical."""
    put(docs / "sub" / "a.txt")
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    os.rename(docs / "sub", docs / "real")
    make_dir_link(docs / "sub", docs / "real")
    assert code(read_source, scope, source) == "SOURCE_CHANGED"
    assert opened == []


def test_file_replaced_by_a_symlink_is_refused(tmp_path: Path, docs: Path, opened):
    path = put(docs / "a.txt")
    outside = put(tmp_path / "secret.txt")
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    path.unlink()
    make_file_link(path, outside)
    assert code(read_source, scope, source) == P.PATH_OUTSIDE_ROOTS
    assert opened == []


def test_file_replaced_by_another_file_is_refused(tmp_path: Path, docs: Path, opened):
    path = put(docs / "a.txt")
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    os.replace(put(tmp_path / "other.txt", "different"), path)
    assert code(read_source, scope, source) == "SOURCE_CHANGED"
    assert opened == []


def test_replacement_with_the_same_size_and_mtime_is_refused_by_identity(tmp_path: Path, docs: Path, opened):
    path = age(put(docs / "a.txt", OLD))
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    os.replace(age(put(tmp_path / "other.txt", NEW)), path)
    assert code(read_source, scope, source) == "SOURCE_CHANGED"
    assert opened == []


def test_a_folder_is_never_opened_even_if_it_matches_the_claim(tmp_path: Path, docs: Path, opened):
    (docs / "folder.txt").mkdir()
    scope = scope_for(tmp_path, docs)
    assert code(read_source, scope, claim((docs / "folder.txt").resolve(), docs, "folder.txt")) == "SOURCE_CHANGED"
    assert opened == []


def test_file_swapped_between_check_and_open_is_caught_on_the_open_handle(tmp_path: Path, docs: Path, monkeypatch):
    path = put(docs / "a.txt", "safe")
    secret = put(tmp_path / "secret.txt", "secret")
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    original = S._os_open

    def swap_then_open(p, *args, **kwargs):
        os.replace(secret, path)
        return original(p, *args, **kwargs)

    monkeypatch.setattr(S, "_os_open", swap_then_open)
    assert code(read_source, scope, source) == "SOURCE_CHANGED"


def test_vanished_file(tmp_path: Path, docs: Path):
    path = put(docs / "a.txt")
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    path.unlink()
    assert code(read_source, scope, source) == P.NOT_FOUND


def test_file_replaced_by_a_folder(tmp_path: Path, docs: Path):
    path = put(docs / "a.txt")
    scope = scope_for(tmp_path, docs)
    source = only(scope)
    path.unlink()
    path.mkdir()
    assert code(read_source, scope, source) == "SOURCE_CHANGED"


def test_unreadable_file(tmp_path: Path, docs: Path, monkeypatch):
    put(docs / "a.txt")
    scope = scope_for(tmp_path, docs)
    source = only(scope)

    def deny(*args, **kwargs):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(S, "_os_open", deny)
    assert code(read_source, scope, source) == P.PATH_INACCESSIBLE


def test_reading_leaves_no_open_handle(tmp_path: Path, docs: Path):
    """On Windows an open handle would block the rename."""
    path = put(docs / "a.txt")
    scope = scope_for(tmp_path, docs, max_file_bytes=10)
    read_source(scope, only(scope))
    path.rename(docs / "b.txt")
