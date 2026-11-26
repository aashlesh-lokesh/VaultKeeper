"""Tests for vaultkeeper.common.paths.PathGuard. Every fixture lives under tmp_path."""

from __future__ import annotations

import importlib.util
import os
import stat as stat_mod
import subprocess
from pathlib import Path

import pytest

from vaultkeeper.common import paths as P
from vaultkeeper.common.config import load_config
from vaultkeeper.common.paths import PathError, PathGuard

windows_only = pytest.mark.skipif(os.name != "nt", reason="Windows-specific path behavior")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --- fixtures --------------------------------------------------------------------------------


@pytest.fixture
def tree(tmp_path: Path) -> dict[str, Path]:
    """sandbox/ and photos/ are allowed roots; outside/ and sandbox2/ are not."""
    sandbox = tmp_path / "sandbox"
    (sandbox / "Docs" / "sub").mkdir(parents=True)
    (sandbox / "Docs" / "a.txt").write_text("a")
    (sandbox / "Docs" / "sub" / "b.txt").write_text("b")
    (sandbox / "Empty").mkdir()
    (sandbox / P.MARKER_NAME).write_text("marker")
    (sandbox / ".vaultkeeper_trash").mkdir()
    (sandbox / ".vaultkeeper_trash" / "old.txt").write_text("old")
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "pic.png").write_bytes(b"png")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    sibling = tmp_path / "sandbox2"
    sibling.mkdir()
    (sibling / "x.txt").write_text("x")
    return {"sandbox": sandbox, "photos": photos, "outside": outside, "sibling": sibling, "tmp": tmp_path}


@pytest.fixture
def guard(tree: dict[str, Path]) -> PathGuard:
    return PathGuard([tree["sandbox"], tree["photos"]])


def make_junction(link: Path, target: Path) -> None:
    if os.name != "nt":
        pytest.skip("junctions are Windows-only")
    result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
    if result.returncode != 0:
        pytest.skip("could not create a junction on this machine")


def make_symlink(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation not permitted (needs Developer Mode or admin on Windows)")


def code(fn, raw) -> str:
    with pytest.raises(PathError) as info:
        fn(raw)
    return info.value.code


def same(a: Path, b: Path) -> bool:
    return os.path.normcase(str(a)) == os.path.normcase(str(b))


# --- construction ----------------------------------------------------------------------------


def test_missing_root_is_unavailable(tmp_path: Path):
    with pytest.raises(PathError) as info:
        PathGuard([tmp_path / "nope"])
    assert info.value.code == P.ROOT_UNAVAILABLE


def test_file_as_root_is_unavailable(tmp_path: Path):
    f = tmp_path / "file.txt"
    f.write_text("x")
    with pytest.raises(PathError) as info:
        PathGuard([f])
    assert info.value.code == P.ROOT_UNAVAILABLE


def test_no_roots_is_unavailable():
    with pytest.raises(PathError):
        PathGuard([])


def test_from_config(tmp_path: Path):
    (tmp_path / "config").mkdir()
    (tmp_path / "sandbox").mkdir()
    cfg_file = tmp_path / "config" / "config.yaml"
    cfg_file.write_text("allowed_roots:\n  - ../sandbox\ndb_path: ../data/vk.db\ntrash_dir_name: .bin\n", encoding="utf-8")
    guard = PathGuard.from_config(load_config(cfg_file))
    assert guard.roots == ((tmp_path / "sandbox").resolve(),)
    assert guard.trash_dir(guard.default_root).name == ".bin"


def test_marker_name_matches_sandbox_generator():
    spec = importlib.util.spec_from_file_location("make_sandbox", PROJECT_ROOT / "scripts" / "make_sandbox.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    assert P.MARKER_NAME == ms.MARKER_NAME


# --- ordinary in-root paths --------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["Docs/a.txt", "Docs\\a.txt", "./Docs/a.txt", "Docs/sub/../a.txt"])
def test_relative_read_resolves_under_default_root(guard: PathGuard, tree, raw: str):
    sp = guard.resolve_read(raw)
    assert same(sp.path, tree["sandbox"] / "Docs" / "a.txt")
    assert same(sp.root, tree["sandbox"])
    assert sp.rel == "Docs/a.txt" and sp.exists and not sp.is_dir


def test_relative_paths_ignore_working_directory(guard: PathGuard, tree, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tree["outside"])  # outside/ has no Docs/; resolution must not use the CWD
    assert same(guard.resolve_read("Docs/a.txt").path, tree["sandbox"] / "Docs" / "a.txt")
    assert code(guard.resolve_read, "secret.txt") == P.NOT_FOUND


@pytest.mark.parametrize("make", [str, lambda p: p.as_posix(), lambda p: p])
def test_absolute_read_inside_root(guard: PathGuard, tree, make):
    sp = guard.resolve_read(make(tree["sandbox"] / "Docs" / "a.txt"))
    assert sp.rel == "Docs/a.txt"


def test_root_itself_can_be_listed(guard: PathGuard, tree):
    for raw in (".", str(tree["sandbox"])):
        sp = guard.resolve_read(raw)
        assert same(sp.path, tree["sandbox"]) and sp.rel == "." and sp.is_dir


def test_missing_read_is_not_found(guard: PathGuard):
    assert code(guard.resolve_read, "Docs/missing.txt") == P.NOT_FOUND


def test_ordinary_source_file_and_folder(guard: PathGuard, tree):
    f = guard.resolve_source("Docs/a.txt")
    d = guard.resolve_source("Docs/sub")
    assert same(f.path, tree["sandbox"] / "Docs" / "a.txt") and not f.is_dir
    assert same(d.path, tree["sandbox"] / "Docs" / "sub") and d.is_dir


def test_missing_source_is_not_found(guard: PathGuard):
    assert code(guard.resolve_source, "Docs/missing.txt") == P.NOT_FOUND


# --- new destinations ---------------------------------------------------------------------------


def test_new_destination_in_existing_folder(guard: PathGuard, tree):
    sp = guard.resolve_destination("Docs/new.txt")
    assert same(sp.path, tree["sandbox"] / "Docs" / "new.txt")
    assert sp.rel == "Docs/new.txt" and not sp.exists and sp.existing is None


def test_new_destination_under_folders_that_do_not_exist_yet(guard: PathGuard, tree):
    sp = guard.resolve_destination("Images/2024/new.png")
    assert same(sp.path, tree["sandbox"] / "Images" / "2024" / "new.png") and not sp.exists


def test_existing_destination_is_reported(guard: PathGuard, tree):
    sp = guard.resolve_destination("Docs/a.txt")
    assert sp.exists and same(sp.existing, tree["sandbox"] / "Docs" / "a.txt")


@windows_only
def test_case_only_destination_keeps_callers_spelling(guard: PathGuard, tree):
    sp = guard.resolve_destination("Docs/A.txt")
    assert sp.path.name == "A.txt"  # what a case-only rename needs
    assert sp.exists and sp.existing.name == "a.txt"  # what is on disk now


def test_dotdot_in_not_yet_existing_tail_is_normalized(guard: PathGuard, tree):
    sp = guard.resolve_destination("New/Sub/../x.txt")
    assert same(sp.path, tree["sandbox"] / "New" / "x.txt")


@pytest.mark.parametrize("raw", ["New/../../outside/x.txt", "Docs/nope/../../../outside/x.txt"])
def test_dotdot_through_missing_folders_cannot_escape(guard: PathGuard, raw: str):
    assert code(guard.resolve_destination, raw) == P.PATH_OUTSIDE_ROOTS


# --- multiple roots -------------------------------------------------------------------------------


def test_second_root_by_absolute_path(guard: PathGuard, tree):
    sp = guard.resolve_read(tree["photos"] / "pic.png")
    assert same(sp.root, tree["photos"]) and sp.rel == "pic.png"
    assert same(guard.resolve_destination(tree["photos"] / "new.png").root, tree["photos"])


def test_relative_paths_never_resolve_against_second_root(guard: PathGuard):
    assert code(guard.resolve_read, "pic.png") == P.NOT_FOUND  # pic.png is only in photos/


def test_relative_path_that_resolves_into_second_root_is_allowed(guard: PathGuard, tree):
    sp = guard.resolve_read("../photos/pic.png")
    assert same(sp.root, tree["photos"])


def test_each_root_is_protected(guard: PathGuard, tree):
    for root in (tree["sandbox"], tree["photos"]):
        assert guard.resolve_read(root).rel == "."
        assert code(guard.resolve_source, root) == P.PROTECTED_PATH


# --- traversal and prefix tricks -------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["../outside/secret.txt", "Docs/../../outside/secret.txt", "Docs/sub/../../../outside/secret.txt"])
def test_traversal_outside_root_is_rejected(guard: PathGuard, raw: str):
    assert code(guard.resolve_read, raw) == P.PATH_OUTSIDE_ROOTS
    assert code(guard.resolve_source, raw) == P.PATH_OUTSIDE_ROOTS


def test_absolute_path_outside_is_rejected(guard: PathGuard, tree):
    target = tree["outside"] / "secret.txt"
    for fn in (guard.resolve_read, guard.resolve_source, guard.resolve_destination):
        assert code(fn, target) == P.PATH_OUTSIDE_ROOTS


def test_outside_check_comes_before_existence_check(guard: PathGuard, tree):
    # Do not reveal whether files exist outside the roots.
    assert code(guard.resolve_read, tree["outside"] / "no-such-file") == P.PATH_OUTSIDE_ROOTS


def test_sibling_with_shared_name_prefix_is_outside(guard: PathGuard, tree):
    # "sandbox2" starts with "sandbox" but is not inside it.
    for raw in ("../sandbox2/x.txt", str(tree["sibling"] / "x.txt")):
        assert code(guard.resolve_read, raw) == P.PATH_OUTSIDE_ROOTS
        assert code(guard.resolve_destination, raw) == P.PATH_OUTSIDE_ROOTS


def test_parent_of_root_is_outside(guard: PathGuard):
    assert code(guard.resolve_read, "..") == P.PATH_OUTSIDE_ROOTS


@windows_only
def test_case_variants_of_root_and_drive_are_inside(guard: PathGuard, tree):
    upper = str(tree["sandbox"] / "DOCS" / "A.TXT").upper()
    lower_drive = upper[0].lower() + upper[1:]
    for raw in (upper, lower_drive):
        sp = guard.resolve_read(raw)
        assert sp.rel == "Docs/a.txt"  # canonical on-disk case


@windows_only
def test_other_drive_is_outside(guard: PathGuard, tree):
    drive = tree["sandbox"].drive.upper()
    other = "Q:" if drive != "Q:" else "R:"
    assert code(guard.resolve_read, f"{other}\\sandbox\\Docs\\a.txt") == P.PATH_OUTSIDE_ROOTS


# --- malformed input -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "Docs/a\0.txt",
        "\\\\server\\share\\x.txt",
        "//server/share/x.txt",
        "\\\\?\\C:\\x.txt",
        "\\\\.\\COM1",
        "Docs/a.txt:secret",  # NTFS alternate data stream
        "CON",
        "Docs/nul.txt",
        "Docs/CONIN$",
        "Docs/trailing.",
        "Docs/trailing ",
        "Docs/a?b.txt",
        "Docs/a*b.txt",
        "Docs/a<b",
    ],
)
def test_malformed_paths_are_invalid(guard: PathGuard, raw: str):
    for fn in (guard.resolve_read, guard.resolve_source, guard.resolve_destination):
        assert code(fn, raw) == P.PATH_INVALID


@windows_only
@pytest.mark.parametrize("raw", ["C:Docs\\a.txt", "\\Docs\\a.txt"])  # drive-relative, root-relative
def test_drive_and_root_relative_paths_are_invalid(guard: PathGuard, raw: str):
    assert code(guard.resolve_read, raw) == P.PATH_INVALID


@pytest.mark.parametrize("raw", ["Docs/..", "..", "Docs/sub/.."])
def test_source_and_destination_must_name_an_entry(guard: PathGuard, raw: str):
    # A path ending in ".." names a parent implicitly; mutations must name the entry itself.
    assert code(guard.resolve_source, raw) == P.PATH_INVALID
    assert code(guard.resolve_destination, raw) == P.PATH_INVALID


def test_invalid_name_in_missing_intermediate_folder(guard: PathGuard):
    assert code(guard.resolve_destination, "New./x.txt") == P.PATH_INVALID
    assert code(guard.resolve_destination, "AUX/x.txt") == P.PATH_INVALID


def test_pathlike_input_is_accepted(guard: PathGuard, tree):
    class Loc:
        def __fspath__(self) -> str:
            return str(tree["sandbox"] / "Docs" / "a.txt")

    assert guard.resolve_read(Loc()).rel == "Docs/a.txt"


# --- links and junctions -----------------------------------------------------------------------------


def test_symlink_leading_outside_is_rejected_for_reads(guard: PathGuard, tree):
    make_symlink(tree["sandbox"] / "evil.txt", tree["outside"] / "secret.txt")
    assert code(guard.resolve_read, "evil.txt") == P.PATH_OUTSIDE_ROOTS


def test_symlinked_folder_in_middle_of_path_leading_outside(guard: PathGuard, tree):
    make_symlink(tree["sandbox"] / "evil_dir", tree["outside"])
    assert code(guard.resolve_read, "evil_dir/secret.txt") == P.PATH_OUTSIDE_ROOTS
    assert code(guard.resolve_source, "evil_dir/secret.txt") == P.PATH_OUTSIDE_ROOTS
    assert code(guard.resolve_destination, "evil_dir/new.txt") == P.PATH_OUTSIDE_ROOTS


def test_symlink_as_source_is_refused_even_if_target_is_inside(guard: PathGuard, tree):
    make_symlink(tree["sandbox"] / "alias.txt", tree["sandbox"] / "Docs" / "a.txt")
    assert guard.resolve_read("alias.txt").rel == "Docs/a.txt"  # reading follows the link
    assert code(guard.resolve_source, "alias.txt") == P.SYMLINK_NOT_SUPPORTED  # mutating does not


def test_symlink_leaf_as_source_pointing_outside_is_refused(guard: PathGuard, tree):
    make_symlink(tree["sandbox"] / "evil.txt", tree["outside"] / "secret.txt")
    # The link itself sits inside the root, so containment passes; the link check must catch it.
    assert code(guard.resolve_source, "evil.txt") == P.SYMLINK_NOT_SUPPORTED


@windows_only
def test_junction_leading_outside(guard: PathGuard, tree):
    make_junction(tree["sandbox"] / "jdir", tree["outside"])
    assert code(guard.resolve_read, "jdir") == P.PATH_OUTSIDE_ROOTS
    assert code(guard.resolve_read, "jdir/secret.txt") == P.PATH_OUTSIDE_ROOTS
    assert code(guard.resolve_source, "jdir/secret.txt") == P.PATH_OUTSIDE_ROOTS
    assert code(guard.resolve_destination, "jdir/new.txt") == P.PATH_OUTSIDE_ROOTS
    assert code(guard.resolve_source, "jdir") == P.SYMLINK_NOT_SUPPORTED  # the junction itself


@windows_only
def test_junction_to_inside_folder_reads_but_cannot_be_moved(guard: PathGuard, tree):
    make_junction(tree["sandbox"] / "jdocs", tree["sandbox"] / "Docs")
    assert guard.resolve_read("jdocs/a.txt").rel == "Docs/a.txt"
    assert guard.resolve_source("jdocs/a.txt").rel == "Docs/a.txt"  # through it: acts on the real entry
    assert code(guard.resolve_source, "jdocs") == P.SYMLINK_NOT_SUPPORTED


def test_destination_that_is_an_existing_link_is_reported_not_followed(guard: PathGuard, tree):
    make_symlink(tree["sandbox"] / "evil.txt", tree["outside"] / "secret.txt")
    sp = guard.resolve_destination("evil.txt")
    assert sp.exists and same(sp.existing, tree["sandbox"] / "evil.txt") and not sp.is_dir


# --- root mutation -----------------------------------------------------------------------------------


@pytest.mark.parametrize("make", [lambda t: t["sandbox"], lambda t: ".", lambda t: "Docs/..", lambda t: "../sandbox"])
def test_root_cannot_be_a_source(guard: PathGuard, tree, make):
    with pytest.raises(PathError) as info:
        guard.resolve_source(make(tree))
    assert info.value.code in (P.PROTECTED_PATH, P.PATH_INVALID)


def test_root_spelled_as_dot_or_absolute_is_protected(guard: PathGuard, tree):
    assert code(guard.resolve_source, ".") == P.PROTECTED_PATH
    assert code(guard.resolve_source, tree["sandbox"]) == P.PROTECTED_PATH
    assert code(guard.resolve_source, "../sandbox") == P.PROTECTED_PATH


def test_root_cannot_be_a_destination(guard: PathGuard, tree):
    assert code(guard.resolve_destination, tree["sandbox"]) == P.PROTECTED_PATH
    assert code(guard.resolve_destination, tree["photos"]) == P.PROTECTED_PATH


@windows_only
def test_root_in_other_case_is_protected(guard: PathGuard, tree):
    assert code(guard.resolve_source, str(tree["sandbox"]).upper()) == P.PROTECTED_PATH


@windows_only
def test_root_reached_through_junction_cannot_be_mutated(guard: PathGuard, tree):
    make_junction(tree["sandbox"] / "Docs" / "back", tree["sandbox"])  # an alias of the root
    # Through the alias, entries resolve to their real location...
    assert guard.resolve_source("Docs/back/Empty").rel == "Empty"
    # ...but the alias itself is a link (refused), and the root cannot be named through it.
    assert code(guard.resolve_source, "Docs/back") == P.SYMLINK_NOT_SUPPORTED
    assert code(guard.resolve_source, "Docs/back/.") == P.SYMLINK_NOT_SUPPORTED
    assert code(guard.resolve_source, "Docs/back/..") == P.PATH_INVALID


# --- marker protection ---------------------------------------------------------------------------------


def test_marker_cannot_be_a_source(guard: PathGuard, tree):
    assert code(guard.resolve_source, P.MARKER_NAME) == P.PROTECTED_PATH
    assert code(guard.resolve_source, tree["sandbox"] / P.MARKER_NAME) == P.PROTECTED_PATH
    assert code(guard.resolve_source, f"Docs/../{P.MARKER_NAME}") == P.PROTECTED_PATH


def test_marker_cannot_be_a_destination(guard: PathGuard, tree):
    assert code(guard.resolve_destination, P.MARKER_NAME) == P.PROTECTED_PATH
    assert code(guard.resolve_destination, f"./Docs/../{P.MARKER_NAME}") == P.PROTECTED_PATH


def test_marker_path_stays_protected_after_marker_is_gone(guard: PathGuard, tree):
    (tree["sandbox"] / P.MARKER_NAME).unlink()  # e.g. deleted by hand
    assert code(guard.resolve_destination, P.MARKER_NAME) == P.PROTECTED_PATH


def test_marker_is_readable(guard: PathGuard):
    assert guard.resolve_read(P.MARKER_NAME).rel == P.MARKER_NAME


@windows_only
@pytest.mark.parametrize("spelling", [".VAULTKEEPER_SANDBOX", ".VaultKeeper_Sandbox"])
def test_marker_in_other_case_is_protected(guard: PathGuard, spelling: str):
    assert code(guard.resolve_source, spelling) == P.PROTECTED_PATH
    assert code(guard.resolve_destination, spelling) == P.PROTECTED_PATH


@windows_only
def test_marker_reached_through_junction_is_protected(guard: PathGuard, tree):
    make_junction(tree["sandbox"] / "Docs" / "back", tree["sandbox"])
    assert code(guard.resolve_source, f"Docs/back/{P.MARKER_NAME}") == P.PROTECTED_PATH
    assert code(guard.resolve_destination, f"Docs/back/{P.MARKER_NAME}") == P.PROTECTED_PATH


@windows_only
def test_marker_reached_through_short_8dot3_name_is_protected(guard: PathGuard, tree):
    result = subprocess.run(["cmd", "/c", "dir", "/x", "/a", str(tree["sandbox"])], capture_output=True, text=True)
    short = None
    for line in result.stdout.splitlines():
        parts = line.split()
        if parts and parts[-1] == P.MARKER_NAME and len(parts) >= 2 and "~" in parts[-2]:
            short = parts[-2]
    if short is None:
        pytest.skip("8.3 short names are disabled on this volume")
    assert code(guard.resolve_source, short) == P.PROTECTED_PATH
    assert code(guard.resolve_destination, short) == P.PROTECTED_PATH


def test_marker_in_a_subfolder_is_an_ordinary_file(guard: PathGuard, tree):
    (tree["sandbox"] / "Docs" / P.MARKER_NAME).write_text("not the real marker")
    assert guard.resolve_source(f"Docs/{P.MARKER_NAME}").rel == f"Docs/{P.MARKER_NAME}"


def test_marker_is_protected_in_every_root(guard: PathGuard, tree):
    assert code(guard.resolve_destination, tree["photos"] / P.MARKER_NAME) == P.PROTECTED_PATH


# --- trash protection ------------------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [".vaultkeeper_trash", ".vaultkeeper_trash/old.txt", ".vaultkeeper_trash/new/x.txt"])
def test_trash_is_protected_for_every_check(guard: PathGuard, raw: str):
    assert code(guard.resolve_destination, raw) == P.PROTECTED_PATH
    if "new" not in raw:
        assert code(guard.resolve_read, raw) == P.PROTECTED_PATH
        assert code(guard.resolve_source, raw) == P.PROTECTED_PATH


# --- independence of source and destination ---------------------------------------------------------------


def test_source_and_destination_are_checked_independently(guard: PathGuard, tree):
    assert guard.resolve_source("Docs/a.txt").exists  # a valid source...
    assert code(guard.resolve_destination, tree["outside"] / "a.txt") == P.PATH_OUTSIDE_ROOTS  # ...bad target
    assert guard.resolve_destination("Empty/a.txt").root == guard.default_root  # valid target...
    assert code(guard.resolve_source, tree["outside"] / "secret.txt") == P.PATH_OUTSIDE_ROOTS  # ...bad source


# --- correction pass: inspection fails closed ----------------------------------------------------------


def fail_on(monkeypatch: pytest.MonkeyPatch, func: str, name: str, exc: OSError) -> None:
    """Make os.lstat / os.stat / os.path.realpath raise `exc` for entries called `name` only.
    The guard fixture is built before this runs, so construction is unaffected."""
    module = os.path if func == "realpath" else os
    original = getattr(module, func)

    def fake(path, *args, **kwargs):
        if os.path.normcase(os.path.basename(os.fspath(path))) == os.path.normcase(name):
            raise exc
        return original(path, *args, **kwargs)

    monkeypatch.setattr(module, func, fake)


INSPECTION_ERRORS = [PermissionError(13, "Permission denied"), OSError(5, "Input/output error")]


@pytest.mark.parametrize("exc", INSPECTION_ERRORS)
def test_source_leaf_that_cannot_be_inspected_is_not_approved(guard: PathGuard, monkeypatch, exc):
    fail_on(monkeypatch, "lstat", "a.txt", exc)
    assert code(guard.resolve_source, "Docs/a.txt") == P.PATH_INACCESSIBLE


@pytest.mark.parametrize("exc", INSPECTION_ERRORS)
def test_source_ancestor_that_cannot_be_inspected_fails_closed(guard: PathGuard, monkeypatch, exc):
    fail_on(monkeypatch, "lstat", "Docs", exc)
    assert code(guard.resolve_source, "Docs/a.txt") == P.PATH_INACCESSIBLE


@pytest.mark.parametrize("exc", INSPECTION_ERRORS)
def test_read_that_cannot_be_inspected_fails_closed(guard: PathGuard, monkeypatch, exc):
    fail_on(monkeypatch, "lstat", "a.txt", exc)
    assert code(guard.resolve_read, "Docs/a.txt") == P.PATH_INACCESSIBLE


@pytest.mark.parametrize("exc", INSPECTION_ERRORS)
def test_destination_leaf_inspection_error_is_not_treated_as_missing(guard: PathGuard, monkeypatch, exc):
    fail_on(monkeypatch, "lstat", "new.txt", exc)
    assert code(guard.resolve_destination, "Docs/new.txt") == P.PATH_INACCESSIBLE


@pytest.mark.parametrize("exc", INSPECTION_ERRORS)
def test_destination_intermediate_inspection_error_is_not_treated_as_missing(guard: PathGuard, monkeypatch, exc):
    fail_on(monkeypatch, "lstat", "newdir", exc)
    assert code(guard.resolve_destination, "Docs/newdir/x.txt") == P.PATH_INACCESSIBLE


@pytest.mark.parametrize("exc", INSPECTION_ERRORS)
def test_unresolvable_entry_fails_closed_for_every_check(guard: PathGuard, monkeypatch, exc):
    fail_on(monkeypatch, "realpath", "a.txt", exc)
    assert code(guard.resolve_read, "Docs/a.txt") == P.PATH_INACCESSIBLE
    assert code(guard.resolve_source, "Docs/a.txt") == P.PATH_INACCESSIBLE
    assert code(guard.resolve_destination, "Docs/a.txt") == P.PATH_INACCESSIBLE  # existing entry


def test_unresolvable_parent_fails_closed(guard: PathGuard, monkeypatch):
    # Sources and destinations resolve the PARENT separately (the leaf is never followed).
    # Reads resolve the whole path in one strict call; that is covered by the a.txt test above.
    fail_on(monkeypatch, "realpath", "Docs", PermissionError(13, "Permission denied"))
    for fn in (guard.resolve_source, guard.resolve_destination):
        assert code(fn, "Docs/a.txt") == P.PATH_INACCESSIBLE


def test_parent_type_check_failure_fails_closed(guard: PathGuard, monkeypatch):
    fail_on(monkeypatch, "stat", "Docs", PermissionError(13, "Permission denied"))
    assert code(guard.resolve_destination, "Docs/new.txt") == P.PATH_INACCESSIBLE


def test_source_that_is_not_an_ordinary_entry_is_refused(guard: PathGuard, monkeypatch):
    original = os.lstat
    fifo = os.stat_result((stat_mod.S_IFIFO | 0o644, 0, 0, 1, 0, 0, 0, 0, 0, 0))

    def fake(path, *args, **kwargs):
        return fifo if os.path.basename(os.fspath(path)) == "a.txt" else original(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", fake)
    assert code(guard.resolve_source, "Docs/a.txt") == P.UNSUPPORTED_ENTRY


def test_known_cases_keep_their_codes(guard: PathGuard, tree):
    assert code(guard.resolve_source, "Docs/missing.txt") == P.NOT_FOUND
    assert code(guard.resolve_source, "Nope/missing.txt") == P.NOT_FOUND
    assert guard.resolve_source("Docs/a.txt").exists


@windows_only
def test_known_junction_source_still_refused(guard: PathGuard, tree):
    make_junction(tree["sandbox"] / "jdocs", tree["sandbox"] / "Docs")
    assert code(guard.resolve_source, "jdocs") == P.SYMLINK_NOT_SUPPORTED


# --- correction pass: a file in the middle of a destination path -------------------------------------


def test_destination_under_an_existing_file_is_rejected(guard: PathGuard):
    assert code(guard.resolve_destination, "Docs/a.txt/x.txt") == P.NOT_A_DIRECTORY


def test_destination_under_a_file_ancestor_with_more_missing_parts_is_rejected(guard: PathGuard):
    assert code(guard.resolve_destination, "Docs/a.txt/new/deeper/x.txt") == P.NOT_A_DIRECTORY


def test_missing_folders_below_an_existing_folder_are_still_accepted(guard: PathGuard, tree):
    sp = guard.resolve_destination("Docs/newdir/deeper/x.txt")
    assert same(sp.path, tree["sandbox"] / "Docs" / "newdir" / "deeper" / "x.txt") and not sp.exists


def test_source_and_read_under_a_file_are_not_found(guard: PathGuard):
    assert code(guard.resolve_source, "Docs/a.txt/x") == P.NOT_FOUND
    assert code(guard.resolve_read, "Docs/a.txt/x") == P.NOT_FOUND


def test_file_ancestor_outside_roots_reports_outside_not_file(guard: PathGuard, tree):
    # Containment is decided first, so nothing is revealed about paths outside the roots.
    assert code(guard.resolve_destination, tree["outside"] / "secret.txt" / "x.txt") == P.PATH_OUTSIDE_ROOTS


def test_dotdot_back_into_existing_folder_finds_existing_entry(guard: PathGuard, tree):
    sp = guard.resolve_destination("Docs/nope/../a.txt")
    assert sp.exists and same(sp.existing, tree["sandbox"] / "Docs" / "a.txt")


# --- correction pass: '..' after a directory link keeps the OS's meaning ---------------------------------
# Layout inside the allowed root:
#     real/inner/            ordinary folder
#     link -> real/inner     directory link (symlink on POSIX, junction on Windows)
#     real/target.txt        "physical"  <- what POSIX opens for link/../target.txt (parent of the TARGET)
#     target.txt             "lexical"   <- what Windows opens (Win32 collapses '..' before resolving)
# Each test also asks the OS itself which file the raw path names, so the guard is checked against
# real filesystem behavior, not against an assumption.


def _dotdot_layout(sandbox: Path) -> None:
    (sandbox / "real" / "inner").mkdir(parents=True)
    (sandbox / "real" / "target.txt").write_text("physical")
    (sandbox / "target.txt").write_text("lexical")


def _what_the_os_opens(sandbox: Path, raw: str) -> str:
    with open(os.path.join(str(sandbox), *raw.split("/")), encoding="utf-8") as f:  # no Python normalization
        return f.read()


def _assert_all_methods_follow_the_os(guard: PathGuard, sandbox: Path, expected: str) -> None:
    raw = "link/../target.txt"
    assert _what_the_os_opens(sandbox, raw) == expected  # the platform behaves as documented

    read = guard.resolve_read(raw)
    source = guard.resolve_source(raw)
    dest = guard.resolve_destination(raw)
    assert read.path.read_text() == expected
    assert source.path.read_text() == expected
    assert dest.exists and dest.existing.read_text() == expected
    assert same(read.path, source.path) and same(source.path, dest.path)


@pytest.mark.skipif(os.name == "nt", reason="POSIX semantics: Windows collapses '..' lexically")
def test_posix_dotdot_after_directory_symlink_follows_the_target(guard: PathGuard, tree):
    sandbox = tree["sandbox"]
    _dotdot_layout(sandbox)
    make_symlink(sandbox / "link", sandbox / "real" / "inner")
    _assert_all_methods_follow_the_os(guard, sandbox, "physical")
    # A new name through the same spelling lands next to the physical file, not the lexical one.
    assert same(guard.resolve_destination("link/../new.txt").path, sandbox / "real" / "new.txt")


@pytest.mark.skipif(os.name == "nt", reason="POSIX semantics: Windows collapses '..' lexically")
def test_posix_dotdot_after_an_existing_file_is_rejected(guard: PathGuard):
    # The kernel would fail (ENOTDIR); guessing a lexical meaning could select another file.
    for fn in (guard.resolve_read, guard.resolve_source, guard.resolve_destination):
        assert code(fn, "Docs/a.txt/../sub/b.txt") == P.PATH_INVALID


@windows_only
def test_windows_dotdot_after_junction_is_lexical_like_win32(guard: PathGuard, tree):
    sandbox = tree["sandbox"]
    _dotdot_layout(sandbox)
    make_junction(sandbox / "link", sandbox / "real" / "inner")
    _assert_all_methods_follow_the_os(guard, sandbox, "lexical")


def test_dotdot_cancelling_a_missing_component_is_unambiguous(guard: PathGuard, tree):
    # Nothing exists to follow, so 'New/..' cancels lexically on every OS.
    sp = guard.resolve_destination("Docs/New/../brand-new.txt")
    assert same(sp.path, tree["sandbox"] / "Docs" / "brand-new.txt") and not sp.exists
