"""What RAG may read: the index scope, discovery of indexable files, and the verified open.

The scope is config.index_folders and is independent of allowed_roots: it has its own PathGuard, and
nothing here consults File Ops' guard. File Ops can therefore not touch a file merely because RAG
can read it, and the other way round.

Every check is made on the way in: excluded folders are pruned before descent and excluded files are
never inspected or opened; links, junctions, special entries and VaultKeeper trash are skipped; and
read_source() re-checks containment, exclusions, type, identity and version immediately before opening,
the last three again on the open handle, and the version once more after the last byte. "Version" is
filesystem metadata (size, mtime and, where comparable, ctime): a change visible there is refused,
but a write that leaves that metadata unchanged is not detected (DESIGN_NOTES D22, limitations).
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

from vaultkeeper.common.config import Config, folder_name_problem
from vaultkeeper.common.errors import VaultError
from vaultkeeper.common.exclude import ExclusionRules
from vaultkeeper.common.paths import (
    NOT_FOUND,
    PATH_INACCESSIBLE,
    PROTECTED_PATH,
    ROOT_UNAVAILABLE,
    PathError,
    PathGuard,
    SafePath,
    is_link_stat,
    is_ordinary_stat,
)
from vaultkeeper.common.walk import (
    identity,
    iter_names,
    lstat_child,
    mark_visited,
    new_skipped,
    still_expected_folder,
)

INDEX_DISABLED = "INDEX_DISABLED"
SOURCE_EXCLUDED = "SOURCE_EXCLUDED"
SOURCE_CHANGED = "SOURCE_CHANGED"
SOURCE_TOO_LARGE = "SOURCE_TOO_LARGE"

SUPPORTED_SUFFIXES = (".pdf", ".docx", ".md", ".txt")
READ_CHUNK_BYTES = 1 << 20

# O_NOFOLLOW/O_NONBLOCK (POSIX): never open through a link, never block on a FIFO swapped in.
_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
# Indirection so tests can see which files are opened, and act between two reads.
_os_open = os.open
_os_read = os.read


@dataclass(frozen=True)
class SourceFile:
    """A file discovery found. A point-in-time answer: read_source() re-checks everything."""

    path: Path  # canonical absolute path
    root: Path  # the index folder containing it
    rel: str  # POSIX-style, relative to root (for display)
    size: int
    mtime_ns: int
    ctime_ns: int  # POSIX change time; 0 on Windows, see _source_file
    ident: tuple[int, int]  # (st_dev, st_ino)


@dataclass(frozen=True)
class Discovery:
    files: tuple[SourceFile, ...]  # sorted by index folder, then rel
    scanned: int
    stopped_by: str | None  # None | "max_files" | "max_scanned_entries"
    # False if anything that might have held indexable files was not seen. A file missing from an
    # incomplete discovery must NOT be treated as deleted.
    complete: bool
    skipped: dict[str, int]


class IndexScope:
    def __init__(self, config: Config):
        if not config.index_folders:
            raise VaultError(INDEX_DISABLED, "indexing is disabled: no index_folders are configured")
        self.settings = config.rag
        self.guard = PathGuard(config.index_folders, trash_dir_name=config.trash_dir_name)
        # load_config() already resolved each folder, so it must still resolve to itself. Otherwise it, or
        # a folder above it, was replaced by a link since, and PathGuard has just followed that link.
        for configured, actual in zip(config.index_folders, self.guard.roots, strict=True):
            if os.path.normcase(str(actual)) != os.path.normcase(str(configured)):
                raise PathError(
                    ROOT_UNAVAILABLE,
                    f"index folder '{configured}' now resolves somewhere else; reload the config if that is intended",
                    str(configured),
                )
        self._rules = ExclusionRules(config.index_exclude)
        self._trash_name = config.trash_dir_name.casefold()

    def is_excluded(self, rel: str) -> bool:
        return self._rules.matches(rel)

    def in_trash(self, rel: str) -> bool:
        """By name at any depth: an index folder may contain an allowed root, which has its own trash."""
        return any(part.casefold() == self._trash_name for part in rel.split("/"))


def _rel(path: Path, root: Path) -> str:
    return str(path)[len(str(root)) :].lstrip("\\/").replace("\\", "/")


def _source_file(path: Path, root: Path, rel: str, st: os.stat_result) -> SourceFile:
    """`st` is the lstat of `path`. On Windows lstat's ctime is the creation time while fstat's is the
    change time, so the two cannot be compared and ctime is left out there."""
    ctime_ns = 0 if os.name == "nt" else st.st_ctime_ns
    return SourceFile(path, root, rel, st.st_size, st.st_mtime_ns, ctime_ns, identity(st))


def _require_still_root(guard: PathGuard, root: Path, visited: set[tuple[int, int]]) -> None:
    """The index folder itself may have been replaced (e.g. by a junction) since the scope was built.
    A bad index folder fails the whole discovery: a partial result could look like deleted files."""
    safe = guard.resolve_read(str(root))  # raises if it resolves outside the scope now
    if os.path.normcase(str(safe.path)) != os.path.normcase(str(root)) or not safe.is_dir:
        raise VaultError(SOURCE_CHANGED, f"index folder '{root}' was replaced", str(root))
    try:
        mark_visited(identity(os.lstat(root)), visited)
    except OSError as exc:
        raise _inaccessible(str(root), str(root), exc) from exc


def discover(scope: IndexScope) -> Discovery:
    """Find every indexable file below the index folders, within the configured budgets."""
    settings = scope.settings
    skipped = new_skipped() | {"excluded": 0, "unsupported": 0}
    files: list[SourceFile] = []
    visited: set[tuple[int, int]] = set()
    scanned = 0
    stopped_by: str | None = None

    for root in scope.guard.roots:
        _require_still_root(scope.guard, root, visited)
        # Each queued folder carries the identity it had when found (None for the index folder).
        stack: list[tuple[Path, tuple[int, int] | None]] = [(root, None)]
        while stack and stopped_by is None:
            folder, expected = stack.pop()
            if expected is not None and not still_expected_folder(scope.guard, folder, expected, skipped):
                continue
            subdirs: list[tuple[Path, tuple[int, int]]] = []
            for name in iter_names(folder, str(root), fatal=expected is None, skipped=skipped):
                if scanned == settings.max_scanned_entries:
                    stopped_by = "max_scanned_entries"
                    break
                scanned += 1
                child = folder / name
                rel = _rel(child, root)
                # Decided by name alone, before the entry is even inspected.
                if scope.in_trash(rel):
                    skipped["protected"] += 1
                    continue
                if scope.is_excluded(rel):
                    skipped["excluded"] += 1
                    continue
                if folder_name_problem(name):  # PathGuard could not resolve it back to the same object
                    skipped["unrepresentable"] += 1
                    continue
                st = lstat_child(child, skipped)
                if st is None:
                    continue
                if is_link_stat(st):
                    skipped["links"] += 1
                elif not is_ordinary_stat(st):
                    skipped["other"] += 1
                elif stat.S_ISDIR(st.st_mode):
                    subdirs.append((child, identity(st)))
                elif not name.lower().endswith(SUPPORTED_SUFFIXES):
                    skipped["unsupported"] += 1
                elif len(files) == settings.max_files:
                    stopped_by = "max_files"
                    break
                else:
                    files.append(_source_file(child, root, rel, st))
            for child, ident in sorted(subdirs, reverse=True):  # popped in alphabetical order
                if mark_visited(ident, visited):
                    stack.append((child, ident))
        if stopped_by is not None:
            break

    order = {root: i for i, root in enumerate(scope.guard.roots)}
    files.sort(key=lambda f: (order[f.root], f.rel.casefold(), f.rel))
    missed = skipped["vanished"] + skipped["inaccessible"] + skipped["changed"]
    return Discovery(tuple(files), scanned, stopped_by, stopped_by is None and missed == 0, skipped)


def _locate(scope: IndexScope, path: Path) -> tuple[SafePath, os.stat_result]:
    """Every check on a known path that needs no open: it must be in the index scope after resolving
    links, not trash, not excluded, and still be its own canonical path."""
    text = str(path)
    safe = scope.guard.resolve_read(text)
    if scope.in_trash(safe.rel):
        raise VaultError(PROTECTED_PATH, f"'{safe.rel}' is inside a VaultKeeper trash folder", text)
    if scope.is_excluded(safe.rel):
        raise VaultError(SOURCE_EXCLUDED, f"'{safe.rel}' is excluded from indexing", text)
    if os.path.normcase(str(safe.path)) != os.path.normcase(text):
        raise _changed(safe.rel, text)  # reached through a link now
    try:
        return safe, os.lstat(safe.path)
    except OSError as exc:
        raise _inaccessible(safe.rel, text, exc) from exc


def current_source(scope: IndexScope, path: Path) -> SourceFile:
    """What discovery would say about `path` right now, or VaultError if it would not return it."""
    safe, st = _locate(scope, path)
    if is_link_stat(st) or not is_ordinary_stat(st) or not stat.S_ISREG(st.st_mode):
        raise _changed(safe.rel, str(path))
    if not safe.path.name.lower().endswith(SUPPORTED_SUFFIXES):
        raise VaultError(SOURCE_EXCLUDED, f"'{safe.rel}' is not an indexable file type", str(path))
    return _source_file(safe.path, safe.root, safe.rel, st)


def read_source(scope: IndexScope, source: SourceFile) -> bytes:
    """The bytes of a discovered file, or VaultError. Nothing is opened unless every check passes."""
    text = str(source.path)
    safe, st = _locate(scope, source.path)
    _require_same_version(st, source, safe.rel)
    limit = scope.settings.max_file_bytes
    if st.st_size > limit:
        raise _too_large(safe.rel, text)
    try:
        fd = _os_open(safe.path, _OPEN_FLAGS)
        try:
            before = os.fstat(fd)
            _require_same_version(before, source, safe.rel)  # what was opened, not what was checked
            chunks: list[bytes] = []
            total = 0
            # Stops once the file proves longer than it was, so a growing file is not followed.
            while total <= before.st_size and (chunk := _os_read(fd, READ_CHUNK_BYTES)):
                total += len(chunk)
                chunks.append(chunk)
            # Both from fstat, so ctime is comparable on every OS.
            if total != before.st_size or _handle_version(os.fstat(fd)) != _handle_version(before):
                raise _changed(safe.rel, text)
        finally:
            os.close(fd)
    except OSError as exc:
        raise _inaccessible(safe.rel, text, exc) from exc
    return b"".join(chunks)


def _handle_version(st: os.stat_result) -> tuple[int, int, int]:
    return (st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _require_same_version(st: os.stat_result, source: SourceFile, rel: str) -> None:
    """Still the ordinary file that was discovered, and not written to since."""
    ordinary = is_ordinary_stat(st) and not is_link_stat(st) and stat.S_ISREG(st.st_mode)
    # Inode 0: the filesystem gives no identity, so type and path are all there is to compare.
    if not ordinary or (source.ident[1] and identity(st) != source.ident):
        raise _changed(rel, str(source.path))
    unchanged = (st.st_size, st.st_mtime_ns) == (source.size, source.mtime_ns)
    if not unchanged or (os.name != "nt" and st.st_ctime_ns != source.ctime_ns):
        raise _changed(rel, str(source.path))


def _changed(rel: str, text: str) -> VaultError:
    return VaultError(SOURCE_CHANGED, f"'{rel}' was replaced or modified after it was discovered; discover it again", text)


def _too_large(rel: str, text: str) -> VaultError:
    return VaultError(SOURCE_TOO_LARGE, f"'{rel}' is larger than rag.max_file_bytes", text)


def _inaccessible(rel: str, text: str, exc: OSError) -> VaultError:
    if isinstance(exc, FileNotFoundError):
        return VaultError(NOT_FOUND, f"'{rel}' disappeared", text)
    return VaultError(PATH_INACCESSIBLE, f"cannot read '{rel}': {exc.strerror or exc}", text)
