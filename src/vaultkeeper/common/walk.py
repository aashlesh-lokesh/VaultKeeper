"""Shared pieces of a safe directory walk, used by File Ops search and by RAG discovery.

The policy they implement (DESIGN_NOTES D11): an approved folder does not vouch for its children, so
each child is inspected with its own lstat; links are never followed; a queued folder is revalidated
immediately before descent; and failures while walking are counted, not fatal. Callers decide what to
do with each entry.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from vaultkeeper.common.errors import VaultError
from vaultkeeper.common.paths import (
    NOT_FOUND,
    PATH_INACCESSIBLE,
    PROTECTED_PATH,
    PathGuard,
    is_link_stat,
    is_ordinary_stat,
)


def new_skipped() -> dict[str, int]:
    # protected: trash; links: symlinks/junctions not descended (search); other: devices, FIFOs,
    # unknown reparse points; unrepresentable: a name the tools could not accept back as the same
    # object (subtree skipped too); vanished: disappeared mid-walk; inaccessible: could not be
    # inspected or opened; changed: a queued folder was replaced before descent.
    return {
        "protected": 0,
        "links": 0,
        "other": 0,
        "unrepresentable": 0,
        "vanished": 0,
        "inaccessible": 0,
        "changed": 0,
    }


def identity(st: os.stat_result) -> tuple[int, int]:
    return (st.st_dev, st.st_ino)


def iter_names(folder: Path, shown: str, *, fatal: bool, skipped: dict[str, int]):
    """Yield child names one at a time (so callers can stop at their budget). A failure to open
    the requested folder is fatal; a subfolder that vanishes or is unreadable is skipped."""
    try:
        it = os.scandir(folder)
    except FileNotFoundError as exc:
        if fatal:
            raise VaultError(PATH_INACCESSIBLE, f"'{shown}' disappeared while being listed") from exc
        skipped["vanished"] += 1
        return
    except OSError as exc:
        if fatal:
            raise VaultError(PATH_INACCESSIBLE, f"cannot list '{shown}': {exc.strerror or exc}") from exc
        skipped["inaccessible"] += 1
        return
    with it:
        while True:
            try:
                entry = next(it)
            except StopIteration:
                return
            except OSError:
                skipped["inaccessible"] += 1
                return
            yield entry.name


def lstat_child(child: Path, skipped: dict[str, int]) -> os.stat_result | None:
    try:
        return os.lstat(child)
    except FileNotFoundError:
        skipped["vanished"] += 1
    except OSError:
        skipped["inaccessible"] += 1
    return None


def mark_visited(ident: tuple[int, int], visited: set[tuple[int, int]]) -> bool:
    """Record a directory's identity; False if it was already visited. Inode 0 means the
    filesystem gives no identity, in which case we rely on never following links."""
    if not ident[1]:
        return True
    if ident in visited:
        return False
    visited.add(ident)
    return True


def still_expected_folder(guard: PathGuard, folder: Path, expected: tuple[int, int], skipped: dict[str, int]) -> bool:
    """Revalidate a queued folder immediately before descending into it. Between queueing and
    descent it may have vanished, become unreadable, or been replaced (by a file, a link, a
    different folder, or because an ancestor became a link). This narrows, but cannot close,
    the window between a check and the following scandir (see D10's point-in-time limits)."""
    try:
        current = guard.resolve_read(str(folder))  # containment, trash, link resolution
    except VaultError as exc:
        bucket = {NOT_FOUND: "vanished", PATH_INACCESSIBLE: "inaccessible", PROTECTED_PATH: "protected"}
        skipped[bucket.get(exc.code, "changed")] += 1
        return False
    if os.path.normcase(str(current.path)) != os.path.normcase(str(folder)):
        skipped["changed"] += 1  # resolves somewhere else now (e.g. an ancestor became a link)
        return False
    st = lstat_child(folder, skipped)
    if st is None:
        return False
    if is_link_stat(st) or not is_ordinary_stat(st) or not stat.S_ISDIR(st.st_mode):
        skipped["changed"] += 1
        return False
    if expected[1] and identity(st) != expected:
        skipped["changed"] += 1  # same name, different folder
        return False
    return True
