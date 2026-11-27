"""Record and compare a folder tree for the Phase 1 acceptance demo (D20).

    uv run python scripts/demo_snapshot.py record  <folder> <baseline.json>
    uv run python scripts/demo_snapshot.py compare <folder> <baseline.json>

`record` stores every entry (relative POSIX path and type; size and SHA-256 for files). Symlinks and
other reparse points (Windows junctions) are recorded as entries and NEVER followed or scanned
through. The baseline is written atomically as a new file (temporary file + os.replace), so a hard
link from the old baseline to any other file never changes that file. `compare` prints what was
added, removed or changed since the baseline and exits 0 only if the tree is identical, VaultKeeper's
trash included. The ONE allowed difference is an EMPTY, ORDINARY `.vaultkeeper_trash` folder that the
baseline didn't have: executing a batch that trashes something creates it, and undo restores the
entries but deliberately keeps the folder. Anything left inside the trash, or a trash that is a
link or junction, is a difference.

Exit codes: 0 identical (or recorded), 1 different, 2 usage error (no such ordinary folder, a root
that is a link or junction, baseline missing or not a file, or a baseline path inside the scanned
folder). Read-only for the scanned folder: it never changes it.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import tempfile
from pathlib import Path

TRASH = ".vaultkeeper_trash"


class UsageError(Exception):
    pass


_REPARSE = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def kind(path: Path) -> str:
    """'dir' and 'file' only for ORDINARY entries, from lstat (never following anything):
    'link' for a symlink, 'reparse' for any other reparse point (a Windows directory junction, or
    e.g. a OneDrive placeholder), 'other' for devices, sockets and so on. Path.rglob and
    Path.is_dir() follow junctions, which an earlier draft did."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        return "link"
    if getattr(st, "st_file_attributes", 0) & _REPARSE:
        return "reparse"
    if stat.S_ISDIR(st.st_mode):
        return "dir"
    if stat.S_ISREG(st.st_mode):
        return "file"
    return "other"


def _target(path: Path) -> str | None:
    try:
        return os.readlink(path)  # works for symlinks and, on Windows, for junctions
    except (OSError, ValueError):
        return None


def snapshot(folder: Path) -> dict[str, dict]:
    """Every entry below `folder`. Links and other reparse points are recorded as entries (with
    their target when readable) and are NEVER descended into."""
    entries: dict[str, dict] = {}
    pending = [folder]
    while pending:
        current = pending.pop()
        for name in sorted(os.listdir(current)):
            path = current / name
            rel = path.relative_to(folder).as_posix()
            what = kind(path)
            if what == "dir":
                entries[rel] = {"type": "dir"}
                pending.append(path)
            elif what == "file":
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                entries[rel] = {"type": "file", "size": os.lstat(path).st_size, "sha256": digest}
            elif what in ("link", "reparse"):
                entries[rel] = {"type": what, "target": _target(path)}
            else:
                entries[rel] = {"type": what}
    return dict(sorted(entries.items()))


def write_baseline(baseline: Path, text: str) -> None:
    """Write to a new temporary file next to the baseline, then os.replace() it onto the name. That
    replaces the directory ENTRY: if the old baseline was a hard link to a file inside the scanned
    tree (or anywhere else), that other file keeps its bytes. An earlier draft wrote through the
    existing file and overwrote the linked file."""
    fd, temp = tempfile.mkstemp(prefix=".demo_snapshot-", suffix=".tmp", dir=baseline.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(temp, baseline)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def differences(before: dict[str, dict], now: dict[str, dict]) -> tuple[list[str], list[str], list[str]]:
    """(added, removed, changed) over the WHOLE tree, trash included, except that an empty trash
    folder absent from the baseline is not counted as added."""
    added = sorted(set(now) - set(before))
    # Only an ORDINARY empty folder qualifies; a junction or link named like the trash never does.
    if TRASH in added and not any(k.startswith(TRASH + "/") for k in now) and now[TRASH] == {"type": "dir"}:
        added.remove(TRASH)
    removed = sorted(set(before) - set(now))
    changed = sorted(k for k in set(now) & set(before) if now[k] != before[k])
    return added, removed, changed


def _is_within(path: Path, folder: Path) -> bool:
    try:
        path.relative_to(folder)
        return True
    except ValueError:
        return False


def check_arguments(folder: Path, baseline: Path) -> None:
    try:
        root_kind = kind(folder)
    except OSError:
        root_kind = None
    if root_kind != "dir":
        # A missing root would otherwise snapshot as empty and "match" an empty baseline; a root that
        # is a link or junction would be scanned somewhere else.
        raise UsageError(f"{folder} is not an existing ordinary folder (not a link or junction)")
    if baseline.exists() and not baseline.is_file():
        raise UsageError(f"the baseline {baseline} exists and is not a file")
    if not baseline.parent.is_dir():
        raise UsageError(f"the baseline's folder {baseline.parent} does not exist")
    if _is_within(baseline.resolve(), folder.resolve()):
        # Writing it would change the very tree being recorded (and the next compare would see it).
        raise UsageError(f"the baseline {baseline} must be outside the folder being scanned ({folder})")


def run(argv: list[str]) -> int:
    if len(argv) != 3 or argv[0] not in ("record", "compare"):
        raise UsageError("usage: demo_snapshot.py record|compare <folder> <baseline.json>")
    command, folder, baseline = argv[0], Path(argv[1]), Path(argv[2])
    check_arguments(folder, baseline)  # before anything is read or written
    if command == "record":
        current = snapshot(folder)
        write_baseline(baseline, json.dumps(current, indent=1, ensure_ascii=False))
        files = sum(1 for v in current.values() if v["type"] == "file")
        print(f"recorded {files} files and {len(current) - files} folders/links from {folder} -> {baseline}")
        return 0
    if not baseline.is_file():
        raise UsageError(f"baseline {baseline} not found; run 'record' first")
    added, removed, changed = differences(json.loads(baseline.read_text(encoding="utf-8")), snapshot(folder))
    for label, items in (("added", added), ("removed", removed), ("changed", changed)):
        for item in items:
            print(f"{label}: {item}")
    if not (added or removed or changed):
        print("IDENTICAL to the baseline (trash included)")
        return 0
    print(f"DIFFERENT: {len(added)} added, {len(removed)} removed, {len(changed)} changed")
    return 1


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        return run(argv)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
