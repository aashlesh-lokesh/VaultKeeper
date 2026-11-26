"""Read-only File Ops: list_directory, get_file_info, search_files, read_text_file.

Every method takes raw path strings, resolves them through PathGuard, and acts ONLY on the returned
canonical path. Results are plain JSON-ready dicts, so the MCP layer (step 6) can return them as-is.
Anticipated failures raise VaultError (PathError is a subclass) with a stable code.

Entry shape (identical in every result that describes a file or folder):
    {"name": str, "path": str (absolute, forward slashes), "rel": str (relative to its root),
     "type": "file" | "dir" | "link" | "other", "size": int | None (files only),
     "modified": str (ISO 8601, local time with UTC offset, whole seconds)}

Traversal policy (list_directory and search_files):
  - An approved directory does not vouch for its children: each child is inspected with its own
    lstat, and the trash folder is never listed or searched.
  - Symlinks and junctions are reported (list) or skipped (search) but NEVER descended into. Their
    targets may be outside the roots, and refusing to follow them makes cycles impossible. A
    (st_dev, st_ino) visited set is a second guard against cycles (e.g. bind mounts).
  - Entries that vanish or cannot be inspected while walking are counted in "skipped", not fatal.
    The requested directory itself being unreadable IS fatal (PATH_INACCESSIBLE).
"""

from __future__ import annotations

import codecs
import os
import stat
from datetime import datetime
from pathlib import Path
from typing import Any

from vaultkeeper.common.config import Config, folder_name_problem
from vaultkeeper.common.errors import INVALID_ARGUMENT, VaultError
from vaultkeeper.common.paths import (
    NOT_A_DIRECTORY,
    NOT_FOUND,
    PATH_INACCESSIBLE,
    PROTECTED_PATH,
    PathGuard,
    SafePath,
    is_link_stat,
    is_ordinary_stat,
)

NOT_A_FILE = "NOT_A_FILE"
NOT_TEXT = "NOT_TEXT"

# Bytes always examined for NUL when deciding "binary" (UTF-8 text never contains NUL).
BINARY_SNIFF_BYTES = 8192
# Largest single read() request; the read window itself may be far larger than any C size.
READ_CHUNK_BYTES = 1 << 20

# Indirection so tests can count how many bytes a read actually pulls from disk.
_open = open


# ---------------------------------------------------------------------------------------------
# Shared formatting
# ---------------------------------------------------------------------------------------------


def iso_time(timestamp: float) -> str:
    """Local time with UTC offset, whole seconds, e.g. '2025-03-14T10:15:32+05:30'."""
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="seconds")


def _display(path: Path) -> str:
    return path.as_posix()


def _type_of(st: os.stat_result) -> str:
    if is_link_stat(st):
        return "link"
    if not is_ordinary_stat(st):
        return "other"
    return "dir" if stat.S_ISDIR(st.st_mode) else "file"


def _entry(path: Path, root: Path, st: os.stat_result) -> dict[str, Any]:
    kind = _type_of(st)
    tail = str(path)[len(str(root)) :].lstrip("\\/")
    return {
        "name": path.name or str(path),
        "path": _display(path),
        "rel": tail.replace("\\", "/") if tail else ".",
        "type": kind,
        "size": st.st_size if kind == "file" else None,
        "modified": iso_time(st.st_mtime),
    }


def _new_skipped() -> dict[str, int]:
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


def _identity(st: os.stat_result) -> tuple[int, int]:
    return (st.st_dev, st.st_ino)


def _sort_key(item: tuple[str, os.stat_result | None]) -> tuple[int, str, str]:
    name, st = item
    is_dir = st is not None and not is_link_stat(st) and stat.S_ISDIR(st.st_mode)
    return (0 if is_dir else 1, name.casefold(), name)


# ---------------------------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------------------------


def _bad(message: str) -> VaultError:
    return VaultError(INVALID_ARGUMENT, message)


def _optional_size(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise _bad(f"{name} must be a whole number of bytes, got {value!r}")
    if value < 0:
        raise _bad(f"{name} must be >= 0, got {value}")
    return value


def _optional_time(name: str, value: Any) -> float | None:
    """ISO 8601 date or date-time. No offset (or a bare date) means LOCAL time; 'Z' means UTC."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _bad(f"{name} must be an ISO 8601 date or date-time string, got {value!r}")
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError as exc:
        raise _bad(f"{name} is not a valid ISO 8601 date or date-time: {value!r}") from exc
    if moment.tzinfo is None:
        moment = moment.astimezone()  # interpret as local time
    return moment.timestamp()


def _normalize_extensions(value: Any) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(e, str) for e in value):
        raise _bad("extensions must be a list of strings, e.g. [\"pdf\", \".jpg\"]")
    result = []
    for ext in value:
        ext = ext.strip().lower()
        if not ext.startswith("."):
            ext = "." + ext
        if ext == "." or any(c in ext for c in "/\\*?"):
            raise _bad(f"invalid extension {ext!r}; use plain suffixes like 'pdf' or '.tar.gz'")
        result.append(ext)
    if not result:
        raise _bad("extensions must not be empty; omit it to match every extension")
    return tuple(result)


# ---------------------------------------------------------------------------------------------
# The operations
# ---------------------------------------------------------------------------------------------


class ReadOnlyOps:
    def __init__(self, config: Config, guard: PathGuard | None = None):
        self.config = config
        self.limits = config.limits
        self.guard = guard or PathGuard.from_config(config)

    # -- list_directory --------------------------------------------------------------------

    def list_directory(self, path: str = "") -> dict[str, Any]:
        """Immediate children of a directory, folders first, then by name (case-insensitive)."""
        folder = self._resolve_dir(path)
        limit = self.limits.max_list_entries
        skipped = _new_skipped()
        collected: list[tuple[str, os.stat_result | None]] = []
        truncated = False
        for name in self._iter_names(folder.path, path, fatal=True, skipped=skipped):
            child = folder.path / name
            if self.guard.in_trash(child):
                skipped["protected"] += 1
                continue
            if folder_name_problem(name):  # could not be passed back to the tools as the same object
                skipped["unrepresentable"] += 1
                continue
            st = self._lstat_child(child, skipped)
            if st is None:
                continue
            if len(collected) == limit:  # one more real entry exists beyond the cap
                truncated = True
                break
            collected.append((name, st))

        entries = [_entry(folder.path / name, folder.root, st) for name, st in sorted(collected, key=_sort_key)]
        return {
            "path": _display(folder.path),
            "rel": folder.rel,
            "entries": entries,
            "returned": len(entries),
            "truncated": truncated,
            "limit": limit,
            "skipped": skipped,
        }

    # -- get_file_info ---------------------------------------------------------------------

    def get_file_info(self, path: str) -> dict[str, Any]:
        """Metadata of the entry a path resolves to (links are followed; the target must be inside a root)."""
        target = self.guard.resolve_read(self._require_str("path", path))
        return _entry(target.path, target.root, self._stat(target))

    # -- search_files ----------------------------------------------------------------------

    def search_files(
        self,
        query: str = "",
        path: str | None = None,
        extensions: list[str] | None = None,
        modified_after: str | None = None,
        modified_before: str | None = None,
        min_size: int | None = None,
        max_size: int | None = None,
    ) -> dict[str, Any]:
        """Recursive name/metadata search below `path` (default: the first allowed root).

        Matching (all given filters must hold):
          query            case-insensitive substring of the entry NAME; "" matches every name
          extensions       name ends with one of them (case-insensitive; '.tar.gz' works); files only
          modified_after   mtime >= value   (inclusive)
          modified_before  mtime <  value   (exclusive), so [after, before) is a half-open window
          min_size         size >= value bytes (inclusive); files only
          max_size         size <= value bytes (inclusive); files only
        Folders can match query and date filters, but never extension or size filters.
        """
        if not isinstance(query, str):
            raise _bad(f"query must be a string, got {query!r}")
        needle = query.casefold()
        exts = _normalize_extensions(extensions)
        after = _optional_time("modified_after", modified_after)
        before = _optional_time("modified_before", modified_before)
        lo = _optional_size("min_size", min_size)
        hi = _optional_size("max_size", max_size)
        if lo is not None and hi is not None and lo > hi:
            raise _bad(f"min_size ({lo}) must be <= max_size ({hi})")
        if after is not None and before is not None and after >= before:
            raise _bad("modified_after must be earlier than modified_before (the window is [after, before))")
        files_only = exts is not None or lo is not None or hi is not None

        scope = self._resolve_dir(str(self.guard.default_root) if path is None else path)
        max_results = self.limits.max_search_results
        max_scanned = self.limits.max_search_scanned
        matches: list[dict[str, Any]] = []
        skipped = _new_skipped()
        scanned = 0
        stopped_by: str | None = None

        visited: set[tuple[int, int]] = set()
        scope_st = self._stat(scope)
        self._mark_visited(_identity(scope_st), visited)
        # Each queued folder carries the identity it had when it was found, so it can be
        # revalidated right before descent. The scope was just validated by resolve_read.
        stack: list[tuple[Path, tuple[int, int] | None]] = [(scope.path, None)]

        while stack and stopped_by is None:
            folder, expected = stack.pop()
            is_scope = expected is None
            if not is_scope and not self._still_expected_folder(folder, expected, skipped):
                continue
            subdirs: list[tuple[str, Path, tuple[int, int]]] = []
            for name in self._iter_names(folder, path or ".", fatal=is_scope, skipped=skipped):
                if scanned == max_scanned:  # another entry exists but the budget is spent
                    stopped_by = "max_search_scanned"
                    break
                scanned += 1
                child = folder / name
                if self.guard.in_trash(child):
                    skipped["protected"] += 1
                    continue
                if folder_name_problem(name):  # unrepresentable: skipped together with its subtree
                    skipped["unrepresentable"] += 1
                    continue
                st = self._lstat_child(child, skipped)
                if st is None:
                    continue
                if is_link_stat(st):
                    skipped["links"] += 1  # never followed: may lead outside, may form a cycle
                    continue
                if not is_ordinary_stat(st):
                    skipped["other"] += 1
                    continue
                is_dir = stat.S_ISDIR(st.st_mode)
                # Evaluated as soon as the entry is scanned: one match beyond the cap proves the
                # result set is truncated, so the walk stops right there.
                if self._matches(name, st, is_dir, needle, exts, after, before, lo, hi, files_only):
                    if len(matches) == max_results:
                        stopped_by = "max_search_results"
                        break
                    matches.append(_entry(child, scope.root, st))
                if is_dir:
                    subdirs.append((name, child, _identity(st)))
            if stopped_by is None:
                # Depth-first, alphabetical: push in reverse so the first name is popped first.
                for _name, child, ident in sorted(subdirs, key=lambda s: (s[0].casefold(), s[0]), reverse=True):
                    if self._mark_visited(ident, visited):
                        stack.append((child, ident))

        matches.sort(key=lambda e: (e["rel"].casefold(), e["rel"]))  # display order
        return {
            "path": _display(scope.path),
            "rel": scope.rel,
            "query": query,
            "matches": matches,
            "returned": len(matches),
            "scanned": scanned,
            "complete": stopped_by is None,
            "stopped_by": stopped_by,
            "limits": {"max_search_results": max_results, "max_search_scanned": max_scanned},
            "skipped": skipped,
        }

    @staticmethod
    def _matches(name, st, is_dir, needle, exts, after, before, lo, hi, files_only) -> bool:
        if needle and needle not in name.casefold():
            return False
        if is_dir and files_only:
            return False
        if exts is not None and not name.lower().endswith(exts):
            return False
        if after is not None and st.st_mtime < after:
            return False
        if before is not None and st.st_mtime >= before:
            return False
        if lo is not None and st.st_size < lo:
            return False
        if hi is not None and st.st_size > hi:
            return False
        return True

    # -- read_text_file --------------------------------------------------------------------

    def read_text_file(self, path: str, max_chars: int | None = None) -> dict[str, Any]:
        """Up to `max_chars` characters of a UTF-8 text file.

        - max_chars omitted -> read_default_chars; larger than read_max_chars -> clamped to it.
        - Reads at most max(4*(limit+1)+3, 8 KB) bytes, in chunks of <= 1 MiB, stopping early at
          end of file (so a huge limit on a tiny file reads only the tiny file). UTF-8 uses <= 4 bytes per character (plus a
          3-byte BOM), so that is always enough to know whether MORE than `limit` characters exist:
          truncated is exact, and a file of exactly `limit` characters is NOT truncated.
        - A NUL byte in what was read -> NOT_TEXT (binary, or UTF-16/32). A directory or anything
          that is not a regular file -> NOT_A_FILE.
        - Invalid UTF-8 is decoded with U+FFFD replacement characters, and "replaced_invalid_bytes"
          is true, so legacy-encoded text stays readable and the caller knows it is lossy.
        """
        limit = self._char_limit(max_chars)
        target = self.guard.resolve_read(self._require_str("path", path))
        st = self._stat(target)
        if not stat.S_ISREG(st.st_mode):
            raise VaultError(NOT_A_FILE, f"'{path}' is a folder or special file, not a regular file", path)

        # The window is an unbounded Python int (a valid config may allow 10**30 characters), so it
        # is never handed to read() or used to size a buffer. Bounded chunks are read until the file
        # ends or the window is full, so memory follows what the file actually contains.
        window = max(4 * (limit + 1) + 3, BINARY_SNIFF_BYTES)
        chunks: list[bytes] = []
        total = 0
        at_eof = False
        try:
            with _open(target.path, "rb") as f:
                while total < window:
                    chunk = f.read(min(window - total, READ_CHUNK_BYTES))
                    if not chunk:
                        at_eof = True
                        break
                    chunks.append(chunk)
                    total += len(chunk)
        except FileNotFoundError as exc:
            raise VaultError(PATH_INACCESSIBLE, f"'{path}' disappeared while being read", path) from exc
        except OSError as exc:
            raise VaultError(PATH_INACCESSIBLE, f"cannot read '{path}': {exc.strerror or exc}", path) from exc

        data = b"".join(chunks)
        if b"\0" in data:
            raise VaultError(NOT_TEXT, f"'{path}' looks binary (contains NUL bytes); only UTF-8 text can be read", path)
        text, replaced = _decode_utf8(data, final=at_eof)
        content = text[:limit]
        return {
            "path": _display(target.path),
            "rel": target.rel,
            "content": content,
            "chars": len(content),
            "truncated": len(text) > limit,
            "max_chars": limit,
            "size": st.st_size,
            "modified": iso_time(st.st_mtime),
            "encoding": "utf-8",
            "replaced_invalid_bytes": replaced,
        }

    def _char_limit(self, max_chars: Any) -> int:
        if max_chars is None:
            return self.limits.read_default_chars
        if isinstance(max_chars, bool) or not isinstance(max_chars, int):
            raise _bad(f"max_chars must be a whole number, got {max_chars!r}")
        if max_chars < 1:
            raise _bad(f"max_chars must be at least 1, got {max_chars}")
        return min(max_chars, self.limits.read_max_chars)

    # -- helpers -----------------------------------------------------------------------------

    @staticmethod
    def _require_str(name: str, value: Any) -> str:
        if not isinstance(value, str):
            raise _bad(f"{name} must be a string, got {value!r}")
        return value

    def _resolve_dir(self, path: Any) -> SafePath:
        raw = self._require_str("path", path)
        folder = self.guard.resolve_read(raw if raw.strip() else str(self.guard.default_root))
        if not folder.is_dir:
            raise VaultError(NOT_A_DIRECTORY, f"'{raw}' is a file, not a folder", raw)
        return folder

    @staticmethod
    def _stat(target: SafePath) -> os.stat_result:
        try:
            return os.stat(target.path)
        except OSError as exc:
            raise VaultError(PATH_INACCESSIBLE, f"cannot inspect '{target.rel}': {exc.strerror or exc}") from exc

    @staticmethod
    def _iter_names(folder: Path, shown: str, *, fatal: bool, skipped: dict[str, int]):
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

    @staticmethod
    def _lstat_child(child: Path, skipped: dict[str, int]) -> os.stat_result | None:
        try:
            return os.lstat(child)
        except FileNotFoundError:
            skipped["vanished"] += 1
        except OSError:
            skipped["inaccessible"] += 1
        return None

    @staticmethod
    def _mark_visited(ident: tuple[int, int], visited: set[tuple[int, int]]) -> bool:
        """Record a directory's identity; False if it was already visited. Inode 0 means the
        filesystem gives no identity, in which case we rely on never following links."""
        if not ident[1]:
            return True
        if ident in visited:
            return False
        visited.add(ident)
        return True

    def _still_expected_folder(self, folder: Path, expected: tuple[int, int], skipped: dict[str, int]) -> bool:
        """Revalidate a queued folder immediately before descending into it. Between queueing and
        descent it may have vanished, become unreadable, or been replaced (by a file, a link, a
        different folder, or because an ancestor became a link). This narrows, but cannot close,
        the window between a check and the following scandir (see D10's point-in-time limits)."""
        try:
            current = self.guard.resolve_read(str(folder))  # containment, trash, link resolution
        except VaultError as exc:
            bucket = {NOT_FOUND: "vanished", PATH_INACCESSIBLE: "inaccessible", PROTECTED_PATH: "protected"}
            skipped[bucket.get(exc.code, "changed")] += 1
            return False
        if os.path.normcase(str(current.path)) != os.path.normcase(str(folder)):
            skipped["changed"] += 1  # resolves somewhere else now (e.g. an ancestor became a link)
            return False
        st = self._lstat_child(folder, skipped)
        if st is None:
            return False
        if is_link_stat(st) or not is_ordinary_stat(st) or not stat.S_ISDIR(st.st_mode):
            skipped["changed"] += 1
            return False
        if expected[1] and _identity(st) != expected:
            skipped["changed"] += 1  # same name, different folder
            return False
        return True


def _decode_utf8(data: bytes, *, final: bool) -> tuple[str, bool]:
    """Decode UTF-8 (BOM stripped). Returns (text, replaced_invalid_bytes). When not at EOF, an
    incomplete multi-byte sequence at the end is held back rather than counted as invalid."""
    decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="strict")
    try:
        return decoder.decode(data, final=final), False
    except UnicodeDecodeError:
        decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="replace")
        return decoder.decode(data, final=final), True
