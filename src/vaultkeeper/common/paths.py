"""PathGuard: the single place where user-supplied paths are turned into safe, canonical paths.

Every File Ops tool passes raw path strings through exactly one of three checks:

  resolve_read(p)         something to list, inspect or read. Links are followed all the way, and
                          the final target must be inside an allowed root. Roots themselves are fine.
  resolve_source(p)       something to rename / move / trash. The parent is resolved through links,
                          but the final component is not. It must be positively identified as an
                          ordinary file or folder: a symlink or junction is refused, so an operation
                          can never act on a link's target by accident.
  resolve_destination(p)  where something will be created or moved to. The existing ancestors
                          are resolved through links, the deepest one must be a folder, and the new
                          name keeps the caller's spelling (so a case-only rename survives).

Each returns a SafePath. Callers must act on SafePath.path, never on the original string, so what was
validated is exactly what gets touched.

Inspection fails closed. Only "this entry does not exist" counts as missing; any other failure to
inspect or resolve an entry (permission denied, I/O error, a link that cannot be resolved) raises
PATH_INACCESSIBLE instead of being treated as absent or as approved.

Relative paths are ALWAYS relative to the first allowed root (the "default root"), never the process
working directory. Other roots are addressed with absolute paths (or with relative paths that resolve
into them).

A check is a point-in-time answer. The filesystem can change between a check and an operation, so
the batch executor (step 9) must call these again immediately before each mutation.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from vaultkeeper.common.config import Config, folder_name_problem, is_within, path_string_problem
from vaultkeeper.common.errors import VaultError

# Written by scripts/make_sandbox.py at the sandbox root; --reset refuses to delete a folder without it.
MARKER_NAME = ".vaultkeeper_sandbox"

# Error codes (stable strings: tools put them in front of messages, tests match on them).
PATH_INVALID = "PATH_INVALID"
PATH_OUTSIDE_ROOTS = "PATH_OUTSIDE_ROOTS"
PROTECTED_PATH = "PROTECTED_PATH"
SYMLINK_NOT_SUPPORTED = "SYMLINK_NOT_SUPPORTED"
UNSUPPORTED_ENTRY = "UNSUPPORTED_ENTRY"  # exists, but is not an ordinary file or folder
NOT_FOUND = "NOT_FOUND"
NOT_A_DIRECTORY = "NOT_A_DIRECTORY"  # an existing component that should be a folder is a file
PATH_INACCESSIBLE = "PATH_INACCESSIBLE"  # could not be inspected or resolved: fail closed
ROOT_UNAVAILABLE = "ROOT_UNAVAILABLE"

_JUNCTION_TAG = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)


class PathError(VaultError):
    """A path failed validation. `code` is one of the constants above."""


@dataclass(frozen=True)
class SafePath:
    path: Path  # canonical absolute path; the ONLY thing a caller may act on
    root: Path  # the allowed root containing it
    rel: str  # POSIX-style path relative to root, "." for the root itself (for display)
    exists: bool
    is_dir: bool
    # Destinations only: the canonical path of whatever currently occupies that name, if anything.
    # It can differ from `path` in case (Windows is case-insensitive), e.g. notes.txt vs Notes.txt.
    existing: Path | None = None


@dataclass(frozen=True)
class _Resolved:
    """Result of resolving a path whose tail may not exist yet."""

    path: Path  # canonical existing prefix + missing tail, normalized
    missing: tuple[str, ...]  # components below the deepest existing ancestor ("" if all exist)
    prefix: Path  # canonical deepest existing ancestor
    prefix_is_dir: bool


def _key(path: Path) -> str:
    return os.path.normcase(str(path))


def is_link_stat(st: os.stat_result) -> bool:
    """Symlink, or Windows junction (mount-point reparse point)."""
    if stat.S_ISLNK(st.st_mode):
        return True
    return _JUNCTION_TAG is not None and getattr(st, "st_reparse_tag", 0) == _JUNCTION_TAG


def is_ordinary_stat(st: os.stat_result) -> bool:
    """A plain file or folder: not a link, device, FIFO, socket, or any other reparse point
    (e.g. a cloud placeholder), whose behavior we cannot vouch for."""
    if not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
        return False
    return getattr(st, "st_reparse_tag", 0) == 0


class PathGuard:
    def __init__(
        self,
        roots: Iterable[str | os.PathLike[str]],
        *,
        trash_dir_name: str = ".vaultkeeper_trash",
        marker_name: str = MARKER_NAME,
    ):
        resolved: list[Path] = []
        for root in roots:
            try:
                real = Path(os.path.realpath(root, strict=True))
                is_dir = stat.S_ISDIR(os.stat(real).st_mode)
            except (OSError, ValueError) as exc:
                raise PathError(ROOT_UNAVAILABLE, f"allowed root '{root}' does not exist or cannot be accessed: {exc}") from exc
            if not is_dir:
                raise PathError(ROOT_UNAVAILABLE, f"allowed root '{root}' is not a folder")
            resolved.append(real)
        if not resolved:
            raise PathError(ROOT_UNAVAILABLE, "at least one allowed root is required")
        for name in (trash_dir_name, marker_name):
            problem = folder_name_problem(name)
            if problem:
                raise ValueError(f"invalid reserved name '{name}': it {problem}")
        self._roots = tuple(resolved)
        self._trash_dir_name = trash_dir_name
        self._marker_name = marker_name

    @classmethod
    def from_config(cls, config: Config) -> PathGuard:
        return cls(config.allowed_roots, trash_dir_name=config.trash_dir_name)

    @property
    def roots(self) -> tuple[Path, ...]:
        return self._roots

    @property
    def default_root(self) -> Path:
        return self._roots[0]

    def trash_dir(self, root: Path) -> Path:
        return root / self._trash_dir_name

    # -- public checks -----------------------------------------------------------------------

    def resolve_read(self, raw: str | os.PathLike[str]) -> SafePath:
        """Existing path to list / inspect / read. Links are followed; the final target must be inside a root."""
        text, full = self._parse(raw)
        resolved = self._resolve(full, text)
        root = self._require_root(resolved.path, text)
        self._reject_trash(resolved.path, root, text)
        if resolved.missing:
            raise PathError(NOT_FOUND, f"'{text}' does not exist", text)
        st = self._stat(resolved.path, text)
        return self._safe(resolved.path, root, exists=True, is_dir=stat.S_ISDIR(st.st_mode))

    def resolve_source(self, raw: str | os.PathLike[str]) -> SafePath:
        """Existing entry to rename / move / trash. Approved only once its last component has been
        positively identified as an ordinary file or folder."""
        text, full = self._parse(raw)
        self._leaf(full, text)  # a trailing ".." is rejected: mutations must name the entry itself
        parent = self._resolve(full.parent, text)
        candidate = parent.path / full.name
        self._require_root(candidate, text)
        if parent.missing or not parent.prefix_is_dir:
            raise PathError(NOT_FOUND, f"'{text}' does not exist", text)
        st = self._lstat(candidate, text)
        if st is None:
            raise PathError(NOT_FOUND, f"'{text}' does not exist", text)
        if is_link_stat(st):
            raise PathError(
                SYMLINK_NOT_SUPPORTED,
                f"'{text}' is a symlink or junction; renaming, moving or trashing links is not supported",
                text,
            )
        if not is_ordinary_stat(st):
            raise PathError(UNSUPPORTED_ENTRY, f"'{text}' is not an ordinary file or folder", text)
        canonical = self._realpath(candidate, text)  # not a link: this only fixes case / 8.3 spelling
        root = self._require_root(canonical, text)
        self._reject_protected(canonical, root, text)
        return self._safe(canonical, root, exists=True, is_dir=stat.S_ISDIR(st.st_mode))

    def resolve_destination(self, raw: str | os.PathLike[str]) -> SafePath:
        """Path that will be created or moved to. It may or may not exist yet (conflicts are the
        caller's business), and missing parent folders are fine below an existing folder, but an
        existing parent that is a FILE is rejected."""
        text, full = self._parse(raw)
        self._leaf(full, text)  # a trailing ".." is rejected: mutations must name the entry itself
        parent = self._resolve(full.parent, text)
        candidate = parent.path / full.name
        root = self._require_root(candidate, text)
        self._reject_protected(candidate, root, text)
        if not parent.prefix_is_dir:
            raise PathError(
                NOT_A_DIRECTORY,
                f"'{text}': '{self._rel(parent.prefix, root)}' is a file, not a folder",
                text,
            )

        existing: Path | None = None
        is_dir = False
        if not parent.missing:  # the leaf can only exist if its parent does
            st = self._lstat(candidate, text)
            if st is not None:
                existing = candidate if is_link_stat(st) else self._realpath(candidate, text)
                # Check whatever actually sits there too (another case, an 8.3 short name), so no
                # alternative spelling can reach a protected path.
                self._reject_protected(existing, self._require_root(existing, text), text)
                is_dir = not is_link_stat(st) and stat.S_ISDIR(st.st_mode)
        return self._safe(candidate, root, exists=existing is not None, is_dir=is_dir, existing=existing)

    # -- filesystem inspection (fail closed) ------------------------------------------------------

    @staticmethod
    def _lstat(path: Path, text: str) -> os.stat_result | None:
        """lstat that returns None ONLY when the entry genuinely does not exist."""
        try:
            return os.lstat(path)
        except (FileNotFoundError, NotADirectoryError):
            # NotADirectoryError: a component above is a file (POSIX). The ancestor walk in
            # _resolve finds that file and reports it; here it simply means "no such entry".
            return None
        except OSError as exc:
            raise PathError(PATH_INACCESSIBLE, f"cannot inspect '{text}': {exc.strerror or exc}", text) from exc
        except ValueError as exc:
            raise PathError(PATH_INVALID, f"'{text}' is not a valid path: {exc}", text) from exc

    @staticmethod
    def _stat(path: Path, text: str) -> os.stat_result:
        try:
            return os.stat(path)
        except OSError as exc:
            raise PathError(PATH_INACCESSIBLE, f"cannot inspect '{text}': {exc.strerror or exc}", text) from exc

    @staticmethod
    def _realpath(path: Path, text: str) -> Path:
        """Strict realpath of an entry already known to exist. Any failure is an error, not a guess."""
        try:
            return Path(os.path.realpath(path, strict=True))
        except FileNotFoundError as exc:
            # lstat saw it, but it cannot be followed: a broken link, or it vanished meanwhile.
            raise PathError(NOT_FOUND, f"'{text}' cannot be resolved (broken link or removed): {exc}", text) from exc
        except OSError as exc:
            raise PathError(PATH_INACCESSIBLE, f"cannot resolve '{text}': {exc.strerror or exc}", text) from exc
        except ValueError as exc:
            raise PathError(PATH_INVALID, f"'{text}' is not a valid path: {exc}", text) from exc

    def _resolve(self, full: Path, text: str) -> _Resolved:
        r"""Resolve `full` with the SAME meaning the operating system gives it, failing closed.

        - Windows: the Win32 API collapses '.' and '..' lexically before the filesystem sees the
          path (open(r"jlink\..\x") opens the lexical x), so the path is normalized first.
        - POSIX: the kernel follows each component in order, so 'dirlink/..' is the parent of the
          link's TARGET. Components are therefore resolved one at a time, left to right:
            * an existing symlink/junction is followed (strict realpath) before the next component;
            * '..' after an existing folder goes to its real parent;
            * '..' right after a component that does not exist cancels that pending name; there is
              nothing to follow, so the meaning is unambiguous;
            * '..' after an existing FILE is ambiguous (the OS would fail), so it is rejected.

        Only "does not exist" makes a component pending; every other inspection failure raises."""
        if os.name == "nt":
            full = Path(os.path.normpath(full))
        current = Path(full.anchor)
        current_is_dir = True
        pending: list[str] = []  # components below `current` that do not exist (yet)
        for part in full.parts[1:]:
            if part == "..":
                if pending:
                    pending.pop()
                elif not current_is_dir:
                    raise PathError(PATH_INVALID, f"'{text}': '..' after the file '{current.name}' is ambiguous", text)
                else:
                    current = current.parent  # `current` holds no unresolved links: this is the real parent
                continue
            if pending or not current_is_dir:
                pending.append(part)
                continue
            nxt = current / part
            st = self._lstat(nxt, text)
            if st is None:
                pending.append(part)
            elif is_link_stat(st):
                current = self._realpath(nxt, text)  # follow NOW, before any later '..'
                current_is_dir = stat.S_ISDIR(self._stat(current, text).st_mode)
            else:
                current = nxt
                current_is_dir = stat.S_ISDIR(st.st_mode)
        prefix = self._realpath(current, text)  # canonical case / 8.3 spelling of the existing part
        prefix_is_dir = stat.S_ISDIR(self._stat(prefix, text).st_mode)
        path = prefix.joinpath(*pending) if pending else prefix
        return _Resolved(path=path, missing=tuple(pending), prefix=prefix, prefix_is_dir=prefix_is_dir)

    # -- helpers -------------------------------------------------------------------------------

    def _parse(self, raw: str | os.PathLike[str]) -> tuple[str, Path]:
        """String-level validation, then anchoring relative paths to the default root. The result
        is absolute but NOT normalized: callers need the original last component (e.g. '..')."""
        if isinstance(raw, os.PathLike):
            raw = os.fsdecode(os.fspath(raw))
        if not isinstance(raw, str) or not raw.strip():
            raise PathError(PATH_INVALID, "path must be a non-empty string", raw if isinstance(raw, str) else None)
        if raw.startswith(("\\\\", "//")):
            raise PathError(PATH_INVALID, f"'{raw}' is a UNC or device path; only local folders are allowed", raw)
        if os.name != "nt":
            # Backslash is never allowed inside a name (Windows rules apply everywhere), so treating
            # it as a separator on POSIX is unambiguous and makes "Docs\a.txt" mean the same everywhere.
            raw = raw.replace("\\", "/")
        problem = path_string_problem(raw)
        if problem:
            shown = raw.replace("\0", "\\0")  # outside the f-string: Python 3.11 compatibility
            raise PathError(PATH_INVALID, f"'{shown}' {problem}", raw)
        path = Path(raw)
        parts = path.parts[1:] if path.is_absolute() else path.parts
        for part in parts:
            if part in (".", ".."):
                continue
            problem = folder_name_problem(part)
            if problem:
                raise PathError(PATH_INVALID, f"'{raw}': the name '{part}' {problem}", raw)
        full = path if path.is_absolute() else self.default_root / path
        # A different drive can never be inside a root; say so without touching that drive at all
        # (an absent or unready drive could otherwise surface as an inspection error).
        if full.drive and all(_key(Path(full.drive)) != _key(Path(r.drive)) for r in self._roots):
            raise PathError(PATH_OUTSIDE_ROOTS, f"'{raw}' is outside the allowed folders", raw)
        return raw, full

    @staticmethod
    def _leaf(full: Path, text: str) -> str:
        leaf = full.name
        if leaf in ("", ".", ".."):
            raise PathError(PATH_INVALID, f"'{text}' must name a file or folder (it cannot end in '..')", text)
        return leaf

    def _root_of(self, path: Path) -> Path | None:
        for root in self._roots:
            if is_within(path, root):
                return root
        return None

    def _require_root(self, path: Path, text: str) -> Path:
        root = self._root_of(path)
        if root is None:
            raise PathError(PATH_OUTSIDE_ROOTS, f"'{text}' is outside the allowed folders", text)
        return root

    def in_trash(self, path: Path) -> bool:
        """True if `path` (canonical) is the trash folder of any root or anything inside it.
        Directory walks use this to keep protected entries out of their results."""
        return any(is_within(path, self.trash_dir(root)) for root in self._roots)

    def _reject_trash(self, path: Path, root: Path, text: str) -> None:
        if is_within(path, self.trash_dir(root)):
            raise PathError(PROTECTED_PATH, f"'{text}' is inside the VaultKeeper trash folder", text)

    def _reject_protected(self, path: Path, root: Path, text: str) -> None:
        """For sources and destinations: the root itself, the root's marker, and the trash."""
        key = _key(path)
        if key == _key(root):
            raise PathError(PROTECTED_PATH, f"'{text}' is an allowed root; roots cannot be renamed, moved or trashed", text)
        if key == _key(root / self._marker_name):
            raise PathError(PROTECTED_PATH, f"'{text}' is the sandbox marker file; it cannot be moved, renamed, trashed or replaced", text)
        self._reject_trash(path, root, text)

    @staticmethod
    def _rel(path: Path, root: Path) -> str:
        # normcase preserves length, so slicing the real string is safe even if the case differs.
        tail = str(path)[len(str(root)) :].lstrip("\\/")
        return tail.replace("\\", "/") if tail else "."

    @classmethod
    def _safe(cls, path: Path, root: Path, *, exists: bool, is_dir: bool, existing: Path | None = None) -> SafePath:
        return SafePath(path=path, root=root, rel=cls._rel(path, root), exists=exists, is_dir=is_dir, existing=existing)
