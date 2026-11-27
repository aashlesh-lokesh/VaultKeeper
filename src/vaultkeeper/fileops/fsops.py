"""Filesystem primitives the executor relies on. None of them ever overwrites an existing entry.

rename_noreplace(src, dst)
    Windows   os.rename -> MoveFileExW without MOVEFILE_REPLACE_EXISTING (or COPY_ALLOWED): fails
              with FileExistsError if dst exists, and never copies across volumes.
    Linux     renameat2(..., RENAME_NOREPLACE): atomic, fails with EEXIST if dst exists. (Plain
              os.rename would silently REPLACE an existing file there.)
    macOS     renamex_np(..., RENAME_EXCL): the same guarantee.
    Otherwise (no such call, or the filesystem rejects the flag with EINVAL/ENOSYS/ENOTSUP) the
              rename is REFUSED with NoAtomicRename. There is deliberately no link()+unlink()
              fallback: if unlink() failed, both names would remain, a partial change the executor
              could not account for.

mkdir_new(path)
    os.mkdir without exist_ok: fails if anything exists at path, on every platform.

fingerprint(path)
    What an entry looks like, from lstat (links are never followed): type, mtime_ns, dev, ino,
    plus size for files, plus ctime_ns on POSIX. Proposals store it for each source; the executor
    compares it. ctime_ns (POSIX inode change time) matters because ext4 and friends REUSE a freed
    inode number at once: a file deleted and recreated with the same size, with its mtime copied
    back by utime(), keeps dev/ino/size/mtime, but the kernel sets a new ctime that utime() cannot
    forge. It is left out on Windows, where st_ctime is the creation time (which NTFS "tunneling"
    can carry over to a recreated file) and NTFS file IDs are not reused immediately.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import errno
import os
import stat
import sys
from pathlib import Path
from typing import Any

_AT_FDCWD = -100
_RENAME_NOREPLACE = 1  # linux/fs.h
_RENAME_EXCL = 0x00000004  # macOS sys/stdio.h


def _load_libc() -> Any:
    if os.name == "nt":
        return None
    try:
        return ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
    except OSError:
        return None


_LIBC = _load_libc()
_renameat2 = getattr(_LIBC, "renameat2", None) if _LIBC is not None and sys.platform.startswith("linux") else None
_renamex_np = getattr(_LIBC, "renamex_np", None) if _LIBC is not None and sys.platform == "darwin" else None
if _renameat2 is not None:
    _renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    _renameat2.restype = ctypes.c_int
if _renamex_np is not None:
    _renamex_np.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
    _renamex_np.restype = ctypes.c_int

# Which primitive this process uses (for logs, docs and tests).
NOREPLACE_PRIMITIVE: str | None
if os.name == "nt":
    NOREPLACE_PRIMITIVE = "MoveFileExW (os.rename)"
elif _renameat2 is not None:
    NOREPLACE_PRIMITIVE = "renameat2(RENAME_NOREPLACE)"
elif _renamex_np is not None:
    NOREPLACE_PRIMITIVE = "renamex_np(RENAME_EXCL)"
else:
    NOREPLACE_PRIMITIVE = None  # every rename is refused with NoAtomicRename


class NoAtomicRename(OSError):
    """No atomic no-overwrite rename is available for this path; nothing was changed."""

    def __init__(self, src: Path, dst: Path, detail: str):
        super().__init__(errno.ENOTSUP, f"no atomic no-overwrite rename is available ({detail}); nothing was changed", str(src), None, str(dst))

    def __str__(self) -> str:
        return str(self.strerror)


def _raise_errno(src: Path, dst: Path) -> None:
    code = ctypes.get_errno()
    raise OSError(code, os.strerror(code), str(src), None, str(dst))


def rename_noreplace(src: Path, dst: Path) -> None:
    """Move src to dst atomically, failing (FileExistsError) if anything exists at dst."""
    if os.name == "nt":
        os.rename(src, dst)  # MoveFileExW(src, dst, 0): refuses an existing dst
        return
    s, d = os.fsencode(src), os.fsencode(dst)
    if _renameat2 is not None:
        result = _renameat2(_AT_FDCWD, s, _AT_FDCWD, d, _RENAME_NOREPLACE)
    elif _renamex_np is not None:
        result = _renamex_np(s, d, _RENAME_EXCL)
    else:
        raise NoAtomicRename(src, dst, "this platform has neither renameat2 nor renamex_np")
    if result == 0:
        return
    code = ctypes.get_errno()
    if code in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP):
        raise NoAtomicRename(src, dst, f"the filesystem rejected the no-replace flag: {os.strerror(code)}")
    _raise_errno(src, dst)  # includes EEXIST: something is at dst


def mkdir_new(path: Path) -> None:
    """Create one folder; fails (FileExistsError) if anything exists there."""
    os.mkdir(path)


def fingerprint(path: Path) -> dict[str, Any]:
    st = os.lstat(path)
    is_dir = stat.S_ISDIR(st.st_mode)
    fp: dict[str, Any] = {"type": "dir" if is_dir else "file", "mtime_ns": st.st_mtime_ns, "dev": st.st_dev, "ino": st.st_ino}
    if not is_dir:
        fp["size"] = st.st_size
    if os.name != "nt":
        fp["ctime_ns"] = st.st_ctime_ns
    return fp


def same_identity(fp: dict[str, Any] | None, current: dict[str, Any]) -> bool:
    """The same entry (device, inode, type), regardless of content changes."""
    return fp is not None and all(fp.get(k) == current.get(k) for k in ("type", "dev", "ino"))
