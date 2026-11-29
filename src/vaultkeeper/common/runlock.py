"""RunLock: proof that a run (batch execute, undo or recovery; RAG indexing) is LIVE.

A batch in state 'executing' could be a run in progress right now, or the leftover of a process
that died. The log alone cannot tell them apart. Every mutating run therefore holds an exclusive OS
lock on `<db file>.run.lock` (next to the database, outside every allowed root) for its whole
duration:

  Windows  msvcrt.locking(LK_NBLCK) on byte 0
  POSIX    fcntl.flock(LOCK_EX | LOCK_NB)

The OS releases the lock when the holding process exits, however it exits (crash, kill, power-off
of the process). So "state is executing AND the lock is free" can only mean "interrupted".

Within one process, OS locks are per handle, so a process-wide threading lock per lock path sits in
front: two executors in the same process (e.g. two MCP worker threads) also exclude each other.
The lock file is created on first use and never deleted (deleting lock files reintroduces races).
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from vaultkeeper.common.errors import VaultError

EXECUTOR_BUSY = "EXECUTOR_BUSY"
DEFAULT_TIMEOUT = 30.0  # seconds an execute/undo waits for another run to finish
_POLL = 0.05

_registry_lock = threading.Lock()
_thread_locks: dict[str, threading.Lock] = {}


def lock_path_for(db_path: Path) -> Path:
    return Path(f"{db_path}.run.lock")


def _thread_lock(path: Path) -> threading.Lock:
    key = os.path.normcase(os.path.abspath(path))
    with _registry_lock:
        return _thread_locks.setdefault(key, threading.Lock())


if os.name == "nt":
    import msvcrt

    def _try_lock(fd: int) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class RunLock:
    def __init__(self, path: Path, *, busy_code: str = EXECUTOR_BUSY, what: str = "batch run"):
        self.path = Path(path)
        self._busy_code = busy_code
        self._what = what
        self._threads = _thread_lock(self.path)

    @contextmanager
    def held(self, timeout: float | None = DEFAULT_TIMEOUT) -> Iterator[None]:
        """Hold the lock. timeout=None means: do not wait at all (recovery uses this)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        got_thread = self._threads.acquire(blocking=False) if timeout is None else self._threads.acquire(timeout=timeout)
        if not got_thread:
            raise VaultError(self._busy_code, f"another {self._what} is in progress in this process; try again when it has finished")
        try:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                while not _try_lock(fd):
                    if deadline is None or time.monotonic() >= deadline:
                        raise VaultError(self._busy_code, f"another process has a {self._what} in progress; try again when it has finished")
                    time.sleep(_POLL)
                try:
                    yield
                finally:
                    _unlock(fd)
            finally:
                os.close(fd)
        finally:
            self._threads.release()

    def is_free(self) -> bool:
        """True if nobody holds the lock at this instant (a snapshot; callers that act must hold it)."""
        try:
            with self.held(timeout=None):
                return True
        except VaultError:
            return False
