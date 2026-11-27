"""SQLite transaction log for File Ops batches (standard-library sqlite3 only).

Nothing here touches the disk on import. A database file is created only by an explicit
TransactionLog.open(path) or TransactionLog.from_config(config); open(..., create=False) refuses
to create one. The MCP server opens it lazily, on the first valid propose_batch call (D14).

The log records what was PLANNED (a batch and its ordered operations) and what HAPPENED (status
changes, the actual destination, fingerprints, errors). SQLite keeps the log itself consistent:
every write is one transaction that fully commits or fully rolls back. Reversing filesystem
changes is the executor's job (steps 9-10); this module only records them.

Batch states and operation statuses, and which transitions are allowed, are defined once below
(BATCH_TRANSITIONS, OPERATION_TRANSITIONS) and enforced by compare-and-set updates.
"""

from __future__ import annotations

import functools
import json
import os
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from vaultkeeper.common.config import Config, is_within
from vaultkeeper.common.errors import INVALID_ARGUMENT, VaultError

SCHEMA_VERSION = 1
MAX_HISTORY_LIMIT = 1000

DEFAULT_BUSY_TIMEOUT_MS = 5000
# Enabling WAL under contention: up to 12 tries, waiting 0.02 s, 0.04 s, ... capped at 1 s
# (about 7 s in total) before giving up with DB_ERROR.
WAL_ATTEMPTS = 12
WAL_RETRY_INITIAL_DELAY = 0.02
WAL_RETRY_MAX_DELAY = 1.0

# Error codes
DB_NOT_FOUND = "DB_NOT_FOUND"
DB_INSIDE_ROOT = "DB_INSIDE_ROOT"
DB_SCHEMA_UNSUPPORTED = "DB_SCHEMA_UNSUPPORTED"
DB_ERROR = "DB_ERROR"
BATCH_NOT_FOUND = "BATCH_NOT_FOUND"
OPERATION_NOT_FOUND = "OPERATION_NOT_FOUND"
INVALID_TRANSITION = "INVALID_TRANSITION"

OPERATION_TYPES = ("mkdir", "move", "rename", "trash")

# Batch lifecycle. Terminal states map to an empty set.
BATCH_TRANSITIONS: dict[str, frozenset[str]] = {
    "proposed": frozenset({"executing", "expired", "stale"}),
    "executing": frozenset({"done", "failed", "rolled_back"}),
    "done": frozenset({"undoing"}),
    "undoing": frozenset({"undone", "partially_undone"}),
    "partially_undone": frozenset({"undoing"}),
    "failed": frozenset(),  # an op failed AND rollback was incomplete: needs manual attention
    "rolled_back": frozenset(),  # an op failed and every completed op was reversed
    "undone": frozenset(),
    "expired": frozenset(),
    "stale": frozenset(),
}

# Operation lifecycle.
OPERATION_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"in_progress"}),
    # in_progress -> pending: crash recovery found the filesystem change never happened.
    "in_progress": frozenset({"done", "failed", "pending"}),
    "done": frozenset({"rolled_back", "rollback_failed", "undone"}),
    "failed": frozenset(),
    "rolled_back": frozenset(),
    "rollback_failed": frozenset(),
    "undone": frozenset(),
}

_SCHEMA = f"""
CREATE TABLE batches (
    batch_id     TEXT PRIMARY KEY,
    state        TEXT NOT NULL CHECK (state IN ({", ".join(repr(s) for s in BATCH_TRANSITIONS)})),
    created_at   TEXT NOT NULL,
    expires_at   TEXT NOT NULL,
    executed_at  TEXT,
    finished_at  TEXT,
    undone_at    TEXT,
    op_count     INTEGER NOT NULL CHECK (op_count >= 1),
    summary      TEXT NOT NULL,
    error        TEXT
);
CREATE TABLE operations (
    op_id        TEXT PRIMARY KEY,
    batch_id     TEXT NOT NULL REFERENCES batches(batch_id) ON DELETE RESTRICT,
    seq          INTEGER NOT NULL CHECK (seq >= 1),
    op           TEXT NOT NULL CHECK (op IN ({", ".join(repr(o) for o in OPERATION_TYPES)})),
    src          TEXT,
    dst          TEXT NOT NULL,
    actual_dst   TEXT,
    src_fp       TEXT,
    result_fp    TEXT,
    status       TEXT NOT NULL CHECK (status IN ({", ".join(repr(s) for s in OPERATION_TRANSITIONS)})),
    error        TEXT,
    undo_error   TEXT,
    executed_at  TEXT,
    undone_at    TEXT,
    UNIQUE (batch_id, seq),
    CHECK ((op = 'mkdir' AND src IS NULL) OR (op <> 'mkdir' AND src IS NOT NULL))
);
CREATE INDEX idx_batches_created ON batches(created_at);
"""


def _schema_statements() -> list[str]:
    return [s.strip() for s in _SCHEMA.split(";") if s.strip()]


@functools.lru_cache(maxsize=1)
def _expected_schema() -> frozenset[tuple[str, str, str | None]]:
    """The exact (type, name, sql) rows a genuine v1 log has in sqlite_master, obtained by building
    the schema with the same statements in a throwaway in-memory database."""
    conn = sqlite3.connect(":memory:")
    try:
        for statement in _schema_statements():
            conn.execute(statement)
        rows = conn.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite\\_%' ESCAPE '\\'"
        ).fetchall()
    finally:
        conn.close()
    return frozenset(rows)


def _is_lock_error(exc: sqlite3.OperationalError) -> bool:
    text = str(exc).lower()
    return "locked" in text or "busy" in text


# ---------------------------------------------------------------------------------------------
# Records (immutable views of rows; JSON fingerprints are decoded to dicts)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NewOperation:
    """One planned operation. `dst` is the planned final target (for trash: the planned trash path)."""

    op: str
    dst: str
    src: str | None = None
    src_fp: dict[str, Any] | None = None  # fingerprint of the source when the batch was proposed


@dataclass(frozen=True)
class OperationRecord:
    op_id: str
    batch_id: str
    seq: int
    op: str
    src: str | None
    dst: str
    actual_dst: str | None  # where the entry really ended up (recorded by the executor)
    src_fp: dict[str, Any] | None
    result_fp: dict[str, Any] | None
    status: str
    error: str | None
    undo_error: str | None  # why the last undo attempt skipped this op (status stays "done")
    executed_at: str | None
    undone_at: str | None


@dataclass(frozen=True)
class BatchSummary:
    batch_id: str
    state: str
    created_at: str
    expires_at: str
    executed_at: str | None
    finished_at: str | None
    undone_at: str | None
    op_count: int
    summary: str
    error: str | None


@dataclass(frozen=True)
class BatchRecord(BatchSummary):
    operations: tuple[OperationRecord, ...] = ()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    """Fixed-width UTC ISO 8601 with microseconds, so text order == time order."""
    return moment.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _json_or_none(value: dict[str, Any] | None, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise VaultError(INVALID_ARGUMENT, f"{label} must be a dict or None")
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise VaultError(INVALID_ARGUMENT, f"{label} is not JSON-serializable: {exc}") from exc


def _decode(value: str | None) -> dict[str, Any] | None:
    return None if value is None else json.loads(value)


def _states(expected: str | Collection[str]) -> tuple[str, ...]:
    return (expected,) if isinstance(expected, str) else tuple(expected)


# ---------------------------------------------------------------------------------------------
# The log
# ---------------------------------------------------------------------------------------------


class TransactionLog:
    """One connection to one log file. Safe to share across threads (the MCP SDK runs sync tools on
    worker threads): every call holds a lock, and every write is a single SQLite transaction."""

    def __init__(
        self,
        connection: sqlite3.Connection,
        path: Path,
        *,
        clock: Callable[[], datetime] = _utc_now,
        token: Callable[[], str] = lambda: secrets.token_hex(2),
        sleep: Callable[[float], None] = time.sleep,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    ):
        self._conn = connection
        self.path = path
        self._clock = clock
        self._token = token
        self._sleep = sleep
        self._busy_timeout_ms = busy_timeout_ms
        self._lock = threading.RLock()
        self.journal_mode: str | None = None  # set by _initialize ("wal" once accepted)

    # -- opening -------------------------------------------------------------------------------

    @classmethod
    def open(
        cls,
        db_path: str | os.PathLike[str],
        *,
        create: bool = True,
        clock: Callable[[], datetime] = _utc_now,
        token: Callable[[], str] = lambda: secrets.token_hex(2),
        sleep: Callable[[float], None] = time.sleep,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
    ) -> TransactionLog:
        """Open (and with create=True, create) the log. This is the ONLY place a database file
        and its parent folder can come into existence. `sleep` and `busy_timeout_ms` exist so tests
        can drive lock contention deterministically."""
        path = Path(db_path)
        if path.is_dir():
            raise VaultError(INVALID_ARGUMENT, f"db_path '{path}' is a directory")
        exists = path.exists()
        if not exists and not create:
            raise VaultError(DB_NOT_FOUND, f"transaction log '{path}' does not exist")
        try:
            if not exists:
                path.parent.mkdir(parents=True, exist_ok=True)
            # isolation_level=None: no implicit transactions; we issue BEGIN/COMMIT ourselves.
            conn = sqlite3.connect(
                path, isolation_level=None, check_same_thread=False, timeout=busy_timeout_ms / 1000
            )
        except (OSError, sqlite3.Error) as exc:
            raise VaultError(DB_ERROR, f"cannot open transaction log '{path}': {exc}") from exc
        log = cls(conn, path, clock=clock, token=token, sleep=sleep, busy_timeout_ms=busy_timeout_ms)
        try:
            log._initialize()
        except BaseException:
            conn.close()
            raise
        return log

    @classmethod
    def from_config(cls, config: Config, *, create: bool = True, **kwargs: Any) -> TransactionLog:
        """Open config.db_path, re-checking NOW (after resolving links that may have appeared since
        the config was loaded) that it is outside every allowed root (D5, D8)."""
        db_real = Path(os.path.realpath(config.db_path))
        for root in config.allowed_roots:
            root_real = Path(os.path.realpath(root))
            if is_within(db_real, root_real):
                raise VaultError(
                    DB_INSIDE_ROOT,
                    f"transaction log '{config.db_path}' resolves inside allowed root '{root}'; refusing to open it",
                )
        return cls.open(config.db_path, create=create, **kwargs)

    def _initialize(self) -> None:
        """Validate (or create) the schema, THEN apply persistent settings.

        Order matters:
          1. Connection-local settings only (they change nothing in the file).
          2. Under the write lock (BEGIN IMMEDIATE), read user_version and decide: create the
             schema, accept it, or reject the file. Deciding under the lock means two first opens
             of a fresh file cannot both see "empty": the second waits, then sees version 1.
          3. Only for an ACCEPTED file, switch to WAL. journal_mode is stored in the file, so an
             unrelated database we refuse is left exactly as we found it.
        """
        with self._lock:
            try:
                self._conn.execute("PRAGMA foreign_keys = ON")  # connection-local
                self._conn.execute(f"PRAGMA busy_timeout = {int(self._busy_timeout_ms)}")  # connection-local
                with self._write():
                    version = self._conn.execute("PRAGMA user_version").fetchone()[0]
                    objects = self._user_schema()
                    if version == 0:
                        # Empty means NO user schema objects at all: tables, views, indexes, triggers.
                        if objects:
                            raise VaultError(
                                DB_SCHEMA_UNSUPPORTED,
                                f"'{self.path}' is not a VaultKeeper transaction log (it already contains schema objects)",
                            )
                        # One statement at a time inside our transaction (executescript would COMMIT first).
                        for statement in _schema_statements():
                            self._conn.execute(statement)
                        self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                    elif version == SCHEMA_VERSION:
                        # The version number alone proves nothing: the objects must be exactly ours.
                        if objects != _expected_schema():
                            raise VaultError(
                                DB_SCHEMA_UNSUPPORTED,
                                f"'{self.path}' claims schema version {version} but its schema is not the VaultKeeper log schema",
                            )
                    else:
                        raise VaultError(
                            DB_SCHEMA_UNSUPPORTED,
                            f"transaction log '{self.path}' has schema version {version}; this VaultKeeper supports {SCHEMA_VERSION}",
                        )
                # Accepted: now the persistent setting (cannot run inside a transaction), plus
                # durable commits for this connection.
                self.journal_mode = self._enable_wal()
                self._conn.execute("PRAGMA synchronous = FULL")
            except sqlite3.DatabaseError as exc:
                raise VaultError(DB_ERROR, f"'{self.path}' is not a usable SQLite database: {exc}") from exc

    def _user_schema(self) -> frozenset[tuple[str, str, str | None]]:
        """Every user-created schema object (type, name, CREATE sql), excluding SQLite's internal
        sqlite_* objects such as automatic indexes."""
        rows = self._conn.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite\\_%' ESCAPE '\\'"
        ).fetchall()
        return frozenset(rows)

    def _enable_wal(self) -> str:
        """Switch the accepted file to WAL, retrying a bounded number of times on lock contention.

        Changing the journal mode needs the database to itself. If another connection is inside a
        transaction (e.g. another process opening the same fresh log), SQLite either raises
        "database is locked" or returns the OLD mode unchanged. Both mean "try again shortly";
        anything else is a real error. After WAL_ATTEMPTS tries it gives up with DB_ERROR."""
        delay = WAL_RETRY_INITIAL_DELAY
        last = ""
        for attempt in range(1, WAL_ATTEMPTS + 1):
            try:
                mode = str(self._conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]).lower()
                if mode == "wal":
                    return mode
                last = f"journal mode stayed {mode!r}"
            except sqlite3.OperationalError as exc:
                if not _is_lock_error(exc):
                    raise
                last = str(exc)
            if attempt < WAL_ATTEMPTS:
                self._sleep(delay)
                delay = min(delay * 2, WAL_RETRY_MAX_DELAY)
        raise VaultError(DB_ERROR, f"could not enable WAL mode for '{self.path}' after {WAL_ATTEMPTS} attempts: {last}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> TransactionLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- transactions ----------------------------------------------------------------------------

    @contextmanager
    def _write(self) -> Iterator[None]:
        """One write transaction. BEGIN IMMEDIATE takes the write lock up front, so two processes
        cannot both read-then-write the same row (no lock upgrade deadlock). Any exception, in the
        block OR in COMMIT itself, rolls back whatever is still open, leaving the connection usable."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            self._rollback_if_open()
            raise

    @contextmanager
    def _read(self) -> Iterator[None]:
        """One read transaction: every SELECT inside sees the same snapshot (WAL mode), so a reader
        never mixes rows from before and after another connection's commit."""
        self._conn.execute("BEGIN DEFERRED")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            self._rollback_if_open()
            raise

    def _rollback_if_open(self) -> None:
        # A failed COMMIT (e.g. SQLITE_BUSY) can leave the transaction OPEN; a failed statement
        # inside the block usually does too. Either way: roll back if anything is still open.
        if self._conn.in_transaction:
            try:
                self._conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass  # nothing more we can do; the original error is the one worth reporting

    # -- writing a batch ---------------------------------------------------------------------------

    def create_batch(
        self,
        operations: Sequence[NewOperation],
        *,
        expires_at: datetime,
        summary: str,
    ) -> BatchRecord:
        """Insert a 'proposed' batch and all its operations (status 'pending', seq 1..n in the
        given order) in ONE transaction: either all of it is stored or none of it is."""
        ops = list(operations)
        self._check_operations(ops)  # fail before touching the database
        return self._insert_batch(lambda _batch_id: ops, lambda _created: expires_at, summary)

    def create_batch_for(
        self,
        build: Callable[[str], Sequence[NewOperation]],
        *,
        ttl: timedelta,
        summary: str,
    ) -> BatchRecord:
        """Like create_batch, for operations that depend on the batch id (the planned trash path
        contains it). `build(batch_id)` is called once per id attempt, so after a batch_id
        collision the operations are rebuilt for the new id. expires_at = created_at + ttl."""
        if not callable(build):
            raise VaultError(INVALID_ARGUMENT, "build must be callable")
        if not isinstance(ttl, timedelta) or ttl <= timedelta(0):
            raise VaultError(INVALID_ARGUMENT, "ttl must be a positive timedelta")
        return self._insert_batch(build, lambda created: created + ttl, summary)

    @staticmethod
    def _check_operations(ops: list[Any]) -> list[tuple[NewOperation, str | None]]:
        if not ops:
            raise VaultError(INVALID_ARGUMENT, "a batch needs at least one operation")
        for i, op in enumerate(ops, start=1):
            if not isinstance(op, NewOperation):
                raise VaultError(INVALID_ARGUMENT, f"operation {i} must be a NewOperation")
            if op.op not in OPERATION_TYPES:
                raise VaultError(INVALID_ARGUMENT, f"operation {i}: unknown op {op.op!r}")
        return [(op, _json_or_none(op.src_fp, f"operation {i} src_fp")) for i, op in enumerate(ops, start=1)]

    def _insert_batch(
        self,
        build: Callable[[str], Sequence[NewOperation]],
        expiry: Callable[[datetime], datetime],
        summary: str,
    ) -> BatchRecord:
        if not isinstance(summary, str):
            raise VaultError(INVALID_ARGUMENT, "summary must be a string")
        created = self._clock()
        try:
            expires_at = expiry(created)
        except (OverflowError, ValueError) as exc:  # e.g. created + an enormous ttl
            raise VaultError(INVALID_ARGUMENT, f"expiry is not a representable time: {exc}") from exc
        with self._lock:
            for _attempt in range(5):  # retry only on a batch_id collision
                batch_id = f"{created.astimezone(timezone.utc):%Y%m%d-%H%M%S}-{self._token()}"
                encoded = self._check_operations(list(build(batch_id)))
                try:
                    with self._write():
                        self._conn.execute(
                            "INSERT INTO batches (batch_id, state, created_at, expires_at, op_count, summary)"
                            " VALUES (?, 'proposed', ?, ?, ?, ?)",
                            (batch_id, _iso(created), _iso(expires_at), len(encoded), summary),
                        )
                        for seq, (op, src_fp) in enumerate(encoded, start=1):
                            self._conn.execute(
                                "INSERT INTO operations (op_id, batch_id, seq, op, src, dst, src_fp, status)"
                                " VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')",
                                (f"{batch_id}#{seq}", batch_id, seq, op.op, op.src, op.dst, src_fp),
                            )
                except sqlite3.IntegrityError as exc:
                    if "batches.batch_id" in str(exc):
                        continue  # same second, same random suffix: try another suffix
                    raise VaultError(DB_ERROR, f"batch rejected by the log; nothing was stored: {exc}") from exc
                except sqlite3.Error as exc:
                    raise VaultError(DB_ERROR, f"could not store batch; nothing was stored: {exc}") from exc
                stored = self.get_batch(batch_id)
                assert stored is not None  # just committed by this connection
                return stored
            raise VaultError(DB_ERROR, "could not generate a unique batch id")

    # -- recording outcomes --------------------------------------------------------------------------

    def set_batch_state(
        self,
        batch_id: str,
        expected: str | Collection[str],
        new_state: str,
        *,
        error: str | None = None,
    ) -> bool:
        """Compare-and-set the batch state. Returns False (and changes nothing) if the batch is not
        currently in `expected`, e.g. because another caller already moved it. Raises if the batch
        does not exist or the transition is not allowed by BATCH_TRANSITIONS."""
        allowed_from = _states(expected)
        for state in allowed_from:
            if new_state not in BATCH_TRANSITIONS.get(state, frozenset()):
                raise VaultError(INVALID_TRANSITION, f"batch state {state!r} -> {new_state!r} is not allowed")
        now = _iso(self._clock())
        stamp = {"executing": "executed_at", "done": "finished_at", "failed": "finished_at",
                 "rolled_back": "finished_at", "undone": "undone_at", "partially_undone": "undone_at"}.get(new_state)
        sets = ["state = ?", "error = ?"] + ([f"{stamp} = ?"] if stamp else [])
        params: list[Any] = [new_state, error] + ([now] if stamp else [])
        placeholders = ", ".join("?" for _ in allowed_from)
        with self._lock:
            try:
                with self._write():
                    if self._conn.execute("SELECT 1 FROM batches WHERE batch_id = ?", (batch_id,)).fetchone() is None:
                        raise VaultError(BATCH_NOT_FOUND, f"batch '{batch_id}' does not exist")
                    cursor = self._conn.execute(
                        f"UPDATE batches SET {', '.join(sets)} WHERE batch_id = ? AND state IN ({placeholders})",
                        (*params, batch_id, *allowed_from),
                    )
                    return cursor.rowcount == 1
            except sqlite3.Error as exc:
                raise VaultError(DB_ERROR, f"could not update batch '{batch_id}': {exc}") from exc

    def set_operation_status(
        self,
        op_id: str,
        expected: str | Collection[str],
        new_status: str,
        *,
        actual_dst: str | None = None,
        result_fp: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> bool:
        """Compare-and-set one operation's status, optionally recording where the entry actually
        ended up (`actual_dst`, e.g. the real trash path) and its fingerprint there (`result_fp`).
        Returns False if the operation is not currently in `expected`."""
        allowed_from = _states(expected)
        for status in allowed_from:
            if new_status not in OPERATION_TRANSITIONS.get(status, frozenset()):
                raise VaultError(INVALID_TRANSITION, f"operation status {status!r} -> {new_status!r} is not allowed")
        result_json = _json_or_none(result_fp, "result_fp")
        now = _iso(self._clock())
        sets = ["status = ?", "error = ?"]
        params: list[Any] = [new_status, error]
        if actual_dst is not None:
            sets.append("actual_dst = ?")
            params.append(actual_dst)
        if result_json is not None:
            sets.append("result_fp = ?")
            params.append(result_json)
        if new_status in ("done", "failed"):
            sets.append("executed_at = ?")
            params.append(now)
        if new_status == "undone":
            sets.append("undone_at = ?")
            params.append(now)
            sets.append("undo_error = NULL")  # an earlier skip reason no longer applies
        placeholders = ", ".join("?" for _ in allowed_from)
        with self._lock:
            try:
                with self._write():
                    if self._conn.execute("SELECT 1 FROM operations WHERE op_id = ?", (op_id,)).fetchone() is None:
                        raise VaultError(OPERATION_NOT_FOUND, f"operation '{op_id}' does not exist")
                    cursor = self._conn.execute(
                        f"UPDATE operations SET {', '.join(sets)} WHERE op_id = ? AND status IN ({placeholders})",
                        (*params, op_id, *allowed_from),
                    )
                    return cursor.rowcount == 1
            except sqlite3.Error as exc:
                raise VaultError(DB_ERROR, f"could not update operation '{op_id}': {exc}") from exc

    def now(self) -> datetime:
        """The log's clock (injectable in tests); the executor uses it for expiry decisions."""
        return self._clock()

    def start_execution(self, batch_id: str) -> str:
        """Claim a batch for execution in ONE write transaction, so the expiry decision and the
        claim cannot be separated by another caller or by time passing:

          'claimed'  it was 'proposed' and not expired: it is now 'executing' (executed_at stamped)
          'expired'  it was 'proposed' but past expires_at: it is now 'expired'
          <state>    it was not 'proposed' (e.g. another caller already claimed it): unchanged

        Raises BATCH_NOT_FOUND if there is no such batch. The clock is read AFTER BEGIN IMMEDIATE
        has the write lock: time spent waiting for another writer must count toward expiry."""
        with self._lock:
            try:
                with self._write():
                    now = _iso(self._clock())  # under the lock, not before waiting for it
                    row = self._conn.execute(
                        "SELECT state, expires_at FROM batches WHERE batch_id = ?", (batch_id,)
                    ).fetchone()
                    if row is None:
                        raise VaultError(BATCH_NOT_FOUND, f"batch '{batch_id}' does not exist")
                    state, expires_at = row
                    if state != "proposed":
                        return state
                    if expires_at <= now:  # fixed-width UTC ISO strings: text order == time order
                        self._conn.execute(
                            "UPDATE batches SET state = 'expired', error = ? WHERE batch_id = ? AND state = 'proposed'",
                            (f"expired at {expires_at} before execution started", batch_id),
                        )
                        return "expired"
                    self._conn.execute(
                        "UPDATE batches SET state = 'executing', executed_at = ?, error = NULL"
                        " WHERE batch_id = ? AND state = 'proposed'",
                        (now, batch_id),
                    )
                    return "claimed"
            except sqlite3.Error as exc:
                raise VaultError(DB_ERROR, f"could not claim batch '{batch_id}': {exc}") from exc

    def record_undo_skip(self, op_id: str, reason: str, *, actual_dst: str | None = None) -> None:
        """An undo attempt left this completed op in place (status stays 'done', so a later undo
        can retry it); remember why. `actual_dst` records a new location if the attempt moved the
        entry somewhere unplanned (a case-only rename stuck at its temporary name)."""
        with self._lock:
            try:
                with self._write():
                    if actual_dst is None:
                        cursor = self._conn.execute(
                            "UPDATE operations SET undo_error = ? WHERE op_id = ? AND status = 'done'", (reason, op_id)
                        )
                    else:
                        cursor = self._conn.execute(
                            "UPDATE operations SET undo_error = ?, actual_dst = ? WHERE op_id = ? AND status = 'done'",
                            (reason, actual_dst, op_id),
                        )
                    if cursor.rowcount != 1:
                        raise VaultError(OPERATION_NOT_FOUND, f"no completed operation '{op_id}'")
            except sqlite3.Error as exc:
                raise VaultError(DB_ERROR, f"could not update operation '{op_id}': {exc}") from exc

    # -- reading ---------------------------------------------------------------------------------------

    def get_batch(self, batch_id: str) -> BatchRecord | None:
        """The batch with its operations in execution order (seq ascending), or None. The batch row
        and its operation rows come from ONE read transaction, i.e. one consistent snapshot."""
        with self._lock:
            try:
                with self._read():
                    return self._get(batch_id)
            except sqlite3.Error as exc:
                raise VaultError(DB_ERROR, f"could not read batch '{batch_id}': {exc}") from exc

    def list_history(self, limit: int = 10) -> list[BatchSummary]:
        """Most recent batches first (by creation time, then insertion order), without operations.
        `limit` must be >= 1 and is capped at MAX_HISTORY_LIMIT."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise VaultError(INVALID_ARGUMENT, f"limit must be a whole number >= 1, got {limit!r}")
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_BATCH_COLUMNS} FROM batches ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (min(limit, MAX_HISTORY_LIMIT),),
            ).fetchall()
        return [BatchSummary(*row) for row in rows]

    def _get(self, batch_id: str) -> BatchRecord | None:
        """Read one batch and its operations. Callers run this inside _read() (or _write())."""
        batch = self._conn.execute(f"SELECT {_BATCH_COLUMNS} FROM batches WHERE batch_id = ?", (batch_id,)).fetchone()
        if batch is None:
            return None
        ops = self._conn.execute(
            f"SELECT {_OP_COLUMNS} FROM operations WHERE batch_id = ? ORDER BY seq ASC", (batch_id,)
        ).fetchall()
        operations = tuple(
            OperationRecord(
                op_id=r[0], batch_id=r[1], seq=r[2], op=r[3], src=r[4], dst=r[5], actual_dst=r[6],
                src_fp=_decode(r[7]), result_fp=_decode(r[8]), status=r[9], error=r[10],
                undo_error=r[11], executed_at=r[12], undone_at=r[13],
            )
            for r in ops
        )
        return BatchRecord(*batch, operations=operations)


_BATCH_COLUMNS = "batch_id, state, created_at, expires_at, executed_at, finished_at, undone_at, op_count, summary, error"
_OP_COLUMNS = (
    "op_id, batch_id, seq, op, src, dst, actual_dst, src_fp, result_fp, status, error, undo_error, executed_at, undone_at"
)


class LazyLog:
    """One shared TransactionLog for a server process, opened on first need.

    get(create=True)   open (creating the file if needed) - used by a VALID proposal
    get(create=False)  open only if the file already exists, else None - used by execution, so
                       executing an unknown batch never creates a database
    from_config re-checks at open time that the log is outside every allowed root (D5)."""

    def __init__(self, config: Config, opener: Callable[..., TransactionLog] | None = None):
        self._config = config
        self._opener = opener or (lambda create: TransactionLog.from_config(config, create=create))
        self._log: TransactionLog | None = None
        self._lock = threading.Lock()

    @property
    def opened(self) -> bool:
        return self._log is not None

    def get(self, create: bool = True) -> TransactionLog | None:
        with self._lock:
            if self._log is None:
                if not create and not Path(self._config.db_path).exists():
                    return None
                self._log = self._opener(create=create)
            return self._log

    def close(self) -> None:
        with self._lock:
            if self._log is not None:
                self._log.close()
                self._log = None
