"""Tests for vaultkeeper.fileops.txlog. Every database lives under tmp_path."""

from __future__ import annotations

import os
import re
import sqlite3
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from vaultkeeper.common.config import Config
from vaultkeeper.common.errors import VaultError
from vaultkeeper.fileops import txlog as tx
from vaultkeeper.fileops.txlog import NewOperation, TransactionLog

BATCH_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")
UTC_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}\+00:00$")


class Clock:
    """Deterministic clock for tests."""

    def __init__(self, start: str = "2026-11-26T10:00:00+00:00"):
        self.now = datetime.fromisoformat(start)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float = 1) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "data" / "vk.db"


@pytest.fixture
def log(db_path: Path, clock: Clock):
    with TransactionLog.open(db_path, clock=clock) as log:
        yield log


def sample_ops() -> list[NewOperation]:
    return [
        NewOperation("mkdir", dst="D:/s/Images"),
        NewOperation("move", src="D:/s/a.jpg", dst="D:/s/Images/a.jpg", src_fp={"type": "file", "size": 3, "mtime_ns": 1}),
        NewOperation("trash", src="D:/s/old.txt", dst="D:/s/.vaultkeeper_trash/B/3/old.txt"),
        NewOperation("rename", src="D:/s/notes.txt", dst="D:/s/Notes.txt"),
    ]


def new_batch(log: TransactionLog, clock: Clock, ops=None, summary="1 mkdir, 1 move, 1 trash, 1 rename"):
    ops = sample_ops() if ops is None else ops  # not `ops or ...`: an empty list must stay empty
    return log.create_batch(ops, expires_at=clock.now + timedelta(minutes=15), summary=summary)


def code(fn, *args, **kwargs) -> str:
    with pytest.raises(VaultError) as info:
        fn(*args, **kwargs)
    return info.value.code


def raw_count(db_path: Path, table: str) -> int:
    with sqlite3.connect(db_path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# --- explicit initialization -------------------------------------------------------------------------


def test_importing_and_read_only_ops_create_no_database(tmp_path: Path):
    root = tmp_path / "sandbox"
    root.mkdir()
    db = tmp_path / "data" / "vk.db"
    config = Config(config_path=tmp_path / "c.yaml", allowed_roots=(root,), db_path=db)
    from vaultkeeper.fileops.readonly import ReadOnlyOps

    ReadOnlyOps(config).list_directory()
    assert not db.exists() and not db.parent.exists()


def test_building_the_mcp_server_creates_no_database(tmp_path: Path):
    pytest.importorskip("mcp", reason="the MCP SDK is not installed in this environment")
    from vaultkeeper.fileops.server import build_server

    root = tmp_path / "sandbox"
    root.mkdir()
    db = tmp_path / "data" / "vk.db"
    build_server(Config(config_path=tmp_path / "c.yaml", allowed_roots=(root,), db_path=db))
    assert not db.exists() and not db.parent.exists()


def test_open_without_create_refuses_a_missing_database(db_path: Path):
    assert code(TransactionLog.open, db_path, create=False) == tx.DB_NOT_FOUND
    assert not db_path.exists() and not db_path.parent.exists()


def test_fresh_initialization(db_path: Path, log: TransactionLog):
    assert db_path.is_file()
    conn = sqlite3.connect(db_path)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert tables == {"batches", "operations"}
    assert conn.execute("PRAGMA user_version").fetchone()[0] == tx.SCHEMA_VERSION
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    conn.close()
    assert log.list_history() == []


def test_reopening_keeps_records_and_schema(db_path: Path, clock: Clock):
    with TransactionLog.open(db_path, clock=clock) as first:
        created = new_batch(first, clock)
        first.set_batch_state(created.batch_id, "proposed", "executing")
        expected = first.get_batch(created.batch_id)
    with TransactionLog.open(db_path, create=False, clock=clock) as second:
        assert second.get_batch(created.batch_id) == expected
        assert [b.batch_id for b in second.list_history()] == [created.batch_id]


def test_records_survive_a_separate_process(db_path: Path, clock: Clock):
    with TransactionLog.open(db_path, clock=clock) as log:
        created = new_batch(log, clock)
    script = textwrap.dedent(
        f"""
        from vaultkeeper.fileops.txlog import TransactionLog
        with TransactionLog.open({str(db_path)!r}, create=False) as log:
            batch = log.get_batch({created.batch_id!r})
            print(batch.state, [o.seq for o in batch.operations])
        """
    )
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=os.environ.copy())
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "proposed [1, 2, 3, 4]"


def test_unsupported_schema_version_is_refused(db_path: Path, log: TransactionLog):
    log.close()
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA user_version = 99")
    assert code(TransactionLog.open, db_path) == tx.DB_SCHEMA_UNSUPPORTED


def test_foreign_sqlite_database_is_refused(tmp_path: Path):
    other = tmp_path / "other.db"
    with sqlite3.connect(other) as conn:
        conn.execute("CREATE TABLE notes (x TEXT)")
    assert code(TransactionLog.open, other) == tx.DB_SCHEMA_UNSUPPORTED


def test_non_database_file_is_refused(tmp_path: Path):
    junk = tmp_path / "junk.db"
    junk.write_text("this is not sqlite " * 100)
    assert code(TransactionLog.open, junk) == tx.DB_ERROR


def test_directory_as_db_path_is_refused(tmp_path: Path):
    assert code(TransactionLog.open, tmp_path) == "INVALID_ARGUMENT"


# --- database location rule ---------------------------------------------------------------------------


def _config(tmp_path: Path, root: Path, db: Path) -> Config:
    return Config(config_path=tmp_path / "c.yaml", allowed_roots=(root,), db_path=db)


def test_from_config_opens_a_database_outside_the_roots(tmp_path: Path):
    root = tmp_path / "sandbox"
    root.mkdir()
    with TransactionLog.from_config(_config(tmp_path, root, tmp_path / "data" / "vk.db")) as log:
        assert log.path.is_file()


def test_from_config_refuses_a_database_inside_a_root(tmp_path: Path):
    root = tmp_path / "sandbox"
    root.mkdir()
    db = root / "vk.db"
    assert code(TransactionLog.from_config, _config(tmp_path, root, db)) == tx.DB_INSIDE_ROOT
    assert not db.exists()


def test_from_config_refuses_a_database_reached_through_a_link_into_a_root(tmp_path: Path):
    root = tmp_path / "sandbox"
    root.mkdir()
    link = tmp_path / "data"
    if os.name == "nt":
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(root)], capture_output=True)
        if result.returncode != 0:
            pytest.skip("could not create a junction")
    else:
        os.symlink(root, link, target_is_directory=True)
    assert code(TransactionLog.from_config, _config(tmp_path, root, link / "vk.db")) == tx.DB_INSIDE_ROOT
    assert not (root / "vk.db").exists()


# --- writing a batch ----------------------------------------------------------------------------------


def test_create_batch_stores_everything_in_order(log: TransactionLog, clock: Clock):
    batch = new_batch(log, clock)
    assert BATCH_ID.match(batch.batch_id) and batch.batch_id.startswith("20261126-100000-")
    assert batch.state == "proposed" and batch.op_count == 4 and batch.summary.startswith("1 mkdir")
    assert UTC_ISO.match(batch.created_at) and batch.expires_at == "2026-11-26T10:15:00.000000+00:00"
    assert batch.executed_at is batch.finished_at is batch.undone_at is batch.error is None

    ops = batch.operations
    assert [o.seq for o in ops] == [1, 2, 3, 4]
    assert [o.op for o in ops] == ["mkdir", "move", "trash", "rename"]  # the order given
    assert [o.op_id for o in ops] == [f"{batch.batch_id}#{i}" for i in range(1, 5)]
    assert all(o.status == "pending" and o.actual_dst is None and o.result_fp is None for o in ops)
    assert ops[0].src is None and ops[1].src == "D:/s/a.jpg" and ops[1].dst == "D:/s/Images/a.jpg"
    assert ops[1].src_fp == {"type": "file", "size": 3, "mtime_ns": 1}
    assert log.get_batch(batch.batch_id) == batch


def test_operation_order_is_the_given_order_not_alphabetical(log: TransactionLog, clock: Clock):
    ops = [NewOperation("rename", src=f"D:/s/{n}", dst=f"D:/s/{n}2") for n in ("z", "a", "m")]
    batch = new_batch(log, clock, ops)
    assert [o.src for o in log.get_batch(batch.batch_id).operations] == ["D:/s/z", "D:/s/a", "D:/s/m"]


def test_batch_id_collision_is_retried(db_path: Path, clock: Clock):
    tokens = iter(["aaaa", "aaaa", "bbbb"])
    with TransactionLog.open(db_path, clock=clock, token=lambda: next(tokens)) as log:
        first = new_batch(log, clock)
        second = new_batch(log, clock)  # same second, same suffix on the first try
    assert first.batch_id.endswith("-aaaa") and second.batch_id.endswith("-bbbb")


def test_endless_collisions_give_up_cleanly(db_path: Path, clock: Clock):
    with TransactionLog.open(db_path, clock=clock, token=lambda: "aaaa") as log:
        new_batch(log, clock)
        assert code(new_batch, log, clock) == tx.DB_ERROR
        assert len(log.list_history()) == 1



def test_create_batch_for_builds_operations_for_the_generated_id(log: TransactionLog, clock: Clock):
    seen: list[str] = []

    def build(batch_id: str) -> list[NewOperation]:
        seen.append(batch_id)
        return [NewOperation("trash", src="D:/s/old.txt", dst=f"D:/s/.vaultkeeper_trash/{batch_id}/1/old.txt")]

    batch = log.create_batch_for(build, ttl=timedelta(minutes=7), summary="1 trash")
    assert seen == [batch.batch_id]
    assert batch.operations[0].dst == f"D:/s/.vaultkeeper_trash/{batch.batch_id}/1/old.txt"
    assert batch.created_at == "2026-11-26T10:00:00.000000+00:00"
    assert batch.expires_at == "2026-11-26T10:07:00.000000+00:00"  # created_at + ttl, same clock reading


def test_create_batch_for_rebuilds_after_an_id_collision(db_path: Path, clock: Clock):
    tokens = iter(["aaaa", "aaaa", "bbbb"])
    with TransactionLog.open(db_path, clock=clock, token=lambda: next(tokens)) as log:
        new_batch(log, clock)  # takes ...-aaaa
        seen: list[str] = []

        def build(batch_id: str) -> list[NewOperation]:
            seen.append(batch_id)
            return [NewOperation("mkdir", dst=f"D:/s/{batch_id}")]

        batch = log.create_batch_for(build, ttl=timedelta(minutes=1), summary="1 mkdir")
    assert [i[-4:] for i in seen] == ["aaaa", "bbbb"]  # rebuilt for the id that was actually stored
    assert batch.batch_id.endswith("-bbbb") and batch.operations[0].dst == f"D:/s/{batch.batch_id}"



def test_create_batch_for_rejects_an_unrepresentable_expiry(log: TransactionLog, db_path: Path):
    build = lambda _id: [NewOperation("mkdir", dst="D:/s/x")]  # noqa: E731
    assert code(log.create_batch_for, build, ttl=timedelta.max, summary="1 mkdir") == "INVALID_ARGUMENT"
    assert raw_count(db_path, "batches") == 0

@pytest.mark.parametrize(
    "build, ttl",
    [
        (lambda _id: [], timedelta(minutes=1)),
        (lambda _id: ["nope"], timedelta(minutes=1)),
        (lambda _id: [NewOperation("mkdir", dst="D:/s/x")], timedelta(0)),
        (lambda _id: [NewOperation("mkdir", dst="D:/s/x")], 15),
        ("not callable", timedelta(minutes=1)),
    ],
)
def test_create_batch_for_rejects_bad_input_without_writing(log: TransactionLog, db_path: Path, build, ttl):
    assert code(log.create_batch_for, build, ttl=ttl, summary="x") == "INVALID_ARGUMENT"
    assert raw_count(db_path, "batches") == 0 and raw_count(db_path, "operations") == 0

@pytest.mark.parametrize(
    "ops",
    [
        [],
        [NewOperation("delete", src="a", dst="b")],
        ["not an operation"],
        [NewOperation("move", src="a", dst="b", src_fp={"bad": object()})],
        [NewOperation("move", src="a", dst="b", src_fp={"nan": float("nan")})],
    ],
)
def test_invalid_batches_are_rejected_before_writing(log: TransactionLog, clock: Clock, db_path: Path, ops):
    assert code(new_batch, log, clock, ops) == "INVALID_ARGUMENT"
    assert raw_count(db_path, "batches") == 0 and raw_count(db_path, "operations") == 0


def test_failed_write_rolls_back_the_whole_batch(log: TransactionLog, clock: Clock, db_path: Path):
    ops = [
        NewOperation("move", src="D:/s/a", dst="D:/s/b"),  # valid: inserted first...
        NewOperation("mkdir", src="D:/s/x", dst="D:/s/y"),  # ...then the schema CHECK rejects this one
    ]
    assert code(new_batch, log, clock, ops) == tx.DB_ERROR
    assert log.list_history() == []
    assert raw_count(db_path, "batches") == 0 and raw_count(db_path, "operations") == 0
    assert new_batch(log, clock).state == "proposed"  # the log is still usable afterwards


class InterceptingConnection:
    """Wraps a real sqlite3 connection; `hook(real, sql, args)` decides what execute() does.
    Everything else (in_transaction, close, ...) is the real connection's."""

    def __init__(self, real: sqlite3.Connection, hook):
        self._real = real
        self._hook = hook

    def execute(self, sql, *args):
        return self._hook(self._real, sql, args)

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_failed_state_update_rolls_back(log: TransactionLog, clock: Clock, db_path: Path, monkeypatch):
    batch = new_batch(log, clock)

    def hook(real, sql, args):
        if sql.startswith("UPDATE batches"):
            real.execute(sql, *args)  # the write happens...
            raise sqlite3.OperationalError("disk I/O error")  # ...then the transaction fails
        return real.execute(sql, *args)

    monkeypatch.setattr(log, "_conn", InterceptingConnection(log._conn, hook))
    assert code(log.set_batch_state, batch.batch_id, "proposed", "executing") == tx.DB_ERROR
    monkeypatch.undo()
    assert log.get_batch(batch.batch_id).state == "proposed"  # rolled back, not half-applied


# --- correction pass: COMMIT is inside the error handling ---------------------------------------------


def _commit_fails_once():
    state = {"failed": False}

    def hook(real, sql, args):
        if sql == "COMMIT" and not state["failed"]:
            state["failed"] = True
            # Fail BEFORE committing, as SQLITE_BUSY at COMMIT does: the transaction stays open.
            raise sqlite3.OperationalError("database is locked")
        return real.execute(sql, *args)

    return hook


def test_commit_failure_rolls_back_the_batch_and_keeps_the_connection_usable(
    log: TransactionLog, clock: Clock, db_path: Path, monkeypatch
):
    real = log._conn
    monkeypatch.setattr(log, "_conn", InterceptingConnection(real, _commit_fails_once()))
    assert code(new_batch, log, clock) == tx.DB_ERROR
    assert real.in_transaction is False  # rolled back, not left hanging
    assert log.list_history() == []
    assert raw_count(db_path, "batches") == 0 and raw_count(db_path, "operations") == 0

    retried = new_batch(log, clock)  # the SAME connection can write again
    assert retried.state == "proposed" and [b.batch_id for b in log.list_history()] == [retried.batch_id]


def test_commit_failure_on_a_state_change_leaves_the_state_unchanged(log: TransactionLog, clock: Clock, monkeypatch):
    batch = new_batch(log, clock)
    real = log._conn
    monkeypatch.setattr(log, "_conn", InterceptingConnection(real, _commit_fails_once()))
    assert code(log.set_batch_state, batch.batch_id, "proposed", "executing") == tx.DB_ERROR
    assert real.in_transaction is False
    assert log.get_batch(batch.batch_id).state == "proposed"
    assert log.set_batch_state(batch.batch_id, "proposed", "executing") is True  # and it works afterwards


# --- correction pass: concurrent first opens ---------------------------------------------------------


def test_concurrent_first_opens_of_a_fresh_log_both_succeed(db_path: Path, monkeypatch):
    """Both callers are held at their first BEGIN IMMEDIATE until both have arrived, so they reach
    initialization together on an empty file. Deciding under the lock means the second one waits,
    then sees the schema the first one created, instead of rejecting it as a foreign database."""
    barrier = threading.Barrier(2, timeout=10)
    real_connect = sqlite3.connect

    def gated_connect(*args, **kwargs):
        state = {"gated": False}

        def hook(real, sql, sql_args):
            if sql == "BEGIN IMMEDIATE" and not state["gated"]:
                state["gated"] = True
                barrier.wait()
            return real.execute(sql, *sql_args)

        return InterceptingConnection(real_connect(*args, **kwargs), hook)

    monkeypatch.setattr(tx.sqlite3, "connect", gated_connect)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(TransactionLog.open, db_path) for _ in range(2)]
        logs = [f.result(timeout=30) for f in futures]
    monkeypatch.undo()
    try:
        assert all(isinstance(log, TransactionLog) for log in logs)
        logs[0].create_batch(sample_ops(), expires_at=datetime.now(timezone.utc), summary="s")
        assert len(logs[1].list_history()) == 1  # both see the same, single schema
    finally:
        for log in logs:
            log.close()
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == tx.SCHEMA_VERSION
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert tables == {"batches", "operations"}


# --- correction pass: validate before persistent settings ---------------------------------------------


def _foreign_db(path: Path, user_version: int = 0) -> None:
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE notes (x TEXT)")
        conn.execute("INSERT INTO notes VALUES ('keep me')")
        conn.execute(f"PRAGMA user_version = {user_version}")
        conn.commit()


def _state_of(path: Path) -> tuple:
    with closing(sqlite3.connect(path)) as conn:
        return (
            conn.execute("PRAGMA journal_mode").fetchone()[0],
            conn.execute("PRAGMA user_version").fetchone()[0],
            [r[0] for r in conn.execute("SELECT x FROM notes")],
        )


def _schema_snapshot(path: Path) -> tuple:
    """Journal mode, user_version and EVERY schema object, for 'left exactly as found' checks."""
    with closing(sqlite3.connect(path)) as conn:
        return (
            conn.execute("PRAGMA journal_mode").fetchone()[0],
            conn.execute("PRAGMA user_version").fetchone()[0],
            sorted(conn.execute("SELECT type, name, sql FROM sqlite_master").fetchall()),
        )


def _make_db(path: Path, statements: list[str], user_version: int) -> None:
    with closing(sqlite3.connect(path)) as conn:
        for statement in statements:
            conn.execute(statement)
        conn.execute(f"PRAGMA user_version = {user_version}")
        conn.commit()


@pytest.mark.parametrize(
    "statements, user_version",
    [
        # An unrelated database that merely claims our schema version.
        (["CREATE TABLE notes (x TEXT)", "INSERT INTO notes VALUES ('keep me')"], 1),
        # A version-0 database whose ONLY object is a view: not empty, so not ours to initialize.
        (["CREATE VIEW answer AS SELECT 42 AS value"], 0),
    ],
    ids=["unrelated-v1", "view-only-v0"],
)
def test_databases_that_are_not_our_log_are_refused_and_untouched(tmp_path: Path, statements, user_version):
    other = tmp_path / "other.db"
    _make_db(other, statements, user_version)
    before = _schema_snapshot(other)
    assert before[0] == "delete"
    assert code(TransactionLog.open, other) == tx.DB_SCHEMA_UNSUPPORTED
    assert _schema_snapshot(other) == before  # schema, version and journal mode all preserved
    assert not (tmp_path / "other.db-wal").exists()


def test_genuine_log_with_an_extra_object_is_refused(db_path: Path, clock: Clock):
    with TransactionLog.open(db_path, clock=clock) as log:
        new_batch(log, clock)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE VIEW recent AS SELECT batch_id FROM batches")
        conn.commit()
    assert code(TransactionLog.open, db_path) == tx.DB_SCHEMA_UNSUPPORTED


def test_genuine_log_missing_an_index_is_refused(db_path: Path, clock: Clock):
    TransactionLog.open(db_path, clock=clock).close()
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("DROP INDEX idx_batches_created")
        conn.commit()
    assert code(TransactionLog.open, db_path) == tx.DB_SCHEMA_UNSUPPORTED


# --- correction pass: WAL activation under contention -----------------------------------------------


def test_wal_activation_retries_while_another_opener_holds_the_schema_transaction(db_path: Path, monkeypatch):
    """Forced interleaving on a fresh file:
       A creates the schema and commits, then pauses right before enabling WAL;
       B starts its schema transaction (holding the write lock) and signals;
       A tries to enable WAL -> locked -> backs off (its sleep() is where we wait);
       B commits and signals; A retries and succeeds; B then enables WAL too."""
    a_at_wal, b_holding, a_backed_off, b_released = (threading.Event() for _ in range(4))
    sleeps: list[float] = []
    real_connect = sqlite3.connect

    def connect(*args, **kwargs):
        role = threading.current_thread().name
        state = {"wal": False, "begin": False, "commit": False}

        def hook(real, sql, sql_args):
            if role == "A" and sql == "PRAGMA journal_mode = WAL" and not state["wal"]:
                state["wal"] = True
                a_at_wal.set()
                assert b_holding.wait(10), "B never took the write lock"
            if role == "B" and sql == "BEGIN IMMEDIATE" and not state["begin"]:
                state["begin"] = True
                assert a_at_wal.wait(10), "A never reached WAL activation"
                result = real.execute(sql, *sql_args)
                b_holding.set()
                return result
            if role == "B" and sql == "COMMIT" and not state["commit"]:
                state["commit"] = True
                assert a_backed_off.wait(10), "A never hit contention"
                result = real.execute(sql, *sql_args)
                b_released.set()
                return result
            return real.execute(sql, *sql_args)

        return InterceptingConnection(real_connect(*args, **kwargs), hook)

    def a_sleep(delay: float) -> None:
        sleeps.append(delay)
        a_backed_off.set()
        assert b_released.wait(10), "B never released the write lock"

    monkeypatch.setattr(tx.sqlite3, "connect", connect)
    results: dict[str, object] = {}

    def run(role: str, **kwargs) -> None:
        try:
            results[role] = TransactionLog.open(db_path, busy_timeout_ms=100, **kwargs)
        except BaseException as exc:  # surfaced below
            results[role] = exc

    a = threading.Thread(target=run, name="A", args=("A",), kwargs={"sleep": a_sleep})
    b = threading.Thread(target=run, name="B", args=("B",))
    a.start()
    b.start()
    a.join(30)
    b.join(30)
    monkeypatch.undo()

    logs = [results.get("A"), results.get("B")]
    try:
        assert all(isinstance(log, TransactionLog) for log in logs), logs
        assert sleeps, "the WAL attempt never hit contention, so the retry path was not exercised"
        assert [log.journal_mode for log in logs] == ["wal", "wal"]
    finally:
        for log in logs:
            if isinstance(log, TransactionLog):
                log.close()
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_wal_activation_gives_up_after_bounded_attempts(db_path: Path, monkeypatch):
    TransactionLog.open(db_path).close()
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA journal_mode = DELETE")  # make the next open have to switch again
    real_connect = sqlite3.connect

    def connect(*args, **kwargs):
        def hook(real, sql, sql_args):
            if sql == "PRAGMA journal_mode = WAL":
                raise sqlite3.OperationalError("database is locked")
            return real.execute(sql, *sql_args)

        return InterceptingConnection(real_connect(*args, **kwargs), hook)

    sleeps: list[float] = []
    monkeypatch.setattr(tx.sqlite3, "connect", connect)
    assert code(TransactionLog.open, db_path, sleep=sleeps.append) == tx.DB_ERROR
    assert len(sleeps) == tx.WAL_ATTEMPTS - 1  # bounded: no sleep after the final attempt
    assert sleeps == sorted(sleeps) and max(sleeps) <= tx.WAL_RETRY_MAX_DELAY


def test_non_lock_errors_while_enabling_wal_are_not_retried(db_path: Path, monkeypatch):
    TransactionLog.open(db_path).close()
    real_connect = sqlite3.connect

    def connect(*args, **kwargs):
        def hook(real, sql, sql_args):
            if sql == "PRAGMA journal_mode = WAL":
                raise sqlite3.OperationalError("disk I/O error")
            return real.execute(sql, *sql_args)

        return InterceptingConnection(real_connect(*args, **kwargs), hook)

    sleeps: list[float] = []
    monkeypatch.setattr(tx.sqlite3, "connect", connect)
    assert code(TransactionLog.open, db_path, sleep=sleeps.append) == tx.DB_ERROR
    assert sleeps == []


@pytest.mark.parametrize("user_version, expected", [(0, tx.DB_SCHEMA_UNSUPPORTED), (99, tx.DB_SCHEMA_UNSUPPORTED)])
def test_rejected_database_keeps_its_journal_mode_and_contents(tmp_path: Path, user_version: int, expected: str):
    other = tmp_path / "other.db"
    _foreign_db(other, user_version)
    assert _state_of(other) == ("delete", user_version, ["keep me"])
    assert code(TransactionLog.open, other) == expected
    assert _state_of(other) == ("delete", user_version, ["keep me"])  # not switched to WAL, nothing added
    assert not (tmp_path / "other.db-wal").exists()


def test_accepted_log_is_switched_to_wal(db_path: Path, log: TransactionLog):
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


# --- correction pass: get_batch reads one snapshot -----------------------------------------------------


def test_get_batch_reads_batch_and_operations_from_one_snapshot(db_path: Path, clock: Clock, monkeypatch):
    with TransactionLog.open(db_path, clock=clock) as reader, TransactionLog.open(db_path, clock=clock) as writer:
        batch = new_batch(reader, clock)
        first_op = batch.operations[0].op_id
        fired: list[bool] = []

        class FirstRow:
            def __init__(self, row):
                self._row = row

            def fetchone(self):
                return self._row

        def hook(real, sql, args):
            cursor = real.execute(sql, *args)
            if not fired and sql.startswith("SELECT batch_id") and "FROM batches WHERE batch_id" in sql:
                fired.append(True)
                row = cursor.fetchone()  # the batch row is read: the snapshot is now fixed
                # Another connection commits BETWEEN the batch read and the operations read.
                writer.set_batch_state(batch.batch_id, "proposed", "executing")
                writer.set_operation_status(first_op, "pending", "in_progress")
                return FirstRow(row)
            return cursor

        monkeypatch.setattr(reader, "_conn", InterceptingConnection(reader._conn, hook))
        seen = reader.get_batch(batch.batch_id)
        assert fired  # the interleaving really happened
        # One snapshot: the batch and ALL its operations are from before the other commit.
        assert seen.state == "proposed"
        assert [o.status for o in seen.operations] == ["pending"] * 4

        monkeypatch.undo()
        now = reader.get_batch(batch.batch_id)  # a new read sees the committed change, consistently
        assert now.state == "executing" and now.operations[0].status == "in_progress"


# --- recording outcomes -------------------------------------------------------------------------------


def test_successful_execution_lifecycle(log: TransactionLog, clock: Clock):
    batch = new_batch(log, clock)
    clock.advance(5)
    assert log.set_batch_state(batch.batch_id, "proposed", "executing") is True
    for op in batch.operations:
        assert log.set_operation_status(op.op_id, "pending", "in_progress")
        actual = "D:/s/.vaultkeeper_trash/real/3/old.txt" if op.op == "trash" else op.dst
        assert log.set_operation_status(op.op_id, "in_progress", "done", actual_dst=actual, result_fp={"size": 3})
    assert log.set_batch_state(batch.batch_id, "executing", "done")

    stored = log.get_batch(batch.batch_id)
    assert stored.state == "done"
    assert stored.executed_at == stored.finished_at == "2026-11-26T10:00:05.000000+00:00"
    assert all(o.status == "done" and o.result_fp == {"size": 3} and o.executed_at for o in stored.operations)
    trash = stored.operations[2]
    assert trash.dst == "D:/s/.vaultkeeper_trash/B/3/old.txt"  # planned
    assert trash.actual_dst == "D:/s/.vaultkeeper_trash/real/3/old.txt"  # what really happened


def test_failure_and_rollback_lifecycle(log: TransactionLog, clock: Clock):
    batch = new_batch(log, clock)
    first, second = batch.operations[0], batch.operations[1]
    log.set_batch_state(batch.batch_id, "proposed", "executing")
    log.set_operation_status(first.op_id, "pending", "in_progress")
    log.set_operation_status(first.op_id, "in_progress", "done", actual_dst=first.dst)
    log.set_operation_status(second.op_id, "pending", "in_progress")
    log.set_operation_status(second.op_id, "in_progress", "failed", error="FILE_LOCKED: in use")
    log.set_operation_status(first.op_id, "done", "rolled_back")
    log.set_batch_state(batch.batch_id, "executing", "rolled_back", error="op 2 failed: FILE_LOCKED")

    stored = log.get_batch(batch.batch_id)
    assert stored.state == "rolled_back" and stored.error == "op 2 failed: FILE_LOCKED"
    assert [o.status for o in stored.operations] == ["rolled_back", "failed", "pending", "pending"]
    assert stored.operations[1].error == "FILE_LOCKED: in use"


def test_undo_lifecycle_with_a_skipped_operation(log: TransactionLog, clock: Clock):
    batch = new_batch(log, clock, [NewOperation("rename", src="D:/s/a", dst="D:/s/b"),
                                   NewOperation("rename", src="D:/s/c", dst="D:/s/d")])
    log.set_batch_state(batch.batch_id, "proposed", "executing")
    for op in batch.operations:
        log.set_operation_status(op.op_id, "pending", "in_progress")
        log.set_operation_status(op.op_id, "in_progress", "done", actual_dst=op.dst)
    log.set_batch_state(batch.batch_id, "executing", "done")

    clock.advance(60)
    log.set_batch_state(batch.batch_id, "done", "undoing")
    last, first = reversed(batch.operations)  # undo walks in reverse order
    log.set_operation_status(last.op_id, "done", "undone")
    log.record_undo_skip(first.op_id, "MISSING_AT_DESTINATION: moved by the user")
    log.set_batch_state(batch.batch_id, "undoing", "partially_undone")

    stored = log.get_batch(batch.batch_id)
    assert stored.state == "partially_undone" and stored.undone_at == "2026-11-26T10:01:00.000000+00:00"
    assert stored.operations[1].status == "undone" and stored.operations[1].undone_at
    assert stored.operations[0].status == "done"  # still done, so a later undo can retry it
    assert stored.operations[0].undo_error.startswith("MISSING_AT_DESTINATION")
    assert log.set_batch_state(batch.batch_id, "partially_undone", "undoing")  # retry allowed


def test_compare_and_set_wins_once(log: TransactionLog, clock: Clock):
    batch = new_batch(log, clock)
    assert log.set_batch_state(batch.batch_id, "proposed", "executing") is True
    assert log.set_batch_state(batch.batch_id, "proposed", "executing") is False  # already moved
    assert log.get_batch(batch.batch_id).state == "executing"
    op = batch.operations[0]
    assert log.set_operation_status(op.op_id, "pending", "in_progress") is True
    assert log.set_operation_status(op.op_id, "pending", "in_progress") is False


def test_two_connections_cannot_both_start_a_batch(db_path: Path, clock: Clock):
    with TransactionLog.open(db_path, clock=clock) as a, TransactionLog.open(db_path, clock=clock) as b:
        batch = new_batch(a, clock)
        wins = [a.set_batch_state(batch.batch_id, "proposed", "executing"),
                b.set_batch_state(batch.batch_id, "proposed", "executing")]
    assert sorted(wins) == [False, True]


def test_expected_state_may_be_a_set(log: TransactionLog, clock: Clock):
    batch = new_batch(log, clock)
    assert log.set_batch_state(batch.batch_id, {"proposed"}, "expired")
    assert log.get_batch(batch.batch_id).state == "expired"


@pytest.mark.parametrize(
    "start, new",
    [("proposed", "done"), ("done", "executing"), ("undone", "undoing"), ("rolled_back", "executing"), ("proposed", "bogus")],
)
def test_disallowed_batch_transitions(log: TransactionLog, clock: Clock, start: str, new: str):
    batch = new_batch(log, clock)
    assert code(log.set_batch_state, batch.batch_id, start, new) == tx.INVALID_TRANSITION
    assert log.get_batch(batch.batch_id).state == "proposed"


@pytest.mark.parametrize("start, new", [("pending", "done"), ("failed", "pending"), ("undone", "done")])
def test_disallowed_operation_transitions(log: TransactionLog, clock: Clock, start: str, new: str):
    batch = new_batch(log, clock)
    assert code(log.set_operation_status, batch.operations[0].op_id, start, new) == tx.INVALID_TRANSITION


def test_missing_batch_or_operation(log: TransactionLog):
    assert log.get_batch("20260101-000000-dead") is None
    assert code(log.set_batch_state, "20260101-000000-dead", "proposed", "executing") == tx.BATCH_NOT_FOUND
    assert code(log.set_operation_status, "nope#1", "pending", "in_progress") == tx.OPERATION_NOT_FOUND
    assert code(log.record_undo_skip, "nope#1", "x") == tx.OPERATION_NOT_FOUND


def test_crash_recovery_can_return_an_op_to_pending(log: TransactionLog, clock: Clock):
    op = new_batch(log, clock).operations[0]
    log.set_operation_status(op.op_id, "pending", "in_progress")
    assert log.set_operation_status(op.op_id, "in_progress", "pending")  # the change never happened


def test_parameterized_sql_stores_hostile_strings_verbatim(log: TransactionLog, clock: Clock):
    nasty = "D:/s/x'); DROP TABLE batches; --"
    batch = new_batch(log, clock, [NewOperation("rename", src=nasty, dst=nasty + "2")], summary=nasty)
    stored = log.get_batch(batch.batch_id)
    assert stored.summary == nasty and stored.operations[0].src == nasty
    assert len(log.list_history()) == 1


# --- history ------------------------------------------------------------------------------------------


def test_history_is_newest_first_and_bounded(log: TransactionLog, clock: Clock):
    ids = []
    for _ in range(5):
        ids.append(new_batch(log, clock).batch_id)
        clock.advance(1)
    history = log.list_history(3)
    assert [b.batch_id for b in history] == list(reversed(ids))[:3]
    assert all(not hasattr(b, "operations") for b in history)  # summaries only
    assert len(log.list_history(1000)) == 5


def test_history_ties_fall_back_to_insertion_order(db_path: Path, clock: Clock):
    tokens = iter(["ffff", "0000", "8888"])  # random suffixes must not decide the order
    with TransactionLog.open(db_path, clock=clock, token=lambda: next(tokens)) as log:
        ids = [new_batch(log, clock).batch_id for _ in range(3)]  # same timestamp
        assert [b.batch_id for b in log.list_history()] == list(reversed(ids))


def test_history_limit_is_capped(log: TransactionLog, clock: Clock):
    new_batch(log, clock)
    assert len(log.list_history(10**9)) == 1


@pytest.mark.parametrize("limit", [0, -1, True, "3", 2.5, None])
def test_invalid_history_limits(log: TransactionLog, limit):
    assert code(log.list_history, limit) == "INVALID_ARGUMENT"


def test_batches_with_non_utc_clock_are_stored_in_utc(db_path: Path):
    ist = timezone(timedelta(hours=5, minutes=30))
    clock = lambda: datetime(2026, 11, 26, 15, 30, tzinfo=ist)  # noqa: E731
    with TransactionLog.open(db_path, clock=clock) as log:
        batch = log.create_batch(sample_ops(), expires_at=clock() + timedelta(minutes=15), summary="s")
    assert batch.batch_id.startswith("20261126-100000-")  # 15:30 IST == 10:00 UTC
    assert batch.created_at == "2026-11-26T10:00:00.000000+00:00"


# --- execution claim (step 9) ---------------------------------------------------------------------------


def test_start_execution_claims_a_proposed_unexpired_batch_once(log: TransactionLog, clock: Clock):
    batch = new_batch(log, clock)  # expires 10:15
    clock.advance(60)
    assert log.start_execution(batch.batch_id) == "claimed"
    stored = log.get_batch(batch.batch_id)
    assert stored.state == "executing" and stored.executed_at == "2026-11-26T10:01:00.000000+00:00"
    assert log.start_execution(batch.batch_id) == "executing"  # a second caller just sees the state


def test_start_execution_decides_expiry_atomically(log: TransactionLog, clock: Clock):
    batch = new_batch(log, clock)
    clock.advance(15 * 60)  # exactly expires_at counts as expired
    assert log.start_execution(batch.batch_id) == "expired"
    stored = log.get_batch(batch.batch_id)
    assert stored.state == "expired" and stored.executed_at is None and "expired at" in stored.error


def test_start_execution_unknown_batch(log: TransactionLog):
    assert code(log.start_execution, "20260101-000000-abcd") == tx.BATCH_NOT_FOUND


def test_lazy_log_opens_only_when_needed(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    db = tmp_path / "data" / "vk.db"
    lazy = tx.LazyLog(Config(config_path=tmp_path / "c.yaml", allowed_roots=(root,), db_path=db))
    assert lazy.get(create=False) is None and not db.exists() and not db.parent.exists()
    first = lazy.get(create=True)
    assert db.exists() and lazy.opened and lazy.get(create=False) is first  # one shared connection
    lazy.close()
    assert not lazy.opened


def test_start_execution_reads_the_clock_after_getting_the_write_lock(log: TransactionLog, clock: Clock, monkeypatch):
    """Deterministic stand-in for 'the claim waited for another writer': time advances while
    BEGIN IMMEDIATE is acquiring the lock. That waiting time must count toward expiry."""
    batch = new_batch(log, clock)  # expires 10:15
    clock.advance(14 * 60)  # 10:14, still valid when the call starts

    def hook(real, sql, args):
        result = real.execute(sql, *args)
        if sql.startswith("BEGIN IMMEDIATE"):
            clock.advance(2 * 60)  # 10:16 by the time the write lock is ours
        return result

    monkeypatch.setattr(log, "_conn", InterceptingConnection(log._conn, hook))
    assert log.start_execution(batch.batch_id) == "expired"
    assert log.get_batch(batch.batch_id).state == "expired"
