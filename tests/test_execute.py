"""execute_batch (BatchExecutor) and the no-overwrite primitives. Step 9.

Every test builds its own root and database under tmp_path; the real sandbox and data/ are never used.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from vaultkeeper.common.config import Config, Limits
from vaultkeeper.common.errors import VaultError
from vaultkeeper.fileops import executor as ex
from vaultkeeper.fileops import fsops
from vaultkeeper.fileops.batch import BatchProposer
from vaultkeeper.fileops.executor import BatchExecutor, BatchStale
from vaultkeeper.fileops.txlog import TransactionLog

WINDOWS = os.name == "nt"
windows_only = pytest.mark.skipif(not WINDOWS, reason="Windows (case-insensitive NTFS) behavior")
posix_only = pytest.mark.skipif(WINDOWS, reason="POSIX primitive")


class Clock:
    def __init__(self) -> None:
        self.now = datetime.fromisoformat("2026-11-26T10:00:00+00:00")

    def __call__(self) -> datetime:
        return self.now

    def advance(self, minutes: float) -> None:
        self.now += timedelta(minutes=minutes)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "sandbox"
    for folder in ("Downloads", "Docs/sub", "Images", "Empty"):
        (root / folder).mkdir(parents=True)
    files = {
        "Downloads/a.png": b"png",
        "Downloads/b.pdf": b"pdf-bytes",
        "Downloads/notes.txt": b"notes",
        "Docs/report.pdf": b"report",
        "Docs/sub/deep.txt": b"deep",
        "Images/existing.png": b"old",
        "old.log": b"log",
        ".vaultkeeper_sandbox": b"",
    }
    for rel, data in files.items():
        (root / rel).write_bytes(data)
    return Path(os.path.realpath(root))


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "data" / "vk.db"


@pytest.fixture
def config(root: Path, db_path: Path) -> Config:
    return Config(config_path=root.parent / "config.yaml", allowed_roots=(root,), db_path=db_path, limits=Limits())


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def log(db_path: Path, clock: Clock):
    with TransactionLog.open(db_path, clock=clock) as log:
        yield log


@pytest.fixture
def proposer(config: Config, log: TransactionLog) -> BatchProposer:
    return BatchProposer(config, log=log)


@pytest.fixture
def executor(config: Config, log: TransactionLog) -> BatchExecutor:
    return BatchExecutor(config, log=log)


def propose(proposer: BatchProposer, operations: list[dict[str, Any]]) -> str:
    return proposer.propose_batch(operations)["batch_id"]


def tree(folder: Path) -> dict[str, bytes | None]:
    """Names (exact case) and file contents; None for folders."""
    found: dict[str, bytes | None] = {}
    for dirpath, dirnames, filenames in os.walk(folder):
        for name in dirnames:
            found[Path(dirpath, name).relative_to(folder).as_posix()] = None
        for name in filenames:
            path = Path(dirpath, name)
            found[path.relative_to(folder).as_posix()] = path.read_bytes()
    return found


def code_of(fn, *args) -> VaultError:
    with pytest.raises(VaultError) as info:
        fn(*args)
    return info.value


def statuses(log: TransactionLog, batch_id: str) -> list[str]:
    return [o.status for o in log.get_batch(batch_id).operations]


MIXED = [
    {"op": "mkdir", "dst": "Sorted"},
    {"op": "move", "src": "Downloads/b.pdf", "dst": "Sorted"},
    {"op": "rename", "src": "Docs/report.pdf", "dst": "r.pdf"},
    {"op": "trash", "src": "old.log"},
    {"op": "trash", "src": "Empty"},
]


# --- successful execution --------------------------------------------------------------------------


def test_successful_execution(proposer, executor, log, root: Path):
    batch_id = propose(proposer, MIXED)
    result = executor.execute_batch(batch_id)

    assert result["state"] == "done" and result["executed"] == [1, 2, 3, 4, 5]
    assert result["log_errors"] == [] and result["warnings"] == [] and "rollback" not in result
    assert (root / "Sorted" / "b.pdf").read_bytes() == b"pdf-bytes" and not (root / "Downloads" / "b.pdf").exists()
    assert (root / "Docs" / "r.pdf").read_bytes() == b"report" and not (root / "Docs" / "report.pdf").exists()
    trashed = root / ".vaultkeeper_trash" / batch_id / "4" / "old.log"
    assert trashed.read_bytes() == b"log" and not (root / "old.log").exists()  # moved, preserved
    assert (root / ".vaultkeeper_trash" / batch_id / "5" / "Empty").is_dir()

    stored = log.get_batch(batch_id)
    assert stored.state == "done" and stored.executed_at and stored.finished_at
    for op, row in zip(stored.operations, result["operations"]):
        assert op.status == "done" == row["status"] and op.executed_at
        assert op.actual_dst == op.dst == row["actual_dst"]
        assert fsops.same_identity(op.result_fp, fsops.fingerprint(Path(op.actual_dst)))
    assert stored.operations[3].actual_dst == trashed.as_posix()


def test_in_progress_is_committed_before_the_filesystem_is_touched(proposer, executor, db_path: Path, monkeypatch):
    batch_id = propose(proposer, [{"op": "move", "src": "old.log", "dst": "Docs"}])
    seen: list[str] = []
    real = fsops.rename_noreplace

    def spy(src, dst):
        with sqlite3.connect(db_path) as other:  # a separate connection sees only COMMITTED data
            seen.append(other.execute("SELECT status FROM operations WHERE op_id = ?", (f"{batch_id}#1",)).fetchone()[0])
        real(src, dst)

    monkeypatch.setattr(fsops, "rename_noreplace", spy)
    executor.execute_batch(batch_id)
    assert seen == ["in_progress"]


def test_existing_trash_folder_is_reused(proposer, executor, root: Path):
    (root / ".vaultkeeper_trash" / "earlier").mkdir(parents=True)
    batch_id = propose(proposer, [{"op": "trash", "src": "old.log"}])
    assert executor.execute_batch(batch_id)["state"] == "done"
    assert (root / ".vaultkeeper_trash" / "earlier").is_dir()


@windows_only
def test_windows_case_only_rename(proposer, executor, root: Path):
    batch_id = propose(proposer, [{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}])
    assert executor.execute_batch(batch_id)["state"] == "done"
    assert "Notes.txt" in os.listdir(root / "Downloads") and "notes.txt" not in os.listdir(root / "Downloads")
    assert not [n for n in os.listdir(root / "Downloads") if ".vk-case-" in n]


# --- refusals before anything runs -------------------------------------------------------------------


def test_unknown_batch_and_state_checks(proposer, executor, log):
    assert code_of(executor.execute_batch, "20260101-000000-abcd").code == "BATCH_NOT_FOUND"
    assert code_of(executor.execute_batch, "").code == "INVALID_ARGUMENT"
    assert code_of(executor.execute_batch, 5).code == "INVALID_ARGUMENT"
    batch_id = propose(proposer, [{"op": "mkdir", "dst": "New"}])
    executor.execute_batch(batch_id)
    error = code_of(executor.execute_batch, batch_id)
    assert error.code == ex.BATCH_STATE and "is done" in error.message


def test_executing_without_a_database_creates_none(config: Config, db_path: Path):
    executor = BatchExecutor(config)  # default LazyLog: opens only an EXISTING log
    assert code_of(executor.execute_batch, "20260101-000000-abcd").code == "BATCH_NOT_FOUND"
    assert not db_path.exists() and not db_path.parent.exists()


def test_expired_batch_is_marked_and_untouched(proposer, executor, log, clock: Clock, root: Path):
    batch_id = propose(proposer, MIXED)
    before = tree(root)
    clock.advance(15)  # exactly expires_at counts as expired
    assert code_of(executor.execute_batch, batch_id).code == ex.BATCH_EXPIRED
    assert log.get_batch(batch_id).state == "expired" and tree(root) == before
    assert statuses(log, batch_id) == ["pending"] * 5


def test_expiry_between_preflight_and_claim(proposer, executor, log, clock: Clock, root: Path, monkeypatch):
    batch_id = propose(proposer, MIXED)
    before = tree(root)
    real = executor._preflight

    def slow_preflight(batch):
        problems = real(batch)
        clock.advance(20)  # the TTL runs out after the preflight passed
        return problems

    monkeypatch.setattr(executor, "_preflight", slow_preflight)
    assert code_of(executor.execute_batch, batch_id).code == ex.BATCH_EXPIRED
    assert log.get_batch(batch_id).state == "expired" and tree(root) == before


# --- stale proposals -----------------------------------------------------------------------------------


def assert_stale(executor, log, root: Path, batch_id: str, before, expected: list[tuple[int, str]]):
    with pytest.raises(BatchStale) as info:
        executor.execute_batch(batch_id)
    assert info.value.code == ex.BATCH_STALE
    assert [(p["seq"], p["code"]) for p in info.value.problems] == expected
    assert log.get_batch(batch_id).state == "stale"
    assert statuses(log, batch_id) == ["pending"] * len(log.get_batch(batch_id).operations)
    assert tree(root) == before
    return info.value


def test_stale_file_content(proposer, executor, log, root: Path):
    batch_id = propose(proposer, MIXED)
    (root / "Downloads" / "b.pdf").write_bytes(b"edited after the proposal")
    error = assert_stale(executor, log, root, batch_id, tree(root), [(2, ex.SOURCE_CHANGED)])
    assert "size" in error.message and "nothing was changed" in error.message


def test_stale_file_replaced_by_a_new_one_with_the_same_content(proposer, executor, log, root: Path):
    batch_id = propose(proposer, [{"op": "move", "src": "Downloads/b.pdf", "dst": "Docs"}])
    st = os.lstat(root / "Downloads" / "b.pdf")
    time.sleep(0.05)  # past the kernel's coarse timestamp tick, so the new ctime differs
    (root / "Downloads" / "b.pdf").unlink()  # on ext4 the recreated file typically REUSES this inode number
    (root / "Downloads" / "b.pdf").write_bytes(b"pdf-bytes")
    os.utime(root / "Downloads" / "b.pdf", ns=(st.st_atime_ns, st.st_mtime_ns))  # same size and mtime
    error = assert_stale(executor, log, root, batch_id, tree(root), [(1, ex.SOURCE_CHANGED)])
    assert ("ino" if WINDOWS else "ctime_ns") in error.message


def test_stale_folder_mtime(proposer, executor, log, root: Path):
    batch_id = propose(proposer, MIXED)
    (root / "Empty" / "added.txt").write_bytes(b"new child")  # changes Empty's own mtime_ns
    error = assert_stale(executor, log, root, batch_id, tree(root), [(5, ex.SOURCE_CHANGED)])
    assert "mtime_ns" in error.message


def test_deeper_change_in_a_folder_is_not_detected(proposer, executor, root: Path):
    """Documented limit (D15): a folder fingerprint sees direct-child changes, not deeper edits."""
    batch_id = propose(proposer, [{"op": "trash", "src": "Docs"}])
    deep = root / "Docs" / "sub" / "deep.txt"
    deep.write_bytes(b"edited deep inside")
    os.utime(root / "Docs" / "sub", ns=(1, 1))  # even the subfolder's time; Docs' own mtime is unchanged
    assert executor.execute_batch(batch_id)["state"] == "done"


def test_stale_missing_source_and_occupied_targets(proposer, executor, log, root: Path):
    batch_id = propose(proposer, MIXED)
    (root / "Sorted").mkdir()  # the mkdir target appeared
    (root / "Docs" / "r.pdf").write_bytes(b"x")  # the rename target appeared
    (root / "old.log").unlink()  # a source disappeared
    assert_stale(
        executor, log, root, batch_id, tree(root), [(1, ex.TARGET_EXISTS), (3, ex.TARGET_EXISTS), (4, "NOT_FOUND")]
    )


def test_stale_destination_folder_removed(proposer, executor, log, root: Path):
    batch_id = propose(proposer, [{"op": "move", "src": "old.log", "dst": "Images"}])
    (root / "Images" / "existing.png").unlink()
    (root / "Images").rmdir()
    assert_stale(executor, log, root, batch_id, tree(root), [(1, ex.PARENT_MISSING)])


def test_stale_untrusted_trash_location(proposer, executor, log, root: Path):
    batch_id = propose(proposer, [{"op": "trash", "src": "old.log"}])
    (root / ".vaultkeeper_trash").write_bytes(b"a file where the trash folder should be")
    assert_stale(executor, log, root, batch_id, tree(root), [(1, ex.TRASH_UNAVAILABLE)])


def test_stale_trash_link(proposer, executor, log, root: Path, tmp_path: Path):
    batch_id = propose(proposer, [{"op": "trash", "src": "old.log"}])
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / ".vaultkeeper_trash"
    if WINDOWS:
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], capture_output=True)
        if done.returncode != 0:
            pytest.skip("could not create a junction")
    else:
        os.symlink(outside, link, target_is_directory=True)
    assert_stale(executor, log, root, batch_id, tree(root), [(1, ex.TRASH_UNAVAILABLE)])
    assert list(outside.iterdir()) == []


def test_stale_source_swapped_for_a_link(proposer, executor, log, root: Path, tmp_path: Path):
    batch_id = propose(proposer, [{"op": "trash", "src": "Empty"}])
    (root / "Empty").rmdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    if WINDOWS:
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(root / "Empty"), str(outside)], capture_output=True)
        if done.returncode != 0:
            pytest.skip("could not create a junction")
    else:
        os.symlink(outside, root / "Empty", target_is_directory=True)
    assert_stale(executor, log, root, batch_id, tree(root), [(1, "SYMLINK_NOT_SUPPORTED")])


# --- two callers --------------------------------------------------------------------------------------


def test_two_callers_racing_for_one_batch(config: Config, db_path: Path, clock: Clock, root: Path, monkeypatch):
    with TransactionLog.open(db_path, clock=clock) as setup:
        batch_id = propose(BatchProposer(config, log=setup), [{"op": "move", "src": "old.log", "dst": "Docs"}])
    barrier = threading.Barrier(2, timeout=10)
    results: dict[str, Any] = {}

    def caller(name: str) -> None:
        with TransactionLog.open(db_path, clock=clock) as own:  # separate connections, like two processes
            executor = BatchExecutor(config, log=own)
            real = executor._preflight

            def preflight_then_wait(batch):
                problems = real(batch)
                barrier.wait()  # both have passed the preflight before either claims
                return problems

            executor._preflight = preflight_then_wait  # type: ignore[method-assign]
            try:
                results[name] = executor.execute_batch(batch_id)["state"]
            except VaultError as exc:
                results[name] = exc.code

    threads = [threading.Thread(target=caller, args=(n,)) for n in ("A", "B")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert sorted(results.values()) == sorted(["done", ex.BATCH_STATE])  # exactly one ran it
    assert (root / "Docs" / "old.log").read_bytes() == b"log" and not (root / "old.log").exists()


# --- late conflicts and failures during execution ------------------------------------------------------


def fail_when(monkeypatch, predicate, error: BaseException | None = None, before=None):
    """Make fsops.rename_noreplace fail (or run `before` first) for calls matching predicate."""
    real = fsops.rename_noreplace

    def wrapper(src, dst):
        if predicate(Path(src), Path(dst)):
            if before is not None:
                before()
            if error is not None:
                raise error
        real(src, dst)

    monkeypatch.setattr(fsops, "rename_noreplace", wrapper)


def test_late_conflict_found_by_the_per_operation_check(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(proposer, MIXED)
    before = tree(root)
    real = log.set_operation_status

    def intrude(op_id, expected, new, **kwargs):
        done = real(op_id, expected, new, **kwargs)
        if op_id.endswith("#3") and new == "in_progress":
            (root / "Docs" / "r.pdf").write_bytes(b"appeared after the preflight")
        return done

    monkeypatch.setattr(log, "set_operation_status", intrude)
    result = executor.execute_batch(batch_id)
    assert result["state"] == "rolled_back"
    assert result["failed_op"]["seq"] == 3 and result["failed_op"]["code"] == ex.TARGET_EXISTS
    assert result["rollback"] == {"complete": True, "reverted": [2, 1], "not_reverted": []}
    assert tree(root) == {**before, "Docs/r.pdf": b"appeared after the preflight"}  # nothing overwritten
    assert statuses(log, batch_id) == ["rolled_back", "rolled_back", "failed", "pending", "pending"]
    assert log.get_batch(batch_id).state == "rolled_back"


def test_late_conflict_caught_by_the_no_overwrite_primitive(proposer, executor, log, root: Path, monkeypatch):
    """A target that appears AFTER the last check, right before the OS call: the primitive refuses."""
    batch_id = propose(proposer, [{"op": "mkdir", "dst": "Sorted"}, {"op": "move", "src": "Downloads/b.pdf", "dst": "Sorted"}])
    before = tree(root)
    fail_when(
        monkeypatch,
        lambda s, d: s.name == "b.pdf",
        before=lambda: (root / "Sorted" / "b.pdf").write_bytes(b"racing writer"),
    )
    result = executor.execute_batch(batch_id)
    assert result["state"] == "failed"  # Sorted now holds the racer's file, so it cannot be removed
    assert result["failed_op"]["code"] == ex.OS_ERROR
    assert (root / "Sorted" / "b.pdf").read_bytes() == b"racing writer"  # NOT overwritten
    assert (root / "Downloads" / "b.pdf").read_bytes() == before["Downloads/b.pdf"]
    assert result["rollback"]["not_reverted"][0]["code"] == ex.DIR_NOT_EMPTY


def test_successful_rollback_restores_the_tree(proposer, executor, log, root: Path, monkeypatch):
    operations = [
        {"op": "mkdir", "dst": "New"},
        {"op": "move", "src": "Downloads/a.png", "dst": "New"},
        {"op": "trash", "src": "old.log"},
        {"op": "rename", "src": "Downloads/notes.txt", "dst": "n2.txt"},
        {"op": "move", "src": "Downloads/b.pdf", "dst": "Docs"},
    ]
    batch_id = propose(proposer, operations)
    before = tree(root)
    fail_when(monkeypatch, lambda s, d: s.name == "b.pdf", PermissionError(13, "Permission denied"))
    result = executor.execute_batch(batch_id)

    assert result["state"] == "rolled_back" and result["executed"] == []
    assert result["failed_op"] == {"seq": 5, "op": "move", "code": ex.OS_ERROR, "message": "Permission denied"}
    assert result["rollback"] == {"complete": True, "reverted": [4, 3, 2, 1], "not_reverted": []}
    assert tree(root) == before  # names, case and contents; the trash folder is gone again
    assert [o["status"] for o in result["operations"]] == ["rolled_back"] * 4 + ["failed"]
    assert statuses(log, batch_id) == ["rolled_back"] * 4 + ["failed"]
    stored = log.get_batch(batch_id)
    assert stored.state == "rolled_back" and "op 5 (move) failed" in stored.error


def test_incomplete_rollback_is_reported_honestly(proposer, executor, log, root: Path, monkeypatch):
    operations = [
        {"op": "mkdir", "dst": "New"},
        {"op": "move", "src": "Downloads/a.png", "dst": "New"},
        {"op": "trash", "src": "old.log"},
        {"op": "move", "src": "Downloads/b.pdf", "dst": "Docs"},
    ]
    batch_id = propose(proposer, operations)

    def occupy_restore_target():
        (root / "Downloads" / "a.png").write_bytes(b"someone else's new file")

    fail_when(monkeypatch, lambda s, d: s.name == "b.pdf", PermissionError(13, "Permission denied"), occupy_restore_target)
    result = executor.execute_batch(batch_id)

    assert result["state"] == "failed"
    rollback = result["rollback"]
    assert rollback["complete"] is False and rollback["reverted"] == [3]
    assert [(n["seq"], n["code"]) for n in rollback["not_reverted"]] == [(2, ex.RESTORE_TARGET_OCCUPIED), (1, ex.DIR_NOT_EMPTY)]
    assert rollback["not_reverted"][0]["location"] == (root / "New" / "a.png").as_posix()
    # nothing was overwritten or deleted
    assert (root / "Downloads" / "a.png").read_bytes() == b"someone else's new file"
    assert (root / "New" / "a.png").read_bytes() == b"png"
    assert (root / "old.log").read_bytes() == b"log"  # the trash was reversed
    assert statuses(log, batch_id) == ["rollback_failed", "rollback_failed", "rolled_back", "failed"]
    assert log.get_batch(batch_id).state == "failed"
    by_seq = {o["seq"]: o for o in result["operations"]}
    assert by_seq[2]["actual_dst"] == (root / "New" / "a.png").as_posix() and "RESTORE_TARGET_OCCUPIED" in by_seq[2]["error"]


def test_rollback_refuses_an_item_that_was_replaced(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(proposer, [{"op": "move", "src": "old.log", "dst": "Docs"}, {"op": "move", "src": "Downloads/b.pdf", "dst": "Docs"}])

    def replace_moved_item():
        time.sleep(0.05)
        (root / "Docs" / "old.log").unlink()  # the impostor may get the same inode number back
        (root / "Docs" / "old.log").write_bytes(b"a different file with the same name")

    fail_when(monkeypatch, lambda s, d: s.name == "b.pdf", PermissionError(13, "Permission denied"), replace_moved_item)
    result = executor.execute_batch(batch_id)
    assert result["state"] == "failed"
    assert [(n["seq"], n["code"]) for n in result["rollback"]["not_reverted"]] == [(1, ex.ITEM_CHANGED)]
    assert (root / "Docs" / "old.log").read_bytes() == b"a different file with the same name"
    assert not (root / "old.log").exists()  # the impostor was NOT moved to the original place


def test_failure_after_a_mutation_but_before_its_status_update(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(proposer, MIXED)
    before = tree(root)
    real = log.set_operation_status
    failed_once: list[str] = []

    def flaky(op_id, expected, new, **kwargs):
        if op_id.endswith("#2") and new == "done" and not failed_once:
            failed_once.append(op_id)
            raise VaultError("DB_ERROR", "disk I/O error")  # the move already happened
        return real(op_id, expected, new, **kwargs)

    monkeypatch.setattr(log, "set_operation_status", flaky)
    result = executor.execute_batch(batch_id)
    assert result["state"] == "rolled_back"
    assert result["failed_op"]["seq"] == 2 and result["failed_op"]["code"] == ex.LOG_ERROR
    assert result["rollback"]["reverted"] == [2, 1]  # the just-applied, unrecorded move was reversed
    assert tree(root) == before
    assert statuses(log, batch_id) == ["rolled_back", "rolled_back", "pending", "pending", "pending"]


def test_log_lost_after_a_mutation_is_still_rolled_back_and_reported(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(proposer, [{"op": "mkdir", "dst": "New"}, {"op": "move", "src": "old.log", "dst": "New"}])
    before = tree(root)
    real = log.set_operation_status
    broken: list[bool] = []

    def dying(op_id, expected, new, **kwargs):
        if broken or (op_id.endswith("#2") and new == "done"):
            broken.append(True)
            raise VaultError("DB_ERROR", "database disk image is malformed")
        return real(op_id, expected, new, **kwargs)

    monkeypatch.setattr(log, "set_operation_status", dying)
    monkeypatch.setattr(log, "set_batch_state", lambda *a, **k: (_ for _ in ()).throw(VaultError("DB_ERROR", "gone")))
    result = executor.execute_batch(batch_id)
    assert tree(root) == before  # the filesystem was restored even though the log is unusable
    assert result["state"] == "rolled_back" and result["rollback"]["complete"] is True
    assert result["log_errors"] and any("could not mark the batch rolled_back" in e for e in result["log_errors"])


@windows_only
def test_windows_case_only_rename_second_leg_failure_is_reversed(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(proposer, [{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}])
    fail_when(monkeypatch, lambda s, d: ".vk-case-" in s.name and d.name == "Notes.txt", PermissionError(13, "denied"))
    result = executor.execute_batch(batch_id)
    assert result["state"] == "rolled_back" and result["failed_op"]["code"] == ex.OS_ERROR
    assert sorted(os.listdir(root / "Downloads")) == ["a.png", "b.pdf", "notes.txt"]  # original name, no temp file


@windows_only
def test_windows_case_only_rename_stuck_at_the_temporary_name_is_reported(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(proposer, [{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}])
    fail_when(monkeypatch, lambda s, d: ".vk-case-" in s.name, PermissionError(13, "denied"))  # both ways back fail
    result = executor.execute_batch(batch_id)
    assert result["state"] == "failed" and result["rollback"]["complete"] is False
    stuck = result["rollback"]["not_reverted"][0]
    assert stuck["seq"] == 1 and ".vk-case-" in stuck["location"]
    assert Path(stuck["location"]).read_bytes() == b"notes"  # preserved, and we say exactly where
    assert result["operations"][0]["actual_dst"] == stuck["location"]
    stored = log.get_batch(batch_id).operations[0]
    assert stored.status == "failed" and stored.actual_dst == stuck["location"]  # the log says where, too


@windows_only
def test_windows_completed_case_only_rename_is_rolled_back(proposer, executor, root: Path, monkeypatch):
    batch_id = propose(
        proposer,
        [{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}, {"op": "move", "src": "old.log", "dst": "Docs"}],
    )
    fail_when(monkeypatch, lambda s, d: s.name == "old.log", PermissionError(13, "denied"))
    result = executor.execute_batch(batch_id)
    assert result["state"] == "rolled_back" and result["rollback"]["reverted"] == [1]
    assert "notes.txt" in os.listdir(root / "Downloads") and "Notes.txt" not in os.listdir(root / "Downloads")


def test_failure_while_preparing_the_trash_slot_cleans_up(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(proposer, [{"op": "move", "src": "old.log", "dst": "Docs"}, {"op": "trash", "src": "Downloads/a.png"}])
    before = tree(root)
    real = fsops.mkdir_new

    def fail_on_slot(path):
        if path.name == "2":
            raise PermissionError(13, "Permission denied")
        real(path)

    monkeypatch.setattr(fsops, "mkdir_new", fail_on_slot)
    result = executor.execute_batch(batch_id)
    assert result["state"] == "rolled_back" and tree(root) == before  # the trash folders it made are gone


# --- primitives ---------------------------------------------------------------------------------------


def test_rename_noreplace_refuses_existing_files_and_folders(tmp_path: Path):
    (tmp_path / "a.txt").write_bytes(b"a")
    (tmp_path / "b.txt").write_bytes(b"b")
    (tmp_path / "d1").mkdir()
    (tmp_path / "d2").mkdir()
    with pytest.raises(FileExistsError):
        fsops.rename_noreplace(tmp_path / "a.txt", tmp_path / "b.txt")
    with pytest.raises(FileExistsError):
        fsops.rename_noreplace(tmp_path / "d1", tmp_path / "d2")  # even onto an EMPTY folder
    assert (tmp_path / "b.txt").read_bytes() == b"b" and (tmp_path / "a.txt").read_bytes() == b"a"
    fsops.rename_noreplace(tmp_path / "a.txt", tmp_path / "c.txt")
    assert (tmp_path / "c.txt").read_bytes() == b"a" and not (tmp_path / "a.txt").exists()
    with pytest.raises(FileExistsError):
        fsops.mkdir_new(tmp_path / "d1")


def test_platform_primitive_is_the_atomic_one():
    expected = "MoveFileExW (os.rename)" if WINDOWS else ("renameat2(RENAME_NOREPLACE)" if os.uname().sysname == "Linux" else None)
    if expected is None:
        pytest.skip("only Windows and Linux are checked")
    assert fsops.NOREPLACE_PRIMITIVE == expected



# --- correction pass: clock, endpoint re-checks, verified results, stuck locations, no fallback ----


def make_link(link: Path, target: Path) -> None:
    """A directory junction on Windows (no privilege needed), a symlink elsewhere."""
    if WINDOWS:
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        if done.returncode != 0:
            pytest.skip("could not create a junction")
    else:
        os.symlink(target, link, target_is_directory=True)


def test_early_expiry_loser_reports_the_actual_state(config: Config, proposer, executor, log, db_path: Path, clock: Clock):
    batch_id = propose(proposer, [{"op": "move", "src": "old.log", "dst": "Docs"}])
    other = TransactionLog.open(db_path, clock=clock)
    real_now = log.now

    def now():
        other.start_execution(batch_id)  # another caller claims it while it is still valid...
        clock.advance(20)  # ...then this caller sees the TTL as passed
        return real_now()

    log.now = now  # type: ignore[method-assign]
    try:
        error = code_of(executor.execute_batch, batch_id)
    finally:
        other.close()
    assert error.code == ex.BATCH_STATE and "is executing" in error.message  # not a false BATCH_EXPIRED
    assert log.get_batch(batch_id).state == "executing"


def test_rollback_rechecks_the_restore_path(proposer, executor, log, root: Path, tmp_path: Path, monkeypatch):
    """The original folder was swapped for a link to somewhere outside: moving back is refused, and
    the earlier reversal (the trash) is still done."""
    outside = tmp_path / "outside_target"
    outside.mkdir()
    batch_id = propose(
        proposer,
        [
            {"op": "trash", "src": "old.log"},
            {"op": "move", "src": "Downloads/a.png", "dst": "Docs"},
            {"op": "move", "src": "Images/existing.png", "dst": "Docs"},
        ],
    )

    def swap_downloads():
        os.rename(root / "Downloads", tmp_path / "real_downloads")
        make_link(root / "Downloads", outside)

    fail_when(monkeypatch, lambda s, d: s.name == "existing.png", PermissionError(13, "denied"), swap_downloads)
    result = executor.execute_batch(batch_id)
    assert result["state"] == "failed"
    assert [(n["seq"], n["code"]) for n in result["rollback"]["not_reverted"]] == [(2, "PATH_OUTSIDE_ROOTS")]
    assert result["rollback"]["reverted"] == [1]  # kept going after the refused reversal
    assert list(outside.iterdir()) == []  # nothing was moved out through the link
    assert (root / "Docs" / "a.png").read_bytes() == b"png" and (root / "old.log").read_bytes() == b"log"
    assert statuses(log, batch_id) == ["rolled_back", "rollback_failed", "failed"]


def test_rollback_does_not_remove_a_created_folder_swapped_for_a_link(proposer, executor, log, root: Path, tmp_path: Path, monkeypatch):
    outside = tmp_path / "outside_target"
    outside.mkdir()
    (outside / "keep.txt").write_bytes(b"keep")
    batch_id = propose(
        proposer,
        [{"op": "mkdir", "dst": "New"}, {"op": "move", "src": "old.log", "dst": "Docs"}, {"op": "move", "src": "Downloads/a.png", "dst": "Images"}],
    )

    def swap_new():
        (root / "New").rmdir()
        make_link(root / "New", outside)

    fail_when(monkeypatch, lambda s, d: s.name == "a.png", PermissionError(13, "denied"), swap_new)
    result = executor.execute_batch(batch_id)
    assert result["state"] == "failed" and result["rollback"]["reverted"] == [2]
    assert [(n["seq"], n["code"]) for n in result["rollback"]["not_reverted"]] == [(1, "SYMLINK_NOT_SUPPORTED")]
    assert (outside / "keep.txt").read_bytes() == b"keep" and os.path.lexists(root / "New")


def test_trash_parent_is_validated_before_the_next_level_is_created(proposer, executor, log, root: Path, tmp_path: Path, monkeypatch):
    outside = tmp_path / "outside_target"
    outside.mkdir()
    batch_id = propose(proposer, [{"op": "trash", "src": "old.log"}])
    real = fsops.mkdir_new

    def swap_after_creating_trash(path):
        real(path)
        if path.name == ".vaultkeeper_trash":
            path.rmdir()
            make_link(path, outside)  # swapped right after it was created

    monkeypatch.setattr(fsops, "mkdir_new", swap_after_creating_trash)
    result = executor.execute_batch(batch_id)
    assert result["state"] == "rolled_back"
    assert result["failed_op"]["code"] == ex.TRASH_UNAVAILABLE
    assert list(outside.iterdir()) == []  # no batch folder was created through the link
    assert (root / "old.log").read_bytes() == b"log"
    assert any(".vaultkeeper_trash" in w for w in result["warnings"])  # the link was left alone, and said so
    assert os.path.lexists(root / ".vaultkeeper_trash")


def test_rollback_rechecks_the_trusted_trash_chain(proposer, executor, log, root: Path, tmp_path: Path, monkeypatch):
    batch_id = propose(proposer, [{"op": "trash", "src": "old.log"}, {"op": "move", "src": "Downloads/a.png", "dst": "Docs"}])
    stolen = tmp_path / "stolen"

    def swap_batch_folder():
        batch_dir = root / ".vaultkeeper_trash" / batch_id
        os.rename(batch_dir, stolen)
        make_link(batch_dir, stolen)  # the same content, but now reached through a link

    fail_when(monkeypatch, lambda s, d: s.name == "a.png", PermissionError(13, "denied"), swap_batch_folder)
    result = executor.execute_batch(batch_id)
    assert result["state"] == "failed"
    assert [(n["seq"], n["code"]) for n in result["rollback"]["not_reverted"]] == [(1, ex.TRASH_UNAVAILABLE)]
    assert not (root / "old.log").exists() and (stolen / "1" / "old.log").read_bytes() == b"log"


def fingerprint_fails_for(monkeypatch, predicate):
    real = fsops.fingerprint

    def flaky(path):
        if predicate(Path(path)):
            raise PermissionError(13, "Permission denied")
        return real(path)

    monkeypatch.setattr(fsops, "fingerprint", flaky)


def test_unverified_mkdir_is_a_failure_and_is_left_in_place(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(proposer, [{"op": "mkdir", "dst": "New"}])
    fingerprint_fails_for(monkeypatch, lambda p: p.name == "New")
    result = executor.execute_batch(batch_id)
    assert result["state"] == "failed" and result["failed_op"]["code"] == ex.RESULT_UNVERIFIED
    assert [(n["seq"], n["code"]) for n in result["rollback"]["not_reverted"]] == [(1, ex.UNVERIFIED)]
    assert (root / "New").is_dir()  # cannot prove it is ours: not removed
    stored = log.get_batch(batch_id)
    assert stored.state == "failed"
    op = stored.operations[0]
    assert op.status == "failed" and op.result_fp is None and op.actual_dst == (root / "New").as_posix()


def test_unverified_move_is_a_failure_and_is_reported_where_it_is(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(proposer, [{"op": "move", "src": "old.log", "dst": "Docs"}])
    fingerprint_fails_for(monkeypatch, lambda p: p == root / "Docs" / "old.log")
    result = executor.execute_batch(batch_id)
    assert result["state"] == "failed" and result["executed"] == []
    assert result["rollback"]["not_reverted"][0]["location"] == (root / "Docs" / "old.log").as_posix()
    assert log.get_batch(batch_id).operations[0].status == "failed"


def test_unverifiable_trash_folder_is_left_in_place(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(proposer, [{"op": "trash", "src": "old.log"}])
    fingerprint_fails_for(monkeypatch, lambda p: p.name == batch_id)
    result = executor.execute_batch(batch_id)
    assert result["state"] == "rolled_back" and result["failed_op"]["code"] == ex.RESULT_UNVERIFIED
    assert (root / ".vaultkeeper_trash" / batch_id).is_dir()  # left, because it cannot be proven ours
    assert any("could not be inspected" in w for w in result["warnings"])
    assert (root / "old.log").read_bytes() == b"log"


@windows_only
def test_windows_case_only_rollback_stuck_at_the_temporary_name(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(
        proposer,
        [{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}, {"op": "move", "src": "old.log", "dst": "Docs"}],
    )
    real = fsops.rename_noreplace
    armed: list[bool] = []

    def wrapper(src, dst):
        src = Path(src)
        if src.name == "old.log":
            armed.append(True)
            raise PermissionError(13, "denied")  # op 2 fails: rollback starts
        if armed and ".vk-case-" in src.name:
            raise PermissionError(13, "denied")  # the reverse rename's second leg AND its recovery fail
        real(src, dst)

    monkeypatch.setattr(fsops, "rename_noreplace", wrapper)
    result = executor.execute_batch(batch_id)
    assert result["state"] == "failed"
    stuck = result["rollback"]["not_reverted"][0]
    temp = Path(stuck["location"])
    assert stuck["seq"] == 1 and ".vk-case-" in temp.name and temp.parent == root / "Downloads"
    assert temp.read_bytes() == b"notes" and sorted(os.listdir(root / "Downloads")) == sorted(["a.png", "b.pdf", temp.name])
    assert result["operations"][0]["actual_dst"] == stuck["location"]
    stored = log.get_batch(batch_id).operations[0]
    assert stored.status == "rollback_failed" and stored.actual_dst == stuck["location"]


def test_no_atomic_rename_makes_the_batch_stale_before_anything_runs(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(proposer, [{"op": "mkdir", "dst": "New"}, {"op": "move", "src": "old.log", "dst": "New"}])
    monkeypatch.setattr(fsops, "NOREPLACE_PRIMITIVE", None)
    assert_stale(executor, log, root, batch_id, tree(root), [(2, ex.UNSUPPORTED_OPERATION)])


def test_no_atomic_rename_mid_run_fails_cleanly(proposer, executor, log, root: Path, monkeypatch):
    batch_id = propose(proposer, [{"op": "mkdir", "dst": "New"}, {"op": "move", "src": "old.log", "dst": "New"}])
    before = tree(root)
    fail_when(monkeypatch, lambda s, d: True, fsops.NoAtomicRename(Path("a"), Path("b"), "test"))
    result = executor.execute_batch(batch_id)
    assert result["state"] == "rolled_back" and result["failed_op"]["code"] == ex.UNSUPPORTED_OPERATION
    assert tree(root) == before


@posix_only
def test_posix_without_a_no_replace_primitive_refuses(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(fsops, "_renameat2", None)
    monkeypatch.setattr(fsops, "_renamex_np", None)
    (tmp_path / "a.txt").write_bytes(b"a")
    with pytest.raises(fsops.NoAtomicRename):
        fsops.rename_noreplace(tmp_path / "a.txt", tmp_path / "c.txt")
    assert (tmp_path / "a.txt").read_bytes() == b"a" and not (tmp_path / "c.txt").exists()  # nothing changed


@posix_only
def test_posix_filesystem_rejecting_the_flag_refuses(tmp_path: Path, monkeypatch):
    import ctypes
    import errno

    def unsupported(*_args):
        ctypes.set_errno(errno.EINVAL)
        return -1

    monkeypatch.setattr(fsops, "_renameat2", unsupported)
    (tmp_path / "a.txt").write_bytes(b"a")
    with pytest.raises(fsops.NoAtomicRename) as info:
        fsops.rename_noreplace(tmp_path / "a.txt", tmp_path / "c.txt")
    assert "rejected the no-replace flag" in str(info.value)
    assert (tmp_path / "a.txt").exists() and not (tmp_path / "c.txt").exists()  # no second name left behind


def test_trash_source_edited_while_the_slot_is_created(proposer, executor, log, root: Path, monkeypatch):
    """The source is re-checked (canonical path + full fingerprint) AFTER the trash slot exists and
    right before the move: an edit made meanwhile stops the trash, and the run is rolled back."""
    batch_id = propose(proposer, [{"op": "move", "src": "old.log", "dst": "Docs"}, {"op": "trash", "src": "Downloads/b.pdf"}])
    real = fsops.mkdir_new

    def edit_source_after_slot(path):
        real(path)
        if path.name == "2" and path.parent.name == batch_id:  # the slot of op 2
            (root / "Downloads" / "b.pdf").write_bytes(b"edited while the trash slot was being made")

    monkeypatch.setattr(fsops, "mkdir_new", edit_source_after_slot)
    result = executor.execute_batch(batch_id)

    assert result["state"] == "rolled_back"
    assert result["failed_op"]["seq"] == 2 and result["failed_op"]["code"] == ex.SOURCE_CHANGED
    assert result["rollback"] == {"complete": True, "reverted": [1], "not_reverted": []}
    assert (root / "Downloads" / "b.pdf").read_bytes() == b"edited while the trash slot was being made"  # left in place
    assert (root / "old.log").read_bytes() == b"log" and not (root / "Docs" / "old.log").exists()  # op 1 reversed
    assert not (root / ".vaultkeeper_trash").exists() and result["warnings"] == []  # its empty trash folders removed
    assert statuses(log, batch_id) == ["rolled_back", "failed"]
