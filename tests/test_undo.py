"""undo_batch (with dry run), list_history, recover_batch and the RunLock. Step 10.

Every test builds its own root and database under tmp_path; the real sandbox and data/ are never used.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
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
from vaultkeeper.fileops import manage as mg
from vaultkeeper.fileops.batch import BatchProposer
from vaultkeeper.fileops.manage import BatchManager
from vaultkeeper.fileops.runlock import EXECUTOR_BUSY, RunLock, lock_path_for
from vaultkeeper.fileops.txlog import TransactionLog

WINDOWS = os.name == "nt"
windows_only = pytest.mark.skipif(not WINDOWS, reason="Windows (case-insensitive NTFS) behavior")
TRASH = ".vaultkeeper_trash"


class Clock:
    def __init__(self) -> None:
        self.now = datetime.fromisoformat("2026-11-26T10:00:00+00:00")

    def __call__(self) -> datetime:
        return self.now

    def advance(self, minutes: float) -> None:
        self.now += timedelta(minutes=minutes)


class Crash(BaseException):
    """Stands in for the process dying: not an Exception, so nothing in the executor catches it."""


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
def manager(config: Config, log: TransactionLog) -> BatchManager:
    return BatchManager(config, log=log, lock_timeout=5)


MIXED = [
    {"op": "mkdir", "dst": "Sorted"},
    {"op": "move", "src": "Downloads/b.pdf", "dst": "Sorted"},
    {"op": "rename", "src": "Docs/report.pdf", "dst": "r.pdf"},
    {"op": "trash", "src": "old.log"},
    {"op": "trash", "src": "Empty"},
]


def run_batch(proposer, manager, operations=MIXED) -> str:
    batch_id = proposer.propose_batch(operations)["batch_id"]
    assert manager.execute_batch(batch_id)["state"] == "done"
    return batch_id


def tree(folder: Path, *, trash: bool = False) -> dict[str, bytes | None]:
    """Names (exact case) and contents; the trash folder itself is left out unless asked for."""
    found: dict[str, bytes | None] = {}
    for dirpath, dirnames, filenames in os.walk(folder):
        if not trash:
            dirnames[:] = [d for d in dirnames if not (Path(dirpath) == folder and d == TRASH)]
        for name in dirnames:
            found[Path(dirpath, name).relative_to(folder).as_posix()] = None
        for name in filenames:
            path = Path(dirpath, name)
            found[path.relative_to(folder).as_posix()] = path.read_bytes()
    return found


def statuses(log: TransactionLog, batch_id: str) -> list[str]:
    return [o.status for o in log.get_batch(batch_id).operations]


def db_rows(db_path: Path) -> list[tuple]:
    with sqlite3.connect(db_path) as conn:
        return conn.execute("SELECT * FROM batches").fetchall() + conn.execute("SELECT * FROM operations").fetchall()


def code_of(fn, *args) -> VaultError:
    with pytest.raises(VaultError) as info:
        fn(*args)
    return info.value


def summary(result: dict[str, Any]) -> tuple[list[int], list[tuple[int, str]]]:
    return result["undone"], [(s["seq"], s["code"]) for s in result["skipped"]]


# --- undo ---------------------------------------------------------------------------------------------


def test_full_undo_restores_the_tree(proposer, manager, log, root: Path):
    before = tree(root)
    batch_id = run_batch(proposer, manager)
    result = manager.undo_batch(batch_id)

    assert result["state"] == "undone" and result["dry_run"] is False and result["previous_state"] == "done"
    assert result["undone"] == [5, 4, 3, 2, 1] and result["skipped"] == [] and result["warnings"] == []
    assert tree(root) == before  # names, case and contents
    assert (root / "old.log").read_bytes() == b"log" and (root / "Empty").is_dir()  # trash restored
    assert not (root / TRASH / batch_id).exists()  # the batch's emptied trash folders are gone
    stored = log.get_batch(batch_id)
    assert stored.state == "undone" and stored.undone_at
    assert all(o.status == "undone" and o.undone_at for o in stored.operations)


def test_dry_run_predicts_without_side_effects(proposer, manager, log, root: Path, db_path: Path):
    batch_id = run_batch(proposer, manager)
    files, rows = tree(root, trash=True), db_rows(db_path)
    preview = manager.undo_batch(batch_id, dry_run=True)
    assert tree(root, trash=True) == files and db_rows(db_path) == rows  # nothing changed anywhere
    assert preview["dry_run"] is True and preview["state"] == "undone" and preview["previous_state"] == "done"
    # the mkdir'd folder still holds b.pdf now, but op 2 will move it out first: removable
    assert summary(preview) == ([5, 4, 3, 2, 1], [])
    assert summary(manager.undo_batch(batch_id)) == summary(preview)  # parity with the real undo


def test_dry_run_and_real_undo_agree_on_skips(proposer, manager, log, root: Path):
    batch_id = run_batch(proposer, manager)
    (root / "Sorted" / "user-added.txt").write_bytes(b"mine")  # the created folder will not be empty
    (root / "Docs" / "report.pdf").write_bytes(b"someone took the old name")  # op 3's restore target
    preview = manager.undo_batch(batch_id, dry_run=True)
    real = manager.undo_batch(batch_id)
    assert summary(preview) == summary(real) == ([5, 4, 2], [(3, ex.RESTORE_TARGET_OCCUPIED), (1, ex.DIR_NOT_EMPTY)])
    assert preview["state"] == real["state"] == "partially_undone"
    assert (root / "Docs" / "report.pdf").read_bytes() == b"someone took the old name"  # not overwritten
    assert (root / "Docs" / "r.pdf").read_bytes() == b"report" and (root / "Sorted" / "user-added.txt").exists()


def test_changed_and_missing_entries_are_skipped_and_the_rest_undone(proposer, manager, log, root: Path):
    batch_id = run_batch(proposer, manager)
    (root / "Sorted" / "b.pdf").write_bytes(b"edited after the batch")  # changed
    (root / "Docs" / "r.pdf").unlink()  # missing
    result = manager.undo_batch(batch_id)
    assert summary(result) == ([5, 4], [(3, ex.ITEM_MISSING), (2, ex.ITEM_CHANGED), (1, ex.DIR_NOT_EMPTY)])
    assert result["state"] == "partially_undone"
    assert (root / "Sorted" / "b.pdf").read_bytes() == b"edited after the batch"  # left where it is
    assert (root / "old.log").read_bytes() == b"log" and (root / "Empty").is_dir()
    stored = log.get_batch(batch_id)
    assert stored.state == "partially_undone"
    assert [o.status for o in stored.operations] == ["done", "done", "done", "undone", "undone"]
    assert "ITEM_CHANGED" in stored.operations[1].undo_error and stored.operations[3].undo_error is None


def test_retry_considers_only_operations_still_done(proposer, manager, log, root: Path):
    before = tree(root)
    batch_id = run_batch(proposer, manager)
    (root / "Downloads" / "b.pdf").write_bytes(b"temporary squatter")  # op 2's original place
    first = manager.undo_batch(batch_id)
    assert summary(first) == ([5, 4, 3], [(2, ex.RESTORE_TARGET_OCCUPIED), (1, ex.DIR_NOT_EMPTY)])
    (root / "Downloads" / "b.pdf").unlink()  # the user clears the blocker
    preview = manager.undo_batch(batch_id, dry_run=True)
    second = manager.undo_batch(batch_id)
    assert summary(preview) == summary(second) == ([2, 1], [])  # 3-5 are not considered again
    assert second["state"] == "undone" and second["previous_state"] == "partially_undone"
    assert tree(root) == before
    assert statuses(log, batch_id) == ["undone"] * 5


def test_undo_refusals(proposer, manager, log, config: Config, db_path: Path, tmp_path: Path):
    proposed = proposer.propose_batch([{"op": "mkdir", "dst": "New"}])["batch_id"]
    assert code_of(manager.undo_batch, proposed).code == ex.BATCH_STATE
    done = run_batch(proposer, manager, [{"op": "mkdir", "dst": "Other"}])
    manager.undo_batch(done)
    assert code_of(manager.undo_batch, done).code == ex.BATCH_STATE  # already undone
    assert code_of(manager.undo_batch, "20260101-000000-abcd").code == "BATCH_NOT_FOUND"
    assert code_of(manager.undo_batch, done, "yes").code == "INVALID_ARGUMENT"
    fresh = Config(config_path=config.config_path, allowed_roots=config.allowed_roots, db_path=tmp_path / "none" / "x.db")
    assert code_of(BatchManager(fresh).undo_batch, done).code == "BATCH_NOT_FOUND"
    assert not (tmp_path / "none").exists()


def test_interrupted_undo_resumes_and_recognizes_restored_entries(proposer, manager, log, root: Path, monkeypatch):
    before = tree(root)
    batch_id = run_batch(proposer, manager, [{"op": "move", "src": "old.log", "dst": "Docs"}, {"op": "move", "src": "Downloads/a.png", "dst": "Images"}])
    real = log.set_operation_status
    crashed: list[bool] = []

    def crash_on_first_undone(op_id, expected, new, **kwargs):
        if new == "undone" and not crashed:
            crashed.append(True)
            raise Crash()  # op 2 was moved back, but the process died before recording it
        return real(op_id, expected, new, **kwargs)

    monkeypatch.setattr(log, "set_operation_status", crash_on_first_undone)
    with pytest.raises(Crash):
        manager.undo_batch(batch_id)
    assert log.get_batch(batch_id).state == "undoing" and statuses(log, batch_id) == ["done", "done"]
    result = manager.undo_batch(batch_id)  # resumes the interrupted undo
    assert result["previous_state"] == "undoing" and result["state"] == "undone"
    assert result["operations"][1]["note"] == "already back at its original location"
    assert tree(root) == before


@windows_only
def test_windows_case_only_rename_is_undone(proposer, manager, root: Path):
    batch_id = run_batch(proposer, manager, [{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}])
    assert manager.undo_batch(batch_id)["state"] == "undone"
    assert "notes.txt" in os.listdir(root / "Downloads") and "Notes.txt" not in os.listdir(root / "Downloads")


@windows_only
def test_windows_stuck_case_only_undo_is_recorded_and_retried(proposer, manager, log, root: Path, monkeypatch):
    batch_id = run_batch(proposer, manager, [{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}])
    real = fsops.rename_noreplace

    def stuck(src, dst):
        if ".vk-case-" in Path(src).name:
            raise PermissionError(13, "denied")  # second leg and its recovery fail
        real(src, dst)

    monkeypatch.setattr(fsops, "rename_noreplace", stuck)
    first = manager.undo_batch(batch_id)
    temp = Path(first["skipped"][0]["location"])
    assert first["state"] == "partially_undone" and ".vk-case-" in temp.name and temp.read_bytes() == b"notes"
    assert log.get_batch(batch_id).operations[0].actual_dst == temp.as_posix()  # the log knows where it is
    monkeypatch.setattr(fsops, "rename_noreplace", real)
    second = manager.undo_batch(batch_id)  # retried from the recorded temporary location
    assert second["state"] == "undone" and sorted(os.listdir(root / "Downloads")) == ["a.png", "b.pdf", "notes.txt"]


# --- history ------------------------------------------------------------------------------------------


def test_history_without_a_database_is_empty_and_creates_none(config: Config, tmp_path: Path):
    fresh = Config(config_path=config.config_path, allowed_roots=config.allowed_roots, db_path=tmp_path / "nodb" / "vk.db")
    assert BatchManager(fresh).list_history() == {"batches": [], "limit": 10}
    assert not (tmp_path / "nodb").exists()


def test_history_is_newest_first_and_bounded(proposer, manager, clock: Clock):
    ids = []
    for name in ("A", "B", "C"):
        ids.append(proposer.propose_batch([{"op": "mkdir", "dst": name}])["batch_id"])
        clock.advance(1)
    manager.execute_batch(ids[0])
    two = manager.list_history(2)
    assert [b["batch_id"] for b in two["batches"]] == [ids[2], ids[1]] and two["limit"] == 2
    every = manager.list_history(5000)
    assert every["limit"] == 1000 and [b["batch_id"] for b in every["batches"]] == ids[::-1]
    first = every["batches"][-1]
    assert first["state"] == "done" and first["summary"] == "1 mkdir" and first["op_count"] == 1
    for bad in (0, -1, True, "3"):
        assert code_of(manager.list_history, bad).code == "INVALID_ARGUMENT"


# --- recovery -----------------------------------------------------------------------------------------


def crash_at(monkeypatch, predicate, *, after: bool, target: str = "rename_noreplace"):
    """Kill the 'process' inside an fsops call matching predicate, before or after the real call."""
    real = getattr(fsops, target)

    def wrapper(*args):
        hit = predicate(*[Path(a) for a in args])
        if hit and not after:
            raise Crash()
        real(*args)
        if hit and after:
            raise Crash()

    monkeypatch.setattr(fsops, target, wrapper)
    return real


RECOVERY_BATCH = [
    {"op": "mkdir", "dst": "New"},
    {"op": "move", "src": "Downloads/a.png", "dst": "New"},
    {"op": "trash", "src": "old.log"},
]


@pytest.mark.parametrize("after", [False, True], ids=["just-before-the-mutation", "just-after-the-mutation"])
def test_recovery_after_an_interruption(proposer, manager, log, root: Path, monkeypatch, after: bool):
    before = tree(root)
    batch_id = proposer.propose_batch(RECOVERY_BATCH)["batch_id"]
    real = crash_at(monkeypatch, lambda s, d: s.name == "old.log", after=after)
    with pytest.raises(Crash):
        manager.execute_batch(batch_id)
    monkeypatch.setattr(fsops, "rename_noreplace", real)
    assert log.get_batch(batch_id).state == "executing" and statuses(log, batch_id) == ["done", "done", "in_progress"]
    assert manager.interrupted_batches() == [batch_id]

    result = manager.recover_batch(batch_id)
    expected = "ran" if after else "not_run"
    assert [(r["seq"], r["outcome"]) for r in result["reconciled"]] == [(3, expected)]
    assert result["state"] == "rolled_back" and result["manual_review"] == []
    assert result["rollback"]["reverted"] == ([3, 2, 1] if after else [2, 1])
    assert tree(root) == before and not (root / TRASH / batch_id).exists()
    assert statuses(log, batch_id) == ["rolled_back", "rolled_back", "rolled_back" if after else "pending"]
    assert log.get_batch(batch_id).state == "rolled_back" and manager.interrupted_batches() == []


def test_recovery_cannot_prove_an_interrupted_mkdir(proposer, manager, log, root: Path, monkeypatch):
    batch_id = proposer.propose_batch(RECOVERY_BATCH)["batch_id"]
    crash_at(monkeypatch, lambda p: p.name == "New", after=True, target="mkdir_new")
    with pytest.raises(Crash):
        manager.execute_batch(batch_id)
    result = manager.recover_batch(batch_id)
    assert result["state"] == "failed"
    review = result["manual_review"]
    assert [(m["seq"], m["op"]) for m in review] == [(1, "mkdir")]
    assert "nothing recorded proves" in review[0]["reason"] and review[0]["locations"] == [(root / "New").as_posix()]
    assert (root / "New").is_dir()  # preserved for review, NOT removed
    assert result["rollback"]["complete"] is False  # something is left for manual review: not complete
    stored = log.get_batch(batch_id)
    assert stored.state == "failed" and stored.operations[0].status == "failed" and "AMBIGUOUS" in stored.operations[0].error


def test_recovery_with_both_endpoints_present_is_ambiguous(proposer, manager, log, root: Path, monkeypatch):
    batch_id = proposer.propose_batch(RECOVERY_BATCH)["batch_id"]
    crash_at(monkeypatch, lambda s, d: s.name == "a.png", after=False)
    with pytest.raises(Crash):
        manager.execute_batch(batch_id)
    (root / "New" / "a.png").write_bytes(b"appeared at the destination")  # src unchanged AND dst present
    result = manager.recover_batch(batch_id)
    assert result["state"] == "failed" and [m["seq"] for m in result["manual_review"]] == [2]
    assert result["rollback"]["complete"] is False
    assert (root / "Downloads" / "a.png").read_bytes() == b"png"  # both entries preserved
    assert (root / "New" / "a.png").read_bytes() == b"appeared at the destination"
    # op 1 (mkdir New) is verified, but New is not empty, so it stays too
    assert [(n["seq"], n["code"]) for n in result["rollback"]["not_reverted"]] == [(1, ex.DIR_NOT_EMPTY)]


@windows_only
def test_recovery_finds_a_case_only_rename_stopped_at_its_temporary_name(proposer, manager, log, root: Path, monkeypatch):
    batch_id = proposer.propose_batch([{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}])["batch_id"]
    crash_at(monkeypatch, lambda s, d: ".vk-case-" in s.name, after=False)  # dies between the two legs
    with pytest.raises(Crash):
        manager.execute_batch(batch_id)
    result = manager.recover_batch(batch_id)
    assert result["state"] == "failed"
    review = result["manual_review"][0]
    assert review["seq"] == 1 and "unrecorded temporary name" in review["reason"]
    temp = Path(review["locations"][0])
    assert ".vk-case-" in temp.name and temp.read_bytes() == b"notes"  # preserved, and we say where


def test_recovery_refuses_a_batch_that_is_not_executing(proposer, manager):
    batch_id = proposer.propose_batch([{"op": "mkdir", "dst": "New"}])["batch_id"]
    assert code_of(manager.recover_batch, batch_id).code == ex.BATCH_STATE


def test_recovery_cannot_interfere_with_a_live_run(config: Config, proposer, manager, log, db_path: Path, clock: Clock, root: Path, monkeypatch):
    batch_id = proposer.propose_batch([{"op": "move", "src": "old.log", "dst": "Docs"}])["batch_id"]
    inside, release = threading.Event(), threading.Event()
    real = fsops.rename_noreplace

    def slow(src, dst):
        inside.set()
        assert release.wait(10)
        real(src, dst)

    monkeypatch.setattr(fsops, "rename_noreplace", slow)
    results: dict[str, Any] = {}
    runner = threading.Thread(target=lambda: results.update(run=manager.execute_batch(batch_id)))
    runner.start()
    assert inside.wait(10)  # the live run is mid-operation, holding the RunLock
    with TransactionLog.open(db_path, clock=clock) as other:  # a second caller with its own connection
        recoverer = BatchManager(config, log=other)
        assert other.get_batch(batch_id).state == "executing"
        assert code_of(recoverer.recover_batch, batch_id).code == EXECUTOR_BUSY
        assert other.get_batch(batch_id).state == "executing"  # untouched
    release.set()
    runner.join(10)
    assert results["run"]["state"] == "done" and (root / "Docs" / "old.log").exists()


def test_a_lock_held_by_another_process_blocks_recovery_until_it_exits(proposer, manager, log, db_path: Path, root: Path, monkeypatch):
    batch_id = proposer.propose_batch([{"op": "move", "src": "old.log", "dst": "Docs"}])["batch_id"]
    real = crash_at(monkeypatch, lambda s, d: True, after=False)
    with pytest.raises(Crash):
        manager.execute_batch(batch_id)
    monkeypatch.setattr(fsops, "rename_noreplace", real)

    src_dir = Path(mg.__file__).resolve().parents[2]
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; from pathlib import Path; from vaultkeeper.fileops.runlock import RunLock\n"
         "with RunLock(Path(sys.argv[1])).held(timeout=5):\n"
         "    print('locked', flush=True); sys.stdin.readline()",
         str(lock_path_for(db_path))],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONPATH": str(src_dir) + os.pathsep + os.environ.get("PYTHONPATH", "")},
    )
    try:
        assert holder.stdout.readline().strip() == "locked"
        assert not RunLock(lock_path_for(db_path)).is_free()
        assert code_of(manager.recover_batch, batch_id).code == EXECUTOR_BUSY  # another process is live
    finally:
        holder.kill()  # the "live executor" dies: the OS releases its lock
        holder.wait(10)
    # The OS releases a dead process's lock asynchronously; on Windows that can lag the process exit
    # slightly (seen once: EXECUTOR_BUSY right after kill). Recovery never waits by design, so wait here.
    lock = RunLock(lock_path_for(db_path))
    deadline = time.monotonic() + 10
    while not lock.is_free():
        assert time.monotonic() < deadline, "the dead process's lock was never released"
        time.sleep(0.05)
    assert manager.recover_batch(batch_id)["state"] == "rolled_back"
    assert (root / "old.log").read_bytes() == b"log"


def test_executions_wait_for_each_other(config: Config, proposer, manager, log, db_path: Path, clock: Clock, monkeypatch):
    first = proposer.propose_batch([{"op": "move", "src": "old.log", "dst": "Docs"}])["batch_id"]
    second = proposer.propose_batch([{"op": "move", "src": "Downloads/a.png", "dst": "Images"}])["batch_id"]
    inside, release = threading.Event(), threading.Event()
    real = fsops.rename_noreplace

    def slow(src, dst):
        if Path(src).name == "old.log":
            inside.set()
            assert release.wait(10)
        real(src, dst)

    monkeypatch.setattr(fsops, "rename_noreplace", slow)
    results: dict[str, Any] = {}
    runner = threading.Thread(target=lambda: results.update(first=manager.execute_batch(first)))
    runner.start()
    assert inside.wait(10)
    with TransactionLog.open(db_path, clock=clock) as other:
        impatient = BatchManager(config, log=other, lock_timeout=0.2)
        assert code_of(impatient.execute_batch, second).code == EXECUTOR_BUSY
        assert other.get_batch(second).state == "proposed"  # not claimed: it can simply be retried
    release.set()
    runner.join(10)
    assert results["first"]["state"] == "done" and manager.execute_batch(second)["state"] == "done"


# --- correction pass ------------------------------------------------------------------------------------


def make_link(link: Path, target: Path) -> None:
    if WINDOWS:
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
        if done.returncode != 0:
            pytest.skip("could not create a junction")
    else:
        os.symlink(target, link, target_is_directory=True)


def count_renames(monkeypatch) -> list:
    calls: list = []
    real = fsops.rename_noreplace

    def spy(src, dst):
        calls.append((Path(src), Path(dst)))
        real(src, dst)

    monkeypatch.setattr(fsops, "rename_noreplace", spy)
    return calls


def fail_writes(monkeypatch, log: TransactionLog, *, new: str, seq: int, times: int = 1) -> list:
    """Make the next `times` writes of status `new` for operation `seq` fail like a broken disk."""
    real = log.set_operation_status
    failures: list = []

    def flaky(op_id, expected, status, **kwargs):
        if status == new and op_id.endswith(f"#{seq}") and len(failures) < times:
            failures.append(op_id)
            raise VaultError("DB_ERROR", "disk I/O error")
        return real(op_id, expected, status, **kwargs)

    monkeypatch.setattr(log, "set_operation_status", flaky)
    return failures


def test_dry_run_counts_nested_created_folders_as_removable(proposer, manager, log, root: Path, db_path: Path):
    before = tree(root)
    batch_id = run_batch(
        proposer,
        manager,
        [{"op": "mkdir", "dst": "outer"}, {"op": "mkdir", "dst": "outer/inner"}, {"op": "move", "src": "Downloads/a.png", "dst": "outer/inner"}],
    )
    files, rows = tree(root, trash=True), db_rows(db_path)
    preview = manager.undo_batch(batch_id, dry_run=True)
    assert tree(root, trash=True) == files and db_rows(db_path) == rows  # no side effects
    # inner is emptied by op 3, and outer by removing inner: both removable
    assert summary(preview) == ([3, 2, 1], []) and preview["state"] == "undone"
    real = manager.undo_batch(batch_id)
    assert summary(real) == summary(preview) and tree(root) == before


def test_undo_stays_resumable_when_an_undone_row_cannot_be_written(proposer, manager, log, root: Path, monkeypatch):
    before = tree(root)
    batch_id = run_batch(proposer, manager, [{"op": "move", "src": "old.log", "dst": "Docs"}, {"op": "move", "src": "Downloads/a.png", "dst": "Images"}])
    fail_writes(monkeypatch, log, new="undone", seq=2)
    first = manager.undo_batch(batch_id)
    assert first["state"] == "undoing" and any("could not be recorded" in w for w in first["warnings"])
    assert tree(root) == before  # both entries really are back
    assert log.get_batch(batch_id).state == "undoing"  # NOT persisted as undone over a wrong row
    assert statuses(log, batch_id) == ["undone", "done"]

    monkeypatch.undo()  # the disk works again
    renames = count_renames(monkeypatch)
    second = manager.undo_batch(batch_id)
    assert second["state"] == "undone" and second["previous_state"] == "undoing"
    assert second["operations"][1]["note"] == "already back at its original location"
    assert renames == []  # the completed filesystem change was NOT repeated
    assert statuses(log, batch_id) == ["undone", "undone"] and log.get_batch(batch_id).state == "undone"
    assert tree(root) == before


@pytest.mark.parametrize("failing", ["rolled_back", "done"])
def test_recovery_stays_resumable_when_a_required_row_cannot_be_written(proposer, manager, log, root: Path, monkeypatch, failing: str):
    before = tree(root)
    batch_id = proposer.propose_batch(RECOVERY_BATCH)["batch_id"]
    real = crash_at(monkeypatch, lambda s, d: s.name == "old.log", after=True)
    with pytest.raises(Crash):
        manager.execute_batch(batch_id)
    monkeypatch.setattr(fsops, "rename_noreplace", real)

    # 'rolled_back' for op 2 fails once; or recording op 3 as 'done' (reconciled: it ran) fails twice
    if failing == "rolled_back":
        fail_writes(monkeypatch, log, new="rolled_back", seq=2, times=1)
    else:
        fail_writes(monkeypatch, log, new="done", seq=3, times=2)
    first = manager.recover_batch(batch_id)
    assert first["state"] == "executing" and any("recover_batch again" in w for w in first["warnings"])
    assert log.get_batch(batch_id).state == "executing"  # NOT persisted as rolled_back
    assert tree(root) == before  # the filesystem was still fully restored

    monkeypatch.undo()
    renames = count_renames(monkeypatch)
    second = manager.recover_batch(batch_id)
    assert second["state"] == "rolled_back" and second["rollback"]["complete"] is True
    assert renames == []  # nothing on disk was moved again
    assert log.get_batch(batch_id).state == "rolled_back"
    assert all(s in ("rolled_back", "pending") for s in statuses(log, batch_id))
    assert tree(root) == before


def test_already_restored_evidence_must_be_inside_the_roots(proposer, manager, log, root: Path, tmp_path: Path):
    batch_id = run_batch(proposer, manager, [{"op": "move", "src": "Downloads/a.png", "dst": "Images"}])
    outside = tmp_path / "outside"
    outside.mkdir()
    os.rename(root / "Images" / "a.png", outside / "a.png")  # the very entry, now outside the roots
    os.rename(root / "Downloads", tmp_path / "real_downloads")
    make_link(root / "Downloads", outside)  # so Downloads/a.png "looks" restored, through a link
    result = manager.undo_batch(batch_id)
    assert result["undone"] == [] and [s["seq"] for s in result["skipped"]] == [1]  # not trusted as restored
    assert result["state"] == "partially_undone" and statuses(log, batch_id) == ["done"]
    assert (outside / "a.png").read_bytes() == b"png"


def test_recovery_evidence_must_be_verified(proposer, manager, log, root: Path, tmp_path: Path, monkeypatch):
    batch_id = proposer.propose_batch(RECOVERY_BATCH)["batch_id"]
    crash_at(monkeypatch, lambda s, d: s.name == "a.png", after=False)
    with pytest.raises(Crash):
        manager.execute_batch(batch_id)
    outside = tmp_path / "outside"
    outside.mkdir()
    os.rename(root / "Downloads", outside / "Downloads")
    make_link(root / "Downloads", outside / "Downloads")  # the source's folder is now a link out of the root
    result = manager.recover_batch(batch_id)
    review = {m["seq"]: m for m in result["manual_review"]}
    assert list(review) == [2] and "could not be verified" in review[2]["reason"]
    assert result["state"] == "failed" and result["rollback"]["complete"] is False
    assert (outside / "Downloads" / "a.png").read_bytes() == b"png"  # untouched


def test_recovery_retry_keeps_earlier_unresolved_outcomes(proposer, manager, log, root: Path, monkeypatch):
    """An ambiguous mkdir is persisted as failed, but the final batch-state write fails. The retry
    must still report the earlier ambiguity: incomplete, failed, folder preserved."""
    batch_id = proposer.propose_batch(RECOVERY_BATCH)["batch_id"]
    crash_at(monkeypatch, lambda p: p.name == "New", after=True, target="mkdir_new")
    with pytest.raises(Crash):
        manager.execute_batch(batch_id)

    real_state = log.set_batch_state

    def final_state_fails(batch, expected, new, **kwargs):
        if new in ("failed", "rolled_back"):
            raise VaultError("DB_ERROR", "disk I/O error")
        return real_state(batch, expected, new, **kwargs)

    monkeypatch.setattr(log, "set_batch_state", final_state_fails)
    first = manager.recover_batch(batch_id)
    assert first["state"] == "executing" and first["rollback"]["complete"] is False
    assert log.get_batch(batch_id).state == "executing" and statuses(log, batch_id)[0] == "failed"

    monkeypatch.setattr(log, "set_batch_state", real_state)
    second = manager.recover_batch(batch_id)
    assert second["state"] == "failed" and second["rollback"]["complete"] is False  # NOT forgotten
    earlier = second["manual_review"]
    assert [(m["seq"], m.get("earlier")) for m in earlier] == [(1, True)] and "AMBIGUOUS" in earlier[0]["reason"]
    assert (root / "New").is_dir()  # still preserved for review
    assert log.get_batch(batch_id).state == "failed"


@windows_only
def test_windows_stuck_case_only_undo_is_found_even_if_logging_its_location_failed(proposer, manager, log, root: Path, monkeypatch):
    batch_id = run_batch(proposer, manager, [{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}])
    real_rename = fsops.rename_noreplace

    def stuck(src, dst):
        if ".vk-case-" in Path(src).name:
            raise PermissionError(13, "denied")  # the second leg AND its recovery leg fail
        real_rename(src, dst)

    def skip_not_recorded(*args, **kwargs):
        raise VaultError("DB_ERROR", "disk I/O error")  # ...and the surviving path is not logged

    monkeypatch.setattr(fsops, "rename_noreplace", stuck)
    monkeypatch.setattr(log, "record_undo_skip", skip_not_recorded)
    first = manager.undo_batch(batch_id)
    temp = Path(first["skipped"][0]["location"])
    assert temp.name == f".vk-case-{batch_id}-1-r.tmp" and temp.read_bytes() == b"notes"
    stored = log.get_batch(batch_id).operations[0]
    assert stored.status == "done" and stored.actual_dst == (root / "Downloads" / "Notes.txt").as_posix()  # stale in the log

    monkeypatch.undo()  # renames and logging work again
    second = manager.undo_batch(batch_id)
    assert second["state"] == "undone" and second["undone"] == [1]
    assert sorted(os.listdir(root / "Downloads")) == ["a.png", "b.pdf", "notes.txt"]  # found and restored
    assert (root / "Downloads" / "notes.txt").read_bytes() == b"notes"
    assert statuses(log, batch_id) == ["undone"]


@windows_only
def test_windows_case_only_rename_of_a_long_valid_name(proposer, manager, log, root: Path):
    """A 244-character name is valid (limit 255), but name + the old '<name>.vk-case-...' suffix was
    not: the temporary basename must not depend on the entry's name."""
    long_name = "n" * 240 + ".txt"
    try:
        (root / "Downloads" / long_name).write_bytes(b"long")
    except OSError:
        pytest.skip("long paths are not enabled on this system")
    new_name = "N" + long_name[1:]
    batch_id = run_batch(proposer, manager, [{"op": "rename", "src": f"Downloads/{long_name}", "dst": new_name}])
    assert new_name in os.listdir(root / "Downloads") and long_name not in os.listdir(root / "Downloads")
    result = manager.undo_batch(batch_id)
    assert result["state"] == "undone"
    names = os.listdir(root / "Downloads")
    assert long_name in names and new_name not in names and not [n for n in names if n.startswith(".vk-case-")]


@windows_only
def test_windows_recovery_finds_a_stuck_case_only_reversal_after_a_failed_status_write(proposer, manager, log, root: Path, monkeypatch):
    batch_id = proposer.propose_batch(
        [{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}, {"op": "move", "src": "old.log", "dst": "Docs"}]
    )["batch_id"]
    real = crash_at(monkeypatch, lambda s, d: s.name == "old.log", after=False)
    with pytest.raises(Crash):
        manager.execute_batch(batch_id)  # op 1 done (case-only), op 2 interrupted before its rename

    def stuck(src, dst):
        if Path(src).name.startswith(".vk-case-"):
            raise PermissionError(13, "denied")  # the reversal's second leg AND its recovery leg fail
        real(src, dst)

    monkeypatch.setattr(fsops, "rename_noreplace", stuck)
    fail_writes(monkeypatch, log, new="rollback_failed", seq=1)  # ...and recording where it is fails
    first = manager.recover_batch(batch_id)
    temp = root / "Downloads" / f".vk-case-{batch_id}-1-r.tmp"
    assert first["state"] == "executing" and temp.read_bytes() == b"notes"
    assert log.get_batch(batch_id).operations[0].status == "done"  # the log still points at Notes.txt

    monkeypatch.undo()  # renames and logging work again
    second = manager.recover_batch(batch_id)
    assert second["state"] == "rolled_back" and second["rollback"] == {"complete": True, "reverted": [1], "not_reverted": []}
    assert sorted(os.listdir(root / "Downloads")) == ["a.png", "b.pdf", "notes.txt"]  # found, verified, restored
    assert (root / "old.log").read_bytes() == b"log"
    assert statuses(log, batch_id) == ["rolled_back", "pending"] and log.get_batch(batch_id).state == "rolled_back"
