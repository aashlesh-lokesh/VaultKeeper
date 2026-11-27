"""execute_batch: run a stored proposal, with expiry, stale checks and automatic rollback (D15).

Order of events for one call:

  1. load the batch; it must be 'proposed' (BATCH_STATE) and not past expires_at (-> 'expired',
     BATCH_EXPIRED)
  2. PREFLIGHT the whole batch against the live filesystem without touching it: every source is
     re-resolved through PathGuard to the SAME canonical path with the SAME fingerprint (folders'
     mtime_ns included), every target to the SAME canonical path and still free, parents exist or
     come from an earlier mkdir, and the trash location is still trusted. Any problem -> 'stale',
     BATCH_STALE listing every problem; nothing was touched.
  3. CLAIM it: TransactionLog.start_execution moves proposed -> executing in one transaction that
     also re-checks expiry (with the clock read under the write lock), so two callers cannot both
     run it and time cannot slip in between.
  4. for each operation in seq order:
       commit 'in_progress'  (write-ahead: the log shows what was underway)
       re-check that operation against the live filesystem (same checks as the preflight)
       mutate with a no-overwrite primitive (fsops)
       remember the change IN MEMORY  <- before anything else, so a failing fingerprint or log
                                         write after a successful mutation still gets it rolled back
       take the result fingerprint; without one the operation FAILS (success needs proof)
       commit 'done' with actual_dst and result_fp
  5. on any failure: reverse every applied change in reverse order. Each reversal re-checks its
     endpoints first (PathGuard for ordinary paths, the trusted-trash chain for trash), verifies the
     item, refuses occupied restore targets and removes only folders this run provably created that
     are still empty. A reversal that cannot be checked or done is reported, and the earlier ones are
     still attempted. Then 'rolled_back' if everything was reversed, else 'failed'.

Process-crash recovery is NOT done here (D15 documents what an interrupted record means).
"""

from __future__ import annotations

import os
import stat
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from vaultkeeper.common.config import Config, is_within
from vaultkeeper.common.errors import INVALID_ARGUMENT, VaultError
from vaultkeeper.common.paths import NOT_FOUND, PathError, PathGuard, SafePath, is_link_stat, is_ordinary_stat
from vaultkeeper.fileops import fsops
from vaultkeeper.fileops.runlock import DEFAULT_TIMEOUT, RunLock, lock_path_for
from vaultkeeper.fileops.txlog import BATCH_NOT_FOUND, BatchRecord, LazyLog, OperationRecord, TransactionLog

# Whole-call errors
BATCH_STATE = "BATCH_STATE"
BATCH_EXPIRED = "BATCH_EXPIRED"
BATCH_STALE = "BATCH_STALE"
# Per-operation codes (PathGuard codes such as NOT_FOUND or SYMLINK_NOT_SUPPORTED also appear)
SOURCE_CHANGED = "SOURCE_CHANGED"  # fingerprint differs from the approved one
PATH_CHANGED = "PATH_CHANGED"  # the path now resolves to a different canonical location
TARGET_EXISTS = "TARGET_EXISTS"
PARENT_MISSING = "PARENT_MISSING"
TRASH_UNAVAILABLE = "TRASH_UNAVAILABLE"
UNSUPPORTED_OPERATION = "UNSUPPORTED_OPERATION"  # no atomic no-overwrite rename here
RESULT_UNVERIFIED = "RESULT_UNVERIFIED"  # the change happened but its result could not be inspected
OS_ERROR = "OS_ERROR"
LOG_ERROR = "LOG_ERROR"
# Rollback codes
ITEM_MISSING = "ITEM_MISSING"
ITEM_CHANGED = "ITEM_CHANGED"
RESTORE_TARGET_OCCUPIED = "RESTORE_TARGET_OCCUPIED"
DIR_NOT_EMPTY = "DIR_NOT_EMPTY"
UNVERIFIED = "UNVERIFIED"  # cannot establish the entry is the one this run made: left in place


def _posix(path: Path) -> str:
    return path.as_posix()


def _key(path: Path) -> str:
    return os.path.normcase(str(path))


class _Mismatch(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class _CaseStuck(OSError):
    """A Windows case-only rename failed on its second leg AND could not be put back: the entry is
    at a temporary name in the same folder. `location` says where."""

    def __init__(self, location: Path, cause: BaseException):
        super().__init__(f"case-only rename interrupted; the entry is now at '{location.name}': {cause}")
        self.location = location


class BatchStale(VaultError):
    def __init__(self, batch_id: str, problems: list[dict[str, Any]]):
        lines = "; ".join(f"op {p['seq']} ({p['op']}): {p['code']}: {p['message']}" for p in problems)
        super().__init__(
            BATCH_STALE,
            f"batch '{batch_id}' no longer matches the filesystem it was proposed for "
            f"({len(problems)} problem(s)); nothing was changed. Propose it again. {lines}",
        )
        self.problems = problems


@dataclass(frozen=True)
class _Checked:
    source: SafePath | None
    target: Path
    case_only: bool


@dataclass
class _Applied:
    op: OperationRecord
    src: Path | None
    dst: Path  # where the entry is now (or the folder that was created)
    root: Path  # the allowed root it lives in
    case_only: bool
    identity: dict[str, Any] | None = None  # the result fingerprint, once taken
    logged: bool = False  # 'done' committed for it

    @property
    def verified(self) -> bool:
        return self.identity is not None


@dataclass
class _TrashDir:
    path: Path
    root: Path
    fp: dict[str, Any] | None  # None: created, but it could not be inspected -> never removed


@dataclass
class _Outcome:
    code: str
    reason: str
    location: Path


@dataclass
class _Run:
    batch: BatchRecord
    applied: list[_Applied] = field(default_factory=list)
    trash_dirs: list[_TrashDir] = field(default_factory=list)  # created by this run
    status: dict[int, str] = field(default_factory=dict)
    actual: dict[int, str] = field(default_factory=dict)
    errors: dict[int, str] = field(default_factory=dict)
    log_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def ours(self, path: Path) -> _TrashDir | None:
        return next((t for t in self.trash_dirs if _key(t.path) == _key(path)), None)


class BatchExecutor:
    """Runs proposed batches. The claim and the whole run happen while holding the RunLock (an OS
    lock next to the database), so at most one run is live per log, across threads AND processes,
    and recovery can tell a live run from an interrupted one (D16)."""

    def __init__(
        self,
        config: Config,
        guard: PathGuard | None = None,
        *,
        log: TransactionLog | None = None,
        log_provider: Callable[[bool], TransactionLog | None] | None = None,
        lock_timeout: float = DEFAULT_TIMEOUT,
    ):
        self.config = config
        self.guard = guard or PathGuard.from_config(config)
        if log is not None:
            self._provider: Callable[[bool], TransactionLog | None] = lambda _create: log
        else:
            self._provider = log_provider or LazyLog(config).get
        self.lock_timeout = lock_timeout

    @staticmethod
    def run_lock(log: TransactionLog) -> RunLock:
        return RunLock(lock_path_for(log.path))

    # -- the tool ----------------------------------------------------------------------------------

    def execute_batch(self, batch_id: Any) -> dict[str, Any]:
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise VaultError(INVALID_ARGUMENT, "batch_id must be a non-empty string")
        log = self._provider(False)  # never creates a database just to say "not found"
        if log is None:
            raise VaultError(BATCH_NOT_FOUND, f"batch '{batch_id}' does not exist")
        batch = log.get_batch(batch_id)
        if batch is None:
            raise VaultError(BATCH_NOT_FOUND, f"batch '{batch_id}' does not exist")
        if batch.state != "proposed":
            raise VaultError(BATCH_STATE, f"batch '{batch_id}' is {batch.state}; only a proposed batch can be executed")
        if log.now() >= datetime.fromisoformat(batch.expires_at):
            if not log.set_batch_state(batch_id, "proposed", "expired", error=f"expired at {batch.expires_at}"):
                self._raise_state(log, batch_id)  # someone else changed it first: report what it IS
            raise VaultError(BATCH_EXPIRED, f"batch '{batch_id}' expired at {batch.expires_at}; nothing was changed. Propose it again.")

        problems = self._preflight(batch)
        if problems:
            summary = "; ".join(f"op {p['seq']}: {p['code']}" for p in problems)
            if not log.set_batch_state(batch_id, "proposed", "stale", error=summary):
                self._raise_state(log, batch_id)
            raise BatchStale(batch_id, problems)

        # The claim and the whole run happen under the RunLock: a live run always holds it.
        with self.run_lock(log).held(timeout=self.lock_timeout):
            claim = log.start_execution(batch_id)  # atomic: proposed -> executing, unless expired
            if claim == "expired":
                raise VaultError(BATCH_EXPIRED, f"batch '{batch_id}' expired before execution started; nothing was changed")
            if claim != "claimed":
                raise VaultError(BATCH_STATE, f"batch '{batch_id}' is {claim}; another caller already started it")
            return self._run(log, batch)

    @staticmethod
    def _raise_state(log: TransactionLog, batch_id: str) -> None:
        current = log.get_batch(batch_id)
        state = current.state if current else "missing"
        raise VaultError(BATCH_STATE, f"batch '{batch_id}' is {state}; only a proposed batch can be executed")

    # -- checks (preflight and per-operation) --------------------------------------------------------

    def _preflight(self, batch: BatchRecord) -> list[dict[str, Any]]:
        planned: set[str] = set()  # folders earlier mkdirs of this batch will create
        problems: list[dict[str, Any]] = []
        for op in batch.operations:
            try:
                if op.op != "mkdir" and fsops.NOREPLACE_PRIMITIVE is None:
                    raise _Mismatch(UNSUPPORTED_OPERATION, "this platform has no atomic no-overwrite rename")
                self._check(op, batch.batch_id, planned, created_trash=())
            except _Mismatch as exc:
                problems.append({"seq": op.seq, "op": op.op, "code": exc.code, "message": exc.message})
            if op.op == "mkdir":
                planned.add(_key(Path(op.dst)))
        return problems

    def _check(
        self,
        op: OperationRecord,
        batch_id: str,
        planned: set[str],
        created_trash: tuple[Path, ...] | list[Path],
    ) -> _Checked:
        try:
            if op.op == "mkdir":
                target = self._target(op.dst)
                if target.exists:
                    raise _Mismatch(TARGET_EXISTS, f"'{target.rel}' now exists")
                self._parent_exists(target.path, planned)
                return _Checked(None, target.path, False)

            source = self._source(op)
            if op.op == "trash":
                slot = self.guard.trash_dir(source.root) / batch_id / str(op.seq)
                expected = slot / source.path.name
                if _posix(expected) != op.dst:
                    raise _Mismatch(PATH_CHANGED, f"the trash destination would now be '{_posix(expected)}'")
                self._trash_chain(source.root, batch_id, op.seq, created_trash)
                return _Checked(source, expected, False)

            target = self._target(op.dst)
            name, old = target.path.name, source.path.name
            case_only = (
                op.op == "rename"
                and target.exists
                and target.existing is not None
                and str(target.existing) == str(source.path)
                and name != old
                and name.casefold() == old.casefold()
            )
            if target.exists and not case_only:
                raise _Mismatch(TARGET_EXISTS, f"'{target.rel}' now exists; nothing is ever overwritten")
            self._parent_exists(target.path, planned)
            return _Checked(source, target.path, case_only)
        except PathError as exc:
            raise _Mismatch(exc.code, exc.message) from exc

    def _source(self, op: OperationRecord) -> SafePath:
        assert op.src is not None
        source = self.guard.resolve_source(op.src)
        if _posix(source.path) != op.src:
            raise _Mismatch(PATH_CHANGED, f"'{op.src}' now resolves to '{_posix(source.path)}'")
        try:
            current = fsops.fingerprint(source.path)
        except OSError as exc:
            raise _Mismatch("PATH_INACCESSIBLE", f"cannot inspect '{source.rel}': {exc.strerror or exc}") from exc
        if current != op.src_fp:
            changed = sorted(k for k in set(current) | set(op.src_fp or {}) if current.get(k) != (op.src_fp or {}).get(k))
            raise _Mismatch(SOURCE_CHANGED, f"'{source.rel}' changed since it was proposed ({', '.join(changed)})")
        return source

    def _target(self, raw: str) -> SafePath:
        target = self.guard.resolve_destination(raw)
        if _posix(target.path) != raw:
            raise _Mismatch(PATH_CHANGED, f"'{raw}' now resolves to '{_posix(target.path)}'")
        return target

    @classmethod
    def _parent_exists(cls, path: Path, planned: set[str]) -> None:
        parent = path.parent
        if _key(parent) in planned:
            return
        st = cls._lstat_or_none(parent)
        if st is None:
            raise _Mismatch(PARENT_MISSING, f"the folder '{parent.name}' no longer exists")
        if is_link_stat(st) or not stat.S_ISDIR(st.st_mode):
            raise _Mismatch(PATH_CHANGED, f"'{parent.name}' is no longer an ordinary folder")

    @staticmethod
    def _root_unchanged(root: Path) -> None:
        """No ancestor of the root was swapped for a link since the guard resolved it."""
        try:
            real_root = os.path.realpath(root, strict=True)
        except OSError as exc:
            raise _Mismatch(TRASH_UNAVAILABLE, f"the root cannot be resolved: {exc}") from exc
        if real_root != str(root):
            raise _Mismatch(TRASH_UNAVAILABLE, f"the root now resolves to '{real_root}'")

    def _trash_chain(self, root: Path, batch_id: str, seq: int, created: tuple[Path, ...] | list[Path]) -> None:
        """The trusted trash path before a trash move: the root is unchanged, <trash> and
        <trash>/<batch_id> are absent or ordinary folders (the batch folder only if this run created
        it), and the slot <trash>/<batch_id>/<seq> does not exist yet."""
        self._root_unchanged(root)
        trash = self.guard.trash_dir(root)
        created_keys = {_key(p) for p in created}
        for level, must_be_new_or_ours in ((trash, False), (trash / batch_id, True), (trash / batch_id / str(seq), None)):
            st = self._lstat_or_none(level)
            if st is None:
                return  # this level and everything below it will be created by the executor
            if must_be_new_or_ours is None:
                raise _Mismatch(TRASH_UNAVAILABLE, f"the trash slot '{level.name}' already exists")
            self._ordinary_dir(level, st)
            if must_be_new_or_ours and _key(level) not in created_keys:
                raise _Mismatch(TRASH_UNAVAILABLE, f"the trash folder for batch '{batch_id}' already exists")

    @staticmethod
    def _ordinary_dir(path: Path, st: os.stat_result | None) -> None:
        if st is None:
            raise _Mismatch(TRASH_UNAVAILABLE, f"the trash location '{path.name}' is missing")
        if is_link_stat(st):
            raise _Mismatch(TRASH_UNAVAILABLE, f"the trash location '{path.name}' is a symlink or junction")
        if not (stat.S_ISDIR(st.st_mode) and is_ordinary_stat(st)):
            raise _Mismatch(TRASH_UNAVAILABLE, f"the trash location '{path.name}' is not an ordinary folder")

    def _trusted_trash_dir(self, path: Path, run: _Run, *, must_be_ours: bool) -> None:
        """`path` is an ordinary folder (never a link) and, if required, the very folder this run
        created (same identity, and inspected when it was created)."""
        self._ordinary_dir(path, self._lstat_or_none(path))
        if must_be_ours:
            mine = run.ours(path)
            if mine is None or mine.fp is None:
                raise _Mismatch(TRASH_UNAVAILABLE, f"cannot establish that the trash folder '{path.name}' was created by this run")
            if not fsops.same_identity(mine.fp, fsops.fingerprint(path)):
                raise _Mismatch(TRASH_UNAVAILABLE, f"the trash folder '{path.name}' is not the one this run created")

    def _trash_chain_present(self, root: Path, batch_id: str, seq: int) -> None:
        """Undo and recovery variant of the trusted chain: the trash folders' identities were not
        recorded in the log, so the chain is trusted by position (VaultKeeper's own, PathGuard-protected
        <trash>/<batch_id>/<seq>, with a unique batch id) and by shape: the root unchanged and every
        level an ordinary folder, never a link."""
        self._root_unchanged(root)
        trash = self.guard.trash_dir(root)
        for level in (trash, trash / batch_id, trash / batch_id / str(seq)):
            self._ordinary_dir(level, self._lstat_or_none(level))

    def _trusted_trash_chain(self, root: Path, batch_id: str, seq: int, run: _Run) -> None:
        """Every level of <trash>/<batch_id>/<seq> exists as an ordinary folder, and the batch and slot
        folders are the very ones this run created. Used right before a trash move and before a trashed
        entry is moved back."""
        self._root_unchanged(root)
        trash = self.guard.trash_dir(root)
        self._trusted_trash_dir(trash, run, must_be_ours=False)
        self._trusted_trash_dir(trash / batch_id, run, must_be_ours=True)
        self._trusted_trash_dir(trash / batch_id / str(seq), run, must_be_ours=True)

    @staticmethod
    def _lstat_or_none(path: Path) -> os.stat_result | None:
        try:
            return os.lstat(path)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise _Mismatch("PATH_INACCESSIBLE", f"cannot inspect '{path.name}': {exc.strerror or exc}") from exc

    # -- running -------------------------------------------------------------------------------------

    def _run(self, log: TransactionLog, batch: BatchRecord) -> dict[str, Any]:
        run = _Run(batch)
        for op in batch.operations:
            run.status[op.seq] = "pending"
        failure: tuple[OperationRecord, str, str] | None = None

        for op in batch.operations:
            try:
                if not log.set_operation_status(op.op_id, "pending", "in_progress"):
                    failure = (op, LOG_ERROR, "the operation was no longer pending")
                    break
            except VaultError as exc:
                failure = (op, LOG_ERROR, f"could not record the start of the operation; it was not attempted: {exc}")
                break
            run.status[op.seq] = "in_progress"

            try:
                checked = self._check(op, batch.batch_id, set(), [t.path for t in run.trash_dirs])
                applied = self._apply(op, checked, run)
            except _Mismatch as exc:
                failure = (op, exc.code, exc.message)
                break
            except _CaseStuck as exc:
                failure = (op, OS_ERROR, str(exc))
                run.actual[op.seq] = _posix(exc.location)
                break
            except fsops.NoAtomicRename as exc:
                failure = (op, UNSUPPORTED_OPERATION, str(exc))
                break
            except OSError as exc:
                failure = (op, OS_ERROR, f"{exc.strerror or exc}")
                break

            try:
                if not log.set_operation_status(
                    op.op_id, "in_progress", "done", actual_dst=_posix(applied.dst), result_fp=applied.identity
                ):
                    raise VaultError(LOG_ERROR, "the operation was no longer in progress")
                applied.logged = True
                run.status[op.seq] = "done"
            except VaultError as exc:
                # The filesystem change HAPPENED but is not in the log: it is in run.applied, so the
                # rollback below reverses it like any other completed change.
                run.status[op.seq] = "done"
                failure = (op, LOG_ERROR, f"applied, but could not record it: {exc}")
                break

        if failure is None:
            try:
                if not log.set_batch_state(batch.batch_id, "executing", "done"):
                    run.log_errors.append("could not mark the batch done: it was no longer executing")
            except VaultError as exc:
                run.log_errors.append(f"could not mark the batch done: {exc}")
            return self._result(run, "done")
        return self._roll_back(log, run, *failure)

    def _apply(self, op: OperationRecord, checked: _Checked, run: _Run) -> _Applied:
        """Mutate, IMMEDIATELY remember the change, then prove the result with a fingerprint.
        Without that proof the operation fails (and is rolled back like any other applied change)."""
        if op.op == "mkdir":
            root = self._root_of(checked.target)
            fsops.mkdir_new(checked.target)
            applied = _Applied(op, None, checked.target, root, False)
        else:
            assert checked.source is not None
            source = checked.source.path
            if op.op == "trash":
                self._make_trash_slot(checked.source.root, run.batch.batch_id, op.seq, run)
                # Final checks right before the move: the whole trusted chain once more, AND the source
                # again (creating the slot takes time; the entry may have been edited or swapped meanwhile).
                self._trusted_trash_chain(checked.source.root, run.batch.batch_id, op.seq, run)
                self._source_unchanged(op, source)
                fsops.rename_noreplace(source, checked.target)
            elif checked.case_only:
                _case_only_rename(source, checked.target, case_temp(source, run.batch.batch_id, op.seq, "f"))
            else:
                fsops.rename_noreplace(source, checked.target)
            applied = _Applied(op, source, checked.target, checked.source.root, checked.case_only)
        run.applied.append(applied)
        run.actual[op.seq] = _posix(checked.target)

        result = self._fingerprint_or_none(checked.target)
        if result is None or (op.op == "mkdir" and result.get("type") != "dir"):
            raise _Mismatch(RESULT_UNVERIFIED, f"the change was made but '{_posix(checked.target)}' could not be inspected afterwards")
        if op.op != "mkdir" and not fsops.same_identity(op.src_fp, result):
            raise _Mismatch(RESULT_UNVERIFIED, f"'{_posix(checked.target)}' is not the entry that was moved there")
        applied.identity = result
        return applied

    def _source_unchanged(self, op: OperationRecord, approved: Path) -> None:
        """Re-resolve the source through PathGuard: still exactly the approved canonical path, still an
        ordinary entry, and still the full approved fingerprint."""
        try:
            fresh = self._source(op)
        except PathError as exc:
            raise _Mismatch(exc.code, exc.message) from exc
        if str(fresh.path) != str(approved):
            raise _Mismatch(PATH_CHANGED, f"'{op.src}' now resolves to '{_posix(fresh.path)}'")

    def _root_of(self, path: Path) -> Path:
        for root in self.guard.roots:
            if is_within(path, root):
                return root
        return self.guard.default_root

    @staticmethod
    def _fingerprint_or_none(path: Path) -> dict[str, Any] | None:
        try:
            return fsops.fingerprint(path)
        except OSError:
            return None

    def _make_trash_slot(self, root: Path, batch_id: str, seq: int, run: _Run) -> None:
        """Create the missing levels of <trash>/<batch_id>/<seq>, validating each PARENT before the
        next level is created inside it: the root unchanged, then each existing level an ordinary
        folder (never a link), and the batch folder the one this run created."""
        self._root_unchanged(root)
        trash = self.guard.trash_dir(root)
        chain = ((trash, False), (trash / batch_id, True), (trash / batch_id / str(seq), True))
        for index, (level, ours_when_existing) in enumerate(chain):
            if index > 0:  # the parent of this level, checked right before creating inside it
                parent, parent_must_be_ours = chain[index - 1]
                self._trusted_trash_dir(parent, run, must_be_ours=parent_must_be_ours)
            st = self._lstat_or_none(level)
            if st is not None:
                if index == 2:
                    raise _Mismatch(TRASH_UNAVAILABLE, f"the trash slot '{level.name}' already exists")
                continue  # validated as a parent in the next round (or by the final chain check)
            fsops.mkdir_new(level)
            created = _TrashDir(level, root, self._fingerprint_or_none(level))
            run.trash_dirs.append(created)
            if created.fp is None:
                raise _Mismatch(RESULT_UNVERIFIED, f"created the trash folder '{level.name}' but could not inspect it")

    # -- rollback ------------------------------------------------------------------------------------

    def _roll_back(self, log: TransactionLog, run: _Run, failed: OperationRecord, code: str, message: str) -> dict[str, Any]:
        batch_id = run.batch.batch_id
        run.errors[failed.seq] = f"{code}: {message}"
        reverted: list[int] = []
        not_reverted: list[dict[str, Any]] = []

        # The failed operation itself, if its change did NOT happen (if it did, it is in run.applied).
        if not any(a.op.seq == failed.seq for a in run.applied) and run.status.get(failed.seq) == "in_progress":
            stuck = run.actual.get(failed.seq)  # a case-only rename left at its temporary name
            extra = {"actual_dst": stuck} if stuck else {}
            self._log_status(log, run, failed, "in_progress", "failed", error=f"{code}: {message}", **extra)
            run.status[failed.seq] = "failed"
            if stuck:
                not_reverted.append({"seq": failed.seq, "code": OS_ERROR, "reason": message, "location": stuck})

        for applied in reversed(run.applied):
            op = applied.op
            if not applied.logged and applied.verified:
                # applied and proven, but 'done' never reached the log: record it now if possible
                applied.logged = self._log_status(
                    log, run, op, "in_progress", "done", actual_dst=_posix(applied.dst), result_fp=applied.identity
                )
            outcome = self._reverse(applied, run)
            if outcome is None:
                reverted.append(op.seq)
                run.status[op.seq] = "rolled_back"
                run.actual.pop(op.seq, None)
                if applied.logged:
                    self._log_status(log, run, op, "done", "rolled_back")
                else:
                    self._log_status(log, run, op, "in_progress", "failed", error="applied, not recorded as done, then reversed")
                continue
            location = _posix(outcome.location)
            not_reverted.append({"seq": op.seq, "code": outcome.code, "reason": outcome.reason, "location": location})
            run.status[op.seq] = "rollback_failed" if applied.logged else "failed"
            run.actual[op.seq] = location
            run.errors[op.seq] = f"{outcome.code}: {outcome.reason}"
            if applied.logged:
                self._log_status(log, run, op, "done", "rollback_failed", error=run.errors[op.seq], actual_dst=location)
            else:
                self._log_status(
                    log, run, op, "in_progress", "failed",
                    error=f"applied, NOT reversed: {run.errors[op.seq]}", actual_dst=location,
                )

        self._remove_trash_dirs(run)

        complete = not not_reverted
        state = "rolled_back" if complete else "failed"
        error = f"op {failed.seq} ({failed.op}) failed: {code}: {message}"
        try:
            if not log.set_batch_state(batch_id, "executing", state, error=error):
                run.log_errors.append(f"could not mark the batch {state}: it was no longer executing")
        except VaultError as exc:
            run.log_errors.append(f"could not mark the batch {state}: {exc}")
        result = self._result(run, state)
        result["failed_op"] = {"seq": failed.seq, "op": failed.op, "code": code, "message": message}
        result["rollback"] = {"complete": complete, "reverted": reverted, "not_reverted": not_reverted}
        return result

    def _reverse(
        self,
        applied: _Applied,
        run: _Run,
        *,
        trash_owned: bool = True,
        departing: set[str] | None = None,
    ) -> _Outcome | None:
        """Undo one change, after re-checking its endpoints. None on success.

        trash_owned  True during an execution rollback (this run created the trash folders and knows
                     their identities); False for undo and recovery (trusted by position and shape).
        departing    DRY RUN: nothing is changed; normcase keys of entries that earlier (predicted)
                     reversals will move away, so a created folder they empty counts as removable."""
        here = applied.dst
        if not applied.verified:
            return _Outcome(UNVERIFIED, f"cannot establish that '{_posix(here)}' is the entry this run made; left in place", here)
        try:
            if applied.op.op == "mkdir":
                return self._remove_created_dir(applied, departing=departing)
            return self._move_back(applied, run, trash_owned=trash_owned, dry_run=departing is not None)
        except _Mismatch as exc:
            return _Outcome(exc.code, exc.message, here)
        except PathError as exc:
            return _Outcome(exc.code, exc.message, here)
        except _CaseStuck as exc:
            return _Outcome(OS_ERROR, str(exc), exc.location)  # the entry is at the temporary name now
        except FileExistsError:
            return _Outcome(RESTORE_TARGET_OCCUPIED, f"'{_posix(applied.src or here)}' is occupied; nothing was overwritten", here)
        except fsops.NoAtomicRename as exc:
            return _Outcome(UNSUPPORTED_OPERATION, str(exc), here)
        except OSError as exc:
            return _Outcome(OS_ERROR, f"could not reverse the change at '{_posix(here)}': {exc.strerror or exc}", here)

    def _remove_created_dir(self, applied: _Applied, *, departing: set[str] | None = None) -> _Outcome | None:
        here = applied.dst
        if self._lstat_or_none(here) is None:
            return None  # the folder this run created is already gone: nothing to remove
        fresh = self.guard.resolve_source(_posix(here))  # containment, not a link, not protected
        if _posix(fresh.path) != _posix(here):
            raise _Mismatch(PATH_CHANGED, f"'{_posix(here)}' now resolves to '{_posix(fresh.path)}'")
        if not fsops.same_identity(applied.identity, fsops.fingerprint(here)):
            return _Outcome(ITEM_CHANGED, f"'{_posix(here)}' is not the folder this run created; left in place", here)
        if departing is not None:  # dry run: empty once the predicted reversals have moved their entries out?
            staying = [e.name for e in os.scandir(here) if _key(Path(e.path)) not in departing]
            if staying:
                return _Outcome(DIR_NOT_EMPTY, f"'{_posix(here)}' would still contain {', '.join(sorted(staying)[:5])}", here)
            return None
        try:
            os.rmdir(here)  # only ever succeeds on an EMPTY folder
        except OSError as exc:
            if any(True for _ in os.scandir(here)):
                return _Outcome(DIR_NOT_EMPTY, f"'{_posix(here)}' is not empty; its contents were left untouched", here)
            return _Outcome(OS_ERROR, f"could not remove '{_posix(here)}': {exc.strerror or exc}", here)
        return None

    def _move_back(self, applied: _Applied, run: _Run, *, trash_owned: bool = True, dry_run: bool = False) -> _Outcome | None:
        here, original = applied.dst, applied.src
        assert original is not None
        # 1. where the entry is now: still the trusted place, and still exactly the entry we moved
        if applied.op.op == "trash":
            if trash_owned:
                self._trusted_trash_chain(applied.root, run.batch.batch_id, applied.op.seq, run)
            else:
                self._trash_chain_present(applied.root, run.batch.batch_id, applied.op.seq)
            st = self._lstat_or_none(here)
            if st is None:
                return _Outcome(ITEM_MISSING, f"'{_posix(here)}' is no longer there", here)
            if is_link_stat(st) or not is_ordinary_stat(st):
                return _Outcome(ITEM_CHANGED, f"'{_posix(here)}' is no longer an ordinary entry", here)
        else:
            try:
                fresh = self.guard.resolve_source(_posix(here))
            except PathError as exc:
                if exc.code == NOT_FOUND:
                    return _Outcome(ITEM_MISSING, f"'{_posix(here)}' is no longer there", here)
                raise
            if _posix(fresh.path) != _posix(here):
                raise _Mismatch(PATH_CHANGED, f"'{_posix(here)}' now resolves to '{_posix(fresh.path)}'")
        if fsops.fingerprint(here) != applied.identity:
            return _Outcome(ITEM_CHANGED, f"'{_posix(here)}' is not (or no longer) the entry this run put there", here)

        # 2. where it goes back to: inside a root, not protected, free, and its parent an ordinary folder
        target = self.guard.resolve_destination(_posix(original))
        if _posix(target.path) != _posix(original):
            raise _Mismatch(PATH_CHANGED, f"'{_posix(original)}' now resolves to '{_posix(target.path)}'")
        if applied.case_only:
            # On a case-insensitive volume the original name "exists" as this very entry.
            if not (target.exists and target.existing is not None and str(target.existing) == str(here)):
                return _Outcome(RESTORE_TARGET_OCCUPIED, f"'{_posix(original)}' is occupied by another entry", here)
        elif target.exists:
            return _Outcome(RESTORE_TARGET_OCCUPIED, f"'{_posix(original)}' is occupied; nothing was overwritten", here)
        self._parent_exists(original, set())
        if dry_run:
            return None

        # 3. move it back (no-overwrite; the case-only path in two legs)
        if applied.case_only:
            _case_only_rename(here, original, case_temp(here, run.batch.batch_id, applied.op.seq, "r"))
        else:
            fsops.rename_noreplace(here, original)
        return None

    def _remove_trash_dirs(self, run: _Run) -> None:
        """Remove trash folders this run created, deepest first, only after re-checking the trusted
        chain above each one, and only if it is provably the same folder and empty. Anything that
        cannot be established is left in place with a warning (an empty trash folder is harmless)."""
        for created in reversed(run.trash_dirs):
            path = created.path
            if created.fp is None:
                run.warnings.append(f"left trash folder '{_posix(path)}': it could not be inspected when created, so it cannot be proven to be this run's")
                continue
            try:
                if self._lstat_or_none(path) is None:
                    continue
                self._root_unchanged(created.root)
                trash = self.guard.trash_dir(created.root)
                for ancestor in reversed(path.parents):  # <trash> down to the folder's parent
                    if is_within(ancestor, trash):
                        self._ordinary_dir(ancestor, self._lstat_or_none(ancestor))
                self._ordinary_dir(path, self._lstat_or_none(path))
                if not fsops.same_identity(created.fp, fsops.fingerprint(path)):
                    run.warnings.append(f"left trash folder '{_posix(path)}': it is not the one this run created")
                    continue
            except (_Mismatch, OSError) as exc:
                run.warnings.append(f"left trash folder '{_posix(path)}': {exc}")
                continue
            try:
                os.rmdir(path)
            except OSError:
                run.warnings.append(f"left trash folder '{_posix(path)}': it is not empty")

    @staticmethod
    def _log_status(log: TransactionLog, run: _Run, op: OperationRecord, expected: str, new: str, **kwargs: Any) -> bool:
        try:
            if log.set_operation_status(op.op_id, expected, new, **kwargs):
                return True
            run.log_errors.append(f"op {op.seq}: could not record {expected} -> {new}: unexpected current status")
        except VaultError as exc:
            run.log_errors.append(f"op {op.seq}: could not record {expected} -> {new}: {exc}")
        return False

    # -- result ----------------------------------------------------------------------------------------

    @staticmethod
    def _result(run: _Run, state: str) -> dict[str, Any]:
        operations = []
        for op in run.batch.operations:
            row: dict[str, Any] = {
                "seq": op.seq,
                "op": op.op,
                "status": run.status.get(op.seq, "pending"),
                "src": op.src,
                "dst": op.dst,
                "actual_dst": run.actual.get(op.seq),
            }
            if op.seq in run.errors:
                row["error"] = run.errors[op.seq]
            operations.append(row)
        return {
            "batch_id": run.batch.batch_id,
            "state": state,
            "executed": [o["seq"] for o in operations if o["status"] == "done"],
            "operations": operations,
            "warnings": run.warnings,
            "log_errors": run.log_errors,
        }


CASE_TEMP_PREFIX = ".vk-case-"


def case_temp(path: Path, batch_id: str, seq: int, direction: str) -> Path:
    """The temporary name of a case-only rename of `path`, in the same folder. It is DETERMINISTIC,
    derived only from data the log already holds durably before the first leg (batch id, seq), so a
    later retry can find the entry there even if recording its location failed. It is also SHORT
    (about 40 characters) and independent of the entry's own name, so even a valid 255-character name
    can be renamed (an earlier draft appended to the name and broke the component limit). `direction`
    is 'f' (execute) or 'r' (rollback / undo), so the two never share a name. The first leg is a
    no-overwrite rename: a leftover entry with this name makes it fail cleanly."""
    return path.parent / f"{CASE_TEMP_PREFIX}{batch_id}-{seq}-{direction}.tmp"


def _case_only_rename(src: Path, dst: Path, temp: Path) -> None:
    """Rename to a name that differs only in case, in two legs through a temporary name in the same
    folder (portable, and each leg is a no-overwrite rename). If the second leg fails, the first is
    reversed; if even that fails, _CaseStuck says where the entry is."""
    fsops.rename_noreplace(src, temp)
    try:
        fsops.rename_noreplace(temp, dst)
    except OSError as exc:
        try:
            fsops.rename_noreplace(temp, src)
        except OSError:
            raise _CaseStuck(temp, exc) from exc
        raise
