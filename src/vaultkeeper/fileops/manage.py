"""undo_batch, list_history and recover_batch (D16). Builds on BatchExecutor's reversal machinery.

undo_batch(batch_id, dry_run=False)
    Reverse a 'done' (or 'partially_undone') batch: every operation still 'done', in reverse seq,
    from its recorded actual_dst back to src. Each reversal re-checks both endpoints first (PathGuard,
    or the trash chain for trashed entries), requires the entry to match its recorded result_fp
    exactly, refuses occupied restore targets, and removes a created folder only if it is still the
    same folder and empty. A reversal that cannot be done is SKIPPED with a reason (the op stays
    'done' with undo_error, so a retry considers it again); independent operations continue.
    Batch: done/partially_undone -> undoing -> undone | partially_undone.
    dry_run=True runs the same checks without changing files or the log, predicting in reverse
    order (a created folder that earlier predicted reversals will empty counts as removable).

list_history(limit=10)
    Newest first, bounded (TransactionLog.list_history). No database -> empty, and none is created.

recover_batch(batch_id)
    For a batch left 'executing' by a run that is no longer alive. The RunLock must be FREE (tried
    without waiting): a live executor always holds it, so recovery can never interfere with one.
    The 'in_progress' operation is reconciled from its source fingerprint and the disk (did not run
    -> 'pending'; ran -> 'done'; anything else -> AMBIGUOUS: left in place, 'failed', manual review),
    then every verified 'done' operation is rolled back in reverse order.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from vaultkeeper.common.errors import INVALID_ARGUMENT, VaultError
from vaultkeeper.common.paths import NOT_FOUND, PathError, is_link_stat, is_ordinary_stat
from vaultkeeper.fileops import fsops
from vaultkeeper.fileops.executor import (
    BATCH_STATE,
    BatchExecutor,
    _Applied,
    _key,
    _Mismatch,
    _Outcome,
    _posix,
    _Run,
    CASE_TEMP_PREFIX,
    case_temp,
)
from vaultkeeper.fileops.txlog import BATCH_NOT_FOUND, MAX_HISTORY_LIMIT, BatchRecord, OperationRecord, TransactionLog

AMBIGUOUS = "AMBIGUOUS"
UNDOABLE_STATES = ("done", "partially_undone")


def moved_match(before: dict[str, Any] | None, now: dict[str, Any] | None) -> bool:
    """`now` is `before` after a rename: same identity, type, size and mtime. ctime is ignored
    because POSIX updates it on rename (verified on ext4); a rename never changes the others."""
    if before is None or now is None:
        return False
    keys = (set(before) | set(now)) - {"ctime_ns"}
    return all(before.get(k) == now.get(k) for k in keys)


class _Missing:
    pass


MISSING = _Missing()


class _Unverifiable(Exception):
    """An endpoint used as evidence could not be verified (outside a root, a link, a swapped
    trash folder, an inspection failure, ...)."""


class BatchManager(BatchExecutor):
    # -- verified evidence -----------------------------------------------------------------------------

    def _probe_verified(self, path: Path, *, trash: tuple[Path, str, int] | None = None) -> dict[str, Any] | _Missing:
        """Fingerprint of the entry at `path`, or MISSING, but only after the path itself is verified:
        an ordinary path must re-resolve EXACTLY through PathGuard (inside a root, not protected, the
        last component not a link); a trash path is checked through the trash chain instead (root
        unchanged, each existing level an ordinary folder, never a link). Raises _Unverifiable."""
        if trash is not None:
            root, batch_id, seq = trash
            try:
                self._root_unchanged(root)
                level = self.guard.trash_dir(root)
                for part in (None, batch_id, str(seq)):
                    level = level if part is None else level / part
                    st = self._lstat_or_none(level)
                    if st is None:
                        return MISSING  # the chain stops here: nothing can be inside it
                    self._ordinary_dir(level, st)
                st = self._lstat_or_none(path)
            except _Mismatch as exc:
                raise _Unverifiable(exc.message) from exc
            if st is None:
                return MISSING
            if is_link_stat(st) or not is_ordinary_stat(st):
                raise _Unverifiable(f"'{_posix(path)}' is not an ordinary entry")
            try:
                return fsops.fingerprint(path)
            except OSError as exc:
                raise _Unverifiable(f"cannot inspect '{_posix(path)}': {exc.strerror or exc}") from exc
        try:
            fresh = self.guard.resolve_source(_posix(path))
        except PathError as exc:
            if exc.code == NOT_FOUND:
                return MISSING
            raise _Unverifiable(f"{exc.code}: {exc.message}") from exc
        if _posix(fresh.path) != _posix(path):
            raise _Unverifiable(f"'{_posix(path)}' now resolves to '{_posix(fresh.path)}'")
        try:
            return fsops.fingerprint(fresh.path)
        except FileNotFoundError:
            return MISSING
        except OSError as exc:
            raise _Unverifiable(f"cannot inspect '{_posix(path)}': {exc.strerror or exc}") from exc

    def _trash_spec(self, op: OperationRecord, batch_id: str) -> tuple[Path, str, int] | None:
        if op.op != "trash" or op.src is None:
            return None
        return (self._root_of(Path(op.src)), batch_id, op.seq)

    # -- history -------------------------------------------------------------------------------------

    def list_history(self, limit: Any = 10) -> dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise VaultError(INVALID_ARGUMENT, f"limit must be a whole number >= 1, got {limit!r}")
        applied = min(limit, MAX_HISTORY_LIMIT)
        log = self._provider(False)  # an absent database stays absent
        if log is None:
            return {"batches": [], "limit": applied}
        return {"batches": [asdict(b) for b in log.list_history(limit)], "limit": applied}

    # -- undo ----------------------------------------------------------------------------------------

    def undo_batch(self, batch_id: Any, dry_run: Any = False) -> dict[str, Any]:
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise VaultError(INVALID_ARGUMENT, "batch_id must be a non-empty string")
        if not isinstance(dry_run, bool):
            raise VaultError(INVALID_ARGUMENT, "dry_run must be true or false")
        log = self._provider(False)
        batch = log.get_batch(batch_id) if log is not None else None
        if log is None or batch is None:
            raise VaultError(BATCH_NOT_FOUND, f"batch '{batch_id}' does not exist")
        if batch.state not in (*UNDOABLE_STATES, "undoing"):
            raise VaultError(BATCH_STATE, f"batch '{batch_id}' is {batch.state}; only a done or partially undone batch can be undone")
        if dry_run:
            return self._undo_pass(log, batch, dry_run=True)

        with self.run_lock(log).held(timeout=self.lock_timeout):
            batch = log.get_batch(batch_id)  # re-read under the lock
            assert batch is not None
            if batch.state in UNDOABLE_STATES:
                if not log.set_batch_state(batch_id, list(UNDOABLE_STATES), "undoing"):
                    self._raise_state(log, batch_id)
            elif batch.state != "undoing":
                raise VaultError(BATCH_STATE, f"batch '{batch_id}' is {batch.state}; only a done or partially undone batch can be undone")
            # 'undoing' while WE hold the lock: an earlier undo was interrupted, so this resumes it.
            return self._undo_pass(log, batch, dry_run=False)

    def _undo_pass(self, log: TransactionLog, batch: BatchRecord, *, dry_run: bool) -> dict[str, Any]:
        run = _Run(batch)
        departing: set[str] = set()  # dry run: entries predicted to move away
        undone: list[int] = []
        skipped: list[dict[str, Any]] = []
        notes: dict[int, str] = {}
        restored_trash: list[OperationRecord] = []
        unrecorded: list[int] = []  # undone on disk, but the 'undone' row could not be written
        for op in batch.operations:
            run.status[op.seq] = op.status
            run.actual[op.seq] = op.actual_dst

        for op in reversed([o for o in batch.operations if o.status == "done"]):
            applied = self._applied_from_record(op)
            self._locate_stuck_case_undo(applied, batch.batch_id)
            if self._already_restored(applied, batch.batch_id):
                outcome: _Outcome | None = None
                notes[op.seq] = "already back at its original location"
            else:
                outcome = self._reverse(applied, run, trash_owned=False, departing=departing if dry_run else None)
            if outcome is None:
                undone.append(op.seq)
                # Predicted to leave its place: a moved-back entry AND a removed folder (so a created
                # parent folder that only held it counts as empty too).
                departing.add(_key(applied.dst))
                if op.op == "trash":
                    restored_trash.append(op)
                if not dry_run:
                    if self._log_status(log, run, op, "done", "undone"):
                        run.status[op.seq] = "undone"
                    else:
                        unrecorded.append(op.seq)  # the change happened; the row still says done
                    run.actual[op.seq] = op.actual_dst
                continue
            entry = {"seq": op.seq, "op": op.op, "code": outcome.code, "reason": outcome.reason, "location": _posix(outcome.location)}
            skipped.append(entry)
            if not dry_run:
                moved = _posix(outcome.location) != _posix(applied.dst)  # e.g. stuck at a temporary name
                try:
                    log.record_undo_skip(op.op_id, f"{outcome.code}: {outcome.reason}", actual_dst=_posix(outcome.location) if moved else None)
                except VaultError as exc:
                    run.log_errors.append(f"op {op.seq}: could not record the skip: {exc}")
                if moved:
                    run.actual[op.seq] = _posix(outcome.location)
                run.errors[op.seq] = f"{outcome.code}: {outcome.reason}"

        state = "undone" if not skipped else "partially_undone"
        if not dry_run:
            self._cleanup_batch_trash(batch, restored_trash, run)
            if unrecorded:
                # Do NOT persist a final state over rows that are still wrong: the batch stays
                # 'undoing', and a retry repairs the rows (it recognizes the entries as already back).
                state = "undoing"
                run.warnings.append(
                    f"operation(s) {', '.join(map(str, unrecorded))} were undone on disk but could not be recorded; "
                    "the batch stays 'undoing': run undo_batch again to finish recording"
                )
            else:
                try:
                    if not log.set_batch_state(batch.batch_id, "undoing", state, error=None if not skipped else f"{len(skipped)} operation(s) skipped"):
                        run.log_errors.append(f"could not mark the batch {state}: it was no longer undoing")
                        state = "undoing"
                except VaultError as exc:
                    run.log_errors.append(f"could not mark the batch {state}: {exc}")
                    state = "undoing"  # what is persisted; a retry resumes
        operations = []
        for op in batch.operations:
            row: dict[str, Any] = {
                "seq": op.seq,
                "op": op.op,
                "status": run.status[op.seq],
                "src": op.src,
                "dst": op.dst,
                "actual_dst": run.actual[op.seq],
            }
            if op.seq in run.errors:
                row["undo_error"] = run.errors[op.seq]
            if op.seq in notes:
                row["note"] = notes[op.seq]
            operations.append(row)
        return {
            "batch_id": batch.batch_id,
            "dry_run": dry_run,
            "state": state,  # dry run: the predicted state; nothing was changed
            "previous_state": batch.state,
            "undone": undone,
            "skipped": skipped,
            "operations": operations,
            "warnings": run.warnings,
            "log_errors": run.log_errors,
        }

    def _applied_from_record(self, op: OperationRecord) -> _Applied:
        src = Path(op.src) if op.src else None
        dst = Path(op.actual_dst or op.dst)
        case_only = op.op == "rename" and src is not None and _key(src) == _key(dst) and src.name != dst.name
        root = self._root_of(src if src is not None else dst)
        return _Applied(op, src, dst, root, case_only, identity=op.result_fp, logged=True)

    def _locate_stuck_case_undo(self, applied: _Applied, batch_id: str) -> None:
        """An earlier case-only undo may have stopped at its temporary name WITHOUT the new location
        reaching the log. The name is deterministic (case_temp), so look there: if the entry is gone
        from the recorded place and the temporary path verifies (exactly through PathGuard, with the
        recorded result fingerprint), continue from it as an ordinary move back."""
        if not applied.case_only:
            return
        temp = case_temp(applied.dst, batch_id, applied.op.seq, "r")
        try:
            at_temp = self._probe_verified(temp)
            if not isinstance(at_temp, dict) or at_temp != applied.identity:
                return
            # the recorded spelling must no longer be on disk (it is the same entry, now at temp)
            names = os.listdir(applied.dst.parent)
        except (_Unverifiable, OSError):
            return
        if applied.dst.name in names:
            return
        applied.dst, applied.case_only = temp, False

    def _already_restored(self, applied: _Applied, batch_id: str) -> bool:
        """An earlier undo (or rollback) moved the entry back but stopped before recording it: the entry
        is gone from where the batch put it and sits at its original place with the moved fingerprint.
        Both endpoints are VERIFIED first (PathGuard, or the trash chain); anything unverifiable is
        'not restored', and the normal reversal then reports why it cannot proceed."""
        if applied.op.op == "mkdir" or applied.src is None:
            return False
        original = applied.src
        try:
            if applied.case_only:
                # Same entry under two spellings: PathGuard reports the on-disk spelling, which must
                # now be exactly the original one.
                fresh = self.guard.resolve_source(_posix(original))
                if fresh.path.name != original.name or _posix(fresh.path.parent) != _posix(original.parent):
                    return False
                now: dict[str, Any] | _Missing = fsops.fingerprint(fresh.path)
            else:
                if not isinstance(self._probe_verified(applied.dst, trash=self._trash_spec(applied.op, batch_id)), _Missing):
                    return False
                now = self._probe_verified(original)
        except (_Unverifiable, PathError, OSError):
            return False
        return isinstance(now, dict) and moved_match(applied.identity, now)

    def _cleanup_batch_trash(self, batch: BatchRecord, ops: list[OperationRecord], run: _Run) -> None:
        """Remove the batch's own trash folders that are now empty: <trash>/<batch_id>/<seq> for the
        given ops, then <trash>/<batch_id>. Only ordinary folders (never links) under an unchanged root
        are removed, and only with rmdir (empty only). Anything else is left with a warning."""
        by_root: dict[str, tuple[Path, list[int]]] = {}
        for op in ops:
            root = self._root_of(Path(op.src)) if op.src else self.guard.default_root
            by_root.setdefault(_key(root), (root, []))[1].append(op.seq)
        for root, seqs in by_root.values():
            batch_dir = self.guard.trash_dir(root) / batch.batch_id
            try:
                self._root_unchanged(root)
                self._ordinary_dir(self.guard.trash_dir(root), self._lstat_or_none(self.guard.trash_dir(root)))
                if self._lstat_or_none(batch_dir) is None:
                    continue
                self._ordinary_dir(batch_dir, self._lstat_or_none(batch_dir))
            except _Mismatch as exc:
                run.warnings.append(f"left the trash folder of batch '{batch.batch_id}': {exc.message}")
                continue
            for folder in [batch_dir / str(seq) for seq in sorted(seqs, reverse=True)] + [batch_dir]:
                try:
                    st = self._lstat_or_none(folder)
                    if st is None:
                        continue
                    self._ordinary_dir(folder, st)
                    os.rmdir(folder)
                except _Mismatch as exc:
                    run.warnings.append(f"left trash folder '{_posix(folder)}': {exc.message}")
                except OSError:
                    if folder != batch_dir:
                        run.warnings.append(f"left trash folder '{_posix(folder)}': it is not empty")

    # -- recovery --------------------------------------------------------------------------------------

    def recover_batch(self, batch_id: Any) -> dict[str, Any]:
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise VaultError(INVALID_ARGUMENT, "batch_id must be a non-empty string")
        log = self._provider(False)
        batch = log.get_batch(batch_id) if log is not None else None
        if log is None or batch is None:
            raise VaultError(BATCH_NOT_FOUND, f"batch '{batch_id}' does not exist")
        if batch.state != "executing":
            raise VaultError(BATCH_STATE, f"batch '{batch_id}' is {batch.state}; only a batch left executing can be recovered")
        # timeout=None: never wait. If anyone holds the lock, a run is LIVE, and recovery must not touch it.
        with self.run_lock(log).held(timeout=None):
            batch = log.get_batch(batch_id)
            assert batch is not None
            if batch.state != "executing":
                raise VaultError(BATCH_STATE, f"batch '{batch_id}' is {batch.state}; only a batch left executing can be recovered")
            return self._recover(log, batch)

    def interrupted_batches(self) -> list[str]:
        """Batches currently in 'executing' (candidates for recover_batch). No database -> []."""
        log = self._provider(False)
        if log is None:
            return []
        return [b.batch_id for b in log.list_history(MAX_HISTORY_LIMIT) if b.state == "executing"]

    def _recover(self, log: TransactionLog, batch: BatchRecord) -> dict[str, Any]:
        run = _Run(batch)
        for op in batch.operations:
            run.status[op.seq] = op.status
            run.actual[op.seq] = op.actual_dst
        reconciled: list[dict[str, Any]] = []
        manual: list[dict[str, Any]] = []
        ran: dict[int, _Applied] = {}

        unrecorded: list[str] = []  # required rows that could not be written: stay resumable
        for op in batch.operations:
            if op.status != "in_progress":
                continue
            verdict, detail, locations, fp = self._reconcile(op, batch.batch_id)
            reconciled.append({"seq": op.seq, "op": op.op, "outcome": verdict, "detail": detail, "locations": [_posix(p) for p in locations]})
            if verdict == "not_run":
                if not self._log_status(log, run, op, "in_progress", "pending"):
                    unrecorded.append(f"op {op.seq} -> pending")
                run.status[op.seq] = "pending"
            elif verdict == "ran":
                actual = locations[0]
                if not self._log_status(log, run, op, "in_progress", "done", actual_dst=_posix(actual), result_fp=fp):
                    unrecorded.append(f"op {op.seq} -> done")
                applied = self._applied_from_record(op)
                applied.dst, applied.identity = actual, fp
                ran[op.seq] = applied
                run.status[op.seq] = "done"
                run.actual[op.seq] = _posix(actual)
            else:
                if not self._log_status(log, run, op, "in_progress", "failed", error=f"{AMBIGUOUS}: {detail}"):
                    unrecorded.append(f"op {op.seq} -> failed")
                run.status[op.seq] = "failed"
                run.errors[op.seq] = f"{AMBIGUOUS}: {detail}"
                manual.append({"seq": op.seq, "op": op.op, "reason": detail, "locations": [_posix(p) for p in locations]})

        reverted: list[int] = []
        not_reverted: list[dict[str, Any]] = []
        for op in reversed(batch.operations):
            if op.seq in ran:
                applied = ran[op.seq]
            elif op.status == "done":
                applied = self._applied_from_record(op)
                # an earlier recovery may have stopped a case-only reversal at its temporary name
                # without recording it: the same guarded lookup as undo
                self._locate_stuck_case_undo(applied, batch.batch_id)
            else:
                continue
            expected = "done"
            if f"op {op.seq} -> done" in unrecorded:  # reconciled as 'ran' but not recorded: try once more
                if self._log_status(log, run, op, "in_progress", "done", actual_dst=_posix(applied.dst), result_fp=applied.identity):
                    unrecorded.remove(f"op {op.seq} -> done")
                else:
                    expected = "in_progress"
            # A previous recovery may have reversed it already and then failed to record that.
            outcome = None if self._already_restored(applied, batch.batch_id) else self._reverse(applied, run, trash_owned=False)
            if outcome is None:
                reverted.append(op.seq)
                final = "rolled_back" if expected == "done" else "pending"  # in_progress cannot go to rolled_back
                if not self._log_status(log, run, op, expected, final):
                    unrecorded.append(f"op {op.seq} -> {final}")
                run.status[op.seq] = "rolled_back"
                continue
            location = _posix(outcome.location)
            not_reverted.append({"seq": op.seq, "code": outcome.code, "reason": outcome.reason, "location": location})
            final = "rollback_failed" if expected == "done" else "failed"
            if not self._log_status(log, run, op, expected, final, error=f"{outcome.code}: {outcome.reason}", actual_dst=location):
                unrecorded.append(f"op {op.seq} -> {final}")
            run.status[op.seq] = "rollback_failed"
            run.actual[op.seq] = location
            run.errors[op.seq] = f"{outcome.code}: {outcome.reason}"

        # slots of trash ops that were reversed or never ran (a slot may exist empty if the crash came
        # after it was created); slots still holding an entry are left alone
        emptied = [o for o in batch.operations if o.op == "trash" and run.status[o.seq] in ("rolled_back", "pending")]
        self._cleanup_batch_trash(batch, emptied, run)
        # Outcomes persisted by EARLIER recovery attempts (whose final batch-state write failed) are
        # still unresolved: they must keep this recovery incomplete, not be forgotten.
        handled = {r["seq"] for r in reconciled} | {n["seq"] for n in not_reverted}
        for op in batch.operations:
            if op.seq in handled:
                continue
            error = op.error or ""
            if op.status == "rollback_failed":
                not_reverted.append({
                    "seq": op.seq, "code": error.split(":", 1)[0] or "ROLLBACK_FAILED", "reason": error,
                    "location": op.actual_dst or op.dst, "earlier": True,
                })
            elif op.status == "failed" and (error.startswith(AMBIGUOUS) or "NOT reversed" in error):
                manual.append({
                    "seq": op.seq, "op": op.op, "reason": error,
                    "locations": [op.actual_dst or op.dst], "earlier": True,
                })
        # Complete only if every change was reversed AND nothing is left for manual review.
        complete = not not_reverted and not manual
        state = "rolled_back" if complete else "failed"
        error = "recovered after an interrupted run" + ("" if complete else f"; {len(manual)} ambiguous, {len(not_reverted)} not reverted")
        if unrecorded:
            # Never persist a final batch state over operation rows that are still wrong: the batch
            # stays 'executing' and recover_batch can be run again to repair them.
            run.warnings.append(
                f"could not record {', '.join(unrecorded)}; the batch stays 'executing': run recover_batch again to finish"
            )
            state = "executing"
        else:
            try:
                if not log.set_batch_state(batch.batch_id, "executing", state, error=error):
                    run.log_errors.append(f"could not mark the batch {state}: it was no longer executing")
                    state = "executing"
            except VaultError as exc:
                run.log_errors.append(f"could not mark the batch {state}: {exc}")
                state = "executing"
        result = self._result(run, state)
        result["reconciled"] = reconciled
        result["manual_review"] = manual
        result["rollback"] = {"complete": complete, "reverted": reverted, "not_reverted": not_reverted}
        return result

    def _reconcile(self, op: OperationRecord, batch_id: str) -> tuple[str, str, list[Path], dict[str, Any] | None]:
        """Decide whether an 'in_progress' operation ran, from what was recorded and what is on disk.
        Every endpoint is VERIFIED before it counts as evidence (PathGuard for ordinary paths, the trash
        chain for trash paths); an unverifiable endpoint makes the verdict 'ambiguous'.
        Returns (verdict, detail, locations, fingerprint) with verdict 'not_run', 'ran' or 'ambiguous'."""
        dst = Path(op.dst)
        try:
            if op.op == "mkdir":
                now = self._probe_verified(dst)
                if isinstance(now, _Missing):
                    return "not_run", f"'{_posix(dst)}' does not exist: the mkdir did not happen", [], None
                # The preflight saw it absent, but anyone could have created it since: an existing folder
                # does not prove this run made it (no result fingerprint was recorded).
                return "ambiguous", f"'{_posix(dst)}' exists, but nothing recorded proves this run created it; left in place", [dst], None

            assert op.src is not None
            src = Path(op.src)
            if op.op == "rename" and _key(src) == _key(dst) and src.name != dst.name:
                return self._reconcile_case_only(op, src, dst, batch_id)
            now_src = self._probe_verified(src)
            now_dst = self._probe_verified(dst, trash=self._trash_spec(op, batch_id))
        except _Unverifiable as exc:
            return "ambiguous", f"an endpoint could not be verified: {exc}", [], None
        # 'Not run' (or run and already reversed): the entry is at its source with the approved identity,
        # size and mtime, and nothing is at the destination. Either way there is nothing to roll back.
        if isinstance(now_dst, _Missing) and isinstance(now_src, dict) and moved_match(op.src_fp, now_src):
            return "not_run", f"'{_posix(src)}' is in place and '{_posix(dst)}' does not exist: nothing to roll back", [], None
        if isinstance(now_src, _Missing) and isinstance(now_dst, dict) and moved_match(op.src_fp, now_dst):
            return "ran", f"the entry is at '{_posix(dst)}' with the approved identity, size and mtime", [dst], now_dst
        present = [p for p, n in ((src, now_src), (dst, now_dst)) if isinstance(n, dict)]
        return "ambiguous", (
            "the source and destination do not show whether the change happened "
            f"(source {'present' if isinstance(now_src, dict) else 'missing'}"
            f"{', changed' if isinstance(now_src, dict) and not moved_match(op.src_fp, now_src) else ''}, "
            f"destination {'present' if isinstance(now_dst, dict) else 'missing'}); entries left in place"
        ), present, None

    def _reconcile_case_only(self, op: OperationRecord, src: Path, dst: Path, batch_id: str) -> tuple[str, str, list[Path], dict[str, Any] | None]:
        try:
            folder = self.guard.resolve_read(_posix(src.parent))  # the folder itself, verified
            if _posix(folder.path) != _posix(src.parent) or not folder.is_dir:
                return "ambiguous", f"the folder '{_posix(src.parent)}' could not be verified", [], None
            names = os.listdir(folder.path)
        except (PathError, OSError) as exc:
            return "ambiguous", f"cannot verify or list '{_posix(src.parent)}': {exc}", [], None
        # This operation's own temporary names (deterministic: case_temp), in either direction.
        mine = f"{CASE_TEMP_PREFIX}{batch_id}-{op.seq}-"
        temps = [src.parent / n for n in names if n.startswith(mine) and n.endswith(".tmp")]
        if temps:
            # The two-leg rename stopped at a temporary name that was never recorded.
            return "ambiguous", "a case-only rename stopped at an unrecorded temporary name", temps, None
        for name, verdict in ((src.name, "not_run"), (dst.name, "ran")):
            if name not in names:
                continue
            try:
                now = self._probe_verified(src.parent / name)
            except _Unverifiable as exc:
                return "ambiguous", f"'{name}' could not be verified: {exc}", [src.parent / name], None
            if isinstance(now, dict) and moved_match(op.src_fp, now):
                if verdict == "not_run":
                    return "not_run", f"'{name}' still has its original spelling", [], None
                return "ran", f"the entry now has the new spelling '{name}'", [dst], now
            return "ambiguous", f"'{name}' is present but is not the approved entry", [src.parent / name], None
        return "ambiguous", f"neither '{src.name}' nor '{dst.name}' is present", [], None
