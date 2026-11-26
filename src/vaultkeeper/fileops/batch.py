"""propose_batch: validate an ordered list of file operations WITHOUT executing anything.

Operation contract (D14):

  mkdir   {"op": "mkdir",  "dst": folder}           create ONE folder; its parent must exist or be
                                                    created by an earlier mkdir in the same batch
  move    {"op": "move",   "src": entry, "dst": folder}   into that folder, keeping the name
  rename  {"op": "rename", "src": entry, "dst": name}     new NAME only, same folder
  trash   {"op": "trash",  "src": entry}            VaultKeeper picks the trash path itself:
                                                    <root>/<trash>/<batch_id>/<seq>/<name>

Validation runs in order against the real filesystem plus what earlier operations in the batch
plan to do, but it never writes to an allowed root. Every caller path goes through PathGuard. The
one supported dependency between operations is "a target inside a folder that an earlier mkdir
creates". Any other overlap with an earlier operation's entries (moving something an earlier
operation already moved, using an earlier move's destination as a source, reusing a path an
earlier operation vacates) is BATCH_CONFLICT: run it as a separate batch after this one executes.
That keeps every source a real entry that exists now, so it can be fingerprinted at propose time
and revalidated by the executor (step 9).

All problems are collected and reported together (BATCH_REJECTED). Only a batch that fully
validates is stored, atomically, through TransactionLog; the log is opened lazily on that first
successful proposal, so a rejected proposal never creates a database or a row.
"""

from __future__ import annotations

import os
import stat
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from vaultkeeper.common.config import Config, folder_name_problem, is_within
from vaultkeeper.common.errors import INVALID_ARGUMENT, VaultError
from vaultkeeper.common.paths import (
    NOT_FOUND,
    PATH_INACCESSIBLE,
    PATH_INVALID,
    PathError,
    PathGuard,
    SafePath,
    is_link_stat,
    is_ordinary_stat,
)
from vaultkeeper.fileops.txlog import OPERATION_TYPES, BatchRecord, NewOperation, TransactionLog

# Error codes (whole request)
BATCH_TOO_LARGE = "BATCH_TOO_LARGE"
BATCH_REJECTED = "BATCH_REJECTED"
CONFIG_UNSUPPORTED = "CONFIG_UNSUPPORTED"  # a configured value the proposer cannot honor (e.g. an absurd TTL)
# Problem codes (per operation; PathGuard codes such as NOT_FOUND or PROTECTED_PATH also appear)
INVALID_OPERATION = "INVALID_OPERATION"
TARGET_EXISTS = "TARGET_EXISTS"
DUPLICATE_TARGET = "DUPLICATE_TARGET"
BATCH_CONFLICT = "BATCH_CONFLICT"
PARENT_MISSING = "PARENT_MISSING"
NO_CHANGE = "NO_CHANGE"
CROSS_DEVICE = "CROSS_DEVICE"
TRASH_UNAVAILABLE = "TRASH_UNAVAILABLE"  # the root's trash location exists but is not an ordinary folder

ALLOWED_KEYS = frozenset({"op", "src", "dst"})
_FIELDS = {  # op -> (src required, dst required); a field not listed as required must be absent or null
    "mkdir": (False, True),
    "move": (True, True),
    "rename": (True, True),
    "trash": (True, False),
}
_VERBS = {"mkdir": "creates", "move": "moves", "rename": "renames", "trash": "trashes"}
_SPLIT_HINT = "chaining operations on the same entry is not supported; run the second one as a separate batch"


def _key(path: Path) -> str:
    return os.path.normcase(str(path))


def _posix(path: Path) -> str:
    return path.as_posix()


class BatchRejected(VaultError):
    """The batch did not validate; nothing was stored. `problems` lists every problem found."""

    def __init__(self, problems: list[dict[str, Any]], total: int):
        lines = "; ".join(f"op {p['index']} ({p['op']}): {p['code']}: {p['message']}" for p in problems)
        super().__init__(
            BATCH_REJECTED,
            f"{len(problems)} of {total} operation(s) are invalid; nothing was stored. {lines}",
        )
        self.problems = problems


class _Problem(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class _Claim:
    """A path an earlier operation of the batch acts on."""

    path: Path
    seq: int
    op: str
    kind: str  # "created" (mkdir), "target" (moved/renamed to), "vacated" (moved/renamed/trashed away)


@dataclass
class _Planned:
    seq: int
    op: str
    src: SafePath | None
    dst: SafePath | None  # mkdir folder / move-rename target; None for trash (filled in per batch id)
    src_fp: dict[str, Any] | None
    note: str | None = None


@dataclass
class _State:
    claims: list[_Claim] = field(default_factory=list)
    # normcase key of a folder an earlier mkdir creates -> (that mkdir's spelling, st_dev it will have)
    created: dict[str, tuple[Path, int]] = field(default_factory=dict)


class BatchProposer:
    """Validates and stores proposals. `log_factory` is called once, on the first VALID proposal."""

    def __init__(
        self,
        config: Config,
        guard: PathGuard | None = None,
        *,
        log: TransactionLog | None = None,
        log_factory: Callable[[], TransactionLog] | None = None,
    ):
        self.config = config
        self.guard = guard or PathGuard.from_config(config)
        self._log = log
        self._log_factory = log_factory or (lambda: TransactionLog.from_config(config))
        self._log_lock = threading.Lock()

    @property
    def log_opened(self) -> bool:
        return self._log is not None

    def _get_log(self) -> TransactionLog:
        with self._log_lock:
            if self._log is None:
                self._log = self._log_factory()
            return self._log

    def close(self) -> None:
        with self._log_lock:
            if self._log is not None:
                self._log.close()
                self._log = None

    # -- the tool ----------------------------------------------------------------------------------

    def propose_batch(self, operations: Any) -> dict[str, Any]:
        ttl = self._ttl()  # before anything else: a config problem must not open the log
        items = self._check_list(operations)
        planned = self._validate(items)
        summary = _summary(planned)
        record = self._get_log().create_batch_for(
            lambda batch_id: [self._new_operation(p, batch_id) for p in planned],
            ttl=ttl,
            summary=summary,
        )
        return self._result(record, planned)

    def _ttl(self) -> timedelta:
        """The configured proposal TTL, as long as it yields a representable expiry. The config
        loader accepts any positive integer (D8); a value like 10**30 minutes overflows timedelta or
        datetime, and must become a coded error rather than a raw OverflowError."""
        minutes = self.config.limits.proposal_ttl_minutes
        try:
            ttl = timedelta(minutes=minutes)
            datetime.now(timezone.utc) + ttl  # the expiry must be a real date (year <= 9999)
        except (OverflowError, ValueError, TypeError) as exc:
            raise VaultError(
                CONFIG_UNSUPPORTED,
                # The value itself is NOT interpolated: str() of a huge int can itself raise ValueError
                # (Python's int-to-decimal digit limit), which would replace this coded error.
                "limits.proposal_ttl_minutes is too large to give a representable expiry time; use a smaller value",
            ) from exc
        return ttl

    # -- request shape -------------------------------------------------------------------------------

    def _check_list(self, operations: Any) -> list[Any]:
        if not isinstance(operations, (list, tuple)):
            raise VaultError(INVALID_ARGUMENT, "operations must be a list of operation objects")
        if not operations:
            raise VaultError(INVALID_ARGUMENT, "operations must contain at least one operation")
        limit = self.config.limits.max_ops_per_batch
        if len(operations) > limit:
            raise VaultError(
                BATCH_TOO_LARGE,
                f"{len(operations)} operations exceed the limit of {limit} per batch; split the work into smaller batches",
            )
        return list(operations)

    @staticmethod
    def _shape(item: Any) -> tuple[str, str | None, str | None]:
        if not isinstance(item, dict):
            raise _Problem(INVALID_OPERATION, "each operation must be an object with 'op', 'src' and/or 'dst'")
        unknown = sorted(repr(k)[:60] for k in item if k not in ALLOWED_KEYS)
        if unknown:
            raise _Problem(INVALID_OPERATION, f"unknown field(s) {', '.join(unknown)}; allowed fields: dst, op, src")
        op = item.get("op")
        if not isinstance(op, str) or op not in _FIELDS:
            raise _Problem(INVALID_OPERATION, f"'op' must be one of {', '.join(OPERATION_TYPES)}")
        values: dict[str, str | None] = {}
        for name, required in zip(("src", "dst"), _FIELDS[op]):
            value = item.get(name)
            if value is not None and not isinstance(value, str):
                raise _Problem(INVALID_OPERATION, f"'{name}' must be a string")
            if required and (value is None or not value.strip()):
                raise _Problem(INVALID_OPERATION, f"{op} requires '{name}'")
            if not required and value is not None:
                if op == "trash":
                    raise _Problem(INVALID_OPERATION, "trash takes no 'dst'; VaultKeeper chooses the trash location")
                raise _Problem(INVALID_OPERATION, f"{op} takes no '{name}'")
            values[name] = value
        return op, values["src"], values["dst"]

    # -- validation ----------------------------------------------------------------------------------

    def _validate(self, items: list[Any]) -> list[_Planned]:
        state = _State()
        planned: list[_Planned] = []
        problems: list[dict[str, Any]] = []
        for seq, item in enumerate(items, start=1):
            op_name = item.get("op") if isinstance(item, dict) and isinstance(item.get("op"), str) else "?"
            try:
                op, src, dst = self._shape(item)
                plan = getattr(self, f"_plan_{op}")(seq, src, dst, state)
            except _Problem as exc:
                problems.append({"index": seq, "op": op_name[:20], "code": exc.code, "message": exc.message})
                continue
            except PathError as exc:
                problems.append({"index": seq, "op": op_name[:20], "code": exc.code, "message": exc.message})
                continue
            planned.append(plan)
        if problems:
            raise BatchRejected(problems, len(items))
        return planned

    def _plan_mkdir(self, seq: int, _src: None, dst: str, state: _State) -> _Planned:
        folder = self.guard.resolve_destination(dst)
        self._check_claims(folder.path, "target", state)
        if folder.exists:
            raise _Problem(TARGET_EXISTS, f"'{folder.rel}' already exists; leave this mkdir out")
        dev = self._parent_dev(folder.path, state)
        state.claims.append(_Claim(folder.path, seq, "mkdir", "created"))
        state.created[_key(folder.path)] = (folder.path, dev)
        return _Planned(seq, "mkdir", None, folder, None)

    def _plan_move(self, seq: int, src: str, dst: str, state: _State) -> _Planned:
        source = self._source(src, state)
        folder, dev = self._folder(dst, state)
        target = self.guard.resolve_destination(_posix(folder / source.path.name))
        if _key(target.path) == _key(source.path):
            raise _Problem(NO_CHANGE, f"'{source.rel}' is already in that folder")
        if is_within(target.path, source.path):
            raise _Problem(INVALID_OPERATION, f"cannot move the folder '{source.rel}' into itself or one of its subfolders")
        self._check_claims(target.path, "target", state)
        if target.exists:
            raise _Problem(TARGET_EXISTS, f"'{target.rel}' already exists; nothing is ever overwritten")
        fp = self._fingerprint(source)
        if fp["dev"] != dev:
            raise _Problem(CROSS_DEVICE, f"'{source.rel}' and '{target.rel}' are on different drives or volumes")
        self._claim_move(seq, "move", source, target, state)
        return _Planned(seq, "move", source, target, fp)

    def _plan_rename(self, seq: int, src: str, dst: str, state: _State) -> _Planned:
        if "/" in dst or "\\" in dst:
            raise _Problem(INVALID_OPERATION, "rename 'dst' is a new name only; use move to change folders")
        problem = folder_name_problem(dst)
        if problem:
            raise _Problem(PATH_INVALID, f"the new name '{dst}' {problem}")
        source = self._source(src, state)
        target = self.guard.resolve_destination(_posix(source.path.parent / dst))
        if target.path.name == source.path.name:
            raise _Problem(NO_CHANGE, f"'{source.rel}' already has that name")
        # Case-only only if the requested name differs from the source's name in case alone AND the
        # entry occupying it is the source's own directory entry: its canonical path (strict realpath,
        # which reports the on-disk spelling) is exactly the source's canonical path. normcase would make
        # distinct spellings equal on Windows.
        # Sharing an inode is not enough: a hard link 'occupied.txt' is a different name in the folder.
        case_only = (
            target.exists
            and target.existing is not None
            and dst.casefold() == source.path.name.casefold()
            and str(target.existing) == str(source.path)  # exact canonical spelling, NOT normcase
        )
        self._check_claims(target.path, "target", state)
        if target.exists and not case_only:
            raise _Problem(TARGET_EXISTS, f"'{target.rel}' already exists; nothing is ever overwritten")
        fp = self._fingerprint(source)
        self._claim_move(seq, "rename", source, target, state)
        return _Planned(seq, "rename", source, target, fp, "case-only rename" if case_only else None)

    def _plan_trash(self, seq: int, src: str, _dst: None, state: _State) -> _Planned:
        source = self._source(src, state)
        fp = self._fingerprint(source)
        trash_dev = self._trash_dev(source.root)
        if fp["dev"] != trash_dev:
            raise _Problem(CROSS_DEVICE, f"'{source.rel}' is on a different volume than its root's trash folder")
        state.claims.append(_Claim(source.path, seq, "trash", "vacated"))
        return _Planned(seq, "trash", source, None, fp, "recoverable with undo")

    # -- helpers -------------------------------------------------------------------------------------

    def _trash_dev(self, root: Path) -> int:
        """st_dev the trashed entry will land on. The trash location is VaultKeeper's own, so it is
        trusted only if it is absent (the executor creates it) or an ORDINARY folder: an existing file,
        symlink, junction or other reparse point there is refused rather than followed."""
        trash = self.guard.trash_dir(root)
        try:
            st = os.lstat(trash)
        except FileNotFoundError:
            return self._stat(root, ".").st_dev
        except OSError as exc:
            raise _Problem(PATH_INACCESSIBLE, f"cannot inspect the trash folder '{trash.name}': {exc.strerror or exc}") from exc
        if is_link_stat(st):
            raise _Problem(TRASH_UNAVAILABLE, f"the trash location '{trash.name}' is a symlink or junction; refusing to use it")
        if not (stat.S_ISDIR(st.st_mode) and is_ordinary_stat(st)):
            raise _Problem(TRASH_UNAVAILABLE, f"the trash location '{trash.name}' exists but is not an ordinary folder")
        return st.st_dev

    def _source(self, raw: str, state: _State) -> SafePath:
        try:
            source = self.guard.resolve_source(raw)
        except PathError as exc:
            if exc.code == NOT_FOUND:
                planned = self._planned_location(raw)
                if planned is not None:
                    claim = self._overlapping_claim(planned, state)
                    if claim is not None:
                        raise _Problem(
                            BATCH_CONFLICT,
                            f"'{raw}' does not exist yet: operation {claim.seq} ({claim.op}) only plans it; {_SPLIT_HINT}",
                        ) from exc
            raise
        self._check_claims(source.path, "source", state)
        return source

    def _planned_location(self, raw: str) -> Path | None:
        try:
            return self.guard.resolve_destination(raw).path
        except PathError:
            return None

    def _folder(self, raw: str, state: _State) -> tuple[Path, int]:
        """Destination folder of a move: an existing folder, or one an earlier mkdir creates."""
        try:
            folder = self.guard.resolve_read(raw)
        except PathError as exc:
            if exc.code != NOT_FOUND:
                raise
            planned = self.guard.resolve_destination(raw)  # canonical spelling + protection checks
            created = state.created.get(_key(planned.path))
            if created is not None:
                return created  # the mkdir's own spelling, so the stored target matches what will exist
            claim = self._overlapping_claim(planned.path, state)
            if claim is not None:
                raise _Problem(
                    BATCH_CONFLICT,
                    f"destination folder '{planned.rel}' depends on operation {claim.seq} ({claim.op}); {_SPLIT_HINT}",
                ) from exc
            raise _Problem(
                PARENT_MISSING,
                f"destination folder '{planned.rel}' does not exist; add a mkdir for it before this operation",
            ) from exc
        if not folder.is_dir:
            raise _Problem(INVALID_OPERATION, f"move 'dst' must be a folder, but '{folder.rel}' is a file; use rename to change a name")
        return folder.path, self._stat(folder.path, folder.rel).st_dev

    def _parent_dev(self, path: Path, state: _State) -> int:
        parent = path.parent
        created = state.created.get(_key(parent))
        if created is not None:
            return created[1]
        try:
            folder = self.guard.resolve_read(_posix(parent))
        except PathError as exc:
            if exc.code != NOT_FOUND:
                raise
            raise _Problem(
                PARENT_MISSING,
                f"parent folder of '{path.name}' does not exist; add a mkdir for each missing folder, outermost first",
            ) from exc
        return self._stat(folder.path, folder.rel).st_dev

    def _check_claims(self, path: Path, role: str, state: _State) -> None:
        for claim in state.claims:
            same = _key(path) == _key(claim.path)
            inside = not same and is_within(path, claim.path)
            above = not same and is_within(claim.path, path)
            if not (same or inside or above):
                continue
            if inside and role == "target" and claim.kind == "created":
                continue  # the one supported dependency: a target inside a folder an earlier mkdir creates
            what = f"operation {claim.seq} {_VERBS[claim.op]} '{self._display_rel(claim.path)}'"
            if same and role == "target" and claim.kind in ("created", "target"):
                raise _Problem(DUPLICATE_TARGET, f"{what} already; two operations cannot end at the same path")
            if same and claim.kind == "vacated" and role == "target":
                raise _Problem(BATCH_CONFLICT, f"{what} away; reusing a path vacated in the same batch is not supported")
            relation = "is the same entry as" if same else ("is inside" if inside else "contains")
            raise _Problem(BATCH_CONFLICT, f"this path {relation} one that {what}; {_SPLIT_HINT}")

    @staticmethod
    def _overlapping_claim(path: Path, state: _State) -> _Claim | None:
        for claim in state.claims:
            if claim.kind != "vacated" and is_within(path, claim.path):
                return claim
        return None

    @staticmethod
    def _claim_move(seq: int, op: str, source: SafePath, target: SafePath, state: _State) -> None:
        state.claims.append(_Claim(source.path, seq, op, "vacated"))
        state.claims.append(_Claim(target.path, seq, op, "target"))

    @staticmethod
    def _stat(path: Path, rel: str) -> os.stat_result:
        try:
            return os.stat(path)
        except OSError as exc:
            raise _Problem(PATH_INACCESSIBLE, f"cannot inspect '{rel}': {exc.strerror or exc}") from exc

    @staticmethod
    def _fingerprint(source: SafePath) -> dict[str, Any]:
        """What the source looked like at propose time; the executor compares it before acting."""
        try:
            st = os.lstat(source.path)
        except OSError as exc:
            raise _Problem(PATH_INACCESSIBLE, f"cannot inspect '{source.rel}': {exc.strerror or exc}") from exc
        is_dir = stat.S_ISDIR(st.st_mode)
        fp: dict[str, Any] = {"type": "dir" if is_dir else "file", "mtime_ns": st.st_mtime_ns, "dev": st.st_dev, "ino": st.st_ino}
        if not is_dir:
            fp["size"] = st.st_size
        return fp

    def _display_rel(self, path: Path) -> str:
        for root in self.guard.roots:
            if is_within(path, root):
                tail = str(path)[len(str(root)) :].lstrip("\\/")
                return tail.replace("\\", "/") if tail else "."
        return _posix(path)

    # -- storing and presenting ----------------------------------------------------------------------

    def _trash_path(self, plan: _Planned, batch_id: str) -> Path:
        assert plan.src is not None
        return self.guard.trash_dir(plan.src.root) / batch_id / str(plan.seq) / plan.src.path.name

    def _final_dst(self, plan: _Planned, batch_id: str) -> Path:
        if plan.op == "trash":
            return self._trash_path(plan, batch_id)
        assert plan.dst is not None
        return plan.dst.path

    def _new_operation(self, plan: _Planned, batch_id: str) -> NewOperation:
        return NewOperation(
            op=plan.op,
            src=_posix(plan.src.path) if plan.src else None,
            dst=_posix(self._final_dst(plan, batch_id)),
            src_fp=plan.src_fp,
        )

    def _result(self, record: BatchRecord, planned: list[_Planned]) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for plan, stored in zip(planned, record.operations):
            dst_path = self._final_dst(plan, record.batch_id)
            assert stored.seq == plan.seq and stored.dst == _posix(dst_path)
            row: dict[str, Any] = {
                "seq": plan.seq,
                "op": plan.op,
                "src": stored.src,
                "dst": stored.dst,
                "src_rel": plan.src.rel if plan.src else None,
                "dst_rel": self._display_rel(dst_path),
            }
            if plan.note:
                row["note"] = plan.note
            rows.append(row)
        return {
            "batch_id": record.batch_id,
            "state": record.state,
            "created_at": record.created_at,
            "expires_at": record.expires_at,
            "op_count": record.op_count,
            "summary": record.summary,
            "operations": rows,
            "preview": self._preview_text(record, planned, rows),
        }

    def _shown(self, path: Path) -> str:
        """A path for the human preview: relative to its root, prefixed with a root label [R1], [R2]
        ... when several roots are configured, so 'a.txt -> a.txt' across roots cannot happen."""
        rel = self._display_rel(path)
        if len(self.guard.roots) == 1:
            return rel
        for number, root in enumerate(self.guard.roots, start=1):
            if is_within(path, root):
                return f"[R{number}] {rel}"
        return _posix(path)

    def _preview_text(self, record: BatchRecord, planned: list[_Planned], rows: list[dict[str, Any]]) -> str:
        lines = [f"Batch {record.batch_id}: {record.summary} (proposed; expires {record.expires_at})"]
        if len(self.guard.roots) > 1:
            lines.append("Roots: " + "; ".join(f"[R{n}] {_posix(r)}" for n, r in enumerate(self.guard.roots, start=1)))
        for plan, row in zip(planned, rows):
            label = row["op"].upper().ljust(6)
            dst = self._shown(self._final_dst(plan, record.batch_id))
            change = dst if plan.src is None else f"{self._shown(plan.src.path)} -> {dst}"
            note = f"  ({row['note']})" if row.get("note") else ""
            lines.append(f"{row['seq']:>3}. {label} {change}{note}")
        lines.append("Nothing has been changed yet. Executing this batch requires the user's approval.")
        return "\n".join(lines)


def _summary(planned: Sequence[_Planned]) -> str:
    counts = {op: sum(1 for p in planned if p.op == op) for op in OPERATION_TYPES}
    return ", ".join(f"{n} {op}" for op, n in counts.items() if n)

