"""propose_batch (BatchProposer): validation, storage and preview. Step 8.

Every test builds its own root and database under tmp_path; the real sandbox and data/ are never used.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from vaultkeeper.common.config import Config, Limits, load_config
from vaultkeeper.common.errors import VaultError
from vaultkeeper.fileops import batch as b
from vaultkeeper.fileops.batch import BatchProposer, BatchRejected
from vaultkeeper.fileops.txlog import TransactionLog

WINDOWS = os.name == "nt"
windows_only = pytest.mark.skipif(not WINDOWS, reason="Windows (case-insensitive NTFS) behavior")


class Clock:
    def __init__(self) -> None:
        self.now = datetime.fromisoformat("2026-11-26T10:00:00+00:00")

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "sandbox"
    for folder in ("Downloads", "Docs/sub", "Images", "Other", "Empty"):
        (root / folder).mkdir(parents=True)
    files = {
        "Downloads/a.png": b"png",
        "Downloads/b.pdf": b"pdf-bytes",
        "Downloads/notes.txt": b"notes",
        "Docs/report.pdf": b"report",
        "Docs/sub/deep.txt": b"deep",
        "Images/existing.png": b"old",
        "Other/A.PNG": b"other png",
        "old.log": b"log",
        ".vaultkeeper_sandbox": b"",
    }
    for rel, data in files.items():
        (root / rel).write_bytes(data)
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.txt").write_bytes(b"secret")
    return Path(os.path.realpath(root))


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "data" / "vk.db"


def make_config(root: Path, db_path: Path, **limits: Any) -> Config:
    return Config(
        config_path=root.parent / "config.yaml",
        allowed_roots=(root,),
        db_path=db_path,
        limits=Limits(**limits),
    )


@pytest.fixture
def config(root: Path, db_path: Path) -> Config:
    return make_config(root, db_path)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def opened(db_path: Path, clock: Clock):
    """A factory that opens the temp log with a fixed clock and counts how often it was called."""
    logs: list[TransactionLog] = []

    def factory() -> TransactionLog:
        log = TransactionLog.open(db_path, clock=clock)
        logs.append(log)
        return log

    factory.logs = logs  # type: ignore[attr-defined]
    yield factory
    for log in logs:
        log.close()


@pytest.fixture
def proposer(config: Config, opened) -> BatchProposer:
    return BatchProposer(config, log_factory=opened)


def posix(path: Path) -> str:
    return path.as_posix()


def snapshot(*folders: Path) -> dict[str, tuple[bool, int, int]]:
    """Every entry below the folders: (is_dir, size, mtime_ns). Folder mtimes catch created children."""
    seen: dict[str, tuple[bool, int, int]] = {}
    for folder in folders:
        for dirpath, dirnames, filenames in os.walk(folder):
            for name in [*dirnames, *filenames, ""]:
                path = Path(dirpath, name) if name else Path(dirpath)
                st = os.lstat(path)
                seen[str(path)] = (path.is_dir(), st.st_size if not path.is_dir() else 0, st.st_mtime_ns)
    return seen


def rejected(proposer: BatchProposer, operations: list[Any]) -> list[dict[str, Any]]:
    with pytest.raises(BatchRejected) as info:
        proposer.propose_batch(operations)
    assert info.value.code == b.BATCH_REJECTED
    return info.value.problems


def codes(proposer: BatchProposer, operations: list[Any]) -> list[tuple[int, str]]:
    return [(p["index"], p["code"]) for p in rejected(proposer, operations)]


def rows(db_path: Path, table: str) -> int:
    if not db_path.exists():
        return 0
    with sqlite3.connect(db_path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def case_sensitive(folder: Path) -> bool:
    probe = folder / "CaseProbe"
    probe.write_bytes(b"")
    try:
        return not (folder / "caseprobe").exists()
    finally:
        probe.unlink()


# --- a valid batch ----------------------------------------------------------------------------------


def test_mkdir_then_move_into_it_is_previewed_in_order(proposer: BatchProposer, root: Path, opened):
    result = proposer.propose_batch(
        [
            {"op": "mkdir", "dst": "Sorted"},
            {"op": "mkdir", "dst": "Sorted/PDFs"},  # chained: parent created by op 1
            {"op": "move", "src": "Downloads/b.pdf", "dst": "Sorted/PDFs"},
            {"op": "move", "src": "Downloads/a.png", "dst": "Images"},
            {"op": "rename", "src": "Docs/report.pdf", "dst": "report-2026.pdf"},
            {"op": "trash", "src": "old.log"},
        ]
    )
    batch_id = result["batch_id"]
    assert result["state"] == "proposed" and result["op_count"] == 6
    assert result["summary"] == "2 mkdir, 2 move, 1 rename, 1 trash"
    assert result["created_at"] == "2026-11-26T10:00:00.000000+00:00"
    assert result["expires_at"] == "2026-11-26T10:15:00.000000+00:00"  # default TTL, 15 minutes

    ops = result["operations"]
    assert [o["seq"] for o in ops] == [1, 2, 3, 4, 5, 6]
    assert [(o["op"], o["src_rel"], o["dst_rel"]) for o in ops] == [
        ("mkdir", None, "Sorted"),
        ("mkdir", None, "Sorted/PDFs"),
        ("move", "Downloads/b.pdf", "Sorted/PDFs/b.pdf"),
        ("move", "Downloads/a.png", "Images/a.png"),
        ("rename", "Docs/report.pdf", "Docs/report-2026.pdf"),
        ("trash", "old.log", f".vaultkeeper_trash/{batch_id}/6/old.log"),
    ]
    assert ops[2]["src"] == posix(root / "Downloads" / "b.pdf")
    assert ops[2]["dst"] == posix(root / "Sorted" / "PDFs" / "b.pdf")
    assert ops[5]["dst"] == posix(root / ".vaultkeeper_trash" / batch_id / "6" / "old.log")
    assert ops[5]["note"] == "recoverable with undo"

    preview = result["preview"].splitlines()
    assert preview[0].startswith(f"Batch {batch_id}: 2 mkdir, 2 move, 1 rename, 1 trash")
    assert preview[1:7] == [
        "  1. MKDIR  Sorted",
        "  2. MKDIR  Sorted/PDFs",
        "  3. MOVE   Downloads/b.pdf -> Sorted/PDFs/b.pdf",
        "  4. MOVE   Downloads/a.png -> Images/a.png",
        "  5. RENAME Docs/report.pdf -> Docs/report-2026.pdf",
        f"  6. TRASH  old.log -> .vaultkeeper_trash/{batch_id}/6/old.log  (recoverable with undo)",
    ]
    assert "Nothing has been changed yet" in preview[-1]


def test_stored_batch_matches_the_preview(proposer: BatchProposer, root: Path, opened):
    result = proposer.propose_batch(
        [{"op": "mkdir", "dst": "New"}, {"op": "move", "src": "Downloads/a.png", "dst": "New"}, {"op": "trash", "src": "Empty"}]
    )
    stored = opened.logs[0].get_batch(result["batch_id"])
    assert stored is not None and stored.state == "proposed" and stored.summary == result["summary"]
    assert stored.expires_at == result["expires_at"]
    assert [(o.seq, o.op, o.src, o.dst, o.status) for o in stored.operations] == [
        (r["seq"], r["op"], r["src"], r["dst"], "pending") for r in result["operations"]
    ]
    assert stored.operations[0].src_fp is None  # mkdir has no source


def test_source_fingerprints_describe_the_entry_at_propose_time(proposer: BatchProposer, root: Path, opened):
    result = proposer.propose_batch([{"op": "move", "src": "Downloads/b.pdf", "dst": "Docs"}, {"op": "trash", "src": "Empty"}])
    file_fp, dir_fp = (o.src_fp for o in opened.logs[0].get_batch(result["batch_id"]).operations)
    posix_extra = (lambda st: {} if os.name == "nt" else {"ctime_ns": st.st_ctime_ns})
    st = os.lstat(root / "Downloads" / "b.pdf")
    assert file_fp == {"type": "file", "size": 9, "mtime_ns": st.st_mtime_ns, "dev": st.st_dev, "ino": st.st_ino, **posix_extra(st)}
    st = os.lstat(root / "Empty")
    assert dir_fp == {"type": "dir", "mtime_ns": st.st_mtime_ns, "dev": st.st_dev, "ino": st.st_ino, **posix_extra(st)}


def test_paths_are_stored_canonically(proposer: BatchProposer, root: Path):
    spelled = "Downloads/../Downloads/./a.png"
    if WINDOWS:
        spelled = "downloads/../DOWNLOADS/./A.PNG"  # case is canonicalized too
    result = proposer.propose_batch([{"op": "move", "src": spelled, "dst": posix(root / "Images")}])
    assert result["operations"][0]["src"] == posix(root / "Downloads" / "a.png")
    assert result["operations"][0]["dst"] == posix(root / "Images" / "a.png")


def test_configured_ttl_is_used(root: Path, db_path: Path, opened):
    proposer = BatchProposer(make_config(root, db_path, proposal_ttl_minutes=7), log_factory=opened)
    result = proposer.propose_batch([{"op": "mkdir", "dst": "New"}])
    assert result["expires_at"] == "2026-11-26T10:07:00.000000+00:00"


def test_null_for_an_unused_field_is_accepted(proposer: BatchProposer):
    result = proposer.propose_batch([{"op": "mkdir", "src": None, "dst": "New"}, {"op": "trash", "src": "old.log", "dst": None}])
    assert result["summary"] == "1 mkdir, 1 trash"


# --- proposing never touches the filesystem -----------------------------------------------------------


def test_valid_proposal_changes_nothing_on_disk(proposer: BatchProposer, root: Path, tmp_path: Path):
    before = snapshot(root, tmp_path / "outside")
    proposer.propose_batch(
        [
            {"op": "mkdir", "dst": "New"},
            {"op": "mkdir", "dst": "New/Deeper"},
            {"op": "move", "src": "Downloads/a.png", "dst": "New/Deeper"},
            {"op": "rename", "src": "Downloads/notes.txt", "dst": "renamed.txt"},
            {"op": "trash", "src": "Docs"},
        ]
    )
    assert snapshot(root, tmp_path / "outside") == before
    assert not (root / ".vaultkeeper_trash").exists() and not (root / "New").exists()


def test_rejected_proposal_changes_nothing_on_disk(proposer: BatchProposer, root: Path, tmp_path: Path):
    before = snapshot(root, tmp_path / "outside")
    rejected(proposer, [{"op": "mkdir", "dst": "New"}, {"op": "move", "src": "missing.txt", "dst": "New"}])
    assert snapshot(root, tmp_path / "outside") == before


# --- rejected batches store nothing ------------------------------------------------------------------


def test_rejected_proposal_opens_no_database(config: Config, db_path: Path):
    proposer = BatchProposer(config)  # default factory: TransactionLog.from_config(config)
    rejected(proposer, [{"op": "move", "src": "missing.txt", "dst": "Docs"}])
    assert not proposer.log_opened and not db_path.exists() and not db_path.parent.exists()
    proposer.propose_batch([{"op": "mkdir", "dst": "New"}])  # the first VALID proposal opens it
    assert proposer.log_opened and db_path.exists()
    proposer.close()


def test_rejected_proposal_leaves_no_rows_in_an_existing_log(proposer: BatchProposer, db_path: Path, opened):
    proposer.propose_batch([{"op": "mkdir", "dst": "First"}])
    assert rows(db_path, "batches") == 1 and rows(db_path, "operations") == 1
    # ops 1-2 are valid on their own; op 3 fails, so NONE of them may be stored
    rejected(
        proposer,
        [
            {"op": "mkdir", "dst": "Second"},
            {"op": "move", "src": "Downloads/a.png", "dst": "Second"},
            {"op": "move", "src": "Downloads/b.pdf", "dst": "../outside"},
        ],
    )
    assert rows(db_path, "batches") == 1 and rows(db_path, "operations") == 1
    assert len(opened.logs) == 1  # opened once, lazily, and reused


def test_every_problem_is_reported_with_its_index(proposer: BatchProposer):
    problems = rejected(
        proposer,
        [
            {"op": "move", "src": "missing.txt", "dst": "Docs"},
            {"op": "mkdir", "dst": "OK"},
            {"op": "delete", "src": "old.log"},
            {"op": "rename", "src": "Downloads/a.png", "dst": "../escape.png"},
        ],
    )
    assert [(p["index"], p["op"], p["code"]) for p in problems] == [
        (1, "move", "NOT_FOUND"),
        (3, "delete", b.INVALID_OPERATION),
        (4, "rename", b.INVALID_OPERATION),
    ]
    assert all(p["message"] for p in problems)


def test_rejection_message_lists_every_problem(proposer: BatchProposer):
    with pytest.raises(BatchRejected) as info:
        proposer.propose_batch([{"op": "trash", "src": "missing1"}, {"op": "trash", "src": "missing2"}])
    text = str(info.value)
    assert text.startswith("BATCH_REJECTED: 2 of 2 operation(s) are invalid; nothing was stored.")
    assert "op 1 (trash): NOT_FOUND" in text and "op 2 (trash): NOT_FOUND" in text


# --- request shape -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "operation, fragment",
    [
        ({"op": "move", "src": "old.log", "dst": "Docs", "overwrite": True}, "unknown field(s) 'overwrite'"),
        ({"op": "trash", "src": "old.log", "dst": "Docs"}, "VaultKeeper chooses the trash location"),
        ({"op": "mkdir", "src": "old.log", "dst": "New"}, "mkdir takes no 'src'"),
        ({"op": "move", "src": "old.log"}, "move requires 'dst'"),
        ({"op": "rename", "dst": "x.log"}, "rename requires 'src'"),
        ({"op": "trash"}, "trash requires 'src'"),
        ({"op": "mkdir", "dst": "   "}, "mkdir requires 'dst'"),
        ({"op": "move", "src": 5, "dst": "Docs"}, "'src' must be a string"),
        ({"op": "copy", "src": "old.log", "dst": "Docs"}, "'op' must be one of"),
        ({"src": "old.log"}, "'op' must be one of"),
        ("trash old.log", "must be an object"),
        ({1: "x", "op": "trash", "src": "old.log"}, "unknown field(s) 1"),
    ],
)
def test_malformed_operations_are_rejected(proposer: BatchProposer, operation, fragment):
    problems = rejected(proposer, [operation])
    assert problems[0]["code"] == b.INVALID_OPERATION and fragment in problems[0]["message"]


@pytest.mark.parametrize("operations", [[], "mkdir New", {"op": "mkdir", "dst": "New"}, None])
def test_operations_must_be_a_non_empty_list(proposer: BatchProposer, operations):
    with pytest.raises(VaultError) as info:
        proposer.propose_batch(operations)
    assert info.value.code == "INVALID_ARGUMENT"


def test_batch_size_limit(root: Path, db_path: Path, opened):
    proposer = BatchProposer(make_config(root, db_path, max_ops_per_batch=3), log_factory=opened)
    proposer.propose_batch([{"op": "mkdir", "dst": f"D{i}"} for i in range(3)])  # exactly the limit
    with pytest.raises(VaultError) as info:
        proposer.propose_batch([{"op": "mkdir", "dst": f"E{i}"} for i in range(4)])
    assert info.value.code == b.BATCH_TOO_LARGE and "limit of 3" in info.value.message
    assert rows(db_path, "batches") == 1


# --- containment and protected paths -----------------------------------------------------------------


@pytest.mark.parametrize(
    "operation, code",
    [
        ({"op": "move", "src": "../outside/secret.txt", "dst": "Docs"}, "PATH_OUTSIDE_ROOTS"),
        ({"op": "move", "src": "Downloads/a.png", "dst": "../outside"}, "PATH_OUTSIDE_ROOTS"),
        ({"op": "mkdir", "dst": "../outside/new"}, "PATH_OUTSIDE_ROOTS"),
        ({"op": "trash", "src": "Docs/../../outside/secret.txt"}, "PATH_OUTSIDE_ROOTS"),
        ({"op": "trash", "src": "."}, "PROTECTED_PATH"),  # "." is the root itself
        ({"op": "trash", "src": "../sandbox"}, "PROTECTED_PATH"),
        ({"op": "move", "src": ".vaultkeeper_sandbox", "dst": "Docs"}, "PROTECTED_PATH"),
        ({"op": "mkdir", "dst": ".vaultkeeper_trash"}, "PROTECTED_PATH"),
        ({"op": "mkdir", "dst": ".vaultkeeper_trash/x"}, "PROTECTED_PATH"),
        ({"op": "move", "src": "old.log", "dst": ".vaultkeeper_trash"}, "PROTECTED_PATH"),
        ({"op": "rename", "src": "old.log", "dst": ".vaultkeeper_trash"}, "PROTECTED_PATH"),
        ({"op": "rename", "src": "old.log", "dst": ".vaultkeeper_sandbox"}, "PROTECTED_PATH"),
        ({"op": "move", "src": "Downloads/a.png", "dst": "Docs/a?b"}, "PATH_INVALID"),
        ({"op": "rename", "src": "old.log", "dst": "bad:name.log"}, "PATH_INVALID"),
        ({"op": "rename", "src": "old.log", "dst": "CON"}, "PATH_INVALID"),
    ],
)
def test_out_of_root_and_protected_paths(proposer: BatchProposer, operation, code, db_path: Path):
    assert codes(proposer, [operation]) == [(1, code)]
    assert not db_path.exists()


def test_an_existing_trash_folder_is_protected_as_a_source(proposer: BatchProposer, root: Path):
    (root / ".vaultkeeper_trash" / "old").mkdir(parents=True)
    (root / ".vaultkeeper_trash" / "old" / "x.txt").write_bytes(b"x")
    assert codes(proposer, [{"op": "move", "src": ".vaultkeeper_trash/old/x.txt", "dst": "Docs"}]) == [(1, "PROTECTED_PATH")]
    assert codes(proposer, [{"op": "trash", "src": ".vaultkeeper_trash"}]) == [(1, "PROTECTED_PATH")]


def test_link_sources_are_refused(proposer: BatchProposer, root: Path, tmp_path: Path):
    link = root / "link"
    if WINDOWS:
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(tmp_path / "outside")], capture_output=True)
        if done.returncode != 0:
            pytest.skip("could not create a junction")
    else:
        os.symlink(tmp_path / "outside", link, target_is_directory=True)
    assert codes(proposer, [{"op": "trash", "src": "link"}]) == [(1, "SYMLINK_NOT_SUPPORTED")]
    assert codes(proposer, [{"op": "move", "src": "Downloads/a.png", "dst": "link"}]) == [(1, "PATH_OUTSIDE_ROOTS")]


# --- collisions with what exists ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "operation",
    [
        {"op": "mkdir", "dst": "Docs"},
        {"op": "mkdir", "dst": "old.log"},
        {"op": "rename", "src": "Downloads/a.png", "dst": "b.pdf"},
        {"op": "rename", "src": "Docs/sub", "dst": "report.pdf"},
    ],
)
def test_occupied_targets(proposer: BatchProposer, operation):
    assert codes(proposer, [operation]) == [(1, b.TARGET_EXISTS)]


def test_moving_onto_an_existing_name_is_refused(proposer: BatchProposer, root: Path):
    (root / "Docs" / "a.png").write_bytes(b"different")
    problems = rejected(proposer, [{"op": "move", "src": "Downloads/a.png", "dst": "Docs"}])
    assert problems[0]["code"] == b.TARGET_EXISTS and "ever overwritten" in problems[0]["message"]


def test_no_change_and_self_moves(proposer: BatchProposer):
    assert codes(proposer, [{"op": "move", "src": "Downloads/a.png", "dst": "Downloads"}]) == [(1, b.NO_CHANGE)]
    assert codes(proposer, [{"op": "rename", "src": "old.log", "dst": "old.log"}]) == [(1, b.NO_CHANGE)]
    assert codes(proposer, [{"op": "move", "src": "Docs", "dst": "Docs/sub"}]) == [(1, b.INVALID_OPERATION)]
    assert codes(proposer, [{"op": "move", "src": "Docs", "dst": "Docs"}]) == [(1, b.INVALID_OPERATION)]
    assert codes(proposer, [{"op": "move", "src": "old.log", "dst": "Docs/report.pdf"}]) == [(1, b.INVALID_OPERATION)]


def test_missing_parents_need_explicit_mkdirs(proposer: BatchProposer):
    assert codes(proposer, [{"op": "mkdir", "dst": "A/B"}]) == [(1, b.PARENT_MISSING)]
    assert codes(proposer, [{"op": "move", "src": "old.log", "dst": "Nowhere"}]) == [(1, b.PARENT_MISSING)]
    assert codes(proposer, [{"op": "mkdir", "dst": "Docs/report.pdf/x"}]) == [(1, "NOT_A_DIRECTORY")]
    # a failed mkdir creates nothing for later operations to rely on
    assert codes(proposer, [{"op": "mkdir", "dst": "A/B"}, {"op": "move", "src": "old.log", "dst": "A/B"}]) == [
        (1, b.PARENT_MISSING),
        (2, b.PARENT_MISSING),
    ]


# --- collisions and dependencies within the batch -----------------------------------------------------


@pytest.mark.parametrize(
    "operations, expected",
    [
        ([{"op": "mkdir", "dst": "New"}, {"op": "mkdir", "dst": "New"}], [(2, b.DUPLICATE_TARGET)]),
        (
            [{"op": "move", "src": "Downloads/a.png", "dst": "Docs"}, {"op": "rename", "src": "Docs/report.pdf", "dst": "a.png"}],
            [(2, b.DUPLICATE_TARGET)],
        ),
        (
            [{"op": "mkdir", "dst": "Docs/new"}, {"op": "rename", "src": "Docs/report.pdf", "dst": "new"}],
            [(2, b.DUPLICATE_TARGET)],
        ),
    ],
)
def test_duplicate_targets(proposer: BatchProposer, operations, expected):
    assert codes(proposer, operations) == expected


@pytest.mark.parametrize(
    "operations, fragment",
    [
        # an earlier move's destination used as a later source
        ([{"op": "move", "src": "old.log", "dst": "Docs"}, {"op": "rename", "src": "Docs/old.log", "dst": "x.log"}], "only plans it"),
        # a folder an earlier mkdir creates used as a source
        ([{"op": "mkdir", "dst": "New"}, {"op": "trash", "src": "New"}], "only plans it"),
        # the same entry twice
        ([{"op": "move", "src": "old.log", "dst": "Docs"}, {"op": "trash", "src": "old.log"}], "same entry"),
        # something inside a folder an earlier op moves
        ([{"op": "move", "src": "Docs", "dst": "Images"}, {"op": "trash", "src": "Docs/report.pdf"}], "is inside"),
        # a folder containing an entry an earlier op moves
        ([{"op": "trash", "src": "Docs/sub/deep.txt"}, {"op": "move", "src": "Docs", "dst": "Images"}], "contains"),
        # moving a folder that an earlier op moved something into
        ([{"op": "move", "src": "old.log", "dst": "Docs"}, {"op": "move", "src": "Docs", "dst": "Images"}], "contains"),
        # moving into a folder an earlier op trashes
        ([{"op": "trash", "src": "Docs"}, {"op": "move", "src": "old.log", "dst": "Docs/sub"}], "is inside"),
        # a folder containing a planned mkdir
        ([{"op": "mkdir", "dst": "Docs/new"}, {"op": "move", "src": "Docs", "dst": "Images"}], "contains"),
        # reusing a path an earlier op vacates (a swap needs a temporary name and two batches)
        ([{"op": "rename", "src": "Downloads/b.pdf", "dst": "x.pdf"}, {"op": "rename", "src": "Downloads/a.png", "dst": "b.pdf"}],
         "vacated"),
        # moving into a folder that only exists at an earlier op's destination
        ([{"op": "move", "src": "Empty", "dst": "Docs"}, {"op": "move", "src": "old.log", "dst": "Docs/Empty"}], "depends on operation 1"),
    ],
)
def test_conflicting_operations_within_the_batch(proposer: BatchProposer, operations, fragment):
    problems = rejected(proposer, operations)
    assert [p["code"] for p in problems] == [b.BATCH_CONFLICT]
    assert problems[0]["index"] == len(operations) and fragment in problems[0]["message"]


# --- case behavior -----------------------------------------------------------------------------------


@windows_only
def test_windows_case_only_rename_of_the_same_entry_is_allowed(proposer: BatchProposer, root: Path):
    result = proposer.propose_batch([{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}])
    op = result["operations"][0]
    assert op["note"] == "case-only rename"
    assert op["src"] == posix(root / "Downloads" / "notes.txt") and op["dst"] == posix(root / "Downloads" / "Notes.txt")
    assert "(case-only rename)" in result["preview"]


@windows_only
def test_windows_case_variant_of_another_entry_collides(proposer: BatchProposer, root: Path):
    assert codes(proposer, [{"op": "rename", "src": "Downloads/b.pdf", "dst": "NOTES.TXT"}]) == [(1, b.TARGET_EXISTS)]
    (root / "Other" / "REPORT.PDF").write_bytes(b"x")
    assert codes(proposer, [{"op": "move", "src": "Docs/report.pdf", "dst": "Other"}]) == [(1, b.TARGET_EXISTS)]
    assert codes(proposer, [{"op": "mkdir", "dst": "docs"}]) == [(1, b.TARGET_EXISTS)]


@windows_only
def test_windows_targets_differing_only_in_case_are_duplicates(proposer: BatchProposer):
    operations = [{"op": "move", "src": "Downloads/a.png", "dst": "Docs"}, {"op": "move", "src": "Other/A.PNG", "dst": "Docs"}]
    assert codes(proposer, operations) == [(2, b.DUPLICATE_TARGET)]
    assert codes(proposer, [{"op": "mkdir", "dst": "New"}, {"op": "mkdir", "dst": "NEW"}]) == [(2, b.DUPLICATE_TARGET)]



@windows_only
def test_windows_target_inside_a_planned_folder_uses_the_mkdir_spelling(proposer: BatchProposer, root: Path):
    result = proposer.propose_batch([{"op": "mkdir", "dst": "New"}, {"op": "move", "src": "old.log", "dst": "nEW"}])
    assert result["operations"][1]["dst"] == posix(root / "New" / "old.log")

@pytest.mark.skipif(WINDOWS, reason="case-sensitive POSIX behavior")
def test_posix_case_variants_are_different_entries(proposer: BatchProposer, root: Path):
    if not case_sensitive(root):
        pytest.skip("this filesystem is case-insensitive")
    result = proposer.propose_batch([{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}])
    assert "note" not in result["operations"][0]  # an ordinary rename to a new name
    (root / "Downloads" / "Notes.txt").write_bytes(b"another file")
    assert codes(proposer, [{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}]) == [(1, b.TARGET_EXISTS)]
    both = proposer.propose_batch(
        [{"op": "move", "src": "Downloads/a.png", "dst": "Docs"}, {"op": "move", "src": "Other/A.PNG", "dst": "Docs"}]
    )
    assert [o["dst_rel"] for o in both["operations"]] == ["Docs/a.png", "Docs/A.PNG"]


# --- lazy log -----------------------------------------------------------------------------------------


def test_log_is_opened_once_on_the_first_valid_proposal(proposer: BatchProposer, opened):
    rejected(proposer, [{"op": "trash", "src": "missing"}])
    assert opened.logs == []
    first = proposer.propose_batch([{"op": "mkdir", "dst": "One"}])
    second = proposer.propose_batch([{"op": "mkdir", "dst": "Two"}])
    assert len(opened.logs) == 1 and first["batch_id"] != second["batch_id"]


def test_proposals_are_independent_until_executed(proposer: BatchProposer):
    # Nothing ran, so a second proposal sees the same disk as the first (Step 9 revalidates).
    first = proposer.propose_batch([{"op": "move", "src": "old.log", "dst": "Docs"}])
    second = proposer.propose_batch([{"op": "trash", "src": "old.log"}])
    assert first["batch_id"] != second["batch_id"]


# --- correction pass: hard links, trash location, multi-root preview, TTL -----------------------------


def test_hard_link_at_the_rename_target_is_occupied_not_case_only(proposer: BatchProposer, root: Path):
    try:
        os.link(root / "old.log", root / "occupied.log")
    except OSError as exc:
        pytest.skip(f"hard links are not supported here: {exc}")
    problems = rejected(proposer, [{"op": "rename", "src": "old.log", "dst": "occupied.log"}])
    assert [p["code"] for p in problems] == [b.TARGET_EXISTS]  # same inode, different directory entry


@pytest.mark.skipif(WINDOWS, reason="NTFS cannot hold two names differing only in case in one folder")
def test_hard_link_that_is_a_case_variant_is_still_occupied(proposer: BatchProposer, root: Path):
    if not case_sensitive(root):
        pytest.skip("this filesystem is case-insensitive")
    os.link(root / "old.log", root / "Old.log")  # a case variant AND the same inode, but another entry
    assert codes(proposer, [{"op": "rename", "src": "old.log", "dst": "Old.log"}]) == [(1, b.TARGET_EXISTS)]


@windows_only
def test_windows_case_only_rename_survives_the_stricter_rule(proposer: BatchProposer, root: Path):
    os.link(root / "Downloads" / "notes.txt", root / "Downloads" / "linked.txt")  # an unrelated hard link
    result = proposer.propose_batch([{"op": "rename", "src": "Downloads/notes.txt", "dst": "NOTES.txt"}])
    assert result["operations"][0]["note"] == "case-only rename"
    assert codes(proposer, [{"op": "rename", "src": "Downloads/notes.txt", "dst": "LINKED.TXT"}]) == [(1, b.TARGET_EXISTS)]


def test_trash_location_that_is_a_file_is_refused(config: Config, root: Path, db_path: Path):
    (root / ".vaultkeeper_trash").write_bytes(b"not a folder")
    proposer = BatchProposer(config)
    problems = rejected(proposer, [{"op": "trash", "src": "old.log"}])
    assert [p["code"] for p in problems] == [b.TRASH_UNAVAILABLE] and "not an ordinary folder" in problems[0]["message"]
    assert not proposer.log_opened and not db_path.exists()


@pytest.mark.parametrize("target", ["inside", "outside"])
def test_trash_location_that_is_a_link_is_refused(proposer: BatchProposer, root: Path, tmp_path: Path, db_path: Path, target):
    destination = root / "Empty" if target == "inside" else tmp_path / "outside"
    link = root / ".vaultkeeper_trash"
    if WINDOWS:
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(destination)], capture_output=True)
        if done.returncode != 0:
            pytest.skip("could not create a junction")
    else:
        os.symlink(destination, link, target_is_directory=True)
    problems = rejected(proposer, [{"op": "trash", "src": "old.log"}])
    assert [p["code"] for p in problems] == [b.TRASH_UNAVAILABLE] and "symlink or junction" in problems[0]["message"]
    assert not db_path.exists()


def test_existing_ordinary_trash_folder_is_fine(proposer: BatchProposer, root: Path):
    (root / ".vaultkeeper_trash" / "older-batch").mkdir(parents=True)
    result = proposer.propose_batch([{"op": "trash", "src": "old.log"}])
    assert result["operations"][0]["dst_rel"].startswith(".vaultkeeper_trash/")


def test_absent_trash_folder_is_fine_and_not_created(proposer: BatchProposer, root: Path):
    proposer.propose_batch([{"op": "trash", "src": "old.log"}])
    assert not (root / ".vaultkeeper_trash").exists()  # the executor creates it (step 9)


def test_cross_root_preview_labels_each_root(root: Path, tmp_path: Path, db_path: Path, opened):
    photos = tmp_path / "photos"
    photos.mkdir()
    photos = Path(os.path.realpath(photos))
    config = Config(config_path=tmp_path / "config.yaml", allowed_roots=(root, photos), db_path=db_path)
    proposer = BatchProposer(config, log_factory=opened)
    result = proposer.propose_batch(
        [{"op": "move", "src": "old.log", "dst": posix(photos)}, {"op": "trash", "src": "Downloads/a.png"}]
    )
    op = result["operations"][0]
    assert op["src"] == posix(root / "old.log") and op["dst"] == posix(photos / "old.log")  # structured: canonical
    lines = result["preview"].splitlines()
    assert lines[1] == f"Roots: [R1] {posix(root)}; [R2] {posix(photos)}"
    assert lines[2] == "  1. MOVE   [R1] old.log -> [R2] old.log"
    assert lines[3].startswith(f"  2. TRASH  [R1] Downloads/a.png -> [R1] .vaultkeeper_trash/{result['batch_id']}/2/a.png")


def test_single_root_preview_has_no_root_labels(proposer: BatchProposer):
    preview = proposer.propose_batch([{"op": "move", "src": "old.log", "dst": "Docs"}])["preview"]
    assert "[R1]" not in preview and "Roots:" not in preview and "  1. MOVE   old.log -> Docs/old.log" in preview


@pytest.mark.parametrize("minutes", [10**30, 5_000_000_000])  # overflows timedelta / overflows datetime
def test_unrepresentable_ttl_is_a_coded_error_before_the_log_opens(root: Path, db_path: Path, minutes):
    proposer = BatchProposer(make_config(root, db_path, proposal_ttl_minutes=minutes))
    with pytest.raises(VaultError) as info:
        proposer.propose_batch([{"op": "mkdir", "dst": "New"}])
    assert info.value.code == b.CONFIG_UNSUPPORTED and "proposal_ttl_minutes" in info.value.message
    assert not proposer.log_opened and not db_path.exists() and not db_path.parent.exists()


def test_config_loader_still_accepts_a_huge_ttl(root: Path, tmp_path: Path):
    config_file = tmp_path / "huge.yaml"
    config_file.write_text(
        f"allowed_roots:\n  - '{posix(root)}'\ndb_path: '{posix(tmp_path / 'data' / 'vk.db')}'\n"
        f"limits:\n  proposal_ttl_minutes: {10**30}\n",
        encoding="utf-8",
    )
    assert load_config(config_file).limits.proposal_ttl_minutes == 10**30  # D8 policy unchanged


def test_case_variant_with_a_distinct_canonical_spelling_is_occupied(proposer: BatchProposer, root: Path, monkeypatch):
    """The guard reports the occupant's canonical path. If that spelling differs from the source's
    (another entry, e.g. 'NOTES.TXT' next to 'notes.txt' on a volume that allows both), the rename is
    NOT case-only, even though normcase would make the two equal on Windows."""
    from dataclasses import replace

    real = proposer.guard.resolve_destination
    occupant = root / "Downloads" / "NOTES.TXT"

    def distinct_occupant(raw):
        found = real(raw)
        return replace(found, exists=True, is_dir=False, existing=occupant)

    monkeypatch.setattr(proposer.guard, "resolve_destination", distinct_occupant)
    assert codes(proposer, [{"op": "rename", "src": "Downloads/notes.txt", "dst": "Notes.txt"}]) == [(1, b.TARGET_EXISTS)]


@windows_only
def test_windows_genuine_case_only_rename_compares_exact_spellings(proposer: BatchProposer, root: Path):
    result = proposer.propose_batch([{"op": "rename", "src": "downloads/NOTES.TXT", "dst": "Notes.TXT"}])
    op = result["operations"][0]
    assert op["note"] == "case-only rename"
    assert op["src"] == posix(root / "Downloads" / "notes.txt")  # the on-disk spelling, not the caller's


def test_ttl_too_large_to_print_is_still_a_coded_error(root: Path, db_path: Path):
    huge = int("f" * 5000, 16)  # ~6000 decimal digits: str(huge) raises ValueError (int digit limit)
    with pytest.raises(ValueError):
        str(huge)
    proposer = BatchProposer(make_config(root, db_path, proposal_ttl_minutes=huge))
    with pytest.raises(VaultError) as info:
        proposer.propose_batch([{"op": "mkdir", "dst": "New"}])
    assert info.value.code == b.CONFIG_UNSUPPORTED and "limits.proposal_ttl_minutes" in info.value.message
    assert not proposer.log_opened and not db_path.exists() and not db_path.parent.exists()

