"""Tests for vaultkeeper.rag.indexer: incremental indexing, end to end over real files and a real SQLite
index. Embeddings come from a fake transport; everything lives under tmp_path."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path

import httpx2
import pytest

from test_rag_embed import LOCAL_MODEL, unit
from test_rag_extract import docx, pdf
from test_rag_sources import age, make_dir_link, put
from vaultkeeper.common.config import Config, ConfigError, RagSettings, load_config
from vaultkeeper.common.errors import VaultError
from vaultkeeper.common.runlock import RunLock, lock_path_for
from vaultkeeper.fileops.txlog import NewOperation, TransactionLog
from vaultkeeper.rag import extract as X
from vaultkeeper.rag import indexer as I
from vaultkeeper.rag import sources as S
from vaultkeeper.rag.embed import OllamaEmbedder
from vaultkeeper.rag.indexer import IndexReport, run_index
from vaultkeeper.rag.store import IndexStore, index_path

DIM = 8
PREFIX = "search_document: "


def fake_vector(text: str) -> list[float]:
    return [b - 127.5 for b in hashlib.sha256(text.encode()).digest()[:DIM]]


class World:
    """One disposable setup: docs folder, config, fake Ollama, and helpers."""

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.docs = tmp / "docs"
        self.docs.mkdir()
        (tmp / "fileops").mkdir()
        self.settings: dict = {"chunk_chars": 40, "chunk_overlap_chars": 10, "embed_batch_size": 2, "embedding_dimensions": DIM}
        self.requests: list[list[str]] = []  # the texts of each request, without the prefix
        self.fail = lambda texts: None  # may return a Response or raise
        self.shown = 0
        self.model_info: dict = LOCAL_MODEL

    def config(self, **kw) -> Config:
        base = Config(
            config_path=self.tmp / "c.yaml",
            allowed_roots=((self.tmp / "fileops").resolve(),),
            db_path=(self.tmp / "data" / "vk.db").resolve(),
            index_folders=(self.docs.resolve(),),
            rag=RagSettings(**self.settings),
        )
        return replace(base, **kw)

    def embedder(self, env: dict[str, str] | None = None) -> OllamaEmbedder:
        def handle(request: httpx2.Request) -> httpx2.Response:
            if request.url.path.endswith("/api/show"):
                self.shown += 1
                return httpx2.Response(200, json=self.model_info)
            texts = [t.removeprefix(PREFIX) for t in json.loads(request.content)["input"]]
            self.requests.append(texts)
            failure = self.fail(texts)
            return failure or httpx2.Response(200, json={"embeddings": [fake_vector(t) for t in texts]})

        return OllamaEmbedder(RagSettings(**self.settings), env or {}, transport=httpx2.MockTransport(handle))

    def run(self, **kw) -> IndexReport:
        self.requests.clear()
        with self.embedder() as embedder:
            return run_index(self.config(**kw), embedder)

    @property
    def sent(self) -> list[str]:
        return [t for texts in self.requests for t in texts]

    def rows(self, sql: str) -> list[tuple]:
        conn = sqlite3.connect(index_path(self.config()))
        try:
            return conn.execute(sql).fetchall()
        finally:
            conn.close()

    def texts(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for rel, text in self.rows("SELECT rel, text FROM sources JOIN chunks USING (source_id) ORDER BY rel, ordinal"):
            found.setdefault(rel, []).append(text)
        return found

    def snapshot(self) -> dict[str, list[tuple]]:
        """Every stored row, so 'nothing changed' means exactly that."""
        return {
            t: self.rows(f"SELECT * FROM {t} ORDER BY 1")
            for t in ("sources", "chunks", "chunks_fts_content", "chunks_vec_rowids", "chunks_vec_vector_chunks00")
        }

    def check(self) -> None:
        """Chunk, FTS and vector rows correspond one to one, with no leftovers."""
        spec = self.embedder().spec
        with IndexStore.open(index_path(self.config()), spec) as store:
            c = store.counts()
            assert c["chunks"] == c["fts"] == c["vectors"]
            execute = store._conn.execute
            assert execute("SELECT chunk_id FROM chunks ORDER BY 1").fetchall() == execute("SELECT rowid FROM chunks_fts ORDER BY 1").fetchall()
            assert execute("SELECT chunk_id, text FROM chunks ORDER BY 1").fetchall() == execute("SELECT rowid, text FROM chunks_fts ORDER BY 1").fetchall()
            for chunk_id, text in execute("SELECT chunk_id, text FROM chunks").fetchall():
                (stored,) = execute("SELECT embedding FROM chunks_vec WHERE rowid = ?", (chunk_id,)).fetchone()
                assert stored == unit(fake_vector(text))
            assert execute("SELECT count(*) FROM chunks WHERE source_id NOT IN (SELECT source_id FROM sources)").fetchone() == (0,)
            assert execute("SELECT count(*), count(DISTINCT source_id || ':' || ordinal) FROM chunks").fetchone() == (c["chunks"],) * 2
            assert execute("PRAGMA integrity_check").fetchone() == ("ok",)


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def tree(folder: Path) -> dict[str, tuple]:
    return {p.relative_to(folder).as_posix(): (p.read_bytes(), os.stat(p).st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


LONG = "\n".join(f"line number {i} of the long file" for i in range(12))


# --- first run and reruns -----------------------------------------------------------------------------


def test_first_index_of_all_formats(world: World):
    put(world.docs / "a.txt", "alpha text"), put(world.docs / "sub" / "日本 é.md", "# beta")
    put(world.docs / "c.pdf", pdf("gamma page")), put(world.docs / "d.docx", docx("delta", "epsilon"))
    put(world.docs / "empty.txt", ""), put(world.docs / "bad.pdf", "nonsense"), put(world.docs / "skip.png", "x")
    before = tree(world.docs)
    report = world.run()
    assert (report.discovered, report.indexed, report.without_text, report.unchanged) == (6, 4, 2, 0)
    assert report.failures == () and report.complete and report.aborted is None and report.chunks_embedded == 4
    assert world.texts() == {"a.txt": ["alpha text"], "c.pdf": ["gamma page"], "d.docx": ["delta\nepsilon"], "sub/日本 é.md": ["# beta"]}
    assert dict(world.rows("SELECT rel, status FROM sources"))["bad.pdf"] == "malformed"
    cite = "SELECT cite_kind, cite_start, cite_end FROM chunks JOIN sources USING (source_id) WHERE rel = 'd.docx'"
    assert world.rows(cite) == [("paragraph", 1, 2)]
    assert world.rows("SELECT path FROM sources WHERE rel = 'a.txt'") == [((world.docs / "a.txt").resolve().as_posix(),)]
    assert world.rows("SELECT content_hash FROM sources WHERE rel = 'a.txt'") == [(hashlib.sha256(b"alpha text").hexdigest(),)]
    assert tree(world.docs) == before
    world.check()


def test_unchanged_rerun_neither_reads_extracts_embeds_nor_writes(world: World, monkeypatch):
    put(world.docs / "a.txt", LONG), put(world.docs / "empty.txt", ""), put(world.docs / "bad.docx", "x")
    world.run()
    before = world.snapshot()
    monkeypatch.setattr(I, "read_source", lambda *a: pytest.fail("must not read"))
    monkeypatch.setattr(I, "extract_bytes", lambda *a: pytest.fail("must not extract"))
    report = world.run()
    assert (report.unchanged, report.indexed, report.refreshed, report.removed) == (3, 0, 0, 0)
    assert world.requests == [] and world.snapshot() == before


def test_metadata_only_change_refreshes_without_extracting_or_embedding(world: World, monkeypatch):
    path = put(world.docs / "a.txt", LONG)
    world.run()
    before = world.snapshot()
    age(path)
    with monkeypatch.context() as m:
        m.setattr(I, "extract_bytes", lambda *a: pytest.fail("must not extract"))
        report = world.run()
    assert (report.refreshed, report.indexed, report.unchanged) == (1, 0, 0) and world.requests == []
    after = world.snapshot()
    assert {k: v for k, v in after.items() if k != "sources"} == {k: v for k, v in before.items() if k != "sources"}
    assert world.rows("SELECT mtime_ns FROM sources") == [(os.stat(path).st_mtime_ns,)]
    assert world.run().unchanged == 1  # and the next run skips it entirely


def test_file_replaced_by_an_identical_copy_is_only_refreshed(world: World):
    path = put(world.docs / "a.txt", LONG)
    world.run()
    os.replace(put(world.tmp / "copy.txt", LONG), path)
    assert world.run().refreshed == 1 and world.requests == []


def test_the_bytes_hashed_are_the_bytes_parsed(world: World, monkeypatch):
    put(world.docs / "a.txt", "real content")
    parsed: list[bytes] = []
    original = I.extract_bytes
    monkeypatch.setattr(I, "extract_bytes", lambda data, *a: (parsed.append(data), original(data, *a))[1])
    reads: list[bytes] = []
    real_read = I.read_source
    monkeypatch.setattr(I, "read_source", lambda *a: (reads.append(real_read(*a)), reads[-1])[1])
    world.run()
    assert len(reads) == 1 and parsed[0] is reads[0]
    assert world.rows("SELECT content_hash FROM sources") == [(hashlib.sha256(parsed[0]).hexdigest(),)]


def test_only_an_edited_file_is_processed_again(world: World):
    for name in ("a", "b", "c"):
        put(world.docs / f"{name}.txt", f"content of {name}")
    world.run()
    others = "SELECT chunk_id, text FROM chunks WHERE text NOT LIKE '%b%' ORDER BY 1"
    before = world.rows(others)
    put(world.docs / "b.txt", "brand new content")
    report = world.run()
    assert (report.indexed, report.unchanged) == (1, 2) and world.sent == ["brand new content"]
    assert world.texts() == {"a.txt": ["content of a"], "b.txt": ["brand new content"], "c.txt": ["content of c"]}
    assert world.rows(others) == before
    world.check()


def test_a_shrinking_file_leaves_no_stale_rows(world: World):
    path = put(world.docs / "a.txt", LONG)
    world.run()
    assert len(world.texts()["a.txt"]) > 5
    path.write_text("short")
    world.run()
    assert world.texts() == {"a.txt": ["short"]}
    world.check()


@pytest.mark.parametrize(
    "data, status", [(b"", "empty"), (b"a\0b", "not_text"), (b"x" * 200, "too_large")], ids=["empty", "binary", "oversized"]
)
def test_a_file_that_stops_having_text_loses_its_rows_and_is_then_skipped(world: World, data: bytes, status: str):
    world.settings["max_file_bytes"] = 100
    path = put(world.docs / "a.txt", "some text")
    world.run()
    path.write_bytes(data)
    report = world.run()
    assert report.without_text == 1 and report.failures == () and world.texts() == {}
    assert world.rows("SELECT status FROM sources") == [(status,)]
    assert world.run().unchanged == 1
    world.check()


def test_changed_extraction_or_chunk_settings_reprocess_even_unchanged_files(world: World):
    put(world.docs / "a.txt", LONG)
    world.run()
    n = len(world.texts()["a.txt"])
    world.settings["chunk_chars"] = 80
    report = world.run()
    assert report.indexed == 1 and len(world.texts()["a.txt"]) < n
    assert world.run().unchanged == 1
    world.check()


def test_request_limits_are_not_part_of_the_pipeline(world: World):
    put(world.docs / "a.txt", LONG)
    world.run()
    world.settings.update(embed_batch_size=5, embed_timeout_seconds=7.0, max_files=99)
    assert world.run().unchanged == 1


def test_files_with_too_many_chunks_are_an_explicit_outcome(world: World):
    world.settings["max_chunks_per_file"] = 3
    put(world.docs / "a.txt", LONG), put(world.docs / "ok.txt", "fine")
    report = world.run()
    assert (report.without_text, report.indexed) == (1, 1) and world.sent == ["fine"]
    status, detail = world.rows("SELECT status, detail FROM sources WHERE rel = 'a.txt'")[0]
    assert status == "too_large" and "max_chunks_per_file" in detail


# --- rename, removal, discovery ---------------------------------------------------------------------------


def test_rename_moves_the_rows_to_the_new_path(world: World):
    path = put(world.docs / "old.txt", "same content")
    world.run()
    path.rename(world.docs / "new.txt")
    report = world.run()
    assert (report.indexed, report.removed) == (1, 1)
    assert world.texts() == {"new.txt": ["same content"]}
    world.check()


def test_removed_files_are_pruned_after_a_complete_discovery(world: World):
    put(world.docs / "a.txt", "alpha"), put(world.docs / "b.txt", "beta").unlink()
    path = put(world.docs / "b.txt", "beta")
    world.run()
    path.unlink()
    report = world.run()
    assert report.removed == 1 and world.texts() == {"a.txt": ["alpha"]} and world.requests == []
    world.check()


def test_files_that_leave_the_scope_are_pruned(world: World):
    put(world.docs / "a.txt", "alpha"), put(world.docs / "private" / "b.txt", "beta")
    world.run()
    report = world.run(index_exclude=(*Config.index_exclude, "private"))
    assert report.removed == 1 and world.texts() == {"a.txt": ["alpha"]}


@pytest.mark.parametrize("reason", ["unreadable folder", "max_files", "scan budget"])
def test_incomplete_discovery_never_prunes(world: World, monkeypatch, reason: str):
    put(world.docs / "a.txt", "alpha"), put(world.docs / "sub" / "b.txt", "beta")
    world.run()
    put(world.docs / "a.txt", "alpha two")
    if reason == "unreadable folder":
        real = os.scandir

        def deny(path):
            if os.path.basename(path) == "sub":
                raise PermissionError(13, "denied")
            return real(path)

        monkeypatch.setattr(os, "scandir", deny)
    elif reason == "max_files":
        world.settings["max_files"] = 1
    else:
        world.settings.update(max_scanned_entries=2, max_files=1)
    report = world.run()
    assert not report.complete and report.removed == 0 and not report.pruned
    assert world.texts()["sub/b.txt"] == ["beta"] and world.texts()["a.txt"] == ["alpha two"]  # what was seen is still updated
    monkeypatch.undo()
    world.settings.update(max_files=100, max_scanned_entries=100)
    (world.docs / "sub" / "b.txt").unlink()
    assert world.run().removed == 1


def test_missing_index_folder_fails_without_touching_the_index(world: World):
    put(world.docs / "a.txt", "alpha")
    world.run()
    before = world.snapshot()
    world.docs.rename(world.tmp / "unplugged")
    with pytest.raises(VaultError):
        world.run()
    assert world.snapshot() == before


def test_replaced_index_folder_is_refused_and_its_rows_are_kept(world: World):
    put(world.docs / "a.txt", "alpha")
    world.run()
    before = world.snapshot()
    put(world.tmp / "sibling" / "SENTINEL.txt", "never send")
    config = world.config()
    world.docs.rename(world.tmp / "moved")
    make_dir_link(world.docs, world.tmp / "sibling")
    world.requests.clear()
    with world.embedder() as embedder, pytest.raises(VaultError) as info:
        run_index(config, embedder)
    assert info.value.code == "ROOT_UNAVAILABLE" and world.requests == [] and world.snapshot() == before


def scope_rows(world: World) -> list[tuple]:
    return world.rows("SELECT path, root, rel FROM sources ORDER BY path")


def test_a_scope_change_that_keeps_a_file_refreshes_its_root_and_rel(world: World, monkeypatch):
    path = put(world.docs / "sub" / "a.txt", LONG)
    inner = (world.docs / "sub").resolve()
    world.run()
    before = world.snapshot()
    monkeypatch.setattr(I, "read_source", lambda *a: pytest.fail("must not read"))
    report = world.run(index_folders=(inner,))
    assert (report.refreshed, report.indexed, report.unchanged, report.removed) == (1, 0, 0, 0)
    assert world.requests == [] and world.shown == 1  # only the first run talked to Ollama at all
    assert scope_rows(world) == [(path.resolve().as_posix(), inner.as_posix(), "a.txt")]
    after = world.snapshot()
    assert {k: v for k, v in after.items() if k != "sources"} == {k: v for k, v in before.items() if k != "sources"}
    assert world.run(index_folders=(inner,)).unchanged == 1
    # ... and back again.
    assert world.run().refreshed == 1
    assert scope_rows(world) == [(path.resolve().as_posix(), world.docs.resolve().as_posix(), "sub/a.txt")]
    world.check()


def test_a_scope_change_together_with_a_metadata_change(world: World):
    path = put(world.docs / "sub" / "a.txt", LONG)
    inner = (world.docs / "sub").resolve()
    world.run()
    age(path)
    report = world.run(index_folders=(inner,))
    assert report.refreshed == 1 and world.requests == []
    assert scope_rows(world) == [(path.resolve().as_posix(), inner.as_posix(), "a.txt")]
    assert world.run(index_folders=(inner,)).unchanged == 1


def test_a_scope_change_prunes_only_what_left(world: World):
    put(world.docs / "sub" / "a.txt", "alpha"), put(world.docs / "b.txt", "beta")
    world.run()
    report = world.run(index_folders=((world.docs / "sub").resolve(),))
    assert (report.refreshed, report.removed) == (1, 1) and world.requests == []
    assert world.texts() == {"a.txt": ["alpha"]}
    world.check()


# --- failures and retry -------------------------------------------------------------------------------------


def unavailable(texts):
    raise httpx2.ConnectError("refused")


def test_transient_embedding_failure_keeps_the_previous_rows(world: World):
    put(world.docs / "a.txt", "old alpha")
    world.run()
    before = world.snapshot()
    put(world.docs / "a.txt", "new alpha text")
    world.fail = unavailable
    report = world.run()
    assert report.indexed == 0 and report.aborted == "EMBED_UNAVAILABLE"
    assert [(f.rel, f.code) for f in report.failures] == [("a.txt", "EMBED_UNAVAILABLE")]
    assert world.snapshot() == before
    world.fail = lambda texts: None
    assert world.run().indexed == 1 and world.texts() == {"a.txt": ["new alpha text"]}
    world.check()


def test_failure_after_an_earlier_batch_of_the_same_file_stores_none_of_it(world: World):
    put(world.docs / "a.txt", "old alpha")
    world.run()
    before = world.snapshot()
    put(world.docs / "a.txt", LONG)
    world.fail = lambda texts: httpx2.Response(503) if len(world.requests) == 3 else None
    report = world.run()
    assert len(world.requests) == 3 and report.chunks_embedded == 0  # two good batches, then the failure
    assert [f.code for f in report.failures] == ["EMBED_SERVER_ERROR"]
    assert world.snapshot() == before
    world.fail = lambda texts: None
    report = world.run()
    assert report.indexed == 1 and len(world.texts()["a.txt"]) == report.chunks_embedded
    world.check()


def test_failure_on_a_new_file_stores_no_source_row(world: World):
    put(world.docs / "a.txt", LONG)
    world.fail = lambda texts: httpx2.Response(503) if len(world.requests) == 2 else None
    world.run()
    assert world.rows("SELECT * FROM sources") == []
    world.fail = lambda texts: None
    assert world.run().indexed == 1
    world.check()


def test_files_committed_before_a_failure_are_not_processed_again(world: World):
    for name in ("a", "b", "c"):
        put(world.docs / f"{name}.txt", f"content {name}")
    world.fail = lambda texts: unavailable(texts) if texts == ["content b"] else None
    report = world.run()
    assert (report.indexed, report.not_processed, report.aborted) == (1, 1, "EMBED_UNAVAILABLE")
    assert world.texts() == {"a.txt": ["content a"]}
    world.fail = lambda texts: None
    report = world.run()
    assert (report.unchanged, report.indexed) == (1, 2) and world.sent == ["content b", "content c"]
    world.check()


def test_an_aborted_run_still_prunes_after_a_complete_discovery(world: World):
    put(world.docs / "a.txt", "alpha")
    gone = put(world.docs / "b.txt", "beta")
    world.run()
    gone.unlink()
    put(world.docs / "a.txt", "alpha two")
    world.fail = unavailable
    report = world.run()
    assert report.aborted and report.removed == 1 and world.texts() == {"a.txt": ["alpha"]}


def test_a_failed_file_is_present_so_it_is_never_pruned(world: World, monkeypatch):
    path = put(world.docs / "a.txt", "alpha")
    world.run()
    age(path)
    monkeypatch.setattr(I, "read_source", lambda *a: (_ for _ in ()).throw(VaultError("PATH_INACCESSIBLE", "locked")))
    report = world.run()
    assert [f.code for f in report.failures] == ["PATH_INACCESSIBLE"] and report.removed == 0
    assert world.texts() == {"a.txt": ["alpha"]} and report.aborted is None


def test_source_changing_during_the_read_is_transient(world: World, monkeypatch):
    path = put(world.docs / "a.txt", "alpha")
    put(world.docs / "b.txt", "beta")
    world.run()
    age(path)
    real = S._os_open

    def touch_then_open(p, *args, **kwargs):
        if os.path.basename(p) == "a.txt":
            path.write_bytes(b"swapped!")
        return real(p, *args, **kwargs)

    monkeypatch.setattr(S, "_os_open", touch_then_open)
    report = world.run()
    assert [(f.rel, f.code) for f in report.failures] == [("a.txt", "SOURCE_CHANGED")] and report.unchanged == 1
    assert world.texts()["a.txt"] == ["alpha"]
    monkeypatch.undo()
    world.run()
    assert world.texts()["a.txt"] == ["swapped!"]


def test_a_rejected_file_does_not_stop_the_others(world: World):
    for i in range(6):
        put(world.docs / f"{i}.txt", f"poison {i}" if i < 5 else "good")
    world.fail = lambda texts: httpx2.Response(400) if "poison" in texts[0] else None
    report = world.run()
    assert report.aborted is None and report.indexed == 1 and len(report.failures) == 5
    assert world.texts() == {"5.txt": ["good"]}


def test_one_server_error_is_per_file_but_repeated_ones_stop_the_run(world: World):
    for i in range(6):
        put(world.docs / f"{i}.txt", f"content {i}")
    world.fail = lambda texts: httpx2.Response(500) if texts == ["content 1"] else None
    assert world.run().indexed == 5
    for i in range(6):
        put(world.docs / f"{i}.txt", f"changed content {i}")
    world.fail = lambda texts: httpx2.Response(500)
    report = world.run()
    assert report.aborted == "EMBED_SERVER_ERROR" and len(world.requests) == I.MAX_CONSECUTIVE_SERVER_ERRORS
    assert report.not_processed == 6 - I.MAX_CONSECUTIVE_SERVER_ERRORS


def test_server_errors_with_successes_in_between_do_not_stop_the_run(world: World):
    for i in range(8):
        put(world.docs / f"{i}.txt", f"content {i}")
    world.fail = lambda texts: httpx2.Response(500) if int(texts[0][-1]) % 2 == 0 else None
    report = world.run()
    assert report.aborted is None and (report.indexed, len(report.failures)) == (4, 4)


@pytest.mark.parametrize(
    "reply, expected",
    [(httpx2.Response(404), "EMBED_MODEL_MISSING"), (httpx2.Response(200, json={"embeddings": [[1.0]]}), "EMBED_BAD_RESPONSE")],
)
def test_failures_that_would_hit_every_file_stop_at_once(world: World, reply, expected: str):
    put(world.docs / "a.txt", "alpha"), put(world.docs / "b.txt", "beta")
    world.fail = lambda texts: reply
    report = world.run()
    assert report.aborted == expected and len(world.requests) == 1 and world.rows("SELECT * FROM sources") == []


def test_parser_running_out_of_memory_is_a_per_file_failure(world: World, monkeypatch):
    put(world.docs / "a.txt", "alpha"), put(world.docs / "b.txt", "beta")
    original = I.extract_bytes

    def exhausted(data, *args):
        if data == b"alpha":
            raise MemoryError
        return original(data, *args)

    monkeypatch.setattr(I, "extract_bytes", exhausted)
    report = world.run()
    assert [(f.rel, f.code) for f in report.failures] == [("a.txt", "OUT_OF_MEMORY")] and report.indexed == 1


@pytest.mark.skipif(os.name == "nt", reason="Windows paths are always valid Unicode here")
def test_a_path_that_is_not_valid_unicode_is_a_failure_not_a_crash(world: World):
    (world.docs / os.fsdecode(b"bad\xff.txt")).write_text("x")
    put(world.docs / "ok.txt", "fine")
    report = world.run()
    assert [f.code for f in report.failures] == ["PATH_NOT_STORABLE"] and report.indexed == 1


CRASH = """
import os, sys
sys.path.insert(0, {tests!r})
from pathlib import Path
from test_rag_indexer import World
import vaultkeeper.rag.store as ST
world = World.__new__(World)
world.tmp = Path({tmp!r}); world.docs = world.tmp / "docs"; world.requests = []; world.shown = 0
from test_rag_embed import LOCAL_MODEL
world.model_info = LOCAL_MODEL
world.settings = {settings!r}
world.fail = lambda texts: None
if {where!r} == "embedding":
    world.fail = lambda texts: os._exit(9) if len(world.requests) == 2 else None
else:
    real = ST.IndexStore._insert
    count = [0]
    def dying(self, *args):
        real(self, *args)
        count[0] += 1
        if count[0] == 2:
            os._exit(9)
    ST.IndexStore._insert = dying
world.run()
"""


@pytest.mark.parametrize("where", ["embedding", "transaction"])
def test_retry_after_a_killed_process_leaves_no_partial_or_duplicate_rows(world: World, where: str):
    put(world.docs / "a.txt", "old alpha"), put(world.docs / "z.txt", "zeta")
    world.run()
    before = world.texts()
    put(world.docs / "a.txt", LONG)
    script = CRASH.format(tests=str(Path(__file__).parent), tmp=str(world.tmp), settings=world.settings, where=where)
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 9, done.stderr
    assert world.texts() == before  # the killed run left the old rows intact, and its lock is free
    report = world.run()
    assert (report.indexed, report.unchanged) == (1, 1)
    assert len(world.texts()["a.txt"]) == report.chunks_embedded
    world.check()
    assert world.run().unchanged == 2


# --- overlapping runs ------------------------------------------------------------------------------------------


def test_overlapping_run_in_another_thread_is_rejected_and_changes_nothing(world: World):
    put(world.docs / "a.txt", "alpha")
    inside, go_on = threading.Event(), threading.Event()

    def wait(texts):
        inside.set()
        assert go_on.wait(20)

    world.fail = wait
    result: list[IndexReport] = []
    thread = threading.Thread(target=lambda: result.append(world.run()))
    thread.start()
    try:
        assert inside.wait(20)
        other = World.__new__(World)
        other.__dict__.update(world.__dict__, requests=[], fail=lambda texts: None)
        (world.docs / "b.txt").write_text("beta")
        with pytest.raises(VaultError) as info:
            other.run()
        assert info.value.code == "INDEX_BUSY" and other.requests == []
    finally:
        go_on.set()
        thread.join(20)
    assert result[0].indexed == 1 and world.texts() == {"a.txt": ["alpha"]}
    world.check()
    world.fail = lambda texts: None
    assert world.run().indexed == 1


def test_overlapping_run_in_another_process_is_rejected(world: World):
    put(world.docs / "a.txt", "alpha")
    path = index_path(world.config())
    path.parent.mkdir(parents=True)
    script = (
        "import sys; from pathlib import Path; from vaultkeeper.common.runlock import RunLock\n"
        "with RunLock(Path(sys.argv[1])).held(timeout=5):\n"
        "    print('held', flush=True); sys.stdin.read()\n"
    )
    holder = subprocess.Popen([sys.executable, "-c", script, str(lock_path_for(path))], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(VaultError) as info:
            world.run()
        assert info.value.code == "INDEX_BUSY" and not path.exists()
    finally:
        holder.communicate("")
    assert world.run().indexed == 1


def test_the_lock_is_the_same_whatever_spelling_reaches_the_index(world: World):
    """A junction to the data folder must not let a second run through."""
    put(world.docs / "a.txt", "alpha")
    (world.tmp / "data").mkdir()
    make_dir_link(world.tmp / "alias", world.tmp / "data")
    with RunLock(lock_path_for(index_path(world.config()))).held(timeout=None):
        with pytest.raises(VaultError) as info:
            world.run(index_db_path=world.tmp / "alias" / "vaultkeeper_index.db")
    assert info.value.code == "INDEX_BUSY"


def test_index_lock_and_batch_lock_are_independent(world: World):
    put(world.docs / "a.txt", "alpha")
    (world.tmp / "data").mkdir()
    with RunLock(lock_path_for(world.config().db_path)).held(timeout=None):
        assert world.run().indexed == 1


def test_the_lock_is_released_after_a_failed_run(world: World):
    put(world.docs / "a.txt", "alpha")
    world.fail = unavailable
    world.run()
    assert RunLock(lock_path_for(index_path(world.config()))).is_free()


# --- isolation ---------------------------------------------------------------------------------------------------


def test_transaction_log_and_sources_are_unchanged(world: World):
    put(world.docs / "a.txt", LONG), put(world.docs / "b.pdf", pdf("page")), put(world.docs / "c.docx", docx("para"))
    put(world.tmp / "fileops" / "mine.txt", "mine")
    config = world.config()
    with TransactionLog.from_config(config) as log:
        log.create_batch([NewOperation("mkdir", "d")], expires_at=log.now(), summary="s")
    conn = sqlite3.connect(config.db_path)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    log_bytes = config.db_path.read_bytes()
    docs, fileops = tree(world.docs), tree(world.tmp / "fileops")
    world.run()
    put(world.docs / "a.txt", LONG)  # same bytes, new metadata
    docs_after_touch = tree(world.docs)
    world.run()
    assert config.db_path.read_bytes() == log_bytes
    assert {k: v[0] for k, v in docs.items()} == {k: v[0] for k, v in tree(world.docs).items()}
    assert tree(world.docs) == docs_after_touch and tree(world.tmp / "fileops") == fileops
    names = {p.name for p in (world.tmp / "data").iterdir()}
    assert {n for n in names if n.startswith("vk.db")} == {"vk.db"}


def test_indexing_creates_no_transaction_log(world: World):
    put(world.docs / "a.txt", "alpha")
    world.run()
    assert not world.config().db_path.exists()


def test_disabled_indexing_creates_nothing(world: World):
    with pytest.raises(VaultError) as info:
        world.run(index_folders=())
    assert info.value.code == "INDEX_DISABLED" and not (world.tmp / "data").exists()


def make_log(config: Config) -> bytes:
    with TransactionLog.from_config(config) as log:
        log.create_batch([NewOperation("mkdir", "d")], expires_at=log.now(), summary="keep me")
    return config.db_path.read_bytes()


def assert_refused_and_log_intact(world: World, config: Config, log_bytes: bytes, listing: set[str]) -> None:
    for _ in range(2):
        world.requests.clear()
        with world.embedder() as embedder, pytest.raises(VaultError) as info:
            run_index(config, embedder)
        assert info.value.code == "INDEX_INVALID_PATH"
    assert world.requests == [] and world.shown == 0
    assert {p.name for p in (world.tmp / "data").iterdir()} == listing  # no lock file, no database
    assert config.db_path.read_bytes() == log_bytes
    with TransactionLog.from_config(config, create=False) as log:
        assert [b.summary for b in log.list_history()] == ["keep me"]


def hard_link(target: Path, link: Path) -> None:
    os.link(target, link)


def symbolic_link(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("symlinks are not permitted on this machine")


SUFFIXES = ["", "-wal", "-shm", "-journal", ".run.lock"]


@pytest.mark.parametrize("make_alias", [hard_link, symbolic_link])
@pytest.mark.parametrize("suffix", SUFFIXES)
def test_an_index_file_aliasing_the_log_is_refused_before_any_write(world: World, suffix: str, make_alias):
    """SQLite would overwrite the log through it (the -shm case really destroyed one)."""
    put(world.docs / "a.txt", "alpha")
    config = world.config()
    log_bytes = make_log(config)
    alias = Path(f"{index_path(config)}{suffix}")
    make_alias(config.db_path, alias)
    assert_refused_and_log_intact(world, config, log_bytes, {"vk.db", alias.name})


@pytest.mark.parametrize("make_alias", [hard_link, symbolic_link])
@pytest.mark.parametrize("log_suffix", SUFFIXES[1:])
@pytest.mark.parametrize("suffix", SUFFIXES)
def test_an_index_file_aliasing_a_log_sidecar_is_refused(world: World, suffix: str, log_suffix: str, make_alias):
    put(world.docs / "a.txt", "alpha")
    config = world.config()
    log_bytes = make_log(config)
    sidecar = put(Path(f"{config.db_path}{log_suffix}"), b"")
    alias = Path(f"{index_path(config)}{suffix}")
    make_alias(sidecar, alias)
    with world.embedder() as embedder, pytest.raises(VaultError) as info:
        run_index(config, embedder)
    assert info.value.code == "INDEX_INVALID_PATH" and world.shown == 0
    assert sidecar.read_bytes() == b"" and config.db_path.read_bytes() == log_bytes
    assert {p.name for p in (world.tmp / "data").iterdir()} == {"vk.db", sidecar.name, alias.name}


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_a_dangling_link_to_where_the_log_would_be_is_refused(world: World, suffix: str):
    put(world.docs / "a.txt", "alpha")
    config = world.config()
    (world.tmp / "data").mkdir()
    alias = Path(f"{index_path(config)}{suffix}")
    symbolic_link(config.db_path, alias)
    with world.embedder() as embedder, pytest.raises(VaultError) as info:
        run_index(config, embedder)
    assert info.value.code == "INDEX_INVALID_PATH" and not config.db_path.exists()


@pytest.mark.parametrize("make_alias", [hard_link, symbolic_link])
@pytest.mark.parametrize("suffix", SUFFIXES)
def test_an_index_file_aliasing_any_other_file_is_refused(world: World, suffix: str, make_alias):
    """The same overwrite would hit a document just as well."""
    document = put(world.tmp / "fileops" / "mine.txt", "precious")
    put(world.docs / "a.txt", "alpha")
    (world.tmp / "data").mkdir()
    make_alias(document, Path(f"{index_path(world.config())}{suffix}"))
    with world.embedder() as embedder, pytest.raises(VaultError) as info:
        run_index(world.config(), embedder)
    assert info.value.code in ("INDEX_INVALID_PATH", "INDEX_INSIDE_ROOT")
    assert document.read_text() == "precious" and world.shown == 0


@pytest.mark.parametrize("target_kind", ["empty file", "missing", "other index", "itself"])
@pytest.mark.parametrize("explicit", [True, False], ids=["explicit", "inferred"])
def test_a_symlink_at_the_index_filename_is_refused_before_lock_or_open(world: World, explicit: bool, target_kind: str):
    """Through load_config, which must keep the last component unresolved. An empty target is the
    dangerous one: SQLite would happily create a database in it."""
    put(world.docs / "a.txt", "alpha")
    data, elsewhere = world.tmp / "data", world.tmp / "elsewhere"
    data.mkdir(), elsewhere.mkdir()
    name = "my_index.db" if explicit else "vaultkeeper_index.db"
    link, target = data / name, elsewhere / "target.db"
    if target_kind == "empty file":
        put(target, b"")
    elif target_kind == "other index":
        with IndexStore.open(target, world.embedder().spec):
            pass
        for suffix in ("-wal", "-shm"):
            Path(f"{target}{suffix}").unlink(missing_ok=True)
    symbolic_link(link if target_kind == "itself" else target, link)
    before = tree(elsewhere)

    text = "allowed_roots: [fileops]\ndb_path: data/vk.db\nindex_folders: [docs]\nrag: {embedding_dimensions: 8}\n"
    if explicit:
        text += f"index_db_path: data/{name}\n"
    yaml = put(world.tmp / "vk.yaml", text)

    def load_and_run():
        with world.embedder() as embedder:
            run_index(load_config(yaml), embedder)

    if explicit and target_kind == "itself":
        with pytest.raises(ConfigError):  # nothing it could mean
            load_and_run()
    else:
        with pytest.raises(VaultError) as info:
            load_and_run()
        assert info.value.code == "INDEX_INVALID_PATH"
    assert tree(elsewhere) == before  # byte-identical, and no lock, -wal or -shm next to the target
    assert [p.name for p in data.iterdir()] == [name] and link.is_symlink()
    assert world.requests == [] and world.shown == 0


def test_parent_directory_aliases_still_work_and_share_one_index_and_lock(world: World):
    put(world.docs / "a.txt", "alpha")
    (world.tmp / "data").mkdir()
    make_dir_link(world.tmp / "alias", world.tmp / "data")
    base = "allowed_roots: [fileops]\ndb_path: data/vk.db\nindex_folders: [docs]\n"
    direct = load_config(put(world.tmp / "a.yaml", base + "index_db_path: data/i.db\n"))
    aliased = load_config(put(world.tmp / "b.yaml", base + "index_db_path: alias/i.db\n"))
    late = replace(direct, index_db_path=world.tmp / "alias" / "i.db")  # an alias load_config never saw
    assert index_path(direct) == index_path(aliased) == index_path(late)
    for config, (indexed, unchanged) in ((direct, (1, 0)), (aliased, (0, 1)), (late, (0, 1))):
        with world.embedder() as embedder:
            report = run_index(replace(config, rag=RagSettings(**world.settings)), embedder)
        assert (report.indexed, report.unchanged) == (indexed, unchanged)


@pytest.mark.skipif(os.name != "nt", reason="case-insensitive file names")
def test_another_spelling_of_an_existing_index_is_the_same_index(world: World):
    put(world.docs / "a.txt", "alpha")
    world.run()
    path = index_path(world.config())
    other = world.config(index_db_path=path.with_name(path.name.upper()))
    assert str(index_path(other)) == str(path)


def test_an_index_path_without_a_filename_is_refused(world: World):
    put(world.docs / "a.txt", "alpha")
    with pytest.raises(VaultError) as info:
        world.run(index_db_path=world.tmp / "data" / "x" / "..")
    assert info.value.code == "INDEX_INVALID_PATH" and not (world.tmp / "data").exists()


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_a_folder_in_the_place_of_an_index_file_is_refused(world: World, suffix: str):
    put(world.docs / "a.txt", "alpha")
    Path(f"{index_path(world.config())}{suffix}").mkdir(parents=True)
    with pytest.raises(VaultError) as info:
        world.run()
    assert info.value.code == "INDEX_INVALID_PATH"


def test_the_log_reached_through_a_link_is_protected_too(world: World):
    put(world.docs / "a.txt", "alpha")
    config = world.config()
    log_bytes = make_log(config)
    make_dir_link(world.tmp / "alias", world.tmp / "data")
    linked = replace(config, db_path=world.tmp / "alias" / "vk.db", index_db_path=world.tmp / "data" / "i.db")
    hard_link(config.db_path, world.tmp / "data" / "i.db-shm")
    assert_refused_and_log_intact(world, linked, log_bytes, {"vk.db", "i.db-shm"})


def test_an_alias_that_appears_before_the_lock_is_taken_is_caught_under_it(world: World, monkeypatch):
    put(world.docs / "a.txt", "alpha")
    config = world.config()
    log_bytes = make_log(config)
    original = RunLock.held

    def alias_then_hold(self, timeout):
        alias = Path(f"{index_path(config)}-shm")
        if not alias.exists():
            hard_link(config.db_path, alias)
        return original(self, timeout)

    monkeypatch.setattr(RunLock, "held", alias_then_hold)
    with pytest.raises(VaultError) as info:
        world.run()
    assert info.value.code == "INDEX_INVALID_PATH" and not (world.tmp / "data" / "vaultkeeper_index.db").exists()
    assert config.db_path.read_bytes() == log_bytes


def test_leftover_ordinary_sidecars_do_not_block_indexing(world: World):
    put(world.docs / "a.txt", "alpha")
    world.run()
    spec = world.embedder().spec
    with IndexStore.open(index_path(world.config()), spec):  # a reader keeps -wal and -shm on disk
        put(world.docs / "a.txt", "alpha two")
        assert world.run().indexed == 1


def test_a_remote_model_stops_the_run_before_any_document_is_sent(world: World):
    put(world.docs / "a.txt", "private alpha"), put(world.docs / "b.txt", "private beta")
    world.model_info = {**LOCAL_MODEL, "remote_model": "x:1b", "remote_host": "https://ollama.com"}
    report = world.run()
    assert report.aborted == "EMBED_REMOTE_MODEL" and world.requests == [] and world.shown == 1
    assert report.not_processed == 1 and world.rows("SELECT * FROM sources") == []


def test_the_model_is_checked_again_by_each_run_on_a_reused_client(world: World):
    """A local alias that becomes remote between two runs."""
    path = put(world.docs / "a.txt", "alpha")
    with world.embedder() as embedder:
        assert run_index(world.config(), embedder).indexed == 1
        assert world.shown == 1
        before = world.snapshot()
        path.write_text("private new alpha")
        world.model_info = {**LOCAL_MODEL, "remote_model": "x:1b", "remote_host": "https://ollama.com"}
        world.requests.clear()
        report = run_index(world.config(), embedder)
        assert report.aborted == "EMBED_REMOTE_MODEL" and [f.rel for f in report.failures] == ["a.txt"]
        assert world.shown == 2 and world.requests == [] and world.snapshot() == before
        # ... and it recovers on the same client once the model is local again.
        world.model_info = LOCAL_MODEL
        assert run_index(world.config(), embedder).indexed == 1
        assert world.shown == 3 and world.texts() == {"a.txt": ["private new alpha"]}


def test_runs_that_embed_nothing_make_no_request_on_a_reused_client(world: World):
    path = put(world.docs / "a.txt", "alpha")
    with world.embedder() as embedder:
        run_index(world.config(), embedder)
        world.requests.clear()
        assert run_index(world.config(), embedder).unchanged == 1
        age(path)
        assert run_index(world.config(), embedder).refreshed == 1
        path.write_bytes(b"")
        assert run_index(world.config(), embedder).without_text == 1
    assert world.shown == 1 and world.requests == []


def test_the_model_is_checked_once_per_run_however_many_files(world: World):
    with world.embedder() as embedder:
        for round_ in range(2):
            for i in range(4):
                put(world.docs / f"{i}.txt", f"{round_} {LONG}")
            assert run_index(world.config(), embedder).indexed == 4
            assert world.shown == round_ + 1


def test_a_rejected_overlapping_run_does_not_disturb_the_client(world: World):
    put(world.docs / "a.txt", "alpha")
    (world.tmp / "data").mkdir()
    with world.embedder() as embedder:
        embedder.embed(["x"])
        with RunLock(lock_path_for(index_path(world.config()))).held(timeout=None), pytest.raises(VaultError):
            run_index(world.config(), embedder)
        embedder.embed(["x"])
        assert world.shown == 1


def test_index_inside_an_allowed_root_is_refused_before_anything_is_created(world: World):
    put(world.docs / "a.txt", "alpha")
    with pytest.raises(VaultError) as info:
        world.run(index_db_path=world.tmp / "fileops" / "sub" / "i.db")
    assert info.value.code == "INDEX_INSIDE_ROOT" and os.listdir(world.tmp / "fileops") == []


def test_incompatible_index_is_refused_before_any_embedding(world: World):
    put(world.docs / "a.txt", "alpha")
    world.run()
    put(world.docs / "a.txt", "alpha two")
    before = world.snapshot()
    world.requests.clear()
    with world.embedder({"OLLAMA_EMBEDDING_MODEL": "another"}) as embedder, pytest.raises(VaultError) as info:
        run_index(world.config(), embedder)
    assert info.value.code == "INDEX_INCOMPATIBLE" and world.requests == [] and world.snapshot() == before


def test_deleting_the_index_and_indexing_again_rebuilds_it(world: World):
    put(world.docs / "a.txt", LONG), put(world.docs / "b.txt", "beta")
    world.run()
    before = world.texts()
    path = index_path(world.config())
    for suffix in ("", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)
    assert world.run().indexed == 2 and world.texts() == before
    world.check()


def test_only_bounded_batches_of_one_file_at_a_time_are_sent(world: World):
    put(world.docs / "a.txt", LONG), put(world.docs / "b.txt", LONG.replace("line", "row"))
    world.run()
    assert all(len(texts) <= 2 for texts in world.requests)
    assert all(len({"row" in t for t in texts}) == 1 for texts in world.requests)  # never mixes files


def test_extract_and_extract_bytes_agree(world: World):
    put(world.docs / "a.docx", docx("one", "two"))
    scope = S.IndexScope(world.config())
    (source,) = S.discover(scope).files
    assert X.extract(scope, source) == X.extract_bytes(S.read_source(scope, source), ".docx", scope.settings)
