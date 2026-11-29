"""Tests for vaultkeeper.rag.store: the rebuildable SQLite index. Disposable databases only."""

from __future__ import annotations

import os
import sqlite3
import struct
from dataclasses import replace
from pathlib import Path

import pytest

from vaultkeeper.common.config import Config
from vaultkeeper.common.errors import VaultError
from vaultkeeper.fileops.txlog import NewOperation, TransactionLog
from vaultkeeper.rag import store as ST
from vaultkeeper.rag.chunk import Chunk, Citation
from vaultkeeper.rag.embed import EmbeddingSpec
from vaultkeeper.rag.sources import SourceFile
from vaultkeeper.rag.store import IndexStore

SPEC = EmbeddingSpec("fake-model", 4, "doc: ")


def src(tmp: Path, name: str = "a.txt", **kw) -> SourceFile:
    # st_dev on Windows does not fit in SQLite's signed 64 bits.
    base = SourceFile(tmp / "docs" / name, tmp / "docs", name, 10, 111, 222, (17298020491862850730, 1 << 100))
    return replace(base, **kw)


def vec(*values: float) -> bytes:
    return struct.pack("<4f", *values)


def item(text: str, ordinal: int = 0, *, v: bytes | None = None) -> tuple[Chunk, bytes]:
    return Chunk(text, Citation("/p", "line", ordinal + 1, ordinal + 2), ordinal, ordinal * 5, ordinal * 5 + 5), v or vec(1, ordinal, 0, 0)


def put(store: IndexStore, source: SourceFile, *items, status: str = "ok", pipeline: str = "p", content_hash: str | None = "h") -> None:
    store.replace(source, pipeline=pipeline, content_hash=content_hash, status=status, detail="", lossy=False, items=items)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "data" / "index.db"


def raw(path: Path, sql: str):
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def code(fn, *args, **kwargs) -> str:
    with pytest.raises(VaultError) as info:
        fn(*args, **kwargs)
    return info.value.code


# --- rows -----------------------------------------------------------------------------------------


def test_sources_chunks_fts_and_vectors_are_stored_together(tmp_path: Path, db: Path):
    with IndexStore.open(db, SPEC) as store:
        put(store, src(tmp_path, "naïve 日本.txt"), item("red apples"), item("blue naïve sky", 1, v=vec(0, 1, 0, 0)))
        row = store.source(src(tmp_path, "naïve 日本.txt").path)
        assert (row.status, row.content_hash, row.pipeline, row.chunk_count) == ("ok", "h", "p", 2)
        assert row.matches(src(tmp_path, "naïve 日本.txt"))
        assert store.counts() == {"sources": 1, "chunks": 2, "fts": 2, "vectors": 2}
        ids = [r[0] for r in store._conn.execute("SELECT chunk_id FROM chunks ORDER BY ordinal")]
        assert store._conn.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'naive'").fetchall() == [(ids[1],)]
        knn = "SELECT rowid FROM chunks_vec WHERE embedding MATCH ? AND k = 1"
        assert store._conn.execute(knn, (vec(0, 0.9, 0, 0),)).fetchall() == [(ids[1],)]
        citation = "SELECT text, cite_kind, cite_start, cite_end, char_start, char_end FROM chunks WHERE ordinal = 1"
        assert store._conn.execute(citation).fetchone() == ("blue naïve sky", "line", 2, 3, 5, 10)


@pytest.mark.parametrize("change", [{"size": 11}, {"mtime_ns": 112}, {"ctime_ns": 223}, {"ident": (1, 2)}])
def test_any_metadata_difference_is_a_mismatch(tmp_path: Path, db: Path, change: dict):
    with IndexStore.open(db, SPEC) as store:
        put(store, src(tmp_path), item("x"))
        assert not store.source(src(tmp_path).path).matches(src(tmp_path, **change))


def test_replace_leaves_no_old_rows_and_never_reuses_chunk_ids(tmp_path: Path, db: Path):
    with IndexStore.open(db, SPEC) as store:
        put(store, src(tmp_path), item("old one"), item("old two", 1))
        before = {r[0] for r in store._conn.execute("SELECT chunk_id FROM chunks")}
        put(store, src(tmp_path, size=99), item("new"), content_hash="h2")
        after = {r[0] for r in store._conn.execute("SELECT chunk_id FROM chunks")}
        assert store.counts() == {"sources": 1, "chunks": 1, "fts": 1, "vectors": 1}
        assert not before & after and min(after) > max(before)
        assert store._conn.execute("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'old'").fetchone() == (0,)
        assert store.source(src(tmp_path).path).content_hash == "h2"


def test_a_source_without_chunks_is_recorded_with_its_outcome(tmp_path: Path, db: Path):
    with IndexStore.open(db, SPEC) as store:
        put(store, src(tmp_path), item("x"))
        put(store, src(tmp_path), status="malformed")
        assert store.source(src(tmp_path).path).status == "malformed"
        assert store.counts() == {"sources": 1, "chunks": 0, "fts": 0, "vectors": 0}


@pytest.mark.parametrize("table", ["chunks", "chunks_fts", "chunks_vec"])
def test_replace_is_atomic_across_all_tables(tmp_path: Path, db: Path, table: str):
    """The failure hits the second chunk, in each of the three tables in turn."""
    with IndexStore.open(db, SPEC) as store:
        put(store, src(tmp_path), item("old"))
        real = store._conn
        inserts = 0

        class Failing:
            def execute(self, sql, *args):
                nonlocal inserts
                if sql.startswith(f"INSERT INTO {table}("):
                    inserts += 1
                    if inserts == 2:
                        raise sqlite3.OperationalError("disk I/O error")
                return real.execute(sql, *args)

            def __getattr__(self, name):
                return getattr(real, name)

        store._conn = Failing()
        assert code(put, store, src(tmp_path, size=99), item("new a"), item("new b", 1), content_hash="h2") == "INDEX_ERROR"
        store._conn = real
        assert inserts == 2 and not real.in_transaction
        assert store.counts() == {"sources": 1, "chunks": 1, "fts": 1, "vectors": 1}
        assert real.execute("SELECT text FROM chunks").fetchall() == [("old",)]
        assert real.execute("SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'new'").fetchone() == (0,)
        assert store.source(src(tmp_path).path).content_hash == "h"
        put(store, src(tmp_path, size=99), item("new"), content_hash="h2")  # the connection is still usable


def test_a_wrong_vector_size_stores_nothing(tmp_path: Path, db: Path):
    with IndexStore.open(db, SPEC) as store:
        assert code(put, store, src(tmp_path), item("a", v=b"\0" * 12)) == "INDEX_ERROR"
        assert store.counts() == {"sources": 0, "chunks": 0, "fts": 0, "vectors": 0}


def test_refresh_updates_metadata_only(tmp_path: Path, db: Path):
    with IndexStore.open(db, SPEC) as store:
        put(store, src(tmp_path), item("x"))
        ids = store._conn.execute("SELECT chunk_id FROM chunks").fetchall()
        store.refresh(src(tmp_path, mtime_ns=999))
        assert store.source(src(tmp_path).path).matches(src(tmp_path, mtime_ns=999))
        assert store._conn.execute("SELECT chunk_id FROM chunks").fetchall() == ids


def test_remove_missing(tmp_path: Path, db: Path):
    with IndexStore.open(db, SPEC) as store:
        for name in ("a.txt", "b.txt", "c.txt"):
            put(store, src(tmp_path, name), item(name))
        assert store.remove_missing({src(tmp_path, "b.txt").path.as_posix()}) == 2
        assert store.counts() == {"sources": 1, "chunks": 1, "fts": 1, "vectors": 1}
        assert store._conn.execute("SELECT text FROM chunks").fetchall() == [("b.txt",)]


def test_values_are_bound_not_interpolated(tmp_path: Path, db: Path):
    with IndexStore.open(db, SPEC) as store:
        put(store, src(tmp_path, "'); DROP TABLE chunks; --.txt"), item("'); DROP TABLE sources; --"))
        assert store.counts()["chunks"] == 1


def test_survives_reopening(tmp_path: Path, db: Path):
    with IndexStore.open(db, SPEC) as store:
        put(store, src(tmp_path), item("x"))
    with IndexStore.open(db, SPEC) as store:
        assert store.counts() == {"sources": 1, "chunks": 1, "fts": 1, "vectors": 1}
        assert store._conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)


# --- compatibility ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec, mentions",
    [
        (EmbeddingSpec("other-model", 4, "doc: "), "embedding model"),
        (EmbeddingSpec("fake-model", 8, "doc: "), "dimensions"),
        (EmbeddingSpec("fake-model", 4, "passage: "), "prefix"),
    ],
)
def test_incompatible_embeddings_are_refused_with_rebuild_guidance(tmp_path: Path, db: Path, spec, mentions: str):
    with IndexStore.open(db, SPEC) as store:
        put(store, src(tmp_path), item("x"))
    before = db.read_bytes()
    with pytest.raises(VaultError) as info:
        IndexStore.open(db, spec)
    assert info.value.code == "INDEX_INCOMPATIBLE"
    for expected in (mentions, "delete", str(db), "index again"):
        assert expected in str(info.value)
    assert db.read_bytes() == before
    with IndexStore.open(db, SPEC) as store:  # nothing was damaged
        assert store.counts()["chunks"] == 1


@pytest.mark.parametrize(
    "sql",
    [
        "PRAGMA user_version = 99",
        "CREATE TABLE extra (x)",
        "DROP TABLE chunks_fts_docsize",
        "DELETE FROM meta WHERE key = 'embedding_model'",
        "UPDATE meta SET value = 'four' WHERE key = 'embedding_dimensions'",
        "DROP TABLE meta",
    ],
)
def test_incompatible_schema_is_refused_with_rebuild_guidance(db: Path, sql: str):
    IndexStore.open(db, SPEC).close()
    conn = sqlite3.connect(db)
    if sql.startswith("DROP TABLE chunks_fts"):
        conn.execute("PRAGMA writable_schema = ON")
        sql = "DELETE FROM sqlite_master WHERE name = 'chunks_fts_docsize'"
    conn.execute(sql)
    conn.commit()
    conn.close()
    with pytest.raises(VaultError) as info:
        IndexStore.open(db, SPEC)
    assert info.value.code == "INDEX_INCOMPATIBLE" and "delete" in str(info.value)


@pytest.mark.parametrize("sql", ["CREATE TABLE mine (x)", "CREATE VIEW v AS SELECT 1", "PRAGMA user_version = 1", "PRAGMA application_id = 5"])
def test_a_foreign_database_is_refused_untouched_and_never_suggested_for_deletion(tmp_path: Path, sql: str):
    path = tmp_path / "other.db"
    conn = sqlite3.connect(path)
    conn.execute(sql)
    conn.commit()
    conn.close()
    before = path.read_bytes()
    with pytest.raises(VaultError) as info:
        IndexStore.open(path, SPEC)
    assert info.value.code == "INDEX_FOREIGN_DB" and "delete" not in str(info.value)
    assert path.read_bytes() == before and os.listdir(tmp_path) == ["other.db"]


def test_the_transaction_log_is_refused_as_an_index(tmp_path: Path):
    path = tmp_path / "vk.db"
    TransactionLog.open(path).close()
    before = path.read_bytes()
    assert code(IndexStore.open, path, SPEC) == "INDEX_FOREIGN_DB"
    assert path.read_bytes() == before


def test_a_file_that_is_not_a_database(tmp_path: Path):
    path = tmp_path / "x.db"
    path.write_bytes(b"hello, not sqlite at all" * 100)
    assert code(IndexStore.open, path, SPEC) == "INDEX_ERROR"
    assert path.read_bytes() == b"hello, not sqlite at all" * 100


def test_missing_extension_support_is_reported(tmp_path: Path, db: Path, monkeypatch):
    def fail(conn):
        raise sqlite3.OperationalError("no vec0 here")

    monkeypatch.setattr(ST.sqlite_vec, "load", fail)
    assert code(IndexStore.open, db, SPEC) == "INDEX_UNSUPPORTED"


def test_missing_fts5_is_reported(db: Path, monkeypatch):
    monkeypatch.setattr(ST, "_has_fts5", lambda: False)
    assert code(IndexStore.open, db, SPEC) == "INDEX_UNSUPPORTED"


def test_extension_loading_is_switched_off_again(db: Path):
    with IndexStore.open(db, SPEC) as store:
        with pytest.raises(sqlite3.OperationalError, match="not authorized"):
            store._conn.execute("SELECT load_extension('x')")


# --- where the index may live ---------------------------------------------------------------------------


def config(tmp: Path, **kw) -> Config:
    (tmp / "root").mkdir(exist_ok=True)
    return Config(config_path=tmp / "c.yaml", allowed_roots=(tmp / "root",), db_path=tmp / "data" / "vk.db", **kw)


def test_default_location_is_next_to_the_log(tmp_path: Path):
    assert ST.index_path(config(tmp_path)) == Path(os.path.realpath(tmp_path / "data" / "vaultkeeper_index.db"))


@pytest.mark.parametrize("name", ["vaultkeeper_index.db", "vaultkeeper_index.db-shm"])
def test_default_location_avoids_the_log(tmp_path: Path, name: str):
    """Also for a Config built directly, without load_config."""
    c = replace(config(tmp_path), db_path=tmp_path / "data" / name)
    path = ST.index_path(c)
    assert path.parent == Path(os.path.realpath(tmp_path / "data")) and path.name not in (name, "vaultkeeper_index.db")


def test_index_inside_an_allowed_root_is_refused(tmp_path: Path):
    assert code(ST.index_path, config(tmp_path, index_db_path=tmp_path / "root" / "x" / "i.db")) == "INDEX_INSIDE_ROOT"


def test_index_reaching_an_allowed_root_through_a_link_is_refused(tmp_path: Path):
    from test_rag_sources import make_dir_link

    c = config(tmp_path, index_db_path=tmp_path / "data" / "i.db")
    make_dir_link(tmp_path / "data", tmp_path / "root")
    assert code(ST.index_path, c) == "INDEX_INSIDE_ROOT"


@pytest.mark.parametrize("name", ["vk.db", "vk.db-wal", "vk.db-shm", "vk.db-journal", "vk.db.run.lock"])
def test_index_may_not_share_the_logs_files(tmp_path: Path, name: str):
    assert code(ST.index_path, config(tmp_path, index_db_path=tmp_path / "data" / name)) == "INDEX_INVALID_PATH"


def test_index_that_is_a_hard_link_to_the_log_is_refused(tmp_path: Path):
    c = config(tmp_path, index_db_path=tmp_path / "data" / "i.db")
    TransactionLog.open(c.db_path).close()
    os.link(c.db_path, c.index_db_path)
    assert code(ST.index_path, c) == "INDEX_INVALID_PATH"


def test_log_and_index_coexist(tmp_path: Path):
    c = config(tmp_path)
    with TransactionLog.from_config(c) as log, IndexStore.open(ST.index_path(c), SPEC) as store:
        put(store, src(tmp_path), item("x"))
        log.create_batch([NewOperation("mkdir", "d")], expires_at=log.now(), summary="s")
        assert raw(c.db_path, "SELECT count(*) FROM batches") == [(1,)]
    names = {r[0] for r in raw(c.db_path, "SELECT name FROM sqlite_master")}
    assert "chunks" not in names
