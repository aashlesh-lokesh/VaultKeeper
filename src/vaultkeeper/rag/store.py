"""The RAG index: one SQLite file with source metadata, cited chunks, FTS5 rows and sqlite-vec rows.

It is a cache. Everything in it can be rebuilt from the source files, so an index that does not fit
(another schema, embedding model or vector size) is refused with instructions to delete it, never
migrated. It shares nothing with the File Ops transaction log, which is irreplaceable.

Every write is one BEGIN IMMEDIATE ... COMMIT, and a file's rows in all tables change together.
Callers that index hold the run lock (see indexer.py), so there is one writer at a time.
"""

from __future__ import annotations

import functools
import os
import sqlite3
import stat
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sqlite_vec

from vaultkeeper.common.config import Config, db_file_paths, default_index_path, is_within
from vaultkeeper.common.errors import VaultError
from vaultkeeper.common.paths import is_link_stat, is_ordinary_stat
from vaultkeeper.common.walk import identity
from vaultkeeper.rag.chunk import Chunk
from vaultkeeper.rag.embed import EmbeddingSpec
from vaultkeeper.rag.sources import SourceFile

INDEX_INSIDE_ROOT = "INDEX_INSIDE_ROOT"
INDEX_INVALID_PATH = "INDEX_INVALID_PATH"
INDEX_UNSUPPORTED = "INDEX_UNSUPPORTED"  # this Python/SQLite cannot run the index
INDEX_FOREIGN_DB = "INDEX_FOREIGN_DB"  # some other database: never to be deleted or touched
INDEX_INCOMPATIBLE = "INDEX_INCOMPATIBLE"  # ours, but it must be rebuilt
INDEX_NOT_FOUND = "INDEX_NOT_FOUND"  # nothing has been indexed yet
INDEX_ERROR = "INDEX_ERROR"

SCHEMA_VERSION = 1
APPLICATION_ID = 0x564B5247  # "VKRG": tells our index apart from any other SQLite file
BUSY_TIMEOUT_SECONDS = 5.0


def _schema(dimensions: int) -> list[str]:
    return [
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
        """CREATE TABLE sources (
            source_id    INTEGER PRIMARY KEY,
            path         TEXT NOT NULL UNIQUE,   -- canonical absolute path, forward slashes
            root         TEXT NOT NULL,
            rel          TEXT NOT NULL,
            size         INTEGER NOT NULL,
            mtime_ns     INTEGER NOT NULL,
            ctime_ns     INTEGER NOT NULL,
            ident        TEXT NOT NULL,          -- device:inode; text because they can exceed 64 bits
            pipeline     TEXT NOT NULL,          -- extraction and chunk settings that produced the rows
            content_hash TEXT,                   -- SHA-256 of the bytes parsed; NULL if never read (too large)
            status       TEXT NOT NULL,          -- extraction outcome
            detail       TEXT NOT NULL,
            lossy        INTEGER NOT NULL CHECK (lossy IN (0, 1)),
            chunk_count  INTEGER NOT NULL CHECK (chunk_count >= 0),
            indexed_at   TEXT NOT NULL)""",
        # AUTOINCREMENT: ids are never reused, so an old chunk id can't come to mean other text.
        """CREATE TABLE chunks (
            chunk_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id  INTEGER NOT NULL REFERENCES sources(source_id),
            ordinal    INTEGER NOT NULL,
            text       TEXT NOT NULL,
            cite_kind  TEXT NOT NULL,
            cite_start INTEGER NOT NULL,
            cite_end   INTEGER NOT NULL,
            char_start INTEGER NOT NULL,
            char_end   INTEGER NOT NULL,
            UNIQUE (source_id, ordinal))""",
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(text, tokenize = 'unicode61 remove_diacritics 2')",
        f"CREATE VIRTUAL TABLE chunks_vec USING vec0(embedding float[{dimensions}] distance_metric=cosine)",
    ]


_OBJECTS = "SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite\\_%' ESCAPE '\\'"


def _load_extension(conn: sqlite3.Connection) -> None:
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
    except (AttributeError, sqlite3.Error) as exc:  # AttributeError: a Python built without loadable extensions
        raise VaultError(INDEX_UNSUPPORTED, f"this Python's SQLite cannot load sqlite-vec ({type(exc).__name__}: {exc})") from exc
    if not _has_fts5():
        raise VaultError(INDEX_UNSUPPORTED, "this Python's SQLite was built without FTS5")


@functools.lru_cache(maxsize=1)
def _has_fts5() -> bool:
    """Asked of an in-memory database: any such query on the real one would first read its schema."""
    conn = sqlite3.connect(":memory:")
    try:
        return conn.execute("SELECT 1 FROM pragma_module_list WHERE name = 'fts5'").fetchone() is not None
    finally:
        conn.close()


@functools.lru_cache(maxsize=4)
def _expected_objects(dimensions: int) -> frozenset[tuple[str, str, str | None]]:
    """The exact schema a genuine index has (FTS5's and sqlite-vec's own tables included), obtained
    by building it in memory."""
    conn = sqlite3.connect(":memory:")
    try:
        _load_extension(conn)
        for statement in _schema(dimensions):
            conn.execute(statement)
        return frozenset(conn.execute(_OBJECTS).fetchall())
    finally:
        conn.close()


def index_path(config: Config) -> Path:
    """Where the index lives, with links resolved NOW, or VaultError. Nothing is opened or created here.

    SQLite writes to the database, its -wal, -shm and -journal files, and we lock a file next to them. If
    any of those names leads to another file, that file is overwritten: an index whose -shm was a hard
    link to the transaction log destroyed the log. So none of them may be a link or have a second name,
    none may be (or resolve to) a file of the log, and the index may not be inside an allowed root."""
    # Links in the FOLDERS are followed; a link at the file name itself is refused, so it is looked at
    # before anything could follow it.
    configured = config.index_db_path or default_index_path(config.db_path)
    if configured.name in ("", ".."):
        raise VaultError(INDEX_INVALID_PATH, f"index_db_path '{configured}' does not name a file")
    folder = Path(os.path.realpath(configured.parent))
    path = folder / configured.name
    st = _inspect(path, os.lstat)
    if st is not None:
        if is_link_stat(st):
            raise VaultError(INDEX_INVALID_PATH, f"index file '{path}' is a link; refusing to follow it")
        # Not a link, so this only fixes the spelling (case, 8.3 names): one file, one lock.
        path = Path(os.path.realpath(path))
        if _key(path.parent) != _key(folder):
            raise VaultError(INDEX_INVALID_PATH, f"index file '{path}' changed while it was being checked")
    for root in config.allowed_roots:
        if is_within(path, Path(os.path.realpath(root))):
            raise VaultError(INDEX_INSIDE_ROOT, f"index '{path}' is inside allowed root '{root}'; it must live outside every allowed root")

    # The log's files under its configured and its real name: SQLite may derive side files from either.
    log_files = {f for p in (config.db_path, Path(os.path.realpath(config.db_path))) for f in db_file_paths(p)}
    log_keys = {k for f in log_files for k in (_key(f), _key(Path(os.path.realpath(f))))}
    log_idents = {identity(st) for f in log_files if (st := _inspect(f, os.stat)) is not None and st.st_ino}
    for file in db_file_paths(path):
        st = _inspect(file, os.lstat)
        if _key(Path(os.path.realpath(file))) in log_keys or (st and identity(st) in log_idents):
            raise VaultError(INDEX_INVALID_PATH, f"index file '{file}' is a file of the transaction log; refusing to touch it")
        if st is None:
            continue
        if is_link_stat(st) or not is_ordinary_stat(st) or not stat.S_ISREG(st.st_mode):
            raise VaultError(INDEX_INVALID_PATH, f"index file '{file}' is a link, a folder or a special file; refusing to touch it")
        if st.st_nlink > 1:
            raise VaultError(INDEX_INVALID_PATH, f"index file '{file}' is also another file (a hard link); refusing to touch it")
    return path


def _key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(path))


def _inspect(path: Path, how: Callable[[Path], os.stat_result]) -> os.stat_result | None:
    """None only if there is nothing there; anything else that cannot be inspected is refused."""
    try:
        return how(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise VaultError(INDEX_INVALID_PATH, f"'{path}' cannot be inspected: {exc.strerror or exc}") from exc


@contextmanager
def _sqlite_errors(path: Path) -> Iterator[None]:
    try:
        yield
    except sqlite3.Error as exc:
        raise VaultError(INDEX_ERROR, f"the index '{path}' could not be used: {exc}") from exc


def _ident(source: SourceFile) -> str:
    return f"{source.ident[0]}:{source.ident[1]}"


def _metadata(source: SourceFile) -> tuple[int, int, int, str]:
    return (source.size, source.mtime_ns, source.ctime_ns, _ident(source))


SOURCE_COLUMNS = (
    "s.source_id, s.path, s.size, s.mtime_ns, s.ctime_ns, s.ident,"
    " s.pipeline, s.content_hash, s.status, s.chunk_count, s.root, s.rel"
)


@dataclass(frozen=True)
class SourceRow:
    source_id: int
    path: str
    metadata: tuple[int, int, int, str]  # size, mtime_ns, ctime_ns, ident
    pipeline: str
    content_hash: str | None
    status: str
    chunk_count: int
    root: str
    rel: str

    @classmethod
    def of(cls, row: Sequence[Any]) -> SourceRow:
        """From a row of SOURCE_COLUMNS."""
        return cls(row[0], row[1], tuple(row[2:6]), *row[6:])

    def matches(self, source: SourceFile) -> bool:
        return self.metadata == _metadata(source)

    def located_as(self, source: SourceFile) -> bool:
        """Same index folder and relative path. A scope change can alter these for an unchanged file."""
        return (self.root, self.rel) == (source.root.as_posix(), source.rel)


def _identity_of(spec: EmbeddingSpec) -> dict[str, str]:
    return {
        "embedding_model": spec.model,
        "embedding_dimensions": str(spec.dimensions),
        "document_prefix": spec.document_prefix,
    }


def _incompatible(path: Path, reason: str) -> VaultError:
    return VaultError(
        INDEX_INCOMPATIBLE,
        f"the index has {reason}. It holds nothing that can't be rebuilt: delete '{path}' "
        "(and the files next to it with '-wal' and '-shm' added to its name), then index again",
    )


def _check_index(conn: sqlite3.Connection, path: Path, spec: EmbeddingSpec | None) -> EmbeddingSpec:
    """The file is exactly a VaultKeeper index and, if `spec` is given, fits it; otherwise VaultError.
    Returns what the index was built with. Runs inside the caller's transaction."""
    if conn.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID:
        raise VaultError(INDEX_FOREIGN_DB, f"'{path}' is a different database, not a VaultKeeper index; choose another index_db_path")
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version != SCHEMA_VERSION:
        raise _incompatible(path, f"schema version {version}, this VaultKeeper uses {SCHEMA_VERSION}")
    objects = frozenset(conn.execute(_OBJECTS).fetchall())
    stored = {}
    if any(name == "meta" for _, name, _ in objects):
        stored = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    if spec is not None:  # before the schema: the dimension is part of it, and these messages are clearer
        wanted = _identity_of(spec)
        for key, label in (
            ("embedding_model", "embedding model"),
            ("embedding_dimensions", "vector dimensions"),
            ("document_prefix", "document prefix"),
        ):
            if stored.get(key) != wanted[key]:
                raise _incompatible(path, f"{label} {stored.get(key)!r}, the current configuration uses {wanted[key]!r}")
    size = stored.get("embedding_dimensions", "")
    valid = size.isascii() and size.isdigit() and 1 <= len(size) <= 5 and {"embedding_model", "document_prefix"} <= stored.keys()
    if not valid or objects != _expected_objects(int(size)):
        raise _incompatible(path, "a different or damaged schema")
    return EmbeddingSpec(stored["embedding_model"], int(size), stored["document_prefix"])


class IndexStore:
    def __init__(self, connection: sqlite3.Connection, path: Path):
        self._conn = connection
        self.path = path

    # -- opening ---------------------------------------------------------------------------------

    @classmethod
    def open(cls, path: Path, spec: EmbeddingSpec) -> IndexStore:
        """Open the index, creating it if the file does not exist. A file that is not exactly a
        compatible index is refused and left as it was."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(path, isolation_level=None, timeout=BUSY_TIMEOUT_SECONDS)
        except (OSError, sqlite3.Error) as exc:
            raise VaultError(INDEX_ERROR, f"cannot open the index '{path}': {exc}") from exc
        store = cls(conn, path)
        try:
            _load_extension(conn)
            with store._errors():
                conn.execute("PRAGMA foreign_keys = ON")
                with store._write():
                    store._create_or_check(spec)
                # Only for an accepted file: these are stored in it. Losing the last commits in a power
                # cut is fine for a cache (NORMAL); corruption would not be, and WAL prevents that.
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
        except BaseException:
            conn.close()
            raise
        return store

    def _create_or_check(self, spec: EmbeddingSpec) -> None:
        """Runs under the write lock, so two first opens cannot both see an empty file."""
        execute = self._conn.execute
        application_id = execute("PRAGMA application_id").fetchone()[0]
        version = execute("PRAGMA user_version").fetchone()[0]
        objects = frozenset(execute(_OBJECTS).fetchall())
        if not objects and version == 0 and application_id == 0:
            for statement in _schema(spec.dimensions):
                execute(statement)
            for item in _identity_of(spec).items():
                execute("INSERT INTO meta(key, value) VALUES (?, ?)", item)
            execute(f"PRAGMA application_id = {APPLICATION_ID}")
            execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            return
        _check_index(self._conn, self.path, spec)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> IndexStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- transactions ------------------------------------------------------------------------------

    @contextmanager
    def _write(self) -> Iterator[None]:
        """One write transaction. Any exception, also from COMMIT, rolls everything back."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def _errors(self) -> AbstractContextManager[None]:
        return _sqlite_errors(self.path)

    # -- reading -------------------------------------------------------------------------------------

    def source(self, path: Path) -> SourceRow | None:
        with self._errors():
            row = self._conn.execute(f"SELECT {SOURCE_COLUMNS} FROM sources s WHERE path = ?", (path.as_posix(),)).fetchone()
        return None if row is None else SourceRow.of(row)

    def counts(self) -> dict[str, int]:
        with self._errors():
            tables = {"sources": "sources", "chunks": "chunks", "fts": "chunks_fts", "vectors": "chunks_vec"}
            return {k: self._conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for k, t in tables.items()}

    # -- writing ---------------------------------------------------------------------------------------

    def replace(
        self,
        source: SourceFile,
        *,
        pipeline: str,
        content_hash: str | None,
        status: str,
        detail: str,
        lossy: bool,
        items: Sequence[tuple[Chunk, bytes]],
    ) -> None:
        """Replace everything stored about one file, in all tables, in one transaction."""
        with self._errors(), self._write():
            row = self.source(source.path)
            if row is not None:
                self._delete_chunks(row.source_id)
            cursor = self._conn.execute(
                "INSERT INTO sources(source_id, path, root, rel, size, mtime_ns, ctime_ns, ident, pipeline,"
                " content_hash, status, detail, lossy, chunk_count, indexed_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(path) DO UPDATE SET root=excluded.root, rel=excluded.rel, size=excluded.size,"
                " mtime_ns=excluded.mtime_ns, ctime_ns=excluded.ctime_ns, ident=excluded.ident,"
                " pipeline=excluded.pipeline, content_hash=excluded.content_hash, status=excluded.status,"
                " detail=excluded.detail, lossy=excluded.lossy, chunk_count=excluded.chunk_count,"
                " indexed_at=excluded.indexed_at",
                (
                    None if row is None else row.source_id,
                    source.path.as_posix(),
                    source.root.as_posix(),
                    source.rel,
                    *_metadata(source),
                    pipeline,
                    content_hash,
                    status,
                    detail,
                    int(lossy),
                    len(items),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ),
            )
            source_id = cursor.lastrowid if row is None else row.source_id
            for chunk, vector in items:
                self._insert(source_id, chunk, vector)

    def _insert(self, source_id: int, chunk: Chunk, vector: bytes) -> None:
        c = chunk.citation
        chunk_id = self._conn.execute(
            "INSERT INTO chunks(source_id, ordinal, text, cite_kind, cite_start, cite_end, char_start, char_end)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (source_id, chunk.ordinal, chunk.text, c.kind, c.start, c.end, chunk.char_start, chunk.char_end),
        ).lastrowid
        self._conn.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)", (chunk_id, chunk.text))
        self._conn.execute("INSERT INTO chunks_vec(rowid, embedding) VALUES (?, ?)", (chunk_id, vector))

    def _delete_chunks(self, source_id: int) -> None:
        ids = self._conn.execute("SELECT chunk_id FROM chunks WHERE source_id = ?", (source_id,)).fetchall()
        for chunk_id in ids:
            self._conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", chunk_id)
            self._conn.execute("DELETE FROM chunks_vec WHERE rowid = ?", chunk_id)
        self._conn.execute("DELETE FROM chunks WHERE source_id = ?", (source_id,))

    def refresh(self, source: SourceFile) -> None:
        """The content is the same; only the file's metadata, or its place in the scope, changed."""
        with self._errors(), self._write():
            self._conn.execute(
                "UPDATE sources SET size = ?, mtime_ns = ?, ctime_ns = ?, ident = ?, root = ?, rel = ? WHERE path = ?",
                (*_metadata(source), source.root.as_posix(), source.rel, source.path.as_posix()),
            )

    def remove_missing(self, present: Collection[str]) -> int:
        """Remove every source whose path is not in `present`. Only valid after a complete discovery."""
        with self._errors(), self._write():
            stored = self._conn.execute("SELECT source_id, path FROM sources").fetchall()
            missing = [source_id for source_id, path in stored if path not in present]
            for source_id in missing:
                self._delete_chunks(source_id)
                self._conn.execute("DELETE FROM sources WHERE source_id = ?", (source_id,))
        return len(missing)


@dataclass(frozen=True)
class StoredChunk:
    chunk_id: int
    ordinal: int
    text: str
    cite_kind: str
    cite_start: int
    cite_end: int
    source: SourceRow


_CHUNK_COLUMNS = f"c.chunk_id, c.ordinal, c.text, c.cite_kind, c.cite_start, c.cite_end, {SOURCE_COLUMNS}"


def _stored_chunk(row: Sequence[Any]) -> StoredChunk:
    return StoredChunk(*row[:6], SourceRow.of(row[6:]))


class IndexReader:
    """A read-only connection (SQLite mode=ro plus query_only) to an index that already exists. Nothing
    here can create or change the database. (SQLite itself keeps -wal and -shm files next to it.)

    One reader is one snapshot: everything it returns comes from the same committed state, so a
    source's row and its chunks always belong together even while an indexing run commits."""

    def __init__(self, connection: sqlite3.Connection, path: Path, spec: EmbeddingSpec):
        self._conn = connection
        self.path = path
        self.spec = spec

    @classmethod
    def open(cls, path: Path, spec: EmbeddingSpec | None = None) -> IndexReader:
        """`spec`: also require the index to fit this embedding configuration."""
        missing = VaultError(INDEX_NOT_FOUND, "there is no index yet; run index_folders first")
        st = _inspect(path, os.lstat)
        if st is None or st.st_size == 0:
            raise missing
        try:
            conn = sqlite3.connect(
                f"{path.as_uri()}?mode=ro", uri=True, isolation_level=None, timeout=BUSY_TIMEOUT_SECONDS, check_same_thread=False
            )
        except sqlite3.Error as exc:
            raise VaultError(INDEX_ERROR, f"cannot open the index '{path}': {exc}") from exc
        try:
            _load_extension(conn)
            with _sqlite_errors(path):
                conn.execute("PRAGMA query_only = ON")
                conn.execute("BEGIN DEFERRED")
                return cls(conn, path, _check_index(conn, path, spec))
        except BaseException:
            conn.close()
            raise

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> IndexReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _all(self, sql: str, parameters: Sequence[Any] = ()) -> list[Any]:
        with _sqlite_errors(self.path):
            return self._conn.execute(sql, parameters).fetchall()

    def chunk(self, chunk_id: int) -> StoredChunk | None:
        rows = self._all(f"SELECT {_CHUNK_COLUMNS} FROM chunks c JOIN sources s USING (source_id) WHERE c.chunk_id = ?", (chunk_id,))
        return _stored_chunk(rows[0]) if rows else None

    def keyword_candidates(self, match: str, limit: int) -> list[StoredChunk]:
        """Best BM25 first. Ties: path, then position in the file."""
        rows = self._all(
            f"SELECT {_CHUNK_COLUMNS} FROM chunks_fts JOIN chunks c ON c.chunk_id = chunks_fts.rowid"
            " JOIN sources s USING (source_id) WHERE chunks_fts MATCH ?"
            " ORDER BY bm25(chunks_fts), s.path, c.ordinal LIMIT ?",
            (match, limit),
        )
        return [_stored_chunk(r) for r in rows]

    def vector_candidates(self, vector: bytes, limit: int) -> list[StoredChunk]:
        """Nearest (cosine) first. Ties: path, then position in the file, also at the cut-off."""
        rest = (
            f" SELECT near.distance, {_CHUNK_COLUMNS} FROM near JOIN chunks c USING (chunk_id) JOIN sources s USING (source_id)"
            " ORDER BY near.distance, s.path, c.ordinal LIMIT ?"
        )
        knn = "WITH near AS (SELECT rowid AS chunk_id, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ?)"
        rows = self._all(knn + rest, (vector, limit, limit))
        if len(rows) == limit and len({row[0] for row in rows[-2:]}) == 1:
            # The last place is a tie, and k-NN keeps an arbitrary subset of those. Only then pay for an
            # exact ordered scan (about ten times slower).
            scan = "WITH near AS (SELECT rowid AS chunk_id, vec_distance_cosine(embedding, ?) AS distance FROM chunks_vec)"
            rows = self._all(scan + rest, (vector, limit))
        return [_stored_chunk(r[1:]) for r in rows]

    def summary(self) -> dict[str, Any]:
        return {
            "sources": self._all("SELECT count(*) FROM sources")[0][0],
            "chunks": self._all("SELECT count(*) FROM chunks")[0][0],
            "outcomes": dict(self._all("SELECT status, count(*) FROM sources GROUP BY status ORDER BY status")),
            "last_indexed_at": self._all("SELECT max(indexed_at) FROM sources")[0][0],
        }
