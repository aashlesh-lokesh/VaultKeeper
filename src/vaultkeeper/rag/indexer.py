"""Incremental indexing: bring the index up to date with the files in the index folders.

For each discovered file, the cheapest sufficient step:

  metadata and pipeline unchanged   -> skip (the file is not even opened); if a scope change gave it
                                       another root or relative path, refresh those
  same content hash                 -> refresh the stored metadata only
  otherwise                         -> extract, chunk, embed in bounded batches, then replace all of the
                                       file's rows in one transaction

All vectors of a file are in memory before its first row is written (bounded by
rag.max_chunks_per_file), so a failure in any batch leaves the previous rows as they were, and there
is nothing half-written to clean up or to duplicate on the next run.

A transient failure (file changed or locked, Ollama down, ...) keeps the old rows and their old
metadata, so the next run tries again. A definite outcome (empty, malformed, too large, ...) is
stored like any other: the old text is gone from the file, so it leaves the index too.

Runs are exclusive: a second one is rejected with INDEX_BUSY, so pruning cannot race another run.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path, PurePath

from vaultkeeper.common.config import Config, RagSettings
from vaultkeeper.common.errors import VaultError
from vaultkeeper.common.runlock import RunLock, lock_path_for
from vaultkeeper.rag.chunk import chunk_blocks
from vaultkeeper.rag.embed import (
    EMBED_BAD_RESPONSE,
    EMBED_MODEL_MISSING,
    EMBED_REMOTE_MODEL,
    EMBED_SERVER_ERROR,
    EMBED_UNAVAILABLE,
    OllamaEmbedder,
)
from vaultkeeper.rag.extract import EXTRACTION_VERSION, OK, TOO_LARGE, extract_bytes
from vaultkeeper.rag.sources import SOURCE_TOO_LARGE, IndexScope, SourceFile, discover, read_source
from vaultkeeper.rag.store import INDEX_ERROR, INDEX_INVALID_PATH, IndexStore, index_path

INDEX_BUSY = "INDEX_BUSY"
PATH_NOT_STORABLE = "PATH_NOT_STORABLE"
OUT_OF_MEMORY = "OUT_OF_MEMORY"

# These would fail for every other file too, so the run stops instead of trying them all.
_ABORTING = {EMBED_UNAVAILABLE, EMBED_MODEL_MISSING, EMBED_REMOTE_MODEL, EMBED_BAD_RESPONSE}
# One server error may be about one file. Several in a row mean the server is in trouble.
MAX_CONSECUTIVE_SERVER_ERRORS = 3


@dataclass(frozen=True)
class Failure:
    rel: str
    code: str
    message: str


@dataclass(frozen=True)
class IndexReport:
    discovered: int
    complete: bool  # the discovery saw everything
    stopped_by: str | None  # the discovery budget that was hit, if any
    unchanged: int
    refreshed: int
    indexed: int  # files whose chunks were (re)written
    without_text: int  # files recorded with an outcome but no chunks (empty, malformed, too large, ...)
    chunks_embedded: int
    failures: tuple[Failure, ...]  # transient: the previous rows were kept
    aborted: str | None  # error code that ended the run early
    not_processed: int  # files not reached because of it
    pruned: bool  # whether missing files were removed (only after a complete discovery)
    removed: int


@dataclass
class _Tally:
    unchanged: int = 0
    refreshed: int = 0
    indexed: int = 0
    without_text: int = 0
    chunks_embedded: int = 0
    failures: list[Failure] = field(default_factory=list)


def pipeline_of(settings: RagSettings) -> str:
    """Everything besides the file's bytes that decides its chunks. Stored per file, so changing a
    setting reprocesses files as they are next seen."""
    return json.dumps(
        [
            EXTRACTION_VERSION,
            settings.max_file_bytes,
            settings.max_pdf_pages,
            settings.max_docx_xml_bytes,
            settings.max_extracted_chars,
            settings.chunk_chars,
            settings.chunk_overlap_chars,
            settings.max_chunks_per_file,
        ]
    )


def run_index(config: Config, embedder: OllamaEmbedder) -> IndexReport:
    """One indexing run. Raises VaultError if the run as a whole is impossible (disabled, busy, scope
    unavailable, incompatible index, ...); problems with single files are in the report."""
    scope = IndexScope(config)
    path = index_path(config)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise VaultError(INDEX_ERROR, f"cannot create '{path.parent}': {exc.strerror or exc}") from exc
    lock = RunLock(lock_path_for(path), busy_code=INDEX_BUSY, what="indexing run")
    with lock.held(timeout=None), _open_checked(config, path, embedder) as store:
        embedder.begin_run()
        discovery = discover(scope)
        tally = _Tally()
        aborted: str | None = None
        server_errors = 0
        done = 0
        for source in discovery.files:
            done += 1
            code = _process(source, scope, store, embedder, tally)
            server_errors = server_errors + 1 if code == EMBED_SERVER_ERROR else 0
            if code in _ABORTING or server_errors == MAX_CONSECUTIVE_SERVER_ERRORS:
                aborted = code
                break
        removed = 0
        if discovery.complete:  # a file missing from an incomplete discovery may still exist
            removed = store.remove_missing({f.path.as_posix() for f in discovery.files})
    return IndexReport(
        discovered=len(discovery.files),
        complete=discovery.complete,
        stopped_by=discovery.stopped_by,
        unchanged=tally.unchanged,
        refreshed=tally.refreshed,
        indexed=tally.indexed,
        without_text=tally.without_text,
        chunks_embedded=tally.chunks_embedded,
        failures=tuple(tally.failures),
        aborted=aborted,
        not_processed=len(discovery.files) - done,
        pruned=discovery.complete,
        removed=removed,
    )


def _open_checked(config: Config, path: Path, embedder: OllamaEmbedder) -> IndexStore:
    """Check the index's files once more, now that no other run can be changing them."""
    if index_path(config) != path:
        raise VaultError(INDEX_INVALID_PATH, f"index '{path}' moved while the run was starting")
    return IndexStore.open(path, embedder.spec)


def _process(source: SourceFile, scope: IndexScope, store: IndexStore, embedder: OllamaEmbedder, tally: _Tally) -> str | None:
    """Handle one file. Returns the code of a transient failure, or None."""
    try:
        _update(source, scope, store, embedder, tally)
        return None
    except VaultError as exc:
        if exc.code == INDEX_ERROR:  # the index itself is in trouble, not this file
            raise
        failure = Failure(source.rel, exc.code, exc.message)
    except MemoryError:
        failure = Failure(source.rel, OUT_OF_MEMORY, "not enough memory to process this file")
    tally.failures.append(failure)
    return failure.code


def _update(source: SourceFile, scope: IndexScope, store: IndexStore, embedder: OllamaEmbedder, tally: _Tally) -> None:
    settings = scope.settings
    pipeline = pipeline_of(settings)
    try:
        source.path.as_posix().encode("utf-8")
    except UnicodeEncodeError as exc:  # POSIX names may be arbitrary bytes; SQLite text may not
        raise VaultError(PATH_NOT_STORABLE, "the path is not valid Unicode") from exc

    row = store.source(source.path)
    known = row is not None and row.pipeline == pipeline
    if known and row.matches(source):
        if row.located_as(source):
            tally.unchanged += 1
        else:
            store.refresh(source)
            tally.refreshed += 1
        return
    try:
        data = read_source(scope, source)
    except VaultError as exc:
        if exc.code != SOURCE_TOO_LARGE:
            raise
        store.replace(source, pipeline=pipeline, content_hash=None, status=TOO_LARGE, detail=exc.message, lossy=False, items=())
        tally.without_text += 1
        return
    content_hash = hashlib.sha256(data).hexdigest()
    if known and row.content_hash == content_hash:
        store.refresh(source)
        tally.refreshed += 1
        return

    result = extract_bytes(data, PurePath(source.path).suffix, settings)
    del data
    status, detail = result.status, result.detail
    limit = settings.max_chunks_per_file
    chunks = list(islice(chunk_blocks(result.blocks, source.path, settings), limit + 1))
    if len(chunks) > limit:
        status, detail, chunks = TOO_LARGE, f"more than rag.max_chunks_per_file ({limit:,}) chunks", []
    vectors: list[bytes] = []
    for batch in embedder.batches([c.text for c in chunks]):
        vectors += embedder.embed(batch)
    store.replace(
        source,
        pipeline=pipeline,
        content_hash=content_hash,
        status=status,
        detail=detail,
        lossy=result.lossy,
        items=list(zip(chunks, vectors, strict=True)),
    )
    if status == OK:
        tally.indexed += 1
        tally.chunks_embedded += len(chunks)
    else:
        tally.without_text += 1
