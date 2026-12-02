"""Hybrid search over the index, chunk lookup, and index status. Read-only.

search_documents():
  1. The query is embedded (the only step that needs Ollama).
  2. Each branch lists its best chunks: keyword (FTS5, BM25) and vector (sqlite-vec, cosine distance).
  3. Chunks whose source is not eligible RIGHT NOW are dropped, before any ranking.
  4. The remaining ranks are fused with reciprocal rank fusion (RRF).

The index is a cache and may be older than the files, the exclusions, or the index folders. So no
stored text is returned unless its source, checked against the disk after everything slow is done, is
still in scope, not excluded, not trash, not a link, and has the fingerprint it was indexed with.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vaultkeeper.common.config import Config
from vaultkeeper.common.errors import INVALID_ARGUMENT, VaultError
from vaultkeeper.common.paths import NOT_FOUND, PATH_INACCESSIBLE
from vaultkeeper.rag.chunk import Citation
from vaultkeeper.rag.embed import EmbeddingSpec, OllamaEmbedder
from vaultkeeper.rag.extract import OK
from vaultkeeper.rag.sources import SOURCE_CHANGED, IndexScope, SourceFile, current_source
from vaultkeeper.rag.store import INDEX_NOT_FOUND, IndexReader, SourceRow, StoredChunk, index_path

CHUNK_NOT_FOUND = "CHUNK_NOT_FOUND"
CHUNK_UNAVAILABLE = "CHUNK_UNAVAILABLE"

RRF_K = 60  # the usual constant: rank 1 counts 1/61, so no single first place dominates
MAX_QUERY_TERMS = 32
MAX_CHUNK_ID = 2**63 - 1  # SQLite's integer range

# Why a stored chunk may not be returned. Deliberately coarse, and never with a path: the point of
# an exclusion is not to talk about the file.
CHANGED, MISSING, OUT_OF_SCOPE, INACCESSIBLE = "changed", "missing", "out_of_scope", "inaccessible"
_REASONS = {SOURCE_CHANGED: CHANGED, NOT_FOUND: MISSING, PATH_INACCESSIBLE: INACCESSIBLE}


class _Eligibility:
    """Checks each source at most once per call."""

    def __init__(self, scope: IndexScope):
        self._scope = scope
        self._known: dict[int, SourceFile | str] = {}

    def check(self, row: SourceRow) -> SourceFile | str:
        """The source as it is now, or the reason it may not be used."""
        if row.source_id not in self._known:
            self._known[row.source_id] = self._check(row)
        return self._known[row.source_id]

    def _check(self, row: SourceRow) -> SourceFile | str:
        try:
            now = current_source(self._scope, Path(row.path))
        except VaultError as exc:
            return _REASONS.get(exc.code, OUT_OF_SCOPE)
        return now if row.status == OK and row.matches(now) else CHANGED


# ---------------------------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------------------------


def clean_query(query: Any, max_chars: int) -> str:
    if not isinstance(query, str):
        raise VaultError(INVALID_ARGUMENT, f"query must be a string, got {query!r}")
    if len(query) > max_chars:
        raise VaultError(INVALID_ARGUMENT, f"query must be at most {max_chars} characters, got {len(query)}")
    if any(0xD800 <= ord(c) <= 0xDFFF for c in query):
        raise VaultError(INVALID_ARGUMENT, "query is not valid Unicode text")
    if not any(c.isalnum() for c in query):
        raise VaultError(INVALID_ARGUMENT, "query must contain at least one letter or digit")
    # Control characters separate words like spaces do (and NUL would end an FTS5 expression). Format
    # characters stay: scripts such as Devanagari use joiners inside words.
    return " ".join("".join(" " if unicodedata.category(c) == "Cc" else c for c in query).split())


def keyword_expression(query: str) -> tuple[str, bool]:
    """(FTS5 expression, whether terms were left out). Every term is a quoted string, so nothing in it
    is an operator: AND, NEAR, *, :, -, ^ and parentheses are just text. Terms are ORed: BM25 ranks chunks
    with more and rarer terms first, and a question need not match word for word."""
    terms = list(dict.fromkeys(t for t in query.split() if any(c.isalnum() for c in t)))
    quoted = ['"' + t.replace('"', '""') + '"' for t in terms[:MAX_QUERY_TERMS]]
    return " OR ".join(quoted), len(terms) > MAX_QUERY_TERMS


@dataclass
class _Branch:
    name: str
    eligible: list[StoredChunk] = field(default_factory=list)  # best first
    stopped_by: str | None = None  # reason the list may be incomplete


def _collect(name: str, found: Sequence[StoredChunk], eligibility: _Eligibility, wanted: int, max_scanned: int, dropped: dict[int, str]) -> _Branch:
    """The first `wanted` eligible chunks among the first `max_scanned`. `found` holds up to one more than
    max_scanned, which only shows that more exist."""
    branch = _Branch(name)
    for i, chunk in enumerate(found):
        if len(branch.eligible) == wanted:
            branch.stopped_by = f"{name}_candidates"
            break
        if i == max_scanned:
            branch.stopped_by = f"{name}_scan_limit"
            break
        verdict = eligibility.check(chunk.source)
        if isinstance(verdict, str):
            dropped[chunk.chunk_id] = verdict
        else:
            branch.eligible.append(chunk)
    return branch


@dataclass
class _Fused:
    chunk: StoredChunk
    ranks: dict[str, int] = field(default_factory=dict)

    @property
    def score(self) -> float:
        return sum(1 / (RRF_K + rank) for rank in self.ranks.values())


def fuse(branches: Sequence[_Branch]) -> list[_Fused]:
    """Reciprocal rank fusion. Equal scores are ordered by path, then position in the file, so the order
    depends only on the content of the index, not on row ids or on which branch came first."""
    fused: dict[int, _Fused] = {}
    for branch in branches:
        for rank, chunk in enumerate(branch.eligible, 1):
            fused.setdefault(chunk.chunk_id, _Fused(chunk)).ranks[branch.name] = rank
    return sorted(fused.values(), key=lambda f: (-f.score, f.chunk.source.path, f.chunk.ordinal))


def search_documents(
    config: Config, query: Any, k: Any, embed_query: Callable[[str], bytes], spec: EmbeddingSpec
) -> dict[str, Any]:
    """`embed_query` turns the query into a vector of `spec`; it is called at most once, and not at all for
    an invalid query or an index without chunks."""
    settings = config.rag
    if k is None:
        k = settings.search_default_k
    if isinstance(k, bool) or not isinstance(k, int):
        raise VaultError(INVALID_ARGUMENT, f"k must be a whole number, got {k!r}")
    if k < 1:
        raise VaultError(INVALID_ARGUMENT, "k must be at least 1")
    k = min(k, settings.search_max_k)
    text = clean_query(query, settings.search_max_query_chars)
    expression, terms_cut = keyword_expression(text)

    path = index_path(config)
    IndexScope(config)  # fail before asking Ollama if nothing could be returned
    with IndexReader.open(path, spec) as reader:
        empty = reader.summary()["chunks"] == 0
    vector = None if empty else embed_query(text)

    # Everything slow is done. From here on: one snapshot of the index, and the disk as it is now.
    scope = IndexScope(config)
    eligibility = _Eligibility(scope)
    dropped: dict[int, str] = {}
    branches: list[_Branch] = []
    if vector is not None:
        limit = settings.search_max_scanned
        with IndexReader.open(index_path(config), spec) as reader:
            for name, found in (
                ("keyword", reader.keyword_candidates(expression, limit + 1)),
                ("vector", reader.vector_candidates(vector, limit + 1)),
            ):
                branches.append(_collect(name, found, eligibility, settings.search_candidates, limit, dropped))
    results = [_result(f, eligibility, settings.search_snippet_chars) for f in fuse(branches)[:k]]
    reasons = [b.stopped_by for b in branches if b.stopped_by] + (["query_terms"] if terms_cut else [])
    counts: dict[str, int] = {}
    for reason in dropped.values():
        counts[reason] = counts.get(reason, 0) + 1
    return {
        "query": text,
        "k": k,
        "results": results,
        "returned": len(results),
        "complete": not reasons,
        "incomplete_reasons": reasons,
        "filtered": dict(sorted(counts.items())),
        "limits": {
            "search_max_k": settings.search_max_k,
            "search_candidates": settings.search_candidates,
            "search_max_scanned": settings.search_max_scanned,
            "search_snippet_chars": settings.search_snippet_chars,
            "max_query_terms": MAX_QUERY_TERMS,
        },
    }


def _result(fused: _Fused, eligibility: _Eligibility, snippet_chars: int) -> dict[str, Any]:
    chunk = fused.chunk
    source = eligibility.check(chunk.source)
    assert isinstance(source, SourceFile)  # only eligible chunks are fused
    return {
        "chunk_id": chunk.chunk_id,
        **_location(chunk, source),
        "snippet": chunk.text[:snippet_chars],
        "snippet_truncated": len(chunk.text) > snippet_chars,
        "score": fused.score,
        "keyword_rank": fused.ranks.get("keyword"),
        "vector_rank": fused.ranks.get("vector"),
    }


def _location(chunk: StoredChunk, source: SourceFile) -> dict[str, Any]:
    citation = Citation(source.path.as_posix(), chunk.cite_kind, chunk.cite_start, chunk.cite_end)
    return {
        "path": citation.path,
        "rel": source.rel,
        "citation": {"kind": citation.kind, "start": citation.start, "end": citation.end, "label": citation.label()},
    }


# ---------------------------------------------------------------------------------------------
# Lookup and status
# ---------------------------------------------------------------------------------------------


def get_chunk(config: Config, chunk_id: Any) -> dict[str, Any]:
    if isinstance(chunk_id, bool) or not isinstance(chunk_id, int):
        raise VaultError(INVALID_ARGUMENT, f"chunk_id must be a whole number, got {chunk_id!r}")
    not_found = VaultError(CHUNK_NOT_FOUND, "there is no chunk with that id; ids come from search_documents")
    if not 1 <= chunk_id <= MAX_CHUNK_ID:
        raise not_found
    scope = IndexScope(config)
    with IndexReader.open(index_path(config)) as reader:
        chunk = reader.chunk(chunk_id)
    if chunk is None:
        raise not_found
    source = _Eligibility(scope).check(chunk.source)
    if isinstance(source, str):
        raise VaultError(
            CHUNK_UNAVAILABLE,
            f"the source of chunk {chunk_id} can't be used now ({source}); run index_folders to update the index",
        )
    return {"chunk_id": chunk.chunk_id, **_location(chunk, source), "text": chunk.text, "chars": len(chunk.text)}


def index_status(config: Config, embedder: Callable[[], OllamaEmbedder]) -> dict[str, Any]:
    """What can be said without Ollama and without opening any document. Problems are part of the
    answer, not errors: this is the tool to call when something is wrong."""
    status: dict[str, Any] = {
        "enabled": bool(config.index_folders),
        "index_folders": [f.as_posix() for f in config.index_folders],
        "scope_error": None,
        "index": {"state": "missing", "path": None, "error": None},
        "embedding": {"configured": None, "indexed_with": None, "compatible": None, "error": None},
    }
    if config.index_folders:
        try:
            IndexScope(config)
        except VaultError as exc:
            status["scope_error"] = str(exc)
    index, embedding = status["index"], status["embedding"]
    try:
        path = index_path(config)
        index["path"] = path.as_posix()
        with IndexReader.open(path) as reader:
            index.update(state="ready", **reader.summary())
            embedding["indexed_with"] = _spec(reader.spec)
    except VaultError as exc:
        if exc.code != INDEX_NOT_FOUND:
            index.update(state="unusable", error=str(exc))
    try:
        with embedder() as client:  # building one checks the settings; it contacts nothing
            embedding["configured"] = _spec(client.spec)
    except VaultError as exc:
        embedding["error"] = str(exc)
    if embedding["configured"] and embedding["indexed_with"]:
        embedding["compatible"] = embedding["configured"] == embedding["indexed_with"]
    return status


def _spec(spec: EmbeddingSpec) -> dict[str, Any]:
    return {"model": spec.model, "dimensions": spec.dimensions, "document_prefix": spec.document_prefix}
