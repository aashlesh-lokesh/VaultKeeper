"""Local embeddings from Ollama's batch endpoint (POST /api/embed).

Embedding sends document text, so it must stay on this machine:
  - the URL must be a loopback address, proxy variables are ignored, redirects are never followed;
  - Ollama itself can run models REMOTELY. Cloud and registry references are refused by name, and before
    the first document is sent, /api/show must say the model is stored here and names no remote host.
The local Ollama daemon is trusted to answer that truthfully (DESIGN_NOTES D23).

Every request is bounded (texts, bytes sent, bytes received) and has ONE wall-clock deadline. The HTTP
library's own timeouts apply to each read, so the request runs on an event loop in a worker thread,
where a deadline can cancel it at any point. Every vector is checked and scaled to length 1.

There are no retries here: a failed file keeps its old rows and is tried again by the next run.
`truncate` is false, so a text longer than the model's context is an explicit EMBED_REJECTED, never
a vector for part of a chunk. Errors never quote the response body or the texts.
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import anyio
import httpx2
from anyio.from_thread import start_blocking_portal

from vaultkeeper.common.config import RagSettings
from vaultkeeper.common.errors import INVALID_ARGUMENT, VaultError
from vaultkeeper.common.net import url_problem

EMBED_CONFIG = "EMBED_CONFIG"
EMBED_UNAVAILABLE = "EMBED_UNAVAILABLE"  # could not be reached, or too slow
EMBED_MODEL_MISSING = "EMBED_MODEL_MISSING"
EMBED_SERVER_ERROR = "EMBED_SERVER_ERROR"  # reached, but answered with an error
EMBED_REJECTED = "EMBED_REJECTED"  # these texts were refused (e.g. too long for the model)
EMBED_BAD_RESPONSE = "EMBED_BAD_RESPONSE"
EMBED_REMOTE_MODEL = "EMBED_REMOTE_MODEL"  # would send document text off this machine

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "nomic-embed-text"
# nomic-embed-text is trained with task prefixes: one for what is stored, one for what is asked.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
MAX_TIMEOUT_SECONDS = 3600.0  # timers cannot represent arbitrarily large values
MAX_SHOW_BYTES = 5_000_000  # /api/show includes the license text (about 25 KB for nomic-embed-text)
# name, or namespace/name, with an optional tag. No URLs and no registry hosts.
_MODEL_NAME = re.compile(r"(?:[A-Za-z0-9][\w-]*/)?[A-Za-z0-9][\w.-]*(?::[A-Za-z0-9][\w.-]*)?", re.ASCII)


@dataclass(frozen=True)
class EmbeddingSpec:
    """Vectors are comparable only if all of this is equal."""

    model: str
    dimensions: int
    document_prefix: str


class OllamaEmbedder:
    def __init__(
        self,
        settings: RagSettings,
        env: Mapping[str, str] | None = None,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
    ):
        env = os.environ if env is None else env
        base = (env.get("OLLAMA_BASE_URL") or "").strip() or DEFAULT_BASE_URL
        model = (env.get("OLLAMA_EMBEDDING_MODEL") or "").strip() or DEFAULT_MODEL
        problem = url_problem(base) or _not_local_problem(base)
        if problem:
            raise VaultError(EMBED_CONFIG, f"OLLAMA_BASE_URL {problem}")
        problem = _remote_name_problem(model)
        if problem:
            raise VaultError(EMBED_REMOTE_MODEL, f"OLLAMA_EMBEDDING_MODEL {problem}")
        # The chat client accepts a base URL with or without /v1 (D18); the native API lives beside it.
        self._api = base.rstrip("/").removesuffix("/v1").rstrip("/") + "/api"
        self.spec = EmbeddingSpec(model, settings.embedding_dimensions, DOCUMENT_PREFIX)
        self._batch_size = settings.embed_batch_size
        self._max_request = settings.embed_max_request_bytes
        self._timeout = min(settings.embed_timeout_seconds, MAX_TIMEOUT_SECONDS)
        self._client = httpx2.AsyncClient(transport=transport, timeout=self._timeout, follow_redirects=False, trust_env=False)
        self._checked = False
        self._worker: Any = None  # the context manager that owns the worker thread, once one is needed
        self._portal: Any = None

    def close(self) -> None:
        if self._portal is not None:
            self._portal.call(self._client.aclose)
            self._worker.__exit__(None, None, None)
            self._portal = self._worker = None

    def __enter__(self) -> OllamaEmbedder:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- batches -----------------------------------------------------------------------------------

    def batches(self, texts: Sequence[str]) -> Iterator[list[str]]:
        """Split texts, in order, into requests within both limits. A text too large for any request
        gets its own batch, which embed() then refuses."""
        batch: list[str] = []
        size = empty = len(self._body([]))
        for text in texts:
            cost = len(_encode(self.spec.document_prefix + text)) + 1  # its comma
            if batch and (len(batch) == self._batch_size or size + cost - 1 > self._max_request):
                yield batch
                batch, size = [], empty
            batch.append(text)
            size += cost
        if batch:
            yield batch

    def _body(self, inputs: Sequence[str]) -> bytes:
        return _encode({"model": self.spec.model, "input": list(inputs), "truncate": False})

    # -- one request ---------------------------------------------------------------------------------

    def embed(self, texts: Sequence[str]) -> list[bytes]:
        """One validated vector per document text, as little-endian float32 (what sqlite-vec stores)."""
        return self._embed([self.spec.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> bytes:
        """The vector of a search query, checked and scaled exactly like the stored ones."""
        return self._embed([QUERY_PREFIX + text])[0]

    def _embed(self, texts: Sequence[str]) -> list[bytes]:
        if not texts:
            return []
        if len(texts) > self._batch_size:
            raise VaultError(INVALID_ARGUMENT, f"at most {self._batch_size} texts per request")
        body = self._body(texts)
        if len(body) > self._max_request:
            raise VaultError(EMBED_REJECTED, "the text is larger than rag.embed_max_request_bytes")
        self.check_model()
        # A JSON float is at most about 25 characters; the rest of the response is small.
        status, data = self._post("/embed", body, 1_000_000 + len(texts) * self.spec.dimensions * 32)
        if status in (400, 413, 422):
            raise VaultError(EMBED_REJECTED, f"Ollama refused the text (HTTP {status}); it may be longer than the model's context")
        self._require_ok(status, EMBED_SERVER_ERROR)
        return self._vectors(data, len(texts))

    def begin_run(self) -> None:
        """Forget what earlier runs learned about the model. Sends nothing: the check itself happens
        before the first text, so a run that embeds nothing makes no request."""
        self._checked = False

    def check_model(self) -> None:
        """Refuse a model that does not run on this machine. Sends the model's name, never any text.
        Asked once per run (see begin_run): a name can come to mean another model between runs. One
        replaced during a run is the daemon's doing (D23)."""
        if self._checked:
            return
        status, data = self._post("/show", _encode({"model": self.spec.model}), MAX_SHOW_BYTES)
        self._require_ok(status, EMBED_UNAVAILABLE)
        info = _json(data)
        if not isinstance(info, dict):
            raise VaultError(EMBED_BAD_RESPONSE, "Ollama's description of the model is not usable")
        details = info.get("details")
        stored_here = isinstance(details, dict) and isinstance(details.get("format"), str) and details["format"] != ""
        if not stored_here or any(key.startswith("remote_") and value for key, value in info.items()):
            raise VaultError(
                EMBED_REMOTE_MODEL,
                f"Ollama does not say that '{self.spec.model}' runs on this machine; document text must not leave it",
            )
        self._checked = True

    def _post(self, path: str, body: bytes, limit: int) -> tuple[int, bytes]:
        """One request, finished or cancelled by its deadline. The body is read only if the status is 200."""
        if self._portal is None:
            self._worker = start_blocking_portal()
            self._portal = self._worker.__enter__()
        future = self._portal.start_task_soon(self._request, path, body, limit)
        try:
            return future.result()
        except (TimeoutError, httpx2.TimeoutException) as exc:
            raise VaultError(EMBED_UNAVAILABLE, f"Ollama took longer than {self._timeout:g} seconds") from exc
        except httpx2.HTTPError as exc:
            raise VaultError(EMBED_UNAVAILABLE, f"could not reach Ollama ({type(exc).__name__}); is it running?") from exc
        except BaseException:
            future.cancel()  # e.g. Ctrl+C while waiting: do not leave the request running
            raise

    async def _request(self, path: str, body: bytes, limit: int) -> tuple[int, bytes]:
        headers = {"content-type": "application/json", "accept-encoding": "identity"}
        with anyio.fail_after(self._timeout):
            async with self._client.stream("POST", self._api + path, content=body, headers=headers) as response:
                if response.status_code != 200:
                    return response.status_code, b""
                # We asked for none, and decoding one could expand a small response past the limit.
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise VaultError(EMBED_BAD_RESPONSE, "Ollama sent a compressed response")
                pieces: list[bytes] = []
                total = 0
                async for piece in response.aiter_bytes():
                    total += len(piece)
                    if total > limit:
                        raise VaultError(EMBED_BAD_RESPONSE, "Ollama's response was far larger than expected")
                    pieces.append(piece)
                return 200, b"".join(pieces)

    def _require_ok(self, status: int, error_code: str) -> None:
        if status == 200:
            return
        if status == 404:
            raise VaultError(EMBED_MODEL_MISSING, f"Ollama does not have the model; run: ollama pull {self.spec.model}")
        if status >= 400:
            raise VaultError(error_code, f"Ollama answered with HTTP {status}")
        raise VaultError(EMBED_BAD_RESPONSE, f"unexpected HTTP {status} from Ollama; redirects are not followed")

    def _vectors(self, data: bytes, count: int) -> list[bytes]:
        parsed = _json(data)
        vectors = parsed.get("embeddings") if isinstance(parsed, dict) else None
        if not isinstance(vectors, list) or len(vectors) != count:
            found = len(vectors) if isinstance(vectors, list) else "no"
            raise VaultError(EMBED_BAD_RESPONSE, f"expected {count} vectors from Ollama, got {found}")
        return [self._pack(v) for v in vectors]

    def _pack(self, vector: object) -> bytes:
        size = self.spec.dimensions
        if not isinstance(vector, list) or len(vector) != size:
            found = len(vector) if isinstance(vector, list) else "something else"
            raise VaultError(
                EMBED_BAD_RESPONSE,
                f"expected {size} dimensions (rag.embedding_dimensions), got {found}; is '{self.spec.model}' the right model?",
            )
        try:
            if any(type(x) not in (int, float) or not math.isfinite(x) for x in vector):  # bool is not a number here
                raise ValueError
            packed = struct.pack(f"<{size}f", *vector)  # OverflowError: finite as a double, not as float32
        except (ValueError, OverflowError) as exc:
            raise VaultError(EMBED_BAD_RESPONSE, "a vector from Ollama contains something other than finite numbers") from exc
        if not any(struct.unpack(f"<{size}f", packed)):
            raise VaultError(EMBED_BAD_RESPONSE, "a vector from Ollama is all zeros, which has no direction to compare")
        # sqlite-vec squares the components in float32, so large (> about 1e19) or tiny values would give
        # NULL or -inf distances (verified). Length 1 is safe and leaves cosine distances as they were.
        norm = math.hypot(*vector)
        return struct.pack(f"<{size}f", *(x / norm for x in vector))


def _encode(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _not_local_problem(url: str) -> str | None:
    host = urlsplit(url).hostname or ""
    try:
        local = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = False
    return None if local else "must be a loopback address (document text must not leave this machine)"


def _json(data: bytes) -> Any:
    try:
        return json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise VaultError(EMBED_BAD_RESPONSE, f"Ollama's response is not usable JSON ({type(exc).__name__})") from exc


def _remote_name_problem(model: str) -> str | None:
    if not _MODEL_NAME.fullmatch(model):
        return "must be a plain local model name such as 'nomic-embed-text' (no URL or registry host)"
    tag = model.partition(":")[2].lower()
    if tag == "cloud" or tag.endswith("-cloud"):
        return "names an Ollama cloud model; document text must not leave this machine"
    return None
