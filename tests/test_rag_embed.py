"""Tests for vaultkeeper.rag.embed. Every request goes to a fake transport; nothing uses the network."""

from __future__ import annotations

import gzip
import json
import math
import socket
import sqlite3
import struct
import threading
import time

import anyio
import httpx2
import pytest
import sqlite_vec

from vaultkeeper.common.config import RagSettings
from vaultkeeper.common.errors import VaultError
from vaultkeeper.rag.embed import OllamaEmbedder

DIM = 4


LOCAL_MODEL = {"details": {"format": "gguf", "family": "nomic-bert"}, "capabilities": ["embedding"]}


class FakeOllama:
    """A fake Ollama. `reply` (and `show`) may be replaced by a function(request_json) -> Response.
    `requests` holds the /api/embed requests only: the ones that carry document text."""

    def __init__(self):
        self.requests: list[httpx2.Request] = []
        self.shown: list[httpx2.Request] = []
        self.reply = lambda body: httpx2.Response(200, json={"embeddings": [vector(t) for t in body["input"]]})
        self.show = lambda body: httpx2.Response(200, json=LOCAL_MODEL)

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/api/show"):
            self.shown.append(request)
            return self.show(json.loads(request.content))
        self.requests.append(request)
        return self.reply(json.loads(request.content))

    @property
    def bodies(self) -> list[dict]:
        return [json.loads(r.content) for r in self.requests]


def vector(text: str) -> list[float]:
    return [float(len(text)), 1.0, 0.5, -2.0]


def unit(values: list[float]) -> bytes:
    """What the embedder returns for `values`: the same direction, length 1."""
    norm = math.hypot(*values)
    return struct.pack(f"<{len(values)}f", *(v / norm for v in values))


def make(fake, env: dict[str, str] | None = None, **settings) -> OllamaEmbedder:
    settings = {"embedding_dimensions": DIM, **settings}
    return OllamaEmbedder(RagSettings(**settings), env or {}, transport=httpx2.MockTransport(fake))


class Body(httpx2.AsyncByteStream):
    """A streamed response body."""

    def __init__(self, pieces):
        self._pieces = pieces

    async def __aiter__(self):
        for piece in self._pieces:
            yield piece


def code(fn, *args) -> str:
    with pytest.raises(VaultError) as info:
        fn(*args)
    return info.value.code


@pytest.fixture
def fake() -> FakeOllama:
    return FakeOllama()


def test_request_shape_and_vectors(fake):
    with make(fake) as embedder:
        packed = embedder.embed(["one", "three"])
    prefixed = ["search_document: one", "search_document: three"]
    assert packed == [unit(vector(t)) for t in prefixed]
    (request,) = fake.requests
    assert request.method == "POST" and str(request.url) == "http://localhost:11434/api/embed"
    assert fake.bodies[0] == {"model": "nomic-embed-text", "input": prefixed, "truncate": False}
    assert "authorization" not in request.headers


def test_spec_records_everything_that_makes_vectors_comparable(fake):
    spec = make(fake, {"OLLAMA_EMBEDDING_MODEL": "other"}).spec
    assert (spec.model, spec.dimensions, spec.document_prefix) == ("other", DIM, "search_document: ")


@pytest.mark.parametrize("base", ["http://127.0.0.1:1234", "http://127.0.0.1:1234/", "http://127.0.0.1:1234/v1", "http://127.0.0.1:1234/v1/"])
def test_base_url_comes_from_the_injected_environment(fake, monkeypatch, base: str):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:9")
    make(fake, {"OLLAMA_BASE_URL": base}).embed(["x"])
    assert str(fake.requests[0].url) == "http://127.0.0.1:1234/api/embed"


@pytest.mark.parametrize("base", ["http://localhost:1", "http://[::1]:11434", "http://127.9.9.9"])
def test_loopback_hosts_are_accepted(fake, base: str):
    make(fake, {"OLLAMA_BASE_URL": base})


@pytest.mark.parametrize(
    "base",
    ["http://example.com", "http://192.168.1.5:11434", "http://0.0.0.0:11434", "http://localhost.example.com",
     "http://127.0.0.1.example.com", "ftp://localhost", "http://user:pw@localhost", "localhost:11434", "http://localhost/?q=1"],
)  # fmt: skip
def test_only_loopback_urls_are_accepted(fake, base: str):
    """Embedding sends document text; it must not leave the machine."""
    with pytest.raises(VaultError) as info:
        make(fake, {"OLLAMA_BASE_URL": base})
    assert info.value.code == "EMBED_CONFIG" and "pw" not in str(info.value)


def test_proxy_environment_is_ignored(fake, monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://proxy.example.com:1")
    embedder = OllamaEmbedder(RagSettings(), {})
    assert embedder._client.trust_env is False
    embedder.close()


def test_redirects_are_not_followed(fake):
    fake.reply = lambda body: httpx2.Response(307, headers={"location": "http://evil.test/api/embed"})
    assert code(make(fake).embed, ["x"]) == "EMBED_BAD_RESPONSE"
    assert len(fake.requests) == 1


# --- bounds ---------------------------------------------------------------------------------------


def test_batches_are_bounded_by_count(fake):
    embedder = make(fake, embed_batch_size=2)
    assert [list(b) for b in embedder.batches(["a", "b", "c", "d", "e"])] == [["a", "b"], ["c", "d"], ["e"]]
    assert list(embedder.batches([])) == []
    assert code(embedder.embed, ["a", "b", "c"]) == "INVALID_ARGUMENT" and fake.requests == []


@pytest.mark.parametrize("text", ["x" * 100, "日本語" * 30, '"\\\n' * 30])
def test_batches_are_bounded_by_the_bytes_actually_sent(fake, text: str):
    embedder = make(fake, embed_batch_size=100, embed_max_request_bytes=1000)
    batches = [list(b) for b in embedder.batches([text] * 12)]
    assert [t for b in batches for t in b] == [text] * 12 and len(batches) > 1
    for batch in batches:
        embedder.embed(batch)
    assert all(len(r.content) <= 1000 for r in fake.requests)
    # As full as they can be: one more text would not have fitted.
    assert len(fake.requests[0].content) + len(json.dumps("search_document: " + text, ensure_ascii=False).encode()) > 1000


def test_one_text_too_large_for_a_request_is_rejected_without_sending(fake):
    embedder = make(fake, embed_max_request_bytes=200)
    (batch,) = embedder.batches(["x" * 500])
    assert code(embedder.embed, batch) == "EMBED_REJECTED" and fake.requests == []


def test_empty_batch_sends_nothing(fake):
    assert make(fake).embed([]) == [] and fake.requests == []


def test_oversized_response_is_abandoned(fake):
    pulled = 0

    def endless():
        nonlocal pulled
        while True:
            pulled += 1
            yield b" " * 65536

    fake.reply = lambda body: httpx2.Response(200, stream=Body(endless()))
    assert code(make(fake).embed, ["x"]) == "EMBED_BAD_RESPONSE"
    assert pulled < 100


def test_compressed_response_is_refused_undecoded(fake):
    """Even a small, valid one: nothing compressed is ever decoded."""
    data = gzip.compress(json.dumps({"embeddings": [[1.0, 2.0, 3.0, 4.0]]}).encode())
    fake.reply = lambda body: httpx2.Response(200, stream=Body([data]), headers={"content-encoding": "gzip"})
    assert code(make(fake).embed, ["x"]) == "EMBED_BAD_RESPONSE"
    assert fake.requests[0].headers["accept-encoding"] == "identity"


class SlowServer:
    """A real loopback HTTP server that sends scripted pieces after scripted delays."""

    def __init__(self, *script: tuple[float, bytes], show_delay: float = 0.0):
        self.script = script
        self.show_delay = show_delay
        self.served: list[str] = []
        self.stop = threading.Event()
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                connection, _ = self._listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(connection,), daemon=True).start()

    def _serve(self, connection: socket.socket) -> None:
        try:
            with connection, connection.makefile("rb") as stream:
                while line := stream.readline():
                    path = line.split()[1].decode()
                    length = 0
                    while (header := stream.readline().strip()) != b"":
                        if header.lower().startswith(b"content-length:"):
                            length = int(header.split(b":")[1])
                    stream.read(length)
                    self.served.append(path)
                    script = self.script
                    if path.endswith("/api/show"):
                        data = json.dumps(LOCAL_MODEL).encode()
                        script = ((self.show_delay, b"HTTP/1.1 200 OK\r\ncontent-length: %d\r\n\r\n" % len(data) + data),)
                    for delay, piece in script:
                        if self.stop.wait(delay):
                            return
                        connection.sendall(piece)
        except OSError:
            pass

    def __enter__(self) -> SlowServer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        self._listener.close()


GOOD_BODY = json.dumps({"embeddings": [[1.0, 2.0, 3.0, 4.0]]}).encode()
HEADERS = b"HTTP/1.1 200 OK\r\ncontent-length: %d\r\n\r\n" % len(GOOD_BODY)


def timed(server: SlowServer, timeout: float) -> tuple[str, float]:
    settings = RagSettings(embedding_dimensions=DIM, embed_timeout_seconds=timeout)
    with OllamaEmbedder(settings, {"OLLAMA_BASE_URL": server.url}) as embedder:
        embedder.check_model()  # not part of the time measured below
        start = time.monotonic()
        try:
            embedder.embed(["x"])
            outcome = "ok"
        except VaultError as exc:
            outcome = exc.code
        return outcome, time.monotonic() - start


def test_slow_but_in_time_response_is_accepted():
    with SlowServer((0.2, HEADERS), (0.2, GOOD_BODY)) as server:
        assert timed(server, 5.0)[0] == "ok"


def test_headers_and_body_each_within_the_read_budget_but_together_over_it():
    with SlowServer((0.7, HEADERS), (0.7, GOOD_BODY)) as server:
        outcome, seconds = timed(server, 1.0)
    assert outcome == "EMBED_UNAVAILABLE" and 0.9 <= seconds < 1.35


def test_body_that_drips_is_cut_off_at_the_deadline():
    drip = [(0.3, GOOD_BODY[i : i + 1]) for i in range(len(GOOD_BODY))]
    with SlowServer((0.0, HEADERS), *drip) as server:
        outcome, seconds = timed(server, 1.0)
    assert outcome == "EMBED_UNAVAILABLE" and 0.9 <= seconds < 1.35


def test_headers_that_drip_are_cut_off_at_the_deadline():
    drip = [(0.3, HEADERS[i : i + 1]) for i in range(len(HEADERS))]
    with SlowServer(*drip) as server:
        outcome, seconds = timed(server, 1.0)
    assert outcome == "EMBED_UNAVAILABLE" and 0.9 <= seconds < 1.35


def test_server_that_never_answers():
    with SlowServer((60.0, HEADERS)) as server:
        outcome, seconds = timed(server, 0.5)
    assert outcome == "EMBED_UNAVAILABLE" and seconds < 1.0


def test_the_model_check_has_a_deadline_too():
    with SlowServer((0.0, HEADERS), (0.0, GOOD_BODY), show_delay=30.0) as server:
        settings = RagSettings(embedding_dimensions=DIM, embed_timeout_seconds=0.5)
        with OllamaEmbedder(settings, {"OLLAMA_BASE_URL": server.url}) as embedder:
            assert code(embedder.embed, ["x"]) == "EMBED_UNAVAILABLE"
        assert server.served == ["/api/show"]


def test_a_request_after_a_timed_out_one_works():
    with SlowServer((0.7, HEADERS), (0.7, GOOD_BODY)) as server:
        settings = RagSettings(embedding_dimensions=DIM, embed_timeout_seconds=1.0)
        with OllamaEmbedder(settings, {"OLLAMA_BASE_URL": server.url}) as embedder:
            assert code(embedder.embed, ["x"]) == "EMBED_UNAVAILABLE"
            server.script = ((0.0, HEADERS), (0.0, GOOD_BODY))
            assert embedder.embed(["x"]) == [unit([1.0, 2.0, 3.0, 4.0])]


def test_one_connection_is_reused_across_requests():
    with SlowServer((0.0, HEADERS + GOOD_BODY)) as server:
        with OllamaEmbedder(RagSettings(embedding_dimensions=DIM), {"OLLAMA_BASE_URL": server.url}) as embedder:
            embedder.embed(["x"])
            server._listener.close()  # no new connection is possible now
            embedder.embed(["x"])


def test_works_inside_a_running_event_loop():
    async def main():
        with make(FakeOllama()) as embedder:
            return embedder.embed(["x"])

    assert len(anyio.run(main)) == 1


def test_closing_is_repeatable_and_ends_the_worker_thread():
    before = threading.active_count()
    embedder = make(FakeOllama())
    embedder.embed(["x"])
    assert threading.active_count() == before + 1
    embedder.close()
    embedder.close()
    assert threading.active_count() == before


@pytest.mark.parametrize("seconds", [5.0, 1e308])
def test_timeout_is_configured_and_capped(fake, seconds: float):
    embedder = make(fake, embed_timeout_seconds=seconds)
    assert embedder._client.timeout.read == min(seconds, 3600.0)


# --- failures -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status, expected",
    [(400, "EMBED_REJECTED"), (413, "EMBED_REJECTED"), (422, "EMBED_REJECTED"), (404, "EMBED_MODEL_MISSING"),
     (500, "EMBED_SERVER_ERROR"), (503, "EMBED_SERVER_ERROR"), (429, "EMBED_SERVER_ERROR"), (401, "EMBED_SERVER_ERROR")],
)  # fmt: skip
def test_http_errors_have_distinct_codes_and_never_quote_the_body(fake, status: int, expected: str):
    fake.reply = lambda body: httpx2.Response(status, json={"error": "secret document text"})
    with pytest.raises(VaultError) as info:
        make(fake).embed(["private"])
    assert info.value.code == expected
    assert "secret" not in str(info.value) and "private" not in str(info.value)
    assert len(fake.requests) == 1  # no hidden retries


def test_missing_model_says_how_to_get_it(fake):
    fake.reply = lambda body: httpx2.Response(404)
    with pytest.raises(VaultError, match="ollama pull nomic-embed-text"):
        make(fake).embed(["x"])


@pytest.mark.parametrize(
    "error", [httpx2.ConnectError("refused secret"), httpx2.ReadTimeout("slow secret"), httpx2.RemoteProtocolError("bad secret")]
)
def test_transport_failures_are_unavailable(fake, error: Exception):
    def fail(body):
        raise error

    fake.reply = fail
    with pytest.raises(VaultError) as info:
        make(fake).embed(["x"])
    assert info.value.code == "EMBED_UNAVAILABLE" and "secret" not in str(info.value)


GOOD = [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"[]",
        b"{}",
        b"\xff\xfe",
        b'{"embeddings": null}',
        b'{"embeddings": "xx"}',
        b'{"embeddings": []}',
        json.dumps({"embeddings": [GOOD]}).encode(),  # too few vectors
        json.dumps({"embeddings": [GOOD] * 3}).encode(),  # too many
        json.dumps({"embeddings": [GOOD, GOOD[:3]]}).encode(),  # too short
        json.dumps({"embeddings": [GOOD, GOOD + [1.0]]}).encode(),  # too long
        json.dumps({"embeddings": [GOOD, "abcd"]}).encode(),
        json.dumps({"embeddings": [GOOD, [1, 2, 3, "4"]]}).encode(),
        json.dumps({"embeddings": [GOOD, [1, 2, 3, True]]}).encode(),
        json.dumps({"embeddings": [GOOD, [1, 2, 3, None]]}).encode(),
        b'{"embeddings": [[1,2,3,4],[1,2,3,NaN]]}',
        b'{"embeddings": [[1,2,3,4],[1,2,3,Infinity]]}',
        b'{"embeddings": [[1,2,3,4],[1,2,3,1e999]]}',
        b'{"embeddings": [[1,2,3,4],[1,2,3,1e300]]}',  # finite as a double, infinite as the stored float32
        b'{"embeddings": [[1,2,3,4],[1,2,3,' + b"9" * 400 + b"]]}",  # an int too large for a float
        b'{"embeddings": [[1,2,3,4],[1,2,3,' + b"9" * 5000 + b"]]}",  # an int Python refuses to parse
        b'{"embeddings": [[1,2,3,4],[0,0,0,0]]}',  # no direction: cosine distance is undefined
        b'{"embeddings": [[1,2,3,4],[1e-300,0,0,0]]}',  # zero once stored as float32
        b"[" * 100_000,
    ],
)
def test_malformed_vectors_are_rejected(fake, content: bytes):
    fake.reply = lambda body: httpx2.Response(200, content=content)
    assert code(make(fake).embed, ["x", "y"]) == "EMBED_BAD_RESPONSE"


def test_integer_components_are_fine(fake):
    fake.reply = lambda body: httpx2.Response(200, json={"embeddings": [[1, 0, 0, -1]]})
    assert make(fake).embed(["x"]) == [unit([1, 0, 0, -1])]


# --- where the model runs -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model",
    ["nomic-embed-text:cloud", "gpt-oss:120b-cloud", "team/model:CLOUD", "x:latest-Cloud", "https://ollama.com/x", "ollama.com/library/x",
     "registry.example.com/team/model:tag", "user@host/model", "a b", "x\ny", "-x", "x:", "x:y:z", "/x", "a//b"],
)  # fmt: skip
def test_cloud_and_remote_model_references_are_refused_without_any_request(fake, model: str):
    with pytest.raises(VaultError) as info:
        make(fake, {"OLLAMA_EMBEDDING_MODEL": model})
    assert info.value.code == "EMBED_REMOTE_MODEL" and fake.requests == [] and fake.shown == []


@pytest.mark.parametrize("model", ["nomic-embed-text", "nomic-embed-text:latest", "mxbai/embed-large:335m-v1.5-fp16", "cloud-embed", "my_cloud:v1"])
def test_ordinary_model_names_are_accepted(fake, model: str):
    with make(fake, {"OLLAMA_EMBEDDING_MODEL": model}) as embedder:
        embedder.embed(["x"])
    assert json.loads(fake.shown[0].content) == {"model": model} and fake.bodies[0]["model"] == model


@pytest.mark.parametrize(
    "info",
    [
        # an innocent-looking local alias of a cloud model
        {**LOCAL_MODEL, "remote_model": "gpt-oss:120b", "remote_host": "https://ollama.com:443"},
        {**LOCAL_MODEL, "remote_host": "https://elsewhere.example.com"},
        {**LOCAL_MODEL, "remote_model": "x"},
        {**LOCAL_MODEL, "remote_something_new": {"a": 1}},
        # nothing that says it is stored here
        {"details": {"format": ""}},
        {"details": {}},
        {"details": None},
        {},
    ],
)
def test_a_model_that_is_not_shown_to_be_local_gets_no_document(fake, info: dict):
    fake.show = lambda body: httpx2.Response(200, json=info)
    embedder = make(fake)
    for _ in range(2):  # and asking again does not slip through
        assert code(embedder.embed, ["private document text"]) == "EMBED_REMOTE_MODEL"
    assert fake.requests == []
    assert all(b"private" not in r.content for r in fake.shown)


def test_empty_remote_fields_mean_local(fake):
    fake.show = lambda body: httpx2.Response(200, json={**LOCAL_MODEL, "remote_model": "", "remote_host": None})
    assert len(make(fake).embed(["x"])) == 1


@pytest.mark.parametrize(
    "response, expected",
    [
        (httpx2.Response(404), "EMBED_MODEL_MISSING"),
        (httpx2.Response(500), "EMBED_UNAVAILABLE"),
        (httpx2.Response(400), "EMBED_UNAVAILABLE"),
        (httpx2.Response(307, headers={"location": "http://evil.test"}), "EMBED_BAD_RESPONSE"),
        (httpx2.Response(200, content=b"nope"), "EMBED_BAD_RESPONSE"),
        (httpx2.Response(200, content=b"[]"), "EMBED_BAD_RESPONSE"),
        (httpx2.Response(200, json={**LOCAL_MODEL, "license": "x" * 6_000_000}), "EMBED_BAD_RESPONSE"),
    ],
)
def test_a_failed_model_check_sends_no_document(fake, response, expected: str):
    fake.show = lambda body: response
    assert code(make(fake).embed, ["private"]) == expected and fake.requests == []


def test_the_model_is_checked_once_and_before_the_first_document(fake):
    with make(fake) as embedder:
        embedder.embed([])
        assert fake.shown == []
        embedder.embed(["a"])
        embedder.embed(["b"])
    assert len(fake.shown) == 1 and len(fake.requests) == 2


# --- extreme vectors against the real sqlite-vec ------------------------------------------------------


MAX32, MIN32, TINY32 = 3.4028234e38, 1.17549435e-38, 1.401298464324817e-45
EXTREME = [
    [MAX32] * 4,
    [-MAX32, MAX32, -MAX32, MAX32],
    [1e20] * 4,
    [1e19, 0, 0, 0],
    [1e-20] * 4,
    [MIN32] * 4,
    [TINY32, 0, 0, 0],
    [TINY32] * 4,
    [MAX32, TINY32, 1.0, -1.0],
    [1.0, 0, 0, 0],
]


def cosine(a: bytes, b: bytes) -> float | None:
    conn = sqlite3.connect(":memory:")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    try:
        return conn.execute("SELECT vec_distance_cosine(?, ?)", (a, b)).fetchone()[0]
    finally:
        conn.close()


def test_the_problem_is_real_for_unnormalized_vectors():
    raw = struct.pack("<4f", *[MAX32] * 4)
    assert cosine(raw, raw) is None


@pytest.mark.parametrize("values", EXTREME)
def test_extreme_vectors_give_finite_cosine_distances(fake, values: list[float]):
    fake.reply = lambda body: httpx2.Response(200, json={"embeddings": [values]})
    (stored,) = make(fake).embed(["x"])
    norm = math.hypot(*struct.unpack("<4f", stored))
    assert abs(norm - 1) < 1e-6
    assert abs(cosine(stored, stored)) < 1e-6
    for other in ([1, 0, 0, 0], [0, 1, 0, 0], [-1, -1, -1, -1], [0.1, 0.2, -0.3, 0.4]):
        distance = cosine(stored, unit(other))
        assert distance is not None and math.isfinite(distance) and -1e-6 <= distance <= 2 + 1e-6
        # ... and it is the right distance, computed here in double precision.
        exact = 1 - sum(x / math.hypot(*values) * y / math.hypot(*other) for x, y in zip(values, other))
        assert abs(distance - exact) < 1e-5


def test_extreme_vectors_rank_correctly_in_a_real_index(fake, tmp_path):
    from test_rag_store import item, put, src
    from vaultkeeper.rag.store import IndexStore

    fake.reply = lambda body: httpx2.Response(200, json={"embeddings": EXTREME})
    with make(fake, embed_batch_size=20) as embedder:
        vectors = embedder.embed(["x"] * len(EXTREME))
        with IndexStore.open(tmp_path / "i.db", embedder.spec) as store:
            put(store, src(tmp_path), *[item(f"t{i}", i, v=v) for i, v in enumerate(vectors)])
            sql = "SELECT distance FROM chunks_vec WHERE embedding MATCH ? AND k = 10 ORDER BY distance"
            for query in (unit([1, 1, 1, 1]), unit([1, 0, 0, 0]), unit([-1, 2, -3, 4])):
                distances = [d for (d,) in store._conn.execute(sql, (query,))]
                assert len(distances) == 10 and all(d is not None and math.isfinite(d) for d in distances)
                assert distances == sorted(distances)
