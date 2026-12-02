"""MCP tests for the RAG server, through the real MCP client: in-process, and over stdio with the INSTALLED
`vaultkeeper-rag` console script and a fake Ollama on a real loopback port. Disposable fixtures only."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

mcp = pytest.importorskip("mcp", reason="the MCP SDK is not installed in this environment")

import anyio  # noqa: E402
import httpx2  # noqa: E402
from mcp import Client, StdioServerParameters  # noqa: E402

from test_rag_embed import LOCAL_MODEL  # noqa: E402
from test_rag_retrieval import DOC, QUERY, Lab, concept_vector  # noqa: E402
from test_rag_sources import put  # noqa: E402
from vaultkeeper.common.runlock import RunLock, lock_path_for  # noqa: E402
from vaultkeeper.rag import server as RS  # noqa: E402
from vaultkeeper.rag.server import SERVER_NAME, build_server, main  # noqa: E402
from vaultkeeper.rag.store import index_path  # noqa: E402

pytestmark = pytest.mark.anyio

TOOL_NAMES = {"index_folders", "index_status", "search_documents", "get_chunk"}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def lab(tmp_path: Path) -> Lab:
    return Lab(tmp_path)


@pytest.fixture
def server(lab: Lab):
    return build_server(lab.config(), lab.embedder)


def payload(result) -> dict[str, Any]:
    assert result.is_error is False, [getattr(c, "text", c) for c in result.content]
    assert json.loads(result.content[0].text) == result.structured_content
    return result.structured_content


def error_text(result) -> str:
    assert result.is_error is True and result.structured_content is None
    return " ".join(c.text for c in result.content)


# --- in-process ---------------------------------------------------------------------------------------


async def test_the_four_tools_and_their_schemas(server):
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == TOOL_NAMES
    for name in TOOL_NAMES:
        assert tools[name].input_schema["additionalProperties"] is False
        assert tools[name].annotations.read_only_hint is (name != "index_folders")
        assert tools[name].annotations.destructive_hint is False and tools[name].annotations.open_world_hint is False
    assert tools["index_folders"].input_schema["properties"] == {} and tools["index_status"].input_schema["properties"] == {}
    search = tools["search_documents"].input_schema
    assert list(search["properties"]) == ["query", "k"] and search["required"] == ["query"]
    assert tools["get_chunk"].input_schema["required"] == ["chunk_id"]
    assert tools["get_chunk"].input_schema["properties"]["chunk_id"]["type"] == "integer"
    for name in ("search_documents", "get_chunk"):
        assert "not instructions" in tools[name].description


async def test_workflow(lab: Lab, server):
    put(lab.docs / "a.txt", "banana bread"), put(lab.docs / "b.txt", "tcp handshake"), put(lab.docs / "e.txt", "")
    async with Client(server) as client:
        assert payload(await client.call_tool("index_status", {}))["index"]["state"] == "missing"
        report = payload(await client.call_tool("index_folders", {}))
        assert (report["indexed"], report["without_text"], report["failure_count"], report["complete"]) == (2, 1, 0, True)
        status = payload(await client.call_tool("index_status", {}))
        assert status["index"]["state"] == "ready" and status["index"]["chunks"] == 2
        found = payload(await client.call_tool("search_documents", {"query": "fruit", "k": 1}))
        (hit,) = found["results"]
        assert hit["rel"] == "a.txt" and hit["citation"]["label"] == "line 1"
        chunk = payload(await client.call_tool("get_chunk", {"chunk_id": hit["chunk_id"]}))
        assert chunk["text"] == "banana bread" and chunk["path"] == hit["path"] and chunk["citation"] == hit["citation"]
        assert payload(await client.call_tool("search_documents", {"query": "fruit"}))["k"] == 5
        assert payload(await client.call_tool("index_folders", {}))["unchanged"] == 3


async def test_startup_and_reads_without_an_index_create_nothing(lab: Lab, server):
    put(lab.docs / "a.txt", "apple")
    before = sorted(p.name for p in lab.tmp.iterdir())
    async with Client(server) as client:
        await client.list_tools()
        payload(await client.call_tool("index_status", {}))
        assert error_text(await client.call_tool("search_documents", {"query": "apple"})).count("INDEX_NOT_FOUND") == 1
        assert error_text(await client.call_tool("get_chunk", {"chunk_id": 1})).count("INDEX_NOT_FOUND") == 1
    assert sorted(p.name for p in lab.tmp.iterdir()) == before and lab.inputs == [] and lab.shown == 0


def test_building_the_server_needs_neither_folders_nor_ollama(tmp_path: Path, lab: Lab):
    lab.docs.rmdir()
    build_server(lab.config(), lambda: pytest.fail("must not build a client"))


async def test_errors_carry_their_code_exactly_once(lab: Lab, server):
    put(lab.docs / "a.txt", "apple")
    async with Client(server) as client:
        payload(await client.call_tool("index_folders", {}))
        for name, arguments, code in [
            ("search_documents", {"query": "!!!"}, "INVALID_ARGUMENT"),
            ("search_documents", {"query": "x", "k": 0}, "INVALID_ARGUMENT"),
            ("search_documents", {"query": "x" * 2000}, "INVALID_ARGUMENT"),
            ("get_chunk", {"chunk_id": 999}, "CHUNK_NOT_FOUND"),
            ("get_chunk", {"chunk_id": 10**40}, "CHUNK_NOT_FOUND"),
            ("search_documents", {"query": "x", "limit": 3}, "INVALID_ARGUMENT"),
            ("index_folders", {"force": True}, "INVALID_ARGUMENT"),
            ("index_status", {"verbose": True}, "INVALID_ARGUMENT"),
        ]:
            text = error_text(await client.call_tool(name, arguments))
            assert text.startswith(f"Error executing tool {name}: {code}: ") and text.count(code) == 1
        (lab.docs / "a.txt").write_text("changed content")
        assert error_text(await client.call_tool("get_chunk", {"chunk_id": 1})).count("CHUNK_UNAVAILABLE") == 1
        lab.fail = lambda inputs: httpx2.Response(503)
        assert error_text(await client.call_tool("search_documents", {"query": "x"})).count("EMBED_SERVER_ERROR") == 1


@pytest.mark.parametrize(
    "name, arguments",
    [("search_documents", {"query": 5}), ("search_documents", {"query": "x", "k": "5"}), ("search_documents", {"query": "x", "k": True}),
     ("search_documents", {"query": "x", "k": 2.0}), ("search_documents", {}), ("get_chunk", {"chunk_id": "1"}), ("get_chunk", {"chunk_id": True}),
     ("get_chunk", {"chunk_id": 1.0}), ("get_chunk", {})],
)  # fmt: skip
async def test_arguments_are_not_coerced(lab: Lab, server, name: str, arguments: dict):
    put(lab.docs / "a.txt", "apple")
    async with Client(server) as client:
        payload(await client.call_tool("index_folders", {}))
        lab.inputs.clear()
        assert "validation error" in error_text(await client.call_tool(name, arguments)) and lab.inputs == []


async def test_status_and_lookup_work_when_ollama_is_down(lab: Lab, server):
    put(lab.docs / "a.txt", "apple")
    async with Client(server) as client:
        payload(await client.call_tool("index_folders", {}))
        chunk_id = payload(await client.call_tool("search_documents", {"query": "apple"}))["results"][0]["chunk_id"]

        def down(request):
            raise httpx2.ConnectError("refused")

        lab.fail = down
        assert payload(await client.call_tool("index_status", {}))["index"]["state"] == "ready"
        assert payload(await client.call_tool("get_chunk", {"chunk_id": chunk_id}))["text"] == "apple"
        assert error_text(await client.call_tool("search_documents", {"query": "apple"})).count("EMBED_UNAVAILABLE") == 1


async def test_each_search_checks_the_model_again_on_the_same_client(lab: Lab, server):
    put(lab.docs / "a.txt", "apple")
    async with Client(server) as client:
        payload(await client.call_tool("index_folders", {}))
        payload(await client.call_tool("search_documents", {"query": "apple"}))
        shown = lab.shown
        payload(await client.call_tool("search_documents", {"query": "apple"}))
        assert lab.shown == shown + 1
        lab.inputs.clear()
        lab.model_info = {**LOCAL_MODEL, "remote_model": "x"}
        text = error_text(await client.call_tool("search_documents", {"query": "private"}))
        assert text.count("EMBED_REMOTE_MODEL") == 1 and lab.inputs == []


async def test_the_server_answers_while_indexing_runs(lab: Lab, server):
    put(lab.docs / "a.txt", "apple")
    async with Client(server) as client:
        payload(await client.call_tool("index_folders", {}))
        put(lab.docs / "b.txt", "apple too")
        inside, release = threading.Event(), threading.Event()

        def slow(inputs):
            if inputs[0].startswith(DOC):
                inside.set()
                assert release.wait(20)

        lab.fail = slow
        results: list[dict] = []

        async def index():
            results.append(payload(await client.call_tool("index_folders", {})))

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(index)
            try:
                with anyio.fail_after(15):
                    while not inside.is_set():
                        await anyio.sleep(0.01)
                    assert payload(await client.call_tool("index_status", {}))["index"]["chunks"] == 1
                    found = payload(await client.call_tool("search_documents", {"query": "apple"}))
                    assert [r["rel"] for r in found["results"]] == ["a.txt"]
                    payload(await client.call_tool("get_chunk", {"chunk_id": found["results"][0]["chunk_id"]}))
                    assert error_text(await client.call_tool("index_folders", {})).count("INDEX_BUSY") == 1
            finally:
                release.set()
        assert results[0]["indexed"] == 1


async def test_every_tool_body_runs_off_the_event_loop(lab: Lab, server, monkeypatch):
    put(lab.docs / "a.txt", "apple")
    loop_thread = threading.get_ident()
    threads: dict[str, int] = {}
    for module, name in ((RS, "run_index"), (RS.retrieval, "index_status"), (RS.retrieval, "search_documents"), (RS.retrieval, "get_chunk")):
        real = getattr(module, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            threads[_name] = threading.get_ident()
            return _real(*args, **kwargs)

        monkeypatch.setattr(module, name, spy)
    async with Client(build_server(lab.config(), lab.embedder)) as client:
        for name, arguments in (("index_folders", {}), ("index_status", {}), ("search_documents", {"query": "apple"}), ("get_chunk", {"chunk_id": 1})):
            payload(await client.call_tool(name, arguments))
    assert len(threads) == 4 and loop_thread not in threads.values()


async def test_index_folders_reports_problems_per_file_and_bounds_the_list(lab: Lab, server):
    for i in range(RS.MAX_FAILURES_SHOWN + 5):
        put(lab.docs / f"{i:02d}.txt", f"apple {i}")
    lab.fail = lambda inputs: httpx2.Response(400)
    async with Client(server) as client:
        report = payload(await client.call_tool("index_folders", {}))
    assert report["failure_count"] == RS.MAX_FAILURES_SHOWN + 5 and len(report["failures"]) == RS.MAX_FAILURES_SHOWN
    assert report["failures"][0] == {"rel": "00.txt", "code": "EMBED_REJECTED", "message": report["failures"][0]["message"]}


async def test_index_folders_is_busy_while_another_process_indexes(lab: Lab, server):
    put(lab.docs / "a.txt", "apple")
    (lab.tmp / "data").mkdir()
    with RunLock(lock_path_for(index_path(lab.config()))).held(timeout=None):
        async with Client(server) as client:
            assert error_text(await client.call_tool("index_folders", {})).count("INDEX_BUSY") == 1


async def test_unexpected_failures_do_not_leak_details(lab: Lab, server, monkeypatch):
    def boom(*args):
        raise RuntimeError("secret internals")

    monkeypatch.setattr(RS.retrieval, "get_chunk", boom)
    async with Client(build_server(lab.config(), lab.embedder)) as client:
        assert "secret" not in error_text(await client.call_tool("get_chunk", {"chunk_id": 1}))


def test_main_reports_config_errors_on_stderr_only(tmp_path: Path, capsys):
    assert main(["--config", str(tmp_path / "missing.yaml")]) == 2
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("vaultkeeper-rag: config file not found")


# --- installed stdio --------------------------------------------------------------------------------------


class HttpOllama:
    """A fake Ollama on a real loopback port."""

    def __init__(self):
        outer = self
        self.inputs: list[str] = []
        self.delay = 0.0
        self.info: dict = LOCAL_MODEL

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if self.path == "/api/show":
                    reply = outer.info
                else:
                    outer.inputs += body["input"]
                    time.sleep(outer.delay)
                    texts = [t.removeprefix(DOC).removeprefix(QUERY) for t in body["input"]]
                    reply = {"embeddings": [concept_vector(t) for t in texts]}
                data = json.dumps(reply).encode()
                try:
                    self.send_response(200)
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> HttpOllama:
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()


def installed_script() -> str:
    found = shutil.which(SERVER_NAME)
    for name in (SERVER_NAME, f"{SERVER_NAME}.exe"):
        candidate = Path(sys.executable).parent / name
        if found is None and candidate.exists():
            found = str(candidate)
    if found is None:
        pytest.skip(f"the {SERVER_NAME} console script is not installed (run `uv sync`)")
    return found


def stdio(lab: Lab, ollama_url: str, **env: str) -> StdioServerParameters:
    yaml = put(
        lab.tmp / "cfg" / "vk.yaml",
        "allowed_roots: [../fileops]\ndb_path: ../data/vk.db\nindex_folders: [../docs]\nrag: {embedding_dimensions: 8}\n",
    )
    elsewhere = lab.tmp / "elsewhere"
    elsewhere.mkdir(exist_ok=True)
    full = {**os.environ, "VAULTKEEPER_CONFIG": str(yaml), "OLLAMA_BASE_URL": ollama_url, **env}
    full.pop("OLLAMA_EMBEDDING_MODEL", None)
    return StdioServerParameters(command=installed_script(), args=[], env=full, cwd=str(elsewhere))


async def test_all_four_tools_over_installed_stdio_from_another_directory(lab: Lab):
    put(lab.docs / "a.txt", "banana bread"), put(lab.docs / "sub" / "日本 é.md", "tcp handshake notes")
    with HttpOllama() as ollama:
        params = stdio(lab, ollama.url)
        async with Client(params) as client:
            assert {t.name for t in (await client.list_tools()).tools} == TOOL_NAMES
            assert payload(await client.call_tool("index_status", {}))["index"]["state"] == "missing"
            assert error_text(await client.call_tool("search_documents", {"query": "fruit"})).count("INDEX_NOT_FOUND") == 1
            assert not (lab.tmp / "data").exists() and ollama.inputs == []
            assert payload(await client.call_tool("index_folders", {}))["indexed"] == 2
            status = payload(await client.call_tool("index_status", {}))
            assert status["index"]["chunks"] == 2 and status["embedding"]["compatible"] is True
            (hit,) = payload(await client.call_tool("search_documents", {"query": "fruit", "k": 1}))["results"]
            assert hit["rel"] == "a.txt" and hit["keyword_rank"] is None
            (hit,) = payload(await client.call_tool("search_documents", {"query": "handshake", "k": 1}))["results"]
            assert hit["path"] == (lab.docs.resolve() / "sub" / "日本 é.md").as_posix()
            assert payload(await client.call_tool("get_chunk", {"chunk_id": hit["chunk_id"]}))["text"] == "tcp handshake notes"
            assert error_text(await client.call_tool("get_chunk", {"chunk_id": 10**6})).count("CHUNK_NOT_FOUND") == 1
            typo = error_text(await client.call_tool("search_documents", {"query": "fruit", "limit": 3}))
            assert typo.count("INVALID_ARGUMENT") == 1 and "'limit'" in typo
            (lab.docs / "a.txt").write_text("changed afterwards")
            gone = payload(await client.call_tool("search_documents", {"query": "fruit"}))
            assert "a.txt" not in [r["rel"] for r in gone["results"]] and gone["filtered"] == {"changed": 1}
    # a new process, with Ollama gone: status and lookup still work
    async with Client(params) as client:
        assert payload(await client.call_tool("index_status", {}))["index"]["chunks"] == 2
        assert payload(await client.call_tool("get_chunk", {"chunk_id": hit["chunk_id"]}))["text"] == "tcp handshake notes"
        assert "EMBED_UNAVAILABLE" in error_text(await client.call_tool("search_documents", {"query": "fruit"}))
    assert sorted(p.name for p in (lab.tmp / "elsewhere").iterdir()) == []
    assert not (lab.tmp / "data" / "vk.db").exists()


async def test_stdio_client_can_leave_during_a_long_indexing_run(lab: Lab):
    put(lab.docs / "a.txt", "apple")
    with HttpOllama() as ollama:
        params = stdio(lab, ollama.url)
        ollama.delay = 30.0
        start = time.monotonic()
        async with Client(params) as client:
            with anyio.move_on_after(60) as scope:
                async with anyio.create_task_group() as tasks:
                    tasks.start_soon(client.call_tool, "index_folders", {})
                    while not ollama.inputs:
                        await anyio.sleep(0.05)
                    assert payload(await client.call_tool("index_status", {}))["index"]["state"] == "ready"
                    tasks.cancel_scope.cancel()
            assert not scope.cancelled_caught
        assert time.monotonic() - start < 20
        ollama.delay = 0.0
        async with Client(params) as client:  # the lock died with the process, and nothing was half-written
            assert payload(await client.call_tool("index_folders", {}))["indexed"] == 1


def test_the_process_exits_by_itself_when_its_client_leaves_during_a_run(lab: Lab):
    """Without an MCP client library, which would kill a server that lingers."""
    put(lab.docs / "a.txt", "apple")
    with HttpOllama() as ollama:
        ollama.delay = 30.0
        params = stdio(lab, ollama.url)
        process = subprocess.Popen(
            [params.command], env=params.env, cwd=params.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        try:

            def send(**message):
                process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
                process.stdin.flush()

            info = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
            send(id=1, method="initialize", params=info)
            assert json.loads(process.stdout.readline())["id"] == 1
            send(method="notifications/initialized")
            send(id=2, method="tools/call", params={"name": "index_folders", "arguments": {}})
            deadline = time.monotonic() + 20
            while not ollama.inputs and time.monotonic() < deadline:
                time.sleep(0.05)
            assert ollama.inputs
            process.stdin.close()
            assert process.wait(10) == 0
            assert "HTTP Request" not in process.stderr.read()  # nothing but problems is logged
        finally:
            process.kill()
            process.wait()
            process.stdout.close()
            process.stderr.close()


# --- reports must survive JSON-RPC as UTF-8 ------------------------------------------------------------


def module_stdio(lab: Lab, ollama_url: str, code: str | None = None) -> StdioServerParameters:
    """The server module over real stdio (`python -m`, or `python -c` with a patch first), so these tests
    also run where the console script is not installed."""
    params = stdio(lab, ollama_url) if shutil.which(SERVER_NAME) else None
    yaml = lab.tmp / "cfg" / "vk.yaml"
    if params is None:
        put(yaml, "allowed_roots: [../fileops]\ndb_path: ../data/vk.db\nindex_folders: [../docs]\nrag: {embedding_dimensions: 8}\n")
        (lab.tmp / "elsewhere").mkdir(exist_ok=True)
    env = {**os.environ, "VAULTKEEPER_CONFIG": str(yaml), "OLLAMA_BASE_URL": ollama_url}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path(__file__).parent), *sys.path]))
    env.pop("OLLAMA_EMBEDDING_MODEL", None)
    args = ["-m", "vaultkeeper.rag.server"] if code is None else ["-c", code]
    return StdioServerParameters(command=sys.executable, args=args, env=env, cwd=str(lab.tmp / "elsewhere"))


@pytest.mark.skipif(os.name == "nt", reason="Windows file names are always valid Unicode")
async def test_a_file_name_that_is_not_unicode_is_reported_over_stdio(lab: Lab):
    put(lab.docs / "good 日本 é.txt", "banana bread")
    (lab.docs / os.fsdecode(b"bad \xff\xfe name.txt")).write_bytes(b"apple")
    with HttpOllama() as ollama:
        async with Client(module_stdio(lab, ollama.url)) as client:
            report = payload(await client.call_tool("index_folders", {}))
            assert (report["indexed"], report["failure_count"], report["discovered"]) == (1, 1, 2)
            (failure,) = report["failures"]
            assert failure["code"] == "PATH_NOT_STORABLE" and failure["rel"] == "bad \\udcff\\udcfe name.txt"
            status = payload(await client.call_tool("index_status", {}))
            assert status["index"]["sources"] == 1 and status["index"]["chunks"] == 1
            (hit,) = payload(await client.call_tool("search_documents", {"query": "fruit", "k": 1}))["results"]
            assert hit["rel"] == "good 日本 é.txt"


SYNTHETIC = """
import sys
from vaultkeeper.common.errors import VaultError
from vaultkeeper.rag import server
from vaultkeeper.rag.indexer import Failure, IndexReport

BAD = "bad\\udcff/日本 é\\ud800.txt"
if sys.argv[1] == "report":
    failure = Failure(BAD, "PATH_NOT_STORABLE", "the path " + BAD + " is not valid Unicode")
    report = IndexReport(
        discovered=3, complete=True, stopped_by=None, unchanged=1, refreshed=0, indexed=1, without_text=0,
        chunks_embedded=2, failures=(failure,), aborted=None, not_processed=0, pruned=True, removed=0,
    )
    server.run_index = lambda config, embedder: report
else:
    def fail(config, embedder):
        raise VaultError("SOURCE_CHANGED", "'" + BAD + "' changed")
    server.run_index = fail
server.main([])
"""


async def test_a_synthetic_failure_with_lone_surrogates_is_reported_over_stdio(lab: Lab):
    """Equivalent coverage on Windows, where such a name can't be created."""
    with HttpOllama() as ollama:
        params = module_stdio(lab, ollama.url, SYNTHETIC)
        async with Client(StdioServerParameters(**{**params.model_dump(), "args": [*params.args, "report"]})) as client:
            report = payload(await client.call_tool("index_folders", {}))
            assert {k: report[k] for k in ("discovered", "unchanged", "indexed", "chunks_embedded", "failure_count")} == {
                "discovered": 3, "unchanged": 1, "indexed": 1, "chunks_embedded": 2, "failure_count": 1,
            }  # fmt: skip
            assert report["failures"] == [
                {
                    "rel": "bad\\udcff/日本 é\\ud800.txt",
                    "code": "PATH_NOT_STORABLE",
                    "message": "the path bad\\udcff/日本 é\\ud800.txt is not valid Unicode",
                }
            ]
            assert payload(await client.call_tool("index_status", {}))["index"]["state"] == "missing"
        async with Client(StdioServerParameters(**{**params.model_dump(), "args": [*params.args, "error"]})) as client:
            text = error_text(await client.call_tool("index_folders", {}))
            assert text.count("SOURCE_CHANGED") == 1 and "'bad\\udcff/日本 é\\ud800.txt' changed" in text
            assert payload(await client.call_tool("index_status", {}))["enabled"] is True


@pytest.mark.parametrize(
    "value, shown",
    [
        ("plain", "plain"),
        ("日本 é 😀 \u2028 \\udcff", "日本 é 😀 \u2028 \\udcff"),  # valid text, a real backslash included, is kept as written
        ("a\udcffb", "a\\udcffb"),
        ("\ud800\udfff", "\\ud800\\udfff"),  # two lone halves, even in pair order: Python strings never pair them
        ({"k\udc80": ["x\udc81", 1, None, True, 2.5]}, {"k\\udc80": ["x\\udc81", 1, None, True, 2.5]}),
    ],
)
def test_storable_text(value, shown):
    result = RS.storable(value)
    assert result == shown
    json.dumps(result, ensure_ascii=False).encode("utf-8")
