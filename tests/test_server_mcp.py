"""MCP tests for the File Ops server, through the real MCP client.

In-process: mcp.Client(server) speaks the actual protocol to an MCPServer instance.
Transport: one smoke test launches the INSTALLED `vaultkeeper-fileops` console script over stdio.
All fixtures live under tmp_path; the real sandbox is never read.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

mcp = pytest.importorskip("mcp", reason="the MCP SDK is not installed in this environment")

from mcp import Client, StdioServerParameters  # noqa: E402

from vaultkeeper.common.config import Config, Limits  # noqa: E402
from vaultkeeper.fileops.readonly import ReadOnlyOps  # noqa: E402
from vaultkeeper.fileops.server import SERVER_NAME, build_server  # noqa: E402

pytestmark = pytest.mark.anyio

READ_ONLY_TOOLS = {"list_directory", "get_file_info", "search_files", "read_text_file", "list_history"}
TOOL_NAMES = READ_ONLY_TOOLS | {"propose_batch", "execute_batch", "undo_batch"}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "sandbox"
    (root / "Docs").mkdir(parents=True)
    (root / "Docs" / "report.pdf").write_bytes(b"p" * 100)
    (root / "Docs" / "notes.txt").write_text("hello notes, this is longer than ten chars", encoding="utf-8")
    (root / "Photos").mkdir()
    (root / "Photos" / "IMG_1.jpg").write_bytes(b"j" * 1000)
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.txt").write_text("secret", encoding="utf-8")
    return root


@pytest.fixture
def config(root: Path, tmp_path: Path) -> Config:
    return Config(
        config_path=tmp_path / "config.yaml",
        allowed_roots=(root.resolve(),),
        db_path=tmp_path / "data" / "vk.db",
        limits=Limits(read_default_chars=10, read_max_chars=20),
    )


@pytest.fixture
def ops(config: Config) -> ReadOnlyOps:
    return ReadOnlyOps(config)


@pytest.fixture
def server(config: Config, ops: ReadOnlyOps):
    return build_server(config, ops)


def payload(result) -> dict[str, Any]:
    """The structured result, checked against the JSON text block the SDK also sends."""
    assert result.is_error is False, [getattr(c, "text", c) for c in result.content]
    assert json.loads(result.content[0].text) == result.structured_content
    return result.structured_content


def error_text(result) -> str:
    assert result.is_error is True
    assert result.structured_content is None
    return " ".join(c.text for c in result.content)


# --- discovery -----------------------------------------------------------------------------------


async def test_lists_all_eight_tools(server):
    async with Client(server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == TOOL_NAMES
    for name in READ_ONLY_TOOLS:
        assert tools[name].annotations.read_only_hint is True and tools[name].annotations.destructive_hint is False
        if name != "list_history":  # the file tools tell the model to reuse absolute paths
            assert "path" in tools[name].description
    propose = tools["propose_batch"].annotations
    # it records a batch (not read-only, not idempotent) but changes no file (not destructive)
    assert propose.read_only_hint is False and propose.destructive_hint is False and propose.idempotent_hint is False
    assert "WITHOUT executing" in tools["propose_batch"].description
    execute = tools["execute_batch"]
    # THE mutation: clients must treat it as destructive and get the user's approval first
    assert execute.annotations.read_only_hint is False and execute.annotations.destructive_hint is True
    assert execute.annotations.idempotent_hint is False and "approved" in execute.description
    assert execute.input_schema["required"] == ["batch_id"] and execute.input_schema["additionalProperties"] is False


async def test_input_schemas_preserve_names_types_and_defaults(server):
    async with Client(server) as client:
        schemas = {t.name: t.input_schema for t in (await client.list_tools()).tools}

    listing = schemas["list_directory"]
    assert set(listing["properties"]) == {"path"}
    assert listing["properties"]["path"]["type"] == "string" and listing["properties"]["path"]["default"] == ""
    assert not listing.get("required")

    assert schemas["get_file_info"]["required"] == ["path"]

    search = schemas["search_files"]
    assert list(search["properties"]) == [
        "query", "path", "extensions", "modified_after", "modified_before", "min_size", "max_size"
    ]
    assert search["properties"]["query"]["default"] == ""
    assert not search.get("required")
    assert {"type": "integer"} in search["properties"]["min_size"]["anyOf"]
    assert {"items": {"type": "string"}, "type": "array"} in search["properties"]["extensions"]["anyOf"]

    read = schemas["read_text_file"]
    assert read["required"] == ["path"]
    assert {"type": "integer"} in read["properties"]["max_chars"]["anyOf"]
    assert read["properties"]["max_chars"]["default"] is None


# --- payloads match ReadOnlyOps exactly ------------------------------------------------------------


async def test_list_directory_with_omitted_path(server, ops):
    async with Client(server) as client:
        result = payload(await client.call_tool("list_directory", {}))
    assert result == ops.list_directory()
    assert [e["name"] for e in result["entries"]] == ["Docs", "Photos"]


async def test_get_file_info_reusing_an_absolute_path(server, ops):
    async with Client(server) as client:
        listing = payload(await client.call_tool("list_directory", {"path": "Docs"}))
        report = next(e for e in listing["entries"] if e["name"] == "report.pdf")
        info = payload(await client.call_tool("get_file_info", {"path": report["path"]}))
    assert info == report == ops.get_file_info("Docs/report.pdf")


async def test_filtered_search(server, ops):
    args = {"query": "", "extensions": ["pdf", "jpg"], "min_size": 100, "max_size": 1000}
    async with Client(server) as client:
        result = payload(await client.call_tool("search_files", args))
    assert result == ops.search_files(**args)
    assert [m["rel"] for m in result["matches"]] == ["Docs/report.pdf", "Photos/IMG_1.jpg"]
    assert result["complete"] is True and result["stopped_by"] is None


async def test_truncated_read_with_default_and_clamped_limits(server, ops):
    async with Client(server) as client:
        default = payload(await client.call_tool("read_text_file", {"path": "Docs/notes.txt"}))
        clamped = payload(await client.call_tool("read_text_file", {"path": "Docs/notes.txt", "max_chars": 1000}))
    assert default == ops.read_text_file("Docs/notes.txt")
    assert default["chars"] == 10 and default["truncated"] is True and default["max_chars"] == 10
    assert clamped == ops.read_text_file("Docs/notes.txt", 1000)
    assert clamped["max_chars"] == 20 and clamped["truncated"] is True


# --- errors --------------------------------------------------------------------------------------


async def test_rejected_path_is_a_tool_error_with_the_code_once(server):
    async with Client(server) as client:
        text = error_text(await client.call_tool("read_text_file", {"path": "../outside/secret.txt"}))
    assert text.count("PATH_OUTSIDE_ROOTS") == 1
    assert "outside the allowed folders" in text
    assert "secret" not in text.replace("secret.txt", "")  # no file content leaks into the error


@pytest.mark.parametrize(
    "tool, args, code",
    [
        ("list_directory", {"path": "Docs/report.pdf"}, "NOT_A_DIRECTORY"),
        ("get_file_info", {"path": "Docs/missing.txt"}, "NOT_FOUND"),
        ("search_files", {"min_size": 10, "max_size": 5}, "INVALID_ARGUMENT"),
        ("read_text_file", {"path": "Docs"}, "NOT_A_FILE"),
        ("get_file_info", {"path": "Docs/a?b"}, "PATH_INVALID"),
    ],
)
async def test_every_anticipated_failure_maps_to_a_coded_tool_error(server, tool, args, code):
    async with Client(server) as client:
        text = error_text(await client.call_tool(tool, args))
    assert text.count(code) == 1
    assert f"{code}: " in text


@pytest.mark.parametrize(
    "tool, args",
    [
        ("read_text_file", {"path": "Docs/notes.txt", "max_chars": "5"}),
        ("read_text_file", {"path": "Docs/notes.txt", "max_chars": True}),
        ("read_text_file", {"path": "Docs/notes.txt", "max_chars": 2.0}),
        ("search_files", {"min_size": "10"}),
        ("search_files", {"extensions": "pdf"}),
        ("get_file_info", {"path": 5}),
        ("get_file_info", {}),
    ],
)
async def test_arguments_are_validated_strictly_not_coerced(server, tool, args):
    async with Client(server) as client:
        result = await client.call_tool(tool, args)
    assert result.is_error is True  # "5", True and 2.0 are NOT silently turned into ints


# --- unknown argument names ------------------------------------------------------------------------


def spy_on(monkeypatch, ops: ReadOnlyOps, method: str) -> list:
    """Record every call that actually reaches ReadOnlyOps.<method>."""
    calls: list = []
    real = getattr(ops, method)

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(ops, method, spy)
    return calls


async def test_advertised_schemas_forbid_unknown_arguments(server):
    async with Client(server) as client:
        schemas = {t.name: t.input_schema for t in (await client.list_tools()).tools}
    assert set(schemas) == TOOL_NAMES
    assert all(schema["additionalProperties"] is False for schema in schemas.values())


async def test_misspelled_search_filter_is_rejected_before_the_search_runs(server, ops, monkeypatch):
    calls = spy_on(monkeypatch, ops, "search_files")
    async with Client(server) as client:
        text = error_text(await client.call_tool("search_files", {"query": "", "min_szie": 42}))
    assert calls == []  # ReadOnlyOps.search_files was never called
    assert text.count("INVALID_ARGUMENT") == 1
    assert "'min_szie'" in text and "min_size" in text  # names the typo and the real argument


async def test_misspelled_optional_path_is_rejected_not_defaulted(server, ops, monkeypatch):
    calls = spy_on(monkeypatch, ops, "list_directory")
    async with Client(server) as client:
        text = error_text(await client.call_tool("list_directory", {"pth": "Docs"}))
    assert calls == []  # it did NOT silently list the root instead of Docs
    assert text.count("INVALID_ARGUMENT") == 1 and "'pth'" in text


@pytest.mark.parametrize(
    "tool, args",
    [
        ("get_file_info", {"path": "Docs/report.pdf", "follow": True}),
        ("read_text_file", {"path": "Docs/notes.txt", "maxChars": 5}),
        ("search_files", {"extension": ["pdf"]}),
    ],
)
async def test_unknown_argument_on_every_tool(server, ops, monkeypatch, tool, args):
    calls = spy_on(monkeypatch, ops, tool)
    async with Client(server) as client:
        result = await client.call_tool(tool, args)
    assert result.is_error is True and calls == []


async def test_omitted_optional_arguments_still_use_defaults(server, ops, monkeypatch):
    search_calls = spy_on(monkeypatch, ops, "search_files")
    read_calls = spy_on(monkeypatch, ops, "read_text_file")
    async with Client(server) as client:
        search = payload(await client.call_tool("search_files", {}))
        read = payload(await client.call_tool("read_text_file", {"path": "Docs/notes.txt"}))
    assert search_calls == [(("",), {"path": None, "extensions": None, "modified_after": None,
                                     "modified_before": None, "min_size": None, "max_size": None})]
    assert read_calls == [(("Docs/notes.txt", None), {})]
    assert search["returned"] > 0 and read["max_chars"] == 10  # read_default_chars


async def test_unexpected_exceptions_are_left_to_the_sdk(config, ops, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("internal detail that must not leak")

    monkeypatch.setattr(ops, "get_file_info", boom)
    async with Client(build_server(config, ops)) as client:
        text = error_text(await client.call_tool("get_file_info", {"path": "Docs/report.pdf"}))
    assert "internal detail" not in text
    assert "get_file_info" in text


# --- stdio transport: the installed console script ----------------------------------------------------


def _installed_script() -> str | None:
    found = shutil.which(SERVER_NAME)
    if found:
        return found
    scripts = Path(sys.executable).parent
    for name in (SERVER_NAME, f"{SERVER_NAME}.exe"):
        if (scripts / name).exists():
            return str(scripts / name)
    return None


async def test_stdio_console_script_from_another_working_directory(root: Path, tmp_path: Path):
    script = _installed_script()
    if script is None:
        pytest.skip(f"the {SERVER_NAME} console script is not installed (run `uv sync`)")
    config_file = tmp_path / "cfg" / "vk.yaml"
    config_file.parent.mkdir()
    config_file.write_text(
        f"allowed_roots:\n  - '{root.resolve()}'\ndb_path: '{(tmp_path / 'data' / 'vk.db').resolve()}'\n",
        encoding="utf-8",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    env = {**os.environ, "VAULTKEEPER_CONFIG": str(config_file)}
    params = StdioServerParameters(command=script, args=[], env=env, cwd=str(elsewhere))

    async with Client(params) as client:  # initialize happens on entry
        names = {t.name for t in (await client.list_tools()).tools}
        listing = payload(await client.call_tool("list_directory", {}))
        error = error_text(await client.call_tool("get_file_info", {"path": "../outside/secret.txt"}))
        typo = error_text(await client.call_tool("search_files", {"min_szie": 42}))
    # leaving the context shut the server down; reaching this line means it did so cleanly

    assert names == TOOL_NAMES
    assert typo.count("INVALID_ARGUMENT") == 1 and "'min_szie'" in typo  # enforced over stdio too
    assert listing["path"] == root.resolve().as_posix()  # the temp config, not the real sandbox
    assert [e["name"] for e in listing["entries"]] == ["Docs", "Photos"]
    assert error.count("PATH_OUTSIDE_ROOTS") == 1


# --- propose_batch -----------------------------------------------------------------------------------


def tree(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


async def test_propose_batch_schema_advertises_the_operation_shape(server, config):
    async with Client(server) as client:
        schema = {t.name: t.input_schema for t in (await client.list_tools()).tools}["propose_batch"]
    assert schema["required"] == ["operations"] and schema["additionalProperties"] is False
    operations = schema["properties"]["operations"]
    assert operations["type"] == "array" and operations["minItems"] == 1
    assert operations["maxItems"] == config.limits.max_ops_per_batch
    item = operations["items"]
    assert item["additionalProperties"] is False and item["required"] == ["op"]
    assert set(item["properties"]) == {"op", "src", "dst"}
    assert item["properties"]["op"]["enum"] == ["mkdir", "move", "rename", "trash"]


async def test_server_start_and_read_only_calls_create_no_database(server, config):
    async with Client(server) as client:
        await client.list_tools()
        payload(await client.call_tool("list_directory", {}))
        payload(await client.call_tool("search_files", {"query": "notes"}))
        error_text(await client.call_tool("get_file_info", {"path": "missing"}))
    assert not config.db_path.exists() and not config.db_path.parent.exists()


async def test_successful_proposal_over_a_real_client(server, config, root: Path):
    before = tree(root)
    operations = [
        {"op": "mkdir", "dst": "Archive"},
        {"op": "move", "src": "Docs/report.pdf", "dst": "Archive"},
        {"op": "trash", "src": "Photos/IMG_1.jpg"},
    ]
    async with Client(server) as client:
        result = payload(await client.call_tool("propose_batch", {"operations": operations}))
    batch_id = result["batch_id"]
    assert result["state"] == "proposed" and result["summary"] == "1 mkdir, 1 move, 1 trash"
    assert [(o["seq"], o["op"], o["dst_rel"]) for o in result["operations"]] == [
        (1, "mkdir", "Archive"),
        (2, "move", "Archive/report.pdf"),
        (3, "trash", f".vaultkeeper_trash/{batch_id}/3/IMG_1.jpg"),
    ]
    assert "MOVE   Docs/report.pdf -> Archive/report.pdf" in result["preview"]
    assert tree(root) == before  # proposing changed nothing on disk

    from vaultkeeper.fileops.txlog import TransactionLog

    assert config.db_path.exists()  # the first valid proposal opened the log
    with TransactionLog.open(config.db_path, create=False) as log:
        stored = log.get_batch(batch_id)
    assert stored is not None and [o.dst for o in stored.operations] == [o["dst"] for o in result["operations"]]


async def test_rejected_proposal_over_a_real_client(server, config, root: Path):
    before = tree(root)
    operations = [
        {"op": "move", "src": "Docs/report.pdf", "dst": "Photos"},
        {"op": "move", "src": "Docs/notes.txt", "dst": "../outside"},
        {"op": "trash", "src": "Docs/report.pdf"},
        {"op": "trash", "src": "Photos/IMG_1.jpg", "dst": "Docs"},
    ]
    async with Client(server) as client:
        text = error_text(await client.call_tool("propose_batch", {"operations": operations}))
    assert text.count("BATCH_REJECTED") == 1 and "3 of 4 operation(s) are invalid; nothing was stored" in text
    assert "op 2 (move): PATH_OUTSIDE_ROOTS" in text
    assert "op 3 (trash): BATCH_CONFLICT" in text
    assert "op 4 (trash): INVALID_OPERATION" in text
    assert tree(root) == before
    assert not config.db_path.exists()  # rejected before the log was ever opened


@pytest.mark.parametrize(
    "args",
    [
        {"operations": "mkdir New"},
        {"operations": [{"op": "mkdir", "dst": "New"}], "dry_run": True},
        {},
    ],
)
async def test_propose_batch_arguments_are_strict(server, config, args):
    async with Client(server) as client:
        result = await client.call_tool("propose_batch", args)
    assert result.is_error is True
    assert not config.db_path.exists()


# --- execute_batch -----------------------------------------------------------------------------------


async def test_execution_over_a_real_client(server, config, root: Path):
    operations = [{"op": "mkdir", "dst": "Archive"}, {"op": "move", "src": "Docs/report.pdf", "dst": "Archive"}]
    async with Client(server) as client:
        batch_id = payload(await client.call_tool("propose_batch", {"operations": operations}))["batch_id"]
        result = payload(await client.call_tool("execute_batch", {"batch_id": batch_id}))
        again = error_text(await client.call_tool("execute_batch", {"batch_id": batch_id}))
    assert result["state"] == "done" and result["executed"] == [1, 2]
    assert (root / "Archive" / "report.pdf").read_bytes() == b"p" * 100 and not (root / "Docs" / "report.pdf").exists()
    assert again.count("BATCH_STATE") == 1 and "is done" in again


async def test_rejected_execution_over_a_real_client(server, config, root: Path):
    async with Client(server) as client:
        unknown = error_text(await client.call_tool("execute_batch", {"batch_id": "20260101-000000-abcd"}))
        assert not config.db_path.exists()  # executing an unknown batch never creates the log
        batch_id = payload(
            await client.call_tool("propose_batch", {"operations": [{"op": "trash", "src": "Docs/notes.txt"}]})
        )["batch_id"]
        before = tree(root)
        (root / "Docs" / "notes.txt").write_text("edited after the proposal", encoding="utf-8")
        stale = error_text(await client.call_tool("execute_batch", {"batch_id": batch_id}))
        typo = error_text(await client.call_tool("execute_batch", {"batch_id": batch_id, "force": True}))
    assert unknown.count("BATCH_NOT_FOUND") == 1
    assert stale.count("BATCH_STALE") == 1 and "SOURCE_CHANGED" in stale and "nothing was changed" in stale
    assert tree(root) == before  # nothing moved; the edited file stays where it was
    assert typo.count("INVALID_ARGUMENT") == 1 and "'force'" in typo


# --- undo_batch and list_history -------------------------------------------------------------------


async def test_history_on_a_fresh_server_is_empty_and_creates_no_database(server, config):
    async with Client(server) as client:
        history = payload(await client.call_tool("list_history", {}))
        bad = error_text(await client.call_tool("list_history", {"limit": 0}))
    assert history == {"batches": [], "limit": 10}
    assert bad.count("INVALID_ARGUMENT") == 1
    assert not config.db_path.exists() and not config.db_path.parent.exists()


async def test_undo_and_history_over_a_real_client(server, config, root: Path):
    before = tree(root)
    operations = [
        {"op": "mkdir", "dst": "Archive"},
        {"op": "move", "src": "Docs/report.pdf", "dst": "Archive"},
        {"op": "trash", "src": "Photos/IMG_1.jpg"},
    ]
    async with Client(server) as client:
        batch_id = payload(await client.call_tool("propose_batch", {"operations": operations}))["batch_id"]
        payload(await client.call_tool("execute_batch", {"batch_id": batch_id}))
        executed = tree(root)
        preview = payload(await client.call_tool("undo_batch", {"batch_id": batch_id, "dry_run": True}))
        assert tree(root) == executed  # the dry run changed nothing
        undone = payload(await client.call_tool("undo_batch", {"batch_id": batch_id}))
        again = error_text(await client.call_tool("undo_batch", {"batch_id": batch_id}))
        history = payload(await client.call_tool("list_history", {"limit": 5}))
        strict = await client.call_tool("undo_batch", {"batch_id": batch_id, "dry_run": "yes"})
    assert preview["dry_run"] is True and preview["state"] == "undone" and preview["undone"] == [3, 2, 1]
    assert undone["state"] == "undone" and undone["undone"] == preview["undone"] and undone["skipped"] == []
    assert again.count("BATCH_STATE") == 1
    assert [t for t in tree(root) if not t.startswith(".vaultkeeper_trash")] == [
        t for t in before if not t.startswith(".vaultkeeper_trash")
    ]
    assert [(b["batch_id"], b["state"]) for b in history["batches"]] == [(batch_id, "undone")]
    assert strict.is_error is True  # "yes" is not coerced to a bool


# --- Step 11: the complete workflow across the installed server's stdio boundary -------------------


def snapshot(folder: Path) -> dict[str, bytes | None]:
    """Every entry (exact names) with file contents; None for folders."""
    return {
        p.relative_to(folder).as_posix(): (None if p.is_dir() else p.read_bytes())
        for p in sorted(folder.rglob("*"))
    }


async def test_stdio_complete_workflow_and_history_across_restarts(root: Path, tmp_path: Path):
    script = _installed_script()
    if script is None:
        pytest.skip(f"the {SERVER_NAME} console script is not installed (run `uv sync`)")
    db = (tmp_path / "data" / "vk.db").resolve()
    config_file = tmp_path / "cfg" / "vk.yaml"
    config_file.parent.mkdir()
    config_file.write_text(f"allowed_roots:\n  - '{root.resolve()}'\ndb_path: '{db}'\n", encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    params = StdioServerParameters(
        command=script, args=["--config", str(config_file)], env=dict(os.environ), cwd=str(elsewhere)
    )
    original = snapshot(root)

    async with Client(params) as client:
        # discovery: all eight tools, and which of them may change files or the log
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == TOOL_NAMES and len(tools) == 8
        assert "recover_batch" not in tools  # Python-only by design (D16)
        for name in READ_ONLY_TOOLS:
            assert tools[name].annotations.read_only_hint is True, name
            assert tools[name].annotations.destructive_hint is False, name
        assert tools["propose_batch"].annotations.read_only_hint is False  # writes the log...
        assert tools["propose_batch"].annotations.destructive_hint is False  # ...but never a file
        for name in ("execute_batch", "undo_batch"):
            assert tools[name].annotations.destructive_hint is True, name
        assert all(t.input_schema.get("additionalProperties") is False for t in tools.values())

        # inspect the fixture; nothing has created a database yet
        listing = payload(await client.call_tool("list_directory", {}))
        assert [e["name"] for e in listing["entries"]] == ["Docs", "Photos"]
        docs = next(e["path"] for e in listing["entries"] if e["name"] == "Docs")
        assert payload(await client.call_tool("list_history", {}))["batches"] == []
        assert not db.exists()

        # a rejected proposal is a coded error and stores nothing
        rejected = error_text(await client.call_tool(
            "propose_batch", {"operations": [{"op": "move", "src": f"{docs}/report.pdf", "dst": "../outside"}]}
        ))
        assert rejected.count("BATCH_REJECTED") == 1 and "PATH_OUTSIDE_ROOTS" in rejected
        assert not db.exists()

        # propose an ordered mkdir-then-move batch (reusing the absolute path from the listing)
        operations = [{"op": "mkdir", "dst": "Archive"}, {"op": "move", "src": f"{docs}/report.pdf", "dst": "Archive"}]
        proposal = payload(await client.call_tool("propose_batch", {"operations": operations}))
        batch_id = proposal["batch_id"]
        assert [(o["seq"], o["op"], o["dst_rel"]) for o in proposal["operations"]] == [
            (1, "mkdir", "Archive"), (2, "move", "Archive/report.pdf"),
        ]
        assert snapshot(root) == original  # the proposal touched nothing
        assert db.exists()  # ...but it was recorded

        # strict inputs and state errors before execution. 123 must fail ARGUMENT VALIDATION: if it were
        # coerced to "123" the tool would run and answer BATCH_NOT_FOUND instead.
        numeric = error_text(await client.call_tool("execute_batch", {"batch_id": 123}))
        assert "validation error" in numeric and "batch_id" in numeric
        assert "BATCH_NOT_FOUND" not in numeric and "BATCH_STATE" not in numeric
        typo = error_text(await client.call_tool("execute_batch", {"batch_id": batch_id, "force": True}))
        assert typo.count("INVALID_ARGUMENT") == 1 and "'force'" in typo
        assert error_text(await client.call_tool("undo_batch", {"batch_id": batch_id})).count("BATCH_STATE") == 1
        missing = error_text(await client.call_tool("execute_batch", {"batch_id": "20260101-000000-abcd"}))
        assert missing.count("BATCH_NOT_FOUND") == 1
        assert snapshot(root) == original

        # explicit execution
        executed = payload(await client.call_tool("execute_batch", {"batch_id": batch_id}))
        assert executed["state"] == "done" and executed["executed"] == [1, 2]
        after = snapshot(root)
        assert after["Archive/report.pdf"] == b"p" * 100 and "Docs/report.pdf" not in after
        assert error_text(await client.call_tool("execute_batch", {"batch_id": batch_id})).count("BATCH_STATE") == 1
        history = payload(await client.call_tool("list_history", {"limit": 5}))["batches"]
        assert [(b["batch_id"], b["state"], b["summary"]) for b in history] == [(batch_id, "done", "1 mkdir, 1 move")]

        # dry_run: "yes" on an EXECUTED batch: a coerced real undo would succeed here and move files,
        # so this proves it is rejected by validation before the tool runs
        yes = error_text(await client.call_tool("undo_batch", {"batch_id": batch_id, "dry_run": "yes"}))
        assert "validation error" in yes and "dry_run" in yes
        assert snapshot(root) == after  # no undo happened
        assert payload(await client.call_tool("list_history", {"limit": 5}))["batches"] == history  # still done

        # preview the undo: it predicts everything and changes nothing
        preview = payload(await client.call_tool("undo_batch", {"batch_id": batch_id, "dry_run": True}))
        assert preview["dry_run"] is True and preview["state"] == "undone" and preview["undone"] == [2, 1]
        assert snapshot(root) == after
        assert payload(await client.call_tool("list_history", {}))["batches"][0]["state"] == "done"

        # undo for real: the original tree is back
        undone = payload(await client.call_tool("undo_batch", {"batch_id": batch_id}))
        assert undone["state"] == "undone" and undone["undone"] == preview["undone"] and undone["skipped"] == []
        assert snapshot(root) == original
        final = payload(await client.call_tool("list_history", {}))["batches"]
        assert [(b["batch_id"], b["state"]) for b in final] == [(batch_id, "undone")]
        assert final[0]["executed_at"] and final[0]["undone_at"]

    # a second client session = a new server process: the history is durable
    async with Client(params) as client:
        again = payload(await client.call_tool("list_history", {}))["batches"]
        assert again == final
        assert error_text(await client.call_tool("undo_batch", {"batch_id": batch_id})).count("BATCH_STATE") == 1
    assert snapshot(root) == original
