"""Step 13: the CLI agent (D19). Scripted LLM responses and scripted keyboard input; the File Ops
server runs in-process over the real MCP protocol, and one test runs the whole flow over real stdio.
Every fixture lives under tmp_path, every credential is fake, and no provider is ever contacted.
"""

from __future__ import annotations

import copy
import io
import json
import os
import re
import sys
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("mcp", reason="the MCP SDK is not installed in this environment")
pytest.importorskip("openai", reason="the OpenAI SDK is not installed in this environment")

import httpx2  # noqa: E402
from mcp import Client  # noqa: E402
from mcp.client.stdio import get_default_environment  # noqa: E402
from rich.console import Console, Group  # noqa: E402
from rich.text import Text  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from vaultkeeper.agent import cli, preview  # noqa: E402
from vaultkeeper.agent.llm import ChatResult, LLMClient, LLMUnavailable, ProviderFailure, ToolCall  # noqa: E402
from vaultkeeper.agent.loop import Agent, fit, parse_arguments  # noqa: E402
from vaultkeeper.agent.session import FileOps, clean_schema, server_parameters  # noqa: E402
from vaultkeeper.common.config import AgentSettings, Config, LLMSettings, load_config  # noqa: E402
from vaultkeeper.fileops.server import build_server  # noqa: E402

pytestmark = pytest.mark.anyio

BATCH_RE = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")
FAKE_KEY = "gsk-FAKE-agent-test-0001"
FAKE_ENV = {
    "LLM_PROVIDER": "groq",
    "LLM_FALLBACK": "",
    "GROQ_BASE_URL": "https://groq.test/openai/v1",
    "GROQ_API_KEY": FAKE_KEY,
    "GROQ_MODEL": "fake-model",
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


# --- fixtures -------------------------------------------------------------------------------------------


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "sandbox"
    (root / "Docs").mkdir(parents=True)
    (root / "Docs" / "report.pdf").write_bytes(b"p" * 100)
    (root / "Docs" / "notes.txt").write_text("n" * 5000, encoding="utf-8")
    (root / "Photos").mkdir()
    (root / "Photos" / "IMG_1.jpg").write_bytes(b"j" * 1000)
    return root.resolve()


def make_config(root: Path, tmp_path: Path, **agent: int) -> Config:
    return Config(
        config_path=tmp_path / "config.yaml",
        allowed_roots=(root,),
        db_path=tmp_path / "data" / "vk.db",
        agent=AgentSettings(**agent),
    )


@pytest.fixture
def config(root: Path, tmp_path: Path) -> Config:
    return make_config(root, tmp_path)


def snapshot(folder: Path) -> dict[str, bytes | None]:
    return {p.relative_to(folder).as_posix(): (p.read_bytes() if p.is_file() else None) for p in sorted(folder.rglob("*"))}


def user_tree(folder: Path) -> dict[str, bytes | None]:
    """The tree without VaultKeeper's (empty, kept) trash folder."""
    return {k: v for k, v in snapshot(folder).items() if not k.startswith(".vaultkeeper_trash")}


# --- scripted model, keyboard and tool spy --------------------------------------------------------------


def reply(text: str) -> ChatResult:
    return ChatResult(provider="fake", model="fake-1", content=text, tool_calls=(), finish_reason="stop")


def calls(*items: tuple[str, str, Any]) -> ChatResult:
    """(call id, tool name, arguments as a dict or as raw text)."""
    tool_calls = tuple(ToolCall(cid, name, args if isinstance(args, str) else json.dumps(args)) for cid, name, args in items)
    return ChatResult(provider="fake", model="fake-1", content=None, tool_calls=tool_calls, finish_reason="tool_calls")


class ScriptedLLM:
    def __init__(self, *steps: ChatResult | Callable[[list], ChatResult] | BaseException, repeat_last: bool = False):
        self.steps = list(steps)
        self.repeat_last = repeat_last
        self.seen: list[tuple[list[dict], list[dict]]] = []

    async def chat(self, messages, tools=None):
        self.seen.append((copy.deepcopy(list(messages)), list(tools or [])))
        step = self.steps[0] if (self.repeat_last and len(self.steps) == 1) else self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step(messages) if callable(step) else step


class Keyboard:
    """Scripted answers; an exception instance is raised (EOFError / KeyboardInterrupt), a callable is
    called with the console output so far. Every prompt shown is recorded."""

    def __init__(self, *answers: Any):
        self.answers = list(answers)
        self.prompts: list[str] = []
        self.screens: list[str] = []  # the console output visible when each prompt appeared
        self.console_text: Callable[[], str] = lambda: ""

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        self.screens.append(self.console_text())
        if not self.answers:
            raise EOFError  # out of script: behaves like Ctrl+D
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer(self.console_text()) if callable(answer) else answer


class Spy:
    """Records every call that reaches the File Ops server."""

    def __init__(self, inner: FileOps):
        self.inner = inner
        self.calls: list[tuple[str, dict]] = []

    async def call(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        return await self.inner.call(name, arguments)

    def names(self) -> list[str]:
        return [n for n, _ in self.calls]


def new_console(width: int = 220) -> Console:
    return Console(file=io.StringIO(), width=width, highlight=False, color_system=None, force_terminal=False)


@asynccontextmanager
async def make_agent(config: Config, llm: ScriptedLLM, keyboard: Keyboard, *, width: int = 220):
    async with Client(build_server(config)) as client:
        ops = FileOps(client)
        console = new_console(width)
        keyboard.console_text = console.file.getvalue
        agent = Agent(llm, Spy(ops), await ops.list_tools(), config, console, keyboard, system_prompt="system")
        yield agent


def out(agent: Agent) -> str:
    return agent.console.file.getvalue()


def tool_messages(agent: Agent) -> list[dict]:
    return [m for m in agent.messages if m["role"] == "tool"]


def tool_result(agent: Agent, call_id: str) -> str:
    (message,) = [m for m in tool_messages(agent) if m["tool_call_id"] == call_id]
    return message["content"]


def organize(root: Path) -> list[dict]:
    return [
        {"op": "mkdir", "dst": (root / "Archive").as_posix()},
        {"op": "move", "src": (root / "Docs" / "report.pdf").as_posix(), "dst": (root / "Archive").as_posix()},
        {"op": "trash", "src": (root / "Photos" / "IMG_1.jpg").as_posix()},
    ]


async def propose_and_execute(agent: Agent, root: Path) -> str:
    """Set up an executed batch directly through the server (not through the model)."""
    proposed = await agent.fileops.inner.call("propose_batch", {"operations": organize(root)})
    batch_id = proposed.data["batch_id"]
    assert (await agent.fileops.inner.call("execute_batch", {"batch_id": batch_id})).data["state"] == "done"
    return batch_id


async def batch_state(agent: Agent, batch_id: str) -> str:
    history = (await agent.fileops.inner.call("list_history", {"limit": 50})).data["batches"]
    return next(b["state"] for b in history if b["batch_id"] == batch_id)


# --- approval -------------------------------------------------------------------------------------------------


async def test_approval_shows_the_server_batch_and_executes_exactly_that_batch(config, root):
    llm = ScriptedLLM(calls(("call_p", "propose_batch", {"operations": organize(root)})), reply("Done."))
    keyboard = Keyboard("y")
    async with make_agent(config, llm, keyboard) as agent:
        await agent.handle("tidy up please")
        batch_id = BATCH_RE.search(out(agent)).group()
        # the table is built from the SERVER's operations: the trash destination is the server's
        # trash path, which the model never sent
        text = out(agent)
        for shown in ("MKDIR", "MOVE", "TRASH", "Docs/report.pdf", "Archive/report.pdf", "Photos/IMG_1.jpg",
                      f".vaultkeeper_trash/{batch_id}/3/IMG_1.jpg", f"paths relative to {root.as_posix()}"):
            assert shown in text, shown
        assert keyboard.prompts == [f"Execute batch {batch_id}? [y/N] "]
        assert agent.fileops.calls[-1] == ("execute_batch", {"batch_id": batch_id})  # nothing else, no extras
        assert agent.fileops.names() == ["propose_batch", "execute_batch"]
        result = json.loads(tool_result(agent, "call_p"))
        assert result["user_approval"] == "approved" and result["executed"] is True
        assert result["execute_result"]["state"] == "done"
        assert "Done. 3 operation(s) applied" in out(agent) and f"undo {batch_id}" in out(agent)
        assert await batch_state(agent, batch_id) == "done"
    assert (root / "Archive" / "report.pdf").is_file() and not (root / "Photos" / "IMG_1.jpg").exists()


@pytest.mark.parametrize(
    "answer",
    ["n", "", "no", "maybe", "yes please", " Y E S", EOFError(), KeyboardInterrupt()],
    ids=["n", "empty", "no", "maybe", "yes-please", "spaced", "eof", "ctrl-c"],
)
async def test_anything_but_yes_leaves_the_batch_unexecuted(config, root, answer):
    before = snapshot(root)
    llm = ScriptedLLM(calls(("call_p", "propose_batch", {"operations": organize(root)})), reply("What should I change?"))
    async with make_agent(config, llm, Keyboard(answer)) as agent:
        assert await agent.handle("tidy up") is True  # the session continues
        batch_id = BATCH_RE.search(out(agent)).group()
        assert "execute_batch" not in agent.fileops.names()
        assert await batch_state(agent, batch_id) == "proposed"
        assert json.loads(tool_result(agent, "call_p"))["user_approval"] == "declined"
        assert "Not executed" in out(agent)
    assert snapshot(root) == before


async def test_direct_execute_batch_is_never_dispatched_or_prompted(config, root):
    """The model is not offered execute_batch; if it calls it anyway, for a declined batch or an
    invented id, nothing reaches the server and no prompt appears."""
    before = snapshot(root)

    def execute_the_declined_batch(messages):
        batch_id = json.loads(messages[-1]["content"])["batch_id"]
        return calls(("call_x", "execute_batch", {"batch_id": batch_id}), ("call_y", "execute_batch", {"batch_id": "20260101-000000-abcd"}))

    llm = ScriptedLLM(calls(("call_p", "propose_batch", {"operations": organize(root)})), execute_the_declined_batch, reply("ok"))
    keyboard = Keyboard("n")
    async with make_agent(config, llm, keyboard) as agent:
        await agent.handle("tidy up")
        assert "execute_batch" not in {t["function"]["name"] for t in llm.seen[0][1]}
        assert "undo_batch" in {t["function"]["name"] for t in llm.seen[0][1]}
        assert agent.fileops.names() == ["propose_batch"]
        assert len(keyboard.prompts) == 1  # only the original approval prompt
        for cid in ("call_x", "call_y"):
            assert tool_result(agent, cid).startswith("EXECUTION_REQUIRES_APPROVAL:")
        assert "tried to call execute_batch" in out(agent)
    assert snapshot(root) == before


async def test_a_proposal_that_cannot_be_shown_faithfully_is_not_offered(config, root):
    keyboard = Keyboard("y")
    async with make_agent(config, ScriptedLLM(), keyboard) as agent:
        result = await agent._approve({"batch_id": "x", "state": "proposed", "op_count": 2, "operations": [{"seq": 1, "op": "mkdir", "dst": "a"}]})
    assert result["user_approval"] == "not asked" and keyboard.prompts == []
    assert "execute_batch" not in agent.fileops.names()


# --- undo -------------------------------------------------------------------------------------------------------


async def test_model_requested_undo_is_previewed_and_needs_confirmation(config, root):
    before = snapshot(root)
    async with make_agent(config, ScriptedLLM(), Keyboard()) as agent:
        batch_id = await propose_and_execute(agent, root)
        after_batch = snapshot(root)
        agent.llm = ScriptedLLM(calls(("call_u", "undo_batch", {"batch_id": batch_id})), reply("left as is"),
                                calls(("call_v", "undo_batch", {"batch_id": batch_id, "dry_run": False})), reply("undone"))
        agent.read_line = keyboard = Keyboard("n", "y")
        agent.fileops.calls.clear()

        await agent.handle("undo that")  # declined
        assert agent.fileops.calls == [("undo_batch", {"batch_id": batch_id, "dry_run": True})]
        assert "Undo preview for batch" in out(agent) and "will be undone" in out(agent)
        assert json.loads(tool_result(agent, "call_u"))["user_approval"] == "declined"
        assert snapshot(root) == after_batch and await batch_state(agent, batch_id) == "done"

        await agent.handle("really undo it")  # approved
        assert agent.fileops.calls[-1] == ("undo_batch", {"batch_id": batch_id, "dry_run": False})
        assert keyboard.prompts == [f"Undo batch {batch_id}? [y/N] "] * 2
        assert json.loads(tool_result(agent, "call_v"))["undo_result"]["state"] == "undone"
    assert user_tree(root) == user_tree_of(before)


def user_tree_of(snap: dict) -> dict:
    return {k: v for k, v in snap.items() if not k.startswith(".vaultkeeper_trash")}


async def test_model_dry_run_undo_is_dispatched_without_a_prompt_and_bad_flags_are_not(config, root):
    async with make_agent(config, ScriptedLLM(), Keyboard()) as agent:
        batch_id = await propose_and_execute(agent, root)
        agent.llm = ScriptedLLM(
            calls(
                ("c1", "undo_batch", {"batch_id": batch_id, "dry_run": True}),
                ("c2", "undo_batch", {"batch_id": batch_id, "dry_run": "yes"}),  # not a bool: never a real undo
                ("c3", "undo_batch", {"batch_id": batch_id, "force": True}),
            ),
            reply("ok"),
        )
        agent.read_line = keyboard = Keyboard()
        agent.fileops.calls.clear()
        await agent.handle("what would undo do?")
        assert agent.fileops.calls == [("undo_batch", {"batch_id": batch_id, "dry_run": True})]
        assert keyboard.prompts == []
        assert json.loads(tool_result(agent, "c1"))["dry_run"] is True
        assert tool_result(agent, "c2").startswith("INVALID_ARGUMENTS:") and tool_result(agent, "c3").startswith("INVALID_ARGUMENTS:")
        assert await batch_state(agent, batch_id) == "done"


# --- local commands ------------------------------------------------------------------------------------------------


async def test_history_and_undo_are_local_commands(config, root):
    before = snapshot(root)
    llm = ScriptedLLM()
    async with make_agent(config, llm, Keyboard()) as agent:
        await agent.handle("history")
        assert "No batches yet." in out(agent)
        batch_id = await propose_and_execute(agent, root)
        await agent.handle("history")
        assert batch_id in out(agent) and "done" in out(agent) and "1 mkdir, 1 move, 1 trash" in out(agent)

        agent.read_line = keyboard = Keyboard("n", "y")
        await agent.handle(f"undo {batch_id}")  # declined: nothing changes
        assert await batch_state(agent, batch_id) == "done"
        await agent.handle(f"/undo {batch_id}")  # approved
        assert keyboard.prompts == [f"Undo batch {batch_id}? [y/N] "] * 2
        assert await batch_state(agent, batch_id) == "undone"
        assert "Undo for batch" in out(agent)

        await agent.handle("undo " + batch_id)  # nothing left to undo: BATCH_STATE, no prompt
        assert len(keyboard.prompts) == 2 and "BATCH_STATE" in out(agent)
        await agent.handle("/undo")
        assert "usage: undo <batch_id>" in out(agent)
        await agent.handle("/frobnicate")
        assert "unknown command /frobnicate" in out(agent)
        assert await agent.handle("help") is True and "history [N]" in out(agent)
        assert llm.seen == []  # no command reached the model
        assert await agent.handle("exit") is False and await agent.handle("/quit") is False
    assert user_tree(root) == user_tree_of(before)


async def test_plain_language_undo_goes_to_the_model(config, root):
    llm = ScriptedLLM(reply("Which batch?"), reply("Your files are in Docs."))
    async with make_agent(config, llm, Keyboard()) as agent:
        await agent.handle("undo the last thing")
        await agent.handle("history of my files")  # not the command either
    assert len(llm.seen) == 2 and "Which batch?" in out(agent)
    assert llm.seen[0][0][-1] == {"role": "user", "content": "undo the last thing"}


async def test_eof_or_ctrl_c_at_the_main_prompt_leaves_cleanly(config, root):
    for ending in (EOFError(), KeyboardInterrupt()):
        async with make_agent(config, ScriptedLLM(), Keyboard("help", ending)) as agent:
            await agent.repl()
        assert "history [N]" in out(agent)


# --- tool calls: ids, malformed arguments, unknown tools ---------------------------------------------------------------


async def test_results_match_call_ids_and_bad_calls_are_not_dispatched(config, root):
    llm = ScriptedLLM(
        calls(
            ("id_a", "list_directory", {}),
            ("id_b", "rm_rf", {"path": "/"}),
            ("id_c", "get_file_info", '{"path": '),  # truncated JSON
            ("id_d", "get_file_info", '["not", "an", "object"]'),
            ("id_e", "get_file_info", '{"path": "a", "path": "b"}'),
            ("id_f", "search_files", ""),  # empty arguments mean {}
        ),
        reply("listed"),
    )
    async with make_agent(config, llm, Keyboard()) as agent:
        await agent.handle("look around")
    assistant = [m for m in agent.messages if m["role"] == "assistant"][0]
    assert [c["id"] for c in assistant["tool_calls"]] == [m["tool_call_id"] for m in tool_messages(agent)]
    assert agent.fileops.names() == ["list_directory", "search_files"]
    assert json.loads(tool_result(agent, "id_a"))["path"] == root.as_posix()
    assert tool_result(agent, "id_b").startswith("UNKNOWN_TOOL: there is no tool named 'rm_rf'")
    for cid in ("id_c", "id_d", "id_e"):
        assert tool_result(agent, cid).startswith("INVALID_ARGUMENTS:"), cid
    assert "duplicate key 'path'" in tool_result(agent, "id_e")
    assert "matches" in json.loads(tool_result(agent, "id_f"))
    # the next request carried every result
    assert [m["tool_call_id"] for m in llm.seen[1][0] if m["role"] == "tool"] == ["id_a", "id_b", "id_c", "id_d", "id_e", "id_f"]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("{}", {}),
        ("  ", {}),
        ('{"a": 1}', {"a": 1}),
        ('{"a": NaN}', "NaN is not valid JSON"),
        ('{"a": 1, "a": 2}', "duplicate key 'a'"),
        ("[1]", "expected a JSON object, got list"),
        ('"x"', "expected a JSON object, got str"),
        ('{"n": ' + "9" * 5000 + "}", "not valid JSON (ValueError)"),
        ("[" * 100_000, "not valid JSON"),
    ],
)
def test_parse_arguments(raw, expected):
    result = parse_arguments(raw)
    if isinstance(expected, dict):
        assert result == expected
    else:
        assert isinstance(result, str) and result.startswith(expected)


async def test_llm_failure_is_reported_and_the_session_continues(config, root):
    failure = LLMUnavailable([ProviderFailure("groq", "m", "timed out after 1 attempt(s)", 1)])
    llm = ScriptedLLM(failure, reply("back again"))
    async with make_agent(config, llm, Keyboard()) as agent:
        assert await agent.handle("hello") is True
        assert "LLM_UNAVAILABLE" in out(agent)
        await agent.handle("hello again")
        assert "back again" in out(agent)


# --- the two agent limits ----------------------------------------------------------------------------------------------


async def test_max_tool_rounds_stops_a_runaway_loop(root, tmp_path):
    config = make_config(root, tmp_path, max_tool_rounds=3)
    counter = iter(range(100))
    llm = ScriptedLLM(lambda m: calls((f"r{next(counter)}", "list_directory", {})), repeat_last=True)
    async with make_agent(config, llm, Keyboard()) as agent:
        await agent.handle("loop forever")
        assert len(llm.seen) == 3  # exactly max_tool_rounds model calls
        assert [m["tool_call_id"] for m in tool_messages(agent)] == ["r0", "r1", "r2"]  # each answered
        assert "Stopped: the assistant used 3 tool rounds" in out(agent)
        agent.llm = ScriptedLLM(reply("fine"))
        await agent.handle("next request")  # a new turn gets a fresh budget
        assert "fine" in out(agent)


async def test_max_tool_result_chars_truncates_with_the_marker_inside_the_budget(root, tmp_path):
    config = make_config(root, tmp_path, max_tool_result_chars=300)
    notes = (root / "Docs" / "notes.txt").as_posix()
    llm = ScriptedLLM(calls(("r", "read_text_file", {"path": notes, "max_chars": 4000}), ("s", "list_directory", {})), reply("ok"))
    async with make_agent(config, llm, Keyboard()) as agent:
        await agent.handle("read it")
    long = tool_result(agent, "r")
    assert len(long) == 300  # exactly at the budget, marker included
    match = re.search(r"\[truncated: showed (\d+) of (\d+) characters; ask for a smaller range\]$", long)
    assert match and int(match.group(1)) == long.index("\n[truncated")
    assert int(match.group(2)) > 4000  # the full result was longer than the budget
    assert len(tool_result(agent, "s")) <= 300


def test_fit_never_exceeds_the_budget():
    for total in (0, 1, 50, 99, 100, 101, 10_000, 123_456):
        text = "x" * total
        for budget in (1, 5, 30, 64, 65, 66, 100, 8000):
            result = fit(text, budget)
            assert len(result) <= budget, (total, budget)
            if total <= budget:
                assert result == text
            else:
                assert "truncated" in result or len(result) == budget


# --- literal rendering -------------------------------------------------------------------------------------------------------


def test_literal_escapes_everything_that_could_disguise_output():
    assert preview.literal("a\x1b[31mb") == "a\\x1b[31mb"
    assert preview.literal("evil‮gpj.exe") == "evil\\u202egpj.exe"
    assert preview.literal("line\nbreak\rx\x00") == "line\\x0abreak\\x0dx\\x00"
    assert preview.literal("back\\slash") == "back\\\\slash"
    assert preview.literal("\udcff") == "\\udcff"  # a lone surrogate (undecodable POSIX name)
    assert preview.literal("résumé 🙂 [bold] :smile:") == "résumé 🙂 [bold] :smile:"


def test_batch_table_shows_names_as_literal_text():
    root = Path("/vault").resolve()
    weird = root.as_posix() + "/[bold]x[/bold] :smile: \x1b[2J‮txt.exe"
    proposal = {
        "batch_id": "20261127-120000-abcd", "state": "proposed", "summary": "1 trash", "expires_at": "soon",
        "op_count": 1, "operations": [{"seq": 1, "op": "trash", "src": weird, "dst": root.as_posix() + "/.vaultkeeper_trash/x"}],
    }
    assert preview.proposal_problem(proposal) is None
    console = new_console()
    console.print(preview.proposal_view(proposal, preview.PathDisplay([root]), console))
    text = console.file.getvalue()
    assert "[bold]x[/bold] :smile: \\x1b[2J\\u202etxt.exe" in text
    assert "\x1b" not in text and "‮" not in text and "🙂" not in text


async def test_real_names_with_markup_characters_round_trip(config, root):
    name = "[red]alert[bold] ‮gpj.pdf"
    (root / "Docs" / name).write_bytes(b"x")
    ops = [{"op": "move", "src": (root / "Docs" / name).as_posix(), "dst": (root / "Photos").as_posix()}]
    llm = ScriptedLLM(calls(("p", "propose_batch", {"operations": ops})), reply("ok"))
    async with make_agent(config, llm, Keyboard("y")) as agent:
        await agent.handle("move it")
    assert "Docs/[red]alert[bold] \\u202egpj.pdf" in out(agent)
    assert (root / "Photos" / name).is_file()


# --- environment, config and tool schemas ---------------------------------------------------------------------------------------


def test_env_file_is_read_without_touching_os_environ(tmp_path, monkeypatch):
    env_file = tmp_path / "fake.env"
    env_file.write_text(f"GROQ_API_KEY={FAKE_KEY}\nGROQ_MODEL=from-file\nEMPTY\n", encoding="utf-8")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_MODEL", "from-shell")
    env = cli.runtime_environment(env_file)
    assert env["GROQ_API_KEY"] == FAKE_KEY and env["GROQ_MODEL"] == "from-shell"  # the real environment wins
    assert "GROQ_API_KEY" not in os.environ and "EMPTY" not in env
    with pytest.raises(cli.StartupError):
        cli.runtime_environment(tmp_path / "missing.env")


def test_config_from_env_file_is_passed_to_the_server_as_one_absolute_path(root, tmp_path, monkeypatch):
    monkeypatch.delenv("VAULTKEEPER_CONFIG", raising=False)
    config_file = tmp_path / "cfg" / "vk.yaml"
    config_file.parent.mkdir()
    config_file.write_text(f"allowed_roots:\n  - '{root}'\ndb_path: '{tmp_path / 'data' / 'vk.db'}'\n", encoding="utf-8")
    env_file = tmp_path / "fake.env"
    env_file.write_text(f"VAULTKEEPER_CONFIG={config_file}\n", encoding="utf-8")
    config = load_config(None, environ=cli.runtime_environment(env_file))
    assert config.config_path == config_file.resolve() and "VAULTKEEPER_CONFIG" not in os.environ
    params = server_parameters(config)
    assert params.command == sys.executable
    assert params.args == ["-m", "vaultkeeper.fileops.server", "--config", str(config_file.resolve())]


def test_provider_credentials_never_reach_the_server_environment(config, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    params = server_parameters(config)
    child = get_default_environment() | (params.env or {})  # exactly what the SDK's stdio_client uses
    assert params.env == {}
    assert FAKE_KEY not in child.values() and not any(k.endswith("_API_KEY") for k in child)


def test_check_same_root(config, root, tmp_path):
    cli.check_same_root(config, {"path": root.as_posix()})
    for bad in ({"path": (tmp_path / "other").as_posix()}, {}, None):
        with pytest.raises(cli.StartupError):
            cli.check_same_root(config, bad)


def test_clean_schema_inlines_defs_and_keeps_an_argument_named_title():
    schema = {
        "title": "Args", "type": "object", "$defs": {"Op": {"title": "Op", "type": "object", "properties": {"op": {"type": "string"}}}},
        "properties": {"title": {"title": "Title", "type": "string"}, "ops": {"type": "array", "items": {"$ref": "#/$defs/Op"}}},
    }
    assert clean_schema(schema) == {
        "type": "object",
        "properties": {"title": {"type": "string"}, "ops": {"type": "array", "items": {"type": "object", "properties": {"op": {"type": "string"}}}}},
    }


def test_cli_startup_errors_exit_2_without_secrets(tmp_path, monkeypatch):
    monkeypatch.delenv("VAULTKEEPER_CONFIG", raising=False)
    for key in FAKE_ENV:
        monkeypatch.delenv(key, raising=False)
    runner = CliRunner()
    missing = runner.invoke(cli.app, ["chat", "--env-file", str(tmp_path / "nope.env"), "--config", str(tmp_path / "x.yaml")])
    assert missing.exit_code == 2 and "env file not found" in missing.output
    env_file = tmp_path / "fake.env"
    env_file.write_text(f"LLM_PROVIDER=groq\nGROQ_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    bad_config = runner.invoke(cli.app, ["chat", "--env-file", str(env_file), "--config", str(tmp_path / "x.yaml")])
    assert bad_config.exit_code == 2 and "x.yaml" in bad_config.output


def test_cli_incomplete_primary_is_a_sanitized_startup_error(root, tmp_path, monkeypatch):
    for key in (*FAKE_ENV, "VAULTKEEPER_CONFIG"):
        monkeypatch.delenv(key, raising=False)
    config_file = tmp_path / "vk.yaml"
    config_file.write_text(f"allowed_roots:\n  - '{root}'\ndb_path: '{tmp_path / 'data' / 'vk.db'}'\n", encoding="utf-8")
    env_file = tmp_path / "fake.env"
    env_file.write_text(f"LLM_PROVIDER=groq\nGROQ_API_KEY={FAKE_KEY}\nGROQ_MODEL=m\n", encoding="utf-8")  # no base URL
    result = CliRunner().invoke(cli.app, ["chat", "--env-file", str(env_file), "--config", str(config_file)])
    assert result.exit_code == 2 and "GROQ_BASE_URL" in result.output and FAKE_KEY not in result.output
    assert not (tmp_path / "data").exists()  # stopped before any server started


# --- the main flow over real MCP stdio, with a mocked provider -----------------------------------------------------------------


def _completion(message: dict) -> dict:
    return {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "fake-model",
            "choices": [{"index": 0, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop", "message": message}]}


async def test_main_flow_over_real_stdio_without_provider_calls(root, tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)  # even if the shell has a key, the server must not get it
    config_file = tmp_path / "cfg" / "vk.yaml"
    config_file.parent.mkdir()
    config_file.write_text(f"allowed_roots:\n  - '{root}'\ndb_path: '{tmp_path / 'data' / 'vk.db'}'\n", encoding="utf-8")
    config = load_config(config_file)
    original = user_tree(root)

    requests: list[dict] = []
    script = [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_list", "type": "function", "function": {"name": "list_directory", "arguments": "{}"}}]},
        {"role": "assistant", "content": "Here is the plan.", "tool_calls": [
            {"id": "call_prop", "type": "function", "function": {"name": "propose_batch", "arguments": json.dumps({"operations": organize(root)})}}]},
        {"role": "assistant", "content": "Done; undo is available."},
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.host == "groq.test"
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=_completion(script.pop(0)))

    llm = LLMClient(LLMSettings(max_retries=0), FAKE_ENV,
                    http_client_factory=lambda p: httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
    console = new_console()

    def batch_id_in(text: str) -> str:
        return BATCH_RE.search(text).group()

    keyboard = Keyboard("organize the sandbox by file type", "y", "history",
                        lambda text: f"undo {batch_id_in(text)}", "y", "exit")
    keyboard.console_text = console.file.getvalue
    async with llm:
        await cli.run_chat(config, llm, console, keyboard)

    text = console.file.getvalue()
    batch_id = batch_id_in(text)
    assert keyboard.prompts == ["you> ", f"Execute batch {batch_id}? [y/N] ", "you> ", "you> ", f"Undo batch {batch_id}? [y/N] ", "you> "]
    assert "Done. 3 operation(s) applied" in text and "Recent batches" in text and "undone" in text
    assert user_tree(root) == original  # executed, then undone: the user's tree is back
    # three model requests, each tool result answering its own call id; execute_batch never offered
    assert len(requests) == 3
    assert [m["tool_call_id"] for m in requests[1]["messages"] if m["role"] == "tool"] == ["call_list"]
    assert [m["tool_call_id"] for m in requests[2]["messages"] if m["role"] == "tool"] == ["call_list", "call_prop"]
    assert json.loads(requests[2]["messages"][-1]["content"])["user_approval"] == "approved"
    assert "execute_batch" not in {t["function"]["name"] for t in requests[0]["tools"]}
    assert requests[0]["messages"][0]["role"] == "system" and root.as_posix() in requests[0]["messages"][0]["content"]


async def test_server_that_cannot_start_is_a_startup_error(tmp_path):
    missing_root = tmp_path / "no-sandbox"
    config_file = tmp_path / "vk.yaml"
    config_file.write_text(f"allowed_roots:\n  - '{missing_root}'\ndb_path: '{tmp_path / 'data' / 'vk.db'}'\n", encoding="utf-8")
    config = load_config(config_file)
    with pytest.raises(cli.StartupError, match="could not start the File Ops server"):
        await cli.run_chat(config, ScriptedLLM(), new_console(), Keyboard())


# --- correction pass: narrow terminals, non-finite numbers, history limits, unreadable env files ------------------


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


@pytest.mark.parametrize("width", [24, 16, 40])
async def test_a_narrow_terminal_shows_every_operation_in_full_before_the_prompt(config, root, width):
    """At 24 columns an earlier draft squeezed the table until RENAME and both extensions were
    hidden, and 'y' still renamed the file. What matters is what was on screen at the prompt."""
    src = root / "Docs" / "report.pdf"
    ops = [{"op": "rename", "src": src.as_posix(), "dst": "quarterly-summary.pdf"},
           {"op": "trash", "src": (root / "Photos" / "IMG_1.jpg").as_posix()}]
    llm = ScriptedLLM(calls(("p", "propose_batch", {"operations": ops})), reply("ok"))
    keyboard = Keyboard("y")
    async with make_agent(config, llm, keyboard, width=width) as agent:
        await agent.handle("rename it")
    (screen,) = keyboard.screens
    visible = squash(screen)
    batch_id = BATCH_RE.search(visible).group()
    for expected in ("RENAME", "TRASH", "Docs/report.pdf", "Docs/quarterly-summary.pdf", "Photos/IMG_1.jpg",
                     f".vaultkeeper_trash/{batch_id}/2/IMG_1.jpg", f"Batch{batch_id}"):
        assert expected in visible, expected
    assert "…" not in screen and "┌" not in screen  # stacked, not a squeezed table
    assert all(len(line) <= width for line in screen.splitlines())
    assert (root / "Docs" / "quarterly-summary.pdf").is_file()  # approved after a full view


async def test_a_wide_terminal_still_gets_the_table(config, root):
    ops = [{"op": "rename", "src": (root / "Docs" / "report.pdf").as_posix(), "dst": "final.pdf"}]
    llm = ScriptedLLM(calls(("p", "propose_batch", {"operations": ops})), reply("ok"))
    keyboard = Keyboard("n")
    async with make_agent(config, llm, keyboard, width=120) as agent:
        await agent.handle("rename it")
    assert "┌" in keyboard.screens[0] and "Docs/final.pdf" in keyboard.screens[0]


async def test_a_narrow_undo_preview_is_shown_in_full_before_the_prompt(config, root):
    async with make_agent(config, ScriptedLLM(), Keyboard(), width=24) as agent:
        batch_id = await propose_and_execute(agent, root)
        agent.read_line = keyboard = Keyboard("y")
        keyboard.console_text = agent.console.file.getvalue
        await agent.handle(f"undo {batch_id}")
    (screen,) = keyboard.screens
    visible = squash(screen)
    for expected in ("RMDIR", "MOVE", "TRASH", "Archive/report.pdf", "Docs/report.pdf", "Photos/IMG_1.jpg", "willbeundone"):
        assert expected in visible, expected
    assert "…" not in screen and "┌" not in screen and all(len(line) <= 24 for line in screen.splitlines())


def test_fits_measures_the_real_width():
    grid = preview.Grid(Text("t"), ("#", "Action", "From"), ((preview.Cell("1"), preview.Cell("RENAME"), preview.path_cell("Docs/a-very-long-name.pdf")),))
    assert preview.fits(new_console(80), grid.table())
    assert not preview.fits(new_console(24), grid.table())
    assert isinstance(preview.fitted(new_console(24), grid), Group)


@pytest.mark.parametrize(
    "raw",
    ['{"query": "", "min_size": 1e309}', '{"query": "", "max_size": -1e309}', '{"query": "", "extensions": [1e999]}'],
)
async def test_non_finite_numbers_are_rejected_before_dispatch(config, root, raw):
    llm = ScriptedLLM(calls(("s", "search_files", raw)), reply("ok"))
    async with make_agent(config, llm, Keyboard()) as agent:
        await agent.handle("find big files")
        assert agent.fileops.calls == []  # MCP received no call
        assert tool_result(agent, "s").startswith("INVALID_ARGUMENTS: the number")


async def test_non_finite_numbers_deep_inside_a_batch_are_rejected(config, root):
    raw = '{"operations": [{"op": "mkdir", "dst": "x", "meta": {"weights": [1, 2, 1e400]}}]}'
    llm = ScriptedLLM(calls(("p", "propose_batch", raw)), reply("ok"))
    keyboard = Keyboard("y")
    async with make_agent(config, llm, keyboard) as agent:
        await agent.handle("make a folder")
        assert agent.fileops.calls == [] and keyboard.prompts == []


@pytest.mark.parametrize("raw, ok", [('{"n": 1e308}', True), ('{"n": 1.5}', True), ('{"n": -1e309}', False), ('{"a": {"b": [1E+400]}}', False)])
def test_parse_arguments_finite_floats(raw, ok):
    result = parse_arguments(raw)
    assert isinstance(result, dict) is ok
    if not ok:
        assert "out of range" in result


async def test_malformed_history_limits_show_usage_and_the_session_continues(config, root):
    keyboard = Keyboard("history \u00b2", "/history " + "9" * 4500, "history -1", "history 1.5", "history 3", "exit")
    async with make_agent(config, ScriptedLLM(), keyboard) as agent:
        await agent.repl()
        assert agent.fileops.calls == [("list_history", {"limit": 3})]  # only the valid one reached MCP
    assert out(agent).count("usage: history [N]") == 4
    assert "No batches yet." in out(agent) and len(keyboard.prompts) == 6


async def test_an_unexpected_error_in_one_line_does_not_end_the_session(config, root):
    llm = ScriptedLLM(RuntimeError("boom"), reply("still here"))
    async with make_agent(config, llm, Keyboard("first", "second", "exit")) as agent:
        await agent.repl()
    assert "the request could not finish (RuntimeError). No batch was executed or undone." in out(agent)
    assert "still here" in out(agent)


@pytest.mark.parametrize(
    "content",
    [b"LLM_PROVIDER=groq\nGROQ_API_KEY=SECRET-FAKE-\xff\xfe-tail\n", b"\xc3\x28SECRET-FAKE=1\n", b"\xff" * 10],
    ids=["bad-byte-in-a-value", "bad-sequence", "all-bad"],
)
def test_env_file_that_is_not_utf8_is_a_clean_startup_error(tmp_path, monkeypatch, content):
    monkeypatch.delenv("VAULTKEEPER_CONFIG", raising=False)
    env_file = tmp_path / "bad.env"
    env_file.write_bytes(content)
    result = CliRunner().invoke(cli.app, ["chat", "--env-file", str(env_file), "--config", str(tmp_path / "x.yaml")])
    assert result.exit_code == 2, result.output
    assert "could not read env file" in result.output and "UnicodeDecodeError" in result.output
    assert "SECRET-FAKE" not in result.output and "Traceback" not in result.output
    assert not isinstance(result.exception, UnicodeError)


def test_env_file_with_a_bom_keeps_its_first_key(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    env_file = tmp_path / "bom.env"
    env_file.write_bytes("\ufeffLLM_PROVIDER=groq\n".encode("utf-8"))
    assert cli.runtime_environment(env_file)["LLM_PROVIDER"] == "groq"


# --- correction pass 2: spaces at wrap boundaries, honest failure messages ---------------------------------------

ONE, TWO = "ABCDEFGH report.pdf", "ABCDEFGH  report.pdf"  # one space vs two


def joined(screen: str) -> str:
    """The screen with ONLY the line breaks removed: every other character, spaces included, kept."""
    return screen.replace("\n", "")


@pytest.fixture
def spaced(root: Path) -> Path:
    for name in (ONE, TWO):
        (root / "Docs" / name).write_bytes(name.encode())
    return root


async def test_one_and_two_spaces_stay_distinct_in_a_narrow_proposal_preview(config, spaced):
    """At 16 columns Rich word-wrapped 'ABCDEFGH report.pdf' and 'ABCDEFGH  report.pdf' at the space
    and dropped it, so both looked identical at the prompt."""
    ops = [{"op": "trash", "src": (spaced / "Docs" / n).as_posix()} for n in (ONE, TWO)]
    llm = ScriptedLLM(calls(("p", "propose_batch", {"operations": ops})), reply("ok"))
    keyboard = Keyboard("n")
    async with make_agent(config, llm, keyboard, width=16) as agent:
        await agent.handle("trash both")
    (screen,) = keyboard.screens
    flat = joined(screen)
    assert "Docs/ABCDEFGH\u2423report.pdf" in flat and "Docs/ABCDEFGH\u2423\u2423report.pdf" in flat
    assert flat.count("ABCDEFGH\u2423report.pdf") == 2 and flat.count("ABCDEFGH\u2423\u2423report.pdf") == 2  # From and To each
    assert "(\u2423marksaspaceinaname)" in squash(screen)  # prose: ordinary wrapping is fine
    assert all(len(line) <= 16 for line in screen.splitlines())


async def test_one_and_two_spaces_stay_distinct_in_a_narrow_undo_preview(config, spaced):
    async with make_agent(config, ScriptedLLM(), Keyboard(), width=16) as agent:
        ops = [{"op": "mkdir", "dst": (spaced / "Archive").as_posix()}] + [
            {"op": "move", "src": (spaced / "Docs" / n).as_posix(), "dst": (spaced / "Archive").as_posix()} for n in (ONE, TWO)]
        proposed = await agent.fileops.inner.call("propose_batch", {"operations": ops})
        batch_id = proposed.data["batch_id"]
        await agent.fileops.inner.call("execute_batch", {"batch_id": batch_id})
        agent.read_line = keyboard = Keyboard("n")
        keyboard.console_text = agent.console.file.getvalue
        await agent.handle(f"undo {batch_id}")
    flat = joined(keyboard.screens[0])
    for expected in ("Archive/ABCDEFGH\u2423report.pdf", "Docs/ABCDEFGH\u2423report.pdf",
                     "Archive/ABCDEFGH\u2423\u2423report.pdf", "Docs/ABCDEFGH\u2423\u2423report.pdf"):
        assert expected in flat, expected


async def test_a_wide_table_shows_the_spaces_themselves(config, spaced):
    ops = [{"op": "trash", "src": (spaced / "Docs" / n).as_posix()} for n in (ONE, TWO)]
    llm = ScriptedLLM(calls(("p", "propose_batch", {"operations": ops})), reply("ok"))
    keyboard = Keyboard("n")
    async with make_agent(config, llm, keyboard, width=200) as agent:
        await agent.handle("trash both")
    screen = keyboard.screens[0]
    assert "┌" in screen and f"Docs/{ONE} " in screen and f"Docs/{TWO} " in screen and "\u2423" not in screen


def test_visible_spaces_leave_no_whitespace_in_a_name():
    assert preview.literal("a b  c", visible_spaces=True) == "a\u2423b\u2423\u2423c"
    assert preview.literal("a\u00a0b\u2003c", visible_spaces=True) == "a\\xa0b\\u2003c"  # NBSP, em space
    assert preview.literal("real\u2423mark", visible_spaces=True) == "real\\u2423mark"  # can't pose as a space
    assert preview.literal("a b") == "a b"  # unchanged by default


async def test_a_failure_after_a_confirmed_undo_does_not_claim_nothing_ran(config, root, monkeypatch):
    """The real undo succeeded, then displaying its result failed. Earlier: 'nothing was run'."""
    original = user_tree(root)
    real_view = preview.undo_view

    def broken(result, paths, console):
        if result.get("dry_run") is False:
            raise RuntimeError("renderer failed")
        return real_view(result, paths, console)

    async with make_agent(config, ScriptedLLM(), Keyboard()) as agent:
        batch_id = await propose_and_execute(agent, root)
        monkeypatch.setattr(preview, "undo_view", broken)
        agent.read_line = Keyboard(f"undo {batch_id}", "y", "history", "exit")
        await agent.repl()  # the REPL survives
        assert await batch_state(agent, batch_id) == "undone"
    text = out(agent)
    assert "A batch may have been executed or undone: check 'history'." in text
    assert "No batch was executed" not in text and "nothing was run" not in text
    assert "Recent batches" in text  # the next command still ran
    assert user_tree(root) == original  # the undo really happened


async def test_a_failure_after_an_approved_execute_is_reported_to_user_and_model(config, root, monkeypatch):
    def broken(result, paths):
        raise RuntimeError("renderer failed")

    monkeypatch.setattr(preview, "execute_view", broken)
    llm = ScriptedLLM(calls(("p", "propose_batch", {"operations": organize(root)})), reply("checking"))
    async with make_agent(config, llm, Keyboard("y")) as agent:
        await agent.handle("tidy up")
        assert agent.fileops.names() == ["propose_batch", "execute_batch"]
    assert (root / "Archive" / "report.pdf").is_file()  # it ran
    assert "A batch may have been executed or undone" in out(agent)
    assert tool_result(agent, "p").startswith("TOOL_FAILED: RuntimeError after a batch was sent for execution or undo")


async def test_a_failure_before_any_mutation_says_nothing_ran(config, root, monkeypatch):
    def broken(proposal, paths, console):
        raise RuntimeError("renderer failed")

    monkeypatch.setattr(preview, "proposal_view", broken)
    before = snapshot(root)
    llm = ScriptedLLM(calls(("p", "propose_batch", {"operations": organize(root)})), reply("ok"))
    keyboard = Keyboard("y")
    async with make_agent(config, llm, keyboard) as agent:
        await agent.handle("tidy up")
        assert agent.fileops.names() == ["propose_batch"] and keyboard.prompts == []  # never asked, never ran
    assert "No batch was executed or undone." in out(agent)
    assert tool_result(agent, "p") == "TOOL_FAILED: RuntimeError; nothing was executed or undone."
    assert snapshot(root) == before
