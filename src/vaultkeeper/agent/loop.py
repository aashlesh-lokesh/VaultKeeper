"""The Phase 1 agent loop and its approval gate (D19).

The model decides WHAT to propose; only the user's explicit "y" at a prompt shown by this code makes
anything change on disk:
  - A successful propose_batch is rendered from the SERVER's result (preview.batch_table) and the user
    is asked y/n. Only "y"/"yes" approves; anything else, an empty line, EOF or Ctrl+C declines.
    Approval executes exactly the batch_id that was shown, with no other argument.
  - execute_batch is never offered to the model and never dispatched for it: a direct call is
    answered with EXECUTION_REQUIRES_APPROVAL and nothing runs.
  - undo_batch with dry_run=true (a prediction) is dispatched. Any other undo request from the
    model goes through the same CLI flow as the local `undo <batch_id>` command: dry-run preview,
    y/n, then the real undo.
Every tool call gets exactly one tool message with its own call id, in order. Malformed arguments and
unknown tools get an error result and are not dispatched. Each tool message fits in
agent.max_tool_result_chars, truncation marker included, and each user turn makes at most
agent.max_tool_rounds model calls that request tools.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from rich.console import Console
from rich.text import Text

from vaultkeeper.agent import preview
from vaultkeeper.agent.llm import ChatResult, ToolCall
from vaultkeeper.agent.preview import PathDisplay, lit, literal, message_text
from vaultkeeper.agent.session import ToolOutcome, openai_tools
from vaultkeeper.common.config import Config
from vaultkeeper.common.errors import VaultError

BATCH_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4,}$")
HIDDEN_FROM_MODEL = frozenset({"execute_batch"})  # the CLI calls it, only after approval
UNDO_ARGUMENTS = frozenset({"batch_id", "dry_run"})
YES = frozenset({"y", "yes"})
HISTORY_DEFAULT = 10
HISTORY_LIMIT = re.compile(r"[0-9]{1,6}")  # ASCII only: str.isdigit() accepts '²', which int() rejects
HISTORY_USAGE = "usage: history [N]   (N: a whole number from 1 to 1000)"

HELP = """\
Type a request in plain language, or one of these commands:
  history [N]          show the N most recent batches (default 10)
  undo <batch_id>      preview undoing a batch, then confirm (also /undo)
  help                 this text
  exit / quit          leave (also Ctrl+D or Ctrl+C at the prompt)"""


class ChatModel(Protocol):
    async def chat(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] | None = None) -> ChatResult: ...


class ToolBackend(Protocol):
    async def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome: ...


# -- tool-result budget (D9) ----------------------------------------------------------------------------


def _marker(shown: int, total: int) -> str:
    return f"\n[truncated: showed {shown} of {total} characters; ask for a smaller range]"


def fit(text: str, budget: int) -> str:
    """`text` cut to at most `budget` characters, with a visible marker that counts against the budget."""
    if len(text) <= budget:
        return text
    total = len(text)
    shown = budget - len(_marker(budget, total))  # the marker for `shown` is never longer than this one
    if shown <= 0:
        return f"[truncated: {total} characters]"[:budget]
    return text[:shown] + _marker(shown, total)


# -- argument parsing -------------------------------------------------------------------------------------


class _BadArguments(ValueError):
    pass


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _BadArguments(f"duplicate key {key!r}")
        out[key] = value
    return out


def _no_constants(name: str) -> Any:
    raise _BadArguments(f"{name} is not valid JSON")


def _finite_float(text: str) -> float:
    """1e309 decodes to inf (not through parse_constant), and inf is sent over MCP as null, which
    silently dropped a search filter in an earlier draft. Applies at every nesting level."""
    value = float(text)
    if not math.isfinite(value):
        raise _BadArguments(f"the number {text[:40]} is out of range")
    return value


def parse_arguments(raw: str) -> dict[str, Any] | str:
    """The tool-call arguments as a JSON object, or why they are unusable. An empty string means {}
    (some providers send that for tools without arguments)."""
    if not raw.strip():
        return {}
    try:
        value = json.loads(raw, object_pairs_hook=_no_duplicates, parse_constant=_no_constants, parse_float=_finite_float)
    except _BadArguments as exc:
        return str(exc)
    except (ValueError, RecursionError) as exc:  # JSONDecodeError, huge integers, absurd nesting
        return f"not valid JSON ({type(exc).__name__})"
    if not isinstance(value, dict):
        return f"expected a JSON object, got {type(value).__name__}"
    return value


# -- the agent ------------------------------------------------------------------------------------------------


@dataclass
class Agent:
    llm: ChatModel
    fileops: ToolBackend
    tools: Sequence[Any]  # MCP tool definitions from the server
    config: Config
    console: Console
    read_line: Callable[[str], str]  # blocking input; may raise EOFError / KeyboardInterrupt
    system_prompt: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.mutations = 0  # execute_batch / real undo_batch calls sent to the server (before the call)
        self.server_tools = {t.name for t in self.tools}
        self.model_tools = openai_tools(self.tools, hidden=HIDDEN_FROM_MODEL)
        self.paths = PathDisplay(self.config.allowed_roots)
        self.budget = self.config.agent.max_tool_result_chars
        self.max_rounds = self.config.agent.max_tool_rounds
        if self.system_prompt and not self.messages:
            self.messages.append({"role": "system", "content": self.system_prompt})

    # -- input ---------------------------------------------------------------------------------------

    def ask(self, prompt: str) -> str | None:
        """One line from the user; None for EOF or Ctrl+C (which therefore always means 'no')."""
        try:
            return self.read_line(prompt)
        except (EOFError, KeyboardInterrupt):
            self.console.print()
            return None

    def confirm(self, question: str) -> bool:
        answer = self.ask(f"{question} [y/N] ")
        return answer is not None and answer.strip().lower() in YES

    async def repl(self) -> None:
        self.console.print(Text("VaultKeeper. Type 'help' for commands, 'exit' to leave.", style="bold"))
        while True:
            line = self.ask("you> ")
            if line is None:
                return
            before = self.mutations
            try:
                if not await self.handle(line):
                    return
            except Exception as exc:  # last resort: one bad line must not end the session
                self._error(self._unfinished(exc, mutated=self.mutations != before))

    async def handle(self, line: str) -> bool:
        """Handle one input line. False means: leave."""
        text = line.strip()
        if not text:
            return True
        words = text.split()
        head = words[0].lower()
        if head in ("exit", "quit", "/exit", "/quit") and len(words) == 1:
            return False
        if head in ("help", "/help") and len(words) == 1:
            self.console.print(Text(HELP))
            return True
        if head in ("history", "/history") and len(words) <= 2:
            if len(words) == 2 and not HISTORY_LIMIT.fullmatch(words[1]):
                self.console.print(Text(HISTORY_USAGE, style="yellow"))
            else:
                await self.history(int(words[1]) if len(words) == 2 else HISTORY_DEFAULT)
            return True
        if head == "/undo" or (head == "undo" and len(words) == 2 and BATCH_ID.match(words[1])):
            if len(words) != 2:
                self.console.print(Text("usage: undo <batch_id>", style="yellow"))
                return True
            await self.undo(words[1])
            return True
        if head.startswith("/"):
            self.console.print(Text.assemble(("unknown command ", "yellow"), lit(words[0]), (" (type 'help')", "yellow")))
            return True
        await self.turn(text)
        return True

    # -- local commands ----------------------------------------------------------------------------------

    async def history(self, limit: int) -> None:
        outcome = await self.fileops.call("list_history", {"limit": limit})
        if not outcome.ok or outcome.data is None:
            self._error(outcome.text)
            return
        if not outcome.data.get("batches"):
            self.console.print(Text("No batches yet."))
            return
        self.console.print(preview.history_view(outcome.data, self.console))

    async def undo(self, batch_id: str) -> dict[str, Any]:
        """Dry-run preview, confirmation, then the real undo. Returns what the model is told."""
        predicted = await self.fileops.call("undo_batch", {"batch_id": batch_id, "dry_run": True})
        if not predicted.ok or predicted.data is None:
            self._error(predicted.text)
            return {"batch_id": batch_id, "undo": "not possible", "error": predicted.text}
        self.console.print(preview.undo_view(predicted.data, self.paths, self.console))
        if not predicted.data.get("undone"):
            self.console.print(Text("Nothing in this batch can be undone right now; nothing was changed.", style="yellow"))
            return {"batch_id": batch_id, "user_approval": "not asked", "undone": False, "preview": predicted.data}
        if not self.confirm(f"Undo batch {literal(batch_id)}?"):
            self.console.print(Text("Not undone. Nothing was changed.", style="yellow"))
            return {"batch_id": batch_id, "user_approval": "declined", "undone": False}
        self.mutations += 1
        real = await self.fileops.call("undo_batch", {"batch_id": batch_id, "dry_run": False})
        if not real.ok or real.data is None:
            self._error(real.text)
            return {"batch_id": batch_id, "user_approval": "approved", "error": real.text}
        self.console.print(preview.undo_view(real.data, self.paths, self.console))
        return {"batch_id": batch_id, "user_approval": "approved", "undo_result": real.data}

    # -- a chat turn --------------------------------------------------------------------------------------------

    async def turn(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})
        for _ in range(self.max_rounds):
            try:
                result = await self.llm.chat(self.messages, self.model_tools)
            except VaultError as exc:  # LLMUnavailable, LLMRequestInvalid: already sanitized
                self._error(str(exc))
                return
            self.messages.append(result.message())
            if result.content:
                self.console.print(message_text(result.content))
            self.console.print(Text.assemble(("via ", "dim"), lit(result.provider, "dim"), (" · ", "dim"), lit(result.model, "dim")))
            if not result.tool_calls:
                return
            for call in result.tool_calls:
                content = await self._run_call(call)
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": fit(content, self.budget)})
        self.console.print(
            Text(f"Stopped: the assistant used {self.max_rounds} tool rounds for this request (agent.max_tool_rounds). "
                 "Nothing further was run; you can ask it to continue.", style="yellow")
        )

    @staticmethod
    def _unfinished(exc: BaseException, *, mutated: bool) -> str:
        """What to say when handling a request failed. Never 'nothing was run' if a batch was sent
        for execution or a real undo: those may have changed files even though the CLI failed
        afterwards (for example while displaying the result)."""
        if mutated:
            return (f"the request did not finish, or its result could not be displayed ({type(exc).__name__}). "
                    "A batch may have been executed or undone: check 'history'.")
        return f"the request could not finish ({type(exc).__name__}). No batch was executed or undone."

    async def _run_call(self, call: ToolCall) -> str:
        before = self.mutations
        try:
            return await self._dispatch(call)
        except Exception as exc:  # the call must still get its tool message
            mutated = self.mutations != before
            self._error(self._unfinished(exc, mutated=mutated))
            if mutated:
                return (f"TOOL_FAILED: {type(exc).__name__} after a batch was sent for execution or undo; it may have "
                        "run. Call list_history to see its state before doing anything else.")
            return f"TOOL_FAILED: {type(exc).__name__}; nothing was executed or undone."

    async def _dispatch(self, call: ToolCall) -> str:
        name = call.name
        if name not in self.server_tools:
            available = ", ".join(sorted(self.server_tools - HIDDEN_FROM_MODEL))
            return f"UNKNOWN_TOOL: there is no tool named {name!r}; it was not called. Available tools: {available}"
        args = parse_arguments(call.arguments)
        if isinstance(args, str):
            return f"INVALID_ARGUMENTS: {args}; {name} was not called. Send the arguments as one JSON object."
        if name == "execute_batch":
            return self._refuse_execute(args)
        if name == "undo_batch":
            return await self._model_undo(args)
        self.console.print(Text.assemble(("· ", "dim"), lit(name, "dim")))
        outcome = await self.fileops.call(name, args)
        if name == "propose_batch" and outcome.ok:
            return _json(await self._approve(outcome.data))
        return outcome.text

    def _refuse_execute(self, args: Mapping[str, Any]) -> str:
        batch_id = args.get("batch_id")
        self.console.print(Text.assemble(("The assistant tried to call execute_batch", "yellow"),
                                         *((" for ", lit(batch_id)) if isinstance(batch_id, str) else ()),
                                         ("; blocked. Batches run only after your approval of a proposal.", "yellow")))
        return ("EXECUTION_REQUIRES_APPROVAL: execute_batch is not available to the assistant and was not called. "
                "After propose_batch succeeds, the application shows the batch to the user and executes it only "
                "if the user approves; that result tells you the decision.")

    async def _model_undo(self, args: Mapping[str, Any]) -> str:
        unknown = sorted(set(args) - UNDO_ARGUMENTS)
        batch_id = args.get("batch_id")
        dry_run = args.get("dry_run", False)
        if unknown or not isinstance(batch_id, str) or not isinstance(dry_run, bool):
            return ("INVALID_ARGUMENTS: undo_batch takes batch_id (string) and optional dry_run (true/false); "
                    "it was not called.")
        if dry_run:
            outcome = await self.fileops.call("undo_batch", {"batch_id": batch_id, "dry_run": True})
            return outcome.text
        self.console.print(Text.assemble(("The assistant asked to undo batch ", "bold"), lit(batch_id, "bold"), (".", "bold")))
        return _json(await self.undo(batch_id))

    async def _approve(self, proposal: Any) -> dict[str, Any]:
        problem = preview.proposal_problem(proposal)
        if problem is not None:
            self._error(f"The proposal can't be shown faithfully ({problem}); it was not offered for approval.")
            return {"proposal": proposal, "user_approval": "not asked", "executed": False, "problem": problem}
        batch_id = proposal["batch_id"]
        self.console.print(preview.proposal_view(proposal, self.paths, self.console))
        if not self.confirm(f"Execute batch {literal(batch_id)}?"):
            self.console.print(Text.assemble(("Not executed. Batch ", "yellow"), lit(batch_id), (" stays unexecuted and will expire; nothing changed.", "yellow")))
            return {**proposal, "user_approval": "declined", "executed": False}
        self.mutations += 1
        outcome = await self.fileops.call("execute_batch", {"batch_id": batch_id})  # exactly the batch shown
        if not outcome.ok or outcome.data is None:
            self._error(outcome.text)
            return {**proposal, "user_approval": "approved", "executed": False, "execute_error": outcome.text}
        self.console.print(preview.execute_view(outcome.data, self.paths))
        return {**proposal, "user_approval": "approved", "executed": outcome.data.get("state") == "done", "execute_result": outcome.data}

    def _error(self, text: str) -> None:
        self.console.print(Text.assemble(("error: ", "bold red"), message_text(text)))


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
