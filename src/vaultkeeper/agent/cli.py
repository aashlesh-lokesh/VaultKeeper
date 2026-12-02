"""`vaultkeeper chat`: the Phase 1 CLI agent (D19).

  uv run vaultkeeper chat [--config PATH] [--env-file PATH]

Startup, in order:
  1. Environment: `.env` (default <project root>/.env; a missing file is fine) is READ into a mapping,
     with the process environment taking precedence, as python-dotenv's load_dotenv does by default.
     It is never written into os.environ, so nothing this process starts inherits it.
  2. Config: --config, else VAULTKEEPER_CONFIG from that mapping, else config/config.yaml, with the
     same rules as the server (D8).
  3. LLM client from the mapping (D18). A broken primary stops here, before any server starts.
  4. File Ops server: `python -m vaultkeeper.fileops.server --config <the absolute path from 2>` over
     stdio, with only the MCP SDK's allowlisted environment (no provider credentials). The CLI then
     checks that the server serves the same first root it resolved.
  5. RAG server, only if index_folders is configured: `python -m vaultkeeper.rag.server --config <same path>`,
     with the allowlist plus OLLAMA_BASE_URL and OLLAMA_EMBEDDING_MODEL from the mapping (D25).
"""

from __future__ import annotations

import os
import signal
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Annotated, Any

import anyio
import typer
from dotenv import dotenv_values
from mcp import Client
from rich.console import Console
from rich.text import Text

from vaultkeeper.agent.llm import LLMClient
from vaultkeeper.agent.loop import RAG_FOR_MODEL, RAG_FOR_USER, Agent
from vaultkeeper.agent.preview import lit, message_text
from vaultkeeper.agent.prompts import system_prompt
from vaultkeeper.agent.session import FileOps, rag_server_parameters, server_parameters
from vaultkeeper.common.config import PROJECT_ROOT, Config, ConfigError, load_config
from vaultkeeper.common.errors import VaultError

DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

app = typer.Typer(add_completion=False, help="VaultKeeper: a local file agent whose changes you approve.")


@app.callback()
def _root() -> None:
    """VaultKeeper CLI."""


class StartupError(Exception):
    pass


def runtime_environment(env_file: Path | None, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The LLM client's environment: the .env values, overridden by the real environment. Read-only:
    os.environ is not modified."""
    path = env_file if env_file is not None else DEFAULT_ENV_FILE
    if env_file is not None and not path.is_file():
        raise StartupError(f"env file not found: {path}")
    values: dict[str, str] = {}
    if path.is_file():
        try:
            # utf-8-sig: a BOM written by some Windows editors would otherwise become part of the first key.
            values = {k: v for k, v in dotenv_values(path, encoding="utf-8-sig").items() if v is not None}
        except (OSError, UnicodeError, ValueError) as exc:
            # Never str(exc): a UnicodeDecodeError quotes the bytes around the problem, i.e. maybe a key.
            raise StartupError(f"could not read env file {path} ({type(exc).__name__}); it must be readable UTF-8 text") from None
    return {**values, **(os.environ if environ is None else environ)}


def check_same_root(config: Config, listing: Mapping[str, Any] | None) -> None:
    expected = config.allowed_roots[0].as_posix()
    actual = (listing or {}).get("path")
    if not isinstance(actual, str) or os.path.normcase(actual) != os.path.normcase(expected):
        raise StartupError("the File Ops server is not serving the root this CLI resolved; is the config file changing?")


async def run_chat(
    config: Config,
    llm: Any,
    console: Console,
    read_line: Callable[[str], str],
    *,
    params: Any = None,
    rag_params: Any = None,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Connect to File Ops (and, if index_folders is configured, to RAG) over stdio and run the REPL
    until the user leaves. `environ` is where the two Ollama settings for RAG come from."""
    connecting = "File Ops"
    try:
        async with AsyncExitStack() as stack:
            client = await stack.enter_async_context(Client(params or server_parameters(config)))
            fileops = FileOps(client)
            tools = await fileops.list_tools()
            check_same_root(config, (await fileops.call("list_directory", {"path": ""})).data)
            rag, rag_tools = None, []
            if config.index_folders:
                connecting = "RAG"
                rag_client = await stack.enter_async_context(Client(rag_params or rag_server_parameters(config, environ or {})))
                rag = FileOps(rag_client)
                rag_tools = await rag.list_tools()
                missing = (RAG_FOR_MODEL | RAG_FOR_USER) - {t.name for t in rag_tools}
                if missing:
                    raise StartupError(f"the RAG server does not offer {', '.join(sorted(missing))}")
            connecting = ""
            prompt = system_prompt(config.allowed_roots, documents=rag is not None)
            agent = Agent(llm, fileops, tools, config, console, read_line, system_prompt=prompt, rag=rag, rag_tools=rag_tools)
            await agent.repl()
    except BaseException as exc:
        # The SDK's task groups may wrap what was raised inside; surface the original.
        inner = _unwrap(exc)
        if isinstance(inner, (StartupError, KeyboardInterrupt)):
            raise inner from None
        if connecting and isinstance(inner, Exception):
            # The server's own message (e.g. ROOT_UNAVAILABLE and a hint) went to stderr.
            raise StartupError(f"could not start the {connecting} server ({type(inner).__name__}); see its message above") from None
        raise


def _unwrap(exc: BaseException) -> BaseException:
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return exc


@app.command()
def chat(
    config: Annotated[str | None, typer.Option("--config", help="config file (default: VAULTKEEPER_CONFIG, then config/config.yaml)")] = None,
    env_file: Annotated[Path | None, typer.Option("--env-file", help="provider settings (default: <project>/.env)")] = None,
) -> None:
    """Chat with the file agent. Every change is shown as a batch and runs only if you type y."""
    console = Console(highlight=False)
    try:
        env = runtime_environment(env_file)
        cfg = load_config(config, environ=env)
        llm = LLMClient(cfg.llm, env)
    except (StartupError, ConfigError, VaultError) as exc:
        console.print(Text.assemble(("vaultkeeper: ", "bold red"), message_text(str(exc))))
        raise typer.Exit(2) from None
    primary = llm.primary
    console.print(Text.assemble(("model: ", "dim"), lit(primary.name, "dim"), (" · ", "dim"), lit(primary.model, "dim")))
    for name, reason in llm.skipped_backups:
        console.print(Text.assemble(("backup ", "yellow"), lit(name), (" skipped: ", "yellow"), lit(reason)))

    async def main() -> None:
        # Ctrl+C must raise KeyboardInterrupt where it happens, so at a prompt it means "no" (Agent.ask).
        signal.signal(signal.SIGINT, signal.default_int_handler)
        async with llm:
            await run_chat(cfg, llm, console, lambda prompt: console.input(Text(prompt)), environ=env)

    try:
        anyio.run(main)
    except StartupError as exc:
        console.print(Text.assemble(("vaultkeeper: ", "bold red"), message_text(str(exc))))
        raise typer.Exit(2) from None
    except KeyboardInterrupt:
        console.print(Text("interrupted; nothing further was run.", style="yellow"))
        raise typer.Exit(130) from None


def main() -> None:  # console-script entry point
    app()


if __name__ == "__main__":
    main()
