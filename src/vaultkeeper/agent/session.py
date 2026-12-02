"""The CLI's connection to the File Ops MCP server (D19).

- rag_server_parameters(config, environ): the same for the RAG server, plus the two Ollama settings.
- server_parameters(config): the stdio launch of THIS venv's server module with the CLI's own
  resolved config file (`--config <absolute path>`), so both processes load the same file. Its
  environment is only the MCP SDK's safe allowlist (PATH, SYSTEMROOT, TEMP, ...): provider
  credentials, whether from .env or the CLI's own environment, never reach the subprocess.
- FileOps: one call_tool() wrapper that turns every reply into a ToolOutcome (ok + structured data
  + the text that goes to the model).
- openai_tools(): MCP tool definitions -> OpenAI function tools.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from mcp import Client, MCPError, StdioServerParameters

from vaultkeeper.common.config import Config

SERVER_MODULE = "vaultkeeper.fileops.server"
RAG_SERVER_MODULE = "vaultkeeper.rag.server"
# All the RAG server needs from the CLI's environment (D23). Nothing else is handed over.
RAG_ENVIRONMENT = ("OLLAMA_BASE_URL", "OLLAMA_EMBEDDING_MODEL")


def server_parameters(config: Config) -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", SERVER_MODULE, "--config", str(config.config_path)],
        # Merged by the SDK over get_default_environment(), its allowlist. Nothing is added: no keys,
        # and no VAULTKEEPER_CONFIG either (the explicit --config is what selects the file).
        env={},
    )


def rag_server_parameters(config: Config, environ: Mapping[str, str]) -> StdioServerParameters:
    """The RAG server, with the same config file as File Ops, the SDK's allowlist, and only the Ollama
    settings above: no provider key and no other OLLAMA_* value (the chat backup's key, for one)."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", RAG_SERVER_MODULE, "--config", str(config.config_path)],
        env={name: environ[name] for name in RAG_ENVIRONMENT if environ.get(name)},
    )


@dataclass(frozen=True)
class ToolOutcome:
    ok: bool
    data: dict[str, Any] | None  # the structured result when ok
    text: str  # what the model sees: compact JSON when ok, the error text otherwise


def _compact(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class FileOps:  # also used for the RAG server: the wrapper does not care which server it is
    """Thin wrapper over an initialized mcp.Client (stdio or in-process)."""

    def __init__(self, client: Client):
        self._client = client

    async def list_tools(self) -> list[Any]:
        return list((await self._client.list_tools()).tools)

    async def call(self, name: str, arguments: Mapping[str, Any]) -> ToolOutcome:
        try:
            result = await self._client.call_tool(name, dict(arguments))
        except MCPError as exc:
            return ToolOutcome(False, None, f"TOOL_FAILED: {exc}")
        texts = [getattr(c, "text", "") for c in result.content if getattr(c, "type", None) == "text"]
        if result.is_error:
            return ToolOutcome(False, None, "\n".join(texts) or f"Error executing tool {name}")
        data = result.structured_content
        if not isinstance(data, dict):
            return ToolOutcome(False, None, f"TOOL_FAILED: {name} returned no structured result")
        return ToolOutcome(True, data, _compact(data))


# -- tool schemas for the model -----------------------------------------------------------------------


def openai_tools(tools: Iterable[Any], *, hidden: frozenset[str] = frozenset()) -> list[dict[str, Any]]:
    out = []
    for tool in tools:
        if tool.name in hidden:
            continue
        out.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": clean_schema(tool.input_schema),
                },
            }
        )
    return out


def clean_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Inline local $refs from $defs and drop pydantic's 'title' annotations. Some OpenAI-compatible
    endpoints (Gemini's) reject $defs. Keys of a 'properties' map are argument NAMES, so an argument
    literally called 'title' is kept."""
    defs = schema.get("$defs") or {}

    def walk(node: Any, seen: tuple[str, ...]) -> Any:
        if isinstance(node, list):
            return [walk(n, seen) for n in node]
        if not isinstance(node, Mapping):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            name = ref.removeprefix("#/$defs/")
            if name in defs and name not in seen:
                merged = {**defs[name], **{k: v for k, v in node.items() if k != "$ref"}}
                return walk(merged, (*seen, name))
        result: dict[str, Any] = {}
        for key, value in node.items():
            if key in ("$defs", "title"):
                continue
            if key == "properties" and isinstance(value, Mapping):
                result[key] = {name: walk(sub, seen) for name, sub in value.items()}
            else:
                result[key] = walk(value, seen)
        return result

    return walk(schema, ())
