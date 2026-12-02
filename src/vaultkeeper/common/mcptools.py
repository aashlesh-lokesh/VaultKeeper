"""MCP conventions shared by the VaultKeeper servers: coded errors and strict argument names (D12)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel

from vaultkeeper.common.errors import VaultError

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

T = TypeVar("T")


def call_coded(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """The ONE place anticipated failures become MCP tool errors. str(VaultError) is already
    '<CODE>: <message>', so the code appears exactly once. Anything else is a bug and is left to
    the SDK, which reports a generic error to the client and logs the traceback to stderr."""
    try:
        return fn(*args, **kwargs)
    except VaultError as exc:
        raise ToolError(str(exc)) from exc


class StrictArgumentsMiddleware:
    """Reject unknown argument names on our tools, and advertise that rule in their schemas.

    The SDK builds each tool's argument model with pydantic's default extra="ignore", so a
    misspelled filter such as `min_szie=42` would be silently dropped and the search would run
    unfiltered. `@tool()` has no option to change that, so this uses the SDK's public
    ServerMiddleware hook (MCPServer(middleware=[...])), which runs BEFORE params validation:
      - tools/call: if `arguments` names anything outside the tool's signature, return an
        is_error result immediately; the tool function never runs.
      - tools/list: add "additionalProperties": false to those tools' input schemas, so the
        advertised schema states the same rule the server enforces. `properties` can also replace
        individual property schemas (propose_batch advertises its operation shape this way, while
        BatchProposer, not pydantic, enforces it).
    """

    def __init__(
        self,
        allowed: Mapping[str, frozenset[str]],
        properties: Mapping[str, Mapping[str, dict[str, Any]]] | None = None,
    ):
        self._allowed = allowed  # tool name -> accepted argument names (filled in by build_server)
        self._properties = properties or {}  # tool name -> {argument: advertised schema}

    async def __call__(self, ctx: Any, call_next: Callable[[Any], Any]) -> Any:
        if ctx.method == "tools/call" and isinstance(ctx.params, dict):
            rejection = self._reject_unknown(ctx.params.get("name"), ctx.params.get("arguments"))
            if rejection is not None:
                return rejection
        result = await call_next(ctx)
        if ctx.method == "tools/list":
            result = self._advertise(result)
        return result

    def _reject_unknown(self, name: Any, arguments: Any) -> CallToolResult | None:
        allowed = self._allowed.get(name) if isinstance(name, str) else None
        if allowed is None or not isinstance(arguments, dict):
            return None  # not one of ours, or malformed: the SDK's own validation handles it
        unknown = sorted((k for k in arguments if k not in allowed), key=str)
        if not unknown:
            return None
        shown = ", ".join(repr(k)[:60] for k in unknown[:5]) + (", ..." if len(unknown) > 5 else "")
        # Same text shape as every other tool error the client sees (D12): one code, then the message.
        text = (
            f"Error executing tool {name}: INVALID_ARGUMENT: unknown argument(s) {shown}; "
            f"accepted arguments: {', '.join(sorted(allowed))}"
        )
        return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)

    def _advertise(self, result: Any) -> Any:
        """Return a copy of the tools/list result with additionalProperties: false on our tools
        (copies, not in-place edits, in case the SDK reuses its result objects)."""
        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            tools = [self._closed_tool_dict(t) for t in result["tools"]]
            return {**result, "tools": tools}
        if isinstance(result, BaseModel) and hasattr(result, "tools"):
            tools = [
                t.model_copy(update={"input_schema": self._closed(t.name, t.input_schema)})
                if t.name in self._allowed
                else t
                for t in result.tools
            ]
            return result.model_copy(update={"tools": tools})
        return result

    def _closed(self, name: str, schema: dict[str, Any]) -> dict[str, Any]:
        closed = {**schema, "additionalProperties": False}
        overrides = self._properties.get(name)
        if overrides and isinstance(schema.get("properties"), dict):
            closed["properties"] = {**schema["properties"], **overrides}
        return closed

    def _closed_tool_dict(self, tool: Any) -> Any:
        if not isinstance(tool, dict) or tool.get("name") not in self._allowed:
            return tool
        schema = tool.get("inputSchema")
        if not isinstance(schema, dict):
            return tool
        return {**tool, "inputSchema": self._closed(tool["name"], schema)}
