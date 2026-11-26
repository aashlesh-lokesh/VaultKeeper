"""The one error type every VaultKeeper operation raises for an anticipated failure.

`code` is a stable string (e.g. PATH_OUTSIDE_ROOTS, NOT_TEXT) that tools put in front of the message,
so an MCP client, the agent and tests can all branch on it. The MCP layer (step 6) turns any
VaultError into a ToolError ("<CODE>: <message>"); anything else is a bug.
"""

from __future__ import annotations

INVALID_ARGUMENT = "INVALID_ARGUMENT"


class VaultError(Exception):
    def __init__(self, code: str, message: str, path: str | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.path = path
