# Design Notes

A running log of key decisions: what was chosen, what else was considered, and why.
Newest phase at the bottom.

## Phase 1: File Ops server, transaction log, CLI agent

### D1. Repository layout
- **Decision:** the `VaultKeeper/` folder is the repo root, using a `src/` layout. Only the Phase 1
  packages exist (`common`, `fileops`, `agent`); `rag/` and `shield/` are added in their phases.
- **Why:** with a `src/` layout, tests import the *installed* package, not whatever happens to be in
  the working directory, so packaging bugs surface early.

### D2. Tooling: uv, Python 3.12, `requires-python >= 3.11`
- **Decision:** uv manages the venv and lockfile (`uv.lock` is committed). Exact versions live
  in the lockfile; `pyproject.toml` only has lower bounds.
- **Why:** reproducible installs on any machine with one command (`uv sync`).

### D3. MCP SDK is v2 (`mcp>=2.3`)
- uv resolved `mcp 2.3.0`. In v2, `FastMCP` was renamed to `MCPServer`
  (`from mcp.server.mcpserver import MCPServer`). Its `ToolError` semantics are unchanged:
  raising it returns `isError=true` with our message, while any other exception is reported to the
  client only as a generic "Error executing tool".
- `mcp.Client` accepts an `MCPServer` instance directly, so tests talk to the server **in-process**
  through the real protocol without spawning a subprocess.
- **Alternative considered:** pinning `mcp<2` to match older tutorials. Rejected because new code
  should target the current SDK.

### D4. Async tests without `pytest-asyncio`
- `anyio` (already a dependency of `mcp`) ships a pytest plugin (`@pytest.mark.anyio`), so no
  extra dependency is needed.

### D5. Secrets and config separation
- `.env` holds secrets and provider choice only. `config/config.yaml` holds behavior (roots, limits).
- Relative paths in `config.yaml` resolve against the config file's folder, never the CWD, so the
  CLI, the MCP Inspector and tests all resolve the same paths.
- The SQLite transaction log lives in `data/`, **outside** `allowed_roots`, so the agent cannot
  move or trash its own audit trail.
