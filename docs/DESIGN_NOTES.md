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

### D6. Sandbox generator (`scripts/make_sandbox.py`)
- **Deterministic:** a fixed seed (`SEED = 42`) drives every byte, and mtimes come from a **fixed
  window** (2023-01-01 to 2026-06-30), not "the last N years from now". Two builds are byte- and
  mtime-identical, which a test checks. Phase 5 eval can rebuild exactly the same starting state.
  Archives embed fixed timestamps too, because zip/tar would otherwise store "now".
- **Write confinement, three independent layers:**
  1. The CLI has no path option; it always targets `<project>/sandbox`. `build_sandbox()` (used by
     tests with `tmp_path`) refuses any target folder not named `sandbox`, or a symlink/junction.
  2. Every write goes through `_ensure_inside()`, which canonicalizes the path and checks containment.
     This catches bugs such as a `..` in a generated name.
  3. `--reset` deletes only a folder containing the `.vaultkeeper_sandbox` marker. A test checks that a
     folder without it is left untouched.
- **Real files vs placeholders (no new dependencies):** TXT/MD/CSV/JSON/PY/LOG, **PDF** (hand-written
  objects plus xref table; PDF is a text format), **DOCX** (a zip of three XML parts), ZIP, TAR.GZ,
  PNG (zlib + CRC chunks) and GIF are **real, valid files**. **JPG, MP3, MP4, XLSX, PPTX, BIN and the
  Office lock file are placeholders**: correct extension and magic bytes, random payload. Phase 1 only
  looks at names and metadata; Phase 2 indexes PDF/DOCX/MD/TXT, which are all real.
- **Deliberate mess, so filters and conflicts get exercised:**
  - duplicate names in different folders (`notes.txt` ×3, `report.docx` ×2, `assignment1.py` ×2)
  - a case-only clash across folders (`Downloads/report.pdf` vs `Desktop/Report.pdf`,
    `IMG_0042.JPG` vs `img_0042.jpg`): merging them must hit a case-insensitive CONFLICT on Windows
  - duplicate-looking names in one folder (`invoice_2024 (1).pdf`, `- Copy`)
  - spaces, `& # [ ] ( )`, en dash, accents, Japanese, emoji, a name over 100 chars
  - a 0-byte file, a ~2 MB file, and 3 empty folders
- **Deviation from the plan:** the `--path`, `--seed` and `--clear-history` flags were dropped. A path
  flag contradicts "only ever write inside sandbox/", and a seed flag would undermine reproducibility.
- **Follow-up for step 4:** the marker file sits inside the allowed root. PathGuard should treat it as
  protected, or the agent could trash it and block `--reset`.

### D7. LLM model during development
- `GROQ_MODEL=openai/gpt-oss-20b` is the **development** model. One model will be fixed (and recorded
  here) **before the Phase 5 eval**, so results are comparable across runs.
