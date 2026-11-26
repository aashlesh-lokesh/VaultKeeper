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

### D8. Config loader (`src/vaultkeeper/common/config.py`)
- **Which file is used**, first match wins:

  | Source | Relative paths resolve against | Why |
  |---|---|---|
  | explicit path (e.g. `--config`) | the caller's **current working directory** | it's what a user typing a path on the command line expects |
  | `VAULTKEEPER_CONFIG` (process environment only) | the **project root** | matches `.env.example` (`config/config.yaml`) and works from any CWD |
  | default | `<project root>/config/config.yaml` | zero-config on a fresh checkout |

  The config path itself gets the same string checks as paths inside the YAML: a NUL character, or a
  Windows drive-relative (`C:config.yaml`) or root-relative (`\config.yaml`) path, is rejected for both
  the explicit path and `VAULTKEEPER_CONFIG`, and the error names which source it came from.
  The explicit path accepts any `os.PathLike` and is read with `os.fspath()`; `str()` would return an
  object repr for non-`pathlib` types and select the wrong file.
  An empty or whitespace-only `VAULTKEEPER_CONFIG` counts as unset. The loader does **not** read
  `.env` itself: loading `.env` into the environment is the entry point's job (CLI/LLM client), so the
  loader stays a pure function of (path, environment).
- **Paths inside the YAML** (`allowed_roots`, `db_path`) resolve against the **YAML file's folder**,
  then go through `Path.resolve(strict=False)`. That normalizes `..`, follows any symlinks/junctions
  that already exist, and does not require the path to exist.
- **Read-only, works on a fresh checkout:** the loader never creates `sandbox/` or `data/`, and roots
  don't need to exist yet. *Deviation from the plan*, which said to refuse missing roots: checking that
  a root exists belongs to whatever uses it (PathGuard, step 4), so loading never depends on
  generated folders.
- **Validation:** every problem is collected and reported in one `ConfigError`, so you fix them all in
  one pass. **Nothing escapes as a raw exception:**
  - NUL characters in paths (which would otherwise raise `ValueError`) are reported, naming the setting.
  - An integer too big for a float (`OverflowError`) is reported, naming the setting.
  - An integer over Python's 4,300-digit `int()` limit (`ValueError` *during parsing*) is reported.
  - Filesystem errors while resolving or checking paths are reported.
  - Error messages escape NULs and **never decimal-stringify huge integers**. A hex literal such as
    `0xfff…` bypasses Python's 4,300-digit `int()` limit while parsing, but `str()` of the result would
    raise `ValueError`. Messages estimate the size from `bit_length()` instead ("an integer of about N
    digits"), including in the relationship checks.
- **Duplicate keys are rejected**, both top-level keys (including a repeated section) and keys inside a
  section. Plain PyYAML silently keeps the *last* value, so a second `db_path:` further down the file
  could quietly override the first. A small `SafeLoader` subclass checks each mapping's keys before
  constructing it, using only the existing PyYAML dependency. YAML `<<` merge keys are exempt, since overriding is their purpose.
- **Omitted section = defaults; explicit `null` section = error.** `limits: null`, `limits: ~` and a bare
  `limits:` line are rejected. An empty section header almost always means its settings were
  deleted or mis-indented, and silently falling back to defaults would hide that.
- **Value rules:**
  - Unknown keys are errors, which catches typos like `max_ops_per_bach` that would otherwise be ignored.
  - Integers must be real ints (YAML `true` is a Python `bool`, which is an `int` subclass, so it's rejected explicitly).
  - Integer limits must be ≥ 1 (`llm.max_retries` may be 0). There is no blanket upper cap; each
    consumer is responsible for its own sensible bounds.
  - Float settings accept ints, but must be finite and > 0.
  - Relationships: `read_default_chars ≤ read_max_chars`, `max_search_results ≤ max_search_scanned`,
    `backoff_base_seconds ≤ backoff_max_seconds`.
- **Root and DB safety:**
  - at least one root
  - no filesystem/drive root and no home folder as a root
  - roots must not overlap or repeat
  - Windows drive-relative (`C:foo`) and root-relative (`\foo`) paths are rejected, because joining them to a base silently jumps to another drive or the drive root
  - `db_path` must not be inside, or equal to, any root after resolution (case-insensitive on Windows, junctions followed), so the agent can never move or trash its own transaction log
  - containment uses `os.path.commonpath` on `normcase`d strings, not `startswith`, so `sandbox2` is not "inside" `sandbox`
- **`trash_dir_name`** must be a single, valid Windows folder name, checked on every OS so a config is
  portable (`folder_name_problem()`):
  - none of `< > : " / \ | ? *` and no control characters (including NUL)
  - not `.`/`..`, no leading or trailing spaces, no trailing dot (Windows strips those, which would alias another name)
  - not empty
  - not a reserved device name (`CON PRN AUX NUL CONIN$ CONOUT$ COM1–9 LPT1–9 COM¹²³ LPT¹²³`), even with
    an extension (`NUL.txt`), because Windows treats those as devices, not folders
  - step 4's PathGuard will reuse the same check for new names in rename/mkdir
- **Typed and immutable:** frozen dataclasses (`Config`, `Limits`, `AgentSettings`, `LLMSettings`). Defaults
  live in the dataclasses, so omitted sections still load. Plain dataclasses rather than pydantic:
  pydantic is installed (via `mcp`) but isn't a declared dependency, and the rules fit in a short
  explicit function.
- **`PROJECT_ROOT`** is derived from the module location (`parents[3]`). That's correct for a checkout,
  where uv installs the project in editable mode. If the package were ever installed elsewhere,
  `VAULTKEEPER_CONFIG` or an explicit path still works.
- **Out of scope here:** provider credentials and fallback (LLM client, step 12); root existence and
  marker protection (PathGuard, step 4).

### D9. Read cap vs. the agent's model-input budget
- `limits.read_max_chars = 20000` and `agent.max_tool_result_chars = 8000` are **deliberately different
  and both stay**:
  - `read_max_chars` is the **File Ops server's** hard cap: the most a single `read_text_file` call may
    return to *any* MCP client (the Inspector, a future gateway, the eval harness).
  - `max_tool_result_chars` is the **agent's** budget: how much of any one tool result it puts into the
    LLM's context, which protects the context window and the API's free-tier token limits.
- Consequence: the agent can receive more text than it forwards to the model. **Step 13 must not cut
  silently.** When it truncates a tool result, it reserves room *inside* the 8,000-character budget for an
  explicit indicator (for example `[truncated: showed N of M characters; ask for a smaller range]`), so
  the model knows the content is incomplete. The indicator counts against the budget, so the total
  sent never exceeds 8,000.
- **Alternative considered:** lowering `read_max_chars` to 8,000. Rejected because it ties a server
  limit to one particular client's prompt budget. The two serve different layers.
- No agent code in step 3; this is a requirement recorded for step 13.
