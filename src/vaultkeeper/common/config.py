"""Load and validate config/config.yaml into a typed, immutable Config object.

Which file is used (first match wins):
  1. an explicit path passed by the caller (relative -> the caller's current working directory)
  2. the VAULTKEEPER_CONFIG environment variable (relative -> the project root, as in .env.example)
  3. the repository default <project root>/config/config.yaml

Paths *inside* the YAML (allowed_roots, index_folders, db_path) are resolved against the YAML file's own folder,
so the result never depends on where a process was started from.

The loader only reads. It never creates sandbox/, data/ or anything else, and it does not require
those folders to exist yet (a fresh checkout must load fine). Checking that roots exist is the job
of the component that uses them (PathGuard, step 4).

Every failure, whether a bad file, bad YAML or a bad value, surfaces as ConfigError, never as a
raw ValueError/OverflowError/OSError.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from vaultkeeper.common.exclude import DEFAULT_EXCLUDES, pattern_problem

ENV_VAR = "VAULTKEEPER_CONFIG"

# src/vaultkeeper/common/config.py -> parents[3] is the repository root. The project runs from a
# checkout (uv installs it in editable mode), so this is reliable; see DESIGN_NOTES D8.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_RELATIVE = Path("config") / "config.yaml"
DEFAULT_INDEX_NAME = "vaultkeeper_index.db"
MAX_SEARCH_SCANNED = 4_000

_TOP_LEVEL_KEYS = {
    "allowed_roots",
    "db_path",
    "index_db_path",
    "trash_dir_name",
    "index_folders",
    "index_exclude",
    "limits",
    "agent",
    "llm",
    "rag",
}
# Settings that may be 0. Every other integer setting must be >= 1.
_ZERO_ALLOWED = {"max_retries", "chunk_overlap_chars"}

# Characters Windows forbids in file/folder names, plus device names it reserves (also with any
# extension, e.g. "CON.txt"). Applied on every OS so a config is portable.
_INVALID_NAME_CHARS = set('<>:"/\\|?*')
_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    f"{prefix}{suffix}" for prefix in ("COM", "LPT") for suffix in "123456789¹²³"
}


class ConfigError(Exception):
    """The config file could not be found, read, parsed, or it contains invalid settings."""


@dataclass(frozen=True)
class Limits:
    max_list_entries: int = 500
    max_search_results: int = 200
    max_search_scanned: int = 20000
    read_default_chars: int = 4000
    read_max_chars: int = 20000
    max_ops_per_batch: int = 200
    proposal_ttl_minutes: int = 15


@dataclass(frozen=True)
class AgentSettings:
    max_tool_rounds: int = 15
    max_tool_result_chars: int = 8000


@dataclass(frozen=True)
class LLMSettings:
    max_retries: int = 4
    backoff_base_seconds: float = 1.0
    backoff_max_seconds: float = 20.0
    request_timeout_seconds: float = 60.0


@dataclass(frozen=True)
class RagSettings:
    max_scanned_entries: int = 50_000  # directory entries looked at in one discovery, all folders together
    max_files: int = 5_000  # indexable files returned by one discovery
    max_file_bytes: int = 20_000_000  # larger source files are never opened
    max_pdf_pages: int = 2_000
    max_docx_xml_bytes: int = 50_000_000  # uncompressed size of word/document.xml
    max_extracted_chars: int = 2_000_000  # per file
    chunk_chars: int = 1_200  # hard maximum length of a chunk
    chunk_overlap_chars: int = 200
    max_chunks_per_file: int = 5_000  # also bounds the vectors held in memory for one file
    embedding_dimensions: int = 768  # nomic-embed-text
    embed_batch_size: int = 8  # chunks per request
    embed_max_request_bytes: int = 200_000
    embed_timeout_seconds: float = 300.0  # per request, in total; the first one loads the model
    search_max_query_chars: int = 1_000
    search_default_k: int = 5
    search_max_k: int = 20
    search_candidates: int = 50  # eligible chunks ranked per branch (keyword, vector)
    search_max_scanned: int = 400  # chunks looked at per branch to find them
    search_snippet_chars: int = 400


@dataclass(frozen=True)
class Config:
    config_path: Path  # absolute path of the YAML file that was loaded
    allowed_roots: tuple[Path, ...]  # absolute, resolved; may not exist yet
    db_path: Path  # absolute, resolved; parent may not exist yet
    trash_dir_name: str = ".vaultkeeper_trash"
    limits: Limits = field(default_factory=Limits)
    agent: AgentSettings = field(default_factory=AgentSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    # What RAG may read and search. Independent of allowed_roots, which bounds File Ops only.
    # Empty means indexing is disabled.
    index_folders: tuple[Path, ...] = ()
    index_db_path: Path | None = None  # load_config always sets it; None means default_index_path()
    index_exclude: tuple[str, ...] = DEFAULT_EXCLUDES  # the defaults plus the config's own patterns
    rag: RagSettings = field(default_factory=RagSettings)


# ---------------------------------------------------------------------------------------------
# YAML parsing that rejects duplicate keys
# ---------------------------------------------------------------------------------------------


class _DuplicateKeyError(yaml.constructor.ConstructorError):
    pass


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses duplicate mapping keys (plain PyYAML silently keeps the last one)."""


def _construct_unique_mapping(loader: _StrictLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    seen: set[Any] = set()
    for key_node, _value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":  # "<<" merge keys may legitimately repeat keys
            continue
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in seen
        except TypeError:  # unhashable key: let construct_mapping raise its usual error
            continue
        if duplicate:
            raise _DuplicateKeyError(
                "while constructing a mapping", node.start_mark, f"found duplicate key {key!r}", key_node.start_mark
            )
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


# ---------------------------------------------------------------------------------------------
# Choosing the file
# ---------------------------------------------------------------------------------------------


def select_config_path(
    explicit: str | os.PathLike[str] | None = None, *, environ: Mapping[str, str] | None = None
) -> tuple[Path, str]:
    """Return (absolute config path, human-readable description of where it came from).
    `environ` replaces os.environ for the VAULTKEEPER_CONFIG lookup (the CLI passes os.environ
    merged with .env, without writing .env into its own process environment)."""
    if explicit is not None:
        # os.fspath honors any os.PathLike (str() would give an object repr for non-Path types);
        # fsdecode turns a bytes path into str.
        value = os.fsdecode(os.fspath(explicit))
        if value != "":
            return _resolve_selected(value, Path.cwd(), "explicit path"), "explicit path"

    from_env = (os.environ if environ is None else environ).get(ENV_VAR, "").strip()
    if from_env:  # an empty variable counts as unset
        source = f"{ENV_VAR} environment variable"
        return _resolve_selected(from_env, PROJECT_ROOT, source), source

    return (PROJECT_ROOT / DEFAULT_CONFIG_RELATIVE).resolve(), "default location"


def _resolve_selected(value: str, base_dir: Path, source: str) -> Path:
    problem = path_string_problem(value)
    if problem:
        raise ConfigError(f"config path '{_printable(value)}' (from {source}) {problem}")
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    try:
        return path.resolve()
    except (OSError, ValueError) as exc:
        raise ConfigError(f"config path '{_printable(value)}' (from {source}) is not a valid path: {exc}") from exc


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------


def load_config(path: str | os.PathLike[str] | None = None, *, environ: Mapping[str, str] | None = None) -> Config:
    """Select, read, parse and validate the config. Raises ConfigError with every problem found."""
    config_path, source = select_config_path(path, environ=environ)
    raw = _read_yaml(config_path, source)

    errors: list[str] = []
    for key in sorted(set(raw) - _TOP_LEVEL_KEYS, key=str):  # key=str: YAML keys may be ints
        errors.append(f"{key}: unknown setting")

    base_dir = config_path.parent
    roots = _parse_roots("allowed_roots", raw.get("allowed_roots"), base_dir, errors)
    db_path = _parse_db_path("db_path", raw.get("db_path"), base_dir, roots, errors)
    index_db_path = _parse_index_db_path(raw, base_dir, roots, db_path, errors)
    trash = _parse_trash_dir_name(raw.get("trash_dir_name", Config.trash_dir_name), errors)
    limits = _parse_section(raw, "limits", Limits, errors)
    agent = _parse_section(raw, "agent", AgentSettings, errors)
    llm = _parse_section(raw, "llm", LLMSettings, errors)
    index_folders = _parse_index_folders(raw, base_dir, trash, errors)
    index_exclude = _parse_index_exclude(raw, errors)
    rag = _parse_section(raw, "rag", RagSettings, errors)
    _check_relationships(limits, llm, rag, errors)

    if errors:
        details = "\n".join(f"  - {e}" for e in errors)
        raise ConfigError(f"invalid config {config_path}:\n{details}")

    assert db_path is not None  # guaranteed when there are no errors
    return Config(
        config_path=config_path,
        allowed_roots=tuple(roots),
        db_path=db_path,
        trash_dir_name=trash,
        limits=limits,
        agent=agent,
        llm=llm,
        index_folders=tuple(index_folders),
        index_db_path=index_db_path,
        index_exclude=index_exclude,
        rag=rag,
    )


def _read_yaml(config_path: Path, source: str) -> dict[str, Any]:
    where = f"{config_path} (from {source})"
    try:
        exists, is_file = config_path.exists(), config_path.is_file()
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot access config file {where}: {exc}") from exc
    if not exists:
        raise ConfigError(f"config file not found: {where}")
    if not is_file:
        raise ConfigError(f"config path is not a file: {where}")
    try:
        text = config_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"config file is not valid UTF-8: {where}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"cannot read config file {where}: {exc}") from exc

    try:
        data = yaml.load(text, Loader=_StrictLoader)  # noqa: S506 - _StrictLoader is a SafeLoader
    except _DuplicateKeyError as exc:
        raise ConfigError(f"duplicate key in {where}:\n{exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"malformed YAML in {where}:\n{exc}") from exc
    except ValueError as exc:
        # e.g. an integer with more than 4300 digits: int() refuses it while PyYAML constructs it.
        raise ConfigError(f"malformed YAML in {where}: a value could not be converted: {exc}") from exc

    if data is None:
        raise ConfigError(f"config file is empty: {where}")
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a mapping at the top level, got {type(data).__name__}: {where}")
    return data


# ---------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------


def path_string_problem(value: str) -> str | None:
    """Problems detectable from the string alone, before touching the filesystem."""
    if "\0" in value:
        return "contains a NUL character"
    # On Windows, "C:foo" (drive-relative) and "\foo" (root-relative) are NOT absolute, yet
    # joining them to a base silently jumps to another drive or the drive root.
    path = Path(value)
    if not path.is_absolute() and (path.drive or path.root):
        return "is drive- or root-relative; use an absolute path or a plain relative path"
    return None


def _resolve_yaml_path(label: str, value: Any, base_dir: Path, errors: list[str]) -> Path | None:
    """Validate and resolve a path written in the YAML. resolve(strict=False) follows existing
    symlinks and junctions but does not require the path to exist."""
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{label}: must be a non-empty string")
        return None
    problem = path_string_problem(value)
    if problem:
        errors.append(f"{label}: '{_printable(value)}' {problem}")
        return None
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    try:
        return path.resolve()
    except (OSError, ValueError, RuntimeError) as exc:  # RuntimeError: a symlink loop (before Python 3.13)
        errors.append(f"{label}: '{_printable(value)}' is not a valid path: {exc}")
        return None


def _key(path: Path) -> str:
    """Comparison form: case-folded on Windows, separators normalized."""
    return os.path.normcase(str(path))


def is_within(path: Path, root: Path) -> bool:
    """True if `path` equals `root` or is inside it. Both should already be resolved."""
    p, r = _key(path), _key(root)
    try:
        return os.path.commonpath([p, r]) == r
    except ValueError:  # different drives on Windows
        return False


def _parse_roots(name: str, value: Any, base_dir: Path, errors: list[str]) -> list[Path]:
    """A list of separate, specific folders (allowed_roots or index_folders)."""
    if value is None:
        errors.append(f"{name}: required (a list with at least one folder)")
        return []
    if not isinstance(value, list):
        errors.append(f"{name}: must be a list of folder paths")
        return []
    if not value:
        errors.append(f"{name}: must contain at least one folder")
        return []

    roots: list[Path] = []
    home = Path.home().resolve()
    for i, item in enumerate(value):
        label = f"{name}[{i}]"
        root = _resolve_yaml_path(label, item, base_dir, errors)
        if root is None:
            continue
        if root == Path(root.anchor):
            errors.append(f"{label}: '{root}' is a filesystem/drive root; choose a specific folder")
            continue
        if _key(root) == _key(home):
            errors.append(f"{label}: '{root}' is your home folder; choose a specific folder inside it")
            continue
        roots.append(root)

    for i, a in enumerate(roots):
        for b in roots[i + 1 :]:
            if is_within(a, b) or is_within(b, a):
                errors.append(f"{name}: '{a}' and '{b}' overlap; they must be separate folders")
    return roots


def _parse_index_folders(raw: dict[str, Any], base_dir: Path, trash_dir_name: str, errors: list[str]) -> list[Path]:
    """RAG's read/search scope. Omitted: indexing is disabled. It is validated like allowed_roots but
    independently of them: the two scopes may be equal, overlap, or be unrelated."""
    if "index_folders" not in raw:
        return []
    value = raw["index_folders"]
    if value is None or not isinstance(value, list):
        errors.append("index_folders: must be a list of folder paths (remove it to disable indexing)")
        return []
    if not value:
        errors.append("index_folders: must contain at least one folder (remove it to disable indexing)")
        return []
    folders = _parse_roots("index_folders", value, base_dir, errors)
    for folder in folders:
        if any(part.casefold() == trash_dir_name.casefold() for part in folder.parts):
            errors.append(f"index_folders: '{folder}' is inside a VaultKeeper trash folder")
    return folders


def _parse_index_exclude(raw: dict[str, Any], errors: list[str]) -> tuple[str, ...]:
    if "index_exclude" not in raw:
        return DEFAULT_EXCLUDES
    value = raw["index_exclude"]
    if not isinstance(value, list):
        errors.append("index_exclude: must be a list of patterns (remove it to use only the built-in ones)")
        return DEFAULT_EXCLUDES
    extra: list[str] = []
    for i, pattern in enumerate(value):
        if not isinstance(pattern, str):
            errors.append(f"index_exclude[{i}]: must be a string, got {_printable(pattern)}")
            continue
        problem = pattern_problem(pattern)
        if problem:
            errors.append(f"index_exclude[{i}]: '{_printable(pattern)}' {problem}")
        else:
            extra.append(pattern)
    return (*DEFAULT_EXCLUDES, *extra)


def _parse_db_path(name: str, value: Any, base_dir: Path, roots: list[Path], errors: list[str]) -> Path | None:
    if value is None:
        errors.append(f"{name}: required")
        return None
    db_path = _resolve_yaml_path(name, value, base_dir, errors)
    if db_path is None:
        return None
    try:
        is_dir = db_path.is_dir()
    except (OSError, ValueError) as exc:
        errors.append(f"{name}: '{db_path}' cannot be checked: {exc}")
        return None
    if is_dir:
        errors.append(f"{name}: '{db_path}' is a directory; it must be a file path")
    for root in roots:
        if is_within(db_path, root):
            errors.append(
                f"{name}: '{db_path}' is inside allowed root '{root}'; databases must live "
                "outside every allowed root so the agent cannot move or trash them"
            )
    return db_path


def db_file_paths(path: Path) -> list[Path]:
    """Every file a database at `path` uses: the database, SQLite's side files and the run lock."""
    return [Path(f"{path}{suffix}") for suffix in ("", "-wal", "-shm", "-journal", ".run.lock")]


def db_files(path: Path) -> set[str]:
    """db_file_paths as comparison keys."""
    return {_key(p) for p in db_file_paths(path)}


def default_index_path(db_path: Path) -> Path:
    """Next to the log. A log that already uses that name (valid before the index existed) gets an
    index name derived from its own, which can't collide."""
    default = db_path.with_name(DEFAULT_INDEX_NAME)
    if db_files(default) & db_files(db_path):
        return db_path.with_name(f"{db_path.name}.rag-index.db")
    return default


def _parse_index_db_path(
    raw: dict[str, Any], base_dir: Path, roots: list[Path], db_path: Path | None, errors: list[str]
) -> Path | None:
    if "index_db_path" in raw:
        value = raw["index_db_path"]
        if value is None:
            errors.append("index_db_path: must be a non-empty string (remove it to use the default)")
            return None
        resolved = _parse_db_path("index_db_path", value, base_dir, roots, errors)
        if resolved is None:
            return None
        index = _unresolved_name(base_dir / value)  # (an absolute `value` replaces base_dir)
        for root in roots:
            if is_within(index, root) and not is_within(resolved, root):  # the latter is already reported
                errors.append(f"index_db_path: '{index}' is inside allowed root '{root}'")
        if db_path is not None and (db_files(index) | db_files(resolved)) & db_files(db_path):
            errors.append(f"index_db_path: '{index}' must not share files with db_path '{db_path}'")
        return index
    return None if db_path is None else default_index_path(db_path)


def _unresolved_name(path: Path) -> Path:
    """`path` with its folder resolved but its last component as written. The index must not be a link
    (store.index_path refuses one), which nobody could see any more after resolving it."""
    if path.name in ("", ".."):
        return path.resolve()  # not a file name; resolving names the folder, which is reported or refused
    return path.parent.resolve() / path.name


def folder_name_problem(name: str) -> str | None:
    """Why `name` is not a safe single folder name on Windows (and therefore everywhere), or None."""
    if name == "":
        return "must not be empty"
    if name in {".", ".."}:
        return "must not be '.' or '..'"
    if any(c in _INVALID_NAME_CHARS or ord(c) < 32 for c in name):
        return 'must not contain slashes, < > : " | ? * or control characters'
    if name != name.strip():
        return "must not start or end with spaces"
    if name.endswith("."):
        return "must not end with a dot (Windows strips it, which aliases another name)"
    stem = name.split(".", 1)[0].rstrip(" ").upper()
    if stem in _RESERVED_NAMES:
        return f"uses the reserved Windows device name '{stem}'"
    return None


def _parse_trash_dir_name(value: Any, errors: list[str]) -> str:
    default = Config.trash_dir_name
    if not isinstance(value, str) or not value.strip():
        errors.append("trash_dir_name: must be a non-empty string")
        return default
    problem = folder_name_problem(value)
    if problem:
        errors.append(f"trash_dir_name: '{_printable(value)}' must be a single folder name; it {problem}")
        return default
    return value


# ---------------------------------------------------------------------------------------------
# Numeric sections
# ---------------------------------------------------------------------------------------------


def _printable(value: Any) -> str:
    """Short, safe text for error messages (no NULs, no 4000-digit numbers)."""
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) >= 10**15:
        # Never decimal-stringify a huge int: str() raises ValueError past 4300 digits, and a hex
        # YAML literal can produce such an int. Estimate the size from the bit length instead.
        digits = int(abs(value).bit_length() * math.log10(2)) + 1
        return f"{'a negative' if value < 0 else 'an'} integer of about {digits} digits"
    text = value if isinstance(value, str) else repr(value)
    text = text.replace("\0", "\\0")
    return text if len(text) <= 80 else text[:77] + "..."


def _parse_section(raw: dict[str, Any], name: str, cls: type, errors: list[str]) -> Any:
    """Build a settings dataclass from raw[name]. An omitted section uses the defaults; an
    explicit `null` (including an empty `limits:` line) is an error, because it is almost always
    a section whose settings were deleted or mis-indented."""
    if name not in raw:
        return cls()
    section = raw[name]
    if section is None:
        errors.append(f"{name}: must be a mapping of settings, got null (remove the line to use the defaults)")
        return cls()
    if not isinstance(section, dict):
        errors.append(f"{name}: must be a mapping of settings")
        return cls()

    known = {f.name: f for f in fields(cls)}
    for key in sorted(set(section) - set(known), key=str):
        errors.append(f"{name}.{key}: unknown setting")

    values: dict[str, Any] = {}
    for key, f in known.items():
        if key not in section:
            continue
        label = f"{name}.{key}"
        value = section[key]
        if isinstance(f.default, float):
            number = _parse_positive_float(label, value, errors)
            if number is not None:
                values[key] = number
        else:
            minimum = 0 if key in _ZERO_ALLOWED else 1
            if isinstance(value, bool) or not isinstance(value, int):
                errors.append(f"{label}: must be a whole number, got {_printable(value)}")
            elif value < minimum:
                errors.append(f"{label}: must be at least {minimum}, got {_printable(value)}")
            else:
                values[key] = value
    return cls(**values)


def _parse_positive_float(label: str, value: Any, errors: list[str]) -> float | None:
    # YAML reads "20" as int; accept ints for float settings. bool is an int subclass, so reject it.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"{label}: must be a number, got {_printable(value)}")
        return None
    try:
        number = float(value)
    except OverflowError:  # an int too large for a float, e.g. 10**400
        errors.append(f"{label}: is too large, got {_printable(value)}")
        return None
    if not math.isfinite(number):
        errors.append(f"{label}: must be a number, got {_printable(value)}")
        return None
    if number <= 0:
        errors.append(f"{label}: must be greater than 0, got {_printable(value)}")
        return None
    return number


def _check_relationships(limits: Limits, llm: LLMSettings, rag: RagSettings, errors: list[str]) -> None:
    # _printable: these ints have no upper bound, so never format them with plain f-strings.
    if limits.read_default_chars > limits.read_max_chars:
        errors.append(
            f"limits.read_default_chars ({_printable(limits.read_default_chars)}) must be <= "
            f"limits.read_max_chars ({_printable(limits.read_max_chars)})"
        )
    if limits.max_search_results > limits.max_search_scanned:
        errors.append(
            f"limits.max_search_results ({_printable(limits.max_search_results)}) must be <= "
            f"limits.max_search_scanned ({_printable(limits.max_search_scanned)})"
        )
    if llm.backoff_base_seconds > llm.backoff_max_seconds:
        errors.append(
            f"llm.backoff_base_seconds ({llm.backoff_base_seconds}) must be <= "
            f"llm.backoff_max_seconds ({llm.backoff_max_seconds})"
        )
    # Overlap above half a chunk would make each chunk advance very little, multiplying the chunk count.
    if rag.chunk_overlap_chars * 2 > rag.chunk_chars:
        errors.append(
            f"rag.chunk_overlap_chars ({_printable(rag.chunk_overlap_chars)}) must be at most half of "
            f"rag.chunk_chars ({_printable(rag.chunk_chars)})"
        )
    if rag.max_files > rag.max_scanned_entries:
        errors.append(
            f"rag.max_files ({_printable(rag.max_files)}) must be <= "
            f"rag.max_scanned_entries ({_printable(rag.max_scanned_entries)})"
        )
    ordered = ("search_default_k", "search_max_k", "search_candidates", "search_max_scanned")
    for smaller, larger in zip(ordered, ordered[1:]):
        if getattr(rag, smaller) > getattr(rag, larger):
            errors.append(
                f"rag.{smaller} ({_printable(getattr(rag, smaller))}) must be <= "
                f"rag.{larger} ({_printable(getattr(rag, larger))})"
            )
    if rag.search_max_scanned > MAX_SEARCH_SCANNED:
        errors.append(
            f"rag.search_max_scanned ({_printable(rag.search_max_scanned)}) must be at most {MAX_SEARCH_SCANNED} "
            "(sqlite-vec returns at most 4096 neighbors)"
        )
