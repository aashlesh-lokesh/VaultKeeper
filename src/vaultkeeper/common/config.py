"""Load and validate config/config.yaml into a typed, immutable Config object.

Which file is used (first match wins):
  1. an explicit path passed by the caller (relative -> the caller's current working directory)
  2. the VAULTKEEPER_CONFIG environment variable (relative -> the project root, as in .env.example)
  3. the repository default <project root>/config/config.yaml

Paths *inside* the YAML (allowed_roots, db_path) are resolved against the YAML file's own folder,
so the result never depends on where a process was started from.

The loader only reads. It never creates sandbox/, data/ or anything else, and it does not require
those folders to exist yet (a fresh checkout must load fine). Checking that roots exist is the job
of the component that uses them (PathGuard, step 4).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

ENV_VAR = "VAULTKEEPER_CONFIG"

# src/vaultkeeper/common/config.py -> parents[3] is the repository root. The project runs from a
# checkout (uv installs it in editable mode), so this is reliable; see DESIGN_NOTES D8.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_RELATIVE = Path("config") / "config.yaml"

_TOP_LEVEL_KEYS = {"allowed_roots", "db_path", "trash_dir_name", "limits", "agent", "llm"}
# Settings that may be 0. Every other integer setting must be >= 1.
_ZERO_ALLOWED = {"max_retries"}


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
class Config:
    config_path: Path  # absolute path of the YAML file that was loaded
    allowed_roots: tuple[Path, ...]  # absolute, resolved; may not exist yet
    db_path: Path  # absolute, resolved; parent may not exist yet
    trash_dir_name: str = ".vaultkeeper_trash"
    limits: Limits = field(default_factory=Limits)
    agent: AgentSettings = field(default_factory=AgentSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)


# ---------------------------------------------------------------------------------------------
# Choosing the file
# ---------------------------------------------------------------------------------------------


def select_config_path(explicit: str | os.PathLike[str] | None = None) -> tuple[Path, str]:
    """Return (absolute config path, human-readable description of where it came from)."""
    if explicit is not None and str(explicit) != "":
        path = Path(explicit)
        if not path.is_absolute():
            path = Path.cwd() / path
        return path.resolve(), "explicit path"

    from_env = os.environ.get(ENV_VAR, "").strip()
    if from_env:  # an empty variable counts as unset
        path = Path(from_env)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve(), f"{ENV_VAR} environment variable"

    return (PROJECT_ROOT / DEFAULT_CONFIG_RELATIVE).resolve(), "default location"


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Select, read, parse and validate the config. Raises ConfigError with every problem found."""
    config_path, source = select_config_path(path)
    raw = _read_yaml(config_path, source)

    errors: list[str] = []
    for key in sorted(set(raw) - _TOP_LEVEL_KEYS, key=str):  # key=str: YAML keys may be ints
        errors.append(f"{key}: unknown setting")

    base_dir = config_path.parent
    roots = _parse_roots(raw.get("allowed_roots"), base_dir, errors)
    db_path = _parse_db_path(raw.get("db_path"), base_dir, roots, errors)
    trash = _parse_trash_dir_name(raw.get("trash_dir_name", Config.trash_dir_name), errors)
    limits = _parse_section(raw, "limits", Limits, errors)
    agent = _parse_section(raw, "agent", AgentSettings, errors)
    llm = _parse_section(raw, "llm", LLMSettings, errors)
    _check_relationships(limits, llm, errors)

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
    )


def _read_yaml(config_path: Path, source: str) -> dict[str, Any]:
    where = f"{config_path} (from {source})"
    if not config_path.exists():
        raise ConfigError(f"config file not found: {where}")
    if not config_path.is_file():
        raise ConfigError(f"config path is not a file: {where}")
    try:
        text = config_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"config file is not valid UTF-8: {where}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"cannot read config file {where}: {exc}") from exc

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"malformed YAML in {where}:\n{exc}") from exc

    if data is None:
        raise ConfigError(f"config file is empty: {where}")
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a mapping at the top level, got {type(data).__name__}: {where}")
    return data


# ---------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------


def _resolve_config_path(value: str, base_dir: Path) -> Path:
    """Resolve a path written in the YAML. resolve(strict=False) follows existing symlinks and
    junctions but does not require the path to exist."""
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _is_drive_or_root_relative(value: str) -> bool:
    # On Windows, "C:foo" (drive-relative) and "\foo" (root-relative) are NOT absolute, yet
    # joining them to a base silently jumps to another drive or the drive root.
    path = Path(value)
    return not path.is_absolute() and bool(path.drive or path.root)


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


def _parse_roots(value: Any, base_dir: Path, errors: list[str]) -> list[Path]:
    if value is None:
        errors.append("allowed_roots: required (a list with at least one folder)")
        return []
    if not isinstance(value, list):
        errors.append("allowed_roots: must be a list of folder paths")
        return []
    if not value:
        errors.append("allowed_roots: must contain at least one folder")
        return []

    roots: list[Path] = []
    home = Path.home().resolve()
    for i, item in enumerate(value):
        label = f"allowed_roots[{i}]"
        if not isinstance(item, str) or not item.strip():
            errors.append(f"{label}: must be a non-empty string")
            continue
        if _is_drive_or_root_relative(item):
            errors.append(f"{label}: '{item}' is drive- or root-relative; use an absolute path or one relative to the config file")
            continue
        root = _resolve_config_path(item, base_dir)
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
                errors.append(f"allowed_roots: '{a}' and '{b}' overlap; roots must be separate folders")
    return roots


def _parse_db_path(value: Any, base_dir: Path, roots: list[Path], errors: list[str]) -> Path | None:
    if value is None:
        errors.append("db_path: required")
        return None
    if not isinstance(value, str) or not value.strip():
        errors.append("db_path: must be a non-empty string")
        return None
    if _is_drive_or_root_relative(value):
        errors.append(f"db_path: '{value}' is drive- or root-relative; use an absolute path or one relative to the config file")
        return None
    db_path = _resolve_config_path(value, base_dir)
    if db_path.is_dir():
        errors.append(f"db_path: '{db_path}' is a directory; it must be a file path")
    for root in roots:
        if is_within(db_path, root):
            errors.append(
                f"db_path: '{db_path}' is inside allowed root '{root}'; the transaction log must live "
                "outside every allowed root so the agent cannot move or trash it"
            )
    return db_path


def _parse_trash_dir_name(value: Any, errors: list[str]) -> str:
    default = Config.trash_dir_name
    if not isinstance(value, str) or not value.strip():
        errors.append("trash_dir_name: must be a non-empty string")
        return default
    bad = (
        value in {".", ".."}
        or any(sep in value for sep in ("/", "\\", ":", "\0"))
        or value != value.strip()
        or value.endswith(".")
    )
    if bad:
        errors.append(
            f"trash_dir_name: '{value}' must be a single folder name (no slashes, colons, "
            "'.', '..', or leading/trailing spaces or a trailing dot)"
        )
        return default
    return value


# ---------------------------------------------------------------------------------------------
# Numeric sections
# ---------------------------------------------------------------------------------------------


def _parse_section(raw: dict[str, Any], name: str, cls: type, errors: list[str]) -> Any:
    """Build a settings dataclass from raw[name]. Omitted keys keep their defaults."""
    section = raw.get(name)
    if section is None:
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
        minimum = 0 if key in _ZERO_ALLOWED else 1
        if isinstance(f.default, float):
            # YAML reads "20" as int; accept ints for float settings. bool is an int subclass, so reject it.
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                errors.append(f"{label}: must be a number, got {value!r}")
            elif value <= 0:
                errors.append(f"{label}: must be greater than 0, got {value!r}")
            else:
                values[key] = float(value)
        else:
            if isinstance(value, bool) or not isinstance(value, int):
                errors.append(f"{label}: must be a whole number, got {value!r}")
            elif value < minimum:
                errors.append(f"{label}: must be at least {minimum}, got {value!r}")
            else:
                values[key] = value
    return cls(**values)


def _check_relationships(limits: Limits, llm: LLMSettings, errors: list[str]) -> None:
    if limits.read_default_chars > limits.read_max_chars:
        errors.append(
            f"limits.read_default_chars ({limits.read_default_chars}) must be <= "
            f"limits.read_max_chars ({limits.read_max_chars})"
        )
    if limits.max_search_results > limits.max_search_scanned:
        errors.append(
            f"limits.max_search_results ({limits.max_search_results}) must be <= "
            f"limits.max_search_scanned ({limits.max_search_scanned})"
        )
    if llm.backoff_base_seconds > llm.backoff_max_seconds:
        errors.append(
            f"llm.backoff_base_seconds ({llm.backoff_base_seconds}) must be <= "
            f"llm.backoff_max_seconds ({llm.backoff_max_seconds})"
        )
