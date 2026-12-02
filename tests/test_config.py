"""Tests for vaultkeeper.common.config. All files live under tmp_path; the real sandbox is never touched."""

from __future__ import annotations

import dataclasses
import os
import subprocess
from pathlib import Path

import pytest

from vaultkeeper.common import config as cfg
from vaultkeeper.common.config import AgentSettings, ConfigError, Limits, LLMSettings, load_config, select_config_path

windows_only = pytest.mark.skipif(os.name != "nt", reason="Windows-specific path behavior")

MINIMAL = """\
allowed_roots:
  - ../sandbox
db_path: ../data/vaultkeeper.db
"""


@pytest.fixture(autouse=True)
def _no_env_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must not depend on a VAULTKEEPER_CONFIG set in the developer's shell."""
    monkeypatch.delenv(cfg.ENV_VAR, raising=False)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A fake fresh checkout: <project>/config/ exists, sandbox/ and data/ do not."""
    root = tmp_path / "project"
    (root / "config").mkdir(parents=True)
    return root


def write_config(project: Path, text: str, name: str = "config.yaml") -> Path:
    path = project / "config" / name
    path.write_text(text, encoding="utf-8")
    return path


def error_of(path: Path | str | None = None) -> str:
    with pytest.raises(ConfigError) as info:
        load_config(path)
    return str(info.value)


# --- choosing the config file ----------------------------------------------------------------


def test_explicit_path_wins_over_env(project: Path, monkeypatch: pytest.MonkeyPatch):
    explicit = write_config(project, MINIMAL, "explicit.yaml")
    other = write_config(project, MINIMAL, "other.yaml")
    monkeypatch.setenv(cfg.ENV_VAR, str(other))
    path, source = select_config_path(explicit)
    assert path == explicit.resolve()
    assert source == "explicit path"


def test_env_used_when_no_explicit_path(project: Path, monkeypatch: pytest.MonkeyPatch):
    from_env = write_config(project, MINIMAL, "env.yaml")
    monkeypatch.setenv(cfg.ENV_VAR, str(from_env))
    path, source = select_config_path()
    assert path == from_env.resolve()
    assert cfg.ENV_VAR in source


def test_default_used_when_nothing_set(project: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cfg, "PROJECT_ROOT", project)
    path, source = select_config_path()
    assert path == (project / "config" / "config.yaml").resolve()
    assert source == "default location"


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_env_var_counts_as_unset(project: Path, monkeypatch: pytest.MonkeyPatch, value: str):
    monkeypatch.setattr(cfg, "PROJECT_ROOT", project)
    monkeypatch.setenv(cfg.ENV_VAR, value)
    path, source = select_config_path()
    assert source == "default location"


def test_relative_explicit_path_resolves_against_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    path, _ = select_config_path("settings/vk.yaml")
    assert path == (work / "settings" / "vk.yaml").resolve()


def test_relative_env_path_resolves_against_project_root_not_cwd(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(cfg, "PROJECT_ROOT", project)
    monkeypatch.setenv(cfg.ENV_VAR, "config/custom.yaml")
    path, _ = select_config_path()
    assert path == (project / "config" / "custom.yaml").resolve()


def test_repository_default_config_loads(monkeypatch: pytest.MonkeyPatch):
    """The committed config/config.yaml is valid and points at <repo>/sandbox and <repo>/data. Read-only."""
    data_dir = cfg.PROJECT_ROOT / "data"
    data_existed = data_dir.exists()
    config = load_config()
    assert config.config_path == (cfg.PROJECT_ROOT / "config" / "config.yaml").resolve()
    assert config.allowed_roots == ((cfg.PROJECT_ROOT / "sandbox").resolve(),)
    assert config.db_path == (cfg.PROJECT_ROOT / "data" / "vaultkeeper.db").resolve()
    assert data_dir.exists() == data_existed  # loading never creates data/


# --- path resolution -------------------------------------------------------------------------


def test_yaml_paths_resolve_against_yaml_folder(project: Path):
    config = load_config(write_config(project, MINIMAL))
    assert config.allowed_roots == ((project / "sandbox").resolve(),)
    assert config.db_path == (project / "data" / "vaultkeeper.db").resolve()


def test_same_result_from_different_working_directories(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = write_config(project, MINIMAL)
    results = []
    for name in ("cwd_a", "cwd_b"):
        cwd = tmp_path / name
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        results.append(load_config(path))
    assert results[0] == results[1]
    assert results[0].allowed_roots == ((project / "sandbox").resolve(),)


def test_absolute_paths_in_yaml_are_kept(project: Path, tmp_path: Path):
    root = tmp_path / "abs_root"
    db = tmp_path / "abs_data" / "log.db"
    config = load_config(write_config(project, f"allowed_roots:\n  - '{root}'\ndb_path: '{db}'\n"))
    assert config.allowed_roots == (root.resolve(),)
    assert config.db_path == db.resolve()


def test_dotdot_in_yaml_paths_is_normalized(project: Path):
    text = "allowed_roots:\n  - ../x/../sandbox\ndb_path: ../data/./sub/../vaultkeeper.db\n"
    config = load_config(write_config(project, text))
    assert config.allowed_roots == ((project / "sandbox").resolve(),)
    assert config.db_path == (project / "data" / "vaultkeeper.db").resolve()


def test_fresh_checkout_loads_without_creating_folders(project: Path):
    load_config(write_config(project, MINIMAL))
    assert not (project / "sandbox").exists()
    assert not (project / "data").exists()


def test_multiple_roots_are_supported(project: Path):
    text = "allowed_roots:\n  - ../sandbox\n  - ../photos\ndb_path: ../data/vk.db\n"
    config = load_config(write_config(project, text))
    assert config.allowed_roots == ((project / "sandbox").resolve(), (project / "photos").resolve())


# --- typed values and defaults -----------------------------------------------------------------


def test_defaults_when_optional_settings_omitted(project: Path):
    config = load_config(write_config(project, MINIMAL))
    assert config.trash_dir_name == ".vaultkeeper_trash"
    assert config.limits == Limits()
    assert config.agent == AgentSettings()
    assert config.llm == LLMSettings()


def test_partial_section_keeps_other_defaults(project: Path):
    config = load_config(write_config(project, MINIMAL + "limits:\n  max_ops_per_batch: 50\n"))
    assert config.limits.max_ops_per_batch == 50
    assert config.limits.read_max_chars == Limits().read_max_chars


def test_repository_config_values_parse_with_types(project: Path):
    text = (cfg.PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8")
    config = load_config(write_config(project, text))
    assert config.limits.read_default_chars == 4000
    assert config.limits.proposal_ttl_minutes == 15
    assert config.agent.max_tool_rounds == 15
    # YAML reads "20" as an int; float settings are normalized to float.
    assert config.llm.backoff_max_seconds == 20.0 and isinstance(config.llm.backoff_max_seconds, float)
    assert isinstance(config.llm.request_timeout_seconds, float)


def test_max_retries_may_be_zero(project: Path):
    config = load_config(write_config(project, MINIMAL + "llm:\n  max_retries: 0\n"))
    assert config.llm.max_retries == 0


def test_config_is_immutable(project: Path):
    config = load_config(write_config(project, MINIMAL))
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.db_path = Path("elsewhere.db")  # type: ignore[misc]


# --- file-level errors ---------------------------------------------------------------------------


def test_missing_explicit_file(project: Path):
    message = error_of(project / "config" / "nope.yaml")
    assert "not found" in message and "explicit path" in message


def test_missing_file_from_env_names_the_variable(project: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(cfg.ENV_VAR, str(project / "config" / "nope.yaml"))
    message = error_of()
    assert "not found" in message and cfg.ENV_VAR in message


def test_directory_instead_of_file(project: Path):
    assert "not a file" in error_of(project / "config")


def test_unreadable_file(project: Path, monkeypatch: pytest.MonkeyPatch):
    path = write_config(project, MINIMAL)

    def deny(self: Path, *args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "read_text", deny)
    assert "cannot read" in error_of(path)


def test_invalid_utf8(project: Path):
    path = project / "config" / "config.yaml"
    path.write_bytes(b"allowed_roots:\n  - \xff\xfe\n")
    assert "UTF-8" in error_of(path)


@pytest.mark.parametrize(
    "text",
    ["allowed_roots: [unclosed\n", "allowed_roots:\n  - a\n bad_indent: 1\n", "db_path: 'unterminated\n"],
)
def test_malformed_yaml(project: Path, text: str):
    assert "malformed YAML" in error_of(write_config(project, text))


@pytest.mark.parametrize("text, expected", [("", "empty"), ("# only a comment\n", "empty"), ("- a\n- b\n", "mapping")])
def test_empty_or_non_mapping_file(project: Path, text: str, expected: str):
    assert expected in error_of(write_config(project, text))


# --- invalid settings ------------------------------------------------------------------------------


def test_unknown_keys_are_rejected(project: Path):
    text = MINIMAL + "allowed_root: typo\nlimits:\n  max_ops_per_bach: 5\n"
    message = error_of(write_config(project, text))
    assert "allowed_root: unknown setting" in message
    assert "limits.max_ops_per_bach: unknown setting" in message


@pytest.mark.parametrize(
    "roots_yaml, expected",
    [
        ("", "allowed_roots: required"),
        ("allowed_roots: []\n", "at least one"),
        ("allowed_roots: ../sandbox\n", "must be a list"),
        ("allowed_roots:\n  - ''\n", "non-empty string"),
        ("allowed_roots:\n  - 42\n", "non-empty string"),
    ],
)
def test_invalid_allowed_roots(project: Path, roots_yaml: str, expected: str):
    message = error_of(write_config(project, roots_yaml + "db_path: ../data/vk.db\n"))
    assert expected in message


def test_filesystem_root_is_rejected_as_allowed_root(project: Path, tmp_path: Path):
    anchor = Path(tmp_path.anchor)
    text = f"allowed_roots:\n  - '{anchor}'\ndb_path: ../data/vk.db\n"
    assert "filesystem/drive root" in error_of(write_config(project, text))


def test_home_folder_is_rejected_as_allowed_root(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("USERPROFILE", str(home))  # Windows
    monkeypatch.setenv("HOME", str(home))  # POSIX
    text = f"allowed_roots:\n  - '{home}'\ndb_path: ../data/vk.db\n"
    assert "home folder" in error_of(write_config(project, text))


@pytest.mark.parametrize("second", ["../sandbox/photos", "../sandbox", "../x/../sandbox"])
def test_overlapping_or_duplicate_roots_are_rejected(project: Path, second: str):
    text = f"allowed_roots:\n  - ../sandbox\n  - {second}\ndb_path: ../data/vk.db\n"
    assert "overlap" in error_of(write_config(project, text))


@windows_only
@pytest.mark.parametrize("value", ["C:foo", "\\foo"])  # drive-relative, root-relative
def test_drive_or_root_relative_paths_are_rejected(project: Path, value: str):
    text = f"allowed_roots:\n  - '{value}'\ndb_path: '{value}\\vk.db'\n"
    message = error_of(write_config(project, text))
    assert "allowed_roots[0]" in message and "drive- or root-relative" in message
    assert "db_path" in message


@pytest.mark.parametrize("db", ["../sandbox/vk.db", "../sandbox/deep/er/vk.db", "../data/../sandbox/vk.db", "../sandbox"])
def test_db_inside_allowed_root_is_rejected(project: Path, db: str):
    text = f"allowed_roots:\n  - ../sandbox\ndb_path: {db}\n"
    assert "inside allowed root" in error_of(write_config(project, text))


@windows_only
def test_db_inside_root_with_different_case_is_rejected(project: Path):
    text = "allowed_roots:\n  - ../sandbox\ndb_path: ../SANDBOX/vk.db\n"
    assert "inside allowed root" in error_of(write_config(project, text))


@windows_only
def test_db_inside_root_through_junction_is_rejected(project: Path):
    sandbox = project / "sandbox"
    sandbox.mkdir()
    link = project / "innocent_data"
    result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(sandbox)], capture_output=True)
    if result.returncode != 0:
        pytest.skip("could not create a junction on this machine")
    text = "allowed_roots:\n  - ../sandbox\ndb_path: ../innocent_data/vk.db\n"
    assert "inside allowed root" in error_of(write_config(project, text))


def test_db_in_sibling_folder_with_shared_prefix_is_allowed(project: Path):
    # "sandbox2" starts with "sandbox" but is NOT inside it (the naive startswith trap).
    config = load_config(write_config(project, "allowed_roots:\n  - ../sandbox\ndb_path: ../sandbox2/vk.db\n"))
    assert config.db_path == (project / "sandbox2" / "vk.db").resolve()


@pytest.mark.parametrize("db_yaml, expected", [("", "db_path: required"), ("db_path: ''\n", "non-empty string"), ("db_path: 5\n", "non-empty string")])
def test_invalid_db_path(project: Path, db_yaml: str, expected: str):
    assert expected in error_of(write_config(project, "allowed_roots:\n  - ../sandbox\n" + db_yaml))


def test_db_path_that_is_a_directory_is_rejected(project: Path):
    (project / "data").mkdir()
    text = "allowed_roots:\n  - ../sandbox\ndb_path: ../data\n"
    assert "is a directory" in error_of(write_config(project, text))


@pytest.mark.parametrize("name", ["''", "a/b", "'a\\b'", "..", ".", "'C:'", "' trash'", "'trash '", "trash.", "123"])
def test_trash_dir_name_must_be_a_single_folder_name(project: Path, name: str):
    message = error_of(write_config(project, MINIMAL + f"trash_dir_name: {name}\n"))
    assert "trash_dir_name" in message


@pytest.mark.parametrize(
    "section, key, value, expected",
    [
        ("limits", "max_list_entries", "0", "at least 1"),
        ("limits", "max_list_entries", "-5", "at least 1"),
        ("limits", "max_list_entries", "'500'", "whole number"),
        ("limits", "max_list_entries", "true", "whole number"),
        ("limits", "max_list_entries", "1.5", "whole number"),
        ("limits", "proposal_ttl_minutes", "null", "whole number"),
        ("agent", "max_tool_rounds", "0", "at least 1"),
        ("llm", "max_retries", "-1", "at least 0"),
        ("llm", "backoff_base_seconds", "0", "greater than 0"),
        ("llm", "backoff_base_seconds", "-1.0", "greater than 0"),
        ("llm", "request_timeout_seconds", ".inf", "must be a number"),
        ("llm", "request_timeout_seconds", "fast", "must be a number"),
        ("llm", "request_timeout_seconds", "false", "must be a number"),
    ],
)
def test_invalid_numeric_settings(project: Path, section: str, key: str, value: str, expected: str):
    message = error_of(write_config(project, MINIMAL + f"{section}:\n  {key}: {value}\n"))
    assert f"{section}.{key}" in message and expected in message


@pytest.mark.parametrize("section", ["limits", "agent", "llm"])
def test_section_must_be_a_mapping(project: Path, section: str):
    assert f"{section}: must be a mapping" in error_of(write_config(project, MINIMAL + f"{section}: 5\n"))


@pytest.mark.parametrize(
    "extra, expected",
    [
        ("limits:\n  read_default_chars: 30000\n  read_max_chars: 20000\n", "read_default_chars (30000) must be <="),
        ("limits:\n  read_default_chars: 5000\n  read_max_chars: 4000\n", "read_default_chars (5000) must be <="),
        ("limits:\n  max_search_results: 500\n  max_search_scanned: 100\n", "max_search_results (500) must be <="),
        ("llm:\n  backoff_base_seconds: 30\n  backoff_max_seconds: 20\n", "backoff_base_seconds (30.0) must be <="),
    ],
)
def test_relationships_between_settings(project: Path, extra: str, expected: str):
    assert expected in error_of(write_config(project, MINIMAL + extra))


def test_equal_read_caps_are_allowed(project: Path):
    config = load_config(write_config(project, MINIMAL + "limits:\n  read_default_chars: 4000\n  read_max_chars: 4000\n"))
    assert config.limits.read_default_chars == config.limits.read_max_chars == 4000


def test_all_problems_are_reported_together(project: Path):
    text = "allowed_roots:\n  - ../sandbox\ndb_path: ../sandbox/vk.db\ntrash_dir_name: a/b\nlimits:\n  max_list_entries: 0\n"
    message = error_of(write_config(project, text))
    assert "db_path" in message
    assert "trash_dir_name" in message
    assert "limits.max_list_entries" in message
    assert "config.yaml" in message  # the error names the file that was loaded


def test_non_string_yaml_keys_are_reported_not_crashing(project: Path):
    message = error_of(write_config(project, MINIMAL + "1: x\nlimits:\n  2: y\n"))
    assert "1: unknown setting" in message and "limits.2: unknown setting" in message


# --- regression tests: step 3 correction pass ------------------------------------------------
# 1. Invalid paths and oversized values must surface as ConfigError, never ValueError/OverflowError.


@pytest.mark.parametrize(
    "text, label",
    [
        # The YAML text contains the two characters backslash + zero; PyYAML decodes "\0" in a
        # double-quoted scalar into a NUL, which reaches field-level validation.
        ('allowed_roots:\n  - ../sandbox\ndb_path: "../data/v\\0k.db"\n', "db_path"),
        ('allowed_roots:\n  - "../sand\\0box"\ndb_path: ../data/vk.db\n', "allowed_roots[0]"),
    ],
)
def test_nul_in_yaml_path_is_a_config_error(project: Path, text: str, label: str):
    message = error_of(write_config(project, text))
    assert label in message and "NUL" in message


def test_literal_nul_byte_in_yaml_file_is_malformed_yaml(project: Path):
    # A raw zero byte in the stream is rejected by PyYAML's reader before any field is validated.
    text = 'allowed_roots:\n  - ../sandbox\ndb_path: "../data/v\0k.db"\n'
    assert "malformed YAML" in error_of(write_config(project, text))


def test_nul_in_explicit_config_path_is_a_config_error(project: Path):
    with pytest.raises(ConfigError, match="NUL"):
        load_config(str(project / "config" / "con\0fig.yaml"))


def test_int_too_large_for_float_is_a_config_error(project: Path):
    huge = "1" + "0" * 400  # 10**400: float() raises OverflowError
    message = error_of(write_config(project, MINIMAL + f"llm:\n  request_timeout_seconds: {huge}\n"))
    assert "llm.request_timeout_seconds" in message and "too large" in message
    assert huge not in message  # the 401-digit number is abbreviated, not dumped


def test_huge_hex_integer_for_float_setting_is_a_config_error(project: Path):
    # Hex ints bypass Python's 4300-digit int() limit while parsing, but converting the result to
    # decimal for a message would raise ValueError. The diagnostic must not stringify it.
    huge_hex = "0x" + "f" * 4000
    message = error_of(write_config(project, MINIMAL + f"llm:\n  request_timeout_seconds: {huge_hex}\n"))
    assert "llm.request_timeout_seconds" in message and "too large" in message
    assert len(message) < 1000


def test_huge_hex_integer_in_relationship_check_is_a_config_error(project: Path):
    huge_hex = "0x" + "f" * 4000  # > read_max_chars, so the relationship check reports it
    message = error_of(write_config(project, MINIMAL + f"limits:\n  read_default_chars: {huge_hex}\n"))
    assert "limits.read_default_chars" in message and "must be <=" in message
    assert len(message) < 1000


def test_large_integer_settings_have_no_blanket_cap(project: Path):
    text = MINIMAL + f"limits:\n  max_search_scanned: {10**30}\n"
    assert load_config(write_config(project, text)).limits.max_search_scanned == 10**30


def test_pathlike_explicit_path_selects_that_file(project: Path):
    path = write_config(project, MINIMAL, "pathlike.yaml")

    class ConfigLocation:  # an os.PathLike that is NOT a pathlib.Path
        def __fspath__(self) -> str:
            return str(path)

    config = load_config(ConfigLocation())
    assert config.config_path == path.resolve()
    assert config.allowed_roots == ((project / "sandbox").resolve(),)


def test_integer_beyond_python_digit_limit_is_a_config_error(project: Path):
    # PyYAML calls int() while parsing; Python refuses > 4300-digit strings with ValueError.
    text = MINIMAL + "limits:\n  max_list_entries: " + "9" * 5000 + "\n"
    assert "malformed YAML" in error_of(write_config(project, text))


# 2. Windows path validation for the config file itself, and for trash folder names.


@windows_only
@pytest.mark.parametrize("value", ["C:config.yaml", r"\config.yaml"])
def test_drive_or_root_relative_explicit_config_path_is_rejected(value: str):
    with pytest.raises(ConfigError, match="explicit path") as info:
        select_config_path(value)
    assert "drive- or root-relative" in str(info.value)


@windows_only
@pytest.mark.parametrize("value", ["C:config.yaml", r"\config.yaml"])
def test_drive_or_root_relative_env_config_path_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str):
    monkeypatch.setenv(cfg.ENV_VAR, value)
    with pytest.raises(ConfigError, match=cfg.ENV_VAR) as info:
        load_config()
    assert "drive- or root-relative" in str(info.value)


@pytest.mark.parametrize(
    "name",
    [
        "trash?", "tr*sh", "a<b", "a>b", "'a\"b'", "a|b", '"tab\there"',
        "CON", "con", "Con.trash", "PRN", "AUX", "NUL", "nul.txt", "COM1", "com9", "LPT1", "LPT9", "COM¹", "'CON .x'",
    ],
)
def test_invalid_or_reserved_windows_trash_names_are_rejected(project: Path, name: str):
    message = error_of(write_config(project, MINIMAL + f"trash_dir_name: {name}\n"))
    assert "trash_dir_name" in message and "single folder name" in message


@pytest.mark.parametrize("name", ["CONIN$", "conout$", "CONIN$.txt", "CONOUT$.log"])
def test_console_device_trash_names_are_rejected(project: Path, name: str):
    message = error_of(write_config(project, MINIMAL + f"trash_dir_name: '{name}'\n"))
    assert "trash_dir_name" in message and "reserved Windows device name" in message


@pytest.mark.parametrize("name", ["", "CONIN$", "CONOUT$", "conin$", "CONOUT$.txt", "CON", "nul.txt", "a/b", "."])
def test_folder_name_problem_rejects_unsafe_names(name: str):
    # PathGuard (step 4) reuses this directly, so it must be complete on its own.
    assert cfg.folder_name_problem(name) is not None


def test_folder_name_problem_reports_empty_name():
    assert "empty" in cfg.folder_name_problem("")


@pytest.mark.parametrize("name", ["trash", ".vaultkeeper_trash", "CONSOLE", "CONIN", "conin$x", "com10", "Report.pdf"])
def test_folder_name_problem_accepts_ordinary_names(name: str):
    assert cfg.folder_name_problem(name) is None


@pytest.mark.parametrize("name", ["trash", ".vk-trash", "my trash", "CONSOLE", "com10", "LPT0", "nullish"])
def test_ordinary_trash_names_are_accepted(project: Path, name: str):
    assert load_config(write_config(project, MINIMAL + f"trash_dir_name: '{name}'\n")).trash_dir_name == name


# 3. Duplicate keys and explicit null sections.


def test_duplicate_top_level_key_is_rejected(project: Path):
    text = MINIMAL + "db_path: ../other/vk.db\n"
    message = error_of(write_config(project, text))
    assert "duplicate key" in message and "'db_path'" in message


def test_duplicate_section_is_rejected(project: Path):
    text = MINIMAL + "limits:\n  max_ops_per_batch: 5\nlimits:\n  max_ops_per_batch: 6\n"
    message = error_of(write_config(project, text))
    assert "duplicate key" in message and "'limits'" in message


@pytest.mark.parametrize("section, key", [("limits", "max_list_entries"), ("agent", "max_tool_rounds"), ("llm", "max_retries")])
def test_duplicate_key_inside_section_is_rejected(project: Path, section: str, key: str):
    text = MINIMAL + f"{section}:\n  {key}: 5\n  {key}: 6\n"
    message = error_of(write_config(project, text))
    assert "duplicate key" in message and f"'{key}'" in message


@pytest.mark.parametrize("section", ["limits", "agent", "llm"])
@pytest.mark.parametrize("form", ["{s}: null\n", "{s}: ~\n", "{s}:\n"])
def test_explicit_null_section_is_rejected(project: Path, section: str, form: str):
    message = error_of(write_config(project, MINIMAL + form.format(s=section)))
    assert f"{section}: must be a mapping" in message and "null" in message


def test_omitted_sections_still_use_defaults(project: Path):
    config = load_config(write_config(project, MINIMAL))
    assert (config.limits, config.agent, config.llm) == (Limits(), AgentSettings(), LLMSettings())


# --- RAG scope: index_folders, index_exclude, rag ----------------------------------------------


def test_indexing_is_disabled_when_index_folders_is_omitted(project: Path):
    assert load_config(write_config(project, MINIMAL)).index_folders == ()


def test_index_folders_resolve_against_yaml_folder_and_are_independent_of_allowed_roots(project: Path):
    config = load_config(write_config(project, MINIMAL + "index_folders:\n  - ../papers\n  - ../sandbox\n"))
    assert config.index_folders == ((project / "papers").resolve(), (project / "sandbox").resolve())
    assert config.allowed_roots == ((project / "sandbox").resolve(),)
    assert not (project / "papers").exists()  # loading creates nothing


def test_index_folder_may_contain_or_sit_inside_an_allowed_root(project: Path):
    config = load_config(write_config(project, MINIMAL + "index_folders:\n  - ../sandbox/Docs\n"))
    assert config.index_folders == ((project / "sandbox" / "Docs").resolve(),)
    config = load_config(write_config(project, MINIMAL + "index_folders:\n  - ..\n"))
    assert config.index_folders == (project.resolve(),)


def test_repository_config_points_both_scopes_at_the_sandbox_only():
    config = load_config()
    sandbox = (cfg.PROJECT_ROOT / "sandbox").resolve()
    assert config.index_folders == (sandbox,) and config.allowed_roots == (sandbox,)


@pytest.mark.parametrize(
    "yaml_value, expected",
    [
        ("null", "index_folders: must be a list"),
        ("[]", "index_folders: must contain at least one folder (remove it to disable indexing)"),
        ("../x", "index_folders: must be a list"),
        ("[5]", "index_folders[0]: must be a non-empty string"),
        ('["a\\0b"]', "index_folders[0]"),
        ("[../a, ../a/b]", "overlap"),
        ("[../a, ../a]", "overlap"),
        ("[../sandbox/.vaultkeeper_trash]", "trash"),
        ("[../sandbox/.vaultkeeper_trash/x]", "trash"),
    ],
)
def test_invalid_index_folders(project: Path, yaml_value: str, expected: str):
    path = write_config(project, MINIMAL + f"index_folders: {yaml_value}\n")
    assert expected in error_of(path)


def test_drive_root_and_home_are_rejected_as_index_folders(project: Path, tmp_path: Path, monkeypatch):
    drive = Path(tmp_path.anchor).as_posix()
    assert "drive root" in error_of(write_config(project, MINIMAL + f"index_folders: ['{drive}']\n"))
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    assert "home folder" in error_of(write_config(project, MINIMAL + f"index_folders: ['{home.as_posix()}']\n"))


def test_index_exclude_adds_to_the_defaults(project: Path):
    assert load_config(write_config(project, MINIMAL)).index_exclude == cfg.DEFAULT_EXCLUDES
    config = load_config(write_config(project, MINIMAL + "index_exclude: ['drafts/**', '*.old.txt']\n"))
    assert config.index_exclude == (*cfg.DEFAULT_EXCLUDES, "drafts/**", "*.old.txt")


@pytest.mark.parametrize(
    "yaml_value, expected",
    [
        ("null", "index_exclude: must be a list"),
        ("drafts", "index_exclude: must be a list"),
        ("[5]", "index_exclude[0]: must be a string"),
        ("[ok, '/etc/**']", "index_exclude[1]"),
    ],
)
def test_invalid_index_exclude(project: Path, yaml_value: str, expected: str):
    assert expected in error_of(write_config(project, MINIMAL + f"index_exclude: {yaml_value}\n"))


def test_rag_settings_defaults_and_overrides(project: Path):
    assert load_config(write_config(project, MINIMAL)).rag == cfg.RagSettings()
    config = load_config(write_config(project, MINIMAL + "rag:\n  chunk_chars: 50\n  chunk_overlap_chars: 0\n"))
    assert (config.rag.chunk_chars, config.rag.chunk_overlap_chars) == (50, 0)


@pytest.mark.parametrize(
    "extra, expected",
    [
        ("rag: null\n", "rag: must be a mapping"),
        ("rag:\n  chunk_char: 5\n", "rag.chunk_char: unknown setting"),
        ("rag:\n  chunk_chars: 0\n", "rag.chunk_chars: must be at least 1"),
        ("rag:\n  max_file_bytes: 1.5\n", "rag.max_file_bytes: must be a whole number"),
        ("rag:\n  chunk_chars: 100\n  chunk_overlap_chars: 51\n", "at most half"),
        ("rag:\n  max_files: 10\n  max_scanned_entries: 9\n", "rag.max_files"),
        ("rag:\n  chunk_overlap_chars: 0x" + "f" * 5000 + "\n", "at most half"),
    ],
)
def test_invalid_rag_settings(project: Path, extra: str, expected: str):
    assert expected in error_of(write_config(project, MINIMAL + extra))


# --- index_db_path -----------------------------------------------------------------------------


def test_index_db_path_defaults_to_a_sibling_of_the_log(project: Path):
    config = load_config(write_config(project, MINIMAL))
    assert config.index_db_path == (project / "data" / "vaultkeeper_index.db").resolve()
    assert not (project / "data").exists()


def test_index_db_path_resolves_against_the_yaml_folder(project: Path):
    config = load_config(write_config(project, MINIMAL + "index_db_path: ../cache/rag.db\n"))
    assert config.index_db_path == (project / "cache" / "rag.db").resolve()


@pytest.mark.parametrize(
    "value, expected",
    [
        ("null", "index_db_path: must be a non-empty string"),
        ("5", "index_db_path: must be a non-empty string"),
        ("../sandbox/i.db", "inside allowed root"),
        ("../sandbox/../sandbox/x/i.db", "inside allowed root"),
        ("../data/vaultkeeper.db", "must not share files with db_path"),
        ("../data/vaultkeeper.db-wal", "must not share files with db_path"),
        ("../data/vaultkeeper.db.run.lock", "must not share files with db_path"),
        ("..", "is a directory"),
    ],
)
def test_invalid_index_db_path(project: Path, value: str, expected: str):
    message = error_of(write_config(project, MINIMAL + f"index_db_path: {value}\n"))
    assert "index_db_path" in message and expected in message


@pytest.mark.parametrize(
    "log_name", ["vaultkeeper_index.db", "vaultkeeper_index.db-wal", "vaultkeeper_index.db-shm", "vaultkeeper_index.db-journal",
                 "vaultkeeper_index.db.run.lock"]
)  # fmt: skip
def test_a_log_with_the_default_index_name_still_loads_and_gets_another_default(project: Path, log_name: str):
    """A File Ops-only config was valid before the index existed, so it stays valid."""
    config = load_config(write_config(project, f"allowed_roots:\n  - ../sandbox\ndb_path: ../data/{log_name}\n"))
    assert config.db_path == (project / "data" / log_name).resolve()
    assert config.index_db_path.parent == config.db_path.parent
    assert not cfg.db_files(config.index_db_path) & cfg.db_files(config.db_path)


def test_an_explicit_conflicting_index_path_still_fails(project: Path):
    text = "allowed_roots:\n  - ../sandbox\ndb_path: ../data/vaultkeeper_index.db\nindex_db_path: ../data/vaultkeeper_index.db\n"
    assert "must not share files" in error_of(write_config(project, text))


def test_a_broken_default_index_location_does_not_break_a_file_ops_config(project: Path):
    (project / "data" / "vaultkeeper_index.db").mkdir(parents=True)
    assert load_config(write_config(project, MINIMAL)).index_folders == ()


@pytest.mark.parametrize(
    "key", ["embed_batch_size", "embed_max_request_bytes", "embedding_dimensions", "max_chunks_per_file", "embed_timeout_seconds"]
)
def test_embedding_limits_must_be_positive(project: Path, key: str):
    assert f"rag.{key}" in error_of(write_config(project, MINIMAL + f"rag:\n  {key}: 0\n"))


def make_file_symlink(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("symlinks are not permitted on this machine")


def test_index_db_path_keeps_its_last_component_unresolved(project: Path, tmp_path: Path):
    """Whoever uses the path must be able to see that it is a link."""
    (project / "data").mkdir()
    target = tmp_path / "target.db"
    target.write_bytes(b"")
    make_file_symlink(project / "data" / "i.db", target)
    config = load_config(write_config(project, MINIMAL + "index_db_path: ../data/i.db\n"))
    assert config.index_db_path == (project / "data").resolve() / "i.db"


@pytest.mark.parametrize("where, expected", [("sandbox/x.db", "inside allowed root"), ("data/vaultkeeper.db", "must not share files")])
def test_explicit_index_symlink_to_a_forbidden_target_still_fails_to_load(project: Path, where: str, expected: str):
    for folder in ("data", "sandbox"):
        (project / folder).mkdir()
    (project / where).write_bytes(b"")
    make_file_symlink(project / "data" / "i.db", project / where)
    assert expected in error_of(write_config(project, MINIMAL + "index_db_path: ../data/i.db\n"))


def test_explicit_index_symlink_sitting_in_an_allowed_root_fails_to_load(project: Path, tmp_path: Path):
    (project / "sandbox").mkdir()
    make_file_symlink(project / "sandbox" / "i.db", tmp_path / "target.db")
    assert "inside allowed root" in error_of(write_config(project, MINIMAL + "index_db_path: ../sandbox/i.db\n"))


@pytest.mark.parametrize("setting", ["index_db_path", "db_path"])
def test_a_symlink_loop_is_a_config_error(project: Path, setting: str):
    (project / "data").mkdir()
    make_file_symlink(project / "data" / "loop.db", project / "data" / "loop.db")
    base = "allowed_roots:\n  - ../sandbox\n" + ("db_path: ../data/vk.db\n" if setting == "index_db_path" else "")
    assert setting in error_of(write_config(project, base + f"{setting}: ../data/loop.db\n"))


# --- search limits -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "settings, expected",
    [
        ("search_default_k: 21", "rag.search_default_k (21) must be <= rag.search_max_k (20)"),
        ("search_max_k: 51", "rag.search_max_k (51) must be <= rag.search_candidates (50)"),
        ("search_candidates: 401", "rag.search_candidates (401) must be <= rag.search_max_scanned (400)"),
        ("search_max_scanned: 4001", "rag.search_max_scanned (4001) must be at most 4000"),
        ("search_max_query_chars: 0", "rag.search_max_query_chars: must be at least 1"),
        ("search_snippet_chars: true", "rag.search_snippet_chars: must be a whole number"),
    ],
)
def test_invalid_search_limits(project: Path, settings: str, expected: str):
    assert expected in error_of(write_config(project, MINIMAL + f"rag:\n  {settings}\n"))


def test_largest_search_limits(project: Path):
    text = "rag: {search_default_k: 4000, search_max_k: 4000, search_candidates: 4000, search_max_scanned: 4000}\n"
    assert load_config(write_config(project, MINIMAL + text)).rag.search_max_scanned == 4000
