"""Exclusion patterns for indexing: which files and folders RAG must never open.

Patterns are matched against a path RELATIVE to its index folder ("a/b/.env"), one path component
at a time:

  name            no slash: matches that component at ANY depth (root level included), file or folder
  a/b             contains a slash: anchored at the index folder
  **              as a whole component: zero or more components ("**/.env" also matches ".env", and
                  "**/.ssh/**" also matches ".ssh" itself, so a walk can prune it before descent)
  * ? [abc]       within one component; never cross a slash

Matching ignores case on every OS and normalizes Unicode (NFC), because excluding too much is the
safe mistake. Anything below an excluded folder is excluded. The index folder itself never matches:
it was configured explicitly.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from fnmatch import fnmatchcase

# Always applied. index_exclude in the config can add to these but not remove them, so adding one
# pattern can never silently drop the protection of secrets. To index something inside, say, an
# AppData folder, list that inner folder in index_folders: patterns start below the index folder.
DEFAULT_EXCLUDES: tuple[str, ...] = (
    "**/.ssh/**",
    "**/.gnupg/**",
    "**/.aws/**",
    "**/.env",
    "**/.env.*",
    "**/.git/**",
    "node_modules",
    "AppData",
    ".venv",
    "__pycache__",
)


def _split(pattern: str) -> list[str]:
    return pattern.replace("\\", "/").removesuffix("/").split("/")


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())


def pattern_problem(pattern: str) -> str | None:
    """Why `pattern` is not a usable exclusion pattern, or None."""
    if "\0" in pattern:
        return "contains a NUL character"
    if not pattern.strip():
        return "must not be empty"
    if pattern.startswith("!"):
        return "negated patterns are not supported"
    if pattern.startswith(("/", "\\")) or pattern[1:2] == ":":
        return "must be relative to the index folder (no leading slash or drive)"
    for part in _split(pattern):
        if part == "":
            return "has an empty path component"
        if part in (".", ".."):
            return f"must not contain '{part}'"
        if "**" in part and part != "**":
            return "may use '**' only as a whole path component"
    return None


class ExclusionRules:
    def __init__(self, patterns: Iterable[str]):
        rules: list[tuple[str, ...]] = []
        for pattern in patterns:
            problem = pattern_problem(pattern)
            if problem:
                raise ValueError(f"invalid exclusion pattern {pattern!r}: {problem}")
            parts = tuple(_fold(p) for p in _split(pattern))
            rules.append(("**", *parts) if len(parts) == 1 else parts)
        self._rules = tuple(rules)

    def matches(self, rel: str) -> bool:
        """True if `rel` (POSIX-style, relative to the index folder) or any folder above it is excluded."""
        if rel in ("", "."):
            return False
        parts = [_fold(p) for p in rel.split("/")]
        return any(_matches_prefix(rule, parts) for rule in self._rules)


def _matches_prefix(rule: tuple[str, ...], parts: list[str]) -> bool:
    """True if `rule` matches the first n components of `parts` for some n >= 1. Tracks the set of
    reachable positions in the rule, so many '**' cost O(rule * parts), never exponential time."""
    states = _skip_stars(rule, {0})
    for part in parts:
        following: set[int] = set()
        for i in states:
            if i == len(rule):
                continue
            if rule[i] == "**":
                following.add(i)  # '**' absorbs this component and stays
            elif fnmatchcase(part, rule[i]):
                following.add(i + 1)
        states = _skip_stars(rule, following)
        if len(rule) in states:
            return True
    return False


def _skip_stars(rule: tuple[str, ...], states: set[int]) -> set[int]:
    """Add the positions reachable by letting '**' match zero components."""
    result = set(states)
    for i in states:
        while i < len(rule) and rule[i] == "**":
            i += 1
            result.add(i)
    return result
