"""Tests for vaultkeeper.common.exclude: the index exclusion patterns."""

from __future__ import annotations

import unicodedata

import pytest

from vaultkeeper.common.exclude import DEFAULT_EXCLUDES, ExclusionRules, pattern_problem


def excluded(pattern: str, rel: str) -> bool:
    return ExclusionRules([pattern]).matches(rel)


@pytest.mark.parametrize(
    "pattern, rel",
    [
        # '**/' matches zero folders (root level) or many (nested)
        ("**/.ssh/**", ".ssh"),  # the folder itself: that is what lets a walk prune it before descent
        ("**/.ssh/**", ".ssh/notes.txt"),
        ("**/.ssh/**", "a/b/.ssh"),
        ("**/.ssh/**", "a/b/.ssh/deep/notes.txt"),
        ("**/.env", ".env"),
        ("**/.env", "a/b/.env"),
        # a bare name matches one component at any depth, file or folder
        ("node_modules", "node_modules"),
        ("node_modules", "web/node_modules"),
        ("node_modules/", "web/node_modules"),
        ("AppData", "AppData/Local/x.txt"),
        ("*.bak.txt", "deep/er/old.bak.txt"),
        # a pattern with a slash is anchored at the index folder
        ("drafts/private", "drafts/private"),
        ("drafts/*/secret.md", "drafts/2024/secret.md"),
        ("drafts/**", "drafts/a/b.txt"),
        ("a/**/z.txt", "a/z.txt"),
        ("a/**/z.txt", "a/b/c/z.txt"),
        ("drafts\\private", "drafts/private"),
        # case-insensitive everywhere: over-excluding is the safe direction
        ("appdata", "AppData"),
        ("**/.SSH/**", "x/.ssh/y.txt"),
        # anything below an excluded folder is excluded too
        ("node_modules", "node_modules/pkg/README.md"),
        ("drafts/private", "drafts/private/a/b.md"),
        ("naïve", unicodedata.normalize("NFD", "naïve")),
    ],
)
def test_excluded(pattern: str, rel: str):
    assert excluded(pattern, rel)


@pytest.mark.parametrize(
    "pattern, rel",
    [
        ("**/.ssh/**", "ssh/notes.txt"),
        ("**/.ssh/**", "my.ssh/notes.txt"),
        ("**/.env", ".environment"),
        ("**/.env", "env"),
        ("node_modules", "node_modules_old/a.txt"),
        ("drafts/private", "x/drafts/private"),  # anchored
        ("drafts/*", "other/a.txt"),
        ("drafts/*.md", "drafts/sub/a.md"),  # '*' never crosses a slash
        ("a/**/z.txt", "a/b/y.txt"),
    ],
)
def test_not_excluded(pattern: str, rel: str):
    assert not excluded(pattern, rel)


def test_the_index_folder_itself_never_matches():
    assert not ExclusionRules(["**", "*"]).matches(".")


@pytest.mark.parametrize(
    "rel",
    [".ssh/id.txt", "a/.env", ".env.local", "node_modules/x.md", "AppData/x.txt", "p/.git/x.txt", ".aws/credentials.txt"],
)
def test_defaults_cover_secrets_and_noise(rel: str):
    assert ExclusionRules(DEFAULT_EXCLUDES).matches(rel)


@pytest.mark.parametrize(
    "pattern, problem",
    [
        ("", "empty"),
        ("   ", "empty"),
        ("/", "relative"),
        ("/etc/**", "relative"),
        ("C:/Users/**", "relative"),
        ("../x", "'..'"),
        ("a/./b", "'.'"),
        ("a//b", "empty"),
        ("a\0b", "NUL"),
        ("a/**b", "'**'"),
        ("!keep.txt", "negated"),
    ],
)
def test_bad_patterns_are_described(pattern: str, problem: str):
    assert problem in (pattern_problem(pattern) or "")


@pytest.mark.parametrize("pattern", DEFAULT_EXCLUDES)
def test_default_patterns_are_valid(pattern: str):
    assert pattern_problem(pattern) is None


def test_invalid_pattern_never_becomes_a_rule():
    with pytest.raises(ValueError):
        ExclusionRules(["a//b"])


def test_many_double_stars_do_not_blow_up():
    pattern = "/".join(["**", "a"] * 30) + "/z"
    assert not excluded(pattern, "/".join(["a"] * 60))
