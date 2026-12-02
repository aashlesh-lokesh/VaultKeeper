"""Rich rendering for the CLI agent: batch previews, execute/undo results and history (D19).

Everything shown here comes from the File Ops server's own results, never from the model's text.
Names and paths are LITERAL text:
  - every cell is a rich.text.Text, so '[bold]' or ':smile:' in a filename is never markup or an
    emoji code
  - literal() makes control characters (ESC sequences could recolor or rewrite the terminal),
    Unicode format characters (bidi overrides such as U+202E can visually reverse a name), line
    separators and lone surrogates visible as \\xNN / \\uNNNN escapes; a real backslash is shown
    as \\\\ so an escape can't be faked by a name
  - no cell is ever cut: columns fold instead of using an ellipsis, and a table that can't render at
    its natural width (Rich would squeeze columns) is shown STACKED instead, one field per line
"""

from __future__ import annotations

import os
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console, Group
from rich.measure import Measurement
from rich.table import Table
from rich.text import Text

OP_STYLES = {"mkdir": "green", "move": "cyan", "rename": "yellow", "trash": "bold red"}
OPERATION_TYPES = frozenset(OP_STYLES)
_ESCAPED_CATEGORIES = {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}


VISIBLE_SPACE = "\u2423"  # ␣


def literal(value: Any, *, visible_spaces: bool = False) -> str:
    """`value` as display-safe text: printable characters unchanged, everything that could alter or
    disguise terminal output escaped visibly. With visible_spaces (names and paths in the stacked
    layout) the text contains NO whitespace at all: ' ' becomes '␣', every other space character
    (NBSP, ...) an escape, and a real '␣' an escape too. Rich word-wraps at whitespace and drops it
    at the wrap boundary, so 'a b' and 'a  b' rendered identically at 16 columns; without
    whitespace it can only fold character by character, which loses nothing."""
    text = value if isinstance(value, str) else str(value)
    out: list[str] = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif visible_spaces and ch == " ":
            out.append(VISIBLE_SPACE)
        elif visible_spaces and (ch == VISIBLE_SPACE or unicodedata.category(ch) == "Zs" or ch.isspace()):
            out.append(f"\\u{ord(ch):04x}" if ord(ch) > 0xFF else f"\\x{ord(ch):02x}")
        elif ch == " " or unicodedata.category(ch) not in _ESCAPED_CATEGORIES:
            out.append(ch)
        elif ord(ch) <= 0xFF:
            out.append(f"\\x{ord(ch):02x}")
        elif ord(ch) <= 0xFFFF:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(f"\\U{ord(ch):08x}")
    return "".join(out)


def lit(value: Any, style: str = "") -> Text:
    return Text(literal(value), style=style)


def message_text(value: str) -> Text:
    """Model or tool prose for the terminal: line breaks and tabs kept, everything else literal."""
    return Text("\n".join("\t".join(literal(part) for part in line.split("\t")) for line in value.split("\n")))


class PathDisplay:
    """Shows server paths relative to the single allowed root (with the root in the caption), or
    absolute when several roots are configured, so a relative path is never ambiguous."""

    def __init__(self, roots: Sequence[Path]):
        self.roots = [Path(r).as_posix() for r in roots]

    @property
    def caption(self) -> Text:
        """A line printed under each table (not a table caption, which would wrap at table width)."""
        if len(self.roots) == 1:
            return Text.assemble(("paths relative to ", "dim"), lit(self.roots[0], "dim"))
        return Text("absolute paths", style="dim")

    def __call__(self, path: Any) -> str:
        if not isinstance(path, str) or not path:
            return "-"
        if len(self.roots) == 1:
            root = self.roots[0].rstrip("/")
            if os.path.normcase(path).startswith(os.path.normcase(root + "/")):
                return path[len(root) + 1 :]
        return path


# -- proposals ----------------------------------------------------------------------------------------


def proposal_problem(proposal: Any) -> str | None:
    """Why a propose_batch result can't be shown faithfully (then it is never offered for approval)."""
    if not isinstance(proposal, Mapping):
        return "the result is not an object"
    batch_id = proposal.get("batch_id")
    if not isinstance(batch_id, str) or not batch_id:
        return "the result has no batch_id"
    if proposal.get("state") != "proposed":
        return "the batch is not in state 'proposed'"
    ops = proposal.get("operations")
    if not isinstance(ops, list) or not ops:
        return "the result lists no operations"
    if proposal.get("op_count") != len(ops):
        return "op_count does not match the operations listed"
    for expected_seq, row in enumerate(ops, start=1):
        if not isinstance(row, Mapping) or row.get("seq") != expected_seq or row.get("op") not in OPERATION_TYPES:
            return "an operation row is malformed"
        if not isinstance(row.get("dst"), str) or (row["op"] != "mkdir" and not isinstance(row.get("src"), str)):
            return "an operation row is missing a path"
    return None


@dataclass(frozen=True)
class Cell:
    value: Any  # a value shown through literal(), or a prebuilt Text (prose, never a name)
    style: str = ""
    exact: bool = False  # a name or path: every character, spaces included, must stay distinguishable

    def text(self, *, stacked: bool) -> Text:
        if isinstance(self.value, Text):
            return self.value
        return Text(literal(self.value, visible_spaces=stacked and self.exact), style=self.style)

    def has_space(self) -> bool:
        return self.exact and isinstance(self.value, str) and any(c.isspace() or unicodedata.category(c) == "Zs" for c in self.value)


def path_cell(value: str) -> Cell:
    return Cell(value, exact=True)


@dataclass(frozen=True)
class Grid:
    """Rows to show the user before (or after) a decision, laid out for the console's real width."""

    title: Text
    headers: tuple[str, ...]
    rows: tuple[tuple[Cell, ...], ...]

    def table(self) -> Table:
        """Only used when it fits at its natural width (fitted), so no cell is ever wrapped and
        spaces in names stay exactly as they are."""
        table = Table(title=self.title, show_lines=False, expand=False)
        for i, header in enumerate(self.headers):
            # Never 'ellipsis': no cell may lose characters, whichever layout is used.
            table.add_column(header, justify="right" if i == 0 else "left", overflow="fold")
        for row in self.rows:
            table.add_row(*(cell.text(stacked=False) for cell in row))
        return table

    def stacked(self) -> Group:
        """One block per row, one field per line. Names and paths contain no whitespace here (spaces
        shown as ␣), so they fold character by character and nothing is dropped or cut at any width."""
        lines: list[Any] = [self.title]
        if any(cell.has_space() for row in self.rows for cell in row):
            lines.append(Text(f"({VISIBLE_SPACE} marks a space in a name)", style="dim"))
        for row in self.rows:
            lines.append(Text.assemble("#", row[0].text(stacked=True), " ", row[1].text(stacked=True)))
            for header, cell in zip(self.headers[2:], row[2:]):
                text = cell.text(stacked=True)
                if text.plain:
                    lines.append(Text.assemble(f"  {header}: ", text))
        return Group(*lines)


def fits(console: Console, table: Table) -> bool:
    """True if the table renders at its natural width, i.e. no column has to be squeezed. Rich
    shrinks columns to fit narrow terminals, and an earlier draft at 24 columns hid an operation's
    action and both filename extensions while still asking for approval."""
    # Measured against an unlimited width: Rich clamps a measurement to the width it is given.
    natural = Measurement.get(console, console.options.update_width(1_000_000), table).maximum
    return natural <= console.options.max_width


def fitted(console: Console, grid: Grid) -> Any:
    table = grid.table()
    return table if fits(console, table) else grid.stacked()


def batch_grid(proposal: Mapping[str, Any], paths: PathDisplay) -> Grid:
    title = Text.assemble(
        "Batch ", lit(proposal["batch_id"], "bold"), " · ", lit(proposal.get("summary", "")),
        " · expires ", lit(proposal.get("expires_at", "?")),
    )
    rows = []
    for row in proposal["operations"]:
        op = row["op"]
        note = row.get("note") or ("recoverable from VaultKeeper's trash" if op == "trash" else "")
        rows.append((
            Cell(row["seq"]),
            Cell(op.upper(), OP_STYLES[op]),
            Cell("—") if op == "mkdir" else path_cell(paths(row.get("src"))),
            path_cell(paths(row.get("dst"))),
            Cell(note, "dim"),
        ))
    return Grid(title, ("#", "Action", "From", "To", "Notes"), tuple(rows))


def proposal_view(proposal: Mapping[str, Any], paths: PathDisplay, console: Console) -> Group:
    parts: list[Any] = [fitted(console, batch_grid(proposal, paths)), paths.caption]
    trashed = sum(1 for r in proposal["operations"] if r["op"] == "trash")
    if trashed:
        parts.append(Text(f"{trashed} item(s) will go to VaultKeeper's trash (recoverable with undo).", style="red"))
    parts.append(Text("Nothing has changed yet.", style="dim"))
    return Group(*parts)


# -- execute / undo results ----------------------------------------------------------------------------


def execute_view(result: Mapping[str, Any], paths: PathDisplay) -> Group:
    state = result.get("state")
    batch_id = result.get("batch_id", "?")
    parts: list[Any] = []
    if state == "done":
        parts.append(Text.assemble(("Done. ", "bold green"), f"{len(result.get('executed', []))} operation(s) applied. Undo with: ",
                                   lit(f"undo {batch_id}", "bold")))
    elif state == "rolled_back":
        parts.append(Text("An operation failed, so every completed operation was reversed. Nothing changed.", style="bold yellow"))
    else:
        parts.append(Text.assemble(("Batch ended in state ", "bold red"), lit(state, "bold red"),
                                   (": some changes could not be reversed (see below).", "bold red")))
    failed = result.get("failed_op")
    if isinstance(failed, Mapping):
        parts.append(Text.assemble("Failed operation ", lit(failed.get("seq")), ": ", lit(failed.get("code")), " ", lit(failed.get("message"))))
    rollback = result.get("rollback")
    if isinstance(rollback, Mapping):
        for item in rollback.get("not_reverted") or []:
            if isinstance(item, Mapping):
                parts.append(Text.assemble("  not reverted #", lit(item.get("seq")), ": ", lit(item.get("reason")),
                                           " (now at ", lit(paths(item.get("location"))), ")", style="red"))
    parts.extend(_notes(result))
    return Group(*parts)


def undo_grid(result: Mapping[str, Any], paths: PathDisplay) -> Grid:
    dry = result.get("dry_run") is True
    title = Text.assemble("Undo ", "preview " if dry else "", "for batch ", lit(result.get("batch_id", "?"), "bold"),
                          " · ", "would end " if dry else "ended ", lit(result.get("state", "?")))
    undone = set(result.get("undone") or [])
    skipped = {s.get("seq"): s for s in result.get("skipped") or [] if isinstance(s, Mapping)}
    rows = []
    for row in result.get("operations") or []:
        if not isinstance(row, Mapping):
            continue
        seq, op = row.get("seq"), row.get("op")
        where = row.get("actual_dst") or row.get("dst")
        if seq in undone:
            outcome = Cell("will be undone" if dry else "undone", "green")
        elif seq in skipped:
            outcome = Cell(Text.assemble(("skipped: ", "red"), lit(skipped[seq].get("code")), " ", lit(skipped[seq].get("reason"), "dim")))
        else:
            outcome = Cell(f"not applicable ({row.get('status')})", "dim")
        if op == "mkdir":
            rows.append((Cell(seq), Cell("RMDIR", "green"), path_cell(paths(where)), Cell("—"), outcome))
        else:
            rows.append((Cell(seq), Cell(str(op).upper(), OP_STYLES.get(str(op), "")), path_cell(paths(where)), path_cell(paths(row.get("src"))), outcome))
    return Grid(title, ("#", "Action", "From", "Back to", "Outcome"), tuple(rows))


def undo_view(result: Mapping[str, Any], paths: PathDisplay, console: Console) -> Group:
    return Group(fitted(console, undo_grid(result, paths)), paths.caption, *_notes(result))


def _notes(result: Mapping[str, Any]) -> list[Text]:
    notes = [Text.assemble(("warning: ", "yellow"), lit(w)) for w in result.get("warnings") or []]
    notes += [Text.assemble(("log problem: ", "red"), lit(e)) for e in result.get("log_errors") or []]
    return notes


# -- history ----------------------------------------------------------------------------------------------


def history_view(result: Mapping[str, Any], console: Console) -> Any:
    rows = tuple(
        (Cell(row.get("batch_id"), "bold"), Cell(row.get("state")), Cell(row.get("created_at")), Cell(row.get("op_count")), Cell(row.get("summary")))
        for row in result.get("batches") or [] if isinstance(row, Mapping)
    )
    # Stacked form: "#<batch id> <state>", then created / ops / summary on their own lines.
    return fitted(console, Grid(Text("Recent batches (newest first)"), ("Batch", "State", "Created", "Ops", "Summary"), rows))


# -- the document index (D25) -------------------------------------------------------------------------------


def index_report_view(report: Mapping[str, Any]) -> Text:
    """The result of the user's `index` command."""
    counts = [
        f"{report.get(key, 0)} {label}"
        for key, label in (("indexed", "indexed"), ("refreshed", "refreshed"), ("unchanged", "unchanged"),
                           ("without_text", "without text"), ("removed", "removed"))
    ]
    text = Text.assemble((f"Index: {report.get('discovered', 0)} files found; ", "bold"), ", ".join(counts), ".")
    if report.get("aborted"):
        text.append_text(Text.assemble("\n", ("Stopped early: ", "yellow"), lit(str(report["aborted"]))))
    if not report.get("complete", True):
        text.append_text(Text("\nSome folders could not be fully read, so nothing was removed from the index.", style="yellow"))
    failures = report.get("failures") or []
    if failures:
        text.append_text(Text(f"\n{report.get('failure_count', len(failures))} not updated (they are retried next time):", style="yellow"))
        for failure in failures:
            text.append_text(Text.assemble("\n  ", lit(str(failure.get("rel"))), "  ", lit(str(failure.get("code")), "dim")))
    return text


def index_status_view(status: Mapping[str, Any]) -> Text:
    index = status.get("index") or {}
    embedding = status.get("embedding") or {}
    lines = [Text.assemble(("Index: ", "bold"), lit(str(index.get("state"))))]
    if index.get("state") == "ready":
        lines.append(Text(f"  {index.get('sources', 0)} files, {index.get('chunks', 0)} passages; last update {index.get('last_indexed_at')}"))
    for problem in (index.get("error"), status.get("scope_error"), embedding.get("error")):
        if problem:
            lines.append(Text.assemble("  ", message_text(str(problem))))
    if embedding.get("compatible") is False:
        lines.append(Text("  The index was built with other embedding settings: delete it and run `index`.", style="yellow"))
    for folder in status.get("index_folders") or []:
        lines.append(Text.assemble("  folder: ", lit(str(folder))))
    return Text("\n").join(lines)
