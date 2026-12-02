"""Checking an answer's citations against the passages the assistant actually received (D25).

Every passage given to the model in a chat gets a reference of its own, S1, S2, ..., which the model is
asked to cite as [S1]. A reference names one delivered passage (chunk id, path and location) for the rest
of the session. A passage is its chunk id, path, location AND the text the server returned: a rebuilt index
can give the same id, or the same file and line, to other text. The raw chunk_id is still sent, for get_chunk.

Each assistant message is checked against the references the model had been given when it wrote that
message, that is, those bound before the request that produced it. A passage delivered later in the turn
cannot verify an earlier message's citation.

After an answer, the CLI lists each reference with the exact path and location that was sent, and checks
every page, line or paragraph number written in the answer: it is accepted only if its sentence cites exactly
one reference and the range is valid and lies inside that passage. File names and paths written in the answer are
always listed as unverified: only the CLI's own [S<n>] lines name sources authoritatively. Anything else is listed as unverified.

What a verified line proves: that source is real and was given to the assistant. Whether the sentence
says what the passage says is NOT checked; that still depends on the model.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from collections.abc import Sequence
from typing import Any

from rich.text import Text

from vaultkeeper.agent.preview import lit

REFERENCE = re.compile(r"\[\s*S\s*(\d{1,9})\s*\]", re.IGNORECASE)
RAW_CHUNK = re.compile(r"\[\s*chunk\s*[:#]?\s*(\d{1,19})\s*\]", re.IGNORECASE)
LOCATOR = re.compile(r"\b(pages?|lines?|paragraphs?)\s+(\d{1,9})(?:\s*[-–]\s*(\d{1,9}))?\b", re.IGNORECASE)
# Anything in the answer that looks like it names a file (it ends in an indexed extension). Free-form names and
# paths are never verified: where such a mention starts can't be known reliably ("C:/invented+docs/lease.txt",
# quotes inside quotes, folder names with spaces), so only the CLI's own [S<n>] lines are authoritative.
FILE_MENTION = re.compile(r"[^\s\"'`()\[\]{}<>,;]*\.(?:txt|md|pdf|docx)\b", re.IGNORECASE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")  # not ";": a citation may list "line 1; lines 2-3"
_KINDS = {"page": "page", "pages": "page", "line": "line", "lines": "line", "paragraph": "paragraph", "paragraphs": "paragraph"}


@dataclass(frozen=True)
class Passage:
    chunk_id: int
    path: str
    kind: str
    start: int
    end: int
    label: str
    text_digest: str  # of the text the server returned for it: the same location can hold other text later

    @property
    def key(self) -> tuple[Any, ...]:
        return (self.chunk_id, self.path, self.kind, self.start, self.end, self.text_digest)

    def covers(self, kind: str, start: int, end: int) -> bool:
        return self.kind == kind and self.start <= start <= end <= self.end


def passage_of(hit: Any) -> Passage | None:
    """The passage a server hit (search result or chunk) describes, or None if it is not one."""
    if not isinstance(hit, dict) or not isinstance(hit.get("chunk_id"), int):
        return None
    citation = hit.get("citation")
    if not isinstance(citation, dict):
        return None
    try:
        start, end = int(citation.get("start")), int(citation.get("end"))
    except (TypeError, ValueError):
        return None
    text = hit.get("text") if "text" in hit else hit.get("snippet")
    digest = hashlib.sha256(str(text).encode("utf-8", "surrogatepass")).hexdigest()
    return Passage(hit["chunk_id"], str(hit.get("path")), str(citation.get("kind")), start, end, str(citation.get("label")), digest)


@dataclass
class Delivered:
    """The session's references: one per distinct passage delivered (location AND text), never reused or
    replaced. A passage delivered again unchanged keeps its reference."""

    by_ref: dict[int, Passage] = field(default_factory=dict)
    by_key: dict[tuple[Any, ...], int] = field(default_factory=dict)
    _pending: dict[str, Passage] = field(default_factory=dict)

    def tentative(self, hits: list[Any]) -> list[str | None]:
        """The references the server `hits` would get, in order. Nothing is citeable until record() sees it
        in the payload that was actually sent. Hits left out for the budget are the tail of the list, so the
        ones sent keep exactly these numbers and the others use none up."""
        refs: list[str | None] = []
        self._pending = {}
        fresh = len(self.by_ref)
        for hit in hits:
            passage = passage_of(hit)
            if passage is None:
                refs.append(None)
                continue
            if passage.key in self.by_key:
                ref = f"S{self.by_key[passage.key]}"
            else:
                fresh += 1
                ref = f"S{fresh}"
            self._pending[ref] = passage
            refs.append(ref)
        return refs

    def record(self, payload: str) -> None:
        """Make citeable the passages whose references appear in the payload as it was sent."""
        pending, self._pending = self._pending, {}
        try:
            data = json.loads(payload)
        except ValueError:
            return
        if not isinstance(data, dict):
            return
        hits = data.get("results") if isinstance(data.get("results"), list) else [data]
        for hit in hits:
            ref = hit.get("ref") if isinstance(hit, dict) else None
            passage = pending.get(ref) if isinstance(ref, str) else None
            if passage is None:
                continue
            number = int(ref[1:])
            if number in self.by_ref and self.by_ref[number].key != passage.key:
                continue  # never rebind a reference (tentative() makes this impossible; this keeps it so)
            self.by_ref[number] = passage
            self.by_key.setdefault(passage.key, number)

    def seen(self) -> frozenset[int]:
        """The references bound so far: what a model request made now has in its conversation."""
        return frozenset(self.by_ref)


# One assistant message and the references bound before the request that produced it.
Message = tuple[str, frozenset[int]]


def review(answer: str | Sequence[Message], delivered: Delivered, *, used_documents: bool, unfinished: bool = False) -> Text | None:
    """What the CLI says about the answer's citations, or None if there is nothing to say (an answer that
    used no document tool and cites nothing, such as a file operation). `unfinished`: the turn ended early
    (provider error, tool-round limit) after this text was shown.

    `answer` is the turn's assistant messages, each with the references its request had (Delivered.seen()
    just before the model call). A plain string is one message written with every reference bound so far."""
    messages: list[Message] = [(answer, delivered.seen())] if isinstance(answer, str) else list(answer)
    whole = "\n".join(text for text, _ in messages)
    references = [int(m.group(1)) for m in REFERENCE.finditer(whole)]
    raw = list(dict.fromkeys(m.group(0) for m in RAW_CHUNK.finditer(whole)))
    if not used_documents and not references and not raw:
        return None
    title = "Citations in this unfinished answer" if unfinished else "Citations in this answer"
    lines = [Text(f"{title} (checked by VaultKeeper):", style="bold")]
    for text, seen in messages:
        for number in dict.fromkeys(int(m.group(1)) for m in REFERENCE.finditer(text)):
            passage = delivered.by_ref.get(number)
            if passage is None:
                lines.append(_warning(f"[S{number}]", "no passage with this reference was given to the assistant"))
            elif number not in seen:
                lines.append(_warning(f"[S{number}]", "cited before this passage was given to the assistant: ",
                                      Data(passage.path), " · ", Data(passage.label), " arrived later"))  # fmt: skip
            else:
                lines.append(Text.assemble(f"  [S{number}] ", lit(passage.path), " · ", lit(passage.label),
                                           (" (verified: this passage was given to the assistant)", "green")))  # fmt: skip
    for text in raw:
        lines.append(_warning(text, "a chunk id is not a reference; cite passages as [S<n>]"))
    for text, seen in messages:
        for sentence in SENTENCE_END.split(text):
            lines += _check_mentions(sentence, delivered, seen)
    if not references:
        lines.append(Text("  none verified: the answer cites no passage as [S<n>]; its own source mentions are unverified", style="yellow"))
    unique = list({line.plain: line for line in lines}.values())  # the same outcome twice is said once
    return Text("\n").join(unique)


def _check_mentions(sentence: str, delivered: Delivered, seen: frozenset[int]) -> list[Text]:
    """Locators and file names in one sentence, accepted only against the one passage it cites, and only if
    that passage had been given to the assistant when it wrote the sentence."""
    cited = [delivered.by_ref.get(n) if n in seen else None for n in (int(m.group(1)) for m in REFERENCE.finditer(sentence))]
    passage = cited[0] if len(cited) == 1 else None
    if len(cited) > 1:
        why = "its sentence cites more than one passage"
    elif passage is None:
        why = "its sentence cites no passage given to the assistant"
    else:
        why = ""
    out: list[Text] = []
    for match in FILE_MENTION.finditer(sentence):
        out.append(_warning(f'"{match.group(0)}"', "a file named in the answer text; only the [S<n>] sources above are checked"))
    for match in LOCATOR.finditer(sentence):
        kind = _KINDS[match.group(1).lower()]
        start = int(match.group(2))
        end = int(match.group(3) or start)
        if start > end:
            out.append(_warning(f'"{match.group(0)}"', "the range is reversed"))
        elif passage is None:
            out.append(_warning(f'"{match.group(0)}"', why))
        elif not passage.covers(kind, start, end):
            out.append(_warning(f'"{match.group(0)}"', "the passage cited here is ", Data(passage.label)))
    return out


@dataclass(frozen=True)
class Data:
    """A value from a document, the index or the answer inside a warning's reason: shown escaped (D19)."""

    value: str


def _warning(subject: str, *reason: str | Data) -> Text:
    """One unverified line. The subject and every Data part of the reason are rendered with the literal
    formatter, so a path or label from an indexed file can't put raw control characters (such as U+202E,
    which reorders text) on the terminal. Plain str parts are this module's own fixed wording."""
    parts: list[Any] = [("  unverified: ", "yellow"), lit(subject, "yellow"), (" (", "yellow")]
    parts += [lit(part.value, "yellow") if isinstance(part, Data) else (part, "yellow") for part in reason]
    parts.append((")", "yellow"))
    return Text.assemble(*parts)
