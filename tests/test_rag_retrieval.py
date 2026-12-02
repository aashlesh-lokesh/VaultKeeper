"""Tests for vaultkeeper.rag.retrieval: hybrid search, eligibility, chunk lookup, status.
Real files and real SQLite; embeddings come from a fake transport. Everything lives under tmp_path."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import httpx2
import pytest

from test_rag_embed import LOCAL_MODEL, unit
from test_rag_extract import docx, pdf
from test_rag_indexer import World, hard_link, symbolic_link
from test_rag_sources import age, make_dir_link, put
from vaultkeeper.common.config import Config
from vaultkeeper.common.errors import VaultError
from vaultkeeper.rag import retrieval as R
from vaultkeeper.rag import sources as S
from vaultkeeper.rag.embed import OllamaEmbedder
from vaultkeeper.rag.indexer import run_index
from vaultkeeper.rag.store import IndexReader, IndexStore, index_path

DOC, QUERY = "search_document: ", "search_query: "
# Words of one concept share a direction, so "fruit" is near "apple" without sharing a word with it.
CONCEPTS = [{"apple", "banana", "fruit"}, {"tcp", "packet", "network"}, {"cat", "dog", "pet"}, {"rent", "invoice", "money"}]


def concept_vector(text: str) -> list[float]:
    words = re.findall(r"\w+", text.lower())
    return [float(sum(w in c for w in words)) for c in CONCEPTS] + [0.0, 0.0, 0.0, 0.1]


class Lab(World):
    """A World whose fake Ollama understands concepts and records what it was asked to embed."""

    def __init__(self, tmp: Path):
        super().__init__(tmp)
        self.settings.update(chunk_chars=200, chunk_overlap_chars=0, embed_batch_size=8)
        self.inputs: list[str] = []
        self.vector: Callable[[str], list[float]] = concept_vector

    def embedder(self, env: dict[str, str] | None = None) -> OllamaEmbedder:
        def handle(request: httpx2.Request) -> httpx2.Response:
            if request.url.path.endswith("/api/show"):
                self.shown += 1
                return httpx2.Response(200, json=self.model_info)
            inputs = json.loads(request.content)["input"]
            self.inputs += inputs
            failure = self.fail(inputs)
            texts = [t.removeprefix(DOC).removeprefix(QUERY) for t in inputs]
            return failure or httpx2.Response(200, json={"embeddings": [self.vector(t) for t in texts]})

        return OllamaEmbedder(self.config().rag, env or {}, transport=httpx2.MockTransport(handle))

    def index(self, **kw):
        with self.embedder() as embedder:
            return run_index(self.config(**kw), embedder)

    def search(self, query, k=None, *, config: Config | None = None, env: dict[str, str] | None = None) -> dict:
        self.inputs.clear()
        with self.embedder(env) as embedder:
            return R.search_documents(config or self.config(), query, k, embedder.embed_query, embedder.spec)

    def found(self, query, k=None, **kw) -> list[str]:
        return [r["rel"] for r in self.search(query, k, **kw)["results"]]

    def get(self, chunk_id, **kw) -> dict:
        return R.get_chunk(self.config(**kw), chunk_id)

    def id_of(self, rel: str) -> int:
        return self.rows(f"SELECT chunk_id FROM chunks JOIN sources USING (source_id) WHERE rel = '{rel}' ORDER BY ordinal")[0][0]


@pytest.fixture
def lab(tmp_path: Path) -> Lab:
    return Lab(tmp_path)


def code(fn, *args, **kwargs) -> str:
    with pytest.raises(VaultError) as info:
        fn(*args, **kwargs)
    return info.value.code


def message(fn, *args, **kwargs) -> str:
    with pytest.raises(VaultError) as info:
        fn(*args, **kwargs)
    return str(info.value)


# --- results and ranking -----------------------------------------------------------------------------


def test_result_shape_and_citations(lab: Lab):
    put(lab.docs / "sub" / "naïve 日本.md", "intro\n\napple pie recipe\nwith cream")
    put(lab.docs / "b.pdf", pdf("nothing here", "the tcp packet page"))
    put(lab.docs / "c.docx", docx("one", "the dog paragraph"))
    lab.settings.update(chunk_chars=30)
    lab.index()
    result = lab.search("apple recipe", 1)
    (hit,) = result["results"]
    path = (lab.docs / "sub" / "naïve 日本.md").resolve().as_posix()
    assert hit["path"] == path and hit["rel"] == "sub/naïve 日本.md"
    assert hit["citation"] == {"kind": "line", "start": 1, "end": 3, "label": "lines 1-3"}
    assert hit["snippet"] == "intro\n\napple pie recipe" and hit["snippet_truncated"] is False
    assert hit["keyword_rank"] == 1 and hit["vector_rank"] == 1 and hit["score"] == pytest.approx(2 / 61)
    assert set(hit) == {"chunk_id", "path", "rel", "citation", "snippet", "snippet_truncated", "score", "keyword_rank", "vector_rank"}
    assert result["returned"] == 1 and result["k"] == 1 and result["complete"] is True and result["filtered"] == {}
    json.dumps(result, allow_nan=False)
    assert lab.search("packet", 1)["results"][0]["citation"] == {"kind": "page", "start": 2, "end": 2, "label": "page 2"}
    assert lab.search("dog", 1)["results"][0]["citation"]["kind"] == "paragraph"


def test_only_the_query_prefix_is_used_and_only_one_text_is_sent(lab: Lab):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    lab.search("red   fruit\n")
    assert lab.inputs == ["search_query: red fruit"]


def test_the_vector_branch_finds_what_no_keyword_matches(lab: Lab):
    put(lab.docs / "a.txt", "banana bread"), put(lab.docs / "b.txt", "tcp handshake")
    lab.index()
    hit = lab.search("fruit", 1)["results"][0]
    assert hit["rel"] == "a.txt" and hit["keyword_rank"] is None and hit["vector_rank"] == 1


def test_the_keyword_branch_finds_what_the_vector_branch_ranks_last(lab: Lab):
    lab.settings.update(search_candidates=2, search_max_k=2, search_default_k=2, search_max_scanned=2)
    put(lab.docs / "a.txt", "banana fruit"), put(lab.docs / "b.txt", "apple fruit")
    put(lab.docs / "c.txt", "zyzzyva cat dog pet")  # far from the query in meaning, but contains its rare word
    lab.index()
    result = lab.search("fruit zyzzyva")
    assert "c.txt" in [r["rel"] for r in result["results"]]
    hit = next(r for r in result["results"] if r["rel"] == "c.txt")
    assert hit["keyword_rank"] == 1 and hit["vector_rank"] is None


def test_agreement_of_both_branches_wins(lab: Lab):
    put(lab.docs / "both.txt", "apple banana fruit salad"), put(lab.docs / "vector.txt", "banana banana")
    put(lab.docs / "keyword.txt", "salad dog pet cat")
    lab.index()
    results = lab.search("fruit salad")["results"]
    assert results[0]["rel"] == "both.txt"
    assert results[0]["score"] == pytest.approx(1 / (60 + results[0]["keyword_rank"]) + 1 / (60 + results[0]["vector_rank"]))
    assert [r["score"] for r in results] == sorted((r["score"] for r in results), reverse=True)


def chunk(chunk_id: int, path: str = "/a", ordinal: int = 0):
    row = R.SourceRow(1, path, (0, 0, 0, ""), "", "", "ok", 1, "/", path)
    return R.StoredChunk(chunk_id, ordinal, "t", "line", 1, 1, row)


def test_reciprocal_rank_fusion_by_hand():
    a, b, c = chunk(1, "/a"), chunk(2, "/b"), chunk(3, "/c")
    fused = R.fuse([R._Branch("keyword", [a, b]), R._Branch("vector", [b, c])])
    assert [(f.chunk.chunk_id, f.ranks) for f in fused] == [(2, {"keyword": 2, "vector": 1}), (1, {"keyword": 1}), (3, {"vector": 2})]
    assert [f.score for f in fused] == [1 / 61 + 1 / 62, 1 / 61, 1 / 62]


def test_fusion_ties_depend_on_path_and_position_only():
    x, y, z = chunk(9, "/a", 1), chunk(5, "/b", 0), chunk(7, "/a", 0)
    orders = []
    for first, second in (([x], [y]), ([y], [x])):  # swapped branches, same ranks
        fused = R.fuse([R._Branch("keyword", first), R._Branch("vector", second)])
        assert fused[0].score == fused[1].score
        orders.append([f.chunk.chunk_id for f in fused])
    assert orders == [[9, 5], [9, 5]]
    assert [f.chunk.chunk_id for f in R.fuse([R._Branch("keyword", [x]), R._Branch("vector", [z])])] == [7, 9]
    # the same two ranks in either branch give exactly the same score
    p, q = chunk(1, "/p"), chunk(2, "/q")
    pads = [chunk(100 + i, f"/z{i}") for i in range(40)]
    fused = {f.chunk.chunk_id: f.score for f in R.fuse([R._Branch("keyword", [p, *pads, q]), R._Branch("vector", [q, *pads, p])])}
    assert fused[1] == fused[2]


def test_identical_documents_are_ordered_by_path_whatever_the_row_order(lab: Lab, tmp_path: Path):
    for name in ("c.txt", "a.txt", "d.txt", "b.txt"):  # indexed in this order, one run each
        put(lab.docs / name, "apple apple")
        lab.index()
    assert lab.found("apple") == ["a.txt", "b.txt", "c.txt", "d.txt"]
    first = lab.search("apple")
    assert lab.search("apple") == first
    os.replace(put(tmp_path / "x.txt", "apple apple"), lab.docs / "a.txt")  # new row ids for a.txt
    put(lab.docs / "a.txt", "apple  apple")
    lab.index()
    assert lab.found("apple") == ["a.txt", "b.txt", "c.txt", "d.txt"]


# --- query handling ------------------------------------------------------------------------------------


@pytest.mark.parametrize("query", ["", "   ", "\n\t", "!!!", "?? -- ** ()", '"', '""', "'", "\\", "😀", "\0", "*", "^", ":", "…—·"])
def test_queries_without_a_letter_or_digit_are_rejected_without_asking_ollama(lab: Lab, query: str):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    shown = lab.shown
    assert code(lab.search, query) == "INVALID_ARGUMENT"
    assert lab.inputs == [] and lab.shown == shown


@pytest.mark.parametrize("query", [None, 5, True, ["a"], {"q": 1}, b"apple"])
def test_query_must_be_a_string(lab: Lab, query):
    assert code(lab.search, query) == "INVALID_ARGUMENT"


def test_query_length_is_bounded(lab: Lab):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    lab.settings["search_max_query_chars"] = 10
    assert lab.search("a" * 10)["query"] == "a" * 10
    assert code(lab.search, "a" * 11) == "INVALID_ARGUMENT" and lab.inputs == []


def test_invalid_unicode_is_rejected(lab: Lab):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    assert code(lab.search, "apple \ud800") == "INVALID_ARGUMENT" and lab.inputs == []


@pytest.mark.parametrize(
    "query",
    [
        "apple AND", "AND OR NOT", "apple NOT apple", "NEAR(apple pie)", "apple*", "^apple", "text:apple", "chunks_fts:apple", "-apple", "+apple",
        '"apple', 'apple"', '"', "a\"b", "apple) OR (", "(((apple", "{text} : apple", "apple\0 OR x", "apple' OR '1'='1", "; DROP TABLE chunks; --",
        "apple\x1b[2J", "C++", "a.b.c", "x/y\\z", "don't", "co-op", "50%", "#tag @user", "apple AND (banana OR", "a" * 999, "क्‍ष", "日本語 text",
    ],
)  # fmt: skip
def test_operators_and_punctuation_are_literal_text(lab: Lab, query: str):
    put(lab.docs / "a.txt", "apple pie"), put(lab.docs / "b.txt", "tcp")
    lab.index()
    if any(c.isalnum() for c in query):
        assert lab.search(query)["returned"] == 2  # never an FTS5 error; the vector branch always answers
    assert lab.rows("SELECT count(*) FROM chunks") == [(2,)]


def keyword_hits(lab: Lab, query: str) -> list[str]:
    return sorted(r["rel"] for r in lab.search(query)["results"] if r["keyword_rank"])


def test_operator_words_match_as_words(lab: Lab):
    put(lab.docs / "and.txt", "this and that"), put(lab.docs / "not.txt", "do not"), put(lab.docs / "apple.txt", "apple")
    lab.index()
    assert keyword_hits(lab, "AND") == ["and.txt"]
    assert keyword_hits(lab, "apple NOT") == ["apple.txt", "not.txt"]  # not an exclusion


def test_terms_are_literal_phrases_ored_together(lab: Lab):
    put(lab.docs / "phrase.txt", "the co-op store"), put(lab.docs / "split.txt", "co is not next to op")
    put(lab.docs / "prefix.txt", "cooperative"), put(lab.docs / "accent.txt", "naïve CAFÉ")
    lab.index()
    assert keyword_hits(lab, "co-op") == ["phrase.txt"]  # adjacent, as written
    assert keyword_hits(lab, "coop*") == []  # no prefix search
    assert keyword_hits(lab, "naive cafe") == ["accent.txt"]  # case and accents are ignored
    assert keyword_hits(lab, "store cooperative zzz") == ["phrase.txt", "prefix.txt"]


def test_keyword_expression():
    assert R.keyword_expression('say "hi" AND say') == ('"say" OR """hi""" OR "AND"', False)
    assert R.keyword_expression("a !!! b") == ('"a" OR "b"', False)
    many = " ".join(f"t{i}" for i in range(R.MAX_QUERY_TERMS + 1))
    expression, cut = R.keyword_expression(many)
    assert cut and expression.count(" OR ") == R.MAX_QUERY_TERMS - 1


def test_too_many_terms_are_reported(lab: Lab):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    result = lab.search(" ".join(f"t{i}" for i in range(40)))
    assert result["complete"] is False and result["incomplete_reasons"] == ["query_terms"]


# --- limits ---------------------------------------------------------------------------------------------


def fill(lab: Lab, n: int, text: str = "apple number {}") -> None:
    for i in range(n):
        put(lab.docs / f"{i:03d}.txt", text.format(i))
    lab.index()


@pytest.mark.parametrize("k, returned", [(None, 5), (1, 1), (3, 3), (20, 20), (21, 20), (10**30, 20)])
def test_k_is_bounded_and_echoed(lab: Lab, k, returned: int):
    fill(lab, 25)
    result = lab.search("apple", k)
    assert result["returned"] == len(result["results"]) == returned == result["k"]


@pytest.mark.parametrize("k", [0, -1, True, 1.0, "5", [5]])
def test_invalid_k(lab: Lab, k):
    assert code(lab.search, "apple", k) == "INVALID_ARGUMENT"


def test_fewer_results_than_k(lab: Lab):
    fill(lab, 2)
    result = lab.search("apple", 10)
    assert result["returned"] == 2 and result["complete"] is True


def test_snippets_are_bounded(lab: Lab):
    lab.settings.update(search_snippet_chars=7)
    put(lab.docs / "a.txt", "apple 😀 and more"), put(lab.docs / "b.txt", "apple 7")
    lab.index()
    hits = {r["rel"]: r for r in lab.search("apple")["results"]}
    assert hits["a.txt"]["snippet"] == "apple 😀" and hits["a.txt"]["snippet_truncated"] is True
    assert hits["b.txt"]["snippet"] == "apple 7" and hits["b.txt"]["snippet_truncated"] is False


def test_candidate_limit_is_reported_and_holds(lab: Lab):
    lab.settings.update(search_candidates=5, search_max_k=5, search_max_scanned=100)
    fill(lab, 8)
    result = lab.search("apple")
    assert result["returned"] == 5 and result["complete"] is False
    assert result["incomplete_reasons"] == ["keyword_candidates", "vector_candidates"]


@pytest.mark.parametrize("n, complete", [(5, True), (6, False)])
def test_candidate_limit_exactly_reached_is_complete(lab: Lab, n: int, complete: bool):
    lab.settings.update(search_candidates=5, search_max_k=5, search_max_scanned=100)
    fill(lab, n)
    assert lab.search("apple")["complete"] is complete


def test_scan_limit_bounds_the_work_and_is_reported(lab: Lab, monkeypatch):
    """Ineligible chunks use up the scan budget; the usable one beyond it may be missed, and that is said."""
    lab.settings.update(search_candidates=4, search_max_k=4, search_default_k=4, search_max_scanned=4)
    fill(lab, 6, "apple")  # identical: ranked by path
    for i in range(4):
        (lab.docs / f"{i:03d}.txt").write_text("changed")
    checked: list[str] = []
    real = R.current_source
    monkeypatch.setattr(R, "current_source", lambda scope, path: (checked.append(path.name), real(scope, path))[1])
    result = lab.search("apple")
    assert result["returned"] == 0 and result["filtered"] == {"changed": 4}
    assert result["complete"] is False and result["incomplete_reasons"] == ["keyword_scan_limit", "vector_scan_limit"]
    assert sorted(checked) == ["000.txt", "001.txt", "002.txt", "003.txt"]  # each source once, none beyond the limit
    lab.settings.update(search_max_scanned=6)
    result = lab.search("apple")
    assert [r["rel"] for r in result["results"]] == ["004.txt", "005.txt"] and result["complete"] is True


@pytest.mark.parametrize("limit", [1, 2, 5, 9])
def test_ties_at_the_cut_off_are_ordered_by_path_not_by_row(lab: Lab, limit: int):
    """All equally near. Indexed in reverse, so row order is the opposite of path order."""
    for i in reversed(range(10)):
        put(lab.docs / f"{i}.txt", "apple")
        lab.index()
    with lab.embedder() as embedder:
        vector = embedder.embed_query("fruit")
    with IndexReader.open(index_path(lab.config())) as reader:
        assert [c.source.rel for c in reader.vector_candidates(vector, limit + 1)] == [f"{i}.txt" for i in range(limit + 1)]


def test_the_exact_scan_is_used_only_for_a_tie_at_the_cut_off(lab: Lab, monkeypatch):
    for i in range(6):
        put(lab.docs / f"{i}.txt", "apple " * (i + 1) + "tcp")  # six different distances
    lab.index()
    queries: list[str] = []
    real = IndexReader._all
    monkeypatch.setattr(IndexReader, "_all", lambda self, sql, p=(): (queries.append(sql), real(self, sql, p))[1])
    with lab.embedder() as embedder:
        vector = embedder.embed_query("fruit")
    with IndexReader.open(index_path(lab.config())) as reader:
        order = [c.source.rel for c in reader.vector_candidates(vector, 6)]
        assert [c.source.rel for c in reader.vector_candidates(vector, 4)] == order[:4]
        assert len(reader.vector_candidates(vector, 50)) == 6
    assert order == [f"{i}.txt" for i in (5, 4, 3, 2, 1, 0)] and not any("vec_distance_cosine" in q for q in queries)


def test_the_configured_limits_are_returned(lab: Lab):
    fill(lab, 1)
    assert lab.search("apple")["limits"] == {
        "search_max_k": 20, "search_candidates": 50, "search_max_scanned": 400, "search_snippet_chars": 400, "max_query_terms": 32,
    }  # fmt: skip


# --- eligibility: old rows still in SQLite ---------------------------------------------------------------


def change(lab: Lab) -> None:
    (lab.docs / "x.txt").write_text("secret apple!")  # other size


def change_same_size(lab: Lab) -> None:
    (lab.docs / "x.txt").write_text("SECRET APPLE")


def touch(lab: Lab) -> None:
    os.utime(lab.docs / "x.txt", (1_100_000_000, 1_100_000_000))


def remove(lab: Lab) -> None:
    (lab.docs / "x.txt").unlink()


def move_to_trash(lab: Lab) -> None:
    trash = lab.docs / ".vaultkeeper_trash"
    trash.mkdir()
    (lab.docs / "x.txt").rename(trash / "x.txt")


def replace_by_copy(lab: Lab) -> None:
    os.replace(age(put(lab.tmp / "copy.txt", "secret apple")), lab.docs / "x.txt")


def replace_by_symlink(lab: Lab) -> None:
    target = put(lab.docs / "elsewhere.txt", "secret apple")
    (lab.docs / "x.txt").unlink()
    symbolic_link(target, lab.docs / "x.txt")


def replace_by_outside_symlink(lab: Lab) -> None:
    target = put(lab.tmp / "outside.txt", "secret apple")
    (lab.docs / "x.txt").unlink()
    symbolic_link(target, lab.docs / "x.txt")


def replace_by_folder(lab: Lab) -> None:
    (lab.docs / "x.txt").unlink()
    (lab.docs / "x.txt").mkdir()


@pytest.mark.parametrize(
    "action, reason",
    [(change, "changed"), (change_same_size, "changed"), (touch, "changed"), (replace_by_copy, "changed"), (replace_by_folder, "changed"),
     (remove, "missing"), (move_to_trash, "missing"), (replace_by_symlink, "changed"), (replace_by_outside_symlink, "out_of_scope")],
)  # fmt: skip
def test_stale_sources_are_never_returned(lab: Lab, action, reason: str):
    age(put(lab.docs / "x.txt", "secret apple")), put(lab.docs / "y.txt", "plain apple")
    lab.index()
    chunk_id = lab.id_of("x.txt")
    assert lab.found("secret apple") == ["x.txt", "y.txt"] and lab.get(chunk_id)["text"] == "secret apple"
    before = lab.snapshot()
    action(lab)
    result = lab.search("secret apple")
    assert [r["rel"] for r in result["results"]] == ["y.txt"] and result["filtered"] == {reason: 1}
    assert "secret" not in json.dumps(result["results"])
    text = message(lab.get, chunk_id)
    assert text.startswith("CHUNK_UNAVAILABLE") and reason in text and "secret" not in text and "x.txt" not in text
    assert lab.snapshot() == before  # the rows are still there; reading never changes the index


def test_metadata_restored_content_is_the_documented_blind_spot_only_on_windows(lab: Lab):
    path = age(put(lab.docs / "x.txt", "secret apple"))
    lab.index()
    path.write_text("SECRET APPLE")
    age(path)
    assert (lab.found("secret") == []) is (os.name != "nt")  # POSIX ctime catches it (D22)


def test_an_excluded_source_is_not_returned(lab: Lab):
    put(lab.docs / "private" / "x.txt", "secret apple"), put(lab.docs / "y.txt", "plain apple")
    lab.index()
    chunk_id = lab.id_of("private/x.txt")
    config = lab.config(index_exclude=(*Config.index_exclude, "private"))
    result = lab.search("secret apple", config=config)
    assert [r["rel"] for r in result["results"]] == ["y.txt"] and result["filtered"] == {"out_of_scope": 1}
    assert code(lab.get, chunk_id, index_exclude=config.index_exclude) == "CHUNK_UNAVAILABLE"


def test_a_source_outside_a_narrowed_scope_is_not_returned(lab: Lab):
    put(lab.docs / "x.txt", "secret apple"), put(lab.docs / "sub" / "y.txt", "plain apple")
    lab.index()
    config = lab.config(index_folders=((lab.docs / "sub").resolve(),))
    result = lab.search("secret apple", config=config)
    assert [r["rel"] for r in result["results"]] == ["y.txt"]  # rel follows the CURRENT scope
    assert result["filtered"] == {"out_of_scope": 1}
    assert code(lab.get, lab.id_of("x.txt"), index_folders=config.index_folders) == "CHUNK_UNAVAILABLE"


@pytest.mark.parametrize("folder", ["bin", "deep/er/bin"])
def test_a_source_that_lies_in_a_trash_folder_now_is_not_returned(lab: Lab, folder: str):
    """Its path did not change; what counts as trash did."""
    put(lab.docs / folder / "x.txt", "secret apple")
    lab.index()
    result = lab.search("secret apple", config=lab.config(trash_dir_name="bin"))
    assert result["results"] == [] and result["filtered"] == {"out_of_scope": 1}
    assert code(lab.get, lab.id_of(f"{folder}/x.txt"), trash_dir_name="bin") == "CHUNK_UNAVAILABLE"


@pytest.mark.parametrize("inside", [True, False])
def test_a_folder_replaced_by_a_link_hides_its_sources(lab: Lab, inside: bool):
    put(lab.docs / "sub" / "x.txt", "secret apple")
    lab.index()
    chunk_id = lab.id_of("sub/x.txt")
    target = (lab.docs if inside else lab.tmp) / "moved"
    (lab.docs / "sub").rename(target)
    make_dir_link(lab.docs / "sub", target)
    result = lab.search("secret apple")
    assert result["results"] == [] and result["filtered"] == {"changed" if inside else "out_of_scope": 1}
    assert code(lab.get, chunk_id) == "CHUNK_UNAVAILABLE"


def test_an_index_folder_replaced_by_a_link_stops_every_read(lab: Lab):
    put(lab.docs / "x.txt", "secret apple")
    lab.index()
    chunk_id, config = lab.id_of("x.txt"), lab.config()
    lab.docs.rename(lab.tmp / "moved")
    make_dir_link(lab.docs, lab.tmp / "moved")
    shown = lab.shown
    assert code(lab.search, "secret", config=config) == "ROOT_UNAVAILABLE" and lab.inputs == [] and lab.shown == shown
    assert code(R.get_chunk, config, chunk_id) == "ROOT_UNAVAILABLE"


def test_an_uninspectable_source_is_not_returned(lab: Lab, monkeypatch):
    put(lab.docs / "x.txt", "secret apple")
    lab.index()
    real = os.lstat

    def deny(path, *args, **kwargs):
        if os.path.basename(os.fspath(path)) == "x.txt":
            raise PermissionError(13, "denied")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", deny)
    assert lab.search("secret")["filtered"] == {"inaccessible": 1}


def test_a_source_changed_while_ollama_was_thinking_is_not_returned(lab: Lab):
    path = age(put(lab.docs / "x.txt", "secret apple"))
    lab.index()
    lab.fail = lambda inputs: path.write_text("new content") and None
    result = lab.search("secret apple")
    assert result["results"] == [] and result["filtered"] == {"changed": 1}


def test_an_exclusion_is_applied_before_fusion_so_it_frees_the_place(lab: Lab):
    for i in range(6):
        put(lab.docs / "private" / f"{i}.txt", "apple apple apple")
    put(lab.docs / "z.txt", "one apple among many other words here")
    lab.index()
    config = lab.config(index_exclude=(*Config.index_exclude, "private"))
    (hit,) = lab.search("apple", 1, config=config)["results"]
    assert hit["rel"] == "z.txt" and hit["keyword_rank"] == 1 and hit["vector_rank"] == 1  # ranks count eligible chunks only


def test_a_changed_source_is_returned_again_after_reindexing(lab: Lab):
    path = put(lab.docs / "x.txt", "apple one")
    lab.index()
    old = lab.id_of("x.txt")
    path.write_text("apple two, longer")
    assert lab.found("apple") == []
    lab.index()
    (hit,) = lab.search("apple")["results"]
    assert hit["snippet"] == "apple two, longer"
    assert code(lab.get, old) == "CHUNK_NOT_FOUND"  # ids are never reused
    assert lab.get(hit["chunk_id"])["text"] == "apple two, longer"


def test_a_case_only_rename_returns_the_current_spelling(lab: Lab):
    put(lab.docs / "x.txt", "apple")
    lab.index()
    (lab.docs / "x.txt").rename(lab.docs / "X.TXT")
    results = lab.search("apple")["results"]
    if os.name == "nt":
        assert [r["path"] for r in results] == [(lab.docs.resolve() / "X.TXT").as_posix()]
    else:
        assert results == []


def test_file_ops_scope_plays_no_part(lab: Lab):
    put(lab.docs / "x.txt", "apple")
    lab.index()
    assert lab.found("apple") == ["x.txt"]  # allowed_roots is a different folder


# --- Ollama and the index ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fail, expected",
    [
        (lambda inputs: httpx2.Response(500), "EMBED_SERVER_ERROR"),
        (lambda inputs: httpx2.Response(404), "EMBED_MODEL_MISSING"),
        (lambda inputs: httpx2.Response(400), "EMBED_REJECTED"),
        (lambda inputs: httpx2.Response(200, json={"embeddings": [[1.0]]}), "EMBED_BAD_RESPONSE"),
        (lambda inputs: (_ for _ in ()).throw(httpx2.ConnectError("refused")), "EMBED_UNAVAILABLE"),
    ],
)
def test_ollama_failures_are_errors_not_keyword_only_results(lab: Lab, fail, expected: str):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    lab.fail = fail
    assert code(lab.search, "apple") == expected


def test_a_remote_model_gets_no_query(lab: Lab):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    lab.model_info = {**LOCAL_MODEL, "remote_host": "https://ollama.com"}
    assert code(lab.search, "private question") == "EMBED_REMOTE_MODEL" and lab.inputs == []


def test_extreme_query_vectors_are_normalized_like_the_stored_ones(lab: Lab):
    put(lab.docs / "a.txt", "apple"), put(lab.docs / "b.txt", "tcp")
    lab.index()
    lab.vector = lambda text: [3e38 * v for v in concept_vector(text)]
    with lab.embedder() as embedder:
        assert embedder.embed_query("apple") == unit(concept_vector("apple"))
    assert lab.found("fruit")[0] == "a.txt"


def test_search_without_an_index_creates_nothing_and_asks_nobody(lab: Lab):
    put(lab.docs / "a.txt", "apple")
    assert "index_folders" in message(lab.search, "apple")
    assert code(lab.search, "apple") == "INDEX_NOT_FOUND" and code(lab.get, 1) == "INDEX_NOT_FOUND"
    assert lab.inputs == [] and lab.shown == 0 and not (lab.tmp / "data").exists()


def test_an_index_without_chunks_gives_no_results_without_ollama(lab: Lab):
    put(lab.docs / "a.txt", "")
    lab.index()
    result = lab.search("apple")
    assert result["results"] == [] and result["complete"] is True and lab.inputs == [] and lab.shown == 0


def test_disabled_indexing(lab: Lab):
    assert code(lab.search, "apple", config=lab.config(index_folders=())) == "INDEX_DISABLED"
    assert code(lab.get, 1, index_folders=()) == "INDEX_DISABLED"


def test_an_incompatible_index_is_refused_before_embedding(lab: Lab):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    shown = lab.shown
    assert code(lab.search, "apple", env={"OLLAMA_EMBEDDING_MODEL": "other"}) == "INDEX_INCOMPATIBLE"
    assert lab.inputs == [] and lab.shown == shown
    assert lab.get(lab.id_of("a.txt"))["text"] == "apple"  # lookup needs no embedding at all


def test_search_during_an_indexing_run_sees_the_committed_state(lab: Lab):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    put(lab.docs / "b.txt", "apple too")
    seen: list[list[str]] = []
    other = Lab.__new__(Lab)
    other.__dict__.update(lab.__dict__, inputs=[], fail=lambda inputs: None)
    lab.fail = lambda inputs: seen.append(other.found("apple")) and None  # while b.txt is being embedded
    lab.index()
    assert seen == [["a.txt"]]
    lab.fail = lambda inputs: None
    assert lab.found("apple") == ["a.txt", "b.txt"]


def test_a_reader_is_one_snapshot(lab: Lab):
    path = put(lab.docs / "a.txt", "apple one")
    lab.index()
    with IndexReader.open(index_path(lab.config())) as reader:
        path.write_text("apple two, longer")
        lab.index()
        (found,) = reader.keyword_candidates('"apple"', 10)
        assert found.text == "apple one" and found.source.metadata[0] == len("apple one")


# --- read-only ------------------------------------------------------------------------------------------------


def test_reads_do_not_change_the_database(lab: Lab):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    path = index_path(lab.config())
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    before = path.read_bytes()
    lab.search("apple"), lab.get(lab.id_of("a.txt")), R.index_status(lab.config(), lab.embedder)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "sql",
    ["DELETE FROM chunks", "UPDATE sources SET status = 'x'", "CREATE TABLE t (x)", "DROP TABLE chunks_fts", "DELETE FROM chunks_vec",
     "INSERT INTO chunks_fts(rowid, text) VALUES (99, 'x')"],
)  # fmt: skip
def test_a_reader_cannot_write(lab: Lab, sql: str):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    with IndexReader.open(index_path(lab.config())) as reader:
        with pytest.raises(sqlite3.OperationalError, match="readonly|read-only"):
            reader._conn.execute(sql)


def test_a_reader_cannot_load_extensions(lab: Lab):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    with IndexReader.open(index_path(lab.config())) as reader, pytest.raises(sqlite3.OperationalError, match="not authorized"):
        reader._conn.execute("SELECT load_extension('x')")


def test_odd_characters_in_the_index_path(lab: Lab):
    name = "i #1 %20 é" + ("" if os.name == "nt" else " ?mode=rwc&x") + ".db"
    put(lab.docs / "a.txt", "apple")
    config = lab.config(index_db_path=lab.tmp / "data" / name)
    lab.index(index_db_path=config.index_db_path)
    assert lab.found("apple", config=config) == ["a.txt"]
    assert {p.name.split(".db")[0] for p in (lab.tmp / "data").iterdir()} == {name.removesuffix(".db")}


@pytest.mark.parametrize("make_alias", [hard_link, symbolic_link])
def test_reads_refuse_an_index_file_that_aliases_another_file(lab: Lab, make_alias):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    path = index_path(lab.config())
    for suffix in ("-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)
    victim = put(lab.tmp / "victim.txt", "precious")
    make_alias(victim, Path(f"{path}-shm"))
    assert code(lab.search, "apple") == "INDEX_INVALID_PATH" and code(lab.get, 1) == "INDEX_INVALID_PATH"
    assert R.index_status(lab.config(), lab.embedder)["index"]["state"] == "unusable"
    assert victim.read_text() == "precious"


@pytest.mark.parametrize("content", [b"", b"not a database" * 100])
def test_reads_of_something_that_is_not_an_index(lab: Lab, content: bytes):
    path = put(lab.tmp / "data" / "vaultkeeper_index.db", content)
    expected = "INDEX_NOT_FOUND" if not content else "INDEX_ERROR"
    assert code(lab.search, "apple") == expected and code(lab.get, 1) == expected
    assert path.read_bytes() == content and [p.name for p in path.parent.iterdir()] == [path.name]


def test_a_foreign_database_is_refused(lab: Lab):
    path = lab.tmp / "data" / "vaultkeeper_index.db"
    path.parent.mkdir()
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE chunks (text)")
    conn.commit()
    conn.close()
    assert code(lab.search, "apple") == "INDEX_FOREIGN_DB"


@pytest.mark.parametrize("value", ["", "0", "x", "99999999", "-4", "4.0", "²", "70000"])
def test_a_damaged_stored_dimension_is_incompatible(lab: Lab, value: str):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    conn = sqlite3.connect(index_path(lab.config()))
    conn.execute("UPDATE meta SET value = ? WHERE key = 'embedding_dimensions'", (value,))
    conn.commit()
    conn.close()
    assert code(lab.get, 1) in ("INDEX_INCOMPATIBLE", "INDEX_ERROR")


# --- get_chunk -----------------------------------------------------------------------------------------------


def test_get_chunk_returns_the_full_text_with_its_citation_without_ollama(lab: Lab):
    lab.settings.update(search_snippet_chars=5)
    put(lab.docs / "a.txt", "apple one\napple two")
    lab.index()
    lab.fail = lambda inputs: pytest.fail("must not embed")
    shown = lab.shown
    found = lab.get(lab.id_of("a.txt"))
    assert found == {
        "chunk_id": lab.id_of("a.txt"),
        "path": (lab.docs / "a.txt").resolve().as_posix(),
        "rel": "a.txt",
        "citation": {"kind": "line", "start": 1, "end": 2, "label": "lines 1-2"},
        "text": "apple one\napple two",
        "chars": 19,
    }
    assert lab.shown == shown


@pytest.mark.parametrize("chunk_id", [0, -1, 10**6, 2**63 - 1, 2**63, 10**40])
def test_unknown_chunk_ids(lab: Lab, chunk_id: int):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    assert code(lab.get, chunk_id) == "CHUNK_NOT_FOUND"


@pytest.mark.parametrize("chunk_id", [True, 1.0, "1", None, [1]])
def test_chunk_id_must_be_an_integer(lab: Lab, chunk_id):
    assert code(lab.get, chunk_id) == "INVALID_ARGUMENT"


# --- status --------------------------------------------------------------------------------------------------


def test_status_before_and_after_indexing(lab: Lab):
    put(lab.docs / "a.txt", "apple"), put(lab.docs / "empty.txt", "")
    status = R.index_status(lab.config(), lab.embedder)
    assert status["enabled"] is True and status["index"]["state"] == "missing" and status["scope_error"] is None
    assert status["embedding"]["configured"]["model"] == "nomic-embed-text" and status["embedding"]["compatible"] is None
    assert not (lab.tmp / "data").exists()
    lab.index()
    shown = lab.shown
    lab.fail = lambda inputs: pytest.fail("must not embed")
    status = R.index_status(lab.config(), lab.embedder)
    assert status["index"] | {"last_indexed_at": 0} == {
        "state": "ready", "path": index_path(lab.config()).as_posix(), "error": None,
        "sources": 2, "chunks": 1, "outcomes": {"empty": 1, "ok": 1}, "last_indexed_at": 0,
    }  # fmt: skip
    assert status["index"]["last_indexed_at"] and status["embedding"]["compatible"] is True and lab.shown == shown
    assert "apple" not in json.dumps(status)


def test_status_describes_problems_instead_of_failing(lab: Lab):
    assert R.index_status(lab.config(index_folders=()), lab.embedder)["enabled"] is False
    put(lab.docs / "a.txt", "apple")
    lab.index()
    status = R.index_status(lab.config(), lambda: lab.embedder({"OLLAMA_EMBEDDING_MODEL": "other"}))
    assert status["embedding"]["compatible"] is False and status["index"]["state"] == "ready"
    status = R.index_status(lab.config(), lambda: lab.embedder({"OLLAMA_BASE_URL": "http://example.com"}))
    assert status["embedding"]["error"].startswith("EMBED_CONFIG") and status["index"]["state"] == "ready"
    conn = sqlite3.connect(index_path(lab.config()))
    conn.execute("PRAGMA user_version = 99")
    conn.close()
    status = R.index_status(lab.config(), lab.embedder)
    assert status["index"]["state"] == "unusable" and status["index"]["error"].startswith("INDEX_INCOMPATIBLE")
    config = lab.config()
    lab.docs.rename(lab.tmp / "unplugged")
    assert R.index_status(config, lab.embedder)["scope_error"].startswith("ROOT_UNAVAILABLE")


# --- the shared source check -------------------------------------------------------------------------------


def test_current_source_is_what_discovery_returns(lab: Lab):
    put(lab.docs / "a.txt", "x"), put(lab.docs / "sub" / "b.md", "y")
    scope = S.IndexScope(lab.config())
    for source in S.discover(scope).files:
        assert S.current_source(scope, source.path) == source


@pytest.mark.parametrize("name", ["x.png", ".env", "node_modules/a.txt", ".vaultkeeper_trash/a.txt", "folder.txt/"])
def test_current_source_refuses_what_discovery_would_skip(lab: Lab, name: str):
    path = lab.docs / name
    if name.endswith("/"):
        path.mkdir()
    else:
        put(path, "x")
    with pytest.raises(VaultError):
        S.current_source(S.IndexScope(lab.config()), path.resolve())


def test_the_store_and_reader_agree(lab: Lab):
    put(lab.docs / "a.txt", "apple")
    lab.index()
    with IndexStore.open(index_path(lab.config()), lab.embedder().spec) as store, IndexReader.open(index_path(lab.config())) as reader:
        assert reader.chunk(lab.id_of("a.txt")).source == store.source((lab.docs / "a.txt").resolve())
        assert reader.spec == lab.embedder().spec
    assert replace(lab.embedder().spec) == lab.embedder().spec
