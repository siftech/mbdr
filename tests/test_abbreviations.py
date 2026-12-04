"""The abbreviation list: the shipped file, parsing, validation, the digest."""

from __future__ import annotations

import pytest
from mbdr.abbreviations import (
    DEFAULT,
    MAX_ENTRY_LENGTH,
    MAX_EXTRA,
    AbbreviationError,
    digest_of,
    load,
    normalize,
    normalize_extra,
    parse,
)


def test_the_shipped_file_loads_and_is_case_sensitive():
    assert DEFAULT.source is not None and DEFAULT.source.name == "abbreviations.txt"
    assert {"Dr", "Mr", "No", "e.g", "etc"} <= DEFAULT.entries
    assert "no" not in DEFAULT.entries  # "I said no." must end a sentence
    assert len(DEFAULT.digest) == 8


def test_comments_blank_lines_and_final_stops_are_ignored():
    lines = ["# a comment", "", "Dr", "Mr.  # trailing comment", "  e.g.  "]
    assert parse(lines) == {"Dr", "Mr", "e.g"}


@pytest.mark.parametrize(
    "entry", ["B52", "co-op", ".com", "", ".", "!", "Yahoo!!", "Wow?!", "Lt 2nd"]
)
def test_entries_that_could_never_match_are_rejected(entry):
    with pytest.raises(AbbreviationError):
        normalize(entry)


def test_a_bad_line_is_named():
    with pytest.raises(AbbreviationError, match=r"abbrev\.txt:3:"):
        parse(["Dr", "Mr", "B52"], source="abbrev.txt")


def test_digest_ignores_order_comments_and_duplicates(tmp_path):
    first = tmp_path / "first.txt"
    first.write_text("Dr\nMr\n")
    second = tmp_path / "second.txt"
    second.write_text("# reordered, commented, duplicated\nMr\n\nDr\nDr.\n")
    assert load(first).digest == load(second).digest


def test_digest_changes_when_an_entry_does():
    assert digest_of({"Dr", "Mr"}) != digest_of({"Dr", "Mr", "Sgt"})
    assert digest_of({"No"}) != digest_of({"no"})  # case matters


@pytest.mark.parametrize(
    ("entry", "normalized"),
    [
        ("Yahoo!", "Yahoo!"),  # a final ! or ? is kept: it says which mark
        ("Who Is It?", "Who Is It?"),
        ("  Mamma   Mia! ", "Mamma Mia!"),  # whitespace collapsed
        ("Lt. Col.", "Lt. Col"),  # a final full stop is implied, so dropped
    ],
)
def test_entries_may_end_in_any_mark_and_span_words(entry, normalized):
    assert normalize(entry) == normalized


def test_the_mark_is_part_of_the_entry():
    assert digest_of({"Yahoo"}) != digest_of({"Yahoo!"})
    assert {"Yahoo!", "Jeopardy!", "E!", "Mamma Mia!"} <= DEFAULT.entries


def test_extras_are_normalized_deduplicated_and_sorted():
    assert normalize_extra(["Sgt.", "Cmdr", "Sgt", "Adm."]) == ["Adm", "Cmdr", "Sgt"]


def test_extras_are_bounded():
    with pytest.raises(AbbreviationError, match="limit"):
        normalize_extra(["Ab"] * (MAX_EXTRA + 1))
    with pytest.raises(AbbreviationError, match="longer than"):
        normalize_extra(["A" * (MAX_ENTRY_LENGTH + 1)])
