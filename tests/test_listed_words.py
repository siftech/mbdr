"""Listed words whose final "!" or "?" doesn't end a sentence ("Yahoo!",
"Mamma Mia!"), alongside the abbreviations that end in a full stop."""

from __future__ import annotations

import pytest
from mbdr.abbreviations import DEFAULT
from mbdr.segment import split_sentences

QUESTION = DEFAULT.entries | {"Who Is It?"}  # no "?" names ship by default


def sentences_of(text: str, entries=DEFAULT.entries) -> list[str]:
    return [text[span.start : span.end] for span in split_sentences(text, entries)]


@pytest.mark.parametrize(
    "sentence",
    [
        "I read Yahoo! Finance every day.",
        "She won on Jeopardy! Host Ken Jennings smiled.",
        "He works at E! News now.",
        "Mamma Mia! Here We Go Again opened.",
        "Mamma\nMia! Here We Go Again opened.",  # across any whitespace
    ],
)
def test_listed_names_stay_within_their_sentence(sentence):
    assert sentences_of(f"{sentence} Then more.") == [sentence, "Then more."]


def test_a_question_mark_entry_works_the_same_way():
    text = "They own Who Is It? Records now. Fine."
    assert sentences_of(text, QUESTION) == ["They own Who Is It? Records now.", "Fine."]
    assert len(sentences_of(text)) == 3  # not listed by default


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # The entry is for "!", so "?" after the same word still ends.
        ("Is it Yahoo? Maybe so.", ["Is it Yahoo?", "Maybe so."]),
        # Every word of a multi-word entry must match.
        ("Mia! Come here now.", ["Mia!", "Come here now."]),
        # Case-sensitive, like every entry.
        ("I use yahoo! Finance helps.", ["I use yahoo!", "Finance helps."]),
        # An unlisted word ends a sentence as before.
        ("Wow! Then we left.", ["Wow!", "Then we left."]),
    ],
)
def test_what_still_ends_a_sentence(text, expected):
    assert sentences_of(text) == expected


def test_the_accepted_cost_of_an_entry():
    # Where a listed name really does end a sentence, two sentences merge:
    # the tradeoff every entry makes, as with "...Apple Inc. The company".
    text = "We saw Mamma Mia! The cast was great."
    assert sentences_of(text) == [text]


def test_full_stop_entries_behave_as_before():
    text = "Dr. Smith met Lt. Col. Ruiz. Then they left."
    entries = DEFAULT.entries | {"Lt. Col"}
    assert sentences_of(text, entries) == [
        "Dr. Smith met Lt. Col. Ruiz.",
        "Then they left.",
    ]
