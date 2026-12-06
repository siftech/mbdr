"""Language rules: period ordinals for a stated language, and the month
safety net that needs none (docs/chunk-spec.md, step 1)."""

from __future__ import annotations

import pytest
from mbdr.abbreviations import DEFAULT
from mbdr.chunker import CharacterSizer, ChunkOptions, chunk_text
from mbdr.segment import split_sentences, writes_period_ordinals

from support import CountingEmbedder, check_guarantees


def sentences_of(text: str, period_ordinals: bool) -> list[str]:
    spans = split_sentences(text, DEFAULT.entries, period_ordinals)
    return [text[span.start : span.end] for span in spans]


# --------------------------------------------------------------------------
# Which codes count
# --------------------------------------------------------------------------


ORDINAL_CODES = [
    "de",
    "DE",
    "de-AT",
    "de_CH",
    "deu",
    "ger",
    " de ",
    "da",
    "nb",
    "nob",
    "nn",
    "fi",
    "is",
    "fo",
    "et",
    "lv",
    "cs",
    "cze",
    "sk",
    "slo",
    "sl",
    "hr",
    "sr",
    "bs",
    "hu",
    "tr",
    "tur",
]


@pytest.mark.parametrize("code", ORDINAL_CODES)
def test_ordinal_languages_are_matched_leniently(code):
    assert writes_period_ordinals(code)


@pytest.mark.parametrize(
    "code",
    [None, "", "en", "sv", "swe", "pl", "pol", "zh-Hans", "xx-YY", "german"],
)
def test_other_codes_add_no_rules_and_raise_nothing(code):
    assert not writes_period_ordinals(code)  # Swedish writes "1:a"; Polish: later


# --------------------------------------------------------------------------
# With a stated language
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sentence",
    [
        "Der 1. FC Köln gewann.",
        "Im 2. Weltkrieg kämpfte er.",
        "Er kam am 3. Oktober an.",
        "Bis 31. Dez. blieb es so.",
        "Am 100. Tag kam er.",  # three digits: still an ordinal
        "Wilhelm II. Kaiser von Deutschland.",
        "Ludwig XIV. König von Frankreich.",
        "Frank V. Müller kam.",  # a single-letter numeral is an initial anyway
    ],
)
def test_period_ordinals_stay_within_their_sentence(sentence):
    assert sentences_of(f"{sentence} Danach ging es weiter.", True) == [
        sentence,
        "Danach ging es weiter.",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A year is four digits: sentences ending on one still split.
        (
            "Das war seit 2019. Danach wurde es besser.",
            ["Das war seit 2019.", "Danach wurde es besser."],
        ),
        ("Am 1000. Tag kam er.", ["Am 1000.", "Tag kam er."]),
        # Not a valid numeral, and not a standalone number.
        ("Es war IIII. Dann nicht.", ["Es war IIII.", "Dann nicht."]),
        ("Version 1.3. Dann mehr.", ["Version 1.3.", "Dann mehr."]),
        # A paragraph break ends a sentence, ordinal or not.
        ("Er erzielte 3.\n\nDann ging er.", ["Er erzielte 3.", "Dann ging er."]),
    ],
)
def test_what_still_ends_a_sentence_with_a_stated_language(text, expected):
    assert sentences_of(text, True) == expected


# --------------------------------------------------------------------------
# Without one: script rules, plus the month safety net
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Der 1. FC Köln gewann.", ["Der 1.", "FC Köln gewann."]),
        ("Im 2. Weltkrieg kämpfte er.", ["Im 2.", "Weltkrieg kämpfte er."]),
        ("Wilhelm II. Kaiser.", ["Wilhelm II.", "Kaiser."]),
        ("He scored 3. Then he left.", ["He scored 3.", "Then he left."]),
    ],
)
def test_without_a_language_script_rules_apply(text, expected):
    assert sentences_of(text, False) == expected


@pytest.mark.parametrize("text", ["Er kam am 3. Oktober an.", "Bis 31. Dez. blieb es."])
def test_the_month_safety_net_needs_no_language(text):
    assert sentences_of(text, False) == [text]


def test_english_with_a_stated_language_follows_script_rules():
    text = "He scored 3. Then he left."
    sizer = CharacterSizer(text)
    options = ChunkOptions(max_size=100, min_size=0, abbreviations=DEFAULT.entries)
    result = chunk_text(text, options, sizer, CountingEmbedder(), "en")
    assert len(result.sentences) == 2


# --------------------------------------------------------------------------
# Through the chunker
# --------------------------------------------------------------------------


def test_a_stated_language_changes_the_chunks_and_keeps_every_guarantee():
    sentences = [
        f"Der {index}. FC spielte gegen den {index + 1}. FC Köln heute."
        for index in range(1, 9)
    ]
    text = " ".join(sentences)
    options = ChunkOptions(max_size=90, min_size=0, abbreviations=DEFAULT.entries)
    results = {}
    for language in (None, "de"):
        sizer = CharacterSizer(text)
        result = chunk_text(text, options, sizer, CountingEmbedder(), language)
        check_guarantees(text, result, options, sizer)
        results[language] = result
    # German rules keep each "N. FC" together, so there are fewer sentences.
    assert len(results["de"].sentences) == 8
    assert len(results[None].sentences) > 8
    assert results["de"].chunks != results[None].chunks
