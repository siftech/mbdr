"""Segmentation: scripts, sentences, quotations, and the last-resort splits."""

from __future__ import annotations

import pytest
from mbdr.abbreviations import DEFAULT
from mbdr.segment import (
    Span,
    detect_script,
    find_quotations,
    split_at_clauses,
    split_characters,
    split_sentences,
)


def sentences_of(text: str, abbreviations=DEFAULT.entries) -> list[str]:
    return [
        text[span.start : span.end] for span in split_sentences(text, abbreviations)
    ]


def quotations_of(text: str, include_single: bool = False) -> list[str]:
    return [
        text[span.start : span.end] for span in find_quotations(text, include_single)
    ]


# --------------------------------------------------------------------------
# Scripts
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "script"),
    [
        ("The quick brown fox.", "Latn"),
        ("Привет, мир.", "Cyrl"),
        ("今天天气很好。", "Hani"),
        ("日本語のテキストです。", "Jpan"),  # Han with kana is Japanese
        ("カタカナ", "Jpan"),
        ("안녕하세요.", "Hang"),
        ("สวัสดีครับ", "Thai"),
        ("مرحبا بالعالم", "Arab"),
        ("नमस्ते दुनिया", "Deva"),
        ("𠜎𠜱𠝹𠱓", "Hani"),  # supplementary-plane Han
        ("Putin met Macron: Путин встретился с Макроном.", "Cyrl"),
        ("123 !!! ...", None),
        ("", None),
    ],
)
def test_detect_script(text, script):
    assert detect_script(text) == script


# --------------------------------------------------------------------------
# Sentences
# --------------------------------------------------------------------------


def test_english_abbreviations_initials_and_decimals_do_not_split():
    text = (
        "Dr. Smith met J. Doe in the U.S. capital. "
        "He arrived at 3.14 p.m. sharp. Then he left."
    )
    assert sentences_of(text) == [
        "Dr. Smith met J. Doe in the U.S. capital.",
        "He arrived at 3.14 p.m. sharp.",
        "Then he left.",
    ]


def test_lowercase_continuation_is_not_a_sentence_end():
    text = "Pick one, e.g. the red one. Then stop."
    assert sentences_of(text) == ["Pick one, e.g. the red one.", "Then stop."]


# --------------------------------------------------------------------------
# Ellipses and runs of punctuation
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A run of marks ends a sentence once, whatever the mix.
        ("Stop!!! Now.", ["Stop!!!", "Now."]),
        ("What!!?! Really.", ["What!!?!", "Really."]),
        ("Really...? Yes.", ["Really...?", "Yes."]),
        ("Wait?... Yes.", ["Wait?...", "Yes."]),
        ("Wait... What?! Fine.", ["Wait...", "What?!", "Fine."]),
        ("Wait… What? Fine.", ["Wait…", "What?", "Fine."]),  # one-character …
        # A lowercase word after them means the sentence goes on.
        ("I thought... maybe not. Fine.", ["I thought... maybe not.", "Fine."]),
        ("Wow!? no way. Fine.", ["Wow!? no way.", "Fine."]),
        # A stammer: "I" before the dots is an initial, not a sentence end.
        ("I... I don't know. Fine.", ["I... I don't know.", "Fine."]),
        # Emphatic marks need a space after them, like ! and ?.
        ("Huh‽ Okay. Fine.", ["Huh‽", "Okay.", "Fine."]),
        ("Really⁉ yes. Fine.", ["Really⁉ yes.", "Fine."]),
        ("Really‼ Then.", ["Really‼", "Then."]),
    ],
)
def test_runs_of_marks_end_one_sentence(text, expected):
    assert sentences_of(text) == expected


def test_spaced_ellipsis_is_one_mark():
    text = "And then . . . nothing. Later . . . More. End . . . ."
    assert sentences_of(text) == [
        "And then . . . nothing.",
        "Later . . .",
        "More.",
        "End . . . .",
    ]


def test_dot_starting_a_word_is_not_part_of_an_ellipsis():
    assert sentences_of("We ship code. .NET is fine.") == [
        "We ship code.",
        ".NET is fine.",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Really ! ! ! Next.", ["Really ! ! !", "Next."]),
        ("Great news! 🎉", ["Great news! 🎉"]),
        ("Great news! 🎉 Then more.", ["Great news!", "🎉 Then more."]),
        ("First.\n\n***\n\nSecond.", ["First.\n\n***", "Second."]),
        ("— Second.", ["— Second."]),  # leading symbols join what follows
        ("!!! ???", ["!!! ???"]),  # nothing but symbols: one span, not none
    ],
)
def test_no_sentence_is_only_punctuation(text, expected):
    assert sentences_of(text) == expected


def test_full_width_decimal_point_is_not_a_sentence_end():
    assert sentences_of("数值是３．１４。下一句。") == ["数值是３．１４。", "下一句。"]


# --------------------------------------------------------------------------
# Abbreviations and ordinals
# --------------------------------------------------------------------------


def test_abbreviations_match_case_sensitively():
    # "No" holds "No. 5" together but lets "no." end a sentence.
    assert sentences_of("See No. 5 here. I said no. Then he left.") == [
        "See No. 5 here.",
        "I said no.",
        "Then he left.",
    ]


def test_abbreviations_come_only_from_the_caller():
    text = "Sgt. Pepper played. Done."
    assert sentences_of(text) == ["Sgt. Pepper played.", "Done."]
    assert sentences_of(text, abbreviations=frozenset()) == [
        "Sgt.",
        "Pepper played.",
        "Done.",
    ]


def test_an_added_abbreviation_holds_its_sentence_together():
    text = "Ask Lt. Cmdr. Ruiz about it. Done."
    assert sentences_of(text) == ["Ask Lt. Cmdr.", "Ruiz about it.", "Done."]
    with_cmdr = DEFAULT.entries | {"Cmdr"}
    assert sentences_of(text, with_cmdr) == ["Ask Lt. Cmdr. Ruiz about it.", "Done."]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Am 3. Oktober trafen sie sich. Danach gingen sie.",
            ["Am 3. Oktober trafen sie sich.", "Danach gingen sie."],
        ),
        ("Bis 31. Dez. bleibt es so. Gut.", ["Bis 31. Dez. bleibt es so.", "Gut."]),
        # Not a month after it: an ordinary sentence end.
        ("Er wurde 3. Dann ging er.", ["Er wurde 3.", "Dann ging er."]),
        # Not a day number: a year, or past 31.
        ("Es war 2024. Oktober kam.", ["Es war 2024.", "Oktober kam."]),
        ("Es war 32. Oktober kam.", ["Es war 32.", "Oktober kam."]),
        # Lowercase months, as in Danish, need no rule at all.
        ("Den 3. oktober kom han.", ["Den 3. oktober kom han."]),
    ],
)
def test_german_day_before_a_month_is_not_a_sentence_end(text, expected):
    assert sentences_of(text) == expected


def test_closing_quotation_stays_with_its_sentence():
    assert sentences_of('He said "Stop." Then he left.') == [
        'He said "Stop."',
        "Then he left.",
    ]
    assert sentences_of('"Really?" she asked. Yes.') == [
        '"Really?" she asked.',
        "Yes.",
    ]


def test_chinese_full_width_marks_need_no_spaces():
    text = "今天天气很好。我们去公园吧！你去吗？他说：“你好。”然后走了。"
    assert sentences_of(text) == [
        "今天天气很好。",
        "我们去公园吧！",
        "你去吗？",
        "他说：“你好。”",
        "然后走了。",
    ]


def test_japanese_and_other_dedicated_terminators():
    assert sentences_of("これはペンです。あれは本です。") == [
        "これはペンです。",
        "あれは本です。",
    ]
    assert sentences_of("यह एक वाक्य है। यह दूसरा है।") == [
        "यह एक वाक्य है।",
        "यह दूसरा है।",
    ]


def test_blank_line_ends_an_unpunctuated_headline():
    text = "Markets Rally on Rate Cut\n\nStocks rose on Tuesday. Bonds fell."
    assert sentences_of(text) == [
        "Markets Rally on Rate Cut",
        "Stocks rose on Tuesday.",
        "Bonds fell.",
    ]


def test_sentences_are_trimmed_and_cover_the_text():
    text = "  First one.   Second one!\n\n\tThird?  "
    spans = split_sentences(text)
    assert [text[span.start : span.end] for span in spans] == [
        "First one.",
        "Second one!",
        "Third?",
    ]
    covered = set()
    for span in spans:
        covered.update(range(span.start, span.end))
    assert all(text[index].isspace() for index in set(range(len(text))) - covered)


def test_whitespace_only_has_no_sentences():
    assert split_sentences("") == []
    assert split_sentences(" \n\t ") == []


# --------------------------------------------------------------------------
# Quotations
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "quotation"),
    [
        ('He said "stop here" and left.', '"stop here"'),
        ("He said “stop here” and left.", "“stop here”"),
        ("Il a dit «arrête ici» et il est parti.", "«arrête ici»"),
        ("Er sagte „halt hier“ und ging.", "„halt hier“"),  # German
        ("Pan powiedział „stój tutaj” i wyszedł.", "„stój tutaj”"),  # Polish
        ("他说「停在这里」然后走了。", "「停在这里」"),
        ("他说『停在这里』然后走了。", "『停在这里』"),
        ("他读了《停在这里》然后走了。", "《停在这里》"),  # title mark: atomic too
        ("He said ＂stop here＂ and left.", "＂stop here＂"),  # full-width
    ],
)
def test_each_quotation_style_is_found(text, quotation):
    assert quotations_of(text) == [quotation]


def test_nested_quotations_are_both_found():
    text = "She wrote: “He said «not now» twice.” Then nothing."
    assert quotations_of(text) == ["“He said «not now» twice.”", "«not now»"]


def test_unbalanced_mark_is_ignored():
    assert quotations_of("He opened “ a quotation and never closed it.") == []


def test_unbalanced_mark_cannot_swallow_past_a_blank_line():
    text = "An open “ mark.\n\nA new paragraph says ” nothing."
    assert quotations_of(text) == []


def test_apostrophes_are_never_quotations():
    text = "I don’t think it isn’t Bob's dog. It's the dogs’ bowl."
    assert quotations_of(text) == []
    assert quotations_of(text, include_single=True) == []


def test_single_quotes_count_only_on_request():
    text = "He called it ‘fine’ and 'done' today."
    assert quotations_of(text) == []
    assert quotations_of(text, include_single=True) == ["‘fine’", "'done'"]


# --------------------------------------------------------------------------
# Last-resort splits
# --------------------------------------------------------------------------


def test_clause_split_keeps_marks_and_spares_digit_groups():
    text = "First, at 10:30, we paid 1,000 dollars; then we left."
    pieces = split_at_clauses(text, Span(0, len(text)))
    assert [text[piece.start : piece.end] for piece in pieces] == [
        "First,",
        "at 10:30,",
        "we paid 1,000 dollars;",
        "then we left.",
    ]


def test_clause_split_handles_chinese_marks():
    text = "第一，第二、第三：结束"
    pieces = split_at_clauses(text, Span(0, len(text)))
    assert [text[piece.start : piece.end] for piece in pieces] == [
        "第一，",
        "第二、",
        "第三：",
        "结束",
    ]


@pytest.mark.parametrize(
    "cluster",
    [
        "e\u0301",  # e + combining acute
        "👨‍👩‍👧",  # family: joined by zero-width joiners
        "👍🏽",  # skin-tone modifier
        "🇯🇵",  # flag: a pair of regional indicators
        "❤️",  # with a variation selector
        "กี่",  # Thai consonant with vowel and tone marks
    ],
)
def test_character_split_never_strands_half_a_character(cluster):
    text = f"a{cluster}b"
    clusters = split_characters(text, Span(0, len(text)))
    assert [text[span.start : span.end] for span in clusters] == ["a", cluster, "b"]


def test_two_flags_split_into_two_clusters():
    text = "🇯🇵🇫🇷"
    clusters = split_characters(text, Span(0, len(text)))
    assert [text[span.start : span.end] for span in clusters] == ["🇯🇵", "🇫🇷"]
