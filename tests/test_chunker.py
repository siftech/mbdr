"""The chunking algorithm against a stub embedder: every guarantee, every case
in the spec's "Tests to include", and a randomized sweep.

Every call goes through ``chunk``, which checks all the spec's guarantees on
the result before a test looks at anything specific.
"""

from __future__ import annotations

import random

import pytest
from mbdr.abbreviations import DEFAULT
from mbdr.chunker import (
    CharacterSizer,
    ChunkedText,
    ChunkOptions,
    TokenSizer,
    chunk_text,
)

from support import CountingEmbedder, StubTokenizer, check_guarantees


def chunk(
    text: str,
    max_size: int,
    *,
    unit: str = "characters",
    min_size: int | None = None,
    atomic_single_quotes: bool = False,
    abbreviations: frozenset[str] = DEFAULT.entries,
    fill_margin: float = 0.05,
    language: str | None = None,
    embedder: CountingEmbedder | None = None,
) -> ChunkedText:
    options = ChunkOptions(
        max_size=max_size,
        min_size=max_size // 4 if min_size is None else min_size,
        atomic_single_quotes=atomic_single_quotes,
        abbreviations=abbreviations,
        fill_margin=fill_margin,
    )
    if unit == "characters":
        sizer = CharacterSizer(text)
    else:
        sizer = TokenSizer(text, StubTokenizer())
    result = chunk_text(text, options, sizer, embedder or CountingEmbedder(), language)
    check_guarantees(text, result, options, sizer)
    return result


def chunk_texts(text: str, result: ChunkedText) -> list[str]:
    return [text[piece.start : piece.end] for piece in result.chunks]


def repeat(sentence: str, count: int) -> str:
    return " ".join(sentence.format(index) for index in range(count))


# --------------------------------------------------------------------------
# Breaking where topics shift
# --------------------------------------------------------------------------


def test_english_article_breaks_at_the_topic_shift():
    cats = repeat("The cat number {} grooms its soft fur near the cat bed.", 5)
    banks = repeat("The bank raised interest rates on loan {} at the bank.", 5)
    text = f"{cats}\n\n{banks}"
    result = chunk(text, max_size=int(len(text) * 0.6))
    assert chunk_texts(text, result) == [cats, banks]


def test_chinese_article_breaks_at_sentence_ends_and_slices_correctly():
    weather = "今天天气很好。明天天气也很好。后天天气会下雨。"
    economy = "经济增长放缓了。经济政策需要调整。经济学家表示担忧。"
    text = weather + economy
    result = chunk(text, max_size=len(text) - 5)
    assert result.script == "Hani"
    assert chunk_texts(text, result) == [weather, economy]
    for piece in result.chunks:
        assert text[piece.start : piece.end].endswith("。")


def test_mixed_scripts_in_one_text():
    english = repeat("The minister spoke about trade policy {} today.", 3)
    quoted = "He said: “我们会继续努力。我们不会放弃。” Then he left."
    russian = "Президент Владимир Путин встретился с Emmanuel Macron в Париже."
    text = f"{english} {quoted} {russian}"
    result = chunk(text, max_size=120)
    assert len(result.chunks) > 1
    # The Chinese quotation fits, so it's kept whole across its 。
    quotation = "“我们会继续努力。我们不会放弃。”"
    assert any(quotation in piece for piece in chunk_texts(text, result))


def test_without_fill_margin_ties_break_at_the_earliest_boundary():
    text = repeat("Same words here again.", 20)  # every similarity equal
    result = chunk(text, max_size=100, min_size=25, fill_margin=0)
    # 22 characters per sentence: one sentence is a sliver under 25, so the
    # earliest boundary that isn't one comes after two.
    assert (
        chunk_texts(text, result)[0] == "Same words here again. Same words here again."
    )


def test_with_fill_margin_ties_break_at_the_latest_boundary():
    text = repeat("Same words here again.", 20)  # every similarity equal
    result = chunk(text, max_size=100, min_size=25)
    # Four sentences (91 characters) is the most that fits in 100.
    assert chunk_texts(text, result)[0] == repeat("Same words here again.", 4)


# --------------------------------------------------------------------------
# Slivers
# --------------------------------------------------------------------------


def test_least_similar_boundary_after_the_first_sentence_leaves_no_sliver():
    first = "Zebra yak quokka."  # shares nothing with what follows
    rest = repeat("Alpha beta gamma delta {} epsilon.", 8)
    text = f"{first} {rest}"
    # Counterfactual: without min_size, the cut goes straight after `first`.
    assert chunk_texts(text, chunk(text, max_size=150, min_size=0))[0] == first
    # With it, the first chunk isn't a sliver.
    result = chunk(text, max_size=150, min_size=40)
    assert result.chunks[0].size >= 40


# --------------------------------------------------------------------------
# Quotations
# --------------------------------------------------------------------------


def test_short_quotation_over_the_best_boundary_is_moved_not_cut():
    before = repeat("Alpha beta gamma delta {} epsilon.", 3)
    # The quotation's two sentences share nothing with each other but each
    # shares with its neighbors: the weakest link in the text is inside it.
    inside_first = "Alpha beta gamma delta zeta."
    inside_second = "Omega psi chi phi tau."
    after = repeat("Omega psi chi phi {} rho.", 3)

    unquoted = f"{before} {inside_first} {inside_second} {after}"
    cut = chunk(unquoted, max_size=170).chunks[1].start
    assert cut == unquoted.index(inside_second)  # counterfactual: cut inside

    quoted = f"{before} “{inside_first} {inside_second}” {after}"
    result = chunk(quoted, max_size=170)
    quotation = f"“{inside_first} {inside_second}”"
    assert any(quotation in piece for piece in chunk_texts(quoted, result))
    assert not any(piece.broken_quote for piece in result.chunks)


def test_quotation_longer_than_max_size_is_cut_at_its_sentences_and_marked():
    speech = repeat("We will build sentence {} of this long speech.", 8)
    text = f"Intro sentence here. “{speech}” Outro sentence here."
    result = chunk(text, max_size=120)
    marked = [piece for piece in result.chunks if piece.broken_quote]
    assert marked, "a quotation over max_size must be cut, and the cut marked"
    for piece in marked:
        # Cut at one of the quotation's own sentence boundaries.
        assert text[piece.start : piece.start + 2] == "We"


def test_unbalanced_quotation_mark_is_ignored():
    text = "He opened “ and never closed. " + repeat(
        "Then sentence {} followed it.", 10
    )
    result = chunk(text, max_size=100)
    assert len(result.chunks) > 1
    assert not any(piece.broken_quote for piece in result.chunks)


@pytest.mark.parametrize("atomic_single_quotes", [False, True])
def test_apostrophes_are_not_mistaken_for_quotations(atomic_single_quotes):
    text = repeat("I don’t think it isn’t the dogs’ bowl number {}.", 8)
    result = chunk(text, max_size=120, atomic_single_quotes=atomic_single_quotes)
    assert not any(piece.broken_quote for piece in result.chunks)
    # With nothing actually quoted, the option changes nothing.
    assert result.chunks == chunk(text, max_size=120).chunks


def test_title_marks_are_kept_whole():
    before = "今天天气很好。明天天气也很好。"
    title = "《经济学原理。第二部分》"  # a 。 inside the title marks
    after = "经济增长放缓了。经济政策需要调整。"
    text = before + "他读了" + title + "。" + after
    result = chunk(text, max_size=30)
    assert any(title in piece for piece in chunk_texts(text, result))


# --------------------------------------------------------------------------
# Unsegmented scripts and over-long sentences
# --------------------------------------------------------------------------


def test_thai_is_chunked_by_the_last_resort_split_and_marked():
    text = " ".join(
        [
            "ประเทศไทยมีประชากรมากกว่าหกสิบล้านคน",
            "กรุงเทพมหานครเป็นเมืองหลวงของประเทศ",
            "อาหารไทยมีชื่อเสียงไปทั่วโลก",
            "ภาษาไทยมีตัวอักษรเป็นของตัวเอง",
        ]
        * 3
    )
    result = chunk(text, max_size=80)
    assert result.script == "Thai"
    assert result.unsegmented
    assert len(result.chunks) > 1


def test_over_long_english_sentence_splits_at_clauses():
    text = (
        "The committee, after months of deliberation, a series of public "
        "hearings, two rounds of written comments, and an extended review by "
        "outside counsel, finally voted to approve the proposal, which had "
        "been pending since the previous spring."
    )
    result = chunk(text, max_size=80)
    assert len(result.sentences) == 1
    assert len(result.chunks) > 1
    for piece in result.chunks[:-1]:
        assert text[piece.end - 1] == ","  # cut after a clause mark


def test_over_long_chinese_sentence_without_punctuation_splits_characters():
    text = "这是一个非常长的句子没有任何标点符号但是它必须被切分成更小的部分" * 3
    result = chunk(text, max_size=20)
    assert len(result.chunks) >= 5
    assert "".join(chunk_texts(text, result)) == text


def test_single_word_longer_than_max_size_splits_characters():
    url = "https://example.com/" + "a" * 200
    text = f"See {url} for details."
    result = chunk(text, max_size=50)
    assert all(piece.size <= 50 for piece in result.chunks)


# --------------------------------------------------------------------------
# Offsets, edge cases, and determinism
# --------------------------------------------------------------------------


def test_offsets_count_code_points_past_emoji_and_rare_han():
    # 😀 and 𠜎 are one code point each but two UTF-16 units: a JavaScript-
    # style offset would land two places late.
    first = "😀😀 Smiles and 𠜎𠜱 rare characters lead off this sentence."
    second = "Then another sentence entirely, about something else."
    text = f"{first} {second}"
    result = chunk(text, max_size=len(text) - 10)
    assert result.chunks[1].start == text.index("Then")
    assert chunk_texts(text, result) == [first, second]


@pytest.mark.parametrize("text", ["", " ", "\n\t \n"])
def test_empty_and_whitespace_texts_have_no_chunks(text):
    result = chunk(text, max_size=10)
    assert result.chunks == []
    assert result.sentences == []


def test_very_short_text_is_one_chunk():
    result = chunk("  Hi.  ", max_size=10)
    assert [(piece.start, piece.end) for piece in result.chunks] == [(2, 5)]


def test_text_that_fits_needs_no_embeddings():
    embedder = CountingEmbedder()
    text = repeat("A short post about topic {}.", 3)
    chunk(text, max_size=500, embedder=embedder)
    assert embedder.calls == []


def test_each_text_is_embedded_in_one_batch_of_its_own():
    embedder = CountingEmbedder()
    text = repeat("Sentence number {} talks about something.", 20)
    chunk(text, max_size=150, embedder=embedder)
    assert len(embedder.calls) == 1  # one batch, all of this text's units


def test_an_added_abbreviation_changes_where_chunks_can_break():
    text = repeat("Ask Cmdr. Ruiz about item {} today.", 6)
    without = chunk(text, max_size=80)
    with_cmdr = chunk(text, max_size=80, abbreviations=DEFAULT.entries | {"Cmdr"})
    # Without it, "Cmdr." ends a sentence and a chunk can start at "Ruiz".
    assert len(without.sentences) == 12
    assert len(with_cmdr.sentences) == 6
    assert not any(
        text[piece.start : piece.start + 4] == "Ruiz" for piece in with_cmdr.chunks
    )


def test_same_input_gives_same_chunks():
    text = repeat("Paragraph {} discusses a topic at some length here.", 30)
    assert chunk(text, max_size=200).chunks == chunk(text, max_size=200).chunks


def test_token_sizes_use_the_tokenizer():
    text = repeat("one two three four five six seven eight.", 10)
    result = chunk(text, max_size=25, unit="tokens")
    assert all(piece.size <= 25 for piece in result.chunks)
    # The stub tokenizer counts each run of non-space as one token.
    for piece in result.chunks:
        assert piece.size == len(text[piece.start : piece.end].split())


# --------------------------------------------------------------------------
# A randomized sweep of every guarantee
# --------------------------------------------------------------------------

_FRAGMENTS = [
    "The cat sat on the mat.",
    "Interest rates rose again this quarter.",
    "Dr. Smith disagreed, citing the U.S. data.",
    "“Nothing is certain,” she said. “Not yet.”",
    "He opened “ and never closed it.",
    "I don’t think it isn’t so.",
    "今天天气很好。",
    "他说：“我们会继续努力。”",
    "《经济学原理》是一本书。",
    "Путин встретился с Macron в Париже.",
    "😀 Emoji 👨‍👩‍👧 and 𠜎 rare characters.",
    "A run-on clause, then another, then another, and still another one",
    "\n\n",
    "  ",
    "ประเทศไทยมีประชากรมากกว่าหกสิบล้านคน",
    "https://example.com/a/very/long/path/without/any/spaces/at/all/really",
    # Ellipses, runs of marks, and punctuation-only stretches.
    "Wait... What?! Fine.",
    "And then . . . nothing at all.",
    "Stop!!! Now!!?! Really...?",
    "Really ! ! ! Next.",
    "Huh‽ Okay⁉ yes.",
    "Great news! 🎉",
    "***",
    "— — —",
    # Abbreviations, ordinals, and full-width numbers.
    "I said no. See No. 5 instead.",
    "Am 3. Oktober trafen sie sich.",
    "Sgt. Pepper met Lt. Col. Ruiz.",
    "数值是３．１４。",
    "1. FC Köln gewann. Wilhelm II. Kaiser.",
    "I read Yahoo! Finance. Mamma Mia! Here We Go Again. Wow! Then.",
    "He said “Stop here. Wait now. Go on.” and then",
    "“A short one. Two.” “Another. Three.”",
    "Seit 2019. Danach am 3. Oktober.",
]


@pytest.mark.parametrize("seed", range(300))
def test_random_texts_keep_every_guarantee(seed):
    rng = random.Random(seed)
    text = " ".join(rng.choice(_FRAGMENTS) for _ in range(rng.randint(0, 40)))
    options = {
        "unit": rng.choice(["characters", "tokens"]),
        "atomic_single_quotes": rng.random() < 0.3,
        "fill_margin": rng.choice([0, 0.05, 0.2]),
        "language": rng.choice([None, "de", "en", "de-AT"]),
    }
    max_size = rng.choice([10, 25, 60, 150])
    first = chunk(text, max_size, **options)
    again = chunk(text, max_size, **options)
    assert first.chunks == again.chunks
