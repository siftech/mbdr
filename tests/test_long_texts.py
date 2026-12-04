"""Long sentences, long "words", and fill_margin (docs/chunk-spec.md).

Every result goes through check_guarantees, so each test also re-checks
coverage, size, quotations, and sentence boundaries at length.
"""

from __future__ import annotations

import math
import random

import numpy as np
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
    min_size: int = 0,
    fill_margin: float = 0.05,
    embedder=None,
) -> ChunkedText:
    options = ChunkOptions(
        max_size=max_size,
        min_size=min_size,
        abbreviations=DEFAULT.entries,
        fill_margin=fill_margin,
    )
    if unit == "characters":
        sizer = CharacterSizer(text)
    else:
        sizer = TokenSizer(text, StubTokenizer())
    result = chunk_text(text, options, sizer, embedder or CountingEmbedder())
    check_guarantees(text, result, options, sizer)
    return result


def run_on(text: str, length: int, seed: int = 0) -> str:
    """Words, with a comma now and then, and never a sentence end."""
    rng = random.Random(seed)
    words = "market rose investors weighed data inflation growth regions".split()
    pieces = []
    while sum(len(piece) + 1 for piece in pieces) < length:
        word = rng.choice(words)
        pieces.append(word + ("," if rng.random() < 0.08 else ""))
    return text + " ".join(pieces)


# --------------------------------------------------------------------------
# One very long sentence
# --------------------------------------------------------------------------


def test_a_fifty_thousand_character_sentence_comes_back_within_the_limit():
    text = run_on("The", 50_000) + " end."
    for unit, max_size in (("characters", 400), ("tokens", 80)):
        result = chunk(text, max_size, unit=unit)
        assert len(result.sentences) == 1
        assert all(piece.size <= max_size for piece in result.chunks)
        assert len(result.chunks) > 50_000 // (max_size * 8)


def test_a_long_chinese_sentence_splits_at_clause_marks_first():
    clauses = [
        "经济增长继续放缓",
        "政策制定者表示担忧",
        "市场反应十分平静",
        "分析人士预计调整",
    ]
    text = "，".join(clauses * 6) + "。"
    result = chunk(text, max_size=30)
    assert len(result.sentences) == 1
    for piece in result.chunks[:-1]:
        assert text[piece.end - 1] == "，"  # every cut right after a clause mark


# --------------------------------------------------------------------------
# One very long "word"
# --------------------------------------------------------------------------

FAMILY = "👨\u200d👩\u200d👧"  # five code points, one user-perceived character
FLAG = "🇯🇵"  # two regional indicators, one flag


def test_a_twenty_thousand_character_url_never_splits_a_character():
    unit = f"ab{FAMILY}cd{FLAG}ef"
    url = "https://example.com/" + unit * (20_000 // len(unit))
    text = f"See {url} for details."
    assert len(url) >= 19_990

    # The positions a split must never fall on, found independently of the
    # segmenter under test: inside each joined family, between flag halves.
    forbidden = set()
    for start in range(len(text)):
        if text.startswith(FAMILY, start):
            forbidden.update(range(start + 1, start + len(FAMILY)))
        if text.startswith(FLAG, start):
            forbidden.add(start + 1)

    result = chunk(text, max_size=100)
    cuts = {piece.start for piece in result.chunks} | {
        piece.end for piece in result.chunks
    }
    assert not cuts & forbidden
    assert all(piece.size <= 100 for piece in result.chunks)
    # And the test bit: some cuts did land right beside an emoji or a flag.
    beside = {position - 1 for position in forbidden} | {
        position + 1 for position in forbidden
    }
    assert cuts & beside


# --------------------------------------------------------------------------
# A short quotation inside a long sentence
# --------------------------------------------------------------------------


def test_a_short_quotation_inside_a_long_sentence_is_never_cut():
    quotation = "“we will hold rates, for now, and watch”"
    text = run_on("Officials said ", 1_500, seed=1)
    text += f" {quotation} " + run_on("while", 1_500, seed=2)[len("while") :] + "."
    result = chunk(text, max_size=100)
    assert len(result.sentences) == 1
    holding = [
        piece for piece in result.chunks if quotation in text[piece.start : piece.end]
    ]
    assert len(holding) == 1
    assert not any(piece.broken_quote for piece in result.chunks)
    assert all(piece.size <= 100 for piece in result.chunks)


# --------------------------------------------------------------------------
# fill_margin
# --------------------------------------------------------------------------


class ScriptedEmbedder:
    """Unit vectors whose consecutive cosines are exactly ``similarities``:
    each one turned from the last by the angle with that cosine."""

    def __init__(self, similarities: list[float]) -> None:
        self.similarities = similarities

    def __call__(self, unit_texts: list[str]) -> np.ndarray:
        assert len(unit_texts) == len(self.similarities) + 1
        angles = [0.0]
        for similarity in self.similarities:
            angles.append(angles[-1] + math.acos(similarity))
        vectors = np.zeros((len(angles), 8))
        vectors[:, 0] = np.cos(angles)
        vectors[:, 1] = np.sin(angles)
        return vectors


# Six sentences of equal length; four fit in max_size, five don't. So the
# candidate cuts are after sentences 1-4, with the similarities given below.
SENTENCES = [f"Sentence number {index} is here." for index in range(1, 7)]
TEXT = " ".join(SENTENCES)
FOUR_FIT = len(" ".join(SENTENCES[:4])) + 1


def first_chunk(similarities: list[float], fill_margin: float) -> str:
    embedder = ScriptedEmbedder(similarities)
    result = chunk(TEXT, FOUR_FIT, fill_margin=fill_margin, embedder=embedder)
    return TEXT[result.chunks[0].start : result.chunks[0].end]


def test_a_near_tie_goes_to_the_later_fuller_cut():
    # Lowest 0.70 after sentence 2; 0.72 after sentence 4 is within 0.05.
    similarities = [0.90, 0.70, 0.90, 0.72, 0.90]
    assert first_chunk(similarities, fill_margin=0.05) == " ".join(SENTENCES[:4])


def test_without_fill_margin_the_lowest_similarity_wins():
    similarities = [0.90, 0.70, 0.90, 0.72, 0.90]
    assert first_chunk(similarities, fill_margin=0) == " ".join(SENTENCES[:2])


def test_a_clear_difference_still_decides():
    # 0.72 is not within 0.05 of 0.60: semantics wins over fullness.
    similarities = [0.90, 0.60, 0.90, 0.72, 0.90]
    assert first_chunk(similarities, fill_margin=0.05) == " ".join(SENTENCES[:2])


def test_fill_margin_raises_the_average_fill():
    # Gently varying similarities, the case the preference exists for.
    rng = random.Random(3)
    sentences = [f"Line {index:03d} of a long, even report." for index in range(120)]
    text = " ".join(sentences)
    similarities = [round(0.8 + rng.uniform(-0.03, 0.03), 3) for _ in sentences[1:]]

    def fill(margin: float) -> float:
        result = chunk(
            text, 400, fill_margin=margin, embedder=ScriptedEmbedder(similarities)
        )
        return sum(piece.size for piece in result.chunks) / (400 * len(result.chunks))

    assert fill(0.05) > fill(0)
    assert fill(0.05) > 0.85


# --------------------------------------------------------------------------
# A short quotation straddling sentences (chunker 1.4.0)
# --------------------------------------------------------------------------


def test_a_quotation_straddling_two_sentences_is_kept_whole():
    # The quotation's first sentence ends inside it, so it straddles two
    # sentences. Each sentence fits max_size, the two together don't, and the
    # quotation alone does: it's kept whole, the sentences split at its edge.
    before = run_on("Officials met at length and ", 140, seed=4)
    after = run_on(" and then", 140, seed=5)[len(" and then") :]
    quotation = "“Rates will hold. We will watch closely.”"
    text = f"{before}, saying {quotation}, and{after}."
    result = chunk(text, max_size=200)

    first, second = result.sentences
    assert first.end - first.start <= 200 and second.end - second.start <= 200
    assert second.end - first.start > 200  # so they can't share a chunk
    assert not any(piece.broken_quote for piece in result.chunks)
    assert result.chunks[1].start == text.index(quotation)  # cut at its edge
    assert text[result.chunks[1].start :].startswith(quotation)


def test_two_fitting_quotations_sharing_a_sentence_stay_whole():
    # The first quotation closes, and the second opens, within one sentence.
    # Each quotation's own pair of sentences fits max_size, so each could be
    # sealed alone -- but sealing both fuses all three sentences into one unit
    # too big to keep. Both quotations still stay whole, cut apart instead.
    first = "“We hold. We watch.”"
    second = "“They cut. They wait.”"
    pre = run_on("Bankers met ", 40, seed=6)
    mid = run_on("argued ", 26, seed=7)
    post = run_on("talked ", 40, seed=8)
    text = f"{pre} and said {first} and {mid} saying {second} and {post}."
    result = chunk(text, max_size=150)

    one, two, three = result.sentences
    assert two.end - one.start <= 150 and three.end - two.start <= 150
    assert three.end - one.start > 150
    for quotation in (first, second):
        assert any(
            quotation in text[piece.start : piece.end] for piece in result.chunks
        ), f"{quotation} was cut"
    assert not any(piece.broken_quote for piece in result.chunks)
