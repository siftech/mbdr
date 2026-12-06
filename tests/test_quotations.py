"""Quotations kept whole, cut at their edges with attached punctuation
(chunker 1.4.0)."""

from __future__ import annotations

import pytest
from mbdr.abbreviations import DEFAULT
from mbdr.chunker import CharacterSizer, ChunkOptions, chunk_text
from mbdr.segment import find_quotations, quotation_edges

from support import CountingEmbedder, check_guarantees


@pytest.mark.parametrize(
    ("text", "edges"),
    [
        ("He said “Stop.”, and left.", "“Stop.”,"),  # attached comma
        ("He said (“Stop.”) and left.", "(“Stop.”)"),  # brackets both sides
        ("Er sagte „Halt!“. Dann ging er.", "„Halt!“."),  # attached full stop
        ("他说「停。走。」然后离开。", "「停。走。」"),  # nothing attached
        ("He said “Stop.” , then left.", "“Stop.”"),  # whitespace ends it
    ],
)
def test_edges_take_only_directly_attached_punctuation(text, edges):
    quotation = find_quotations(text)[0]
    span = quotation_edges(text, quotation)
    assert text[span.start : span.end] == edges


def test_a_cut_at_the_closing_edge_takes_the_attached_comma_along():
    # A quotation straddling two sentences that each fit but not together,
    # sized so the quotation and the rest of its second sentence don't fit
    # either: the closing edge must be cut, wherever else the chunker cuts.
    quotation = "“Rates will hold. We will watch closely.”"
    before = "Officials talked about " + " ".join(["markets"] * 10) + " and said "
    after = " and " + " ".join(["markets"] * 18) + " afterwards."
    text = f"{before}{quotation},{after}"
    options = ChunkOptions(max_size=200, min_size=0, abbreviations=DEFAULT.entries)
    sizer = CharacterSizer(text)
    result = chunk_text(text, options, sizer, CountingEmbedder())
    check_guarantees(text, result, options, sizer)

    first, second = result.sentences
    assert first.end - first.start <= 200 and second.end - second.start <= 200
    assert second.end - first.start > 200
    assert len(quotation) + 1 + len(after) > 200  # so the closing edge is cut

    pieces = [text[piece.start : piece.end] for piece in result.chunks]
    closing = [index for index, piece in enumerate(pieces) if piece.endswith("”,")]
    assert len(closing) == 1  # the comma went with the quotation...
    assert pieces[closing[0] + 1].startswith("and")  # ...not to the next chunk
    assert not any(piece.broken_quote for piece in result.chunks)


def test_a_quotation_exactly_max_size_is_cut_at_its_bare_marks():
    # With its attached comma the quotation would be one over max_size, so
    # the edges fall back to its bare marks, and it's still kept whole.
    quotation = "“Rates will hold. We will watch closely.”"
    max_size = len(quotation)
    text = f"He said {quotation}, and they left the room."
    options = ChunkOptions(max_size=max_size, min_size=0, abbreviations=DEFAULT.entries)
    sizer = CharacterSizer(text)
    result = chunk_text(text, options, sizer, CountingEmbedder())
    check_guarantees(text, result, options, sizer)
    pieces = [text[piece.start : piece.end] for piece in result.chunks]
    assert quotation in pieces
    assert not any(piece.broken_quote for piece in result.chunks)
