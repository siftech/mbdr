"""The cosine chunker: break a text at its weakest links, only as needed to fit.

docs/chunk-spec.md is authoritative; this is the algorithm in brief.

1. Split into sentences by script. Split any sentence over ``max_size`` at
   clause marks, then whitespace, then characters, packing the pieces evenly.
2. Seal each quotation that fits ``max_size``: its pieces merge into one
   unit, so no boundary can fall inside it -- cutting the text at the
   quotation's edges first, if the pieces around it don't fit together, even
   inside a sentence that fits. Keeping a quotation whole outranks keeping a
   sentence whole. A quotation that doesn't fit keeps its internal
   boundaries, marked ``QUOTED``.
3. Embed the units -- one batch per text, in text order -- and take the
   cosine similarity of each consecutive pair, rounded to 3 decimals.
4. Peel chunks off from the left. Among the boundaries where the part before
   fits, choose by, in order: outside any quotation; leaving no sliver under
   ``min_size`` on either side; lowest similarity; earliest.

Quotation integrity ranks above sliver avoidance: a sliver is cosmetic, a cut
quotation changes what a chunk says.

Model-free by construction: embedding and size measurement are injected, so
everything here runs against stubs in tests, and the server supplies the real
model and tokenizer.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .segment import (
    UNSEGMENTED_SCRIPTS,
    Span,
    detect_script,
    find_quotations,
    quotation_edges,
    split_at_clauses,
    split_at_points,
    split_at_whitespace,
    split_characters,
    split_sentences,
    whole_text,
    writes_period_ordinals,
)

CHUNKER_NAME = "cosine"

# Bump on ANY rule change -- sentence splitting, quotation handling, the
# breaking rule, rounding -- even if most outputs stay the same. Clients key
# their caches on it and record it as provenance. Data that changes
# results (the abbreviation list) is versioned separately, by digest: see
# mbdr.abbreviations and the "+abbr." suffix /chunk reports.
#
# 1.1.0: case-sensitive abbreviations, from a data file; German day-month
#        ordinals; spaced ellipses; ‽ and the emphatic marks need a space;
#        full-width decimal points; punctuation-only sentences merged.
# 1.2.0: period ordinals for a stated language (one to three digits, Roman
#        numerals); fill_margin, the near-tie preference for fuller chunks;
#        over-long sentences split at quotation edges first.
# 1.3.0: listed entries may end in "!" or "?" ("Yahoo!") and span several
#        words ("Mamma Mia!").
# 1.4.0: a quotation that fits max_size is never cut: where it straddles
#        sentences that don't fit together, they split at its edges instead.
#        Edges take the punctuation attached to the quotation.
CHUNKER_VERSION = "1.4.0"

SIMILARITY_DECIMALS = 3


def versioned(abbreviation_digest: str) -> str:
    """The chunker's version as clients cache by it: the code's version plus
    the abbreviation list's digest as semver build metadata. Editing the list
    changes it, so cached chunks are invalidated without anyone having to
    remember to bump anything. Here rather than in chunk_api so the CLI can
    report it without importing the server."""
    return f"{CHUNKER_VERSION}+abbr.{abbreviation_digest}"


# The default near-tie margin: among cuts within this much similarity of the
# lowest, the latest wins, so chunks aren't cut short for trivial differences.
# Measured without it, chunks averaged about 70% of max_size.
DEFAULT_FILL_MARGIN = 0.05

# The task sentences are embedded with for boundary detection. Comparing
# sentences to each other is symmetric, which is what this task is for;
# ``kind`` governs only the chunk vectors.
SENTENCE_TASK = "sentence_similarity"

# Boundary kinds between consecutive pieces.
OPEN = "open"  # an ordinary boundary
QUOTED = "quoted"  # inside a quotation too long to keep whole: allowed, marked
SEALED = "sealed"  # inside a quotation that fits: never a chunk boundary

# Embeds a list of texts, returning one row per text.
EmbedUnits = Callable[[list[str]], np.ndarray]


# --------------------------------------------------------------------------
# Measuring size
# --------------------------------------------------------------------------


class Sizer(Protocol):
    """Measures spans of one text, in one unit.

    ``estimate`` is fast and approximate, for searching; ``exact`` is the
    reported size, and the one the ``max_size`` guarantee is checked against.
    ``slack`` bounds how far below ``max_size + slack`` an estimate must fall
    before ``exact`` is worth calling.
    """

    unit: str
    slack: int

    def estimate(self, start: int, end: int) -> int: ...

    def exact(self, start: int, end: int) -> int: ...


class CharacterSizer:
    """Size in code points. Exact and additive, so estimate is exact."""

    unit = "characters"
    slack = 0

    def __init__(self, text: str) -> None:
        pass  # nothing to precompute: a span's size is its length

    def estimate(self, start: int, end: int) -> int:
        return end - start

    def exact(self, start: int, end: int) -> int:
        return end - start


class TokenSizer:
    """Size in the embedding model's tokens, without special tokens.

    The text is tokenized once with offsets, and a span is estimated as the
    number of tokens ending inside it. That is close but not exact: a token at
    a span's edge can tokenize differently on its own. So ``exact`` re-tokenizes
    the span alone, and is what a chunk's reported ``size`` is.
    """

    unit = "tokens"
    slack = 16

    def __init__(self, text: str, tokenizer: Callable) -> None:
        self._text = text
        self._tokenizer = tokenizer
        encoding = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            verbose=False,  # long texts exceed the model limit; that's fine here
        )
        self._token_ends = [end for _, end in encoding["offset_mapping"]]

    def estimate(self, start: int, end: int) -> int:
        return bisect.bisect_right(self._token_ends, end) - bisect.bisect_right(
            self._token_ends, start
        )

    def exact(self, start: int, end: int) -> int:
        encoding = self._tokenizer(
            self._text[start:end], add_special_tokens=False, verbose=False
        )
        return len(encoding["input_ids"])


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkOptions:
    max_size: int
    min_size: int
    atomic_single_quotes: bool = False
    # Matched case-sensitively. Callers pass mbdr.abbreviations.DEFAULT's
    # entries, plus any a request adds; empty means none at all.
    abbreviations: frozenset[str] = frozenset()
    # Near-tie preference for fuller chunks. 0 is no preference at all: the
    # lowest similarity wins, ties to the earliest, exactly as before 1.2.0.
    fill_margin: float = DEFAULT_FILL_MARGIN


@dataclass(frozen=True)
class Chunk:
    start: int
    end: int
    size: int
    broken_quote: bool = False


@dataclass
class ChunkedText:
    script: str | None
    unsegmented: bool
    chunks: list[Chunk] = field(default_factory=list)
    sentences: list[Span] = field(default_factory=list)


# --------------------------------------------------------------------------
# The algorithm
# --------------------------------------------------------------------------


def chunk_text(
    text: str,
    options: ChunkOptions,
    sizer: Sizer,
    embed_units: EmbedUnits,
    language: str | None = None,
) -> ChunkedText:
    """Chunk one text. ``embed_units`` is called at most once, and only when
    the text doesn't fit in one chunk.

    ``language`` is the caller's code for this text, if stated. It only ever
    adds rules (period ordinals); it's never guessed, and an unknown code adds
    nothing.
    """
    script, unsegmented, sentences = segment_text(text, options.abbreviations, language)
    if not sentences:
        return ChunkedText(script, unsegmented)

    max_size = options.max_size
    text_span = Span(sentences[0].start, sentences[-1].end)
    if _fits(sizer, text_span, max_size):
        # A text that fits is one chunk, however its topics shift -- and it
        # needs no embeddings, which is most short posts.
        only_chunk = Chunk(
            text_span.start,
            text_span.end,
            sizer.exact(text_span.start, text_span.end),
        )
        return ChunkedText(script, unsegmented, [only_chunk], sentences)

    quotations = find_quotations(text, options.atomic_single_quotes)
    pieces: list[Span] = []
    for sentence in sentences:
        if _fits(sizer, sentence, max_size):
            pieces.append(sentence)
        else:
            pieces.extend(_split_long(text, sentence, sizer, max_size, quotations))

    units, boundary_kinds = _form_units(text, pieces, quotations, sizer, options)
    similarities = _similarities(text, units, embed_units)
    groups = _break(units, boundary_kinds, similarities, sizer, options)

    chunks = [
        Chunk(
            start=units[first].start,
            end=units[last - 1].end,
            size=sizer.exact(units[first].start, units[last - 1].end),
            broken_quote=first > 0 and boundary_kinds[first - 1] == QUOTED,
        )
        for first, last in groups
    ]
    return ChunkedText(script, unsegmented, chunks, sentences)


def segment_text(
    text: str, abbreviations: frozenset[str], language: str | None = None
) -> tuple[str | None, bool, list[Span]]:
    """The text's script, whether it's unsegmented, and its sentences -- the
    first step of chunking, on its own so the CLI can show it."""
    script = detect_script(text)
    unsegmented = script in UNSEGMENTED_SCRIPTS
    if unsegmented:
        return script, unsegmented, whole_text(text)
    period_ordinals = writes_period_ordinals(language)
    return script, unsegmented, split_sentences(text, abbreviations, period_ordinals)


def _fits(sizer: Sizer, span: Span, max_size: int) -> bool:
    if sizer.estimate(span.start, span.end) > max_size + sizer.slack:
        return False
    return sizer.exact(span.start, span.end) <= max_size


def _split_long(
    text: str, span: Span, sizer: Sizer, max_size: int, quotations: list[Span]
) -> list[Span]:
    """Split an over-long sentence: at the edges of any quotation inside it,
    then clause marks, then whitespace, then characters, as a last resort.

    The quotation edges come first so that the pieces covering a quotation
    begin and end with it. Otherwise the piece holding its opening mark runs
    back to the previous clause mark, the one holding its closing mark runs
    on to the next, and a short quotation looks too long to keep whole.
    """
    edges = sorted(
        {
            edge
            for quotation in quotations
            for edge in _isolating_edges(text, quotation, sizer, max_size)
            if span.start < edge < span.end
        }
    )
    pieces: list[Span] = []
    for segment in split_at_points(text, span, edges):
        pieces.extend(_split_clauses(text, segment, sizer, max_size))
    return pieces


def _split_clauses(text: str, span: Span, sizer: Sizer, max_size: int) -> list[Span]:
    """Clause marks, then whitespace, then characters."""
    pieces: list[Span] = []
    for clause in split_at_clauses(text, span):
        if _fits(sizer, clause, max_size):
            pieces.append(clause)
            continue
        for group in _pack(split_at_whitespace(text, clause), sizer, max_size):
            if _fits(sizer, group, max_size):
                pieces.append(group)
            else:
                # A single word too long to fit -- or a run with no spaces at
                # all, as in Chinese. Split between characters.
                pieces.extend(_pack(split_characters(text, group), sizer, max_size))
    return pieces


def _pack(items: Sequence[Span], sizer: Sizer, max_size: int) -> list[Span]:
    """Group consecutive items into spans that fit, of roughly equal size.

    Aims for the fewest groups the total needs, each near the average, rather
    than filling greedily and leaving a sliver at the end. A single item that
    doesn't fit alone becomes its own group, oversized, and is reported as
    such.
    """
    if not items:
        return []
    total = sizer.estimate(items[0].start, items[-1].end)
    group_count = max(1, math.ceil(total / max_size))
    target = max(1, math.ceil(total / group_count))

    groups = []
    first = 0
    while first < len(items):
        last = first + 1
        while last < len(items) and (
            sizer.estimate(items[first].start, items[last].end) <= target
        ):
            last += 1
        # The estimate may undercount: back off until the group truly fits.
        while last - first > 1 and (
            sizer.exact(items[first].start, items[last - 1].end) > max_size
        ):
            last -= 1
        groups.append(Span(items[first].start, items[last - 1].end))
        first = last
    return groups


def _form_units(
    text: str,
    pieces: list[Span],
    quotations: list[Span],
    sizer: Sizer,
    options: ChunkOptions,
) -> tuple[list[Span], list[str]]:
    """Merge pieces inside sealed quotations into units.

    A quotation that fits ``max_size`` is never cut (from 1.4.0). Where the
    pieces covering it don't fit together -- it straddles two sentences too
    long to keep together, say -- the pieces are cut at its edges, so it
    becomes a unit of its own. Likewise where two fitting quotations share a
    piece and their seals would fuse into a unit too big. Each round only
    adds cuts strictly inside pieces, so the loop ends.

    Returns the units and the kind of each boundary between consecutive
    units (``OPEN`` or ``QUOTED``; sealed boundaries are merged away).
    ``QUOTED`` boundaries remain only inside quotations over ``max_size``.
    """
    max_size = options.max_size
    while True:
        kinds = _boundary_kinds(pieces, quotations, sizer, max_size)
        cuts = _cuts_to_keep_quotations_whole(
            text, pieces, quotations, kinds, sizer, max_size
        )
        if not cuts:
            break
        pieces = [
            part
            for piece in pieces
            for part in split_at_points(text, piece, _cuts_inside(cuts, piece))
        ]

    # A safety net the cuts above make unreachable: never report an oversized
    # sealed unit, reopening its seals as quoted instead.
    for first, last in _sealed_groups(kinds):
        if last - first > 1 and not _fits(
            sizer, Span(pieces[first].start, pieces[last - 1].end), max_size
        ):
            for boundary in range(first, last - 1):
                kinds[boundary] = QUOTED

    groups = _sealed_groups(kinds)
    units = [Span(pieces[first].start, pieces[last - 1].end) for first, last in groups]
    unit_kinds = [kinds[last - 1] for _, last in groups[:-1]]
    return units, unit_kinds


def _cuts_inside(cuts: set[int], piece: Span) -> list[int]:
    return sorted(cut for cut in cuts if piece.start < cut < piece.end)


def _covering(pieces: list[Span], quotation: Span) -> tuple[int, int]:
    """Indexes of the first and last pieces overlapping ``quotation``."""
    first = bisect.bisect_right([piece.end for piece in pieces], quotation.start)
    last = bisect.bisect_left([piece.start for piece in pieces], quotation.end) - 1
    return first, last


def _boundary_kinds(
    pieces: list[Span], quotations: list[Span], sizer: Sizer, max_size: int
) -> list[str]:
    """The kind of each boundary between consecutive pieces."""
    kinds = [OPEN] * (len(pieces) - 1)  # kinds[k]: between pieces k and k+1
    for quotation in quotations:
        first, last = _covering(pieces, quotation)
        if first >= last:
            continue  # inside a single piece: nothing to protect
        sealed = _fits(sizer, Span(pieces[first].start, pieces[last].end), max_size)
        for boundary in range(first, last):
            if sealed:
                kinds[boundary] = SEALED
            elif kinds[boundary] == OPEN:
                kinds[boundary] = QUOTED  # an inner, fitting quotation wins
    return kinds


def _cuts_to_keep_quotations_whole(
    text: str,
    pieces: list[Span],
    quotations: list[Span],
    kinds: list[str],
    sizer: Sizer,
    max_size: int,
) -> set[int]:
    """Edges to cut at, strictly inside pieces, so every quotation that fits
    ``max_size`` can be sealed."""
    cuts: set[int] = set()
    for quotation in quotations:
        first, last = _covering(pieces, quotation)
        if first < last and not _fits(
            sizer, Span(pieces[first].start, pieces[last].end), max_size
        ):
            cuts.update(_isolating_edges(text, quotation, sizer, max_size))
    for first, last in _sealed_groups(kinds):
        unit = Span(pieces[first].start, pieces[last - 1].end)
        if last - first > 1 and not _fits(sizer, unit, max_size):
            # Fitting quotations fused through a shared piece: separate them.
            for quotation in quotations:
                if unit.start <= quotation.start and quotation.end <= unit.end:
                    cuts.update(_isolating_edges(text, quotation, sizer, max_size))
    return {cut for cut in cuts if any(_cuts_inside({cut}, piece) for piece in pieces)}


def _isolating_edges(
    text: str, quotation: Span, sizer: Sizer, max_size: int
) -> tuple[int, ...]:
    """Where to cut so ``quotation`` stands alone: at its edges with attached
    punctuation if that fits, else at its bare marks; nowhere if even the
    bare quotation is over ``max_size``, since it will be cut and marked."""
    if not _fits(sizer, quotation, max_size):
        return ()
    edges = quotation_edges(text, quotation)
    if not _fits(sizer, edges, max_size):
        edges = quotation
    return (edges.start, edges.end)


def _sealed_groups(kinds: list[str]) -> list[tuple[int, int]]:
    """Piece-index ranges ``(first, last)`` joined by sealed boundaries."""
    groups = []
    group_start = 0
    for boundary, kind in enumerate(kinds):
        if kind != SEALED:
            groups.append((group_start, boundary + 1))
            group_start = boundary + 1
    groups.append((group_start, len(kinds) + 1))
    return groups


def _similarities(text: str, units: list[Span], embed_units: EmbedUnits) -> list[int]:
    """Cosine similarity of each consecutive pair, as an integer in
    thousandths -- the rounding, done once, as exact integers to compare."""
    if len(units) < 2:
        return []
    vectors = np.asarray(
        embed_units([text[unit.start : unit.end] for unit in units]),
        dtype=np.float64,
    )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)
    cosines = np.einsum("ij,ij->i", vectors[:-1], vectors[1:])
    scale = 10**SIMILARITY_DECIMALS
    return np.rint(cosines * scale).astype(np.int64).tolist()


def _break(
    units: list[Span],
    kinds: list[str],
    similarities: list[int],
    sizer: Sizer,
    options: ChunkOptions,
) -> list[tuple[int, int]]:
    """Unit-index ranges ``(first, last)``, one per chunk, left to right."""
    max_size = options.max_size
    text_end = units[-1].end
    groups: list[tuple[int, int]] = []
    first = 0
    while first < len(units):
        start = units[first].start
        if _fits(sizer, Span(start, text_end), max_size):
            groups.append((first, len(units)))
            break
        # Candidates: a cut before unit `cut`, where the part before it fits.
        candidates = []
        for cut in range(first + 1, len(units)):
            if sizer.estimate(start, units[cut - 1].end) > max_size + sizer.slack:
                break
            candidates.append(cut)
        cut = _choose(first, candidates, units, kinds, similarities, sizer, options)
        groups.append((first, cut))
        first = cut
    return groups


def _choose(
    first: int,
    candidates: list[int],
    units: list[Span],
    kinds: list[str],
    similarities: list[int],
    sizer: Sizer,
    options: ChunkOptions,
) -> int:
    """The best cut among ``candidates``, verified to fit exactly.

    First by class -- outside any quotation, then no sliver on either side --
    and within the best class by similarity:

    - ``fill_margin`` 0: the lowest similarity, ties to the earliest.
    - ``fill_margin`` above 0: the latest cut within the margin of the
      lowest, so a clearly weaker link still wins, but a trivially weaker one
      doesn't cost a fuller chunk.

    So 0 and 0.001 differ even on an exact tie (earliest versus latest): 0
    means no preference at all, as docs/chunk-spec.md states.

    If the chosen cut's exact size overshoots (the estimate undercounted), it
    and every later cut are dropped and the choice repeats. With nothing
    left, the next unit goes alone.
    """
    start = units[first].start
    text_end = units[-1].end
    scale = 10**SIMILARITY_DECIMALS
    margin = round(options.fill_margin * scale)  # in the similarities' units

    def preference(cut: int) -> tuple[bool, bool]:
        left = sizer.estimate(start, units[cut - 1].end)
        right = sizer.estimate(units[cut].start, text_end)
        sliver = left < options.min_size or right < options.min_size
        return (kinds[cut - 1] == QUOTED, sliver)

    remaining = list(candidates)
    while remaining:
        best_class = min(preference(cut) for cut in remaining)
        pool = [cut for cut in remaining if preference(cut) == best_class]
        lowest = min(similarities[cut - 1] for cut in pool)
        if margin == 0:
            best = min(cut for cut in pool if similarities[cut - 1] == lowest)
        else:
            best = max(cut for cut in pool if similarities[cut - 1] <= lowest + margin)
        if sizer.exact(start, units[best - 1].end) <= options.max_size:
            return best
        remaining = [cut for cut in remaining if cut < best]
    return first + 1  # the next unit alone: oversized only if unsplittable
