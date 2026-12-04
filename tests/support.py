"""Shared test machinery: a stub embedder, a stub tokenizer, a fake model, and
the spec's guarantees as one checking function.

The stub embedder is a hashed bag of words, which is enough to make topic
shifts show up as low similarity -- so the breaking rule can be tested
without weights. The real model only appears in test_chunk_model.py, marked
slow.
"""

from __future__ import annotations

import hashlib
import re
from types import SimpleNamespace

import numpy as np
from mbdr.chunker import ChunkedText, ChunkOptions, Sizer
from mbdr.segment import Span, find_quotations, split_characters

STUB_DIM = 768  # matches the embeddinggemma profile, for the API tests

# A stub token: one CJK character, or one run of anything else non-space.
_CJK = "\u3400-\u9fff\U00020000-\U0002fa1f"
_STUB_TOKEN = re.compile(rf"[{_CJK}]|[^\s{_CJK}]+")


def bag_of_words(text: str, dim: int = STUB_DIM) -> np.ndarray:
    """Hashed word counts at unit length: shared words, high similarity.

    md5 rather than hash(), which is salted per process and would make the
    "deterministic" stub anything but.
    """
    vector = np.zeros(dim)
    for token in _STUB_TOKEN.findall(text.lower()):
        token = token.strip(".,;:!?\"'“”‘’«»「」『』《》()。，！？；：")
        if token:
            bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % dim
            vector[bucket] += 1.0
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


class CountingEmbedder:
    """The stub embedder, recording each call so tests can assert batching."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, unit_texts: list[str]) -> np.ndarray:
        self.calls.append(list(unit_texts))
        return np.stack([bag_of_words(text) for text in unit_texts])


class StubTokenizer:
    """Each CJK character is a token; elsewhere, each run of non-space is.

    Supports the slice of the Hugging Face tokenizer interface TokenSizer uses.
    """

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
        verbose: bool = True,
    ) -> dict:
        spans = [(match.start(), match.end()) for match in _STUB_TOKEN.finditer(text)]
        encoding: dict = {"input_ids": list(range(len(spans)))}
        if return_offsets_mapping:
            encoding["offset_mapping"] = spans
        return encoding


class FakeModel:
    """Stands in for a SentenceTransformer in the API tests."""

    def __init__(self) -> None:
        self.tokenizer = StubTokenizer()
        self.encode_calls: list[list[str]] = []

    def encode(self, sentences: list[str], **_ignored) -> np.ndarray:
        self.encode_calls.append(list(sentences))
        if not sentences:
            return np.zeros((0, STUB_DIM), dtype=np.float32)
        return np.stack([bag_of_words(text) for text in sentences]).astype(np.float32)

    def __iter__(self):
        return iter(())  # no modules: /info lists them

    def parameters(self):
        return iter([SimpleNamespace(device="cpu", dtype="torch.float32")])


def check_guarantees(
    text: str, result: ChunkedText, options: ChunkOptions, sizer: Sizer
) -> None:
    """Assert every guarantee in the spec's "Guarantees" section."""
    chunks = result.chunks
    spans = [Span(chunk.start, chunk.end) for chunk in chunks]

    _check_covers(text, spans, "chunk")

    # Size: at most max_size, unless a single unsplittable character.
    for chunk in chunks:
        assert chunk.size == sizer.exact(chunk.start, chunk.end)
        if chunk.size > options.max_size:
            assert (
                len(split_characters(text, Span(chunk.start, chunk.end))) == 1
            ), f"chunk {chunk} over max_size {options.max_size} but splittable"

    # Short texts: within max_size is exactly one chunk; blank is none.
    if not text.strip():
        assert chunks == []
    else:
        first = len(text) - len(text.lstrip())
        last = len(text.rstrip())
        if sizer.exact(first, last) <= options.max_size:
            assert len(chunks) == 1

    # Quotations: a boundary crosses one exactly when it's marked broken, and
    # only ever crosses a quotation too long to keep whole (from 1.4.0).
    quotations = find_quotations(text, options.atomic_single_quotes)
    if chunks:
        assert not chunks[0].broken_quote
    for before, after in zip(chunks, chunks[1:], strict=False):
        crossed = [
            quotation
            for quotation in quotations
            if quotation.start < after.start and quotation.end > before.end
        ]
        assert after.broken_quote == bool(crossed), (
            f"boundary at {after.start}: crossing={bool(crossed)}, "
            f"broken_quote={after.broken_quote}"
        )
        for quotation in crossed:
            assert sizer.exact(quotation.start, quotation.end) > options.max_size, (
                f"boundary at {after.start} cuts a quotation that fits: "
                f"{text[quotation.start : quotation.end]!r}"
            )

    # Sentences cover the text like chunks do, and every chunk boundary is a
    # sentence boundary, a quotation's edge (to keep a quotation whole), or
    # falls inside a sentence too long to fit.
    _check_covers(text, result.sentences, "sentence")
    sentence_starts = {sentence.start for sentence in result.sentences}
    for before, chunk in zip(chunks, chunks[1:], strict=False):
        if chunk.start in sentence_starts:
            continue
        if _at_quotation_edge(text, before.end, chunk.start, quotations):
            continue
        containing = [
            sentence
            for sentence in result.sentences
            if sentence.start < chunk.start < sentence.end
        ]
        assert len(containing) == 1, f"boundary at {chunk.start} in no sentence"
        sentence = containing[0]
        assert (
            sizer.exact(sentence.start, sentence.end) > options.max_size
        ), f"boundary at {chunk.start} inside a sentence that fits"


def _at_quotation_edge(
    text: str, before_end: int, after_start: int, quotations: list[Span]
) -> bool:
    """Whether a boundary touches a quotation's mark, with nothing but
    punctuation between: "…said: | “Stop.”" or "“Stop.”, | he said". Defined
    here independently of the code under test."""

    def only_marks(start: int, end: int) -> bool:
        return all(
            not char.isalnum() and not char.isspace() for char in text[start:end]
        )

    return any(
        (after_start <= quotation.start and only_marks(after_start, quotation.start))
        or (quotation.end <= before_end and only_marks(quotation.end, before_end))
        for quotation in quotations
    )


def _check_covers(text: str, spans: list[Span], what: str) -> None:
    """In order, disjoint, trimmed, and covering all non-whitespace once."""
    for span in spans:
        assert span.start < span.end, f"empty {what} {span}"
        assert not text[span.start].isspace(), f"{what} {span} starts on space"
        assert not text[span.end - 1].isspace(), f"{what} {span} ends on space"
    for before, after in zip(spans, spans[1:], strict=False):
        assert before.end <= after.start, f"{what}s {before} and {after} overlap"
    covered = [False] * len(text)
    for span in spans:
        for index in range(span.start, span.end):
            covered[index] = True
    for index, char in enumerate(text):
        if not covered[index]:
            assert char.isspace(), f"{char!r} at {index} is in no {what}"
