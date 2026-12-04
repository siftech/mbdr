"""``POST /chunk``: semantic chunking beside ``/embed``, sharing its model.

The chunking itself lives in :mod:`mbdr.chunker` and is model-free. This
module adapts it to the server: validation, limits, the executor, the
tokenizer, and the reply format in docs/chunk-spec.md.

Kept out of server.py so that file needs only three lines to mount it: the
import, ``app.include_router``, and the ``chunk`` entry in ``/info``.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import abbreviations, settings
from .chunker import (
    CHUNKER_NAME,
    DEFAULT_FILL_MARGIN,
    SENTENCE_TASK,
    SIMILARITY_DECIMALS,
    CharacterSizer,
    Chunk,
    ChunkedText,
    ChunkOptions,
    TokenSizer,
    chunk_text,
    versioned,
)

log = logging.getLogger("mbdr.chunk")

# Request limits, published in /info so clients split batches by reading
# them rather than hardcoding. Characters, not texts, are what cost: a batch
# of a thousand posts is lighter than ten long reports.
#
# Per docs/chunk-spec.md: a text up to a short novel (250k-350k characters
# in English) with headroom, and a request at least four times that. These
# are operational guards, not design limits -- mbdr chunks text by text --
# so they're configuration, raised if a deployment needs.
MAX_TEXTS = settings.read_int("CHUNK_MAX_TEXTS")
MAX_TEXT_CHARS = settings.read_int("CHUNK_MAX_TEXT_CHARS")
MAX_TOTAL_CHARS = settings.read_int("CHUNK_MAX_TOTAL_CHARS")

router = APIRouter()


class ChunkRequest(BaseModel):
    texts: list[str]
    languages: list[str | None] | None = None
    max_size: int = Field(..., gt=0)
    min_size: int | None = Field(None, ge=0)  # default: max_size // 4
    # Cosines span [-1, 1], so no two differ by more than 2.
    fill_margin: float = Field(DEFAULT_FILL_MARGIN, ge=0, le=2)
    size_unit: Literal["tokens", "characters"] = "tokens"
    include: list[Literal["sentences", "chunk_vectors"]] = Field(default_factory=list)
    atomic_single_quotes: bool = False
    # Added to the server's abbreviation list for this request only.
    extra_abbreviations: list[str] = Field(default_factory=list)
    # For chunk_vectors only, exactly as /embed takes them.
    kind: Literal["document", "query"] = "document"
    task: str | None = None
    dtype: Literal["float32", "float16"] = "float32"
    dim: int | None = None


def reported_version() -> str:
    """The chunker's version as clients cache by it (see chunker.versioned)."""
    return versioned(abbreviations.DEFAULT.digest)


def chunk_info() -> dict:
    """The chunker and its limits, for the server's /info."""
    return {
        "name": CHUNKER_NAME,
        "version": reported_version(),
        "abbreviations": len(abbreviations.DEFAULT.entries),
        "sentence_task": SENTENCE_TASK,
        "size_units": ["tokens", "characters"],
        "max_texts": MAX_TEXTS,
        "max_text_chars": MAX_TEXT_CHARS,
        "max_total_chars": MAX_TOTAL_CHARS,
    }


@router.post("/chunk")
async def chunk(req: ChunkRequest) -> dict:
    # Deferred: server.py imports this module to mount the router.
    from . import server

    profile = server.STATE.profile
    if profile is None or server.STATE.model is None:
        raise HTTPException(503, "model not ready")
    _check_limits(req)
    min_size, extra_abbreviations = _check_options(req, profile)
    # As applied: the similarities are compared in thousandths, so a margin
    # is too. 0.0504 is applied, and so reported, as 0.05.
    fill_margin = round(req.fill_margin, SIMILARITY_DECIMALS)
    languages = req.languages or [None] * len(req.texts)

    sentence_prefix = profile.query_tasks.get(SENTENCE_TASK)
    if sentence_prefix is None:
        raise HTTPException(
            501,
            f"profile {profile.name} defines no {SENTENCE_TASK!r} query task, "
            "which chunking embeds sentences with",
        )
    want_vectors = "chunk_vectors" in req.include
    if want_vectors:
        # The same validation /embed applies, so a bad kind/task/dim fails
        # here rather than after the chunking work is done.
        vector_prefix = server._resolve_prefix(profile, req)
        vector_dim = server._resolve_dim(profile, req)

    options = ChunkOptions(
        max_size=req.max_size,
        min_size=min_size,
        atomic_single_quotes=req.atomic_single_quotes,
        # Passed down, never swapped into a module global: a request's
        # additions can't leak into another request, even on error.
        abbreviations=abbreviations.DEFAULT.entries | frozenset(extra_abbreviations),
        fill_margin=fill_margin,
    )
    began = time.perf_counter()
    loop = asyncio.get_running_loop()
    results: list[ChunkedText] = []
    for text, language in zip(req.texts, languages, strict=True):
        # One executor job per text, so /embed requests interleave between
        # texts instead of waiting out a whole batch. Within a job, the text's
        # sentences are embedded as one batch of their own: the determinism
        # guarantee depends on it, so don't merge texts here.
        results.append(
            await loop.run_in_executor(
                server.STATE.pool,
                _chunk_one,
                text,
                language,
                options,
                req.size_unit,
                sentence_prefix,
            )
        )

    reply: dict = {
        "chunker": {
            "name": CHUNKER_NAME,
            "version": reported_version(),
            "max_size": req.max_size,
            "min_size": min_size,
            "fill_margin": fill_margin,
            "size_unit": req.size_unit,
            "sentence_task": SENTENCE_TASK,
            "similarity_decimals": SIMILARITY_DECIMALS,
            "atomic_single_quotes": req.atomic_single_quotes,
            "extra_abbreviations": extra_abbreviations,  # normalized, sorted
            # Affects the similarities, so it belongs in the cache key.
            "compute_dtype": profile.compute_dtype,
        },
        "model": profile.name,
    }

    encoded_vectors: list[str] = []
    if want_vectors:
        chunk_texts = [
            text[piece.start : piece.end]
            for text, result in zip(req.texts, results, strict=True)
            for piece in result.chunks
        ]
        rows = await _embed_chunks(
            server, chunk_texts, vector_prefix, vector_dim, req.dtype
        )
        encoded_vectors = _encode_per_text(rows, [len(r.chunks) for r in results])
        reply["vectors"] = {
            "dtype": req.dtype,
            "dim": vector_dim,
            "normalized": profile.normalize,
            "kind": req.kind,
            "prompt": vector_prefix,
        }

    reply["texts"] = [
        _text_entry(
            result,
            language,
            include_sentences="sentences" in req.include,
            vectors=encoded_vectors[index] if want_vectors else None,
        )
        for index, (result, language) in enumerate(zip(results, languages, strict=True))
    ]
    log.debug(
        "chunked %d texts into %d chunks in %.2fs",
        len(results),
        sum(len(result.chunks) for result in results),
        time.perf_counter() - began,
    )
    return reply


def _check_limits(req: ChunkRequest) -> None:
    # Module globals read at call time, so a test can patch them.
    check_text_limits(
        req.texts,
        max_texts=MAX_TEXTS,
        max_text_chars=MAX_TEXT_CHARS,
        max_total_chars=MAX_TOTAL_CHARS,
    )


def check_text_limits(
    texts: list[str],
    *,
    max_texts: int,
    max_text_chars: int,
    max_total_chars: int,
) -> None:
    """413 for a request over any limit, naming the limit. Shared with /embed,
    which has its own limits but the same checks and messages."""
    if len(texts) > max_texts:
        raise HTTPException(413, f"at most {max_texts} texts per request")
    for index, text in enumerate(texts):
        if len(text) > max_text_chars:
            raise HTTPException(
                413,
                f"texts[{index}] has {len(text)} characters; "
                f"the limit is {max_text_chars} per text",
            )
    total = sum(len(text) for text in texts)
    if total > max_total_chars:
        raise HTTPException(
            413,
            f"{total} characters in this request; "
            f"the limit is {max_total_chars} per request",
        )


def _check_options(req: ChunkRequest, profile) -> tuple[int, list[str]]:
    """Validate the options. Returns ``min_size`` with its default applied,
    and the extra abbreviations normalized and sorted."""
    if req.languages is not None and len(req.languages) != len(req.texts):
        raise HTTPException(
            400,
            f"languages has {len(req.languages)} entries "
            f"for {len(req.texts)} texts",
        )
    min_size = req.min_size if req.min_size is not None else req.max_size // 4
    if min_size > req.max_size:
        raise HTTPException(
            400, f"min_size ({min_size}) exceeds max_size ({req.max_size})"
        )
    if req.size_unit == "tokens" and req.max_size > profile.max_tokens:
        raise HTTPException(
            400,
            f"max_size {req.max_size} exceeds the model's input limit of "
            f"{profile.max_tokens} tokens",
        )
    try:
        extra = abbreviations.normalize_extra(req.extra_abbreviations)
    except abbreviations.AbbreviationError as exc:
        raise HTTPException(400, f"extra_abbreviations: {exc}") from exc
    return min_size, extra


def _chunk_one(
    text: str,
    language: str | None,
    options: ChunkOptions,
    size_unit: str,
    sentence_prefix: str,
) -> ChunkedText:
    """Runs on the executor thread, so it calls the blocking encoder directly
    -- awaiting the executor from here would deadlock its single worker."""
    from . import server

    if size_unit == "tokens":
        sizer = TokenSizer(text, server.STATE.model.tokenizer)
    else:
        sizer = CharacterSizer(text)
    return chunk_text(
        text,
        options,
        sizer,
        lambda unit_texts: server._encode_sync(unit_texts, sentence_prefix),
        language,
    )


async def _embed_chunks(
    server, chunk_texts: list[str], prefix: str, dim: int, wire_dtype: str
) -> np.ndarray:
    """Each chunk's vector, through /embed's own path: the same prefix,
    encoder, truncation, normalization, and dtype, so a row here is the
    vector /embed would return for that text, to /embed's tolerance."""
    if not chunk_texts:
        return np.empty((0, dim), dtype=np.dtype(wire_dtype))
    blocks = []
    for start in range(0, len(chunk_texts), server.FRAME_ROWS):
        raw = await server._encode(
            chunk_texts[start : start + server.FRAME_ROWS], prefix
        )
        blocks.append(
            server._postprocess(raw, dim, wire_dtype, server.STATE.profile.normalize)
        )
    return np.concatenate(blocks)


def _encode_per_text(rows: np.ndarray, counts: list[int]) -> list[str]:
    """One base64 string per text: its rows as a raw little-endian buffer,
    row-major, in chunk order. An empty string for a text with no chunks."""
    little_endian = rows.astype(rows.dtype.newbyteorder("<"), copy=False)
    encoded = []
    offset = 0
    for count in counts:
        block = np.ascontiguousarray(little_endian[offset : offset + count])
        encoded.append(base64.b64encode(block.tobytes()).decode("ascii"))
        offset += count
    return encoded


def _text_entry(
    result: ChunkedText,
    language: str | None,
    *,
    include_sentences: bool,
    vectors: str | None,
) -> dict:
    entry: dict = {
        "language": language,
        "script": result.script,
        "chunks": [_chunk_entry(piece) for piece in result.chunks],
    }
    if result.unsegmented:
        entry["unsegmented"] = True
    if include_sentences:
        entry["sentences"] = [[span.start, span.end] for span in result.sentences]
    if vectors is not None:
        entry["chunk_vectors"] = vectors
    return entry


def _chunk_entry(piece: Chunk) -> dict:
    entry: dict = {"start": piece.start, "end": piece.end, "size": piece.size}
    if piece.broken_quote:
        entry["broken_quote"] = True  # absent otherwise, per the spec
    return entry
