"""Client for the streaming embedding service.

Reads framed binary directly into a preallocated, C-contiguous float32 array.
No intermediate Python lists, no JSON parsing, one allocation for the whole
result.

Entry points:

    embed(texts, ...)        -> np.ndarray of shape (len(texts), dim)
    embed_stream(texts, ...) -> yields (offset, block) as batches arrive,
                                for progressive consumption
    embed_corpus(texts, ...) -> a large corpus as several requests, one matrix
    chunk(texts, ...)        -> /chunk's reply, with chunk vectors as arrays
"""

from __future__ import annotations

import base64
from collections.abc import Iterable, Iterator
from typing import Literal

import numpy as np
import requests

from .protocol import (
    END_COUNT,
    ERROR_COUNT,
    ERROR_LENGTH,
    FRAME_HEADER,
    HDR_COUNT,
    HDR_DIM,
    HDR_DTYPE,
    HDR_MODEL,
    HDR_NORMALIZED,
    HDR_PROMPT,
)

DEFAULT_URL = "http://localhost:8080"


class EmbedError(RuntimeError):
    """Server reported a failure mid-stream, or the stream was truncated."""


class ChunkError(RuntimeError):
    """/chunk refused the request or failed; ``status`` is the HTTP status,
    and the message carries the server's explanation."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status


class _ByteStream:
    """Exact-length reads over an arbitrarily chunked byte iterator."""

    __slots__ = ("_it", "_buf", "_eof")

    def __init__(self, chunks: Iterable[bytes], chunk_hint: int = 1 << 20):
        self._it = iter(chunks)
        self._buf = bytearray()
        self._eof = False

    def _fill(self, n: int) -> None:
        while len(self._buf) < n and not self._eof:
            try:
                self._buf += next(self._it)
            except StopIteration:
                self._eof = True

    def read_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        self._fill(n)
        if len(self._buf) < n:
            raise EmbedError(
                f"stream truncated: wanted {n} bytes, got {len(self._buf)}"
            )
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out


class EmbedResponse:
    """Header metadata for one response, worth recording alongside an index."""

    __slots__ = ("model", "prompt", "dim", "dtype", "count", "normalized")

    def __init__(self, headers) -> None:
        self.model: str = headers[HDR_MODEL]
        self.prompt: str = headers[HDR_PROMPT]
        self.dim: int = int(headers[HDR_DIM])
        self.dtype: str = headers[HDR_DTYPE]
        self.count: int = int(headers[HDR_COUNT])
        self.normalized: bool = headers[HDR_NORMALIZED] == "true"

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"EmbedResponse(model={self.model!r}, dim={self.dim}, "
            f"dtype={self.dtype}, count={self.count}, "
            f"normalized={self.normalized}, prompt={self.prompt!r})"
        )


def _request(
    texts: list[str],
    *,
    kind: str,
    task: str | None,
    dtype: str,
    dim: int | None,
    url: str,
    timeout: float,
    session: requests.Session | None,
):
    payload = {"texts": texts, "kind": kind, "dtype": dtype}
    if task is not None:
        payload["task"] = task
    if dim is not None:
        payload["dim"] = dim

    http = session or requests
    resp = http.post(
        f"{url.rstrip('/')}/embed",
        json=payload,
        stream=True,
        timeout=timeout,
    )
    if resp.status_code != 200:
        detail = resp.text[:500]
        resp.close()
        raise EmbedError(f"HTTP {resp.status_code}: {detail}")
    return resp


def embed_stream(
    texts: list[str],
    *,
    kind: Literal["document", "query"] = "document",
    task: str | None = None,
    dtype: Literal["float32", "float16"] = "float32",
    dim: int | None = None,
    url: str = DEFAULT_URL,
    timeout: float = 600.0,
    session: requests.Session | None = None,
) -> Iterator[tuple[EmbedResponse, int, np.ndarray]]:
    """Yield (meta, offset, block) as each batch arrives.

    `block` is a view over a fresh buffer; `offset` is its row index in the
    overall result. Use this to overlap embedding with downstream work, or to
    checkpoint progress on a long ingest.
    """
    resp = _request(
        texts,
        kind=kind,
        task=task,
        dtype=dtype,
        dim=dim,
        url=url,
        timeout=timeout,
        session=session,
    )
    try:
        meta = EmbedResponse(resp.headers)
        np_dtype = np.dtype(meta.dtype)
        row_bytes = meta.dim * np_dtype.itemsize
        stream = _ByteStream(resp.iter_content(chunk_size=1 << 20))

        seen = 0
        while True:
            index, count = FRAME_HEADER.unpack(stream.read_exact(8))

            if count == ERROR_COUNT:
                (nbytes,) = ERROR_LENGTH.unpack(stream.read_exact(4))
                msg = stream.read_exact(nbytes).decode("utf-8", "replace")
                raise EmbedError(f"server error after {seen} rows: {msg}")

            if count == END_COUNT:
                if seen != meta.count:
                    raise EmbedError(
                        f"server ended stream at {seen} rows, "
                        f"header declared {meta.count}"
                    )
                return

            block = np.frombuffer(
                stream.read_exact(count * row_bytes), dtype=np_dtype
            ).reshape(count, meta.dim)
            seen += count
            yield meta, index, block
    finally:
        resp.close()


def embed(
    texts: list[str],
    *,
    kind: Literal["document", "query"] = "document",
    task: str | None = None,
    dtype: Literal["float32", "float16"] = "float32",
    dim: int | None = None,
    url: str = DEFAULT_URL,
    timeout: float = 600.0,
    session: requests.Session | None = None,
    out: np.ndarray | None = None,
    progress: callable | None = None,
) -> np.ndarray:
    """Embed `texts` and return a (len(texts), dim) C-contiguous array.

    Pass `out` to write into an existing buffer -- e.g. a slice of a larger
    corpus matrix -- to avoid a copy on the caller's side.
    """
    if not texts:
        raise ValueError("texts must be non-empty")

    result = out
    total = 0

    for meta, index, block in embed_stream(
        texts,
        kind=kind,
        task=task,
        dtype=dtype,
        dim=dim,
        url=url,
        timeout=timeout,
        session=session,
    ):
        if result is None:
            result = np.empty((meta.count, meta.dim), dtype=block.dtype)
        elif result.shape != (meta.count, meta.dim):
            raise EmbedError(
                f"`out` has shape {result.shape}, "
                f"server returned {(meta.count, meta.dim)}"
            )
        result[index : index + block.shape[0]] = block
        total += block.shape[0]
        if progress is not None:
            progress(total, meta.count)

    assert result is not None
    return result


def embed_corpus(
    texts: list[str],
    *,
    request_rows: int = 8192,
    url: str = DEFAULT_URL,
    dim: int | None = None,
    dtype: Literal["float32", "float16"] = "float32",
    progress: callable | None = None,
    **kwargs,
) -> tuple[np.ndarray, EmbedResponse]:
    """Embed a large corpus as several requests into one preallocated matrix.

    Splitting into requests bounds the blast radius of a mid-stream failure
    and keeps request bodies to a sane size; the matrix is still allocated
    once. Uses a keep-alive session so the connection is reused.
    """
    if not texts:
        raise ValueError("texts must be non-empty")

    out: np.ndarray | None = None
    meta: EmbedResponse | None = None
    done = 0

    with requests.Session() as session:
        for start in range(0, len(texts), request_rows):
            part = texts[start : start + request_rows]
            for m, index, block in embed_stream(
                part,
                url=url,
                dim=dim,
                dtype=dtype,
                session=session,
                **kwargs,
            ):
                if out is None:
                    meta = m
                    out = np.empty((len(texts), m.dim), dtype=block.dtype)
                elif m.model != meta.model or m.dim != meta.dim:
                    raise EmbedError(
                        "server changed model or dim mid-corpus: "
                        f"{meta.model}/{meta.dim} -> {m.model}/{m.dim}"
                    )
                row = start + index
                out[row : row + block.shape[0]] = block
                done += block.shape[0]
                if progress is not None:
                    progress(done, len(texts))

    assert out is not None and meta is not None
    return out, meta


def chunk(
    texts: list[str],
    *,
    max_size: int,
    size_unit: Literal["tokens", "characters"] = "tokens",
    languages: list[str | None] | None = None,
    min_size: int | None = None,
    fill_margin: float | None = None,
    include: Iterable[Literal["sentences", "chunk_vectors"]] = (),
    atomic_single_quotes: bool = False,
    extra_abbreviations: Iterable[str] = (),
    kind: Literal["document", "query"] = "document",
    task: str | None = None,
    dtype: Literal["float32", "float16"] = "float32",
    dim: int | None = None,
    url: str = DEFAULT_URL,
    timeout: float = 600.0,
    session: requests.Session | None = None,
) -> dict:
    """Chunk ``texts`` with ``POST /chunk`` and return its reply.

    The arguments are the request's fields, as docs/chunk-spec.md defines
    them; None (and an empty ``include`` or ``extra_abbreviations``) leaves
    a field to the server's default, which the reply's ``chunker`` entry
    then reports as applied. The reply is the spec's, except that each
    text's ``chunk_vectors``, when included, is decoded from base64 into an
    array of shape (chunks, dim), ready to store.

    Each chunk's text is a slice of the original: ``text[c["start"]:c["end"]]``.
    """
    payload: dict = {
        "texts": texts,
        "max_size": max_size,
        "size_unit": size_unit,
    }
    # Only what differs from the server's defaults, so the request reads as
    # what the caller chose.
    optional = {
        "languages": languages,
        "min_size": min_size,
        "fill_margin": fill_margin,
        "task": task,
        "dim": dim,
    }
    payload.update(
        {name: value for name, value in optional.items() if value is not None}
    )
    if include := list(include):
        payload["include"] = include
    if extra := list(extra_abbreviations):
        payload["extra_abbreviations"] = extra
    if atomic_single_quotes:
        payload["atomic_single_quotes"] = True
    if "chunk_vectors" in include:
        payload["kind"] = kind
        payload["dtype"] = dtype

    http = session or requests
    response = http.post(f"{url.rstrip('/')}/chunk", json=payload, timeout=timeout)
    if response.status_code != 200:
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError, TypeError):
            detail = response.text[:500]
        raise ChunkError(response.status_code, str(detail))
    reply = response.json()

    vectors = reply.get("vectors")
    if vectors is not None:
        little_endian = {"float32": "<f4", "float16": "<f2"}[vectors["dtype"]]
        for entry in reply["texts"]:
            encoded = entry.get("chunk_vectors")
            if isinstance(encoded, str):
                raw = np.frombuffer(base64.b64decode(encoded), little_endian)
                # Native byte order, and writable: frombuffer's array is a
                # read-only view of the decoded bytes.
                entry["chunk_vectors"] = raw.astype(little_endian[1:]).reshape(
                    -1, vectors["dim"]
                )
    return reply
