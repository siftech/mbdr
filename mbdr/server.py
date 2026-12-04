"""Streaming embedding service.

Drives sentence-transformers directly. The blocking `encode()` call runs in a
single-threaded executor so the event loop stays free and the accelerator is
never contended by concurrent forward passes.

Why not infinity-emb (or TEI): EmbeddingGemma's module stack is
Transformer -> Pooling -> Dense(768->3072) -> Dense(3072->768). Servers that
reimplement transformer-plus-pooling skip the Dense projections and silently
emit wrong vectors. infinity-emb additionally cannot load `gemma3_text` at all
(michaelfeil/infinity#642) because of its pinned transformers generation.
Loading through sentence-transformers applies the full module stack by
construction.

What we give up is cross-request dynamic batching. That matters for many
concurrent small requests; it does not matter for bulk ingest, where requests
are large and batching is ours to control anyway. `encode()` already sorts by
length internally to minimise padding waste, which was the main throughput
argument for a dedicated server.

Runs identically on metal (MPS on macOS) and in a container (CPU or CUDA).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import settings
from .chunk_api import check_text_limits, chunk_info
from .chunk_api import router as chunk_router
from .config import PROFILES, ModelProfile
from .download import read_provenance
from .protocol import (
    CONTENT_TYPE,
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

log = logging.getLogger("mbdr")

# --------------------------------------------------------------------------
# Configuration (identical knobs on metal and in the container): the
# MBDR_* environment variables, defaults and all, are in mbdr/settings.py.
# --------------------------------------------------------------------------

MODEL_PATH = settings.read("MODEL_PATH")
MODEL_PROFILE = settings.read("MODEL_PROFILE")

# "cuda" (or "cuda:1", ...), "mps", or "cpu"; or "auto", the first of those
# the machine has. The image says "cpu" explicitly, so a deployment's device
# lives in its config; `mbdr serve` and mbdr.local.Server default to "auto".
DEVICE = settings.read("DEVICE")

# Rows per encode call, and therefore the streaming granularity: one frame
# per call. Larger = better device utilisation, coarser progress/backpressure.
FRAME_ROWS = settings.read_int("FRAME_ROWS")

# Forward-pass micro-batch inside encode(). Tune to device memory.
ENCODE_BATCH = settings.read_int("ENCODE_BATCH")

# CPU threads for torch. 0 leaves torch's default (all cores), which is right
# for a single-worker server. Set it if you are sharing the box.
TORCH_THREADS = settings.read_int("TORCH_THREADS")

# /embed request limits, published in /info under "embed". Like /chunk's,
# they're guards against oversized requests, not design limits. Length is
# bounded as well as count because the model reads only the first max_tokens
# of a text, but the server receives and tokenizes all of it.
#
# The total is generous on purpose: client.embed_corpus sends 8192 texts per
# request, and at the model's full 2048 tokens that's about 10,000 characters
# each, so 100 million keeps it working (a test holds that). Lower it if
# memory is tight, and lower embed_corpus's request_rows to match.
MAX_TEXTS = settings.read_int("MAX_TEXTS")
MAX_TEXT_CHARS = settings.read_int("MAX_TEXT_CHARS")
MAX_TOTAL_CHARS = settings.read_int("MAX_TOTAL_CHARS")
# /embed/json is for debugging and conformance, not bulk work.
JSON_MAX_TEXTS = 512


class _State:
    model = None
    profile: ModelProfile | None = None
    device: str | None = None  # DEVICE, with "auto" resolved
    provenance: dict | None = None  # mbdr-model.json, when mbdr download wrote it
    pool: ThreadPoolExecutor | None = None


STATE = _State()

LOG_LEVEL = settings.read("LOG_LEVEL").upper()


def _setup_logging() -> None:
    """Attach to uvicorn's handlers so our records match its formatting.

    Falls back to basicConfig when running outside uvicorn (tests, scripts).
    """
    uvicorn_handlers = logging.getLogger("uvicorn.error").handlers
    if uvicorn_handlers:
        log.handlers = uvicorn_handlers
        log.propagate = False
    elif not logging.getLogger().handlers:
        logging.basicConfig(
            level=LOG_LEVEL,
            format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        )
    log.setLevel(LOG_LEVEL)


def _provenance(profile: ModelProfile) -> dict | None:
    """Where the weights came from, if mbdr download saved them. Refuses a
    model downloaded for another repo than the profile's: its dimension might
    even match, and its vectors would still be wrong for these prompts."""
    try:
        record = read_provenance(MODEL_PATH)
    except ValueError as exc:
        log.warning("ignoring the model's provenance: %s", exc)
        return None
    if record is None:
        log.info("weights: no provenance (not saved by mbdr download)")
        return None
    saved_from = record.get("model_id")
    if profile.model_id and saved_from and saved_from != profile.model_id:
        raise RuntimeError(
            f"the model at {MODEL_PATH} is {saved_from}, but profile "
            f"{profile.name} is for {profile.model_id}: set MBDR_MODEL_PROFILE "
            "to its profile, or download this one's with mbdr download"
        )
    log.info(
        "weights: %s at %s, downloaded %s",
        saved_from,
        record.get("commit"),
        record.get("downloaded"),
    )
    return record


@asynccontextmanager
async def lifespan(app: FastAPI):
    import torch
    from sentence_transformers import SentenceTransformer

    _setup_logging()

    profile = PROFILES.get(MODEL_PROFILE)
    if profile is None:
        raise RuntimeError(
            f"unknown model profile {MODEL_PROFILE!r}; known: {sorted(PROFILES)}"
        )
    STATE.profile = profile
    STATE.provenance = _provenance(profile)

    if TORCH_THREADS > 0:
        torch.set_num_threads(TORCH_THREADS)

    device = _resolve_device(DEVICE, torch)
    STATE.device = device
    log.info("loading %s on %s", MODEL_PATH, device)
    model = SentenceTransformer(
        MODEL_PATH, device=device, model_kwargs=_model_kwargs(device)
    )

    # EmbeddingGemma activations do not support float16. bfloat16 is fine on
    # CUDA and recent MPS; float32 is the safe fallback.
    if profile.compute_dtype == "bfloat16" and device != "cpu":
        model = model.to(torch.bfloat16)

    STATE.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="encode")
    STATE.model = model
    log.info("module stack: %s", [type(m).__name__ for m in model])

    # If you want to see how the MTEB benchmarks map against prompts...
    # log.info("Prompts:")
    # for k, v in model.prompts.items():
    #     log.info(f"  {k:28} {v!r}")

    if not profile.normalize and any(type(m).__name__ == "Normalize" for m in model):
        log.warning(
            "profile sets normalize=false but the model's module stack ends in "
            "Normalize; output will be unit-norm regardless"
        )
    # Warm up and validate in one step. Fails fast on a dimension mismatch
    # rather than silently indexing a corpus at the wrong width.
    probe = await _encode(["probe"], profile.document)
    got = int(probe.shape[-1])
    if got != profile.dim:
        STATE.pool.shutdown(wait=False)
        raise RuntimeError(
            f"profile {profile.name} declares dim={profile.dim} "
            f"but model produced dim={got}"
        )
    log.info("ready: model=%s dim=%d device=%s", profile.name, got, device)
    log.info("model=%s path=%s", profile.name, MODEL_PATH)
    log.info("device requested=%s actual=%s", DEVICE, _actual_device(model))
    log.info("attention: %s", _attention(model))
    log.info(
        "dtype  profile=%s actual=%s",
        profile.compute_dtype,
        next(model.parameters()).dtype,
    )
    log.info("modules: %s", " -> ".join(type(m).__name__ for m in model))
    log.info("document prompt: %r", profile.document)
    log.info("query prompt:    %r", profile.query_prefix(None))

    try:
        yield
    finally:
        log.info("shutting down")
        if STATE.pool is not None:
            STATE.pool.shutdown(wait=True)


app = FastAPI(title="mbdr", lifespan=lifespan)
app.include_router(chunk_router)  # POST /chunk


class NonFiniteEmbeddings(RuntimeError):
    """The model produced NaN or infinite values, which are never served."""


@app.exception_handler(NonFiniteEmbeddings)
async def _non_finite(request: Request, exc: NonFiniteEmbeddings) -> JSONResponse:
    """A clear 500 for /embed/json and /chunk. /embed has already sent its 200
    by then, so it reports the same message as an error frame instead."""
    log.error("refused non-finite embeddings: %s", exc)
    return JSONResponse(status_code=500, content={"detail": str(exc)})


# --------------------------------------------------------------------------
# Request model
# --------------------------------------------------------------------------


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1)
    kind: Literal["document", "query"] = "document"
    task: str | None = None  # only meaningful when kind == "query"
    dtype: Literal["float32", "float16"] = "float32"  # wire dtype only
    dim: int | None = None  # Matryoshka truncation


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------


def _encode_sync(texts: list[str], prefix: str) -> np.ndarray:
    """Blocking. Runs on the executor thread.

    Manual prefix concatenation rather than encode(prompt=...) so the exact
    string is owned by the profile (mbdr/data/profiles.json) and is
    byte-identical in the eval harness. Equivalent here because EmbeddingGemma's Pooling module has
    include_prompt=True; the conformance test verifies this.

    normalize_embeddings=False on purpose: we normalize after Matryoshka
    truncation, and truncating an already-normalized vector leaves it off the
    unit sphere.

    Raises NonFiniteEmbeddings rather than return a vector with NaN or
    infinity in it: one in an index silently corrupts every search near it.
    """
    model = STATE.model
    assert model is not None
    out = model.encode(
        [prefix + t for t in texts],
        batch_size=ENCODE_BATCH,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    )
    # bfloat16 has no numpy equivalent; ST returns float32 here, but be
    # explicit so a backend change cannot surprise us downstream.
    vectors = np.asarray(out, dtype=np.float32)
    broken = np.flatnonzero(~np.isfinite(vectors).all(axis=1))
    if broken.size:
        raise NonFiniteEmbeddings(
            f"the model returned non-finite values for {broken.size} of "
            f"{len(texts)} texts (the first at index {broken[0]}). On Apple GPUs "
            "this has meant the sdpa attention kernel with padded batches; the "
            "server loads eager attention there, so check /info's attention."
        )
    return vectors


async def _encode(texts: list[str], prefix: str) -> np.ndarray:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(STATE.pool, _encode_sync, texts, prefix)


def _postprocess(
    raw: np.ndarray, dim: int, wire_dtype: str, normalize: bool
) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2:
        arr = arr.reshape(-1, arr.shape[-1])
    if dim < arr.shape[1]:
        arr = arr[:, :dim]
    if normalize:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        np.maximum(norms, 1e-12, out=norms)
        arr = arr / norms
    return np.ascontiguousarray(arr, dtype=np.dtype(wire_dtype))


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------


def _resolve_prefix(profile: ModelProfile, req: EmbedRequest) -> str:
    if req.kind == "document":
        if req.task is not None:
            raise HTTPException(400, "task is only valid for kind='query'")
        return profile.document
    try:
        return profile.query_prefix(req.task)
    except KeyError as exc:
        raise HTTPException(400, str(exc)) from exc


def _resolve_dim(profile: ModelProfile, req: EmbedRequest) -> int:
    if req.dim is None:
        return profile.dim
    if not (0 < req.dim <= profile.dim):
        raise HTTPException(400, f"dim must be in (0, {profile.dim}], got {req.dim}")
    return req.dim


def _error_frame(message: str) -> bytes:
    payload = message.encode("utf-8")[:4096]
    return FRAME_HEADER.pack(0, ERROR_COUNT) + ERROR_LENGTH.pack(len(payload)) + payload


async def _stream(
    req: EmbedRequest, profile: ModelProfile, prefix: str, dim: int
) -> AsyncIterator[bytes]:
    try:
        for i in range(0, len(req.texts), FRAME_ROWS):
            raw = await _encode(req.texts[i : i + FRAME_ROWS], prefix)
            arr = _postprocess(raw, dim, req.dtype, profile.normalize)
            # One await per frame. A slow client blocks here via TCP flow
            # control and the encoder idles -- backpressure without a queue.
            yield FRAME_HEADER.pack(i, arr.shape[0]) + arr.tobytes(order="C")
        yield FRAME_HEADER.pack(len(req.texts), END_COUNT)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        log.exception("embedding failed mid-stream")
        yield _error_frame(f"{type(exc).__name__}: {exc}")


@app.post("/embed")
async def embed(req: EmbedRequest):
    profile = STATE.profile
    if profile is None or STATE.model is None:
        raise HTTPException(503, "model not ready")
    _check_embed_limits(req, max_texts=MAX_TEXTS)

    prefix = _resolve_prefix(profile, req)
    dim = _resolve_dim(profile, req)

    return StreamingResponse(
        _stream(req, profile, prefix, dim),
        media_type=CONTENT_TYPE,
        headers={
            HDR_DIM: str(dim),
            HDR_DTYPE: req.dtype,
            HDR_COUNT: str(len(req.texts)),
            HDR_NORMALIZED: "true" if profile.normalize else "false",
            HDR_MODEL: profile.name,
            HDR_PROMPT: prefix,
        },
    )


@app.post("/embed/json")
async def embed_json(req: EmbedRequest):
    """Debugging and conformance endpoint. Not for bulk ingest."""
    profile = STATE.profile
    if profile is None or STATE.model is None:
        raise HTTPException(503, "model not ready")
    if len(req.texts) > JSON_MAX_TEXTS:
        raise HTTPException(413, f"use /embed for more than {JSON_MAX_TEXTS} texts")
    _check_embed_limits(req, max_texts=JSON_MAX_TEXTS)

    prefix = _resolve_prefix(profile, req)
    dim = _resolve_dim(profile, req)
    arr = _postprocess(
        await _encode(req.texts, prefix), dim, "float32", profile.normalize
    )
    return {
        "model": profile.name,
        "prompt": prefix,
        "dim": dim,
        "normalized": profile.normalize,
        "embeddings": arr.tolist(),
    }


def _check_embed_limits(req: EmbedRequest, max_texts: int) -> None:
    # Module globals read at call time, so a test can patch them.
    check_text_limits(
        req.texts,
        max_texts=max_texts,
        max_text_chars=MAX_TEXT_CHARS,
        max_total_chars=MAX_TOTAL_CHARS,
    )


def _weights_info(record: dict | None) -> dict | None:
    """Where the loaded weights came from, for /info; None if unknown."""
    if record is None:
        return None
    keys = ("model_id", "revision", "commit", "downloaded")
    return {key: record.get(key) for key in keys}


def embed_info() -> dict:
    """The /embed limits, for /info. /embed/json allows at most 512 texts."""
    return {
        "max_texts": MAX_TEXTS,
        "max_text_chars": MAX_TEXT_CHARS,
        "max_total_chars": MAX_TOTAL_CHARS,
    }


@app.get("/health")
async def health():
    if STATE.model is None or STATE.profile is None:
        raise HTTPException(503, "not ready")
    return {"status": "ok", "model": STATE.profile.name}


def _resolve_device(requested: str, torch) -> str:
    """``requested``, or for "auto" the best the machine has: a CUDA GPU,
    then an Apple GPU, then the CPU."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _model_kwargs(device: str) -> dict:
    """How to load the model on ``device``.

    On Apple GPUs (MPS), torch's optimized attention kernel ("sdpa") returns
    NaN for padded rows whenever a batch mixes texts of different lengths --
    even a 4x difference -- in float32 and bfloat16 alike, on torch 2.7.1 and
    2.8.0. The plain "eager" kernel is clean, so MPS gets it. Elsewhere the
    model's default stands: CPU sdpa is clean, and it's what the Linux image
    runs.
    """
    if device.startswith("mps"):
        return {"attn_implementation": "eager"}
    return {}


def _attention(model) -> str:
    """The attention kernel the loaded model actually uses, for /info."""
    try:
        return str(model[0].auto_model.config._attn_implementation)
    except (AttributeError, IndexError, KeyError, TypeError):
        return "unknown"


def _actual_device(model) -> str:
    try:
        return str(next(model.parameters()).device)
    except StopIteration:
        return "unknown"


@app.get("/info")
async def info():
    p = STATE.profile
    if p is None or STATE.model is None:
        raise HTTPException(503, "not ready")
    return {
        "chunk": chunk_info(),
        "embed": embed_info(),
        "weights": _weights_info(STATE.provenance),
        "model": p.name,
        "dim": p.dim,
        "compute_dtype": p.compute_dtype,
        "dtype_actual": str(next(STATE.model.parameters()).dtype),
        "device_requested": DEVICE,
        "device_actual": _actual_device(STATE.model),
        "attention": _attention(STATE.model),
        "normalized": p.normalize,
        "document_prompt": p.document,
        "query_tasks": p.query_tasks,
        "default_query_task": p.default_query_task,
        "frame_rows": FRAME_ROWS,
        "encode_batch": ENCODE_BATCH,
        "modules": [type(m).__name__ for m in STATE.model],
    }
