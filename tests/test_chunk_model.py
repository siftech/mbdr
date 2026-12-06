"""``/chunk`` against the real model: the guarantees a stub can't test.

The stub embedder is deterministic by construction, so batch invariance and
vector equality are trivially true against it. These run the real weights,
where bfloat16 makes them real claims -- and where the spec makes the
batch-invariance test authoritative.

Slow, and skipped unless pointed at a model directory:

    MBDR_TEST_MODEL_PATH=./model poetry run poe test-slow

``MBDR_TEST_DEVICE`` picks the accelerator (default ``cpu``; ``mps`` on a
Mac, ``cuda`` with a GPU).
"""

from __future__ import annotations

import base64
import os

import numpy as np
import pytest

MODEL_PATH = os.environ.get("MBDR_TEST_MODEL_PATH")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not MODEL_PATH, reason="set MBDR_TEST_MODEL_PATH to a model directory"
    ),
]

CATS = (
    "Cats sleep for most of the day, often in warm patches of sunlight. "
    "A cat grooms its fur with a rough tongue covered in tiny hooks. "
    "Kittens learn to hunt by watching their mothers stalk small prey. "
    "Domestic cats were first kept to protect grain stores from mice. "
)
MARKETS = (
    "The central bank raised interest rates by a quarter point on Tuesday. "
    "Bond yields climbed as investors priced in further tightening. "
    "Mortgage lenders said higher rates would slow the housing market. "
    "Analysts expect inflation to ease gradually over the next year. "
)


@pytest.fixture(scope="module")
def client():
    server = pytest.importorskip("mbdr.server")
    from fastapi.testclient import TestClient

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(server, "MODEL_PATH", MODEL_PATH)
        patch.setattr(server, "DEVICE", os.environ.get("MBDR_TEST_DEVICE", "cpu"))
        with TestClient(server.app) as test_client:  # runs the real lifespan
            yield test_client


def chunks_of(client, texts, **body):
    body.setdefault("max_size", 60)
    response = client.post("/chunk", json={"texts": texts, **body})
    assert response.status_code == 200, response.text
    return response.json()


def test_breaks_at_the_topic_shift(client):
    text = CATS + MARKETS
    entry = chunks_of(client, [text])["texts"][0]
    starts = [chunk["start"] for chunk in entry["chunks"]]
    assert text.index("The central bank") in starts


def test_a_text_chunks_identically_alone_and_among_a_hundred(client):
    # The authoritative determinism test. A long text, so there are many near
    # ties for batch composition to flip if invariance weren't by construction.
    text = (CATS + MARKETS) * 4
    alone = chunks_of(client, [text], max_size=80)["texts"][0]["chunks"]

    crowd = [
        (MARKETS if index % 2 else CATS) * (index % 5 + 1) + f" Note {index}."
        for index in range(100)
    ]
    for position in (0, 50, 99):
        batch = list(crowd)
        batch.insert(position, text)
        among = chunks_of(client, batch, max_size=80)["texts"][position]["chunks"]
        assert among == alone, f"chunks differ with the text at position {position}"


def test_chunk_vectors_match_embed_within_its_tolerance(client):
    text = CATS + MARKETS
    reply = chunks_of(client, [text], include=["chunk_vectors"])
    vectors = reply["vectors"]
    entry = reply["texts"][0]
    rows = np.frombuffer(base64.b64decode(entry["chunk_vectors"]), "<f4").reshape(
        -1, vectors["dim"]
    )
    chunk_texts = [text[chunk["start"] : chunk["end"]] for chunk in entry["chunks"]]

    embedded = client.post(
        "/embed/json", json={"texts": chunk_texts, "kind": "document"}
    ).json()["embeddings"]
    expected = np.asarray(embedded, dtype=np.float32)
    # Different batches in bfloat16 differ slightly; the conformance test's
    # bar for /embed itself is a cosine of at least 0.9995.
    cosines = np.sum(rows * expected, axis=1)
    assert np.all(cosines >= 0.9995), cosines


def test_a_text_near_the_limit_chunks_identically_alone_and_among_others(client):
    # Per the spec, a long text's sentences may be micro-batched, but only
    # among themselves. The slowest test here -- it embeds every sentence of a
    # ~480,000-character text twice; expect minutes on a CPU.
    pieces, length, index = [], 0, 0
    while length < 480_000:
        pieces.append((CATS if index % 2 else MARKETS) + f"Section {index}. ")
        length += len(pieces[-1])
        index += 1
    long_text = "".join(pieces).strip()
    body = {"max_size": 3_000, "size_unit": "characters"}

    alone = chunks_of(client, [long_text], **body)["texts"][0]["chunks"]
    batch = [CATS * 3, long_text, MARKETS * 5]
    among = chunks_of(client, batch, **body)["texts"][1]["chunks"]
    assert among == alone
