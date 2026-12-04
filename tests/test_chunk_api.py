"""``POST /chunk`` against a fake model: request handling, the reply format,
limits, and the vector encoding.

No weights needed, but the server's dependencies are (FastAPI, and httpx for
the test client): ``poetry install -E server --with dev``. Skipped otherwise.
"""

from __future__ import annotations

import base64
import dataclasses
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

server = pytest.importorskip("mbdr.server")
TestClient = pytest.importorskip("fastapi.testclient").TestClient

from mbdr import chunk_api
from mbdr.abbreviations import DEFAULT
from mbdr.chunker import CHUNKER_VERSION
from mbdr.protocol import ERROR_COUNT, FRAME_HEADER

from support import FakeModel

PROFILE = "embeddinggemma-300m"

LONG_TEXT = " ".join(
    [f"The cat number {index} grooms its soft fur near the bed." for index in range(6)]
    + [f"The bank raised rates on loan {index} this quarter." for index in range(6)]
)


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    pool = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(server.STATE, "model", fake)
    monkeypatch.setattr(server.STATE, "profile", server.PROFILES[PROFILE])
    monkeypatch.setattr(server.STATE, "pool", pool)
    yield fake
    pool.shutdown(wait=True)


@pytest.fixture
def client(model):
    # Deliberately not entered as a context manager: that would run the
    # lifespan and load real weights. The fake model is installed instead.
    return TestClient(server.app)


def post_chunk(client, **body):
    body.setdefault("max_size", 120)
    body.setdefault("size_unit", "characters")
    return client.post("/chunk", json=body)


def decode(value: str, dtype: str, dim: int) -> np.ndarray:
    little_endian = {"float32": "<f4", "float16": "<f2"}[dtype]
    return np.frombuffer(base64.b64decode(value), little_endian).reshape(-1, dim)


# --------------------------------------------------------------------------
# The reply
# --------------------------------------------------------------------------


def test_reply_records_every_option_as_applied(client):
    reply = post_chunk(client, texts=[LONG_TEXT], max_size=200).json()
    assert reply["chunker"] == {
        "name": "cosine",
        "version": f"{CHUNKER_VERSION}+abbr.{DEFAULT.digest}",
        "max_size": 200,
        "min_size": 50,  # default: a quarter of max_size, filled in
        "fill_margin": 0.05,  # default, filled in
        "size_unit": "characters",
        "sentence_task": "sentence_similarity",
        "similarity_decimals": 3,
        "atomic_single_quotes": False,
        "extra_abbreviations": [],
        "compute_dtype": server.PROFILES[PROFILE].compute_dtype,
    }
    assert reply["model"] == PROFILE
    assert "vectors" not in reply  # only when chunk_vectors was asked for


def test_one_entry_per_text_in_order(client):
    texts = ["Short one.", LONG_TEXT, "", "Another short one."]
    reply = post_chunk(client, texts=texts).json()
    assert len(reply["texts"]) == len(texts)
    for text, entry in zip(texts, reply["texts"], strict=True):
        assert "".join(
            text[chunk["start"] : chunk["end"]] for chunk in entry["chunks"]
        ).replace(" ", "") == text.replace(" ", "")


def test_chunk_entries_omit_broken_quote_unless_true(client):
    reply = post_chunk(client, texts=[LONG_TEXT]).json()
    for chunk in reply["texts"][0]["chunks"]:
        assert set(chunk) == {"start", "end", "size"}


def test_sentences_only_when_included(client):
    without = post_chunk(client, texts=[LONG_TEXT]).json()
    assert "sentences" not in without["texts"][0]
    with_sentences = post_chunk(client, texts=[LONG_TEXT], include=["sentences"]).json()
    sentences = with_sentences["texts"][0]["sentences"]
    assert len(sentences) == 12
    assert all(LONG_TEXT[start:end].endswith(".") for start, end in sentences)


def test_languages_are_reported_back_and_scripts_detected(client):
    texts = ["Hello there.", "今天天气很好。", "Привет."]
    reply = post_chunk(client, texts=texts, languages=["en", None, "rus"]).json()
    assert [entry["language"] for entry in reply["texts"]] == ["en", None, "rus"]
    assert [entry["script"] for entry in reply["texts"]] == ["Latn", "Hani", "Cyrl"]


def test_thai_is_marked_unsegmented(client):
    thai = "ประเทศไทยมีประชากรมากกว่าหกสิบล้านคน " * 6
    reply = post_chunk(client, texts=[thai], max_size=60).json()
    assert reply["texts"][0]["unsegmented"] is True
    assert "unsegmented" not in post_chunk(client, texts=["Hi."]).json()["texts"][0]


# --------------------------------------------------------------------------
# Chunk vectors
# --------------------------------------------------------------------------


def test_chunk_vectors_are_exactly_what_embed_returns(client):
    reply = post_chunk(client, texts=[LONG_TEXT], include=["chunk_vectors"]).json()
    vectors = reply["vectors"]
    assert vectors["dtype"] == "float32"
    assert vectors["kind"] == "document"
    assert vectors["normalized"] is True

    entry = reply["texts"][0]
    rows = decode(entry["chunk_vectors"], vectors["dtype"], vectors["dim"])
    chunk_texts = [LONG_TEXT[c["start"] : c["end"]] for c in entry["chunks"]]
    assert rows.shape == (len(chunk_texts), vectors["dim"])

    expected = client.post(
        "/embed/json", json={"texts": chunk_texts, "kind": "document"}
    ).json()["embeddings"]
    np.testing.assert_allclose(rows, np.asarray(expected), atol=1e-6)


def test_vectors_honor_dtype_dim_and_kind(client):
    reply = post_chunk(
        client,
        texts=[LONG_TEXT],
        include=["chunk_vectors"],
        dtype="float16",
        dim=256,
        kind="query",
        task="search_result",
    ).json()
    vectors = reply["vectors"]
    assert (vectors["dtype"], vectors["dim"], vectors["kind"]) == (
        "float16",
        256,
        "query",
    )
    assert vectors["prompt"] == "task: search result | query: "
    rows = decode(reply["texts"][0]["chunk_vectors"], "float16", 256)
    np.testing.assert_allclose(
        np.linalg.norm(rows.astype(np.float32), axis=1), 1.0, atol=1e-2
    )


def test_texts_without_chunks_get_an_empty_vector_string(client):
    reply = post_chunk(client, texts=["", "  "], include=["chunk_vectors"]).json()
    for entry in reply["texts"]:
        assert entry["chunks"] == []
        assert entry["chunk_vectors"] == ""
        assert decode("", "float32", reply["vectors"]["dim"]).shape[0] == 0


# --------------------------------------------------------------------------
# Determinism and batching
# --------------------------------------------------------------------------


def test_a_text_chunks_the_same_alone_and_in_a_crowd(client):
    alone = post_chunk(client, texts=[LONG_TEXT]).json()["texts"][0]["chunks"]
    crowd = [
        f"Filler text {index} about nothing much." * (index % 7 + 1)
        for index in range(100)
    ]
    crowd.insert(37, LONG_TEXT)
    among = post_chunk(client, texts=crowd).json()["texts"][37]["chunks"]
    assert among == alone


def test_short_texts_never_touch_the_model(client, model):
    post_chunk(client, texts=["Short one.", "Short two.", "Short three."])
    assert model.encode_calls == []


def test_each_long_text_is_its_own_encoder_batch(client, model):
    post_chunk(client, texts=[LONG_TEXT, LONG_TEXT.upper()])
    assert len(model.encode_calls) == 2
    prefix = server.PROFILES[PROFILE].query_tasks["sentence_similarity"]
    for call in model.encode_calls:
        assert all(text.startswith(prefix) for text in call)


def test_token_sizes_come_from_the_model_tokenizer(client):
    reply = post_chunk(
        client, texts=[LONG_TEXT], max_size=40, size_unit="tokens"
    ).json()
    for chunk in reply["texts"][0]["chunks"]:
        assert chunk["size"] == len(LONG_TEXT[chunk["start"] : chunk["end"]].split())
        assert chunk["size"] <= 40


# --------------------------------------------------------------------------
# Validation and limits
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"languages": ["en", "fr"]}, 400),  # one text, two languages
        ({"min_size": 500}, 400),  # over max_size
        ({"max_size": 0}, 422),
        ({"include": ["everything"]}, 422),
        ({"size_unit": "bytes"}, 422),
        ({"include": ["chunk_vectors"], "task": "search_result"}, 400),
        ({"include": ["chunk_vectors"], "dim": 4096}, 400),
        ({"size_unit": "tokens", "max_size": 10**6}, 400),  # over the model limit
    ],
)
def test_bad_requests_are_rejected(client, body, status):
    assert post_chunk(client, texts=[LONG_TEXT], **body).status_code == status


def test_limits_are_enforced(client, monkeypatch):
    monkeypatch.setattr(chunk_api, "MAX_TEXT_CHARS", 20)
    assert post_chunk(client, texts=[LONG_TEXT]).status_code == 413
    monkeypatch.setattr(chunk_api, "MAX_TEXT_CHARS", 10**9)
    monkeypatch.setattr(chunk_api, "MAX_TOTAL_CHARS", len(LONG_TEXT) + 1)
    assert post_chunk(client, texts=[LONG_TEXT, LONG_TEXT]).status_code == 413
    monkeypatch.setattr(chunk_api, "MAX_TOTAL_CHARS", 10**9)
    monkeypatch.setattr(chunk_api, "MAX_TEXTS", 2)
    assert post_chunk(client, texts=["a", "b", "c"]).status_code == 413


def test_limits_are_published_in_info(client):
    info = client.get("/info").json()["chunk"]
    assert info["name"] == "cosine"
    assert info["version"] == chunk_api.reported_version()
    assert info["abbreviations"] == len(DEFAULT.entries)
    for key in ("max_texts", "max_text_chars", "max_total_chars"):
        assert isinstance(info[key], int)


def test_profile_without_a_sentence_task_cannot_chunk(client, monkeypatch):
    profile = server.PROFILES[PROFILE]
    tasks = {
        name: prompt
        for name, prompt in profile.query_tasks.items()
        if name != "sentence_similarity"
    }
    monkeypatch.setattr(
        server.STATE, "profile", dataclasses.replace(profile, query_tasks=tasks)
    )
    assert post_chunk(client, texts=[LONG_TEXT]).status_code == 501


# --------------------------------------------------------------------------
# Abbreviations and the version
# --------------------------------------------------------------------------


def test_reply_and_info_report_the_same_version(client):
    reply = post_chunk(client, texts=["Hi."]).json()
    assert reply["chunker"]["version"] == client.get("/info").json()["chunk"]["version"]


def test_editing_the_list_changes_the_version(client, monkeypatch):
    before = post_chunk(client, texts=["Hi."]).json()["chunker"]["version"]
    edited = chunk_api.abbreviations.AbbreviationList(
        DEFAULT.entries | {"Cmdr"}, "0edited0"
    )
    monkeypatch.setattr(chunk_api.abbreviations, "DEFAULT", edited)
    after = post_chunk(client, texts=["Hi."]).json()["chunker"]["version"]
    assert before != after
    assert after.endswith("+abbr.0edited0")


def test_extra_abbreviations_are_echoed_normalized_and_sorted(client):
    reply = post_chunk(
        client, texts=["Hi."], extra_abbreviations=["Sgt.", "Cmdr", "Cmdr."]
    ).json()
    assert reply["chunker"]["extra_abbreviations"] == ["Cmdr", "Sgt"]


def test_extra_abbreviations_change_splitting_for_that_request_only(client):
    text = "Ask Cmdr. Ruiz about it. Then leave."
    body = {"texts": [text], "include": ["sentences"]}
    plain = post_chunk(client, **body).json()["texts"][0]["sentences"]
    added = post_chunk(client, extra_abbreviations=["Cmdr"], **body).json()
    after = post_chunk(client, **body).json()["texts"][0]["sentences"]
    assert len(plain) == 3
    assert len(added["texts"][0]["sentences"]) == 2
    assert after == plain  # nothing leaked into the next request


def test_extra_entries_may_end_in_any_mark_and_span_words(client):
    text = "They own Who Is It? Records now. Fine."
    body = {"texts": [text], "include": ["sentences"]}
    plain = post_chunk(client, **body).json()
    added = post_chunk(client, extra_abbreviations=["Who  Is It?"], **body).json()
    assert len(plain["texts"][0]["sentences"]) == 3
    assert len(added["texts"][0]["sentences"]) == 2
    assert added["chunker"]["extra_abbreviations"] == ["Who Is It?"]


@pytest.mark.parametrize(
    "extra",
    [["Yahoo!!"], ["B52"], ["co-op"], ["A" * 40], ["Ab"] * 1001],
)
def test_bad_extra_abbreviations_are_rejected(client, extra):
    response = post_chunk(client, texts=["Hi."], extra_abbreviations=extra)
    assert response.status_code == 400
    assert "extra_abbreviations" in response.json()["detail"]


# --------------------------------------------------------------------------
# fill_margin, languages, limits, long texts
# --------------------------------------------------------------------------


def test_fill_margin_is_reported_as_applied(client):
    for sent, applied in ((None, 0.05), (0, 0.0), (0.2, 0.2), (0.0504, 0.05)):
        body = {} if sent is None else {"fill_margin": sent}
        reply = post_chunk(client, texts=["Hi."], **body).json()
        assert reply["chunker"]["fill_margin"] == applied


def test_each_texts_language_reaches_its_own_chunking(client):
    text = "Der 1. FC Köln gewann heute. Danach feierten sie lange."
    reply = post_chunk(
        client,
        texts=[text, text, text],
        languages=["de-AT", None, "en"],
        include=["sentences"],
    ).json()
    counts = [len(entry["sentences"]) for entry in reply["texts"]]
    assert counts == [2, 3, 3]  # only the German entry keeps "1. FC" together
    assert reply["texts"][0]["language"] == "de-AT"  # echoed as given


def test_default_limits_are_the_specs(client):
    if any("_CHUNK_MAX_" in name for name in os.environ):
        pytest.skip("limits overridden by the environment")
    info = client.get("/info").json()["chunk"]
    assert info["max_text_chars"] == 500_000
    assert info["max_total_chars"] == 2_000_000


def test_a_text_near_the_limit_chunks_identically_alone_and_with_others(client, model):
    sentence = "Paragraph {} weighs the evidence for rates on loan {}."
    pieces, length, index = [], 0, 0
    while length < 480_000:  # just under the 500,000 limit
        pieces.append(sentence.format(index, index % 97))
        length += len(pieces[-1]) + 1
        index += 1
    long_text = " ".join(pieces)
    assert 470_000 < len(long_text) <= chunk_api.MAX_TEXT_CHARS
    others = [f"Grüne Wiese {index} unter blauem Himmel." * 40 for index in range(8)]

    body = {"max_size": 2_000, "size_unit": "characters"}
    alone = post_chunk(client, texts=[long_text], **body).json()["texts"][0]
    model.encode_calls.clear()
    crowd = post_chunk(client, texts=[*others[:4], long_text, *others[4:]], **body)
    assert crowd.json()["texts"][4]["chunks"] == alone["chunks"]

    # Micro-batches never mix texts: every encoder call drew from one text.
    prefix = server.PROFILES[PROFILE].query_tasks["sentence_similarity"]
    texts = [*others, long_text]
    for call in model.encode_calls:
        units = [unit[len(prefix) :] for unit in call]
        sources = {index for index, text in enumerate(texts) if units[0] in text}
        assert all(unit in texts[index] for index in sources for unit in units)


# --------------------------------------------------------------------------
# Non-finite vectors: refused, never served
# --------------------------------------------------------------------------


def poison(model, monkeypatch, marker="POISON"):
    """Make the fake model return NaN for any text containing ``marker``,
    as torch 2.7.1 did on Apple GPUs for padded rows."""
    real_encode = model.encode

    def encode(sentences, **options):
        vectors = np.array(real_encode(sentences, **options), dtype=np.float32)
        for index, sentence in enumerate(sentences):
            if marker in sentence:
                vectors[index] = np.nan
        return vectors

    monkeypatch.setattr(model, "encode", encode)


def test_embed_json_refuses_non_finite_vectors(client, model, monkeypatch):
    poison(model, monkeypatch)
    body = {"texts": ["A fine text.", "A POISON text."], "kind": "document"}
    response = client.post("/embed/json", json=body)
    assert response.status_code == 500
    assert "non-finite values for 1 of 2 texts" in response.json()["detail"]


def test_embed_reports_non_finite_vectors_as_an_error_frame(client, model, monkeypatch):
    poison(model, monkeypatch)
    body = {"texts": ["A fine text.", "A POISON text."], "kind": "document"}
    content = client.post("/embed", json=body).content
    # The 200 is already sent when encoding fails, so the stream ends with the
    # protocol's error frame instead of any vector.
    error = FRAME_HEADER.pack(0, ERROR_COUNT)
    assert error in content
    assert b"non-finite values" in content[content.index(error) :]


def test_chunk_refuses_non_finite_sentence_vectors(client, model, monkeypatch):
    poison(model, monkeypatch)
    response = post_chunk(client, texts=[LONG_TEXT + " A POISON sentence ends it."])
    assert response.status_code == 500
    assert "non-finite" in response.json()["detail"]


def test_chunk_never_embeds_a_short_text_so_cannot_fail_on_one(
    client, model, monkeypatch
):
    poison(model, monkeypatch)
    assert post_chunk(client, texts=["A POISON post."]).status_code == 200


# --------------------------------------------------------------------------
# Attention kernel by device
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("device", "kwargs"),
    [
        ("mps", {"attn_implementation": "eager"}),  # sdpa NaNs padded rows here
        ("mps:0", {"attn_implementation": "eager"}),
        ("cpu", {}),  # the model's default: sdpa, clean on CPU
        ("cuda", {}),
        ("cuda:0", {}),
    ],
)
def test_apple_gpus_load_eager_attention_and_others_the_default(device, kwargs):
    assert server._model_kwargs(device) == kwargs


def test_info_reports_the_attention_kernel(client, model, monkeypatch):
    # The fake model has no transformer inside, so the kernel is unknown...
    assert client.get("/info").json()["attention"] == "unknown"

    # ...and a real one's is read from its config.
    class Config:
        _attn_implementation = "eager"

    class Transformer:
        auto_model = type("AutoModel", (), {"config": Config()})()

    class Loaded(type(model)):
        def __getitem__(self, index):
            return [Transformer()][index]

    monkeypatch.setattr(server.STATE, "model", Loaded())
    assert client.get("/info").json()["attention"] == "eager"


def test_not_ready_without_a_model(client, monkeypatch):
    monkeypatch.setattr(server.STATE, "model", None)
    assert post_chunk(client, texts=["Hi."]).status_code == 503


# --------------------------------------------------------------------------
# /embed limits
# --------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/embed", "/embed/json"])
def test_embed_limits_text_length_and_request_size(client, monkeypatch, path):
    # Length, not just count: the model reads only the start of a text, but
    # the server would receive and tokenize all of it.
    monkeypatch.setattr(server, "MAX_TEXT_CHARS", 10)
    response = client.post(path, json={"texts": ["short", "much too long"]})
    assert response.status_code == 413
    assert "texts[1] has 13 characters; the limit is 10" in response.json()["detail"]

    monkeypatch.setattr(server, "MAX_TEXT_CHARS", 10**9)
    monkeypatch.setattr(server, "MAX_TOTAL_CHARS", 9)
    response = client.post(path, json={"texts": ["five5", "five5"]})
    assert response.status_code == 413
    assert "10 characters in this request" in response.json()["detail"]

    monkeypatch.setattr(server, "MAX_TOTAL_CHARS", 10)
    assert client.post(path, json={"texts": ["five5", "five5"]}).status_code == 200


def test_embed_limits_text_count(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_TEXTS", 2)
    assert client.post("/embed", json={"texts": ["a", "b", "c"]}).status_code == 413
    texts = ["a"] * (server.JSON_MAX_TEXTS + 1)
    response = client.post("/embed/json", json={"texts": texts})
    assert response.status_code == 413
    assert "use /embed" in response.json()["detail"]


def test_embed_limits_are_published_in_info(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_TEXT_CHARS", 1234)
    info = client.get("/info").json()["embed"]
    assert info == {
        "max_texts": server.MAX_TEXTS,
        "max_text_chars": 1234,
        "max_total_chars": server.MAX_TOTAL_CHARS,
    }


def test_default_embed_limits_fit_embed_corpus_at_full_model_length():
    # embed_corpus sends request_rows texts per request. At the model's full
    # input, about 5 characters a token, the default total must still admit
    # them, or bulk ingest of long chunks would start failing with 413.
    import inspect

    from mbdr.client import embed_corpus

    rows = inspect.signature(embed_corpus).parameters["request_rows"].default
    full_text = server.PROFILES[PROFILE].max_tokens * 5
    assert rows <= server.MAX_TEXTS
    assert full_text <= server.MAX_TEXT_CHARS
    assert rows * full_text <= server.MAX_TOTAL_CHARS


# --------------------------------------------------------------------------
# mbdr.client.chunk, through the test client
# --------------------------------------------------------------------------


class ThroughTestClient:
    """A requests-like session that sends to the app in this process."""

    def __init__(self, client) -> None:
        self.client = client
        self.sent: list[dict] = []

    def post(self, url, json, timeout):
        self.sent.append(json)
        return self.client.post("/" + url.split("/", 3)[3], json=json)


def test_client_chunk_returns_the_reply_with_vectors_as_arrays(client):
    from mbdr.client import chunk

    session = ThroughTestClient(client)
    reply = chunk(
        [LONG_TEXT],
        max_size=120,
        size_unit="characters",
        include=["chunk_vectors"],
        session=session,
    )
    direct = post_chunk(client, texts=[LONG_TEXT], include=["chunk_vectors"]).json()
    entry, direct_entry = reply["texts"][0], direct["texts"][0]
    assert entry["chunks"] == direct_entry["chunks"]
    vectors = entry["chunk_vectors"]
    assert isinstance(vectors, np.ndarray) and vectors.flags.writeable
    assert vectors.shape == (len(entry["chunks"]), reply["vectors"]["dim"])
    np.testing.assert_array_equal(
        vectors, decode(direct_entry["chunk_vectors"], "float32", vectors.shape[1])
    )
    # Only what was chosen is sent; the rest is the server's default.
    assert session.sent == [
        {
            "texts": [LONG_TEXT],
            "max_size": 120,
            "size_unit": "characters",
            "include": ["chunk_vectors"],
            "kind": "document",
            "dtype": "float32",
        }
    ]


def test_client_chunk_without_vectors_leaves_the_reply_as_is(client):
    from mbdr.client import chunk

    session = ThroughTestClient(client)
    reply = chunk(
        [LONG_TEXT, "Short."],
        max_size=120,
        size_unit="characters",
        languages=["en", None],
        extra_abbreviations=["Cmdr"],
        session=session,
    )
    assert (
        reply
        == post_chunk(
            client,
            texts=[LONG_TEXT, "Short."],
            languages=["en", None],
            extra_abbreviations=["Cmdr"],
        ).json()
    )
    assert "kind" not in session.sent[0]


def test_client_chunk_errors_carry_the_status_and_reason(client, monkeypatch):
    from mbdr.client import ChunkError, chunk

    monkeypatch.setattr(chunk_api, "MAX_TEXTS", 1)
    with pytest.raises(ChunkError, match="at most 1 texts per request") as raised:
        chunk(["a", "b"], max_size=50, session=ThroughTestClient(client))
    assert raised.value.status == 413


# --------------------------------------------------------------------------
# MBDR_DEVICE=auto
# --------------------------------------------------------------------------


def fake_torch(cuda: bool, mps: bool | None):
    from types import SimpleNamespace

    backends = SimpleNamespace()
    if mps is not None:
        backends.mps = SimpleNamespace(is_available=lambda: mps)
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda), backends=backends
    )


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, True, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
        (False, None, "cpu"),  # a torch without MPS support at all
    ],
)
def test_auto_picks_the_best_device_the_machine_has(cuda, mps, expected):
    assert server._resolve_device("auto", fake_torch(cuda, mps)) == expected


def test_a_named_device_is_used_as_named():
    torch = fake_torch(cuda=True, mps=True)
    assert server._resolve_device("cuda:1", torch) == "cuda:1"
    assert server._resolve_device("cpu", torch) == "cpu"
