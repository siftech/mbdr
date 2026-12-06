"""``mbdr download``, against stand-ins for huggingface_hub and
sentence-transformers: what's checked, what's kept, and what's said when
something goes wrong. No network and no weights.

The stand-ins model just enough: a hub that knows each repo's commit and
whether it's gated, and a SentenceTransformer whose saved copy reloads with
the same module stack, input length, and vectors, configured per test.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from mbdr import cli, download
from mbdr.config import PROFILES, ProfileError, _parse_profile
from mbdr.download import DownloadError

GEMMA = PROFILES["embeddinggemma-300m"]
COMMIT = "57c266a740f537b4dc058e1b0cda161fd15afa75"
BRANCH_HEAD = "0123456789abcdef0123456789abcdef01234567"
SAVED_MARKER = "fake-model.json"


# --------------------------------------------------------------------------
# Stand-ins
# --------------------------------------------------------------------------


class GatedRepoError(Exception):
    """Named like huggingface_hub's: download.py recognizes errors by name."""


class RevisionNotFoundError(Exception):
    pass


class RepositoryNotFoundError(Exception):
    pass


@dataclasses.dataclass
class Weights:
    """What a fake model is: its module stack, input length, and vectors."""

    modules: tuple[str, ...] = GEMMA.modules
    max_seq_length: int = 2048
    dim: int = 768
    vectors: str = "good"  # or "nan", "zero", "same"


class FakeModel:
    def __init__(self, weights: Weights) -> None:
        self.weights = weights
        self.max_seq_length = weights.max_seq_length
        # Instances of classes named like the real modules: check_model reads
        # type(module).__name__.
        self._modules = [type(name, (), {})() for name in weights.modules]

    def __iter__(self):
        return iter(self._modules)

    def encode(self, texts, **_options):
        rows = len(texts)
        if self.weights.vectors == "nan":
            return np.full((rows, self.weights.dim), np.nan, dtype=np.float32)
        if self.weights.vectors == "zero":
            return np.zeros((rows, self.weights.dim), dtype=np.float32)
        if self.weights.vectors == "same":
            return np.ones((rows, self.weights.dim), dtype=np.float32)
        generator = np.random.default_rng(0)
        return generator.standard_normal((rows, self.weights.dim)).astype(np.float32)

    def save(self, path: str) -> None:
        Path(path, SAVED_MARKER).write_text(
            json.dumps(dataclasses.asdict(self.weights)), encoding="utf-8"
        )


class Hub:
    """Stands in for huggingface_hub and records what was asked of it."""

    def __init__(self) -> None:
        self.weights = Weights()
        self.gated = True
        self.token: str | None = "hf_saved"
        self.info_error: Exception | None = None
        self.load_error: Exception | None = None
        self.loads: list[tuple[str, str | None]] = []

    def modules(self) -> tuple[types.ModuleType, types.ModuleType]:
        hub = self

        class HfApi:
            def model_info(self, model_id, revision=None):
                if hub.info_error is not None:
                    raise hub.info_error
                sha = revision if len(revision or "") == 40 else BRANCH_HEAD
                return types.SimpleNamespace(sha=sha, gated=hub.gated and "manual")

        def sentence_transformer(name_or_path, revision=None, device=None):
            hub.loads.append((name_or_path, revision))
            saved = Path(name_or_path, SAVED_MARKER)
            if saved.is_file():
                return FakeModel(Weights(**json.loads(saved.read_text("utf-8"))))
            if hub.load_error is not None:
                raise hub.load_error
            return FakeModel(hub.weights)

        hub_module = types.ModuleType("huggingface_hub")
        hub_module.HfApi = HfApi
        hub_module.get_token = lambda: hub.token
        st_module = types.ModuleType("sentence_transformers")
        st_module.SentenceTransformer = sentence_transformer
        st_module.__version__ = "5.1.0"
        return hub_module, st_module


@pytest.fixture
def hub(monkeypatch):
    fake = Hub()
    hub_module, st_module = fake.modules()
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub_module)
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_module)
    for name in ("HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    return fake


def fetch(tmp_path, profile=GEMMA, **options):
    """Download quietly into tmp_path/model; returns (record, messages)."""
    messages: list[str] = []
    record = download.download(
        profile, tmp_path / "model", report=messages.append, **options
    )
    return record, messages


def leftovers(tmp_path) -> list[str]:
    """Anything but the destination: staging or retired directories."""
    return sorted(path.name for path in tmp_path.iterdir() if path.name != "model")


# --------------------------------------------------------------------------
# A good download
# --------------------------------------------------------------------------


def test_a_pinned_profile_downloads_its_commit_and_records_it(hub, tmp_path):
    record, messages = fetch(tmp_path)
    assert hub.loads[0] == ("google/embeddinggemma-300m", COMMIT)
    # The check loads the saved directory, which is what the server loads,
    # before it's renamed into place.
    assert Path(hub.loads[1][0]).name.startswith(".model.partial-")
    assert record["model_id"] == "google/embeddinggemma-300m"
    assert record["revision"] == record["commit"] == COMMIT
    assert record["profile"] == "embeddinggemma-300m"
    assert record["checked"] == {
        "modules": list(GEMMA.modules),
        "dim": 768,
        "max_seq_length": 2048,
    }
    on_disk = download.read_provenance(tmp_path / "model")
    assert on_disk == record
    assert (tmp_path / "model" / SAVED_MARKER).is_file()
    assert leftovers(tmp_path) == []
    assert not any("isn't pinned" in message for message in messages)


def test_an_unpinned_revision_resolves_to_a_commit_and_says_so(hub, tmp_path):
    record, messages = fetch(tmp_path, revision="main")
    assert record["revision"] == "main"
    assert record["commit"] == BRANCH_HEAD
    assert hub.loads[0] == ("google/embeddinggemma-300m", BRANCH_HEAD)
    assert any("isn't pinned" in message for message in messages)


def test_a_model_without_a_modules_list_skips_only_that_check(hub, tmp_path):
    profile = dataclasses.replace(GEMMA, modules=None)
    hub.weights = Weights(modules=("Transformer", "Pooling"))
    record, _ = fetch(tmp_path, profile)
    assert record["checked"]["modules"] == ["Transformer", "Pooling"]


# --------------------------------------------------------------------------
# Checks: a model that doesn't match its profile is never kept
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("weights", "complaint"),
    [
        (
            Weights(modules=("Transformer", "Pooling", "Normalize")),
            "its module stack is Transformer -> Pooling -> Normalize, but the "
            "profile lists Transformer -> Pooling -> Dense -> Dense -> Normalize",
        ),
        (Weights(dim=1024), "its vectors have 1024 dimensions, not the profile's 768"),
        (Weights(max_seq_length=512), "it reads at most 512 tokens"),
        (Weights(vectors="nan"), "non-finite values"),
        (Weights(vectors="zero"), "an all-zero vector"),
        (Weights(vectors="same"), "two different texts the same vector"),
    ],
)
def test_a_mismatch_is_named_and_nothing_is_kept(hub, tmp_path, weights, complaint):
    hub.weights = weights
    with pytest.raises(DownloadError, match="wasn't kept") as raised:
        fetch(tmp_path)
    assert complaint in str(raised.value)
    assert not (tmp_path / "model").exists()
    assert leftovers(tmp_path) == []


def test_every_mismatch_is_reported_at_once(hub, tmp_path):
    # Reporting the model's real values is how a new profile gets filled in.
    hub.weights = Weights(modules=("Transformer",), dim=384, max_seq_length=256)
    with pytest.raises(DownloadError) as raised:
        fetch(tmp_path)
    message = str(raised.value)
    assert "module stack is Transformer," in message
    assert "384 dimensions" in message
    assert "at most 256 tokens" in message


# --------------------------------------------------------------------------
# The destination
# --------------------------------------------------------------------------


def test_an_existing_model_is_kept_without_force(hub, tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "weights").write_text("mine")
    with pytest.raises(DownloadError, match="--force"):
        fetch(tmp_path)
    assert (tmp_path / "model" / "weights").read_text() == "mine"
    assert hub.loads == []  # refused before downloading anything


def test_force_replaces_only_once_the_new_one_passes(hub, tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "weights").write_text("mine")

    hub.weights = Weights(dim=1024)
    with pytest.raises(DownloadError):
        fetch(tmp_path, force=True)
    assert (tmp_path / "model" / "weights").read_text() == "mine"

    hub.weights = Weights()
    fetch(tmp_path, force=True)
    assert not (tmp_path / "model" / "weights").exists()
    assert (tmp_path / "model" / download.PROVENANCE_FILE).is_file()
    assert leftovers(tmp_path) == []


def test_an_empty_destination_is_fine(hub, tmp_path):
    (tmp_path / "model").mkdir()
    fetch(tmp_path)
    assert (tmp_path / "model" / SAVED_MARKER).is_file()


# --------------------------------------------------------------------------
# Failures people hit, explained
# --------------------------------------------------------------------------


def test_a_gated_model_without_a_token_stops_before_downloading(hub, tmp_path):
    hub.token = None
    with pytest.raises(DownloadError) as raised:
        fetch(tmp_path)
    message = str(raised.value)
    assert "gated model and no Hugging Face token found" in message
    assert "https://huggingface.co/google/embeddinggemma-300m" in message
    assert "HF_TOKEN" in message and "hf auth login" in message
    assert hub.loads == []


def test_hf_token_counts_as_a_token(hub, tmp_path, monkeypatch):
    hub.token = None
    monkeypatch.setenv("HF_TOKEN", "hf_from_the_environment")
    fetch(tmp_path)


def test_terms_not_accepted_is_explained_even_wrapped(hub, tmp_path):
    # transformers wraps huggingface_hub's GatedRepoError in an OSError.
    try:
        try:
            raise GatedRepoError("403 Client Error")
        except GatedRepoError as inner:
            raise OSError("You are trying to access a gated repo.") from inner
    except OSError as wrapped:
        hub.load_error = wrapped
    with pytest.raises(DownloadError, match="Hugging Face refused access"):
        fetch(tmp_path)
    assert leftovers(tmp_path) == []


@pytest.mark.parametrize(
    ("error", "complaint"),
    [
        (GatedRepoError("403 Client Error"), "Hugging Face refused access"),
        (RevisionNotFoundError("404"), "has no revision"),
        (RepositoryNotFoundError("404"), "has no model 'google/embeddinggemma-300m'"),
        (ConnectionError("no route to host"), "couldn't reach Hugging Face"),
    ],
)
def test_lookup_failures_are_explained(hub, tmp_path, error, complaint):
    hub.info_error = error
    with pytest.raises(DownloadError, match=complaint):
        fetch(tmp_path)


def test_anything_else_is_raised_unchanged(hub, tmp_path):
    hub.load_error = KeyError("gemma3_text")
    with pytest.raises(KeyError) as raised:
        fetch(tmp_path)
    assert raised.value is hub.load_error
    assert raised.value.__cause__ is None  # not chained to itself
    assert leftovers(tmp_path) == []


@pytest.mark.parametrize("name", ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"])
def test_offline_mode_is_named(hub, tmp_path, monkeypatch, name):
    monkeypatch.setenv(name, "1")
    with pytest.raises(DownloadError, match=f"{name} is set"):
        fetch(tmp_path)


def test_without_the_server_extra_says_how_to_get_it(hub, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(DownloadError, match=r"mbdr\[server\]"):
        fetch(tmp_path)


def test_a_profile_without_a_model_id_has_nothing_to_download(hub, tmp_path):
    profile = dataclasses.replace(GEMMA, model_id=None, revision=None)
    with pytest.raises(DownloadError, match="has no model_id"):
        fetch(tmp_path, profile)


# --------------------------------------------------------------------------
# Profiles
# --------------------------------------------------------------------------


def test_the_default_profile_is_pinned_to_a_full_commit():
    assert GEMMA.model_id == "google/embeddinggemma-300m"
    assert GEMMA.revision == COMMIT
    assert GEMMA.modules == ("Transformer", "Pooling", "Dense", "Dense", "Normalize")


def test_every_shipped_profile_says_where_its_model_comes_from():
    assert all(profile.model_id for profile in PROFILES.values())


def raw_profile(**extra) -> dict:
    return {
        "dim": 8,
        "document": {"prompt": "doc: "},
        "default_query_task": "search",
        "query_tasks": {"search": {"prompt": "query: ", "trained": True}},
        **extra,
    }


def test_the_source_keys_are_optional():
    profile = _parse_profile("bare", raw_profile())
    assert (profile.model_id, profile.revision, profile.modules) == (None, None, None)


@pytest.mark.parametrize(
    ("extra", "complaint"),
    [
        ({"model_id": "no-slash"}, "expected a Hugging Face repo"),
        ({"model_id": "a/b/c"}, "expected a Hugging Face repo"),
        ({"model_id": "org/name", "revision": " "}, "must not be empty"),
        ({"revision": COMMIT}, "is a revision of model_id"),
        ({"model_id": "org/name", "modules": []}, "non-empty list"),
        ({"model_id": "org/name", "modules": ["Pooling", 3]}, "non-empty list"),
    ],
)
def test_bad_source_keys_are_rejected(extra, complaint):
    with pytest.raises(ProfileError, match=complaint):
        _parse_profile("bad", raw_profile(**extra))


# --------------------------------------------------------------------------
# The command line
# --------------------------------------------------------------------------


def test_the_command_saves_and_says_how_to_serve_it(hub, tmp_path, capsys):
    status = cli.main(["download", "--to", str(tmp_path / "model")])
    output = capsys.readouterr().out
    assert status == cli.EXIT_OK
    assert f"export MBDR_MODEL_PATH={tmp_path / 'model'}" in output
    assert "MBDR_MODEL_PROFILE" not in output  # the default profile
    assert "768 dimensions" in output


def test_the_command_names_a_non_default_profile_to_export(hub, tmp_path, capsys):
    hub.weights = Weights(modules=("Transformer", "Pooling", "Normalize"), dim=1024)
    hub.weights.max_seq_length = 512
    status = cli.main(
        [
            "download",
            "--profile",
            "multilingual-e5-large",
            "--to",
            str(tmp_path / "model"),
        ]
    )
    assert status == cli.EXIT_OK
    assert "export MBDR_MODEL_PROFILE=multilingual-e5-large" in capsys.readouterr().out


def test_the_command_defaults_to_the_servers_settings(hub, monkeypatch, tmp_path):
    monkeypatch.setenv("MBDR_MODEL_PATH", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("MBDR_MODEL_PROFILE", "multilingual-e5-large")
    hub.weights = Weights(modules=("Transformer", "Pooling", "Normalize"), dim=1024)
    hub.weights.max_seq_length = 512
    assert cli.main(["download"]) == cli.EXIT_OK
    record = download.read_provenance(tmp_path / "elsewhere")
    assert record["profile"] == "multilingual-e5-large"


def test_an_unknown_profile_points_at_adding_one(hub, tmp_path, capsys):
    status = cli.main(["download", "--profile", "nope", "--to", str(tmp_path)])
    error = capsys.readouterr().err
    assert status == cli.EXIT_ERROR
    assert "no profile 'nope'" in error and "Adding a model" in error


def test_a_failed_download_is_an_error_without_a_traceback(hub, tmp_path, capsys):
    hub.token = None
    status = cli.main(["download", "--to", str(tmp_path / "model")])
    assert status == cli.EXIT_ERROR
    assert capsys.readouterr().err.startswith("mbdr: error: ")


# --------------------------------------------------------------------------
# The server's side: provenance in /info, and a mismatch refused
# --------------------------------------------------------------------------


def test_the_server_refuses_weights_from_another_repo(tmp_path, monkeypatch):
    server = pytest.importorskip("mbdr.server")
    (tmp_path / download.PROVENANCE_FILE).write_text(
        json.dumps({"model_id": "intfloat/multilingual-e5-large", "commit": "x"})
    )
    monkeypatch.setattr(server, "MODEL_PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="is intfloat/multilingual-e5-large"):
        server._provenance(GEMMA)


def test_the_server_reports_where_its_weights_came_from(tmp_path, monkeypatch):
    server = pytest.importorskip("mbdr.server")
    record = {
        "model_id": GEMMA.model_id,
        "revision": COMMIT,
        "commit": COMMIT,
        "downloaded": "2026-12-04T18:00:00Z",
        "checked": {"dim": 768},
    }
    (tmp_path / download.PROVENANCE_FILE).write_text(json.dumps(record))
    monkeypatch.setattr(server, "MODEL_PATH", str(tmp_path))
    assert server._provenance(GEMMA) == record
    assert server._weights_info(record) == {
        "model_id": GEMMA.model_id,
        "revision": COMMIT,
        "commit": COMMIT,
        "downloaded": "2026-12-04T18:00:00Z",
    }


def test_weights_saved_another_way_are_served_without_provenance(tmp_path, monkeypatch):
    server = pytest.importorskip("mbdr.server")
    monkeypatch.setattr(server, "MODEL_PATH", str(tmp_path))
    assert server._provenance(GEMMA) is None
    assert server._weights_info(None) is None
    (tmp_path / download.PROVENANCE_FILE).write_text("not json")
    assert server._provenance(GEMMA) is None  # a warning, not a refusal
