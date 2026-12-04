"""Download a profile's model from Hugging Face, check it, and save it where
the server loads it. This is ``mbdr download``, and the Dockerfile's fetch
stage runs the same code.

The profile names the repo (``model_id``) and the commit (``revision``), so
a download gets the weights that the profile's dimension and prompts were
written for, and two downloads a month apart get the same bytes.

Nothing is kept until it passes the checks a running server depends on: the
module stack the profile lists, the profile's dimension, an input length at
least the profile's ``max_tokens``, and finite, distinct vectors for two
probe texts. The download goes to a temporary directory beside the
destination and is renamed into place only after that, so a failure leaves
nothing behind and never replaces a working model.

Beside the weights it writes ``mbdr-model.json``: the repo, the exact
commit, and when. The server reports it in ``/info`` and refuses to start
with a profile for a different repo.

The Hugging Face libraries are imported only when a download runs, so the
``mbdr`` command line keeps starting instantly without the server extra.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

from .config import ModelProfile

PROVENANCE_FILE = "mbdr-model.json"
DEFAULT_DESTINATION = "model"

# A pinned revision: a full commit ID. A branch or tag can move under you.
_FULL_COMMIT = re.compile(r"[0-9a-f]{40}")

# Two texts of different lengths, so the check encodes a padded batch, which
# is where broken attention kernels have produced NaN.
PROBE_TEXTS = (
    "A short probe.",
    "A longer probe sentence, with a few more words in it, so that the batch "
    "pads one of the two texts and the check covers padding as well.",
)

# Environment values huggingface_hub reads as "true".
_TRUE_VALUES = {"1", "true", "yes", "on"}


class DownloadError(Exception):
    """A download that can't go ahead or didn't pass its checks. The message
    says what to do about it; the command line prints it without a
    traceback."""


def download(
    profile: ModelProfile,
    destination: Path,
    *,
    revision: str | None = None,
    force: bool = False,
    report: Callable[[str], None] = print,
) -> dict:
    """Download ``profile``'s model into ``destination`` and return the
    provenance record written beside it. ``revision`` overrides the
    profile's; ``force`` replaces an existing destination, but only once the
    new download has passed its checks."""
    if profile.model_id is None:
        raise DownloadError(
            f"profile {profile.name!r} has no model_id, so there's nothing to "
            "download: add the Hugging Face repo it's for (see \"Adding a "
            'model" in the README)'
        )
    model_id = profile.model_id
    requested = revision or profile.revision or "main"
    destination = Path(destination).absolute()
    _check_destination(destination, force)
    _refuse_offline_mode()
    hub, sentence_transformers = _import_libraries()

    commit, gated = _resolve_commit(hub, model_id, requested)
    if gated and not _have_token(hub):
        raise DownloadError(_gated_message(model_id, "no Hugging Face token found"))
    report(f"Downloading {model_id} at commit {commit}")
    if not _FULL_COMMIT.fullmatch(requested):
        report(
            f"  (revision {requested!r} isn't pinned: it's whatever that "
            "points to today. Put the full commit ID in the profile's "
            '"revision" for downloads that repeat exactly.)'
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.partial-", dir=destination.parent)
    )
    try:
        try:
            # On the CPU whatever the server will use: the check is of the
            # weights, and the CPU is the reference conformance trusts.
            fetched = sentence_transformers.SentenceTransformer(
                model_id,
                revision=commit,
                device="cpu",
            )
        except Exception as exc:
            _raise_explained(exc, model_id, requested)
        fetched.save(str(staging))
        del fetched

        # Check the saved copy, not the one in memory: the directory is what
        # the server will load.
        report(f"Checking the saved model against profile {profile.name!r}")
        saved = sentence_transformers.SentenceTransformer(str(staging), device="cpu")
        found = check_model(saved, profile)
        del saved

        record = {
            "model_id": model_id,
            "revision": requested,
            "commit": commit,
            "profile": profile.name,
            "downloaded": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mbdr": _version("mbdr"),
            "sentence_transformers": getattr(
                sentence_transformers, "__version__", "unknown"
            ),
            "checked": found,
        }
        (staging / PROVENANCE_FILE).write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        _move_into_place(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return record


def check_model(model, profile: ModelProfile) -> dict:
    """Check a loaded SentenceTransformer against ``profile``, and return
    what was found. A failure raises DownloadError naming every mismatch
    along with the model's actual values -- which is also how to fill in a
    new profile: guess, download, and copy what it reports."""
    problems = []
    modules = [type(module).__name__ for module in model]
    if profile.modules is not None and modules != list(profile.modules):
        problems.append(
            f"its module stack is {_arrow(modules)}, but the profile lists "
            f"{_arrow(profile.modules)}"
        )

    max_seq_length = getattr(model, "max_seq_length", None)
    if max_seq_length is not None and max_seq_length < profile.max_tokens:
        problems.append(
            f"it reads at most {max_seq_length} tokens, but the profile's "
            f"max_tokens is {profile.max_tokens}: /chunk would make chunks the "
            "model truncates"
        )

    texts = [profile.document + text for text in PROBE_TEXTS]
    import numpy as np

    vectors = np.asarray(
        model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    dim = int(vectors.shape[-1])
    if dim != profile.dim:
        problems.append(
            f"its vectors have {dim} dimensions, not the profile's {profile.dim}"
        )
    if not np.isfinite(vectors).all():
        problems.append("it produced non-finite values (NaN or infinity)")
    elif not np.abs(vectors).any(axis=1).all():
        problems.append("it produced an all-zero vector")
    elif np.allclose(vectors[0], vectors[1]):
        problems.append("it gave two different texts the same vector")

    if problems:
        raise DownloadError(
            f"the model doesn't match profile {profile.name!r}, so it wasn't "
            "kept: " + "; ".join(problems) + "."
        )
    return {"modules": modules, "dim": dim, "max_seq_length": max_seq_length}


def read_provenance(model_path: Path | str) -> dict | None:
    """The record ``mbdr download`` wrote beside the weights, or None for a
    model saved some other way. ValueError if the file is there but isn't a
    JSON object."""
    path = Path(model_path) / PROVENANCE_FILE
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: unreadable: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return record


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------


def _check_destination(destination: Path, force: bool) -> None:
    if destination.exists() and not destination.is_dir():
        raise DownloadError(f"{destination} exists and isn't a directory")
    if destination.is_dir() and any(destination.iterdir()) and not force:
        raise DownloadError(
            f"{destination} already exists and isn't empty: pass --force to "
            "replace it (only once the new download passes its checks), or "
            "--to somewhere else"
        )


def _refuse_offline_mode() -> None:
    # mbdr serve and the image set these so the server never reaches the
    # network. A download has to, so say so instead of failing obscurely.
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(name, "").strip().lower() in _TRUE_VALUES:
            raise DownloadError(
                f"{name} is set, which forbids downloads: unset it for this "
                "command (the server sets it for itself)"
            )


def _import_libraries():
    try:
        import huggingface_hub
        import sentence_transformers
    except ImportError as exc:
        raise DownloadError(
            "mbdr download needs the server's dependencies: "
            'pip install "mbdr[server]" (or poetry install -E server)'
        ) from exc
    return huggingface_hub, sentence_transformers


def _resolve_commit(hub, model_id: str, revision: str) -> tuple[str, bool]:
    """The exact commit ``revision`` names, and whether the repo is gated.
    Asked before downloading, so a typo or a missing token costs a second,
    not a gigabyte."""
    try:
        info = hub.HfApi().model_info(model_id, revision=revision)
    except Exception as exc:
        _raise_explained(exc, model_id, revision)
    commit = getattr(info, "sha", None) or revision
    return commit, bool(getattr(info, "gated", False))


def _have_token(hub) -> bool:
    if os.environ.get("HF_TOKEN", "").strip():
        return True
    get_token = getattr(hub, "get_token", None)  # the saved `hf auth login`
    return bool(get_token and get_token())


def _move_into_place(staging: Path, destination: Path) -> None:
    """Rename the checked download into place. An existing destination
    (--force) is moved aside first and deleted only after the swap."""
    if not destination.exists():
        staging.rename(destination)
        return
    retired = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.old-", dir=destination.parent)
    )
    retired.rmdir()  # a name nothing else will take; rename needs it free
    destination.rename(retired)
    try:
        staging.rename(destination)
    except BaseException:
        retired.rename(destination)
        raise
    shutil.rmtree(retired, ignore_errors=True)


# --------------------------------------------------------------------------
# Hugging Face errors, explained
# --------------------------------------------------------------------------


def _raise_explained(exc: BaseException, model_id: str, revision: str):
    """Raise a DownloadError saying what to do, for the failures people
    actually hit; re-raise anything else unchanged, traceback and all."""
    explained = _explain(exc, model_id, revision)
    if explained is None:
        raise exc
    raise explained from exc


def _explain(exc: BaseException, model_id: str, revision: str) -> DownloadError | None:
    """The DownloadError for ``exc``, or None if it isn't one we recognize.

    Errors are recognized by class name anywhere in the exception's chain,
    not by importing the classes: transformers wraps huggingface_hub's errors
    in OSError, and the classes have moved between huggingface_hub versions.
    """
    names = set()
    messages = []
    for link in _chain(exc):
        names.update(cls.__name__ for cls in type(link).__mro__)
        messages.append(str(link).lower())
    page = f"https://huggingface.co/{model_id}"

    if "GatedRepoError" in names or any("gated repo" in m for m in messages):
        return DownloadError(_gated_message(model_id, "Hugging Face refused access"))
    if "RevisionNotFoundError" in names:
        return DownloadError(
            f"{model_id} has no revision {revision!r}: check the profile's "
            f'"revision", a full commit ID from {page}/commits/main'
        )
    if "RepositoryNotFoundError" in names:
        return DownloadError(
            f"Hugging Face has no model {model_id!r}, or it's private and your "
            "token can't see it: check the profile's model_id"
        )
    if names & {"OfflineModeIsEnabled", "LocalEntryNotFoundError"}:
        return DownloadError(
            "couldn't reach Hugging Face: check your network, and that "
            "HF_HUB_OFFLINE isn't set"
        )
    if names & {"ConnectionError", "Timeout", "ProxyError", "ConnectError"}:
        return DownloadError(f"couldn't reach Hugging Face: {exc}")
    return None


def _gated_message(model_id: str, what_happened: str) -> str:
    page = f"https://huggingface.co/{model_id}"
    return (
        f"{model_id} is a gated model and {what_happened}. Signed in to "
        f"Hugging Face, accept its terms at {page}; then set HF_TOKEN to a "
        "read token from https://huggingface.co/settings/tokens, or run "
        "`hf auth login`, and try again"
    )


def _chain(exc: BaseException | None) -> Iterator[BaseException]:
    """``exc``, then what caused it, and so on."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def _arrow(names) -> str:
    return " -> ".join(names)


def _version(distribution: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(distribution)
    except PackageNotFoundError:
        return "unknown"
