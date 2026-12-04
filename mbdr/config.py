"""Loader and validator for model profiles.

The profile data itself lives in profiles.json. This module only loads,
validates, and exposes it. Nothing here should need editing to add a model.

Location resolution, in order:
  1. $MBDR_PROFILES_PATH, to use a deployment's own profiles
  2. mbdr/data/profiles.json, the defaults shipped inside the package --
     so a wheel installed anywhere finds them, with no repo checkout
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import settings

_DTYPES = {"float32", "bfloat16"}  # NOT float16: EmbeddingGemma activations
# do not support it. Wire dtype is separate.


class ProfileError(ValueError):
    """profiles.json is malformed. Raised at import, never at request time."""


@dataclass(frozen=True)
class QueryTask:
    name: str
    prompt: str
    trained: bool
    note: str = ""


@dataclass(frozen=True)
class ModelProfile:
    name: str
    dim: int
    document: str
    query_tasks: dict[str, str]  # name -> prompt (app-facing)
    default_query_task: str
    compute_dtype: str = "bfloat16"
    max_tokens: int = 2048
    normalize: bool = True
    tasks: dict[str, QueryTask] = None  # name -> full record, incl. `trained`
    # Where `mbdr download` gets the weights. Optional, so a profile for
    # weights you already have still loads; the server doesn't need them.
    model_id: str | None = None  # the Hugging Face repo, "org/name"
    revision: str | None = None  # best a full 40-character commit ID
    modules: tuple[str, ...] | None = None  # the module stack to check for

    def query_prefix(self, task: str | None) -> str:
        key = task or self.default_query_task
        if key not in self.query_tasks:
            raise KeyError(
                f"unknown query task {key!r} for {self.name}; "
                f"known: {sorted(self.query_tasks)}"
            )
        return self.query_tasks[key]

    def is_trained_task(self, task: str | None) -> bool:
        """False means the prompt is off-distribution for this model.

        Invented task descriptions produce a vector but not one the model was
        optimised for. Callers may want to warn rather than fail, so that
        A/B testing an invented prompt stays cheap.
        """
        key = task or self.default_query_task
        rec = (self.tasks or {}).get(key)
        return True if rec is None else rec.trained


def _resolve_path() -> Path:
    env = settings.read("PROFILES_PATH")
    if env:
        p = Path(env)
        if not p.is_file():
            raise ProfileError(
                f"{settings.variable('PROFILES_PATH')}={env!r} is not a file"
            )
        return p
    shipped = Path(__file__).resolve().parent / "data" / "profiles.json"
    if shipped.is_file():
        return shipped
    raise ProfileError(
        f"{shipped} is missing: the package is incomplete; "
        f"reinstall it, or set {settings.variable('PROFILES_PATH')}"
    )


def _require(d: dict, key: str, where: str, typ: type):
    if key not in d:
        raise ProfileError(f"{where}: missing required key {key!r}")
    val = d[key]
    if not isinstance(val, typ) or (typ is bool and not isinstance(val, bool)):
        raise ProfileError(
            f"{where}.{key}: expected {typ.__name__}, got {type(val).__name__}"
        )
    return val


def _parse_profile(name: str, raw: dict) -> ModelProfile:
    where = f"profiles.{name}"
    if not isinstance(raw, dict):
        raise ProfileError(f"{where}: expected an object")

    dim = _require(raw, "dim", where, int)
    if dim <= 0:
        raise ProfileError(f"{where}.dim: must be positive, got {dim}")

    doc = _require(raw, "document", where, dict)
    document = _require(doc, "prompt", f"{where}.document", str)

    raw_tasks = _require(raw, "query_tasks", where, dict)
    if not raw_tasks:
        raise ProfileError(f"{where}.query_tasks: must not be empty")

    tasks: dict[str, QueryTask] = {}
    for tname, trec in raw_tasks.items():
        tw = f"{where}.query_tasks.{tname}"
        if not isinstance(trec, dict):
            raise ProfileError(f"{tw}: expected an object")
        tasks[tname] = QueryTask(
            name=tname,
            prompt=_require(trec, "prompt", tw, str),
            trained=bool(trec.get("trained", False)),
            note=str(trec.get("note", "")),
        )

    default_task = _require(raw, "default_query_task", where, str)
    if default_task not in tasks:
        raise ProfileError(
            f"{where}.default_query_task={default_task!r} is not in "
            f"query_tasks {sorted(tasks)}"
        )
    if not tasks[default_task].trained:
        raise ProfileError(
            f"{where}.default_query_task={default_task!r} is marked "
            "trained=false; an off-distribution prompt must be selected "
            "explicitly, never inherited by default"
        )

    dtype = str(raw.get("compute_dtype", "bfloat16"))
    if dtype not in _DTYPES:
        raise ProfileError(
            f"{where}.compute_dtype={dtype!r}: must be one of {sorted(_DTYPES)}. "
            "float16 is excluded deliberately -- EmbeddingGemma activations do "
            "not support it. This is the compute dtype, not the wire dtype."
        )

    model_id, revision, modules = _parse_source(raw, where)

    return ModelProfile(
        name=name,
        dim=dim,
        document=document,
        query_tasks={k: v.prompt for k, v in tasks.items()},
        default_query_task=default_task,
        compute_dtype=dtype,
        max_tokens=int(raw.get("max_tokens", 2048)),
        normalize=bool(raw.get("normalize", True)),
        tasks=tasks,
        model_id=model_id,
        revision=revision,
        modules=modules,
    )


def _parse_source(
    raw: dict, where: str
) -> tuple[str | None, str | None, tuple[str, ...] | None]:
    """The optional keys saying where the weights come from, and what they
    should look like once loaded. Each is checked only when present."""
    model_id = revision = modules = None
    if "model_id" in raw:
        model_id = _require(raw, "model_id", where, str)
        owner, slash, repo = model_id.partition("/")
        if not (owner and slash and repo) or "/" in repo:
            raise ProfileError(
                f"{where}.model_id={model_id!r}: expected a Hugging Face repo, "
                "'org/name'"
            )
    if "revision" in raw:
        revision = _require(raw, "revision", where, str)
        if not revision.strip():
            raise ProfileError(f"{where}.revision: must not be empty")
        if model_id is None:
            raise ProfileError(f"{where}.revision: is a revision of model_id; set it")
    if "modules" in raw:
        listed = _require(raw, "modules", where, list)
        if not listed or not all(isinstance(m, str) and m for m in listed):
            raise ProfileError(
                f"{where}.modules: expected a non-empty list of module class "
                'names, e.g. ["Transformer", "Pooling", "Normalize"]'
            )
        modules = tuple(listed)
    return model_id, revision, modules


def load_profiles(path: Path | str | None = None) -> dict[str, ModelProfile]:
    p = Path(path) if path is not None else _resolve_path()
    try:
        blob = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProfileError(f"{p}: invalid JSON: {exc}") from exc

    version = blob.get("schema_version")
    if version != 1:
        raise ProfileError(
            f"{p}: schema_version {version!r} is not supported (expected 1)"
        )

    raw_profiles = blob.get("profiles")
    if not isinstance(raw_profiles, dict) or not raw_profiles:
        raise ProfileError(f"{p}: 'profiles' must be a non-empty object")

    return {n: _parse_profile(n, r) for n, r in raw_profiles.items()}


# Loaded at import so a malformed file fails at startup, not on first request.
PROFILES: dict[str, ModelProfile] = load_profiles()
PROFILES_PATH: Path = _resolve_path()
