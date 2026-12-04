"""Every setting mbdr reads from the environment, in one table.

Each is named ``MBDR_<NAME>``: ``MBDR_MODEL_PATH``, ``MBDR_DEVICE``, and so
on. The README's "Configuration" table lists them (a test holds the two in
step), and ``mbdr.local.Server`` takes each server setting as a keyword
argument, the name in lowercase: ``model_path``, ``device``.

Before 0.6 they were named ``EMBED_<NAME>``. Until 0.7, an old name is still
read when its new one isn't set, with a warning naming the new one, so a
deployment that hasn't renamed yet keeps its settings rather than quietly
falling back to defaults.

Import-light: the client and the command line read settings too.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping
from dataclasses import dataclass

PREFIX = "MBDR_"
LEGACY_PREFIX = "EMBED_"  # read until 0.7, with a warning
LEGACY_REMOVED_IN = "0.7"


@dataclass(frozen=True)
class Setting:
    name: str  # without the prefix: "MODEL_PATH"
    default: str | None  # None: the setting has no value unless set
    server: bool = True  # False: read by clients, not the server

    @property
    def variable(self) -> str:
        return PREFIX + self.name

    @property
    def keyword(self) -> str:
        """Its name as a keyword argument of mbdr.local.Server."""
        return self.name.lower()


SETTINGS: dict[str, Setting] = {
    setting.name: setting
    for setting in [
        Setting("MODEL_PATH", "/opt/model"),
        Setting("MODEL_PROFILE", "embeddinggemma-300m"),
        Setting("DEVICE", "cpu"),
        Setting("FRAME_ROWS", "256"),
        Setting("ENCODE_BATCH", "32"),
        Setting("TORCH_THREADS", "0"),
        Setting("MAX_TEXTS", "100000"),
        Setting("MAX_TEXT_CHARS", "500000"),
        Setting("MAX_TOTAL_CHARS", "100000000"),
        Setting("CHUNK_MAX_TEXTS", "10000"),
        Setting("CHUNK_MAX_TEXT_CHARS", "500000"),
        Setting("CHUNK_MAX_TOTAL_CHARS", "2000000"),
        Setting("PROFILES_PATH", None),  # None: the profiles in mbdr/data/
        Setting("ABBREVIATIONS_PATH", None),  # None: the list in mbdr/data/
        Setting("LOG_LEVEL", "INFO"),
        Setting("URL", "http://localhost:8080", server=False),
    ]
}


def variable(name: str) -> str:
    """The environment variable for a setting: "DEVICE" -> "MBDR_DEVICE"."""
    return SETTINGS[name].variable


_TABLE_DEFAULT = object()


def read(
    name: str,
    environ: Mapping[str, str] | None = None,
    *,
    default: str | None | object = _TABLE_DEFAULT,
) -> str | None:
    """A setting's value: ``MBDR_<NAME>`` if set, else the pre-0.6
    ``EMBED_<NAME>`` with a warning, else the default: the table's, unless
    the caller has its own (``mbdr download`` saves to ./model, not the
    image's /opt/model)."""
    setting = SETTINGS[name]
    environ = os.environ if environ is None else environ
    value = environ.get(setting.variable)
    if value is not None:
        return value
    legacy = environ.get(LEGACY_PREFIX + name)
    if legacy is not None:
        warnings.warn(
            f"{LEGACY_PREFIX}{name} is deprecated: rename it {setting.variable}. "
            f"The old name stops working in {LEGACY_REMOVED_IN}.",
            FutureWarning,
            stacklevel=2,
        )
        return legacy
    return setting.default if default is _TABLE_DEFAULT else default


def read_int(name: str, environ: Mapping[str, str] | None = None) -> int:
    """A numeric setting. A value that isn't a whole number stops startup
    with the variable's name, not a bare ``int()`` traceback."""
    value = read(name, environ)
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{variable(name)}={value!r}: expected a whole number"
        ) from None


def is_mbdr_variable(variable_name: str) -> bool:
    """True for any variable mbdr reads, by its current name or its old one.
    ``mbdr.local.Server`` drops these from the environment it passes on, so
    a stray one in the parent can't override the server's arguments."""
    for prefix in (PREFIX, LEGACY_PREFIX):
        if (
            variable_name.startswith(prefix)
            and variable_name[len(prefix) :] in SETTINGS
        ):
            return True
    return False
