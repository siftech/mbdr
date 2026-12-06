"""The MBDR_* settings: one table, read with the pre-0.6 EMBED_* names as a
warned fallback, and documented in full in the README."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import mbdr
import pytest
from mbdr import settings

README = (Path(mbdr.__file__).resolve().parent.parent / "README.md").read_text("utf-8")


def test_the_new_name_is_read():
    assert settings.read("DEVICE", {"MBDR_DEVICE": "mps"}) == "mps"


def test_unset_gives_the_default():
    assert settings.read("DEVICE", {}) == "cpu"
    assert settings.read("PROFILES_PATH", {}) is None


def test_a_caller_can_have_its_own_default():
    assert settings.read("MODEL_PATH", {}, default="model") == "model"
    assert settings.read("MODEL_PATH", {"MBDR_MODEL_PATH": "/m"}, default="x") == "/m"


def test_the_old_name_still_works_with_a_warning():
    with pytest.warns(FutureWarning, match="EMBED_DEVICE is deprecated: rename it"):
        assert settings.read("DEVICE", {"EMBED_DEVICE": "cuda"}) == "cuda"


def test_the_new_name_wins_silently():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        environ = {"MBDR_DEVICE": "mps", "EMBED_DEVICE": "cuda"}
        assert settings.read("DEVICE", environ) == "mps"


def test_a_bad_number_names_its_variable():
    with pytest.raises(ValueError, match=r"MBDR_ENCODE_BATCH='lots': expected"):
        settings.read_int("ENCODE_BATCH", {"MBDR_ENCODE_BATCH": "lots"})


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("MBDR_DEVICE", True),
        ("EMBED_DEVICE", True),
        ("MBDR_TEST_MODEL_PATH", False),  # the tests', not the server's
        ("CUDA_VISIBLE_DEVICES", False),
        ("PATH", False),
    ],
)
def test_which_variables_are_mbdrs(name, expected):
    assert settings.is_mbdr_variable(name) is expected


def test_the_readme_documents_every_setting_and_only_those():
    # Rows of the Configuration table: | `MBDR_NAME` | `default` | meaning |
    documented = dict(re.findall(r"^\| `MBDR_(\w+)` \| ([^|]+) \|", README, re.M))
    assert set(documented) == set(settings.SETTINGS)
    for name, setting in settings.SETTINGS.items():
        if setting.default is not None:
            assert f"`{setting.default}`" in documented[name], name


def test_nothing_reads_the_environment_around_the_table():
    # Every setting goes through settings.read, so the fallback and the
    # README table can't miss one.
    package = Path(mbdr.__file__).resolve().parent
    for path in package.glob("*.py"):
        if path.name == "settings.py":
            continue
        source = path.read_text("utf-8")
        assert "EMBED_" not in source, path.name
        assert not re.search(r"environ(\.get)?\(\s*\"MBDR_", source), path.name
        assert "environ.get(settings.variable" not in source, path.name
