"""What an installed wheel depends on: the data shipped inside the package,
and dependencies declared where a wheel can carry them."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

import mbdr
import pytest
from mbdr import abbreviations, config

PACKAGE = Path(mbdr.__file__).resolve().parent
PYPROJECT = tomllib.loads((PACKAGE.parent / "pyproject.toml").read_text("utf-8"))


@pytest.mark.parametrize("name", ["profiles.json", "abbreviations.txt"])
def test_the_defaults_ship_inside_the_package(name):
    assert (PACKAGE / "data" / name).is_file()


def test_the_defaults_load_from_the_package():
    if os.environ.get("MBDR_PROFILES_PATH") or os.environ.get(
        "MBDR_ABBREVIATIONS_PATH"
    ):
        pytest.skip("defaults overridden by the environment")
    assert config.PROFILES_PATH == PACKAGE / "data" / "profiles.json"
    assert abbreviations.DEFAULT.source == PACKAGE / "data" / "abbreviations.txt"


def test_the_client_needs_only_numpy_and_requests():
    names = {_name(spec) for spec in PYPROJECT["project"]["dependencies"]}
    assert names == {"numpy", "requests"}


def test_the_server_is_an_extra_a_wheel_can_carry():
    # Poetry groups never reach a built wheel; an extra does.
    server = {
        _name(spec) for spec in PYPROJECT["project"]["optional-dependencies"]["server"]
    }
    assert server >= {
        "sentence-transformers",
        "transformers",
        "torch",
        "fastapi",
        "uvicorn",
        "pydantic",
    }
    assert "server" not in PYPROJECT["tool"]["poetry"].get("group", {})


def test_the_command_line_is_a_declared_script():
    assert PYPROJECT["project"]["scripts"] == {"mbdr": "mbdr.cli:main"}


def _name(spec: str) -> str:
    """The distribution name in a requirement: "uvicorn[standard]>=0.34" -> "uvicorn"."""
    for stop in "[<>=!~ ;":
        spec = spec.split(stop, 1)[0]
    return spec.strip().lower()


def test_the_torch_build_split_lives_in_an_optional_group():
    # Inside the server extra, a per-platform torch split lets Poetry resolve
    # sentence-transformers' loose torch requirement separately, and lock a
    # second, newer torch that installs on top of ours. As a group it
    # constrains the whole lock instead.
    poetry = PYPROJECT["tool"]["poetry"]
    assert "torch" not in poetry.get("dependencies", {})
    group = poetry["group"]["torch-source"]
    assert group.get("optional") is True
    entries = group["dependencies"]["torch"]
    linux = [
        entry for entry in entries if entry["markers"] == "sys_platform == 'linux'"
    ]
    assert linux and linux[0]["source"] == "pytorch-cpu"
    assert any(entry["markers"] == "sys_platform != 'linux'" for entry in entries)
    server = PYPROJECT["project"]["optional-dependencies"]["server"]
    assert "torch>=2.8,<2.9" in server  # a plain range: what the wheel says


# --------------------------------------------------------------------------
# The image (no Docker needed: these read the Dockerfile)
# --------------------------------------------------------------------------

DOCKERFILE = (PACKAGE.parent / "Dockerfile").read_text("utf-8")


def _instructions(text: str) -> list[str]:
    """Each instruction on one line, continuations joined. A comment inside a
    continued instruction is an error: Docker would read it as arguments,
    which once broke every image build."""
    instructions, current = [], ""
    for line in text.splitlines():
        stripped = line.strip()
        if not current and (not stripped or stripped.startswith("#")):
            continue
        assert not (current and stripped.startswith("#")), f"comment in: {current}"
        current += line.rstrip("\\") + " "
        if not line.endswith("\\"):
            instructions.append(" ".join(current.split()))
            current = ""
    return instructions


def _stage(name: str) -> list[str]:
    """The instructions of the stage ``FROM ... AS name``."""
    stage, inside = [], False
    for instruction in _instructions(DOCKERFILE):
        if instruction.startswith("FROM "):
            inside = instruction.endswith(f" AS {name}")
            continue
        if inside:
            stage.append(instruction)
    assert stage, f"no stage {name}"
    return stage


def test_the_image_gets_its_weights_with_mbdr_download():
    # One download path, laptop and image alike, checked before it's kept,
    # on the locked dependencies the runtime uses.
    fetch = " ".join(_stage("fetch"))
    assert "-m mbdr download" in fetch
    assert '--profile "$MBDR_MODEL_PROFILE"' in fetch
    assert "FROM deps AS fetch" in DOCKERFILE
    assert "MODEL_ID" not in DOCKERFILE and "MODEL_REVISION" not in DOCKERFILE


def test_the_image_serves_the_profile_its_weights_were_checked_against():
    runtime = _stage("runtime")
    assert "ARG MBDR_MODEL_PROFILE" in runtime
    environment = next(line for line in runtime if line.startswith("ENV "))
    assert "MBDR_MODEL_PROFILE=${MBDR_MODEL_PROFILE}" in environment
    assert "MBDR_PROFILES_PATH=/opt/profiles.json" in environment
    assert "COPY --from=fetch /opt/profiles.json /opt/profiles.json" in runtime


# --------------------------------------------------------------------------
# The README's header
# --------------------------------------------------------------------------

README = (PACKAGE.parent / "README.md").read_text("utf-8")
RAW_ASSETS = "https://raw.githubusercontent.com/siftech/mbdr/main/docs/assets/"


def test_the_readme_header_images_are_in_the_repository():
    # The header links its images by full URL, so PyPI can show them away
    # from the repository; each must name a file that's actually here, or
    # the header breaks on GitHub and PyPI alike, silently.
    import re

    linked = re.findall(re.escape(RAW_ASSETS) + r"([\w.-]+)", README)
    assert {"mbdr-logo-light.png", "mbdr-logo-dark.png"} <= set(linked)
    for name in linked:
        assert (PACKAGE.parent / "docs" / "assets" / name).is_file(), name


def test_the_logo_needs_no_font():
    # Letters are outlined, so the logo looks the same wherever it's shown.
    for name in ("mbdr-logo-light.svg", "mbdr-logo-dark.svg", "mbdr-mark.svg"):
        svg = (PACKAGE.parent / "docs" / "assets" / name).read_text("utf-8")
        assert "<text" not in svg and "font-family" not in svg, name
