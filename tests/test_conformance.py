"""The conformance script against the server it checks, without either
running: every /info key the script reads must be one the server returns."""

from __future__ import annotations

import ast
from pathlib import Path

import mbdr
import pytest
from mbdr.conformance import _default_atol

PACKAGE = Path(mbdr.__file__).resolve().parent


def _info_keys_returned() -> set[str]:
    """The literal keys of the dict the server's /info handler returns."""
    tree = ast.parse((PACKAGE / "server.py").read_text("utf-8"))
    handler = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "info"
    )
    returned = next(
        node.value
        for node in ast.walk(handler)
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict)
    )
    return {key.value for key in returned.keys if isinstance(key, ast.Constant)}


def _info_keys_read() -> set[str]:
    """Every info["key"] and info.get("key") in the conformance script."""
    tree = ast.parse((PACKAGE / "conformance.py").read_text("utf-8"))
    keys = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "info"
            and isinstance(node.slice, ast.Constant)
        ):
            keys.add(node.slice.value)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "info"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            keys.add(node.args[0].value)
    return keys


def test_the_script_reads_only_keys_the_server_returns():
    read = _info_keys_read()
    assert {"device_actual", "dtype_actual", "modules"} <= read  # the parse works
    missing = read - _info_keys_returned()
    assert not missing, f"conformance reads /info keys the server lacks: {missing}"


@pytest.mark.parametrize(
    ("dtype", "atol"),
    [("torch.float32", 2e-3), ("torch.bfloat16", 5e-3), ("torch.float16", 5e-3)],
)
def test_the_tolerance_follows_the_servers_dtype(dtype, atol):
    assert _default_atol(dtype) == atol


def test_the_reference_runs_on_cpu_by_default():
    # The reference is the ground truth: on the server's accelerator it can
    # share the server's bugs. On Apple GPUs it did, returning NaN.
    tree = ast.parse((PACKAGE / "conformance.py").read_text("utf-8"))
    option = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "--reference-device"
    )
    default = next(kw.value.value for kw in option.keywords if kw.arg == "default")
    assert default == "cpu"
    load = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "SentenceTransformer"
    )
    device = next(kw.value for kw in load.keywords if kw.arg == "device")
    assert ast.unparse(device) == "args.reference_device"
