"""tools/check_dist.py, which checks a build's wheel before it's published:
run against wheels made here, a complete one and broken ones."""

import importlib.util
import zipfile
from pathlib import Path

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "check_dist.py"
_spec = importlib.util.spec_from_file_location("check_dist", _TOOL)
check_dist = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_dist)

COMPLETE = [
    "mbdr/__init__.py",
    "mbdr/server.py",
    "mbdr/data/profiles.json",
    "mbdr/data/abbreviations.txt",
    "mbdr-0.6.1.dist-info/METADATA",
    "mbdr-0.6.1.dist-info/entry_points.txt",
    "mbdr-0.6.1.dist-info/licenses/LICENSE",
    "mbdr-0.6.1.dist-info/licenses/NOTICE",
]


def built(folder, names, padding=0):
    """A dist folder with a wheel holding `names` (plus `padding` bytes of
    incompressible data, for size), and a source archive."""
    with zipfile.ZipFile(folder / "mbdr-0.6.1-py3-none-any.whl", "w") as wheel:
        for name in names:
            wheel.writestr(name, "")
        if padding:
            wheel.writestr(
                "mbdr/data/padding", Path("/dev/urandom").open("rb").read(padding)
            )
    (folder / "mbdr-0.6.1.tar.gz").write_bytes(b"")
    return folder


def test_a_complete_build_passes(tmp_path):
    assert check_dist.check(built(tmp_path, COMPLETE)) == []
    assert check_dist.main([str(tmp_path)]) == 0


def test_missing_files_and_stray_ones_are_named(tmp_path):
    names = [
        name
        for name in COMPLETE
        if name
        not in ("mbdr/data/profiles.json", "mbdr-0.6.1.dist-info/licenses/NOTICE")
    ]
    names += ["tests/test_cli.py", "mbdr/__pycache__/cli.cpython-312.pyc"]
    problems = check_dist.check(built(tmp_path, names))
    text = "\n".join(problems)
    assert "mbdr/data/profiles.json: 0 found, 1 needed" in text
    assert "licenses/NOTICE: 0 found, 1 needed" in text
    assert "tests/test_cli.py: shouldn't be in the wheel" in text
    assert "__pycache__" in text
    assert check_dist.main([str(tmp_path)]) == 1


def test_weights_are_refused_by_name(tmp_path):
    names = COMPLETE + [
        "mbdr/data/model/model.safetensors",
        "mbdr/data/model/mbdr-model.json",
    ]
    text = "\n".join(check_dist.check(built(tmp_path, names)))
    assert "model.safetensors: shouldn't be in the wheel" in text
    assert "mbdr-model.json: shouldn't be in the wheel" in text


def test_weights_are_refused_by_size_whatever_their_name(tmp_path):
    too_big = (check_dist.MAX_WHEEL_MB + 1) * 1_000_000
    problems = check_dist.check(built(tmp_path, COMPLETE, padding=too_big))
    assert any("model weights in the wheel?" in problem for problem in problems)


def test_a_folder_without_a_build_says_so(tmp_path):
    problems = check_dist.check(tmp_path)
    assert "0 wheels" in problems[0] and "0 source archives" in problems[1]
    assert check_dist.main([str(tmp_path)]) == 1
