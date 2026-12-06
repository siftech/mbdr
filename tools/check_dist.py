"""Check what `poetry build` made before it goes to PyPI: a wheel and a source
archive, the wheel holding every file mbdr needs at run time besides its code
(the profiles, the abbreviation list, the `mbdr` command) and its license
files, and nothing it mustn't: tests, caches, and above all model weights.

    python tools/check_dist.py dist

A file left out of a wheel fails only after someone installs it (without
profiles.json, the server can't start), and weights in a wheel would
redistribute a model under its own license, from PyPI, forever: a version
can't be re-uploaded. So this runs in the publish workflow, between building
and uploading, and in CI. Prints what it found; exits 1 naming whatever is
wrong.
"""

from __future__ import annotations

import fnmatch
import sys
import zipfile
from pathlib import Path

# Files the wheel must hold, as patterns over its member names, each with how
# many must match.
REQUIRED = {
    "mbdr/__init__.py": 1,
    "mbdr/data/profiles.json": 1,
    "mbdr/data/abbreviations.txt": 1,
    "mbdr-*.dist-info/entry_points.txt": 1,  # the `mbdr` command
    "mbdr-*.dist-info/licenses/LICENSE": 1,
    "mbdr-*.dist-info/licenses/NOTICE": 1,
}

# Members no wheel should hold.
FORBIDDEN = [
    "tests/*",
    "*/__pycache__/*",
    "*.pyc",
    "*/.DS_Store",
    # Weights, and what mbdr download saves beside them.
    "*.safetensors",
    "*.bin",
    "*.onnx",
    "*/mbdr-model.json",
    "model/*",
]

# mbdr's wheel is code and two small data files, about 0.1 MB. Weights are
# hundreds of megabytes: a wheel past this holds something it shouldn't,
# whatever its name.
MAX_WHEEL_MB = 5


def wheel_problems(names: list[str], size_mb: float = 0.0) -> list[str]:
    """What's wrong with a wheel holding these members: each required file
    missing (or too few of them), each forbidden one present, and a size
    only weights would explain."""
    problems = []
    for pattern, wanted in REQUIRED.items():
        found = fnmatch.filter(names, pattern)
        if len(found) < wanted:
            problems.append(f"{pattern}: {len(found)} found, {wanted} needed")
    for pattern in FORBIDDEN:
        for name in fnmatch.filter(names, pattern):
            problems.append(f"{name}: shouldn't be in the wheel")
    if size_mb > MAX_WHEEL_MB:
        problems.append(
            f"{size_mb:.1f} MB, over {MAX_WHEEL_MB} MB: model weights in the wheel?"
        )
    return problems


def check(folder: Path) -> list[str]:
    """Problems with the distributions in `folder`: there must be one wheel
    and one source archive, and the wheel must pass wheel_problems."""
    wheels = sorted(folder.glob("*.whl"))
    archives = sorted(folder.glob("*.tar.gz"))
    problems = []
    if len(wheels) != 1:
        problems.append(f"{len(wheels)} wheels in {folder}, expected 1")
    if len(archives) != 1:
        problems.append(f"{len(archives)} source archives in {folder}, expected 1")
    for wheel in wheels:
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
        size_mb = wheel.stat().st_size / 1e6
        print(f"{wheel.name}: {len(names)} files, {size_mb:.1f} MB")
        problems += [
            f"{wheel.name}: {problem}" for problem in wheel_problems(names, size_mb)
        ]
    return problems


def main(arguments: list[str]) -> int:
    folder = Path(arguments[0] if arguments else "dist")
    problems = check(folder)
    for problem in problems:
        print(f"PROBLEM {problem}")
    if not problems:
        print("The distributions hold what mbdr needs, and no weights.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
