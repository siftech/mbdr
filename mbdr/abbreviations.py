"""The abbreviation list: words whose final mark doesn't end a sentence.

Mostly abbreviations ending in a full stop ("Dr.", "e.g.", "Inc."), but an
entry may instead end in "!" or "?" -- a name like "Yahoo!" or "Jeopardy!"
-- and may be several words ("Mamma Mia!"). The name stays "abbreviations"
for compatibility with the request field, ``extra_abbreviations``.

Data, not code: ``mbdr/data/abbreviations.txt``, one entry per line,
shipped inside the package. Loaded once, at import, so a malformed file stops
the server at boot rather than surfacing on a request.

The list changes where sentences split, so it changes chunks. Its digest is
folded into the chunker's reported version as semver build metadata
(``1.1.0+abbr.3f9a2c1d``), so editing the file changes the version clients
cache by -- automatically, with nothing to remember. The digest covers the
set of entries only: reordering, comments, and duplicates leave it alone.

Location resolution, in order:
  1. $MBDR_ABBREVIATIONS_PATH, to use a deployment's own list
  2. mbdr/data/abbreviations.txt, the list shipped inside the package --
     so a wheel installed anywhere finds it, with no repo checkout
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from . import settings

FILE_NAME = "abbreviations.txt"

# Limits on a request's extra_abbreviations: generous, but bounded.
MAX_EXTRA = 1000
MAX_ENTRY_LENGTH = 32


class AbbreviationError(ValueError):
    """An entry that could never match, or a list over its limits."""


@dataclass(frozen=True)
class AbbreviationList:
    entries: frozenset[str]
    digest: str  # 8 hex digits of sha256 over the sorted entries
    source: Path | None = None


def normalize(entry: str) -> str:
    """One entry as matched.

    Trimmed, with internal whitespace collapsed to single spaces. A final
    full stop is dropped, since it's implied; a final "!" or "?" is kept, and
    then the entry applies to that mark only. Case is kept: matching is
    case-sensitive.

    Rejects anything that could never match, since sentence splitting looks
    back only over words of letters and full stops: a digit, hyphen, or
    second final mark would make the entry silently dead, which is worse than
    an error.
    """
    cleaned = " ".join(entry.split())
    mark = ""
    if cleaned.endswith(("!", "?")):
        mark, cleaned = cleaned[-1], cleaned[:-1]
    elif cleaned.endswith("."):
        cleaned = cleaned[:-1]
    if not cleaned:
        raise AbbreviationError(f"{entry!r} has no word before its mark")
    for word in cleaned.split(" "):
        if not word[0].isalpha():
            raise AbbreviationError(f"{entry!r}: each word must start with a letter")
        if not all(char.isalpha() or char == "." for char in word):
            raise AbbreviationError(
                f"{entry!r} may contain only words of letters and full stops, "
                'with one final "!" or "?"; anything else can never match'
            )
    return cleaned + mark


def parse(lines: Iterable[str], source: str = "<lines>") -> frozenset[str]:
    """Entries from newline-delimited text: ``#`` comments and blank lines
    are skipped; errors name the line."""
    entries = set()
    for number, line in enumerate(lines, start=1):
        content = line.split("#", 1)[0].strip()
        if not content:
            continue
        try:
            entries.add(normalize(content))
        except AbbreviationError as exc:
            raise AbbreviationError(f"{source}:{number}: {exc}") from exc
    return frozenset(entries)


def digest_of(entries: Iterable[str]) -> str:
    """A short, stable fingerprint of a set of entries."""
    joined = "\n".join(sorted(set(entries)))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:8]


def load(path: Path | str) -> AbbreviationList:
    path = Path(path)
    entries = parse(path.read_text(encoding="utf-8").splitlines(), str(path))
    return AbbreviationList(entries, digest_of(entries), path)


def normalize_extra(entries: list[str]) -> list[str]:
    """A request's ``extra_abbreviations``: validated, deduplicated, sorted.

    Sorted so the same set always echoes back identically in the reply's
    ``chunker`` block, whatever order the caller sent it in.
    """
    if len(entries) > MAX_EXTRA:
        raise AbbreviationError(
            f"{len(entries)} extra_abbreviations; the limit is {MAX_EXTRA}"
        )
    normalized = set()
    for entry in entries:
        if len(entry) > MAX_ENTRY_LENGTH:
            raise AbbreviationError(
                f"{entry[:MAX_ENTRY_LENGTH]!r}...: longer than "
                f"{MAX_ENTRY_LENGTH} characters"
            )
        normalized.add(normalize(entry))
    return sorted(normalized)


def resolve_path() -> Path:
    env = settings.read("ABBREVIATIONS_PATH")
    if env:
        path = Path(env)
        if not path.is_file():
            raise AbbreviationError(
                f"{settings.variable('ABBREVIATIONS_PATH')}={env!r} is not a file"
            )
        return path
    shipped = Path(__file__).resolve().parent / "data" / FILE_NAME
    if shipped.is_file():
        return shipped
    raise AbbreviationError(
        f"{shipped} is missing: the package is incomplete; "
        f"reinstall it, or set {settings.variable('ABBREVIATIONS_PATH')}"
    )


# Loaded at import so a malformed or missing file fails at startup.
DEFAULT: AbbreviationList = load(resolve_path())
