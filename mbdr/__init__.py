"""mbdr — a self-contained streaming embedding service.

DELIBERATELY IMPORT-LIGHT. Do not add convenience re-exports here.

The consumer image installs only the `main` dependency group (numpy +
requests) and imports `mbdr.client`. Any import of `mbdr.server` or
`mbdr.config` from this file would drag in fastapi / torch /
sentence-transformers and break that image at import time — with a traceback
pointing at `mbdr.client`, which is a confusing place to start debugging.

Import the submodule you want:

    from mbdr.client import embed, embed_corpus   # consumers
    from mbdr.config import PROFILES              # server-side
"""

from importlib.metadata import PackageNotFoundError as _NotInstalled
from importlib.metadata import version as _version

try:
    __version__ = _version("mbdr")  # pyproject.toml's, once installed
except _NotInstalled:  # running from a bare checkout
    __version__ = "unknown"
