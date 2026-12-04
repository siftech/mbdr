"""Run mbdr's server from your own application, as a process you start, stop,
and restart: ``mbdr.local.Server``.

    from mbdr.client import embed
    from mbdr.local import Server

    server = Server(model_path="models/gemma", device="cuda:0")
    server.start()                  # returns once the model is loaded
    vectors = embed(texts, url=server.url)
    server.stop()                   # returns once the process has exited
    server.start(device="cuda:1")   # the same URL, on another GPU

Or, for a server that lives as long as a block, ``with Server(...) as server:``.

Why a separate process rather than the model inside yours: ending a process
is the only sure way to give a GPU's memory back (torch keeps a cache and
the device's context for as long as the process lives), and it keeps torch's
memory and any crash out of your application. The server is ``mbdr serve``,
started as a fresh Python process, never forked from yours, so it's safe
from a process already using CUDA.

Settings are keyword arguments, one per ``MBDR_*`` variable: its name in
lowercase (``MBDR_ENCODE_BATCH`` is ``encode_batch``; see mbdr/settings.py).
A setting left out gets the server's default. They reach the server as its
environment; yours is never changed, and ``MBDR_*`` variables in yours are
not passed on, so what the code says is what runs. Everything else in your
environment is (``PATH``, ``HF_HOME``, ``CUDA_*``), plus ``env``.

Needs only the client's dependencies here. The server's run wherever
``python`` points: this interpreter by default, or another environment's,
so an application can keep torch versions apart from mbdr's.
"""

from __future__ import annotations

import atexit
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import weakref
from collections.abc import Mapping
from pathlib import Path

from . import settings

# The server settings a Server takes: every MBDR_* variable but the
# clients' (MBDR_URL), as keywords.
KEYWORDS = {
    setting.keyword: name
    for name, setting in settings.SETTINGS.items()
    if setting.server
}
LOG_TAIL_LINES = 40
_POLL_SECONDS = 0.25


class ServerError(RuntimeError):
    """The server couldn't start, or exited while starting. The message ends
    with the last lines of its log, which say why."""


class Server:
    """mbdr's server in a process of its own. See the module docstring."""

    def __init__(
        self,
        model_path: str | os.PathLike,
        *,
        model_profile: str | None = None,
        device: str = "auto",
        frame_rows: int | None = None,
        encode_batch: int | None = None,
        torch_threads: int | None = None,
        max_texts: int | None = None,
        max_text_chars: int | None = None,
        max_total_chars: int | None = None,
        chunk_max_texts: int | None = None,
        chunk_max_text_chars: int | None = None,
        chunk_max_total_chars: int | None = None,
        profiles_path: str | os.PathLike | None = None,
        abbreviations_path: str | os.PathLike | None = None,
        log_level: str | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        python: str | os.PathLike | None = None,
        env: Mapping[str, str] | None = None,
        log_path: str | os.PathLike | None = None,
        start_timeout: float = 300.0,
        stop_timeout: float = 30.0,
    ) -> None:
        """Nothing starts until ``start()``.

        ``port``: None picks a free one at the first start and keeps it, so
        the URL stays the same across restarts. ``python``: the interpreter
        to run the server with; None is this one. ``env``: variables to add
        to, or override in, the server's environment (``CUDA_VISIBLE_DEVICES``,
        say). ``log_path``: where the server's output goes, appended to; None
        is a temporary file, deleted with this object. ``start_timeout``: how
        long the model may take to load. ``stop_timeout``: how long ``stop()``
        waits for requests in progress before ending them.
        """
        arguments = locals()
        self._settings: dict[str, object] = {
            keyword: arguments[keyword] for keyword in KEYWORDS
        }
        self.host = host
        self.port = port
        self.python = str(python) if python is not None else sys.executable
        self.env = dict(env or {})
        self.start_timeout = start_timeout
        self.stop_timeout = stop_timeout
        self._process: subprocess.Popen | None = None
        if log_path is None:
            handle, temporary = tempfile.mkstemp(prefix="mbdr-server-", suffix=".log")
            os.close(handle)
            self.log_path = Path(temporary)
            # Deleted with this object, or at exit; never while it's in use.
            weakref.finalize(self, _remove, self.log_path)
        else:
            self.log_path = Path(log_path)
        self._check(self._settings)

    # ----------------------------------------------------------------------
    # Lifecycle
    # ----------------------------------------------------------------------

    def start(self, **changes) -> Server:
        """Start the server and return once it's ready to answer, or raise
        ServerError with the end of its log. Keyword arguments change
        settings first, for this start and later ones: ``start(device=
        "cuda:1")``. Returns the server, so ``Server(...).start()`` reads."""
        if self.running:
            raise ServerError(
                f"already running at {self.url} (pid {self._process.pid}): "
                "stop() it first, or use restart()"
            )
        unknown = sorted(set(changes) - set(KEYWORDS))
        if unknown:
            raise TypeError(f"unknown setting(s) {unknown}; known: {sorted(KEYWORDS)}")
        updated = {**self._settings, **changes}
        self._check(updated)
        self._settings = updated
        if self.port is None:
            self.port = _free_port(self.host)

        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n--- mbdr.local.Server: starting at {self.url} ---\n")
            log.flush()
            self._process = subprocess.Popen(
                self.command(),
                env=self.environment(),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                # Its own session: Ctrl-C in your terminal reaches your
                # application, which stops the server, rather than both.
                start_new_session=True,
            )
        _RUNNING.add(self)
        self._wait_until_ready()
        return self

    def stop(self, force: bool = False, timeout: float | None = None) -> None:
        """Stop the server and return once its process has exited, so its
        GPU memory is free. Requests in progress finish first, for up to
        ``timeout`` seconds (default: ``stop_timeout``), and are then cut
        off; ``force=True`` cuts them off at once. Does nothing if the
        server isn't running."""
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            if force:
                process.kill()
            else:
                process.terminate()  # SIGTERM: uvicorn finishes requests, then exits
            try:
                process.wait(self.stop_timeout if timeout is None else timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self._process = None
        _RUNNING.discard(self)

    def restart(self, **changes) -> Server:
        """``stop()``, then ``start(**changes)``."""
        self.stop()
        return self.start(**changes)

    def __enter__(self) -> Server:
        if not self.running:
            self.start()
        return self

    def __exit__(self, *_exception) -> None:
        self.stop()

    # ----------------------------------------------------------------------
    # State
    # ----------------------------------------------------------------------

    @property
    def url(self) -> str:
        """Where clients reach it, the same across restarts."""
        if self.port is None:
            raise ServerError("no port yet: start() picks one")
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}"

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self.running else None

    @property
    def settings(self) -> dict[str, object]:
        """The settings the next start uses, None meaning the server's
        default."""
        return dict(self._settings)

    def command(self) -> list[str]:
        """The server's command line: ``mbdr serve`` for this port, watching
        this process so it exits if this one dies without stopping it."""
        return [
            self.python,
            "-m",
            "mbdr",
            "serve",
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--parent-pid",
            str(os.getpid()),
        ]

    def environment(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        """The server's environment: ``base`` (default: this process's)
        without its MBDR_* variables, then the settings, then ``env``."""
        base = os.environ if base is None else base
        environment = {
            name: value
            for name, value in base.items()
            if not settings.is_mbdr_variable(name)
        }
        for keyword, name in KEYWORDS.items():
            value = self._settings[keyword]
            if value is None:
                continue
            if keyword.endswith("_path"):
                value = Path(value).absolute()
            environment[settings.variable(name)] = str(value)
        environment.update(self.env)
        return environment

    def log_tail(self, lines: int = LOG_TAIL_LINES) -> str:
        """The last lines of the server's output."""
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.rstrip("\n").splitlines()[-lines:])

    def __repr__(self) -> str:
        state = f"running at {self.url}" if self.running else "stopped"
        return f"<mbdr.local.Server {state}>"

    # ----------------------------------------------------------------------
    # Internals
    # ----------------------------------------------------------------------

    def _check(self, chosen: Mapping[str, object]) -> None:
        """Catch the mistakes a start would only report after a process
        launch: a missing model, an unknown profile, a missing interpreter."""
        model_path = Path(chosen["model_path"])
        if not model_path.is_dir():
            raise ServerError(
                f"no model at {model_path.absolute()}: get one with `mbdr download`"
            )
        if not Path(self.python).exists() and _which(self.python) is None:
            raise ServerError(f"no Python interpreter at {self.python}")
        profile = chosen["model_profile"]
        if profile is not None:
            known = _profile_names(chosen["profiles_path"])
            if known is not None and profile not in known:
                raise ServerError(
                    f"no profile {profile!r}; known: {', '.join(sorted(known))}"
                )

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.start_timeout
        health = f"{self.url}/health"
        while True:
            status = self._process.poll()
            if status is not None:
                self._process = None
                _RUNNING.discard(self)
                raise ServerError(
                    f"the server exited with status {status} while starting. "
                    f"The end of its log ({self.log_path}):\n{self.log_tail()}"
                )
            if _answers(health):
                return
            if time.monotonic() > deadline:
                self.stop(force=True)
                raise ServerError(
                    f"the server wasn't ready after {self.start_timeout:g}s, so it "
                    f"was stopped. The end of its log ({self.log_path}):\n"
                    f"{self.log_tail()}"
                )
            time.sleep(_POLL_SECONDS)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

# Servers started and not yet stopped: stopped at exit, so a normal exit
# never leaves one holding a GPU, even one whose Server was dropped. (A
# killed application can't run this; its servers notice and exit.)
_RUNNING: set[Server] = set()


@atexit.register
def _stop_all() -> None:
    for server in list(_RUNNING):
        server.stop()


# Direct, never through an HTTP proxy from the environment: the server is
# on this machine, and a proxy would answer for it, or refuse.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _answers(health_url: str) -> bool:
    try:
        with _DIRECT.open(health_url, timeout=2) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False  # not listening yet, or still loading (503)


def _free_port(host: str) -> int:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.bind((host, 0))
        return probe.getsockname()[1]


def _profile_names(profiles_path) -> set[str] | None:
    """The profile names the server would know, or None if they can't be
    read here (the server will say why when it starts)."""
    try:
        from .config import load_profiles

        if profiles_path is None:
            profiles_path = Path(__file__).resolve().parent / "data" / "profiles.json"
        return set(load_profiles(profiles_path))
    except Exception:  # noqa: BLE001 -- the server reports it properly
        return None


def _which(program: str) -> str | None:
    from shutil import which

    return which(program)


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass
