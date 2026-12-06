"""``mbdr.local.Server`` and ``mbdr serve``: starting, stopping, restarting,
and cleaning up, with real processes, against a stand-in for uvicorn
(tests/standin/uvicorn.py) so no model or torch is needed.

What a real start adds, loading the model, is the slow part of a restart;
these tests cover everything around it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

import mbdr
import pytest
from mbdr import cli, local, settings
from mbdr.local import Server, ServerError

STANDIN = Path(__file__).resolve().parent / "standin"
PACKAGE_ROOT = Path(mbdr.__file__).resolve().parent.parent
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="process groups and signals are POSIX here"
)


def get(url: str, timeout: float = 5.0) -> dict:
    with DIRECT.open(url, timeout=timeout) as response:
        return json.load(response)


def alive(pid: int) -> bool:
    """True while ``pid`` runs. A zombie (exited, not yet reaped by
    whichever process adopted it) counts as gone."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        return stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    return True


def standin_env(**extra: str) -> dict[str, str]:
    path = os.pathsep.join([str(STANDIN), str(PACKAGE_ROOT)])
    return {"PYTHONPATH": path, **extra}


@pytest.fixture
def model_dir(tmp_path) -> Path:
    path = tmp_path / "model"
    path.mkdir()
    return path


@pytest.fixture
def make_server(model_dir):
    """Servers for a test, all stopped at its end."""
    made: list[Server] = []

    def make(**options) -> Server:
        options.setdefault("env", standin_env())
        options.setdefault("start_timeout", 20)
        server = Server(model_dir, **options)
        made.append(server)
        return server

    yield make
    for server in made:
        server.stop(force=True)


# --------------------------------------------------------------------------
# Start, stop, restart
# --------------------------------------------------------------------------


def test_start_returns_once_ready_and_stop_once_exited(make_server):
    server = make_server(env=standin_env(MBDR_TEST_STANDIN_LOAD_SECONDS="1"))
    began = time.monotonic()
    server.start()
    assert time.monotonic() - began >= 1  # waited for "loading"
    assert server.running and alive(server.pid)
    assert get(f"{server.url}/health") == {"status": "ok"}

    pid = server.pid
    server.stop()
    assert not server.running and server.pid is None
    assert not alive(pid)  # so its GPU memory is free
    server.stop()  # a second stop does nothing


def test_the_server_gets_its_settings_and_not_the_parents(make_server, monkeypatch):
    # Stray settings in the application's environment, old names and new,
    # must not override the arguments.
    monkeypatch.setenv("MBDR_DEVICE", "mps")
    monkeypatch.setenv("EMBED_ENCODE_BATCH", "1")
    monkeypatch.setenv("MBDR_TEST_PASSED_THROUGH", "yes")
    server = make_server(
        device="cuda:1",
        encode_batch=64,
        env=standin_env(CUDA_VISIBLE_DEVICES="1"),
    ).start()
    seen = get(f"{server.url}/settings")
    environment = seen["environment"]
    assert environment["MBDR_DEVICE"] == "cuda:1"
    assert environment["MBDR_ENCODE_BATCH"] == "64"
    assert "EMBED_ENCODE_BATCH" not in environment
    assert environment["MBDR_MODEL_PATH"] == str(
        Path(server.settings["model_path"]).absolute()
    )
    assert "MBDR_MAX_TEXTS" not in environment  # unset: the server's default
    assert environment["MBDR_TEST_PASSED_THROUGH"] == "yes"  # not a setting
    assert environment["CUDA_VISIBLE_DEVICES"] == "1"
    assert environment["HF_HUB_OFFLINE"] == "1"  # mbdr serve never downloads
    assert seen["app"] == "mbdr.server:app"
    assert seen["options"]["workers"] == 1


def test_restart_keeps_the_url_and_changes_only_what_it_names(make_server):
    server = make_server(device="cuda:0", encode_batch=16).start()
    url, first_pid = server.url, server.pid
    server.restart(device="cuda:1")
    assert server.url == url
    assert server.pid != first_pid and not alive(first_pid)
    environment = get(f"{server.url}/settings")["environment"]
    assert environment["MBDR_DEVICE"] == "cuda:1"
    assert environment["MBDR_ENCODE_BATCH"] == "16"
    server.stop()
    server.start()  # the change stays for later starts
    assert get(f"{server.url}/settings")["environment"]["MBDR_DEVICE"] == "cuda:1"


def test_starting_twice_is_an_error(make_server):
    server = make_server().start()
    with pytest.raises(ServerError, match="already running"):
        server.start()


def test_a_with_block_stops_it(make_server):
    server = make_server()
    with server as running:
        pid = running.pid
        assert running.running
    assert not alive(pid)


def test_two_servers_run_side_by_side(make_server):
    first, second = make_server().start(), make_server().start()
    assert first.url != second.url
    assert get(f"{first.url}/health") == get(f"{second.url}/health")


# --------------------------------------------------------------------------
# Stopping with requests in progress
# --------------------------------------------------------------------------


def slow_request(url: str, results: list) -> threading.Thread:
    def call():
        try:
            results.append(get(f"{url}/slow"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            results.append(exc)

    thread = threading.Thread(target=call)
    thread.start()
    time.sleep(0.3)  # in progress
    return thread


def test_stop_lets_requests_in_progress_finish(make_server):
    server = make_server().start()
    results: list = []
    request = slow_request(server.url, results)
    server.stop()
    request.join()
    assert results == [{"finished": True}]


def test_force_cuts_requests_off(make_server):
    server = make_server().start()
    results: list = []
    request = slow_request(server.url, results)
    began = time.monotonic()
    server.stop(force=True)
    assert time.monotonic() - began < 1
    request.join()
    assert isinstance(results[0], Exception)


def test_a_server_that_wont_stop_is_killed_after_the_timeout(make_server):
    server = make_server(env=standin_env(MBDR_TEST_STANDIN="ignore-term")).start()
    pid = server.pid
    began = time.monotonic()
    server.stop(timeout=0.5)
    assert 0.5 <= time.monotonic() - began < 5
    assert not alive(pid)


# --------------------------------------------------------------------------
# Failures say why
# --------------------------------------------------------------------------


def test_a_server_that_fails_to_start_raises_with_its_log(make_server):
    server = make_server(env=standin_env(MBDR_TEST_STANDIN="fail"))
    with pytest.raises(ServerError, match="exited with status 3") as raised:
        server.start()
    assert "is org/other, not this profile's" in str(raised.value)
    assert not server.running


def test_a_server_too_slow_to_start_is_stopped(make_server):
    server = make_server(
        env=standin_env(MBDR_TEST_STANDIN_LOAD_SECONDS="30"),
        start_timeout=1,
    )
    with pytest.raises(ServerError, match="wasn't ready after 1s"):
        server.start()
    assert not server.running


def test_mistakes_are_caught_before_a_launch(model_dir, tmp_path):
    with pytest.raises(ServerError, match="no model at"):
        Server(tmp_path / "missing")
    with pytest.raises(ServerError, match="no profile 'nope'"):
        Server(model_dir, model_profile="nope")
    with pytest.raises(ServerError, match="no Python interpreter"):
        Server(model_dir, python=tmp_path / "no-python")
    with pytest.raises(TypeError):
        Server(model_dir, encode_bacth=8)
    with pytest.raises(TypeError, match="unknown setting"):
        Server(model_dir).start(encode_bacth=8)


def test_the_keywords_are_the_settings_table():
    # One keyword per server setting, named by the table's rule, so the
    # README's MBDR_* table documents Server too.
    expected = {
        setting.keyword for setting in settings.SETTINGS.values() if setting.server
    }
    assert set(local.KEYWORDS) == expected
    parameters = Server.__init__.__code__.co_varnames
    assert expected <= set(parameters)


# --------------------------------------------------------------------------
# An application killed outright doesn't leave its server running
# --------------------------------------------------------------------------


APPLICATION = """
import sys, time
from mbdr.local import Server
server = Server(sys.argv[1], env={"PYTHONPATH": sys.argv[2]}).start()
print(server.pid, flush=True)
time.sleep(60)
"""


def test_a_server_exits_when_its_application_is_killed(model_dir):
    pythonpath = os.pathsep.join([str(STANDIN), str(PACKAGE_ROOT)])
    application = subprocess.Popen(
        [sys.executable, "-c", APPLICATION, str(model_dir), pythonpath],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(PACKAGE_ROOT)},
    )
    server_pid = int(application.stdout.readline())
    assert alive(server_pid)
    application.send_signal(signal.SIGKILL)  # no cleanup can run
    application.wait()
    deadline = time.monotonic() + 5
    while alive(server_pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not alive(server_pid)


# --------------------------------------------------------------------------
# mbdr serve
# --------------------------------------------------------------------------


@pytest.fixture
def fake_uvicorn(monkeypatch):
    """Records what mbdr serve would run, and the environment it set."""
    calls: list[dict] = []
    module = types.ModuleType("uvicorn")
    module.run = lambda app, **options: calls.append(
        {"app": app, "options": options, "environment": dict(os.environ)}
    )
    monkeypatch.setitem(sys.modules, "uvicorn", module)
    # The rest of the server extra need only be findable: serve checks, and
    # the fake run() never imports the server.
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *rest: (
            types.SimpleNamespace(name=name)
            if name in cli.SERVER_MODULES
            else real_find_spec(name, *rest)
        ),
    )
    # mbdr serve sets os.environ for the server: give it a copy to change.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in list(os.environ):
        if settings.is_mbdr_variable(name):
            del os.environ[name]
    return calls


def test_serve_runs_one_worker_on_loopback_with_the_options(fake_uvicorn, model_dir):
    status = cli.main(["serve", "--model-path", str(model_dir), "--device", "mps"])
    assert status == cli.EXIT_OK
    (call,) = fake_uvicorn
    assert call["app"] == "mbdr.server:app"
    assert call["options"]["host"] == "127.0.0.1"
    assert call["options"]["port"] == 8080
    assert call["options"]["workers"] == 1
    environment = call["environment"]
    assert environment["MBDR_MODEL_PATH"] == str(model_dir)
    assert environment["MBDR_DEVICE"] == "mps"
    assert environment["MBDR_MODEL_PROFILE"] == "embeddinggemma-300m"
    assert environment["HF_HUB_OFFLINE"] == "1"


def test_serve_defaults_to_auto_and_the_environment(fake_uvicorn, model_dir):
    os.environ["MBDR_MODEL_PATH"] = str(model_dir)
    os.environ["MBDR_MODEL_PROFILE"] = "multilingual-e5-large"
    assert cli.main(["serve"]) == cli.EXIT_OK
    environment = fake_uvicorn[0]["environment"]
    assert environment["MBDR_DEVICE"] == "auto"
    assert environment["MBDR_MODEL_PROFILE"] == "multilingual-e5-large"


def test_serve_without_a_model_says_how_to_get_one(fake_uvicorn, tmp_path, capsys):
    status = cli.main(["serve", "--model-path", str(tmp_path / "none")])
    assert status == cli.EXIT_ERROR
    assert "mbdr download" in capsys.readouterr().err
    assert fake_uvicorn == []


def test_serve_without_the_server_extra_names_what_is_missing(
    monkeypatch, model_dir, capsys
):
    # As found on a machine with uvicorn but not FastAPI: a partial install.
    absent = {"fastapi", "torch"}
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *rest: None if name in absent else types.SimpleNamespace(),
    )
    status = cli.main(["serve", "--model-path", str(model_dir)])
    error = capsys.readouterr().err
    assert status == cli.EXIT_ERROR
    assert "(fastapi, torch missing)" in error and "mbdr[server]" in error


def test_serve_exits_at_once_if_its_parent_is_already_gone(model_dir):
    # A parent ID that isn't ours: as if orphaned before the watch began.
    pythonpath = os.pathsep.join([str(STANDIN), str(PACKAGE_ROOT)])
    finished = subprocess.run(
        [
            sys.executable,
            "-m",
            "mbdr",
            "serve",
            "--model-path",
            str(model_dir),
            "--port",
            "0",
            "--parent-pid",
            "1",
        ],
        env={**os.environ, "PYTHONPATH": pythonpath},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert finished.returncode == cli.EXIT_ERROR
    assert "parent process 1 is gone" in finished.stderr
