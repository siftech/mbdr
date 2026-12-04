"""The ``mbdr`` command line: segment and abbreviations."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from mbdr.abbreviations import DEFAULT
from mbdr.chunker import versioned
from mbdr.cli import main

REPO = Path(__file__).resolve().parent.parent


def run(*args: str, stdin: str = "") -> tuple[int, str, str]:
    """main() in-process: (exit status, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        with mock.patch("sys.stdin", io.StringIO(stdin)):
            try:
                status = main(list(args))
            except SystemExit as exc:  # argparse's own usage errors
                status = exc.code
    return status, out.getvalue(), err.getvalue()


def segment_json(*args: str, stdin: str = "") -> dict:
    status, out, _ = run("segment", "--json", *args, stdin=stdin)
    assert status == 0
    return json.loads(out)


# --------------------------------------------------------------------------
# mbdr segment
# --------------------------------------------------------------------------


def test_segment_lists_numbered_sentences():
    status, out, _ = run("segment", "--text", "First one. Second one!")
    assert status == 0
    assert "2 sentences:" in out
    assert "[0:10]" in out and "First one." in out
    assert "[11:22]" in out and "Second one!" in out


def test_segment_reads_a_file_or_standard_input(tmp_path):
    path = tmp_path / "text.txt"
    path.write_text("Aus der Datei. Zweiter Satz.", encoding="utf-8")
    assert len(segment_json(str(path))["sentences"]) == 2
    assert len(segment_json(stdin="From stdin. Twice.")["sentences"]) == 2


def test_segment_applies_a_stated_language():
    text = "Der 1. FC Köln gewann. Danach feierten sie."
    assert len(segment_json("--text", text)["sentences"]) == 3
    report = segment_json("--text", text, "--language", "de-AT")
    assert len(report["sentences"]) == 2
    assert report["period_ordinals"] is True


def test_segment_takes_extra_abbreviations():
    text = "Ask Cmdr. Ruiz about it. Then leave."
    assert len(segment_json("--text", text)["sentences"]) == 3
    extra = segment_json("--text", text, "--extra-abbreviation", "Cmdr.")
    assert len(extra["sentences"]) == 2


def test_segment_rejects_an_entry_that_could_never_match():
    status, _, err = run("segment", "--text", "x", "--extra-abbreviation", "B52")
    assert status == 2
    assert "--extra-abbreviation" in err


def test_segment_shows_quotations_and_the_sentences_they_span():
    text = "He said “Stop here. Go now.” Then he left."
    report = segment_json("--text", text)
    (quotation,) = report["quotations"]
    assert quotation["text"] == "“Stop here. Go now.”"
    assert quotation["sentences"] == [1, 2]
    _, out, _ = run("segment", "--text", text)
    assert "(spans sentences 1-2)" in out


def test_segment_notes_an_unsegmented_script():
    report = segment_json("--text", "ประเทศไทยมีประชากรมาก กรุงเทพเป็นเมืองหลวง")
    assert report["script"] == "Thai" and report["unsegmented"] is True
    _, out, _ = run("segment", "--text", "ประเทศไทยมีประชากรมาก")
    assert "unsegmented" in out


def test_segment_matches_what_chunk_would_split():
    # The CLI and /chunk share one segmentation function, so they agree.
    from mbdr.chunker import segment_text

    text = "Wilhelm II. Kaiser. Seit 2019. Danach am 3. Oktober."
    _, _, sentences = segment_text(text, DEFAULT.entries, "de")
    report = segment_json("--text", text, "--language", "de")
    assert [[s["start"], s["end"]] for s in report["sentences"]] == [
        [span.start, span.end] for span in sentences
    ]


def test_a_missing_file_is_an_error_not_a_traceback():
    status, _, err = run("segment", "/no/such/file.txt")
    assert status == 2
    assert err.startswith("mbdr: error:")


# --------------------------------------------------------------------------
# mbdr abbreviations
# --------------------------------------------------------------------------


def test_abbreviations_reports_the_servers_list_and_version():
    status, out, _ = run("abbreviations")
    assert status == 0
    assert f"{len(DEFAULT.entries)} entries, digest {DEFAULT.digest}" in out
    assert f"version:  {versioned(DEFAULT.digest)}" in out


def test_abbreviations_checks_another_file_and_lists_it(tmp_path):
    path = tmp_path / "edited.txt"
    path.write_text("# an edited list\nDr\nYahoo!\nMamma Mia!\n", encoding="utf-8")
    status, out, _ = run("abbreviations", "--file", str(path), "--list")
    assert status == 0
    assert "3 entries" in out
    assert DEFAULT.digest not in out  # a different list, a different version
    for entry in ("Dr", "Yahoo!", "Mamma Mia!"):
        assert f"  {entry}\n" in out


def test_a_broken_list_names_its_line(tmp_path):
    path = tmp_path / "broken.txt"
    path.write_text("Dr\nMr\nB52\n", encoding="utf-8")
    status, _, err = run("abbreviations", "--file", str(path))
    assert status == 2
    assert f"{path}:3:" in err


class _Info(BaseHTTPRequestHandler):
    version = ""

    def do_GET(self):  # noqa: N802 (the http.server API)
        body = json.dumps({"chunk": {"version": self.version}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass  # keep test output quiet


@contextlib.contextmanager
def fake_server(version: str):
    handler = type("Handler", (_Info,), {"version": version})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_the_same_version_as_the_server_exits_zero():
    with fake_server(versioned(DEFAULT.digest)) as url:
        status, out, _ = run("abbreviations", "--url", url)
    assert status == 0
    assert "nothing cached is invalidated" in out


def test_a_different_version_from_the_server_exits_one():
    with fake_server("1.4.0+abbr.00000000") as url:
        status, out, _ = run("abbreviations", "--url", url)
    assert status == 1
    assert "every chunk clients have cached" in out


def test_an_unreachable_server_is_an_error():
    status, _, err = run("abbreviations", "--url", "http://127.0.0.1:9")
    assert status == 2
    assert "couldn't read" in err


# --------------------------------------------------------------------------
# As installed
# --------------------------------------------------------------------------


def python(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


def test_python_dash_m_mbdr_runs_the_cli():
    result = python("-m", "mbdr", "segment", "--text", "One. Two.")
    assert result.returncode == 0, result.stderr
    assert "2 sentences:" in result.stdout


def test_the_cli_never_imports_the_server_stack():
    code = (
        "import sys; from mbdr.cli import main; "
        "main(['segment', '--text', 'One. Two.']); main(['abbreviations']); "
        "heavy = [m for m in sys.modules if m.split('.')[0] in "
        "('fastapi', 'torch', 'sentence_transformers', 'transformers')]; "
        "print('HEAVY', heavy)"
    )
    result = python("-c", code)
    assert result.returncode == 0, result.stderr
    assert "HEAVY []" in result.stdout


def test_piping_into_head_is_not_an_error(tmp_path):
    # Enough output to fill the pipe, then the reader goes away, as `| head`
    # does: no traceback, and a clean exit. (The text goes in a file: as one
    # command-line argument it would pass Linux's 128 KB limit.)
    path = tmp_path / "long.txt"
    path.write_text(
        " ".join(f"Sentence number {index} is here." for index in range(5_000)),
        encoding="utf-8",
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "mbdr", "segment", "--json", str(path)],
        cwd=REPO,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    process.stdout.read(100)
    process.stdout.close()
    stderr = process.stderr.read().decode()
    process.wait(timeout=60)
    assert "Traceback" not in stderr
    assert process.returncode == 0


def test_a_given_list_works_without_a_default_one(tmp_path):
    # As in the consumer image, where abbreviations.txt isn't shipped: point
    # the default somewhere missing, and a given file still loads.
    path = tmp_path / "list.txt"
    path.write_text("Dr\n", encoding="utf-8")
    env = {**os.environ, "MBDR_ABBREVIATIONS_PATH": "/no/such"}
    result = python("-m", "mbdr", "abbreviations", "--file", str(path), env=env)
    assert result.returncode == 0, result.stderr
    assert "1 entry," in result.stdout
