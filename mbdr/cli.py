"""The ``mbdr`` command line: get a model, run the server, and look at
segmentation and the abbreviation list.

    mbdr download                a profile's model, checked, for the server
    mbdr serve                   the server, on this machine's best device
    mbdr segment FILE            how a text splits into sentences, and why
    mbdr abbreviations --url U   the version a list gives, against a server

Also ``python -m mbdr``. Imports nothing from the server stack (FastAPI,
torch, sentence-transformers) at startup, so it starts instantly and runs
wherever the package is installed, server extra or not; only ``download``
and ``serve`` need the extra, and import it when they run. The abbreviation list loads
only when a command needs it, so a broken default can't stop a command that
was given another list.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import urllib.error
import urllib.request

from . import settings

EXIT_OK = 0
EXIT_DIFFERS = 1  # abbreviations --url: the server reports another version
EXIT_ERROR = 2  # bad input, a broken list, an unreachable server


class _Failure(Exception):
    """Reported as "mbdr: error: ..." with exit status 2."""


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return args.command(args)
    except _Failure as exc:
        print(f"mbdr: error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except BrokenPipeError:
        # Piped into something that stopped reading (`| head`): not an error.
        # Point stdout at devnull so the exit-time flush doesn't raise again,
        # as the Python documentation recommends for SIGPIPE.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return EXIT_OK


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mbdr",
        description=(
            "Get a model for mbdr's server, run it, and look at its "
            "segmentation and abbreviation list."
        ),
    )
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    download = commands.add_parser(
        "download",
        help="download a profile's model from Hugging Face, check it, save it",
        description=(
            "Download the model a profile names (its model_id, at its "
            "revision) from Hugging Face, check it against the profile, and "
            "save it where the server loads it. Needs the server extra. A "
            "model without a profile can't be served: add one first (see "
            '"Adding a model" in the README).'
        ),
    )
    download.add_argument(
        "--profile",
        help="the profile whose model to get (default: $MBDR_MODEL_PROFILE, "
        "or embeddinggemma-300m)",
    )
    download.add_argument(
        "--to",
        metavar="DIR",
        help="where to save it (default: $MBDR_MODEL_PATH, or ./model)",
    )
    download.add_argument(
        "--revision",
        help="a commit, branch, or tag instead of the profile's revision",
    )
    download.add_argument(
        "--force",
        action="store_true",
        help="replace DIR if it exists, once the new download passes its checks",
    )
    download.set_defaults(command=_download)

    serve = commands.add_parser(
        "serve",
        help="run the server",
        description=(
            "Run the server in the foreground, until Ctrl-C. Options override "
            "the MBDR_* environment; every other setting comes from it (see "
            '"Configuration" in the README). Never reaches the network: get '
            "the model first with mbdr download. Needs the server extra."
        ),
    )
    serve.add_argument(
        "--model-path",
        metavar="DIR",
        help="the model to serve (default: $MBDR_MODEL_PATH, or ./model, where "
        "mbdr download saves)",
    )
    serve.add_argument(
        "--profile",
        help="its profile (default: $MBDR_MODEL_PROFILE, or embeddinggemma-300m)",
    )
    serve.add_argument(
        "--device",
        help="cuda, cuda:N, mps, cpu, or auto: the first of those this machine "
        "has (default: $MBDR_DEVICE, or auto)",
    )
    serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="the address to listen on (default: 127.0.0.1, this machine only; "
        "see SECURITY.md before widening it)",
    )
    serve.add_argument("--port", type=int, default=8080, help="(default: 8080)")
    # For mbdr.local.Server: exit when this process does, so a server whose
    # app was killed outright doesn't go on holding a GPU.
    serve.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    serve.set_defaults(command=_serve)

    segment = commands.add_parser(
        "segment",
        help="show how a text splits into sentences, and its quotations",
        description=(
            "Show how a text splits into sentences, and where its quotations "
            "are -- the first step of /chunk, which decides every boundary a "
            "chunk can have. Needs no server and no model."
        ),
    )
    segment.add_argument(
        "file",
        nargs="?",
        default="-",
        help="a UTF-8 text file; '-' or nothing reads standard input",
    )
    segment.add_argument("--text", help="the text itself, instead of a file")
    segment.add_argument(
        "--language",
        help="the text's language code, as /chunk takes it ('de', 'de-AT', ...)",
    )
    segment.add_argument(
        "--extra-abbreviation",
        action="append",
        default=[],
        metavar="ENTRY",
        help="an entry to add for this run, as extra_abbreviations (repeatable)",
    )
    segment.add_argument(
        "--abbreviations",
        metavar="PATH",
        help="use this list instead of the one shipped with mbdr",
    )
    segment.add_argument(
        "--atomic-single-quotes",
        action="store_true",
        help="count '...' and ‘...’ as quotations, as the /chunk option does",
    )
    segment.add_argument("--json", action="store_true", help="print JSON instead")
    segment.set_defaults(command=_segment)

    abbreviations = commands.add_parser(
        "abbreviations",
        help="check an abbreviation list and the version it gives",
        description=(
            "Validate an abbreviation list and print the chunker version the "
            "server will report with it. Every edit changes that version, and "
            "with it every chunk clients have cached: check before restarting."
        ),
    )
    abbreviations.add_argument(
        "--file",
        metavar="PATH",
        help="the list to check (default: the one the server loads)",
    )
    abbreviations.add_argument(
        "--url",
        help=(
            "also compare with a running server, e.g. http://localhost:8080; "
            "exits 1 if its version differs"
        ),
    )
    abbreviations.add_argument(
        "--list", action="store_true", help="print the entries, sorted"
    )
    abbreviations.set_defaults(command=_abbreviations)
    return parser


# --------------------------------------------------------------------------
# mbdr download
# --------------------------------------------------------------------------


def _download(args: argparse.Namespace) -> int:
    from pathlib import Path

    try:
        from .config import PROFILES
        from .download import DownloadError, download
    except ValueError as exc:  # ProfileError: a broken profiles file
        raise _Failure(str(exc)) from exc

    profile_name = _model_profile(args)
    profile = PROFILES.get(profile_name)
    if profile is None:
        raise _Failure(
            f"no profile {profile_name!r}; known: {', '.join(sorted(PROFILES))}. "
            'To serve another model, add a profile first: see "Adding a model" '
            "in the README"
        )
    destination = Path(args.to or _local_model_path()).absolute()
    try:
        record = download(
            profile,
            destination,
            revision=args.revision,
            force=args.force,
        )
    except DownloadError as exc:
        raise _Failure(str(exc)) from exc

    checked = record["checked"]
    print(
        f"\nSaved {record['model_id']} ({record['commit'][:12]}) to "
        f"{destination}:\n  {checked['dim']} dimensions, "
        f"{' -> '.join(checked['modules'])}\n"
        "\nServe it with:\n"
        f"  export MBDR_MODEL_PATH={destination}"
    )
    if profile.name != "embeddinggemma-300m":
        print(f"  export MBDR_MODEL_PROFILE={profile.name}")
    return EXIT_OK


def _model_profile(args: argparse.Namespace) -> str:
    """--profile, else $MBDR_MODEL_PROFILE, else the default profile."""
    return args.profile or settings.read("MODEL_PROFILE")


def _local_model_path() -> str:
    """$MBDR_MODEL_PATH, else ./model: not the server's default, /opt/model,
    which is the image's."""
    return settings.read("MODEL_PATH", default="model")


# --------------------------------------------------------------------------
# mbdr serve
# --------------------------------------------------------------------------

# How often a server started by mbdr.local.Server checks its parent is alive.
PARENT_CHECK_SECONDS = 0.5
# What the server imports from the server extra.
SERVER_MODULES = ("uvicorn", "fastapi", "pydantic", "torch", "sentence_transformers")


def _serve(args: argparse.Namespace) -> int:
    from pathlib import Path

    model_path = Path(args.model_path or _local_model_path()).absolute()
    if not model_path.is_dir():
        raise _Failure(
            f"no model at {model_path}: get one with `mbdr download`, or "
            "point --model-path at one"
        )
    # All of them, found without importing (torch takes seconds): a partial
    # install would otherwise fail deep inside uvicorn's import of the app.
    missing = [
        module for module in SERVER_MODULES if importlib.util.find_spec(module) is None
    ]
    if missing:
        raise _Failure(
            f"mbdr serve needs the server's dependencies ({', '.join(missing)} "
            'missing): pip install "mbdr[server]" (or poetry install -E server)'
        )
    import uvicorn

    # The server reads its settings from the environment when it's imported,
    # which is below: set the ones given here first.
    os.environ[settings.variable("MODEL_PATH")] = str(model_path)
    os.environ[settings.variable("MODEL_PROFILE")] = _model_profile(args)
    os.environ[settings.variable("DEVICE")] = args.device or settings.read(
        "DEVICE", default="auto"
    )
    # The model is local; nothing at runtime should reach the network.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if args.parent_pid is not None:
        _exit_with_parent(args.parent_pid)

    # One worker: each would load its own copy of the model, and they'd
    # contend for the device.
    uvicorn.run(
        "mbdr.server:app",
        host=args.host,
        port=args.port,
        workers=1,
        timeout_keep_alive=75,
        log_level=settings.read("LOG_LEVEL").lower(),
    )
    return EXIT_OK


def _exit_with_parent(parent_pid: int) -> None:
    """Exit as soon as the process that started this one is gone.

    A parent that's killed outright (SIGKILL, a crash) never gets to stop
    its server, which would go on holding a GPU's memory. Polling the parent
    is portable where Linux's PR_SET_PDEATHSIG isn't: an orphan is adopted
    by another process, so its parent ID changes.
    """
    import threading
    import time

    def watch() -> None:
        while os.getppid() == parent_pid:
            time.sleep(PARENT_CHECK_SECONDS)
        print(
            f"mbdr serve: parent process {parent_pid} is gone; exiting",
            file=sys.stderr,
            flush=True,
        )
        os._exit(EXIT_ERROR)

    if os.getppid() != parent_pid:
        watch()  # already orphaned: exit now
    threading.Thread(target=watch, name="parent-watch", daemon=True).start()


# --------------------------------------------------------------------------
# mbdr segment
# --------------------------------------------------------------------------


def _segment(args: argparse.Namespace) -> int:
    from . import abbreviations as abbreviation_module
    from .chunker import segment_text
    from .segment import find_quotations, writes_period_ordinals

    text = _read_text(args)
    listed = _abbreviation_list(args.abbreviations)
    try:
        extra = abbreviation_module.normalize_extra(args.extra_abbreviation)
    except ValueError as exc:
        raise _Failure(f"--extra-abbreviation: {exc}") from exc

    entries = listed.entries | frozenset(extra)
    script, unsegmented, sentences = segment_text(text, entries, args.language)
    quotations = find_quotations(text, args.atomic_single_quotes)
    report = {
        "script": script,
        "unsegmented": unsegmented,
        "language": args.language,
        "period_ordinals": writes_period_ordinals(args.language),
        "sentences": [
            {"start": span.start, "end": span.end, "text": text[span.start : span.end]}
            for span in sentences
        ],
        "quotations": [
            {
                "start": quotation.start,
                "end": quotation.end,
                "text": text[quotation.start : quotation.end],
                "sentences": [
                    number
                    for number, span in enumerate(sentences, start=1)
                    if span.start < quotation.end and quotation.start < span.end
                ],
            }
            for quotation in quotations
        ],
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_segmentation(report)
    return EXIT_OK


def _read_text(args: argparse.Namespace) -> str:
    if args.text is not None:
        return args.text
    if args.file == "-":
        return sys.stdin.read()
    try:
        with open(args.file, encoding="utf-8") as handle:
            return handle.read()
    except OSError as exc:
        raise _Failure(str(exc)) from exc


def _print_segmentation(report: dict) -> None:
    language = report["language"]
    if language is None:
        rules = "not stated (script rules only)"
    elif report["period_ordinals"]:
        rules = f"{language} (period ordinals apply)"
    else:
        rules = f"{language} (adds no rules)"
    print(f"script:    {report['script'] or 'none (no letters)'}")
    print(f"language:  {rules}")
    if report["unsegmented"]:
        print(
            "           unsegmented: no sentence splitting for this script, so "
            "/chunk splits it by the last-resort rules"
        )

    sentences = report["sentences"]
    print(f"\n{len(sentences)} sentence{'s' if len(sentences) != 1 else ''}:")
    width = len(str(len(sentences)))
    for number, sentence in enumerate(sentences, start=1):
        span = f"[{sentence['start']}:{sentence['end']}]"
        print(f"  {number:>{width}}  {span:<15} {_one_line(sentence['text'])}")

    quotations = report["quotations"]
    if quotations:
        print(f"\n{len(quotations)} quotation{'s' if len(quotations) != 1 else ''}:")
        for quotation in quotations:
            span = f"[{quotation['start']}:{quotation['end']}]"
            numbers = quotation["sentences"]
            across = (
                f"  (spans sentences {numbers[0]}-{numbers[-1]})"
                if len(numbers) > 1
                else ""
            )
            print(f"  {span:<15} {_one_line(quotation['text'], 60)}{across}")


def _one_line(text: str, limit: int = 0) -> str:
    """Line breaks shown as ⏎, so each span stays on one line of output."""
    shown = text.replace("\r\n", "⏎").replace("\n", "⏎")
    if limit and len(shown) > limit:
        shown = shown[: limit - 1] + "…"
    return shown


# --------------------------------------------------------------------------
# mbdr abbreviations
# --------------------------------------------------------------------------


def _abbreviations(args: argparse.Namespace) -> int:
    from .chunker import versioned

    listed = _abbreviation_list(args.file)
    version = versioned(listed.digest)
    count = len(listed.entries)
    noun = "entry" if count == 1 else "entries"
    print(f"{listed.source}: {count} {noun}, digest {listed.digest}")
    print(f"version:  {version}")
    if args.list:
        for entry in sorted(listed.entries):
            print(f"  {entry}")

    if args.url is None:
        return EXIT_OK
    reported = _server_version(args.url)
    if reported == version:
        print(f"server:   {reported} (the same; nothing cached is invalidated)")
        return EXIT_OK
    print(f"server:   {reported}")
    print(
        "\nThe server reports a different version. Restarting it with this "
        "list\nchanges its version, and with it every chunk clients have cached."
    )
    return EXIT_DIFFERS


def _abbreviation_list(path: str | None):
    """The list a command works with: the server's own, or the file at path."""
    if path is not None and "mbdr.abbreviations" not in sys.modules:
        # Load the given file as the default, so a missing or broken default
        # can't stop us checking another -- in the consumer image, there is
        # no default at all.
        os.environ[settings.variable("ABBREVIATIONS_PATH")] = path
    try:
        from . import abbreviations
    except (ValueError, OSError) as exc:
        raise _Failure(str(exc)) from exc
    if path is None:
        return abbreviations.DEFAULT
    try:
        return abbreviations.load(path)
    except (ValueError, OSError) as exc:
        raise _Failure(str(exc)) from exc


def _server_version(url: str) -> str:
    info_url = url.rstrip("/") + "/info"
    try:
        with urllib.request.urlopen(info_url, timeout=10) as response:
            info = json.load(response)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise _Failure(f"couldn't read {info_url}: {exc}") from exc
    try:
        return info["chunk"]["version"]
    except (KeyError, TypeError) as exc:
        raise _Failure(
            f"{info_url} has no chunk.version: is that a mbdr server with /chunk?"
        ) from exc
