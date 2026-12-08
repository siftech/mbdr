# Changelog

All notable changes to mbdr (formerly bedder). At release, rename
"Unreleased" to the version and date (`## 0.5.0 (YYYY-MM-DD)`), bump
`pyproject.toml` to match, and add a new, empty "Unreleased" above it.
`poe release` checks for the section.

## Unreleased

## 0.6.6 (2026-12-08)

mbdr is on PyPI, since 0.6.5. No change to the package's code.

### Changed

- The README's badges show the version on PyPI, and the supported Python
  versions as PyPI lists them (from the classifiers), in place of the
  badge that read `pyproject.toml` from GitHub.
- The README and `publish.yml` describe releasing now that PyPI is set
  up: push only the new version's tag. "From a wheel" is now "From PyPI",
  and the versioning section no longer quotes an old version number.

## 0.6.5 (2026-12-07)

Wording only. No change to the package's code.

### Changed

- The changelog and `docs/assets/README.md` describe mbdr's logo on its
  own terms, without naming other projects.

## 0.6.4 (2026-12-07)

A new logo. No change to the package's code.

### Changed

- The logo is redrawn as a picture beside a plain "mbdr", now in
  Montserrat SemiBold. The picture is a paragraph of
  rounded chunks in shades of purple, set flush right against a bar (the
  model), then a grid of teal cells shading dark to light (the vector).
  The square mark, the README's header images, and the social preview card
  are redrawn to match, under the same file names, so the README is
  unchanged. Upload the new social preview card in the repository's
  settings.

## 0.6.3 (2026-12-07)

The logo, redrawn after SIFT's new logo. No change to the package's code.

### Changed

- The logo follows SIFT's new logo: "mbdr" upright in Montserrat Bold on the
  band's rounded end, and dots shrinking toward the tip (the chunks) in
  place of the arcs, with the teal dot past the tip (the embedding) as
  before. The band's colors are the new logo's. The square mark, the
  README's header images, and the social preview card are redrawn to match,
  under the same file names, so the README is unchanged. Upload the new
  social preview card in the repository's settings.

## 0.6.2 (2026-12-06)

A logo. No change to the package's code.

### Added

- The logo, in SIFT's colors and the geometry of SIFT's logo: a magenta band
  narrowing to a point (text into a vector), arcs for chunk boundaries, and
  a teal point for the embedding. In `docs/assets/`: light and dark SVGs
  (the letters outlined, so no font is needed), the README's PNG renders, a
  square mark for avatars, and a 1280×640 social preview card to upload in
  the repository's settings. `docs/assets/README.md` describes each.
- The README opens with the logo, switching between light and dark with the
  reader's GitHub theme, above the badges, now centered.

## 0.6.1 (2026-12-06)

Ready for PyPI. No change to the package's code.

### Added

- Publishing to PyPI: `.github/workflows/publish.yml` runs on a version tag,
  checks the tag names `pyproject.toml`'s version, builds, checks the wheel
  and its metadata, and uploads by trusted publishing, so no token is stored
  anywhere. The upload runs in a `pypi` environment, which can require a
  reviewer.
- `tools/check_dist.py`: checks a build has one wheel and one source archive,
  that the wheel holds what mbdr needs at run time (the profiles, the
  abbreviation list, the `mbdr` command, LICENSE and NOTICE), and that it
  holds no tests, caches, or model weights: by name, and by size, since
  weights are hundreds of megabytes. Run by the publish workflow and by CI.
- `NOTICE` (copyright Smart Information Flow Technologies, LLC), shipped in
  the wheel beside `LICENSE`. `CONTRIBUTING.md`: issues welcome, pull
  requests not accepted for now. GitHub's new-issue page links to private
  vulnerability reporting.
- Package metadata for PyPI: keywords, classifiers, and a documentation link.
- CI on GitHub Actions: `poe check` on Python 3.12 and 3.13 for every push
  to `main` and every pull request, plus a job that builds the package,
  checks its PyPI metadata (`twine check --strict`), and installs the wheel
  without the server extra. Dependabot keeps the actions current.
- README badges: CI status, supported Python versions, license, and code
  style. The test list under "Development" covers every test file.

## 0.6.0 (2026-12-04)

Ready to publish. The chunker is unchanged: its version stays
`1.4.0+abbr.f978e1dd`.

### Added

- Licensed under the Apache License 2.0: `LICENSE` (the canonical text), and
  `license = "Apache-2.0"` with `license-files` in `pyproject.toml`, so the
  wheel carries the license and PyPI shows it. The README's new License
  section explains that models carry their own licenses, and that the
  server image, which bakes weights in, shouldn't be published.
- `SECURITY.md`: how to report a vulnerability privately, and how to run the
  server safely (it has no authentication, so a private network or an
  authenticating proxy).
- Project URLs in the package metadata, and absolute links in the README, so
  both work on PyPI.
- `mbdr download`: fetches a profile's model from Hugging Face at the
  profile's pinned commit, checks it against the profile (module stack,
  dimension, input length, finite and distinct vectors), and keeps it only
  if it passes, replacing an existing model (`--force`) only then. It
  explains a gated model's steps, a wrong repo or revision, and offline
  mode, and prints the `export MBDR_MODEL_PATH=…` line that serves it.
- Profiles say where their weights come from: optional `model_id`,
  `revision`, and `modules` keys. `embeddinggemma-300m` is pinned to commit
  `57c266a740f537b4dc058e1b0cda161fd15afa75`; `multilingual-e5-large` names
  its repo but isn't pinned yet, so it downloads the latest.
- `mbdr download` writes `mbdr-model.json` beside the weights (repo, commit,
  date). `/info` reports it under `weights`, and the server refuses to start
  when it names a different repo than the profile's.
- README: "Get a model", ahead of "Run it", and "Adding a model" (was
  "Swapping models"), a guide to writing a profile, key by key.
- `mbdr.local.Server`: mbdr's server as a process an application starts,
  stops, and restarts, for putting it on a GPU only while needed, moving it
  between GPUs, or swapping models. Settings are keyword arguments, one per
  `MBDR_*` variable; the application's own `MBDR_*` variables aren't passed
  on. `start()` returns once the model is loaded, or raises `ServerError`
  with the end of the server's log. `stop()` lets requests in progress
  finish (`force=True` doesn't) and returns once the process has exited, so
  the GPU's memory is free. The URL stays the same across restarts.
  Servers are stopped when the application exits, and exit by themselves
  within a second if it's killed outright. README: "From your application".
- `mbdr serve`: runs the server in the foreground, on loopback, on the best
  device the machine has. It replaces `run_metal.sh`, and is what
  `mbdr.local.Server` launches.
- `MBDR_DEVICE=auto`: CUDA, then Apple's GPU, then the CPU, whichever the
  machine has first. The default for `mbdr serve` and `Server`; the server's
  own default stays `cpu`, as the image relies on.
- `mbdr.client.chunk()`: `POST /chunk` from Python, returning the reply with
  chunk vectors decoded into arrays, and `ChunkError` for a refusal.

### Changed

- **Settings are now `MBDR_*`, not `EMBED_*`**: `MBDR_MODEL_PATH`,
  `MBDR_DEVICE`, and the rest, named after the package rather than a word
  any embedding tool might use. In 0.6 an old name still works when its new
  one isn't set, with a warning naming the new one; in 0.7 it stops
  working. `mbdr/settings.py` is the one table of them, and a test keeps the
  README's Configuration table in step with it. The `X-Embed-*` response
  headers are unchanged: they're wire protocol, and renaming them would
  break a client and server of different versions.
- Log records come from loggers named `mbdr` and `mbdr.chunk` (were
  `embedsvc` and `embedsvc.chunk`).
- `docs/chunk-spec.md` is now a public contract: the same request, reply,
  rules, defaults, and guarantees, without the internal context and
  negotiation history. It also corrects four errors: it promised
  authentication, which mbdr doesn't have; it showed `broken_quote: false`,
  which is never sent; its example named the wrong version and model; and
  it said the model always runs in bfloat16, which isn't so on CPU.
- References to internal projects removed from the README, comments, tests,
  and two changelog entries.
- `/embed` and `/embed/json` limit text length, not just count:
  `MBDR_MAX_TEXT_CHARS` (default 500,000 characters a text) and
  `MBDR_MAX_TOTAL_CHARS` (100 million a request), with the same 413 and
  messages as `/chunk`. The model reads only the start of a long text, but
  the server received and tokenized all of it. The total admits
  `embed_corpus`'s 8192-text requests even at the model's full input length;
  a single `embed()` call over 100 million characters now gets a 413, so use
  `embed_corpus` for that. `/info` publishes the limits under `embed`.
- The FastAPI app is titled `mbdr` (it was still `embedsvc`), as `/docs` shows.
- The package metadata lists the author without an email address.
- The image gets its weights with `mbdr download`, run on the locked
  dependencies (stages are now deps, fetch, runtime), so they're checked
  before they're kept, and saved by the versions that load them. **The
  `MODEL_ID` and `MODEL_REVISION` build arguments are gone:** choose a
  profile with the `MBDR_MODEL_PROFILE` build argument (and `PROFILES_FILE`
  for a profiles file of your own). The image serves the profiles file its
  weights were checked against. The Hugging Face cache is a BuildKit cache
  mount, so a code change doesn't download the weights again.
- `compose.yaml` sets `MBDR_MODEL_PROFILE` as a build argument rather than
  in `environment`, since the weights are chosen at build.
- `mbdr.__version__` comes from the installed package; it said `0.1.0`.

### Removed

- `run_metal.sh`: `poetry run mbdr serve` does the same on any machine,
  choosing the device itself.

## 0.5.0 (2026-12-03)

Renamed to **mbdr** (pronounced *embedder*), and packaged to ship as a wheel.
No change to chunking: the chunker version stays `1.4.0+abbr.f978e1dd`, so
no cached chunks are invalidated.

### Changed

- **Renamed from bedder to mbdr**: the package (`import mbdr`), the
  distribution (`pip install mbdr`), the command (`mbdr`, `python -m mbdr`),
  the image tag (`mbdr:local`), and the slow tests' variables
  (`MBDR_TEST_MODEL_PATH`, `MBDR_TEST_DEVICE`). Unchanged: every `EMBED_*`
  variable, the HTTP API, and the chunker's name and version. A genomics tool
  already uses the name bedder, including its `bedder` command.
- `profiles.json` and `abbreviations.txt` moved into the package, to
  `mbdr/data/`, so a wheel carries them and an installed server or CLI finds
  them with no repo checkout. `EMBED_PROFILES_PATH` and
  `EMBED_ABBREVIATIONS_PATH` still override them; the repo-root lookup is
  gone.
- `pyproject.toml` uses the standard `[project]` table (Poetry 2). The
  server's dependencies are now an extra, `server`, instead of a Poetry
  group, since groups never reach a wheel: `pip install "mbdr[server]"`, or
  `poetry install -E server --with dev` for development. The command line is
  declared in `[project.scripts]`.
- torch is now `>=2.8,<2.9` on every platform, up from 2.4: the range
  tested on Linux CPU and Apple GPUs.
- `requires-python = ">=3.12,<3.14"`. torch 2.8 needs triton, which supports
  Python below 3.14; with no cap, Poetry had to satisfy every future Python
  and fell back to torch 2.7.1.
- Which torch build each platform gets (Linux from the CPU-only index,
  everything else from PyPI) is now set by an optional Poetry group,
  `torch-source`, that is never installed. The server extra itself says only
  `torch>=2.8,<2.9`.
- Both Dockerfiles use Poetry 2.5.2, matching the lock file, and install the
  `server` extra.
- The conformance script's per-component tolerance follows the dtype the
  server reports: 2e-3 for float32, 5e-3 for bfloat16 or float16, where
  differences that size are expected. `--atol` still overrides it.

### Fixed

- **Two torch versions could install at once**, crashing at `import torch`
  with a missing symbol. With the per-platform split inside the server extra,
  Poetry resolved sentence-transformers' own loose torch requirement
  (`>=1.11`) separately, locked torch 2.15 beside 2.8 on every platform, and
  installed both into one directory. Moving the split into a group fixes it;
  reproduced and verified against a local package index, with a test that the
  split stays out of the extra.
- **NaN vectors on Apple GPUs.** On MPS, torch's optimized attention kernel
  ("sdpa") returns NaN for padded rows whenever a batch mixes texts of
  different lengths, even 4× apart, in float32 and bfloat16, on torch 2.7.1
  and 2.8.0. The server now loads the plain "eager" kernel on MPS, which is
  clean in every mix tested; elsewhere the default stands (sdpa is clean on
  CPU, which the Linux image runs). `/info` reports the kernel as
  `attention`, the conformance script prints it, and startup logs it.
- The conformance script ran its reference model on the server's device, so
  on Apple GPUs the reference hit the same sdpa NaNs and the comparison
  failed with `cos=nan` even against a correct server. The reference now
  runs on CPU, in float32, unless `--reference-device` says otherwise, and a
  non-finite reference is reported as such.
- **The server never returns a non-finite vector.** If the model produces NaN
  or infinity for any text, `/embed/json` and `/chunk` answer 500 and `/embed`
  ends its stream with an error frame, naming how many texts failed. Before,
  the NaNs went out as vectors, where they silently corrupt any index.
- The conformance script read `/info`'s old `device` key and crashed. It now
  reports `device_actual` and `dtype_actual`, and a test checks that every
  `/info` key it reads is one the server returns.
- The server image's build: a trailing comment on a `COPY` line (Dockerfiles
  don't allow them) made Docker look for source files named `#`, `read`, and
  so on, so the build failed from 0.3.0 on. The line is gone, since the data
  now ships inside the package.
- macOS torch no longer names `source = "pypi"`, which newer Poetry releases
  reject; omitting it resolves from PyPI the same way.

## 0.4.0 (2026-11-14)

### Added

- A command line, `bedder` (also `python -m bedder`); run `poetry install`
  once to put it on PATH. Imports nothing from the server stack, so it starts
  instantly, and works without a server or model:
  - `bedder segment [FILE]` shows how a text splits into sentences and where
    its quotations are, flagging those that span sentences. Takes
    `--language`, `--extra-abbreviation`, `--abbreviations`,
    `--atomic-single-quotes`, and `--json`; reads standard input by default.
    It calls the same segmentation function `/chunk` does.
  - `bedder abbreviations` validates a list, naming the line of any bad
    entry, and prints its count, digest, and the chunker version it gives.
    `--url` compares with a running server and exits 1 if the version
    differs, since restarting would then invalidate cached chunks.

### Changed

- README: documents `/chunk`, the abbreviation list, language rules, the
  command line, every environment variable in one table, development and
  testing, releasing, and the two versions. Fixed stale statements: `/info`
  lists five modules (ending in `Normalize`), profiles live in
  `profiles.json`, the micro-batch variable is `EMBED_ENCODE_BATCH`, Python
  is `>=3.12`, and the client example imports `embed_stream`.
- `docs/chunk-spec.md` brought up to date with the chunker as built.
- `chunker.segment_text` and `chunker.versioned` factor out segmentation and
  the version's format, shared by `/chunk` and the command line. No change
  to chunking: the chunker version stays `1.4.0`.

## 0.3.0 (2026-11-14)

### Added

- `abbreviations.txt`: the abbreviation list, as data at the repo root, read
  at startup (`EMBED_ABBREVIATIONS_PATH` overrides its location). One entry
  per line, `#` comments, matched case-sensitively. Copied into the image. It
  replaces the list that was built into `bedder/segment.py` in 0.2.0.
- `extra_abbreviations` on `/chunk`: entries added for one request, echoed
  normalized and sorted in the reply's `chunker` block. At most 1,000, each
  at most 32 characters, letters and internal full stops only.
- `/info`'s `chunk` entry reports the number of abbreviations loaded.
- `fill_margin` on `/chunk` (default 0.05, from 0 to 2): the near-tie
  preference for fuller chunks. Among candidate cuts within this much
  similarity of the lowest, the latest wins. 0 means no preference: the
  lowest wins, ties to the earliest, exactly as in 1.1.0. Reported in the
  `chunker` block as applied, to three decimals.

### Changed

- Chunker version `1.1.0` (0.2.0 shipped `1.0.0`). The reported version now
  carries the abbreviation list's digest as semver build metadata,
  `1.1.0+abbr.bda20e34`, so editing the list changes the version and
  invalidates cached chunks without anyone having to remember a bump. The
  digest covers the set of entries only; comments, order, and duplicates
  don't change it. Chunks cached under `1.0.0` are invalidated, on purpose.
- Sentence splitting:
  - Abbreviations match case-sensitively. "No. 5" holds together, and "I
    said no." now ends a sentence, which it wrongly didn't in 1.0.0.
  - A German day before a month ("am 3. Oktober", "31. Dez.") doesn't end a
    sentence. "1. FC Köln" and "2. Weltkrieg" still do; fixing those needs
    the text's language, which splitting doesn't use.
  - A spaced ellipsis (". . .") is one mark, not three sentence ends.
  - ‽ ends a sentence; ‼ ⁇ ⁈ ⁉ now need a space after them, like ! and ?,
    so "Really⁉ yes" goes on.
  - A full-width full stop between digits ("３．１４") is a decimal point.
  - A stretch with no letters or digits ("! ! !", a "***" divider, a closing
    🎉) joins the sentence before it rather than standing alone.

- Chunker version `1.2.0`:
  - Period ordinals for a stated language: with a `languages` code for de,
    da, no/nb/nn, fi, is, fo, et, lv, cs, sk, sl, hr, sr, bs, hu, or tr, a
    number of one to three digits or a valid uppercase Roman numeral before a
    full stop doesn't end a sentence ("1. FC Köln", "Wilhelm II."), while a
    year ("seit 2019.") still does. Codes match leniently ("de-AT", "deu",
    "ger"); unknown codes add no rules. Without a language, script rules
    apply, plus the German month safety net, as before.
  - The `fill_margin` preference, on by default. Under the old rule, chunks
    averaged about 70% of `max_size`.
  - A fix: a short quotation inside a sentence too long to keep whole could
    be cut and marked `broken_quote`. The clause and word splitting didn't
    know where the quotation was, so the pieces around it ran past its edges
    and it looked too long to keep. Over-long sentences now split at
    quotation edges first. Present since 1.0.0.
- Chunker version `1.3.0`: the abbreviation list, and `extra_abbreviations`,
  may hold words whose final "!" or "?" doesn't end a sentence ("Yahoo!",
  "Jeopardy!"). Such an entry applies to that mark only, so "Is it Yahoo?
  Maybe." still splits. Entries may also be several words ("Mamma Mia!"),
  matched across any whitespace, with every word required; that also makes
  entries like "Lt. Col" possible. Four names are seeded: Yahoo!, Jeopardy!,
  E!, and Mamma Mia!. The cost of an entry, as for abbreviations, is that a
  sentence really ending on it merges with the next.
- Chunker version `1.4.0`: a quotation that fits
  `max_size` is never cut. Where one straddles two sentences that don't fit
  together, the sentences split at the quotation's edges instead, so it
  keeps a chunk of its own if need be; likewise where two fitting quotations
  share a sentence. Keeping a quotation whole now outranks keeping a sentence
  whole, so a chunk boundary may fall at a quotation's edge inside a sentence
  that fits. The edges take the punctuation directly attached to the
  quotation (a comma or full stop after it, a bracket before it), so no chunk
  starts on a stray comma; a quotation exactly `max_size` long falls back to
  its bare marks. Only a quotation longer than `max_size` is cut and marked
  `broken_quote`. Through 1.3.0, the sentence boundary won and the quotation
  was cut, marked.
- Limits now follow the spec: 500,000 characters per text (a short novel,
  with headroom) and 2,000,000 per request, down from provisional values of
  2,000,000 and 20,000,000. Still set by environment.

## 0.2.0 (2026-11-14)

### Added

- `POST /chunk`: semantic chunking beside `/embed`, sharing its model and
  executor. Implements docs/chunk-spec.md as chunker `cosine`
  version `1.0.0`. The chunking itself is model-free (`bedder.segment`,
  `bedder.chunker`); `bedder.chunk_api` adapts it to the server.
- `/info` gains a `chunk` entry: the chunker's name and version, the sentence
  task, and the request limits clients split batches by.
- Request limits, set by environment: `EMBED_CHUNK_MAX_TEXTS` (10,000),
  `EMBED_CHUNK_MAX_TEXT_CHARS` (2,000,000; provisional, pending the longest
  expected document), `EMBED_CHUNK_MAX_TOTAL_CHARS` (20,000,000).
- The `multilingual-e5-large` profile gains a `sentence_similarity` task, which
  `/chunk` requires.
- Tests (`tests/`), and `poe` tasks: `format`, `format-check`,
  `lint`, `lint-fix`, `test`, `test-slow`, `check`, `release`, `tag`,
  `archive`. `poe test` runs everything that needs no weights; `poe test-slow`
  runs the real-model tests, given `BEDDER_TEST_MODEL_PATH`.

### Beyond the spec

- `/chunk` also accepts `task`, `dtype`, and `dim` for `chunk_vectors`,
  exactly as `/embed` does; the reply's `vectors` block reports them, plus the
  exact `prompt` applied.
- The `chunker` block also records `compute_dtype`, since it affects the
  similarities and so belongs in the cache key.

## 0.1.0

- The streaming embedding service: `/embed` (framed binary), `/embed/json`,
  `/health`, `/info`; the client; profiles in `profiles.json`.
