<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/siftech/mbdr/main/docs/assets/mbdr-logo-dark.png">
    <img alt="mbdr" src="https://raw.githubusercontent.com/siftech/mbdr/main/docs/assets/mbdr-logo-light.png" width="420">
  </picture>
</h1>

<p align="center">
  <a href="https://github.com/siftech/mbdr/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/siftech/mbdr/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/siftech/mbdr/blob/main/pyproject.toml"><img alt="Python" src="https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fsiftech%2Fmbdr%2Fmain%2Fpyproject.toml"></a>
  <a href="https://github.com/siftech/mbdr/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/github/license/siftech/mbdr"></a>
  <a href="https://github.com/psf/black"><img alt="Code style: black" src="https://img.shields.io/badge/code%20style-black-000000.svg"></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
</p>

**mbdr** (pronounced *embedder*; formerly `bedder`) is a self-contained
embedding and chunking service. It drives `sentence-transformers`
directly, behind a framed binary streaming transport for embeddings (`/embed`)
and a semantic chunker beside it (`/chunk`) that shares the same model.

Runs the same Python on metal (MPS on macOS) and in a container (CPU or CUDA).
Model weights are baked into the image; the runtime never reaches the network.

```
pyproject.toml            deps: the client's, the `server` extra, the dev group
CHANGELOG.md              every release; "Unreleased" at the top
SECURITY.md               reporting vulnerabilities; running the server safely
CONTRIBUTING.md           issues welcome; pull requests not accepted for now
LICENSE, NOTICE           Apache-2.0, and SIFT's copyright notice
tools/check_dist.py       checks a build's wheel before it's published
.github/                  CI, publishing to PyPI, Dependabot, the issue page
Dockerfile                server image: deps, fetch weights, runtime
Dockerfile.ingest         consumer image: numpy + requests, no torch
compose.yaml              containerised
compose.override.yaml     local: consumers reach a metal-hosted server
docs/
  chunk-spec.md           the /chunk contract: authoritative
  assets/                 the logo (SVG masters, README PNGs) and social card
mbdr/
  __init__.py             deliberately import-light — see below
  protocol.py             wire format, shared by server and client
  config.py               loads and validates profiles.json
  server.py               FastAPI + sentence-transformers: /embed, /info, ...
  client.py               streaming client -> preallocated numpy matrix
  chunk_api.py            /chunk: validation, limits, the reply format
  chunker.py              the chunking algorithm, model-free
  segment.py              scripts, sentences, quotations: pure Python
  abbreviations.py        loads and validates abbreviations.txt
  download.py             mbdr download: fetch a profile's model, check it
  local.py                mbdr.local.Server: the server as a process you control
  settings.py             every MBDR_* setting, in one table
  cli.py, __main__.py     the `mbdr` command line
  data/
    profiles.json         per-model settings: repo, prompts, dimension
    abbreviations.txt     words whose final mark doesn't end a sentence
  conformance.py          does the deployed server match the reference?
  ingest_example.py       minimal consumer
tests/                    see "Development"
```

`profiles.json` and `abbreviations.txt` ship inside the package, in
`mbdr/data/`, so an installed wheel finds them with no repo checkout. They
are the defaults: a deployment that wants its own points
`MBDR_PROFILES_PATH` or `MBDR_ABBREVIATIONS_PATH` at a file of its own.
Both are read once at startup, and a missing or malformed file stops the
server at boot.

**`mbdr/__init__.py` must stay import-light.** The consumer image installs
only the `main` group (numpy + requests). A convenience re-export of
`mbdr.server` there would drag in fastapi and torch and break that image at
import time, with a traceback pointing at `mbdr.client`.

## Get a model

mbdr serves a model only through a **profile**: an entry in
`mbdr/data/profiles.json` that says which Hugging Face repo and commit the
weights come from, the vectors' dimension, the longest input, and the
prompts. The prompts matter most: they're baked into every vector, and the
wrong ones give plausible-looking, wrong vectors. So the first step is a
profile for the model you want:

- **`embeddinggemma-300m`**, the default, is ready: pinned to a commit and
  checked against.
- **`multilingual-e5-large`** is included as a worked example of a second
  model.
- **Any other model** needs a profile first: see "Adding a model".

Then download it. `mbdr download` fetches the profile's repo at its pinned
commit, checks the result against the profile (module stack, dimension,
input length, sane vectors), and saves it only if it passes:

```bash
export HF_TOKEN=hf_...     # EmbeddingGemma is gated: accept its terms on its
                           # Hugging Face page first, or run `hf auth login`
mbdr download              # embeddinggemma-300m, into ./model
mbdr download --profile multilingual-e5-large --to models/e5
```

It ends by printing the `export MBDR_MODEL_PATH=…` line that serves it.
Beside the weights it writes `mbdr-model.json`, recording the repo and exact
commit; the server reports it in `/info` under `weights`, and refuses to
start with a profile for a different repo. It needs the server's
dependencies, which come next. The container build runs `mbdr download`
itself, so for the container there's no separate step.

## Run it

**Container**

```bash
export HF_TOKEN=hf_...          # embeddinggemma-300m is a gated repo
DOCKER_BUILDKIT=1 docker compose build
docker compose up embeddings
```

The build downloads and checks the model, with `mbdr download`. Another
model: `--build-arg MBDR_MODEL_PROFILE=name`, plus `--build-arg
PROFILES_FILE=path` if its profile is in a file of yours in the build
context; or set both under `build.args` in `compose.yaml`.

For CUDA, point the `pytorch-cpu` source in `pyproject.toml` at a `cu124`
wheel index (or delete it and the `torch-source` group, and take the default
PyPI wheel), then set `MBDR_DEVICE=cuda`. The cpu-only wheel keeps the image
roughly 2 GB smaller, which is the only reason for that source block.

**On this machine** (a Mac's GPU, or any machine's), from the repo root:

```bash
poetry install -E server --with dev
poetry run mbdr download        # into ./model
poetry run mbdr serve           # ./model, on the best device here, at localhost:8080
```

`mbdr serve` picks the device itself (`--device auto`: CUDA, then Apple's
GPU, then the CPU) and listens on this machine only. `--model-path`,
`--profile`, `--device`, and `--port` override the `MBDR_*` environment,
which sets everything else.

The lock file is shared with the image, so metal and container resolve to
identical versions — which is what makes the conformance test meaningful.
Commit `poetry.lock`.

Then `docker compose up ingest` — the override file drops the containerised
server and points consumers at `host.docker.internal`.

**From a wheel**, without a checkout:

```bash
pip install mbdr               # the client and the command line: numpy + requests
pip install "mbdr[server]"     # and the server: torch, sentence-transformers, FastAPI
mbdr download                  # the model, into ./model
mbdr serve
```

A wheel says only
`torch>=2.8,<2.9`, so pip installs PyPI's default build for your platform,
which on Linux is the large CUDA one. Install torch first from the PyTorch
index of your choice if you want another. `poetry build` makes the wheel, in
`dist/`.

Docker on macOS runs a Linux VM with no GPU passthrough, so no container can
see MPS regardless of image. Before accepting the split, time CPU-in-Docker on
a representative subset: a 300 M model is designed for phones, and if your dev
corpus embeds in a few minutes the split is unnecessary complexity.

## From your application

An application can run mbdr's server itself, as a process it starts, stops,
and restarts: to put it on a GPU only while it's needed, move it between
GPUs, or swap models. `mbdr.local.Server` does that, and is what to use
rather than launching `mbdr serve` by hand:

```python
from mbdr.client import chunk, embed
from mbdr.local import Server

server = Server(model_path="models/gemma", device="cuda:0")  # nothing runs yet
server.start()                  # returns once the model is loaded
vectors = embed(texts, url=server.url)
chunked = chunk(documents, max_size=256, url=server.url)

server.stop()                   # returns once the process has exited
# ...the GPU's memory is free for something else...
server.start(device="cuda:1")   # back, on another GPU, at the same URL
server.stop()
```

For a server that lives as long as a block: `with Server(...) as server:`.

**Settings** are keyword arguments, one per `MBDR_*` variable in
"Configuration", named in lowercase: `MBDR_ENCODE_BATCH` is `encode_batch`.
Leave one out for the server's default. `start()` and `restart()` take the
same keywords, and a change applies to that start and later ones. Your
application's own `MBDR_*` variables are *not* passed on, so the code says
what runs; everything else in its environment is (`PATH`, `HF_HOME`,
`CUDA_*`), and `env={...}` adds more, such as `CUDA_VISIBLE_DEVICES`. The
other options:

| Option | Default | Meaning |
|---|---|---|
| `device` | `"auto"` | `"cuda:N"`, `"mps"`, `"cpu"`, or `"auto"`: the first of CUDA, Apple's GPU, the CPU |
| `port` | `None` | `None` picks a free port at the first start and keeps it, so the URL never changes |
| `host` | `"127.0.0.1"` | this machine only; see SECURITY.md before widening it |
| `python` | this interpreter | another environment's Python, to keep mbdr's torch apart from your application's |
| `env` | `{}` | extra variables for the server |
| `log_path` | a temporary file | where the server's output goes (appended) |
| `start_timeout` | `300` | seconds the model may take to load |
| `stop_timeout` | `30` | seconds `stop()` waits for requests in progress |

**Starting** returns when the server answers `/health`, and raises
`ServerError` if it exits or times out first, with the end of its log in
the message: a missing model, a profile for another repo. A missing model
directory or an unknown profile is caught before anything is launched.

**Stopping** lets requests in progress finish, for up to `stop_timeout`,
then cuts them off; `stop(force=True)` cuts them off at once. Either way it
returns only once the process has exited, which is what frees a GPU's
memory: torch holds it for as long as the process lives. Requests sent
while the server is stopped fail to connect, so pause or retry them across
a swap.

**Cleanup is automatic.** Servers still running when your application exits
are stopped. If your application is killed outright, so nothing can stop
them, each server notices within a second that its parent is gone and
exits, rather than holding a GPU.

Some things to know:

- **One server per GPU**: each is its own process, port, and copy of the
  model. Several applications can share one server instead, by URL.
- **A restart reloads the model**, which is most of its time; measure it on
  your hardware before planning swaps around it.
- **The server runs in a fresh Python**, never forked from yours, so a
  process that already uses CUDA can start one safely.
- `Server` itself needs only the client's dependencies (numpy and
  requests); the server's run wherever `python` points.

## Configuration

Everything is set by environment, in `MBDR_*` variables. `mbdr serve`'s
options and `compose.yaml` set the first few; the rest have defaults you
rarely need to change. `mbdr/settings.py` is the one place they're read, and
this table lists them all (a test checks).

Before 0.6 these were named `EMBED_*`. An old name still works in 0.6 when
its new one isn't set, with a warning naming the new one; it stops working
in 0.7, so rename as you upgrade.

| Variable | Default | Meaning |
|---|---|---|
| `MBDR_MODEL_PATH` | `/opt/model` | the saved model directory; `mbdr download` and `mbdr serve` use `./model` when it's unset |
| `MBDR_MODEL_PROFILE` | `embeddinggemma-300m` | which entry of `profiles.json` to use; in the image, a build argument |
| `MBDR_DEVICE` | `cpu` | `cuda` (or `cuda:N`), `mps`, `cpu`, or `auto`, the first the machine has; `mbdr serve` defaults to `auto` |
| `MBDR_FRAME_ROWS` | `256` | rows per encode call, and per `/embed` frame |
| `MBDR_ENCODE_BATCH` | `32` | the micro-batch inside each encode call; tune to device memory |
| `MBDR_TORCH_THREADS` | `0` | CPU threads for torch; 0 leaves torch's default |
| `MBDR_MAX_TEXTS` | `100000` | most texts per `/embed` request |
| `MBDR_MAX_TEXT_CHARS` | `500000` | longest text `/embed` accepts |
| `MBDR_MAX_TOTAL_CHARS` | `100000000` | most characters per `/embed` request |
| `MBDR_CHUNK_MAX_TEXTS` | `10000` | most texts per `/chunk` request |
| `MBDR_CHUNK_MAX_TEXT_CHARS` | `500000` | longest text `/chunk` accepts (a short novel, with headroom) |
| `MBDR_CHUNK_MAX_TOTAL_CHARS` | `2000000` | most characters per `/chunk` request |
| `MBDR_PROFILES_PATH` | `mbdr/data/profiles.json` | a deployment's own profiles |
| `MBDR_ABBREVIATIONS_PATH` | `mbdr/data/abbreviations.txt` | a deployment's own abbreviation list |
| `MBDR_LOG_LEVEL` | `INFO` | server log level |
| `MBDR_URL` | `http://localhost:8080` | where consumers (and `ingest_example`) find the server |

The limits are published in `/info`, under `embed` and `chunk`, so clients
read them rather than hardcoding them. They're operational guards, not design
limits: change them if a deployment needs to. `/embed` bounds length as well
as count because the model reads only the start of a long text, but the
server receives and tokenizes all of it. Its total is generous so that
`embed_corpus`, at 8192 texts a request, works even when every text fills the
model's input; if you lower it, lower `request_rows` to match.

The image sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, as does
`mbdr serve`, so nothing reaches the network at runtime. `HF_TOKEN` is
needed only to download a gated model: by `mbdr download`, or when building
the image.

## Why sentence-transformers directly

EmbeddingGemma's module stack is:

```
Transformer(Gemma3TextModel) -> Pooling(mean, include_prompt=True)
  -> Dense(768 -> 3072) -> Dense(3072 -> 768)
```

Two projections **after** pooling. Any server that reimplements
transformer-plus-pooling drops them and emits plausible-looking wrong vectors.
Loading through sentence-transformers applies the full stack by construction.

`infinity-emb` is not usable here regardless: 0.0.76/0.0.77 cap
`sentence-transformers` at `<4` because of an older pinned `transformers`, and
consequently fail to load `gemma3_text` at all
([michaelfeil/infinity#642](https://github.com/michaelfeil/infinity/issues/642)).
The poetry solver conflict was that incompatibility surfacing at install time
rather than at runtime.

What this costs is cross-request dynamic batching — relevant for many
concurrent small requests, not for bulk ingest where requests are large and
batching is ours anyway. `encode()` already sorts by length internally to
minimise padding waste, which was the main throughput argument for a dedicated
server.

## Wire format

Response headers declare the invariants (`X-Embed-Dim`, `X-Embed-Dtype`,
`X-Embed-Count`, `X-Embed-Model`, `X-Embed-Prompt`), so the client preallocates
before reading a byte. Body is a frame sequence over chunked transfer:

```
<uint32 batch_index><uint32 count><count * dim * itemsize bytes>
count == 0           -> clean end of stream
count == 0xFFFFFFFF  -> <uint32 nbytes><utf-8 message>, stream ends
```

Measured for a 768-d row: **binary 3072 B, float16 1536 B, JSON 16995 B.**
Bytes are the smaller win — the real cost of JSON is float formatting and
parsing at ~50–100 MB/s of Python, on both ends, competing for CPU with the
accelerator feeding loop. Binary makes the client side a `frombuffer`.

The explicit terminal frame matters because the 200 status is committed before
any embedding work happens: without it, a truncated stream is indistinguishable
from a complete one.

`batch_index` allows resumption from the last durably-committed frame on a long
ingest, rather than restarting from zero.

## Embedding from Python

```python
from mbdr.client import embed, embed_corpus, embed_stream

# queries — task defaults to fact_checking, matching claim-stance retrieval
q = embed(["Remote work increases developer productivity."], kind="query")

# documents — one allocation for the whole corpus
mat, meta = embed_corpus(chunks, url="http://embeddings:8080")
print(mat.shape, mat.dtype, meta.model, meta.prompt)

# progressive, for overlapping downstream work or checkpointing
for meta, offset, block in embed_stream(chunks, kind="document"):
    consume(offset, block)
```

Output is C-contiguous, unit-normalized float32 — the layout FAISS wants, with
cosine already reduced to a dot product. `IndexFlatIP` on these vectors *is*
cosine similarity; do not call `normalize_L2` again.

## Embedding by hand

The server is on `http://localhost:8080` (`mbdr serve` listens on this machine only). These endpoints are useful without the client; `/chunk` has its own section below.

### `GET /info` — start here

```bash
curl -s http://localhost:8080/info | jq
```

Shows the loaded model, dimension, device, and the exact prompt strings in use. The `modules` field should list five entries: `Transformer`, `Pooling`, two `Dense` layers, and `Normalize`. If it shows only `Transformer` and `Pooling`, the post-pooling projections aren't being applied and every vector is wrong. `weights` gives the repo and exact commit the weights came from, when `mbdr download` saved them. The `embed` entry gives the `/embed` request limits, and the `chunk` entry the chunker's version and the `/chunk` limits.

`GET /health` returns `{"status": "ok", ...}` or 503 while the model is still loading. First load takes a while; the container healthcheck allows 90 seconds.

### `POST /embed/json` — this one does the work, but returns JSON

`/embed` streams raw binary, which Postman will render as garbage. `/embed/json` takes the same request body and returns plain JSON.

**URL:** `POST http://localhost:8080/embed/json`
**Header:** `Content-Type: application/json`

```json
{
  "texts": [
    "Remote work increases developer productivity.",
    "Studies consistently find no productivity gain from remote work."
  ],
  "kind": "query",
  "task": "fact_checking"
}
```

Response:

```json
{
  "model": "embeddinggemma-300m",
  "prompt": "task: fact checking | query: ",
  "dim": 768,
  "normalized": true,
  "embeddings": [[0.0123, -0.0456, ...], [...]]
}
```

The echoed `prompt` is the exact prefix applied — worth checking, since it's the difference between a correct vector and a plausible-looking wrong one.

### Request fields

| Field | Values | Notes |
|---|---|---|
| `texts` | array of strings | Required, non-empty. `/embed/json` caps at 512; use `/embed` above that. |
| `kind` | `"document"` \| `"query"` | Default `"document"`. Documents get `title: none \| text: `, queries get a task prompt. |
| `task` | see `/info` | Query only — a 400 if sent with `kind: "document"`. Defaults to `fact_checking`. |
| `dim` | 1–768 | Matryoshka truncation, re-normalized after slicing. |
| `dtype` | `"float32"` \| `"float16"` | **Ignored by `/embed/json`**, which always returns float32. Only affects `/embed`. |

Handy one-liners:

```bash
# how many vectors, how wide
curl -s localhost:8080/embed/json -H 'Content-Type: application/json' \
  -d '{"texts":["hello"],"kind":"document"}' \
  | jq '{n: (.embeddings|length), dim: (.embeddings[0]|length), prompt}'

# unit norm check — should print ~1.0
curl -s localhost:8080/embed/json -H 'Content-Type: application/json' \
  -d '{"texts":["hello"],"kind":"document"}' \
  | jq '[.embeddings[0][] | .*.] | add | sqrt'
```

### A sanity check worth running

Vectors come back L2-normalized, so cosine similarity is just a dot product. Embed a claim as a query and two documents — one agreeing, one disagreeing:

```bash
curl -s localhost:8080/embed/json -H 'Content-Type: application/json' -d '{
  "texts": ["Remote work increases developer productivity."],
  "kind": "query", "task": "fact_checking"}' | jq -c '.embeddings[0]' > /tmp/q.json

curl -s localhost:8080/embed/json -H 'Content-Type: application/json' -d '{
  "texts": [
    "Our data shows remote engineers shipped 20% more features.",
    "Our data shows remote engineers shipped 20% fewer features."
  ], "kind": "document"}' | jq -c '.embeddings' > /tmp/d.json

python3 -c "
import json
q = json.load(open('/tmp/q.json')); d = json.load(open('/tmp/d.json'))
for i, v in enumerate(d):
    print(f'doc {i}: {sum(a*b for a,b in zip(q,v)):.4f}')
"
```

Both scores will be high and close together. **That is correct behaviour, not a bug.** The bi-encoder retrieves documents that *engage with* the claim; separating agreement from disagreement is the cross-encoder's job downstream.

### Errors

| Status | Cause |
|---|---|
| 400 | `task` sent with `kind: "document"`, unknown task name, or `dim` out of range |
| 413 | over a limit in `/info`'s `embed` entry, or over 512 texts on `/embed/json` |
| 422 | empty `texts` array, or a malformed body |
| 503 | model still loading — poll `/health` |

Bodies are FastAPI's `{"detail": "..."}`; the 400s name the offending field.

### If you really want the binary endpoint

```bash
curl -s -D headers.txt localhost:8080/embed \
  -H 'Content-Type: application/json' \
  -d '{"texts":["a","b","c"],"kind":"document"}' -o vectors.bin

cat headers.txt   # X-Embed-Dim, X-Embed-Count, X-Embed-Dtype, X-Embed-Prompt
python3 -c "
import numpy as np, struct
buf = open('vectors.bin','rb').read()
off = 0
while off < len(buf):
    idx, n = struct.unpack_from('<II', buf, off); off += 8
    if n == 0: break
    a = np.frombuffer(buf, np.float32, n*768, off).reshape(n, 768); off += n*768*4
    print(idx, a.shape, np.linalg.norm(a, axis=1))
"
```

Frame layout is documented in `mbdr/protocol.py`. For anything beyond a spot check, use `mbdr.client` — it handles reassembly, truncation detection, and error frames.

## Chunking: `POST /chunk`

`/chunk` splits texts into chunks for embedding and scoring downstream,
breaking each text only as much as needed to fit `max_size`, at its weakest
links: where consecutive sentences are least similar. It shares the model and
executor with `/embed`.

**[`docs/chunk-spec.md`](https://github.com/siftech/mbdr/blob/main/docs/chunk-spec.md) is the contract** — the request,
the reply, every guarantee, and why. What follows is a working summary.

From Python, `mbdr.client.chunk` sends the request and returns the reply,
with each text's `chunk_vectors` (when included) as an array of shape
(chunks, dim):

```python
from mbdr.client import chunk

reply = chunk(texts, max_size=256, include=["chunk_vectors"])
for text, entry in zip(texts, reply["texts"]):
    pieces = [text[c["start"] : c["end"]] for c in entry["chunks"]]
    vectors = entry["chunk_vectors"]  # one row per piece
```

```bash
curl -s localhost:8080/chunk -H 'Content-Type: application/json' -d '{
  "texts": ["Der 1. FC Köln gewann am 3. Oktober. Danach feierten sie lange.",
            "A second text, chunked on its own."],
  "languages": ["de", null],
  "max_size": 400,
  "include": ["sentences"]
}' | jq
```

Each text comes back with its chunks as code-point offsets — `text[start:end]`
in Python — along with the detected `script`, the `language` you gave, and the
sentences if asked for. The reply's `chunker` block records every option as
applied, and its `version` is what clients cache by.

### Request fields

| Field | Default | Meaning |
|---|---|---|
| `texts` | required | the texts, in order; empty strings allowed |
| `max_size` | required | the most a chunk may hold, in `size_unit` |
| `size_unit` | `"tokens"` | or `"characters"`; tokens are the model's own |
| `min_size` | `max_size // 4` | avoid chunks smaller than this, where possible |
| `fill_margin` | `0.05` | among near-tied boundaries, take the latest, for fuller chunks; `0` turns it off |
| `languages` | none | one code per text (`de`, `de-AT`, `deu`), or `null`; adds that language's rules, never guessed |
| `extra_abbreviations` | `[]` | words to add to the list below, for this request |
| `atomic_single_quotes` | `false` | also keep `'…'` and `‘…’` whole (they double as apostrophes) |
| `include` | `[]` | `"sentences"`, `"chunk_vectors"` |
| `kind`, `task`, `dtype`, `dim` | as `/embed` | for `chunk_vectors` only |

### What the chunker guarantees

- Chunks are in order, never overlap, and together cover every
  non-whitespace character exactly once.
- Every chunk is within `max_size`, unless a single character can't be split.
- A text that fits is one chunk, however its topics shift — and costs no
  embedding at all.
- **A quotation that fits `max_size` is never cut.** If it straddles
  sentences that don't fit together, they're split at its edges instead.
  Only a quotation longer than `max_size` is cut, and the chunk after the cut
  is marked `broken_quote`.
- The same text, options, model, and version always give the same chunks,
  **however the request batches them**: each text's sentences are embedded as
  a batch of their own. The slow test suite checks this against real weights.

### Language rules

Sentence splitting goes by script, detected from the text. A stated
`languages` code only adds rules; it's never guessed. For bs, cs, da, de, et,
fi, fo, hr, hu, is, lv, no/nb/nn, sk, sl, sr, and tr, a number of one to three
digits or a Roman numeral before a full stop is an ordinal, not a sentence
end: "1. FC Köln", "Wilhelm II.". Years still end sentences: "seit 2019.".
One rule needs no language: a number before a German month name ("am 3.
Oktober") never ends a sentence.

### Chunk vectors

With `"include": ["chunk_vectors"]`, each text carries its chunks' vectors as
one base64 string — the vector `/embed` would return for each chunk's text:

```python
import base64, numpy as np
vectors = reply["vectors"]                      # dtype, dim, normalized, ...
dtype = {"float32": "<f4", "float16": "<f2"}[vectors["dtype"]]
rows = np.frombuffer(base64.b64decode(entry["chunk_vectors"]), dtype)
rows = rows.reshape(-1, vectors["dim"])          # one row per chunk, in order
```

### Errors

| Status | Cause |
|---|---|
| 400 | `languages` length doesn't match `texts`; `min_size` over `max_size`; `max_size` in tokens over the model's limit; an `extra_abbreviations` entry that could never match; `kind`/`task`/`dim` invalid for `chunk_vectors` |
| 413 | over a limit in `/info`'s `chunk` entry |
| 422 | a malformed body, or an out-of-range value |
| 501 | the model profile has no `sentence_similarity` task |
| 503 | model still loading — poll `/health` |

## The abbreviation list

`mbdr/data/abbreviations.txt` lists words whose final mark doesn't end a
sentence, one per line, with `#` comments:

- An entry without a final mark means a full stop: `Dr`, `e.g`, `approx`.
- An entry ending in `!` or `?` applies to that mark only: `Yahoo!` keeps
  "Yahoo! Finance" together, while "Is it Yahoo? Maybe." still splits.
- An entry may be several words, `Mamma Mia!`, matched across any whitespace.
- Matching is case-sensitive: `No` keeps "No. 5" together, but "I said no."
  still ends a sentence.

A request can add entries for itself with `extra_abbreviations`, in the same
format.

**Editing the list changes the chunker's version**, and with it every chunk
clients have cached. The version carries the list's digest
(`1.4.0+abbr.f978e1dd`), so a one-line edit re-chunks a whole corpus on its
next build. That's deliberate — those chunks really could differ — but check
before restarting:

```bash
mbdr abbreviations --url http://localhost:8080
```

The server reads the list at startup, so an edit takes effect on restart.

## Command line

`mbdr` (or `python -m mbdr`) gets a model for the server, and inspects
segmentation and the abbreviation list without a server or model. Run
`poetry install` once after updating to put the script on your PATH.

```bash
mbdr download                                 # the default profile's model
mbdr download --profile multilingual-e5-large --to models/e5
mbdr download --revision main --force         # the latest, replacing ./model
mbdr serve                                    # ./model at localhost:8080
mbdr serve --profile multilingual-e5-large --model-path models/e5 --port 8081

mbdr segment article.txt --language de       # sentences and quotations
echo "I read Yahoo! Finance." | mbdr segment  # standard input
mbdr segment --text "Ask Cmdr. Ruiz." --extra-abbreviation Cmdr
mbdr segment article.txt --json               # spans, for scripts

mbdr abbreviations                            # count, digest, version
mbdr abbreviations --file edited.txt --list   # check a list before using it
mbdr abbreviations --url http://localhost:8080
```

`mbdr download` is described under "Get a model", and `mbdr serve` under
"Run it". Only it needs the server
extra; the other commands run on the client's two dependencies.

`mbdr segment` answers "why did it split here?" — most chunking surprises
come from segmentation: an abbreviation, an ordinal, a quotation's edge. It
uses the server's own segmentation code, so it shows exactly what `/chunk`
would. Quotations spanning sentences are flagged, since those are the ones
whose edges can become chunk boundaries.

`mbdr abbreviations --url` exits 1 if the running server reports a
different version, so it can guard a deployment: a nonzero exit means
restarting will invalidate cached chunks.

## Verify before trusting it

```bash
poetry run python -m mbdr.conformance --model-path ./model --url http://localhost:8080
```

Run this against **every** deployment — metal and container, MPS and CUDA.
It compares the live server to sentence-transformers on the same weights and
checks that prompts are applied, truncated vectors are re-normalized, and
float16 transport is lossless enough for ranking.

`include_prompt` gated this whole design and **it passes**: Google's published
module dump shows `include_prompt=True`, so client-side prefixing is faithful
to the reference. The test still checks it, because it is per-model and can
change on a version bump.

The test also compares module stacks between the reference and the live
server, which is the check that catches a dropped `Dense` projection.

Cross-backend drift of ~1e-3 between MPS and CUDA is normal and does not
reorder retrieval results. It only matters if you index on one backend and
query on another — so keep each environment internally consistent, and let the
conformance test confirm both match the reference.

## Development

```bash
poetry install -E server --with dev
poetry run poe check          # format-check, lint, and the fast tests
poetry run poe format         # black, in place
poetry run poe lint-fix       # ruff, fixing what it can
MBDR_TEST_MODEL_PATH=./model MBDR_TEST_DEVICE=mps poetry run poe test-slow
```

The fast tests need no weights: the chunker and segmenter are model-free, and
run against a stub embedder; the API tests run against a fake model. The slow
tests load the real weights for the two guarantees a stub can't test:
determinism under bfloat16 however texts are batched, and chunk vectors
matching `/embed`. Expect minutes on a CPU.

```
tests/
  support.py              stub embedder and tokenizer, fake model, and
                          check_guarantees: the spec's guarantees, which
                          every chunking test runs through
  test_segment.py         scripts, sentences, quotations, last-resort splits
  test_chunker.py         the algorithm, with a 300-text randomized sweep
  test_language_rules.py  ordinals for stated languages, the month rule
  test_listed_words.py    entries ending in ! or ?, multi-word entries
  test_long_texts.py      long sentences and words, fill_margin
  test_quotations.py      quotations kept whole, their edges
  test_abbreviations.py   the list: loading, validation, digest
  test_chunk_api.py       /chunk against a fake model
  test_chunk_model.py     the slow tests, against real weights
  test_cli.py             the command line
  test_download.py        mbdr download, against stand-in Hugging Face libraries
  test_local.py           mbdr.local.Server and mbdr serve, with real processes
  standin/                a stand-in uvicorn for test_local.py: no model or torch
  test_settings.py        the MBDR_* settings and their old names
  test_conformance.py     the conformance script's checks
  test_packaging.py       what the wheel and the image depend on
  test_check_dist.py      tools/check_dist.py, against wheels made in the test
```

**CI** (`.github/workflows/ci.yml`) runs `poe check` on Python 3.12 and 3.13
for every push to `main` and every pull request, from the locked
dependencies. It also builds the package, checks the wheel holds what mbdr
needs and no model weights (`tools/check_dist.py`), checks the metadata PyPI
will show, and installs the wheel without the server extra, as a client
would.
The slow tests don't run there: CI has no weights. Dependabot proposes
updates to the actions it uses, monthly.

**Releasing:** in `CHANGELOG.md`, rename "Unreleased" to the version and date
(`## 0.7.0 (YYYY-MM-DD)`), add a new empty "Unreleased" above it, and bump
`pyproject.toml` to match. Then `poe release` checks the tree is committed,
the changelog has the section, and `poe check` passes, and tags the commit;
`git push --follow-tags` publishes it. The tag runs
`.github/workflows/publish.yml`, which builds, checks the version matches the
tag, checks the wheel and its metadata, and uploads to PyPI by trusted
publishing: no token is stored anywhere. Until PyPI is set up for mbdr (a
pending publisher: owner `siftech`, repository `mbdr`, workflow
`publish.yml`, environment `pypi`), push with `git push origin main`, without
the tags.

**Contributing:** issues are welcome; pull requests aren't accepted for now.
See [CONTRIBUTING.md](https://github.com/siftech/mbdr/blob/main/CONTRIBUTING.md).

## Versioning

Two versions, changing for different reasons:

- **The package version** (`pyproject.toml`, 0.3.0) changes with every
  release, by the routine above.
- **The chunker version** (`CHUNKER_VERSION` in `mbdr/chunker.py`) changes
  whenever any chunking rule does — sentence splitting, quotation handling,
  language rules, the breaking rule, rounding — even if most outputs stay the
  same. Clients cache chunks by it, so a missed bump means stale chunks
  served as current. A bump needs a changelog entry, and a matching revision
  of `docs/chunk-spec.md`, which clients are built against.

`/chunk` reports the chunker version with the abbreviation list's digest
appended (`1.4.0+abbr.f978e1dd`), so list edits version themselves. Clients
treat the whole string as opaque. A different model changes the reply's
`model`, which clients also key on.

## Dependency constraints

These constraints are load-bearing; the rest are deliberately loose:

- **`sentence-transformers` is pinned exactly.** It determines the module
  stack, pooling, and normalization — a bump can silently change every vector
  you produce. Move it only alongside a re-index and a conformance run.
- **`transformers >=4.56`** is a floor, not decoration. `gemma3_text` did not
  exist before it, and an older resolution fails at *load* time with
  `KeyError: 'gemma3_text'` rather than at install time.
- **`torch >=2.8,<2.9`** is the range that's been tested, on Linux CPU and on
  Apple GPUs. It is not what keeps vectors finite on a Mac: see "Apple GPUs"
  under Notes.
- **`requires-python = ">=3.12,<3.14"`** follows torch 2.8, which needs
  triton, which supports Python below 3.14. Without the cap, Poetry must find
  versions valid for every future Python, and fell back to torch 2.7.1.
  Raise both together when a torch supporting 3.14 is in range.
  The cap could instead apply to locking only (`python = ">=3.12,<3.14"`
  under `[tool.poetry.dependencies]`), leaving the wheel installable on 3.14
  for client-only use; for now it's in the published metadata.

`fastapi`, `uvicorn`, and `pydantic` are transport only and use minor-version
ranges. Over-pinning those is what creates unresolvable solver conflicts for
no benefit.

The server's dependencies are an extra, `server`, not a Poetry group, because
groups never reach a built wheel: a server installed from one would have no
way to ask for them. Installs map to images: `--only main` is the consumer
(numpy + requests, no torch), `--only main -E server` is the service, and
`-E server --with dev` is your Mac. The conformance test needs
`sentence-transformers`, so it needs `-E server` too, not just `--with dev`.

## Adding a model

A model needs a profile before mbdr can serve or download it. Everything
model-specific lives there, in `mbdr/data/profiles.json`, loaded and
validated by `mbdr/config.py`. Add your profile to that file, or better, to
a copy of your own named by `MBDR_PROFILES_PATH`, so updating mbdr doesn't
overwrite it. A minimal profile:

```json
"my-model": {
  "model_id": "org/model-name",
  "revision": "0123456789abcdef0123456789abcdef01234567",
  "modules": ["Transformer", "Pooling", "Normalize"],
  "dim": 1024,
  "max_tokens": 512,
  "compute_dtype": "float32",
  "normalize": true,
  "document": { "prompt": "passage: " },
  "default_query_task": "search",
  "query_tasks": {
    "search": { "prompt": "query: ", "trained": true },
    "sentence_similarity": { "prompt": "query: ", "trained": true }
  }
}
```

| Key | What it is | Where to find it |
|---|---|---|
| `model_id` | the Hugging Face repo | the model page's title, `org/name` |
| `revision` | the commit to download: pin it | the model page's "Files and versions", then the short commit hash beside the latest change; the full 40 characters end the address of the page that opens |
| `modules` | the module stack `mbdr download` checks for (optional) | the repo's `modules.json`, or what `mbdr download` reports |
| `dim` | the vectors' dimension | the model card, or what `mbdr download` reports |
| `max_tokens` | the longest input, in tokens; `/chunk` keeps chunks within it | `max_seq_length` in the repo's `sentence_bert_config.json` |
| `compute_dtype` | `float32`, or `bfloat16` if the model supports it | the model card; `float32` is always safe |
| `normalize` | unit-length vectors | true for cosine similarity, which is nearly always right |
| `document.prompt` | prepended to every document embedded | the model card's usage section, or `prompts` in `config_sentence_transformers.json` |
| `query_tasks` | prompts for queries, by name; `trained` marks the ones the model was trained with | the same places |

Not sure of `modules`, `dim`, or `max_tokens`? Make your best guess and run
`mbdr download --profile my-model`: if a value is wrong, it says so, with
the model's real one, and keeps nothing. Prompts it can't check, so take
them from the model card, and use `""` if the card names none.

Then set `MBDR_MODEL_PROFILE=my-model` (for the image, the build argument),
start the server, run the conformance test ("Verify before trusting it"),
and re-embed into a new index: vectors from different models don't mix.

Three things to know:

- `document` is a **permanent commitment** — it is baked into every vector in
  your index and changing it means re-embedding the corpus. `query` prefixes
  are free to change at any time.
- **EmbeddingGemma activations do not support float16.** `compute_dtype` must
  be `bfloat16` or `float32`. This is separate from the wire dtype, where
  float16 is fine and halves the payload.
- **`/chunk` needs a `sentence_similarity` task** in the profile, which it
  embeds sentences with; without one it answers 501. A new model also changes
  `/chunk`'s `model`, so clients re-chunk, as they should.

## Notes

- **Apple GPUs load eager attention.** On MPS, torch's optimized attention
  kernel ("sdpa") returns NaN for padded rows whenever a batch mixes texts of
  different lengths — even a 4× difference — in float32 and bfloat16 alike,
  on torch 2.7.1 and 2.8.0. The plain "eager" kernel is clean, so the server
  loads it on MPS; everywhere else it keeps the model's default (sdpa is clean
  on CPU). `/info` reports the kernel in use as `attention`. If a future torch
  fixes MPS sdpa, `_model_kwargs` in `server.py` is the one place to change,
  and the conformance test, which mixes 6-character and 6,000-character
  texts, is the check. Its reference model runs on CPU, so it can't share
  the server's kernel bugs. Whatever happens, the server refuses to return a
  non-finite vector rather than serve one.
- Single uvicorn worker, deliberately. The engine batches internally; multiple
  workers would each load the model and contend for the accelerator.
- `MBDR_FRAME_ROWS` is the streaming granularity and the encode call size;
  `MBDR_ENCODE_BATCH` is the micro-batch inside each call, tuned to
  accelerator memory. They are independent.
- Backpressure is implicit: one `await` per frame means a slow client blocks
  the generator via TCP flow control, and the engine idles rather than
  buffering ahead.
- `/embed/json` exists for `curl` at 2 a.m. and for the conformance test. Do
  not use it for bulk ingest.
- Startup probes the model and fails fast if the produced dimension disagrees
  with the profile, rather than silently indexing at the wrong width.
- `/chunk` runs one executor job per text, so `/embed` requests interleave
  between texts rather than waiting out a long chunking request.

## License

mbdr is licensed under the [Apache License 2.0](https://github.com/siftech/mbdr/blob/main/LICENSE),
copyright Smart Information Flow Technologies, LLC (see
[NOTICE](https://github.com/siftech/mbdr/blob/main/NOTICE)).

That covers mbdr's code and data files, not the models it runs. mbdr ships
no model weights: you download a model yourself, under that model's own
license, which its model card states. The default, EmbeddingGemma, is
distributed under Google's Gemma Terms of Use, and it's a gated model, so
downloading it means accepting those terms.

One consequence for images: the server image built by the `Dockerfile` bakes
the model's weights in. Publishing that image means redistributing the
model, under the model's terms, not mbdr's. Publish the `Dockerfile` and let
people build it themselves.
