# mbdr chunking: the `/chunk` contract

What `POST /chunk` accepts and returns, how it chunks, and what it
guarantees. Clients can be built against this document alone. It describes
chunker `1.4.0`; how the rules got here is in `CHANGELOG.md`.

## Why chunking lives beside the embedder

Semantic chunking breaks long texts where the topic shifts, and finding those
places means embedding every sentence. Doing that inside each client has
three costs:

- **A model in every process:** each worker loads its own copy of the
  embedding model.
- **Unstable chunks:** chunks are what every later step works on, and those
  results are usually cached by text. If chunk boundaries shift (a new model,
  a changed threshold, numerical noise), every downstream result misses its
  cache.
- **Repeated work:** the sentence embeddings are recomputed on every rebuild.

mbdr already loads the model, batches, and runs where the compute is, so
chunking is an endpoint beside `/embed`. Its results are deterministic and
versioned, so clients can cache them safely.

## The endpoint

`POST /chunk`, beside `/embed`, sharing its model and conventions (errors,
numeric encodings). Like the rest of mbdr, it has no authentication: run it
on a private network.

### Request

```json
{
  "texts": ["First document's body ...", "第二篇文章的正文……"],
  "languages": ["en", "zh"],
  "max_size": 400,
  "min_size": 100,
  "size_unit": "tokens",
  "include": ["chunk_vectors"],
  "kind": "document",
  "atomic_single_quotes": false,
  "extra_abbreviations": ["approx"],
  "fill_margin": 0.05
}
```

| Field | | Meaning |
|---|---|---|
| `texts` | required | the texts to chunk, in order; empty strings allowed |
| `languages` | optional | one language code per text (any common form: `en`, `zh-Hans`, `eng`), or `null`. Never guessed: sentence splitting goes by script, detected from the text, and a stated language only adds that language's rules (such as German ordinals; see segmentation) |
| `max_size` | required | the most a chunk may hold, in `size_unit` |
| `min_size` | optional | the least a chunk should hold where avoidable (default: a quarter of `max_size`); see the breaking rule |
| `size_unit` | optional | `"tokens"` (the embedding model's tokenizer; the default, since the embedding's input limit is in tokens) or `"characters"` |
| `include` | optional | extras to return: `"sentences"` (sentence spans), `"chunk_vectors"` (each chunk's embedding); default none: chunk spans only |
| `kind` | optional | for `chunk_vectors` only: the embedding kind, exactly as `/embed` takes it (`"document"` by default). Sentences for boundary detection are always embedded with the model's `sentence_similarity` task |
| `atomic_single_quotes` | optional | also treat `'…'` and `‘…’` as unbreakable quotations (default false: their characters double as apostrophes) |
| `extra_abbreviations` | optional | words whose final mark doesn't end a sentence (abbreviations like "approx", or names like "Yahoo!"), beyond mbdr's own list; see "Listed words" below. Normalized, sorted, and reported in the `chunker` block |
| `fill_margin` | optional | the breaking rule's near-tie preference for fuller chunks: among candidates within this much similarity of the lowest, the latest wins (default 0.05; 0: no preference; see the breaking rule) |
| `task`, `dtype`, `dim` | optional | for `chunk_vectors` only, as `/embed` takes them: the embedding task, the vectors' type (`float32` or `float16`), and a reduced dimension |

### Reply

```json
{
  "chunker": {
    "name": "cosine",
    "version": "1.4.0+abbr.f978e1dd",
    "max_size": 400,
    "min_size": 100,
    "fill_margin": 0.05,
    "size_unit": "tokens",
    "sentence_task": "sentence_similarity",
    "similarity_decimals": 3,
    "atomic_single_quotes": false,
    "extra_abbreviations": ["approx"],
    "compute_dtype": "bfloat16"
  },
  "model": "embeddinggemma-300m",
  "vectors": {
    "dtype": "float32",
    "dim": 768,
    "normalized": true,
    "kind": "document",
    "prompt": "<the prompt /embed applies for this kind and task>"
  },
  "texts": [
    {
      "language": "en",
      "script": "Latn",
      "chunks": [
        {"start": 0, "end": 1180, "size": 251},
        {"start": 1182, "end": 2410, "size": 268}
      ],
      "sentences": [[0, 112], [113, 240]],
      "chunk_vectors": "<base64: chunks x dim, little-endian, row-major>"
    }
  ]
}
```

- **`chunker`:** the chunker's name, its version, and **every option that
  affected the result, as applied** (defaults filled in), including
  `compute_dtype`, the precision similarities were computed in. Clients cache
  by these, so they change whenever the result could.
- **`model`:** the embedding model used, for the similarities and any vectors.
- **`vectors`** (when `chunk_vectors` was asked for): how the vectors are
  encoded and made: `dtype`, `dim`, whether normalized, the `kind` embedded
  with, and the `prompt` applied.
- **One entry per text, in request order,** with the caller's `language` (or
  `null`) and the `script` detected from the text (ISO 15924: `Latn`, `Cyrl`,
  `Hani`, `Thai`, ...), which is what sentence splitting followed.
  `"unsegmented": true` marks a text in a script without sentence
  segmentation yet (Thai), chunked by the last-resort split.
- **`chunks`:** spans, as **`start` and `end` character offsets** (see
  below), end-exclusive, with each chunk's `size` in `size_unit`, and
  `broken_quote: true` on a chunk whose start had to cut through a quotation
  (otherwise absent).
- **`sentences`** (only when included): every sentence's span.
- **`chunk_vectors`** (only when included): one base64 string per text,
  holding that text's chunk vectors as a raw little-endian buffer, row-major,
  one row per chunk in chunk order, typed and sized as `vectors` says (so
  `numpy.frombuffer(base64.b64decode(value), "<f4").reshape(-1, dim)` reads
  it). Each row is **exactly the vector `/embed` would return** for the
  chunk's text with the same `kind`, not an average of its sentences'
  vectors, so it can be stored as the chunk's embedding.

### Offsets: what a character is

Offsets count **Unicode code points**, as Python indexes strings:
`text[start:end]` is the chunk. Not bytes, and not UTF-16 units (as
JavaScript counts), which differ for emoji and some rarer Chinese characters.

## The chunking

### The algorithm

1. **Split into sentences, by script** (detected from the text's Unicode
   scripts; no language model needed): Latin, Cyrillic, and other scripts
   sharing `.!?`; Chinese (`。！？；` and full-width variants) and Japanese
   (`。`), whose words aren't separated by spaces. Thai, without sentence
   punctuation, isn't segmented yet: it falls through to the last-resort
   split, marked `unsegmented`.

   **Listed words** (mbdr's own list, `mbdr/data/abbreviations.txt`, plus a
   request's `extra_abbreviations`) are words whose final mark doesn't end a
   sentence:
   - An entry without a final mark means ".": "Dr", "approx", "e.g".
   - An entry ending in "!" or "?" applies to that mark only: with "Yahoo!"
     listed, "I read Yahoo! Finance" stays one sentence, while "Is it Yahoo?
     Maybe." still splits.
   - An entry may be several words ("Mamma Mia!", "Lt. Col"), matched across
     any whitespace in the text, every word required: "Mia! Come here." still
     splits.
   - Matching is case-sensitive.
   - Normalization, echoed in `chunker.extra_abbreviations`: whitespace
     collapsed to single spaces, a final "." dropped, a final "!" or "?" kept
     (it says which mark the entry applies to); sorted and deduplicated.
   - **Rejected with a 400,** as never able to match: an entry containing a
     digit or a hyphen, ending in two marks ("Yahoo!!"), or with a word not
     starting with a letter.
   - The trade-off of any listed word: where it really does end a sentence
     ("We saw Mamma Mia! The cast was great."), two sentences merge. A missed
     boundary only merges sentences; a false split cuts a name.

   Nothing else in segmentation is configurable, deliberately: terminators,
   closing marks, clause marks, and quotation pairs are facts of scripts and
   typography, enumerated here, so changing them is a rule change (a new
   `chunker.version` and a revision of this document). Runs of punctuation
   ("!!?!", ". . .") follow one general rule.

   **Over-long sentences,** in any script, are split further until every
   piece fits `max_size`: **at a quotation's edges first**, so a quotation
   inside an over-long sentence stays whole; then at clause marks (`,;:` and
   dashes, and `，、：`), but never a comma or colon between digits (`3,5`,
   `12:30`); then at whitespace, packing words into pieces of roughly equal
   size; and, as a last resort, for a single "word" too long to fit (a URL, a
   hash, a run of Chinese without punctuation), between characters, **never
   inside a user-perceived character**: combining marks, emoji with
   modifiers or joiners, variation selectors, and flag pairs stay whole. So
   even a text that is one sentence of any length comes back in chunks within
   the limit.

   **Language rules, only when the caller states a language:** in languages
   writing ordinals with a period, a number of **one to three digits**, or a
   valid **uppercase Roman numeral**, followed by a period is an ordinal, not
   a sentence end, unless it ends a paragraph: "1. FC Köln", "2. Weltkrieg",
   "Wilhelm II.", and "Ludwig XIV." stay whole, while sentences ending on a
   year ("seit 2019.") still split. The languages: de, da, no/nb/nn, fi, is,
   fo, et, lv, cs, sk, sl, hr, sr, bs, hu, tr (not Swedish, which writes
   ordinals as "1:a"; not Polish, for now). Codes are matched in two- or
   three-letter form, case-insensitively, ignoring region and script subtags
   (`de-AT`, `deu`, `ger`); an unknown code adds no rules and isn't an error.
   In these languages a sentence rarely ends on a bare numeral, and a missed
   boundary only merges two sentences (the size limit still holds), whereas a
   wrong split cuts a name.

   Without a stated language, script rules apply, so English's "He scored 3.
   Then…" still splits, **with one deliberate exception, the month safety
   net:** a number and period followed by a German month name ("am 3.
   Oktober", "31. Dez.") never splits, stated language or not, since German
   text sometimes arrives without one, and that sequence is almost never a
   sentence end elsewhere.

2. **Embed the sentences** with the model's `sentence_similarity` task, **each
   text's sentences in a batch of their own, in a fixed order**, so a text's
   numbers are identical however a request groups texts (see determinism). A
   long text's batch may be divided into micro-batches (the model library
   does so internally), **provided they depend only on that text's own
   sentences**: texts are never merged into one batch, at any length.

3. **Break only as needed to fit `max_size`, at the weakest links.** A text
   that fits in one chunk *is* one chunk, however its topics shift. A span
   that doesn't fit is broken at the boundary, **among those where the part
   before it fits `max_size`**, whose consecutive sentences are least similar
   (cosine, rounded to 3 decimals; ties to the earliest), and the rest is
   broken the same way until every chunk fits.
   - **Avoid slivers:** don't choose a boundary leaving either side under
     `min_size` if another candidate exists.
   - **Prefer fuller chunks among near ties:** among candidates whose
     similarity is within `fill_margin` of the lowest (default 0.05), take the
     latest, so a chunk isn't cut short for a trivially lower similarity;
     clear differences still decide. Without this preference, chunks averaged
     about 70% of `max_size`: 1.4 times as many chunks as tight packing, each
     one more embedding call downstream.
   - **On an exact tie,** `fill_margin: 0` takes the earliest candidate, as
     the base rule does; any margin above 0 takes the latest, since an exact
     tie is within every margin.

   So similarity chooses *where* to break; size decides *whether* to, and
   settles near ties.

4. **Never break inside a quotation,** if at all possible. Text between
   quotation marks (`"…"`, `“…”`, `«…»`, `„…“`, `「…」`, `『…』`, and their
   full-width forms) is treated as one unit: no chunk boundary inside it.
   `《…》` is atomic too, whether a quotation or a title mark. Single quotes
   (`'…'`, `‘…’`) aren't, by default, since their characters double as
   apostrophes ("don’t … isn’t" would pair up); `atomic_single_quotes: true`
   includes them. Unbalanced marks (a quotation opened and never closed) are
   ignored rather than allowed to swallow the rest of the text.

   **Keeping a quotation whole outranks keeping sentences whole.** A
   quotation that fits `max_size` is never cut, even when it straddles two
   sentences that together exceed `max_size`: the sentences are split at the
   quotation's edges instead, as over-long sentences are, giving the
   quotation a chunk of its own if need be. A quotation's edge includes
   punctuation directly attached to it (a following comma or full stop, a
   preceding bracket), unless that would put it over `max_size`. Only a
   quotation itself longer than `max_size` is cut, at its own sentence
   boundaries by the same rule, and the chunks starting at those cuts are
   marked `broken_quote: true`.

### Guarantees

These are the test suite's properties. For every text and options:

- **Coverage:** chunks are in order, don't overlap, and together cover every
  non-whitespace character of the text exactly once. Whitespace between
  chunks belongs to neither; a chunk starts and ends on non-whitespace.
- **Size:** every chunk's `size` is at most `max_size`, except a single
  unsplittable unit (impossible after the last-resort split, but reported
  rather than failed).
- **Quotations:** no boundary inside a quotation, except those marked
  `broken_quote`, and those only inside a quotation longer than `max_size`.
- **Short texts:** a text within `max_size` is exactly one chunk, and costs
  no embedding at all. An empty or all-whitespace text has no chunks.
- **Determinism:** the same text, options, model, and chunker version always
  give the same chunks, **however the texts are batched**. When the model
  runs in bfloat16 (as on GPUs), batch composition (padding, kernel choices)
  can move a cosine by about 10⁻⁴, enough to flip a boundary between two
  nearly equal similarities, and no rounding fully prevents that: values
  near a rounding edge still flip. So invariance comes **by construction**:
  each text's sentences are embedded as a batch of their own, in a fixed
  order, giving the same numbers whatever else is in the request. Rounding to
  3 decimals and earliest-first tie-breaking then only smooth what's left.
  **The batch-invariance test is authoritative:** a text chunked alone and
  the same text chunked among a hundred others must agree, exactly.
  Identical results across different hardware aren't promised: clients
  cache by request, so each deployment needs only to agree with itself.
- **Size balance:** no chunk smaller than `min_size` where another choice
  existed.
- **Sentences** (when included) cover the text the same way chunks do, and
  every chunk boundary is a sentence boundary, a quotation's edge (to keep a
  quotation whole), or a split inside an over-long sentence.

### Versioning

`chunker.version` changes whenever any rule changes (sentence splitting,
quotation handling, language rules, the breaking rule, rounding), even if
most outputs stay the same. Clients rely on it to know cached chunks are
still right. A new embedding model changes `model` as well, which clients
also key on.

Its format is SemVer with build metadata identifying the abbreviation list in
use (`1.4.0+abbr.…`), so editing the list changes the version by itself.
**Clients treat the whole string as opaque:** compared for equality,
recorded as provenance, never parsed or ordered. Different abbreviation sets
thus give different versions, so their chunks never share a cache entry.

### Limits, published in `/info`

| Key | Meaning |
|---|---|
| `chunk.version` | the chunker's current version (as the reply reports it) |
| `chunk.max_texts` | the most texts per request (default 10,000) |
| `chunk.max_text_chars` | the longest text accepted, in characters (default **500,000**: a short novel, 250,000 to 350,000 characters in English, with headroom) |
| `chunk.max_total_chars` | the most characters per request, all texts together (default **2,000,000**, at least four times the longest text) |

These are operational guards, not design limits: mbdr chunks text by text,
so they're configuration (`MBDR_CHUNK_MAX_*`), raised if a deployment needs.
Clients should read them from `/info` rather than hardcode them, split their
batches to fit, and refuse a single text over `chunk.max_text_chars` before
sending, with an error naming the limit, never truncating it.

## Using it from a client

A client that caches chunks should key each text's entry on: the text
itself, **its language as given** (it changes results through language
rules), every request option affecting chunks (`max_size`, `min_size`,
`fill_margin`, `size_unit`, `atomic_single_quotes`, `extra_abbreviations`,
and the vector options when vectors are included), and the reply's
`chunker.version`, `chunker.compute_dtype`, and `model`. With that key, an
unchanged text is never sent twice, even across a rebuild from scratch, and
a rule change, a new model, or an edited abbreviation list invalidates
exactly the entries it could affect.

To turn a reply into chunk texts, slice the original:
`text[chunk["start"]:chunk["end"]]`. Short fields such as titles can go in
the same request; they come back as one chunk each.

## What the tests cover

The suite (`tests/`) checks the guarantees above on every chunking test, and
covers in particular:

- An English article well over `max_size`: chunks fit, break at topic
  shifts, cover everything.
- A Chinese article (no spaces; `。` sentences): sensible chunks, offsets
  correct when sliced in Python.
- Mixed scripts in one text (English quoting Chinese, or Russian with Latin
  names).
- Quotations: a short quotation spanning what would be the best boundary
  (moved, not cut); a quotation longer than `max_size` (cut at its
  sentences, marked); a short quotation straddling two sentences that
  together exceed `max_size` (kept whole, the sentences split at its edges);
  unbalanced quotation marks (ignored); apostrophes ("don’t … isn’t") not
  mistaken for quotations; `《…》` kept whole.
- Breaking: a long text with its least similar boundary after its first
  sentence (no one-sentence sliver: `min_size` holds); `fill_margin`
  choosing the later of two nearly equal boundaries, and the lower
  similarity at 0; on an exact tie, the earliest at 0 and the latest at
  0.001.
- A Thai text: chunked by the last-resort split, marked `unsegmented`.
- German ordinals, with `languages: ["de"]`: "1. FC Köln", "2. Weltkrieg",
  "am 3. Oktober", "31. Dez." stay within sentences; "seit 2019." splits;
  "Wilhelm II." and "Ludwig XIV." don't. The same text without a stated
  language splits as script rules say, except for the month safety net; "He
  scored 3. Then…" (English, or no language) splits.
- Listed words: "Yahoo! Finance" and "Mamma Mia! Here We Go Again" stay
  whole; "Is it Yahoo? Maybe." and "Mia! Come here." split; an
  `extra_abbreviations` entry ending in "?" works the same way for "?"; a
  multi-word entry matches across a line break; entries with a digit, a
  hyphen, or a doubled mark are rejected with a 400; the list is reported in
  `chunker`.
- Over-long input: a single sentence longer than `max_size`, in English and
  in Chinese (split at clause marks first, then whitespace); a text that is
  one sentence of 50,000 characters; one "word" of 20,000 characters, split
  between characters with emoji joiner sequences and flags kept whole; a
  long sentence holding a short quotation mid-way, never cut inside it.
- Emoji and supplementary-plane characters before a boundary: offsets in
  code points.
- Empty, all-whitespace, and very short texts.
- Determinism: a text chunked alone, and within a batch of many others,
  gives identical chunks, including a text near `chunk.max_text_chars`
  (micro-batches never mix texts).
- `chunk_vectors` equal `/embed` of the chunk texts, to the numeric
  tolerance `/embed` itself guarantees, and decode with the stated `dtype`
  and `dim`.

The guarantees that a stand-in model can't test (batch invariance under
bfloat16, and chunk vectors matching `/embed`) run against real weights in
`tests/test_chunk_model.py`, marked slow.
