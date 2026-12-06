"""Minimal consumer: stream a corpus into one preallocated matrix.

Run with:  python -m mbdr.ingest_example
"""

import time

import numpy as np

from . import settings
from .client import embed, embed_corpus

URL = settings.read("URL")


def load_chunks() -> list[str]:
    # Replace with your chunker. 256-512 tokens is the useful range for
    # stance retrieval: large enough to hold a complete argument, small
    # enough that attention stays cheap.
    return [f"Example chunk number {i} discussing some claim." for i in range(5000)]


def main() -> None:
    chunks = load_chunks()

    t0 = time.perf_counter()

    def progress(done, total):
        if done % 2048 == 0 or done == total:
            el = time.perf_counter() - t0
            print(f"  {done}/{total}  {done/el:.0f} rows/s", flush=True)

    # dim=256 is a real option: ~1.3 points of English MTEB mean for a third
    # of the storage and search cost, with a cross-encoder downstream.
    mat, meta = embed_corpus(chunks, url=URL, dim=None, progress=progress)

    print(f"\n{mat.shape} {mat.dtype} contiguous={mat.flags['C_CONTIGUOUS']}")
    print(f"model={meta.model} prompt={meta.prompt!r} normalized={meta.normalized}")

    # Record these alongside the index. Provenance for the vectors.
    np.save("corpus.npy", mat)
    with open("corpus.meta", "w") as fh:
        fh.write(f"{meta.model}\n{meta.prompt}\n{meta.dim}\n")

    # Query side uses a different prompt against the same index.
    q = embed(
        ["Remote work increases developer productivity."],
        kind="query",
        task="fact_checking",
        url=URL,
    )
    scores = mat @ q[0]  # already normalized: this is cosine
    top = np.argsort(-scores)[:5]
    print("\ntop 5:", [(int(i), round(float(scores[i]), 4)) for i in top])


if __name__ == "__main__":
    main()
