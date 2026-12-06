"""Conformance test: does the deployed server match the reference semantics?

Run against whichever server is live -- metal or container, MPS or CUDA or
CPU. The reference is sentence-transformers loading the same weights locally.

This is the test that catches the failure modes that produce *plausible but
slightly wrong* embeddings, which is the worst outcome available here:

  1. include_prompt mismatch. If the model's Pooling module has
     include_prompt=False, then encode(text, prompt=P) masks the prompt tokens
     out of pooling, while our server (and any HTTP server) pools over
     everything it is sent. Manual prefixing would then NOT be equivalent to
     the reference, and the whole client-side-prefix design is wrong.
     (EmbeddingGemma publishes include_prompt=True, so this should pass --
     but verify per model, and again after any version bump.)
  2. Prompt drift between the eval harness and production.
  3. Silent dtype changes (e.g. an fp16 default, which EmbeddingGemma's
     activations do not support).
  4. Behaviour changes on a server or library version bump.

Usage:
    poetry install -E server --with dev
    python -m mbdr.conformance --model-path ./model --url http://localhost:8080
"""

from __future__ import annotations

import argparse

import numpy as np
import requests

from .client import embed

# Spans the length distribution deliberately: short, typical-chunk, and long
# enough to approach truncation. Length interacts with pooling and padding,
# so a single-length probe set hides real bugs.
TEXTS = [
    "Nepal.",
    "The claim is false.",
    "Remote work increases developer productivity for senior engineers.",
    "Bangladesh's ready-made garment sector accounts for a large share of "
    "national export earnings, a structural feature that distinguishes its "
    "economy from Nepal's, which relies more heavily on remittances and "
    "tourism.",
    " ".join(["The White House announced new sanctions on Tuesday."] * 40),
    " ".join(["Washington has consistently denied the allegation."] * 120),
]


def check_include_prompt(model) -> bool:
    """Report the Pooling module's include_prompt setting.

    True  -> manual prefixing is equivalent to the prompt= kwarg. Good.
    False -> they differ, and client-side prefixing is NOT faithful.
    """
    for module in model:
        if hasattr(module, "include_prompt"):
            return bool(module.include_prompt)
    return True  # older versions had no such flag; behaviour is include


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/opt/model")
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument(
        "--atol",
        type=float,
        default=None,
        help="largest allowed per-component difference (default: by the "
        "server's dtype -- 2e-3 for float32, 5e-3 for bfloat16 or float16)",
    )
    ap.add_argument("--min-cosine", type=float, default=0.9995)
    ap.add_argument(
        "--reference-device",
        default="cpu",
        help="where to run the reference model (default: cpu). The reference "
        "is the ground truth, so it shouldn't share the server's accelerator: "
        "on Apple GPUs, sentence-transformers' default kernel returns NaN for "
        "padded rows, which made the reference itself wrong",
    )
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    info = requests.get(f"{args.url}/info", timeout=30).json()
    doc_prompt = info["document_prompt"]
    query_prompt = info["query_tasks"][info["default_query_task"]]
    print(
        f"server: model={info['model']} dim={info['dim']} "
        f"device={info['device_actual']} dtype={info['dtype_actual']} "
        f"attention={info['attention']}"
    )
    if args.atol is None:
        args.atol = _default_atol(info["dtype_actual"])
    print(f"tolerance: cosine >= {args.min_cosine}, max abs <= {args.atol:g}")
    print(f"document prompt: {doc_prompt!r}")
    print(f"query prompt:    {query_prompt!r}")

    model = SentenceTransformer(args.model_path, device=args.reference_device)
    print(f"reference: device={args.reference_device} dtype=float32")
    print("\nreference module stack:", [type(m).__name__ for m in model])
    print("server module stack:   ", info.get("modules"))
    if info.get("modules") and info["modules"] != [type(m).__name__ for m in model]:
        print(
            "  WARNING: module stacks differ. EmbeddingGemma's two Dense\n"
            "  projections after Pooling are easy to drop silently."
        )

    inc = check_include_prompt(model)
    print(f"\ninclude_prompt = {inc}")
    if not inc:
        print(
            "  WARNING: prompt tokens are masked out of pooling by the\n"
            "  reference. Client-side prefixing is not equivalent and this\n"
            "  server's output will diverge. Do not proceed on this design."
        )

    failures = 0

    for kind, prompt in (("document", doc_prompt), ("query", query_prompt)):
        # Reference: manual concatenation, matching what the server does.
        ref = model.encode(
            [prompt + t for t in TEXTS],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        if not np.isfinite(ref).all():
            print(
                f"\n[{kind}] FAIL the reference itself returned non-finite "
                f"values on {args.reference_device}: compare against "
                "--reference-device cpu"
            )
            failures += 1
            continue

        got = embed(TEXTS, kind=kind, url=args.url).astype(np.float32)

        if got.shape != ref.shape:
            print(f"\n[{kind}] FAIL shape {got.shape} != {ref.shape}")
            failures += 1
            continue

        cos = np.sum(got * ref, axis=1)
        max_abs = float(np.max(np.abs(got - ref)))
        min_cos = float(np.min(cos))
        norms = np.linalg.norm(got, axis=1)

        ok = min_cos >= args.min_cosine and max_abs <= args.atol
        print(
            f"\n[{kind}] {'PASS' if ok else 'FAIL'}  "
            f"min_cos={min_cos:.6f}  max_abs={max_abs:.2e}  "
            f"norms=[{norms.min():.4f}, {norms.max():.4f}]"
        )
        if not ok:
            worst = int(np.argmin(cos))
            print(
                f"  worst row {worst} (len={len(TEXTS[worst])} chars): "
                f"cos={cos[worst]:.6f}"
            )
            failures += 1

    # Sanity: the prompt must actually change the vector. If it does not, the
    # server is silently ignoring prefixes.
    with_prompt = embed(TEXTS[:2], kind="query", url=args.url)
    as_doc = embed(TEXTS[:2], kind="document", url=args.url)
    delta = float(np.max(np.abs(with_prompt - as_doc)))
    print(f"\nquery vs document prompt max delta: {delta:.4f}")
    if delta < 1e-4:
        print("  FAIL: prompts are not being applied")
        failures += 1

    # Matryoshka truncation should stay unit-norm.
    small = embed(TEXTS[:3], kind="document", dim=256, url=args.url)
    n = np.linalg.norm(small, axis=1)
    print(f"dim=256 shape={small.shape} norms=[{n.min():.4f}, {n.max():.4f}]")
    if small.shape[1] != 256 or not np.allclose(n, 1.0, atol=1e-3):
        print("  FAIL: truncated vectors are not re-normalized")
        failures += 1

    # float16 wire dtype should not perturb ranking.
    f16 = embed(TEXTS, kind="document", dtype="float16", url=args.url)
    f32 = embed(TEXTS, kind="document", dtype="float32", url=args.url)
    d = float(np.max(np.abs(f16.astype(np.float32) - f32)))
    print(f"float16 wire max deviation: {d:.2e}")
    if d > 1e-2:
        print("  FAIL: float16 transport is lossier than expected")
        failures += 1

    print(f"\n{'ALL PASS' if failures == 0 else f'{failures} FAILURE(S)'}")
    return 1 if failures else 0


def _default_atol(dtype: str) -> float:
    """Per-component tolerance for the server's dtype. The reference runs in
    float32; a half-precision server differs from it by more per component
    (bfloat16 keeps 8 bits of mantissa), while the cosine stays well above
    the bar -- differences that size don't reorder retrieval."""
    return 5e-3 if "float16" in dtype else 2e-3  # matches bfloat16 and float16


if __name__ == "__main__":
    raise SystemExit(main())
