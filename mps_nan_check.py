"""Which configurations return NaN vectors on this machine? Loads the model as
the server does and embeds texts of very different lengths, batched together
and one at a time. Changes nothing; installs nothing."""

import numpy as np
import torch
import transformers
from sentence_transformers import SentenceTransformer

PREFIX = "title: none | text: "
TEXTS = {  # name -> text, from 6 to about 6,000 characters
    "tiny": "Nepal.",
    "short": "The claim is false, according to the ministry's statement.",
    "medium": " ".join(["The White House announced new sanctions on Tuesday."] * 4),
    "long": " ".join(["The White House announced new sanctions on Tuesday."] * 40),
    "huge": " ".join(["Washington has consistently denied the allegation."] * 120),
}
BATCHES = {
    "all five": ["tiny", "short", "medium", "long", "huge"],
    "short+medium": ["short", "medium"],  # mild padding, like real traffic
    "medium+long": ["medium", "long"],
}

print(f"torch {torch.__version__} | transformers {transformers.__version__} "
      f"| mps available: {torch.backends.mps.is_available()}")


def bad(model, names):
    vectors = model.encode([PREFIX + TEXTS[name] for name in names], convert_to_numpy=True)
    return [name for name, row in zip(names, vectors) if not np.isfinite(row).all()]


configs = [("mps", attention, dtype)
           for attention in ("sdpa", "eager")
           for dtype in (torch.bfloat16, torch.float32)]
configs.append(("cpu", "sdpa", torch.float32))  # the Linux image's setup

for device, attention, dtype in configs:
    model = SentenceTransformer(
        "./model", device=device, model_kwargs={"attn_implementation": attention}
    ).to(dtype)
    label = f"{device} {attention:5} {str(dtype).replace('torch.', ''):8}"
    results = {name: bad(model, names) for name, names in BATCHES.items()}
    alone = [name for name in TEXTS if bad(model, [name])]
    verdict = "CLEAN" if not alone and not any(results.values()) else "NaN"
    details = "  ".join(f"{name}: {found or '-'}" for name, found in results.items())
    print(f"{verdict:5} {label} | {details} | alone: {alone or '-'}")
