# syntax=docker/dockerfile:1.7
#
# Three stages: resolve dependencies, fetch weights, assemble runtime.
# Nothing in the runtime image reaches the network.
#
# Build (CPU, the default):
#   DOCKER_BUILDKIT=1 docker build --secret id=hf_token,env=HF_TOKEN -t mbdr:local .
#
# Another model: give its profile's name, and if the profile is in a file of
# your own, that file's path within the build context:
#   --build-arg MBDR_MODEL_PROFILE=my-model --build-arg PROFILES_FILE=deploy/profiles.json
#
# Build (CUDA): point the `pytorch-cpu` source in pyproject.toml at a cu124
# wheel index, or drop it and the torch-source group and take the default PyPI
# wheel. Then set MBDR_DEVICE=cuda.
#
# EmbeddingGemma is a gated repo, so the fetch needs a token. Better still,
# for builds that don't depend on a third party or on whose token is current:
# mirror the weights to internal storage once and COPY them in instead.

ARG PYTHON_VERSION=3.12
# Poetry 2: pyproject.toml uses the [project] table, which 1.x can't read.
# 2.5.2 is what wrote poetry.lock; keep the two in step.
ARG POETRY_VERSION=2.5.2
# The profile the image serves: chosen at build, because the weights are.
ARG MBDR_MODEL_PROFILE=embeddinggemma-300m

# --------------------------------------------------------------------------
# Stage 1: dependencies
# --------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS deps

ARG POETRY_VERSION
ENV PIP_NO_CACHE_DIR=1 \
    POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_CREATE=true \
    POETRY_VIRTUALENVS_IN_PROJECT=true

RUN pip install --no-cache-dir "poetry==${POETRY_VERSION}"

WORKDIR /app
COPY pyproject.toml poetry.lock* /app/

# --no-root deliberately: install dependencies only, then COPY the package in
# the later stages and put it on the path via PYTHONPATH. Poetry's root-install
# behaviour under --only varies by version, and the image build should not
# depend on it. Locally you get the editable install; here you get a copy.
RUN poetry install --only main --extras server --no-root \
 && find /app/.venv -name '__pycache__' -type d -prune -exec rm -rf {} + \
 && find /app/.venv -name '*.pyc' -delete

# --------------------------------------------------------------------------
# Stage 2: fetch weights
# --------------------------------------------------------------------------
# `mbdr download`, as on a laptop: the profile's repo at its pinned commit,
# checked against the profile before it's kept. It runs on stage 1's locked
# dependencies, the same versions the runtime loads the weights with.
FROM deps AS fetch

ARG MBDR_MODEL_PROFILE
# A path in the build context to a profiles file of your own; empty means
# the profiles shipped in mbdr/data/.
ARG PROFILES_FILE=

COPY mbdr/ /app/mbdr/

# The Hugging Face cache is a cache mount, so rebuilding after a code change
# copies the weights from it instead of downloading them again. The build
# context is bind-mounted only so PROFILES_FILE can name a file in it. The
# profiles file used is copied out with the weights, so the runtime serves
# exactly the profile they were checked against.
RUN --mount=type=secret,id=hf_token,required=false \
    --mount=type=cache,target=/root/.cache/huggingface \
    --mount=type=bind,target=/context \
    set -eu; \
    token="$(cat /run/secrets/hf_token 2>/dev/null || true)"; \
    if [ -n "$token" ]; then export HF_TOKEN="$token"; fi; \
    if [ -n "$PROFILES_FILE" ]; then \
      export MBDR_PROFILES_PATH="/context/$PROFILES_FILE"; \
    fi; \
    PYTHONPATH=/app /app/.venv/bin/python -m mbdr download \
      --profile "$MBDR_MODEL_PROFILE" --to /opt/model; \
    cp "${MBDR_PROFILES_PATH:-/app/mbdr/data/profiles.json}" /opt/profiles.json

# --------------------------------------------------------------------------
# Stage 3: runtime
# --------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime

ARG MBDR_MODEL_PROFILE

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MBDR_MODEL_PATH=/opt/model \
    MBDR_MODEL_PROFILE=${MBDR_MODEL_PROFILE} \
    MBDR_PROFILES_PATH=/opt/profiles.json \
    PATH="/app/.venv/bin:$PATH"

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=deps  /app/.venv  /app/.venv
COPY --from=fetch /opt/model  /opt/model
COPY --from=fetch /opt/profiles.json  /opt/profiles.json

# The package as a unit, its data with it (mbdr/data/: profiles and the
# abbreviation list). Adding a module or a data file needs no change here.
COPY mbdr/ /app/mbdr/

RUN useradd --create-home --uid 10001 embed \
 && chown -R embed:embed /app /opt/model
USER embed

EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=3s --start-period=90s --retries=6 \
  CMD curl -fsS http://localhost:8080/health || exit 1

# Single worker. encode() batches internally; multiple uvicorn workers would
# each load their own copy of the model and fight over the accelerator.
CMD ["uvicorn", "mbdr.server:app", \
     "--host", "0.0.0.0", "--port", "8080", \
     "--workers", "1", \
     "--timeout-keep-alive", "75"]
