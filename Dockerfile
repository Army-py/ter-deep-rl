# TER reward-design experiments -- reproducible training/evaluation image.
#
# Built on the official uv image (Debian bookworm slim + Python 3.11) so the
# environment matches the project's `requires-python = ">=3.11,<3.12"`.
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

# System libraries needed to compile Box2D from source (pulled in by
# `gymnasium[box2d]`): SWIG generates the bindings, build-essential compiles
# the C++ extension against the Python headers shipped in the base image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        swig \
    && rm -rf /var/lib/apt/lists/*

# uv settings tuned for containers: install into a project-local .venv, copy
# files out of the cache (bind-mounted caches are not in the final layer),
# pre-compile bytecode, and never try to fetch a managed Python -- use the
# interpreter already in the image.
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Resolve and install dependencies first, keyed only on the lockfile + manifest
# so this expensive layer is cached across source-only changes.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project

# Copy the rest of the project and install the `ter` package itself (editable,
# so a bind-mounted ./src reflects live edits during development).
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen

# Make the venv's entrypoints (python, pytest, tensorboard) the default.
ENV PATH="/app/.venv/bin:$PATH"

# Sensible default: run one experiment. Overridden per service in compose.
CMD ["python", "scripts/run_experiment.py", "experiments/configs/baseline.yaml"]
