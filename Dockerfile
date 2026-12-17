# SupplyGraph backend image (FastAPI + trained GNN), used by Render (render.yaml). CPU-only PyTorch.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src src
COPY configs configs
COPY scripts scripts
COPY artifacts artifacts
RUN uv sync --frozen --no-dev

# data/ is not in git: rebuild it from the seed (deterministic), exactly as the README describes
RUN uv run --no-sync python scripts/generate_data.py && uv run --no-sync python scripts/build_graph.py

# Render's free plan has 512 MB: one torch thread and fewer malloc arenas keep the server near 400 MB
ENV PATH="/app/.venv/bin:$PATH" OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=2
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn supplygraph.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
