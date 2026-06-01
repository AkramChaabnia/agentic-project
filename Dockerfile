# ── Stage 1: Build ────────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /app

# Install uv for fast dependency resolution
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Copy dependency files first for layer caching
COPY pyproject.toml uv.lock ./
COPY src/ src/

# Install production dependencies only (no dev group)
RUN uv sync --no-dev --frozen

# ── Stage 2: Runtime ─────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

WORKDIR /app

# Copy virtual environment and source from builder
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY .env.example .env.example

# Ensure the venv is on PATH
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

# Create data directory for ChromaDB
RUN mkdir -p /app/data

EXPOSE 8501

# Default: run the Streamlit UI
CMD ["streamlit", "run", "src/agentic_poc/interface/streamlit_app.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]
