# Gradio demo. Trains the UCI 20k model at build time, so the container starts in seconds.
#   docker build -t roman-urdu-sentiment .
#   docker run -p 7860:7860 roman-urdu-sentiment
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra demo --no-install-project

COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --extra demo && rus train --dataset uci20k

ENV GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860
EXPOSE 7860
CMD ["python", "-m", "roman_urdu_sentiment.app"]
