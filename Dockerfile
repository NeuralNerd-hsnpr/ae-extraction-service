FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY migrations ./migrations
RUN uv sync --locked --no-dev
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["uv", "run", "--no-dev", "uvicorn", "ae_service.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
