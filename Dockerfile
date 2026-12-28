FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
RUN pip install --no-cache-dir uv

# Dependencies first, so code changes do not invalidate this layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra anthropic --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --extra anthropic --no-editable

RUN useradd --create-home --uid 10001 opsagent && mkdir /app/data && chown opsagent /app/data
USER opsagent
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "--factory", "opsagent.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
