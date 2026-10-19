FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

ARG CONTEXT_SERVICE_INSTALL_EXTRAS=""

WORKDIR /app

COPY pyproject.toml README.md ./
COPY config.yaml ./
COPY alembic.ini ./
COPY alembic ./alembic
COPY src ./src

RUN if [ -n "$CONTEXT_SERVICE_INSTALL_EXTRAS" ]; then \
      pip install --no-cache-dir ".[${CONTEXT_SERVICE_INSTALL_EXTRAS}]"; \
    else \
      pip install --no-cache-dir .; \
    fi

EXPOSE 8100 8102

CMD ["context-service", "serve", "--host", "0.0.0.0", "--port", "8100"]
