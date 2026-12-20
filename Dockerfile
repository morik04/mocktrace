FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app

COPY pyproject.toml README.md ./
COPY src ./src
COPY examples ./examples
COPY tests ./tests

RUN pip install --no-cache-dir pytest==8.3.5

# Layer 1 (Offline CI): Runs deterministic Pytest & cassette replay checks with zero live API calls.
CMD ["sh", "-c", "pytest -v && python -m mocktrace replay examples/traces/support_mcp_agent.json --max-tokens 6000"]
