FROM python:3.12-slim

WORKDIR /app

RUN useradd --create-home --shell /bin/bash evaluser

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY benchmarks ./benchmarks
COPY configs ./configs

RUN pip install --no-cache-dir . && chown -R evaluser:evaluser /app

USER evaluser

ENTRYPOINT ["mcp-eval"]
CMD ["--help"]
