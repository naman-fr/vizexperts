# CPU-only image: runs the CLI by default; `docker run ... uvicorn` serves the HTTP API.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
RUN pip install ".[api]"

ENV CADCHECK_CONFIG_DIR=/app/configs
# Mount the dataset at /data and an output folder at /out.
ENTRYPOINT ["cadcheck"]
CMD ["--help"]
