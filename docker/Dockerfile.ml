# Base image for Kubeflow pipeline pods: project package + ML dependencies.
# build:  docker build -f docker/Dockerfile.ml -t crop-ml:latest .
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-orchestration.txt ./
RUN pip install --no-cache-dir --default-timeout=300 --retries=10 -r requirements.txt \
    && pip install --no-cache-dir --default-timeout=300 --retries=10 -r requirements-orchestration.txt
# source + configs + feature repo + raw data snapshot (secrets are NEVER copied; see .dockerignore)
COPY src ./src
COPY configs ./configs
COPY feature_store ./feature_store
COPY pipelines ./pipelines
COPY scripts ./scripts
RUN useradd -m mluser && chown -R mluser /app
USER mluser
