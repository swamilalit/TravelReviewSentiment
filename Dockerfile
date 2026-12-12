# CPU inference image. The model is mounted at /models (or baked in by copying models/).
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/models/distilbert-tripadvisor

LABEL org.opencontainers.image.source="https://github.com/swamilalit/TravelReviewSentiment" \
      org.opencontainers.image.licenses="MIT"
WORKDIR /app
# CPU-only torch keeps the image ~1 GB smaller than the default CUDA wheel.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[serve]"

RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "travelsentiment.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
