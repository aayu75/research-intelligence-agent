FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    QDRANT_PATH=/app/data/qdrant \
    MODEL_CACHE_DIR=/app/data/models \
    UPLOAD_DIR=/app/data/uploads \
    PORT=7860 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts

# Bake the embedding models and (best effort) the 6-paper demo index into the image.
RUN mkdir -p /app/data/raw /app/data/models /app/data/qdrant /app/data/uploads \
    && python -c "from app.core.services import build_services; s=build_services(with_reranker=False); s.store.client.close(); print('models cached')" \
    && (python scripts/seed_corpus.py || true)

EXPOSE 7860

# Retry seeding at startup (no-op when already indexed; tolerates offline starts).
CMD ["sh", "-c", "python scripts/seed_corpus.py; exec uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
