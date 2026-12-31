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

# Prebuilt index of the 6 demo papers (keeps image build fast and deterministic).
COPY deploy/qdrant_seed ./data/qdrant

RUN mkdir -p /app/data/raw /app/data/models /app/data/uploads \
    && python -c "from app.core.services import build_services; s=build_services(with_reranker=False); s.store.client.close(); print('models cached')"

EXPOSE 7860

# Seed only if no prebuilt index was baked in (e.g. custom builds without deploy/qdrant_seed).
CMD ["sh", "-c", "if [ ! -f /app/data/qdrant/meta.json ]; then python scripts/seed_corpus.py; fi; exec uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
