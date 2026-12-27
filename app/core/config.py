"""Central settings. Every value can be overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .env import load_dotenv

load_dotenv()  # read .env once, before any setting is looked up


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    # Qdrant: a server URL (Docker) or, if QDRANT_PATH is set, an embedded local database.
    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL", "http://localhost:6333"))
    qdrant_path: str | None = field(default_factory=lambda: _env("QDRANT_PATH"))
    collection: str = field(default_factory=lambda: _env("QDRANT_COLLECTION", "research_chunks"))

    # Hugging Face models, run locally through FastEmbed (ONNX, no PyTorch needed).
    dense_model: str = field(default_factory=lambda: _env("DENSE_MODEL", "BAAI/bge-small-en-v1.5"))
    sparse_model: str = field(default_factory=lambda: _env("SPARSE_MODEL", "Qdrant/bm25"))
    reranker_model: str = field(
        default_factory=lambda: _env("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    )
    # Models are downloaded once from the Hugging Face Hub and cached here.
    model_cache_dir: str = field(default_factory=lambda: _env("MODEL_CACHE_DIR", "data/models"))


def get_settings() -> Settings:
    return Settings()