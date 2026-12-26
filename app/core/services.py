"""Builds the real (Hugging Face) components once, for the CLI now and FastAPI later."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings, get_settings
from app.database.qdrant_store import QdrantStore, create_client
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.embeddings import FastEmbedDense, FastEmbedSparse
from app.retrieval.reranker import FastEmbedReranker
from app.retrieval.retriever import HybridRetriever


@dataclass
class Services:
    settings: Settings
    store: QdrantStore
    pipeline: IngestionPipeline
    retriever: HybridRetriever


def build_services(settings: Settings | None = None, *, with_reranker: bool = True) -> Services:
    settings = settings or get_settings()
    cache = settings.model_cache_dir

    dense = FastEmbedDense(settings.dense_model, cache_dir=cache)
    sparse = FastEmbedSparse(settings.sparse_model, cache_dir=cache)
    reranker = FastEmbedReranker(settings.reranker_model, cache_dir=cache) if with_reranker else None

    store = QdrantStore(create_client(settings), settings.collection, dense.dimension)
    store.ensure_collection()
    return Services(
        settings=settings,
        store=store,
        pipeline=IngestionPipeline(store, dense, sparse),
        retriever=HybridRetriever(store, dense, sparse, reranker),
    ) 
