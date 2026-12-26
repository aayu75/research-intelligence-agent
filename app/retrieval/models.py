"""Result models returned by retrieval."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.core.types import SearchMode
from app.ingestion.chunk_models import Chunk


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float = Field(description="Score from Qdrant (RRF fusion score in hybrid mode)")
    rerank_score: float | None = None


class RetrievalResult(BaseModel):
    query: str
    mode: SearchMode
    reranked: bool
    results: list[RetrievedChunk]
    timings_ms: dict[str, float] = Field(
        default_factory=dict, description="embed / search / rerank / total, for latency evaluation"
    )