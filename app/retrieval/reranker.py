"""Cross-encoder reranking (Hugging Face model via FastEmbed)."""

from __future__ import annotations

from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]:
        """One relevance score per passage; higher is better."""
        ...


class FastEmbedReranker:
    """Default: Xenova/ms-marco-MiniLM-L-6-v2 (small, CPU friendly).
    A stronger but larger option is BAAI/bge-reranker-base (~1 GB)."""

    def __init__(self, model_name: str, cache_dir: str | None = None, batch_size: int = 32):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self._model.rerank(query, passages, batch_size=self.batch_size)]