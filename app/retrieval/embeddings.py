"""Dense and sparse embedders (Hugging Face models via FastEmbed).

The Protocols let tests (and a future OpenAI/other provider) plug in without touching
the rest of the code.
"""

from __future__ import annotations

from typing import Protocol

from app.core.types import SparseVec


class DenseEmbedder(Protocol):
    dimension: int

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class SparseEmbedder(Protocol):
    def embed_passages(self, texts: list[str]) -> list[SparseVec]: ...
    def embed_query(self, text: str) -> SparseVec: ...


class FastEmbedDense:
    """Dense vectors, e.g. BAAI/bge-small-en-v1.5 (384 dimensions)."""

    def __init__(self, model_name: str, cache_dir: str | None = None, batch_size: int = 4):
        # Small batches keep the attention workspace (~12 * 512^2 floats per item) small;
        # batch 32 needed ~400 MB just for the attention buffer.
        from fastembed import TextEmbedding  # imported lazily: loading is slow

        self.model_name = model_name
        self.batch_size = batch_size
        # Disable the ONNX CPU memory arena: it pre-reserves hundreds of MB and causes
        # allocation failures on memory-constrained machines / small free-tier containers.
        self._model = TextEmbedding(
            model_name=model_name, cache_dir=cache_dir, enable_cpu_mem_arena=False
        )
        self.dimension = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class FastEmbedSparse:
    """Sparse keyword vectors, e.g. Qdrant/bm25 (needs the IDF modifier in Qdrant)."""

    def __init__(self, model_name: str, cache_dir: str | None = None):
        from fastembed import SparseTextEmbedding

        self.model_name = model_name
        self._model = SparseTextEmbedding(
            model_name=model_name, cache_dir=cache_dir, enable_cpu_mem_arena=False
        )

    @staticmethod
    def _convert(embedding) -> SparseVec:
        return SparseVec(embedding.indices.tolist(), embedding.values.tolist())

    def embed_passages(self, texts: list[str]) -> list[SparseVec]:
        return [self._convert(e) for e in self._model.passage_embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> SparseVec:
        return self._convert(next(iter(self._model.query_embed(text))))