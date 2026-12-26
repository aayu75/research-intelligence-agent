"""Query-time retrieval: embed the query, search Qdrant, optionally rerank."""

from __future__ import annotations

import time
from collections.abc import Sequence

from app.database.qdrant_store import QdrantStore

from .embeddings import DenseEmbedder, SparseEmbedder
from .models import RetrievalResult, RetrievedChunk, SearchMode
from .reranker import Reranker


class HybridRetriever:
    def __init__(
        self,
        store: QdrantStore,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        reranker: Reranker | None = None,
    ):
        self.store = store
        self.dense = dense
        self.sparse = sparse
        self.reranker = reranker

    def search(
        self,
        query: str,
        *,
        top_k: int = 6,
        candidates: int = 30,
        mode: SearchMode = "hybrid",
        rerank: bool = True,
        document_ids: Sequence[str] | None = None,
        sections: Sequence[str] | None = None,
    ) -> RetrievalResult:
        """Fetch `candidates` passages, rerank them, return the best `top_k`.

        mode lets the evaluation framework compare dense-only, sparse-only and hybrid.
        """
        t0 = time.perf_counter()
        dense_vec = self.dense.embed_query(query) if mode in ("hybrid", "dense") else None
        sparse_vec = self.sparse.embed_query(query) if mode in ("hybrid", "sparse") else None
        t1 = time.perf_counter()

        hits = self.store.search(
            dense_vec, sparse_vec, mode=mode, limit=max(candidates, top_k),
            prefetch_limit=max(candidates, top_k) * 2,
            document_ids=document_ids, sections=sections,
        )
        t2 = time.perf_counter()

        results = [RetrievedChunk(chunk=c, score=s) for c, s in hits]
        reranked = bool(rerank and self.reranker and results)
        if reranked:
            scores = self.reranker.score(query, [r.chunk.text for r in results])
            for r, s in zip(results, scores):
                r.rerank_score = s
            results.sort(key=lambda r: r.rerank_score, reverse=True)
        t3 = time.perf_counter()

        ms = lambda a, b: round((b - a) * 1000, 2)
        return RetrievalResult(
            query=query, mode=mode, reranked=reranked, results=results[:top_k],
            timings_ms={"embed": ms(t0, t1), "search": ms(t1, t2),
                        "rerank": ms(t2, t3), "total": ms(t0, t3)},
        )