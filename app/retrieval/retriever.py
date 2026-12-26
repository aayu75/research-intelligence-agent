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
        self._documents: tuple[int, list[str]] | None = None  # (chunk count, document ids)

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
        return self._finish(query, mode, results, top_k, rerank, (t0, t1, t2))

    def search_balanced(
        self,
        query: str,
        *,
        per_doc: int = 3,
        top_k: int = 6,
        mode: SearchMode = "hybrid",
        rerank: bool = True,
        document_ids: Sequence[str] | None = None,
        sections: Sequence[str] | None = None,
    ) -> RetrievalResult:
        """Take the best `per_doc` passages from EACH document, then rerank the pooled set.

        A plain search lets the one paper that matches the wording best fill the whole
        result list, which breaks questions that compare several papers. Searching every
        document separately guarantees each paper a place in the candidate pool.
        """
        t0 = time.perf_counter()
        dense_vec = self.dense.embed_query(query) if mode in ("hybrid", "dense") else None
        sparse_vec = self.sparse.embed_query(query) if mode in ("hybrid", "sparse") else None
        t1 = time.perf_counter()

        pooled: list[tuple[int, RetrievedChunk]] = []
        for doc_id in (document_ids or self._document_ids()):
            hits = self.store.search(
                dense_vec, sparse_vec, mode=mode, limit=per_doc, prefetch_limit=per_doc * 2,
                document_ids=[doc_id], sections=sections,
            )
            pooled += [(rank, RetrievedChunk(chunk=c, score=s)) for rank, (c, s) in enumerate(hits)]
        # without a reranker, interleave documents: every paper's best passage first
        pooled.sort(key=lambda pair: (pair[0], -pair[1].score))
        results = [r for _, r in pooled]
        t2 = time.perf_counter()
        return self._finish(query, mode, results, top_k, rerank, (t0, t1, t2))

    # ------------------------------------------------------------------ helpers

    def _document_ids(self) -> list[str]:
        count = self.store.count()
        if self._documents is None or self._documents[0] != count:
            self._documents = (count, [d["document_id"] for d in self.store.list_documents()])
        return self._documents[1]

    def _finish(self, query, mode, results, top_k, rerank, marks) -> RetrievalResult:
        t0, t1, t2 = marks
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