"""Step 3 check: retriever + store with tiny fake embedders (no model downloads)."""
import re
import zlib

from qdrant_client import QdrantClient

from app.core.types import SparseVec
from app.database import QdrantStore
from app.ingestion.chunk_models import Chunk
from app.retrieval import HybridRetriever

DIM = 64


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class FakeDense:
    dimension = DIM

    def _vec(self, text):
        v = [0.0] * DIM
        for t in tokens(text):
            v[zlib.crc32(t.encode()) % DIM] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_passages(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeSparse:
    def _vec(self, text):
        counts = {}
        for t in tokens(text):
            i = zlib.crc32(t.encode()) % 100_000
            counts[i] = counts.get(i, 0) + 1
        idx = sorted(counts)
        return SparseVec(idx, [float(counts[i]) for i in idx])

    def embed_passages(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class LongestFirst:
    """Stand-in reranker: prefers longer passages."""

    def score(self, query, passages):
        return [float(len(p)) for p in passages]


def make_chunk(i, section, canonical, text, page):
    return Chunk(
        chunk_id=f"doc1-{i:04d}", chunk_index=i, document_id="doc1", document_name="demo.pdf",
        document_title="Demo Paper", text=text, page_start=page, page_end=page,
        section=section, section_path=[section], section_canonical=canonical,
        token_estimate=10, char_count=len(text), content_hash="x",
    )


chunks = [
    make_chunk(0, "2 Methods", "methods", "We fuse dense and BM25 rankings with reciprocal rank fusion.", 2),
    make_chunk(1, "3 Results", "results", "Recall at five improves by several points over the dense baseline.", 3),
    make_chunk(2, "4 Limitations", "limitations", "We only evaluate English papers from a few domains.", 4),
]

dense, sparse = FakeDense(), FakeSparse()
store = QdrantStore(QdrantClient(":memory:"), "demo", DIM)
store.ensure_collection()
texts = [c.embedding_text() for c in chunks]
store.upsert_chunks(chunks, dense.embed_passages(texts), sparse.embed_passages(texts))

retriever = HybridRetriever(store, dense, sparse, LongestFirst())

for mode in ("hybrid", "dense", "sparse"):
    r = retriever.search("reciprocal rank fusion of rankings", mode=mode, rerank=False, top_k=3)
    assert r.results[0].chunk.section_canonical == "methods", (mode, r.results[0].chunk.section)
    assert r.reranked is False and r.results[0].rerank_score is None

r = retriever.search("which papers were evaluated", top_k=3, rerank=True)
assert r.reranked and all(x.rerank_score is not None for x in r.results)
scores = [x.rerank_score for x in r.results]
assert scores == sorted(scores, reverse=True)
assert set(r.timings_ms) == {"embed", "search", "rerank", "total"}

only = retriever.search("evaluate", sections=["limitations"], rerank=False, top_k=5)
assert [x.chunk.section_canonical for x in only.results] == ["limitations"]

print("retrieval ok  | timings_ms:", r.timings_ms)