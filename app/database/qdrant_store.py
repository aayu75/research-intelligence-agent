"""Qdrant access: one collection holding a dense and a sparse vector per chunk."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.core.types import SearchMode, SparseVec
from app.ingestion.chunk_models import Chunk

logger = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "sparse"
UPSERT_BATCH = 64


def create_client(settings: Settings) -> QdrantClient:
    """Embedded local database if QDRANT_PATH is set, otherwise a Qdrant server."""
    if settings.qdrant_path:
        return QdrantClient(path=settings.qdrant_path)
    return QdrantClient(url=settings.qdrant_url)


def _sparse(vec: SparseVec) -> models.SparseVector:
    return models.SparseVector(indices=vec.indices, values=vec.values)


def build_filter(
    document_ids: Sequence[str] | None = None, sections: Sequence[str] | None = None
) -> models.Filter | None:
    """document_ids: restrict to these papers. sections: canonical names, e.g. ['methods']."""
    must = []
    if document_ids:
        must.append(models.FieldCondition(key="document_id", match=models.MatchAny(any=list(document_ids))))
    if sections:
        must.append(models.FieldCondition(key="section_canonical", match=models.MatchAny(any=list(sections))))
    return models.Filter(must=must) if must else None


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str, dense_dim: int):
        self.client = client
        self.collection = collection
        self.dense_dim = dense_dim

    # ------------------------------------------------------------------ setup

    def ensure_collection(self) -> None:
        """Create the collection if missing; refuse to reuse one with another vector size."""
        if self.client.collection_exists(self.collection):
            params = self.client.get_collection(self.collection).config.params
            existing = params.vectors[DENSE].size if isinstance(params.vectors, dict) else None
            if existing != self.dense_dim:
                raise ValueError(
                    f"Collection '{self.collection}' has dense size {existing}, but the embedding "
                    f"model produces {self.dense_dim}. Use another collection name or delete it."
                )
            return

        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=self.dense_dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                # IDF is computed by Qdrant, which is what the Qdrant/bm25 model expects.
                SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        with warnings.catch_warnings():
            # Embedded/in-memory Qdrant ignores payload indexes and warns; a server uses them.
            warnings.filterwarnings("ignore", message="Payload indexes have no effect")
            for field in ("document_id", "section_canonical"):
                self.client.create_payload_index(
                    self.collection, field, models.PayloadSchemaType.KEYWORD
                )
        logger.info("Created Qdrant collection '%s' (dense dim %d)", self.collection, self.dense_dim)

    # ------------------------------------------------------------------ write

    def upsert_chunks(
        self, chunks: Sequence[Chunk], dense: Sequence[Sequence[float]], sparse: Sequence[SparseVec]
    ) -> None:
        if not (len(chunks) == len(dense) == len(sparse)):
            raise ValueError("chunks, dense and sparse vectors must have the same length")
        points = [
            models.PointStruct(
                id=chunk.point_id,
                vector={DENSE: list(d), SPARSE: _sparse(s)},
                payload=chunk.to_payload(),
            )
            for chunk, d, s in zip(chunks, dense, sparse)
        ]
        for start in range(0, len(points), UPSERT_BATCH):
            self.client.upsert(self.collection, points[start:start + UPSERT_BATCH], wait=True)

    def delete_document(self, document_id: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=build_filter(document_ids=[document_id])),
            wait=True,
        )

    # ------------------------------------------------------------------ read

    def count(self, document_id: str | None = None) -> int:
        flt = build_filter(document_ids=[document_id]) if document_id else None
        return self.client.count(self.collection, count_filter=flt, exact=True).count

    def document_exists(self, document_id: str) -> bool:
        return self.count(document_id) > 0

    def list_documents(self) -> list[dict]:
        """Distinct indexed documents (id, name, title, chunk count). Fine for a few thousand chunks."""
        docs: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=256, offset=offset, with_payload=True, with_vectors=False
            )
            for p in points:
                payload = p.payload or {}
                doc = docs.setdefault(
                    payload["document_id"],
                    {
                        "document_id": payload["document_id"],
                        "document_name": payload.get("document_name"),
                        "document_title": payload.get("document_title"),
                        "chunks": 0,
                    },
                )
                doc["chunks"] += 1
            if offset is None:
                break
        return sorted(docs.values(), key=lambda d: d["document_name"] or "")

    def search(
        self,
        dense_vector: Sequence[float] | None,
        sparse_vector: SparseVec | None,
        *,
        mode: SearchMode = "hybrid",
        limit: int = 30,
        prefetch_limit: int = 50,
        document_ids: Sequence[str] | None = None,
        sections: Sequence[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """hybrid = dense + sparse fused with Reciprocal Rank Fusion on the server."""
        flt = build_filter(document_ids, sections)

        if mode == "dense":
            response = self.client.query_points(
                self.collection, query=list(dense_vector), using=DENSE,
                query_filter=flt, limit=limit, with_payload=True,
            )
        elif mode == "sparse":
            response = self.client.query_points(
                self.collection, query=_sparse(sparse_vector), using=SPARSE,
                query_filter=flt, limit=limit, with_payload=True,
            )
        else:
            response = self.client.query_points(
                self.collection,
                prefetch=[  # filters must be set inside each prefetch
                    models.Prefetch(query=list(dense_vector), using=DENSE, limit=prefetch_limit, filter=flt),
                    models.Prefetch(query=_sparse(sparse_vector), using=SPARSE, limit=prefetch_limit, filter=flt),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        return [(Chunk.model_validate(p.payload), float(p.score)) for p in response.points]