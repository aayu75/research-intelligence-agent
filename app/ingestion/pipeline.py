"""End-to-end ingestion: PDF -> parse -> chunk -> embed -> index in Qdrant."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.database.qdrant_store import QdrantStore
from app.retrieval.embeddings import DenseEmbedder, SparseEmbedder

from .chunker import ChunkerConfig, chunk_document
from .parser import PDFIngestionError, calculate_file_hash, parse_pdf

logger = logging.getLogger(__name__)

Status = Literal["indexed", "reindexed", "skipped", "empty", "failed"]


class IngestResult(BaseModel):
    document_name: str
    document_id: str | None = None
    status: Status
    pages: int = 0
    chunks: int = 0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    timings_s: dict[str, float] = Field(default_factory=dict)


class IngestionPipeline:
    def __init__(
        self,
        store: QdrantStore,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        chunker_config: ChunkerConfig | None = None,
    ):
        self.store = store
        self.dense = dense
        self.sparse = sparse
        self.chunker_config = chunker_config
        self.store.ensure_collection()

    def ingest_pdf(self, path: str | Path, *, force: bool = False) -> IngestResult:
        """Index one PDF. Re-ingesting the same file is a no-op unless force=True.

        Identity is the SHA-256 of the file, so a renamed copy is still recognised.
        Raises FileNotFoundError / PDFIngestionError for unreadable files.
        """
        path = Path(path)
        start = time.perf_counter()
        document_id = calculate_file_hash(path)
        already_indexed = self.store.document_exists(document_id)

        if already_indexed and not force:
            return IngestResult(
                document_name=path.name, document_id=document_id, status="skipped",
                chunks=self.store.count(document_id),
            )

        t0 = time.perf_counter()
        parsed = parse_pdf(path)
        chunks = chunk_document(parsed, self.chunker_config)
        t1 = time.perf_counter()

        if not chunks:
            return IngestResult(
                document_name=path.name, document_id=document_id, status="empty",
                pages=parsed.total_pages,
                warnings=parsed.warnings + ["No indexable text was found."],
            )

        texts = [c.embedding_text() for c in chunks]
        dense_vectors = self.dense.embed_passages(texts)
        sparse_vectors = self.sparse.embed_passages(texts)
        t2 = time.perf_counter()

        if already_indexed:  # force: replace rather than duplicate
            self.store.delete_document(document_id)
        self.store.upsert_chunks(chunks, dense_vectors, sparse_vectors)
        t3 = time.perf_counter()

        logger.info("Indexed %s: %d pages, %d chunks in %.1fs", path.name,
                    parsed.total_pages, len(chunks), t3 - start)
        return IngestResult(
            document_name=path.name, document_id=document_id,
            status="reindexed" if already_indexed else "indexed",
            pages=parsed.total_pages, chunks=len(chunks), warnings=parsed.warnings,
            timings_s={"parse_chunk": round(t1 - t0, 3), "embed": round(t2 - t1, 3),
                       "index": round(t3 - t2, 3), "total": round(t3 - start, 3)},
        )

    def ingest_directory(self, directory: str | Path, *, force: bool = False) -> list[IngestResult]:
        """Index every PDF in a folder; one bad file does not stop the rest."""
        results = []
        for pdf in sorted(Path(directory).glob("*.pdf")):
            try:
                results.append(self.ingest_pdf(pdf, force=force))
            except (PDFIngestionError, FileNotFoundError, OSError) as exc:
                logger.warning("Failed to ingest %s: %s", pdf.name, exc)
                results.append(IngestResult(document_name=pdf.name, status="failed", error=str(exc)))
        return results