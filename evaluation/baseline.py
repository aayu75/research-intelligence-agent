"""Naive fixed-size chunking: the baseline that section-aware chunking is measured against.

It ignores sections, paragraphs and sentences: the text of every page (after the same
parsing and header/footer cleaning) is joined and cut into fixed windows. It keeps the
front matter and references, as a naive pipeline would.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

from app.database.qdrant_store import QdrantStore
from app.ingestion.chunk_models import Chunk
from app.ingestion.chunker import estimate_tokens
from app.ingestion.models import ParsedDocument
from app.ingestion.parser import parse_pdf

BASELINE_VERSION = "fixed-1600-200"


def fixed_size_chunks(doc: ParsedDocument, size: int = 1600, overlap: int = 200) -> list[Chunk]:
    """Windows of `size` characters (about 400 tokens) advancing by size - overlap."""
    text = ""
    spans: list[tuple[int, int, int]] = []  # (start, end, page_number)
    for page in doc.pages:
        start = len(text)
        text += page.text + "\n\n"
        spans.append((start, len(text), page.page_number))

    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        piece = text[start:end].strip()
        if piece:
            pages = [number for s, e, number in spans if s < end and e > start]
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.document_id[:12]}-fx{index:04d}",
                    chunk_index=index,
                    document_id=doc.document_id,
                    document_name=doc.document_name,
                    document_title=doc.detected_title or doc.metadata.title,
                    text=piece,
                    page_start=min(pages),
                    page_end=max(pages),
                    token_estimate=estimate_tokens(piece),
                    char_count=len(piece),
                    content_hash=hashlib.sha256(piece.encode()).hexdigest()[:16],
                    chunker_version=BASELINE_VERSION,
                )
            )
        if end >= len(text):
            break
        start += size - overlap
    return chunks


def index_fixed_chunks(store: QdrantStore, dense, sparse, pdf_paths: Sequence[Path]) -> dict[str, int]:
    """(Re)build the baseline collection from the PDFs. Returns {document name: chunk count}."""
    store.ensure_collection()
    counts: dict[str, int] = {}
    for path in pdf_paths:
        doc = parse_pdf(path)
        chunks = fixed_size_chunks(doc)
        if store.document_exists(doc.document_id):
            store.delete_document(doc.document_id)
        texts = [chunk.embedding_text() for chunk in chunks]
        store.upsert_chunks(chunks, dense.embed_passages(texts), sparse.embed_passages(texts))
        counts[doc.document_name] = len(chunks)
    return counts