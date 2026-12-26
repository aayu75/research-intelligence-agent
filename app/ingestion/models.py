"""Typed output models for PDF ingestion.

These models are the contract between ingestion and every later stage
(chunking, indexing, agents, API), so they carry everything needed for
page-accurate citations.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

PARSER_VERSION = "0.1.0"

BlockKind = Literal["body", "heading", "title"]


class TextBlock(BaseModel):
    """A paragraph-level block of text with its layout information."""

    text: str
    kind: BlockKind = "body"
    bbox: tuple[float, float, float, float]
    font_size: float
    is_bold: bool = False


class PageContent(BaseModel):
    page_number: int = Field(ge=1, description="1-based page number, as printed in citations")
    text: str
    blocks: list[TextBlock]
    character_count: int
    word_count: int
    image_count: int = 0
    is_empty: bool = Field(description="No extractable text at all")
    needs_ocr: bool = Field(description="Almost no text but contains images (likely a scan)")


class Section(BaseModel):
    title: str
    canonical: str | None = Field(
        default=None,
        description="Normalised name such as 'methods', 'results', 'limitations' when recognised",
    )
    level: int = Field(default=1, ge=1)
    page_start: int
    page_end: int


class DocumentMetadata(BaseModel):
    title: str | None = None
    author: str | None = None
    subject: str | None = None
    keywords: str | None = None
    creation_date: datetime | None = None


class ExtractionStats(BaseModel):
    pages_with_text: int
    empty_pages: int
    pages_needing_ocr: int
    extraction_coverage: float
    total_characters: int
    total_words: int
    margin_blocks_removed: int
    section_count: int


class ParsedDocument(BaseModel):
    document_id: str = Field(description="SHA-256 of the file contents")
    document_name: str
    parser_version: str = PARSER_VERSION
    metadata: DocumentMetadata
    detected_title: str | None = None
    total_pages: int
    pages: list[PageContent]
    sections: list[Section]
    statistics: ExtractionStats
    warnings: list[str] = Field(default_factory=list)
    processing_time_seconds: float