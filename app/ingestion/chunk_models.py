"""Chunk model: the unit that gets embedded, indexed and cited."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, Field

CHUNKER_VERSION = "0.1.0"


class Chunk(BaseModel):
    chunk_id: str = Field(description="Deterministic: '<doc hash[:12]>-<index>'")
    chunk_index: int
    document_id: str
    document_name: str
    document_title: str | None = None
    text: str = Field(description="Clean passage text, used for display and citation checks")
    page_start: int
    page_end: int
    section: str | None = Field(default=None, description="Nearest heading, e.g. '2.1 Dense Retrieval'")
    section_path: list[str] = Field(default_factory=list, description="Headings from top level down")
    section_canonical: str | None = Field(
        default=None, description="Standard section name, inherited from the nearest recognised parent"
    )
    token_estimate: int
    char_count: int
    content_hash: str
    chunker_version: str = CHUNKER_VERSION

    @property
    def point_id(self) -> str:
        """Qdrant needs a UUID or int id; this one is stable for a given chunk_id."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, self.chunk_id))

    def embedding_text(self) -> str:
        """Text to embed: the passage with its document and section context prepended."""
        header = [self.document_title, " > ".join(self.section_path) or None]
        header = [h for h in header if h]
        return ("\n".join(header) + "\n\n" + self.text) if header else self.text

    def to_payload(self) -> dict:
        """Metadata stored next to the vector in Qdrant (and used for filters/citations)."""
        return self.model_dump() | {"point_id": self.point_id}