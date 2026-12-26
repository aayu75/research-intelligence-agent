from qdrant_client import QdrantClient

from app.core.types import SparseVec
from app.database import QdrantStore
from app.ingestion.chunk_models import Chunk


def make_chunk(i, section, canonical, text):
    return Chunk(
        chunk_id=f"doc1-{i:04d}", chunk_index=i, document_id="doc1", document_name="demo.pdf",
        document_title="Demo Paper", text=text, page_start=i + 1, page_end=i + 1,
        section=section, section_path=[section], section_canonical=canonical,
        token_estimate=10, char_count=len(text), content_hash="x",
    )


store = QdrantStore(QdrantClient(":memory:"), "demo", dense_dim=4)
store.ensure_collection()
store.ensure_collection()  # second call must be harmless

chunks = [
    make_chunk(0, "2 Methods", "methods", "We fuse rankings."),
    make_chunk(1, "3 Results", "results", "Recall improves."),
]
dense = [[1, 0, 0, 0], [0, 1, 0, 0]]
sparse = [SparseVec([1, 2], [1.0, 1.0]), SparseVec([3], [1.0])]
store.upsert_chunks(chunks, dense, sparse)

assert store.count() == 2 and store.document_exists("doc1")

top = store.search([1, 0, 0, 0], None, mode="dense", limit=2)[0][0]
assert top.section == "2 Methods", top
top = store.search(None, SparseVec([3], [1.0]), mode="sparse", limit=2)[0][0]
assert top.section == "3 Results", top

hybrid = store.search([0, 1, 0, 0], SparseVec([3], [1.0]), mode="hybrid", limit=2)
assert hybrid[0][0].section == "3 Results", hybrid

only = store.search([1, 0, 0, 0], SparseVec([1], [1.0]), sections=["results"], limit=5)
assert [c.section_canonical for c, _ in only] == ["results"], only

store.delete_document("doc1")
assert store.count() == 0
print("store ok")