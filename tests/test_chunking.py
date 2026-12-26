import uuid

import pytest

from app.ingestion import ChunkerConfig, chunk_document, estimate_tokens, split_sentences
from app.ingestion import parse_pdf
from app.ingestion.models import (
    DocumentMetadata, ExtractionStats, PageContent, ParsedDocument, TextBlock,
)
from tests.make_sample_pdf import make_sample_pdf


def make_doc(pages):
    """pages: list of pages; each page a list of (kind, text)."""
    models = []
    for n, blocks in enumerate(pages, 1):
        tb = [TextBlock(text=t, kind=k, bbox=(0, 0, 1, 1), font_size=10) for k, t in blocks]
        text = "\n\n".join(b.text for b in tb)
        models.append(PageContent(page_number=n, text=text, blocks=tb, character_count=len(text),
                                  word_count=len(text.split()), is_empty=not text, needs_ocr=False))
    stats = ExtractionStats(pages_with_text=len(pages), empty_pages=0, pages_needing_ocr=0,
                            extraction_coverage=1.0, total_characters=0, total_words=0,
                            margin_blocks_removed=0, section_count=0)
    return ParsedDocument(document_id="ab" * 32, document_name="x.pdf", metadata=DocumentMetadata(),
                          total_pages=len(pages), pages=models, sections=[], statistics=stats,
                          processing_time_seconds=0.0)


def paragraph(p, n_sentences=8):
    return " ".join(f"Sentence {s} of paragraph {p} states a useful finding." for s in range(n_sentences))


@pytest.fixture(scope="module")
def sample_chunks(tmp_path_factory):
    pdf = make_sample_pdf(tmp_path_factory.mktemp("c") / "p.pdf")
    return chunk_document(parse_pdf(pdf))


def test_real_pdf_chunks(sample_chunks):
    text = " ".join(c.text for c in sample_chunks)
    assert "Dense retrieval at scale" not in text      # references excluded
    assert "Jane Doe" not in text                        # front matter excluded
    assert all(c.page_start <= c.page_end for c in sample_chunks)
    sub = next(c for c in sample_chunks if c.section == "2.1 Dense Retrieval")
    assert sub.section_path == ["2 Methods", "2.1 Dense Retrieval"]
    assert sub.section_canonical == "methods"            # inherited from parent
    assert next(c for c in sample_chunks if c.section == "3 Results").page_start == 3
    assert len({c.chunk_id for c in sample_chunks}) == len(sample_chunks)


def test_deterministic(tmp_path):
    pdf = make_sample_pdf(tmp_path / "p.pdf")
    a, b = chunk_document(parse_pdf(pdf)), chunk_document(parse_pdf(pdf))
    assert [(c.chunk_id, c.point_id, c.content_hash) for c in a] == \
           [(c.chunk_id, c.point_id, c.content_hash) for c in b]


def test_long_section_split_with_overlap():
    doc = make_doc([[("heading", "1 Introduction")] + [("body", paragraph(p)) for p in range(10)]])
    cfg = ChunkerConfig(max_tokens=200, overlap_tokens=40, min_tokens=20)
    chunks = chunk_document(doc, cfg)
    assert len(chunks) > 3
    assert all(c.token_estimate <= cfg.max_tokens for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        last_sentence = split_sentences(a.text)[-1]
        assert last_sentence in b.text, "consecutive chunks should overlap"
    # nothing lost: every sentence of the source appears somewhere
    joined = " ".join(c.text for c in chunks)
    assert all(f"Sentence 7 of paragraph {p}" in joined for p in range(10))


def test_never_crosses_sections():
    doc = make_doc([[("heading", "1 Introduction"), ("body", paragraph(0, 3)),
                     ("heading", "2 Methods"), ("body", paragraph(1, 3))]])
    chunks = chunk_document(doc)
    assert [c.section for c in chunks] == ["1 Introduction", "2 Methods"]
    assert "paragraph 1" not in chunks[0].text


def test_paragraph_stitched_across_page_break():
    doc = make_doc([
        [("heading", "1 Introduction"), ("body", "The model is trained for many epochs until it")],
        [("body", "converges on the validation set."), ("body", "A new paragraph starts here.")],
    ])
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert "until it converges on the validation set." in chunks[0].text
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)


def test_oversized_unpunctuated_text_is_hard_split():
    doc = make_doc([[("heading", "1 Intro"), ("body", "word " * 2000)]])
    cfg = ChunkerConfig(max_tokens=100, overlap_tokens=0, min_tokens=10)
    chunks = chunk_document(doc, cfg)
    assert len(chunks) > 10 and all(c.token_estimate <= 100 for c in chunks)


def test_no_headings_still_chunks():
    doc = make_doc([[("body", paragraph(0)), ("body", paragraph(1))]])
    chunks = chunk_document(doc)
    assert chunks and chunks[0].section is None and chunks[0].section_path == []


def test_ids_and_embedding_text(sample_chunks):
    c = sample_chunks[0]
    assert str(uuid.UUID(c.point_id)) == c.point_id and c.point_id == c.point_id
    sub = next(c for c in sample_chunks if c.section == "2.1 Dense Retrieval")
    emb = sub.embedding_text()
    assert emb.startswith("Hybrid Retrieval for Scientific Papers\n2 Methods > 2.1 Dense Retrieval")
    assert sub.to_payload()["page_start"] == 2


def test_sentence_splitting_abbreviations():
    s = split_sentences("Smith et al. showed gains on Fig. 3 of the paper. The next sentence follows.")
    assert len(s) == 2 and s[0].startswith("Smith et al.")
    assert estimate_tokens("a" * 40) == 10