import math
import re
import zlib

import pytest
from qdrant_client import QdrantClient

from app.core.types import SparseVec
from app.database import QdrantStore
from app.ingestion.chunk_models import Chunk
from app.ingestion.models import (
    DocumentMetadata, ExtractionStats, PageContent, ParsedDocument,
)
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval import HybridRetriever
from evaluation.baseline import fixed_size_chunks, index_fixed_chunks
from evaluation.metrics import (
    bootstrap_ci, evidence_ranks, matches, paired_difference, percentile, question_metrics, summarize,
)
from evaluation.run import CONFIG_BY_NAME, CONFIGS, evaluate, load_corpus, load_questions
from tests.make_sample_pdf import make_sample_pdf

DIM = 64


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class FakeDense:
    dimension = DIM

    def _vec(self, text):
        v = [0.0] * DIM
        for t in _tokens(text):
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
        for t in _tokens(text):
            i = zlib.crc32(t.encode()) % 100_000
            counts[i] = counts.get(i, 0) + 1
        idx = sorted(counts)
        return SparseVec(idx, [float(counts[i]) for i in idx])

    def embed_passages(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class ShortestFirst:
    def score(self, query, passages):
        return [-float(len(p)) for p in passages]


def make_chunk(doc, start, end, text, idx=0):
    return Chunk(chunk_id=f"x-{idx:04d}", chunk_index=idx, document_id="d" * 64, document_name=doc,
                 text=text, page_start=start, page_end=end, token_estimate=10,
                 char_count=len(text), content_hash="h")


ITEM = {"document": "a.pdf", "pages": [3, 5], "must_contain": ["Hybrid Search", "recall"]}


def test_relevance_rule():
    assert matches(ITEM, make_chunk("a.pdf", 4, 4, "we study  hybrid\nsearch and RECALL here"))
    assert matches(ITEM, make_chunk("a.pdf", 5, 7, "Hybrid Search improves recall"))     # pages overlap
    assert not matches(ITEM, make_chunk("b.pdf", 4, 4, "Hybrid Search recall"))          # wrong document
    assert not matches(ITEM, make_chunk("a.pdf", 6, 7, "Hybrid Search recall"))          # pages do not overlap
    assert not matches(ITEM, make_chunk("a.pdf", 4, 4, "Hybrid Search only"))            # a term is missing


def test_single_evidence_metrics():
    ranked = [make_chunk("a.pdf", 1, 1, "noise", 0), make_chunk("a.pdf", 4, 4, "hybrid search recall", 1),
              make_chunk("a.pdf", 2, 2, "noise", 2)]
    m = question_metrics([ITEM], ranked, corpus_relevant=1)
    assert m["recall@1"] == 0 and m["recall@3"] == 1 and m["recall@5"] == 1
    assert m["mrr@10"] == pytest.approx(0.5)
    assert m["ndcg@10"] == pytest.approx((1 / math.log2(3)) / 1.0)


def test_perfect_and_empty_rankings():
    good = [make_chunk("a.pdf", 4, 4, "hybrid search recall")]
    assert question_metrics([ITEM], good, 1)["ndcg@10"] == pytest.approx(1.0)
    bad = question_metrics([ITEM], [make_chunk("a.pdf", 1, 1, "noise")], 1)
    assert bad["recall@10"] == 0 and bad["mrr@10"] == 0 and bad["ndcg@10"] == 0


def test_multi_evidence_needs_every_item():
    second = {"document": "b.pdf", "pages": [1, 9], "must_contain": ["late interaction"]}
    ranked = [make_chunk("a.pdf", 4, 4, "hybrid search recall", 0)]
    assert evidence_ranks([ITEM, second], ranked) == [1, None]
    m = question_metrics([ITEM, second], ranked, corpus_relevant=2)
    assert m["recall@5"] == 0.5 and m["coverage@5"] == 0.0 and m["mrr@10"] == 1.0
    ranked.append(make_chunk("b.pdf", 2, 2, "Late Interaction is cheap", 1))
    assert question_metrics([ITEM, second], ranked, 2)["coverage@5"] == 1.0


def test_bootstrap_is_deterministic_and_sensible():
    values = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    assert bootstrap_ci(values) == bootstrap_ci(values)
    low, high = bootstrap_ci(values)
    assert low <= sum(values) / len(values) <= high
    assert bootstrap_ci([0.5] * 20) == (0.5, 0.5)
    assert summarize(values)["n"] == 10


def test_paired_difference_flags_consistent_gains_only():
    a = [1.0] * 20
    b = [0.0, 1.0] * 10
    assert paired_difference(a, b)["significant"] is True
    noisy = paired_difference([1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 1, 0])
    assert noisy["significant"] is False


def test_percentile():
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile([5, 1, 3, 2, 4], 95) == 5
    assert percentile([], 50) == 0.0


def _long_document(chars=5000):
    text = " ".join(f"word{i}" for i in range(chars // 6))
    pages = [PageContent(page_number=1, text=text[: len(text) // 2], blocks=[], character_count=1, word_count=1,
                         is_empty=False, needs_ocr=False),
             PageContent(page_number=2, text=text[len(text) // 2:], blocks=[], character_count=1, word_count=1,
                         is_empty=False, needs_ocr=False)]
    stats = ExtractionStats(pages_with_text=2, empty_pages=0, pages_needing_ocr=0, extraction_coverage=1.0,
                            total_characters=0, total_words=0, margin_blocks_removed=0, section_count=0)
    return ParsedDocument(document_id="e" * 64, document_name="long.pdf", metadata=DocumentMetadata(),
                          total_pages=2, pages=pages, sections=[], statistics=stats, processing_time_seconds=0.0)


def test_fixed_size_chunks_cover_the_text_with_overlap_and_pages():
    doc = _long_document()
    chunks = fixed_size_chunks(doc, size=1000, overlap=200)
    assert len(chunks) >= 4 and all(len(c.text) <= 1000 for c in chunks)
    assert chunks[0].page_start == 1 and chunks[-1].page_end == 2
    assert any(c.page_start == 1 and c.page_end == 2 for c in chunks)     # a window spanning the page break
    assert all(c.section is None and c.section_canonical is None for c in chunks)
    assert chunks[1].text[:40] in chunks[0].text                           # overlap
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_golden_set_file_is_well_formed():
    questions = load_questions("all")
    assert len(questions) == 56
    assert len({q["id"] for q in questions}) == 56
    assert {q["split"] for q in questions} == {"dev", "test"}
    for q in questions:
        assert q["question"].strip() and q["reference_answer"].strip() and q["evidence"]
        for item in q["evidence"]:
            assert item["document"].endswith(".pdf") and item["pages"][0] <= item["pages"][1]
            assert item["must_contain"] and all(item["must_contain"])
    assert len(load_questions("dev")) + len(load_questions("test")) == 56


def test_config_names_are_unique():
    assert len({c.name for c in CONFIGS}) == len(CONFIGS)


@pytest.fixture
def indexed(tmp_path):
    client = QdrantClient(":memory:")
    pdf = make_sample_pdf(tmp_path / "paper.pdf")
    main = QdrantStore(client, "main", DIM)
    IngestionPipeline(main, FakeDense(), FakeSparse()).ingest_pdf(pdf)
    baseline = QdrantStore(client, "baseline_fixed", DIM)
    index_fixed_chunks(baseline, FakeDense(), FakeSparse(), [pdf])
    return client, main, baseline


QUESTIONS = [
    {"id": "t-01", "type": "methodology", "split": "dev", "question": "How are the rankings fused before reranking?",
     "evidence": [{"document": "paper.pdf", "pages": [2, 2], "must_contain": ["reciprocal", "cross-encoder"]}]},
    {"id": "t-02", "type": "limitations", "split": "dev", "question": "Which papers were evaluated and which domains?",
     "evidence": [{"document": "paper.pdf", "pages": [4, 4], "must_contain": ["English papers"]}]},
]


def test_end_to_end_on_the_sample_paper(indexed):
    client, main, _ = indexed
    retriever = HybridRetriever(main, FakeDense(), FakeSparse(), ShortestFirst())
    corpus = load_corpus(client, "main")
    result = evaluate(retriever, QUESTIONS, corpus, CONFIG_BY_NAME["section_hybrid"])
    assert result["n_scored"] == 2 and result["unreachable"]["items"] == 0
    assert result["metrics"]["recall@5"]["mean"] == 1.0
    assert result["metrics"]["mrr@10"]["mean"] > 0.3
    assert set(result["latency_ms"]) == {"embed", "search", "rerank", "total"}
    assert set(result["by_type"]) == {"methodology", "limitations"}
    top = result["per_question"][0]["retrieved"][0]
    assert {"chunk_id", "section", "pages", "relevant"} <= set(top)


def test_reranked_config_records_rerank_scores_and_needs_a_reranker(indexed):
    client, main, _ = indexed
    corpus = load_corpus(client, "main")
    with_rr = HybridRetriever(main, FakeDense(), FakeSparse(), ShortestFirst())
    result = evaluate(with_rr, QUESTIONS, corpus, CONFIG_BY_NAME["hybrid_rerank_c10"])
    assert all(r["rerank_score"] is not None for q in result["per_question"] for r in q["retrieved"])
    without = HybridRetriever(main, FakeDense(), FakeSparse(), None)
    with pytest.raises(ValueError, match="needs a reranker"):
        evaluate(without, QUESTIONS, corpus, CONFIG_BY_NAME["hybrid_rerank_c10"])


def test_baseline_collection_is_evaluated_like_any_other(indexed):
    client, _, baseline = indexed
    corpus = load_corpus(client, "baseline_fixed")
    assert corpus and all(c.section is None for c in corpus)
    retriever = HybridRetriever(baseline, FakeDense(), FakeSparse(), None)
    result = evaluate(retriever, QUESTIONS, corpus, CONFIG_BY_NAME["fixed_hybrid"])
    assert result["n_scored"] >= 1 and result["corpus_chunks"] == len(corpus)


def test_unreachable_evidence_is_reported_not_scored_as_a_miss(indexed):
    client, main, _ = indexed
    corpus = load_corpus(client, "main")
    impossible = {"id": "t-99", "type": "factual", "split": "dev", "question": "anything",
                  "evidence": [{"document": "paper.pdf", "pages": [1, 4], "must_contain": ["Jane Doe", "References"]}]}
    retriever = HybridRetriever(main, FakeDense(), FakeSparse(), None)
    result = evaluate(retriever, QUESTIONS + [impossible], corpus, CONFIG_BY_NAME["section_hybrid"])
    assert result["unreachable"] == {"items": 1, "questions_excluded": 1}
    assert result["n_questions"] == 3 and result["n_scored"] == 2


def test_report_and_compare_commands(indexed, tmp_path, monkeypatch, capsys):
    import argparse
    import json

    import evaluation.run as run

    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path)
    client, main, _ = indexed
    corpus = load_corpus(client, "main")
    for name, rerank in [("section_hybrid", None), ("hybrid_rerank_c10", ShortestFirst())]:
        retriever = HybridRetriever(main, FakeDense(), FakeSparse(), rerank)
        result = evaluate(retriever, QUESTIONS, corpus, CONFIG_BY_NAME[name])
        result["split"] = "dev"
        (tmp_path / f"{name}__dev.json").write_text(json.dumps(result), encoding="utf-8")

    run.cmd_report(argparse.Namespace(split="dev"))
    out = capsys.readouterr().out
    assert "section_hybrid" in out and "hybrid_rerank_c10" in out and "Recall@5" in out
    assert (tmp_path / "summary_dev.md").exists()

    run.cmd_compare(argparse.Namespace(a="hybrid_rerank_c10", b="section_hybrid", split="dev", metric=None))
    out = capsys.readouterr().out
    assert "recall@5" in out and "95% CI" in out