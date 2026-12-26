import pytest
from qdrant_client import QdrantClient

from app.database import QdrantStore
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval import HybridRetriever
from evaluation.run import CONFIG_BY_NAME, evaluate, load_corpus
from tests.make_sample_pdf import make_sample_pdf
from tests.test_evaluation import DIM, FakeDense, FakeSparse, ShortestFirst
from tests.test_layouts import make_arxiv_like_pdf

QUERY = "reciprocal rank fusion with a cross-encoder reranker over dense and sparse retrieval"


@pytest.fixture
def two_papers(tmp_path):
    client = QdrantClient(":memory:")
    store = QdrantStore(client, "main", DIM)
    pipeline = IngestionPipeline(store, FakeDense(), FakeSparse())
    pipeline.ingest_pdf(make_sample_pdf(tmp_path / "paper.pdf"))
    pipeline.ingest_pdf(make_arxiv_like_pdf(tmp_path / "other.pdf"))
    return client, store


def test_balanced_search_gives_every_paper_a_place(two_papers):
    _, store = two_papers
    retriever = HybridRetriever(store, FakeDense(), FakeSparse(), None)
    # a query that matches only one paper's wording; a single passage per paper must still be pooled
    one_paper_query = "reciprocal rank fusion BM25 rankings pipeline indexes every page cross-encoder"
    balanced = retriever.search_balanced(one_paper_query, per_doc=1, top_k=2, rerank=False)
    assert {r.chunk.document_name for r in balanced.results} == {"paper.pdf", "other.pdf"}
    assert len({r.chunk.chunk_id for r in balanced.results}) == len(balanced.results)  # no duplicates


def test_balanced_search_pool_size_and_rerank(two_papers):
    _, store = two_papers
    retriever = HybridRetriever(store, FakeDense(), FakeSparse(), ShortestFirst())
    result = retriever.search_balanced(QUERY, per_doc=3, top_k=10, rerank=True)
    assert len(result.results) == 6 and result.reranked          # 2 papers x 3 passages
    scores = [r.rerank_score for r in result.results]
    assert scores == sorted(scores, reverse=True)
    assert set(result.timings_ms) == {"embed", "search", "rerank", "total"}


def test_balanced_search_respects_filters(two_papers):
    client, store = two_papers
    retriever = HybridRetriever(store, FakeDense(), FakeSparse(), None)
    only_other = next(d["document_id"] for d in store.list_documents() if d["document_name"] == "other.pdf")
    result = retriever.search_balanced(QUERY, per_doc=3, top_k=10, rerank=False, document_ids=[only_other])
    assert {r.chunk.document_name for r in result.results} == {"other.pdf"}


def test_document_list_refreshes_when_the_index_changes(two_papers, tmp_path):
    _, store = two_papers
    retriever = HybridRetriever(store, FakeDense(), FakeSparse(), None)
    assert len(retriever._document_ids()) == 2
    store.delete_document(retriever._document_ids()[0])
    assert len(retriever._document_ids()) == 1


def test_balanced_configs_run_through_the_evaluator(two_papers):
    client, store = two_papers
    retriever = HybridRetriever(store, FakeDense(), FakeSparse(), ShortestFirst())
    corpus = load_corpus(client, "main")
    questions = [{"id": "t-01", "type": "comparison", "split": "dev", "question": QUERY, "evidence": [
        {"document": "paper.pdf", "pages": [2, 2], "must_contain": ["reciprocal"]},
        {"document": "other.pdf", "pages": [1, 1], "must_contain": ["dense and sparse"]}]}]
    result = evaluate(retriever, questions, corpus, CONFIG_BY_NAME["balanced_rerank_p2"])
    assert result["metrics"]["coverage@5"]["mean"] == 1.0      # both papers are represented
    plain = evaluate(HybridRetriever(store, FakeDense(), FakeSparse(), None), questions, corpus,
                     CONFIG_BY_NAME["section_hybrid"])
    assert plain["metrics"]["coverage@5"]["mean"] <= result["metrics"]["coverage@5"]["mean"]