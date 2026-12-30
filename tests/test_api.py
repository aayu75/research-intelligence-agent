import json

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api import create_app
from app.database import QdrantStore
from app.ingestion.pipeline import IngestionPipeline
from app.llm import LLMResponse
from app.retrieval import HybridRetriever
from tests.make_sample_pdf import make_sample_pdf
from tests.test_evaluation import DIM, FakeDense, FakeSparse


class FakeLLM:
    model = "fake-model"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, user, *, max_tokens=600, temperature=0.0):
        self.calls.append({"system": system, "user": user})
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return LLMResponse(text=text, input_tokens=100, output_tokens=20, model=self.model)


class FakeServices:
    def __init__(self, retriever, store, pipeline):
        self.retriever, self.store, self.pipeline = retriever, store, pipeline


PLAN_SINGLE = json.dumps({"kind": "single", "sub_queries": [
    {"query": "reciprocal rank fusion rankings pipeline", "document": None}]})
GOOD = "The pipeline fuses dense and BM25 rankings with reciprocal rank fusion [1]."
REWRITTEN = "How does the paper's pipeline rank efficiently?"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.delenv("USE_PLANNER", raising=False)
    store = QdrantStore(QdrantClient(":memory:"), "main", DIM)
    pipeline = IngestionPipeline(store, FakeDense(), FakeSparse())
    pipeline.ingest_pdf(make_sample_pdf(tmp_path / "paper.pdf"))
    retriever = HybridRetriever(store, FakeDense(), FakeSparse(), None)
    return FakeServices(retriever, store, pipeline)


def test_index_health_and_documents(setup, tmp_path):
    app = create_app(services_factory=lambda: setup, llm_factory=lambda: FakeLLM(GOOD),
                     upload_dir=tmp_path / "uploads")
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200 and "Research Intelligence Agent" in page.text
        health = client.get("/api/health").json()
        assert health["status"] == "ok" and health["ready"] is True and health["chunks"] > 0
        docs = client.get("/api/documents").json()["documents"]
        assert docs[0]["document_name"] == "paper.pdf" and docs[0]["chunks"] > 0


def test_ask_returns_answer_sources_and_citation_check(setup, tmp_path):
    app = create_app(services_factory=lambda: setup, llm_factory=lambda: FakeLLM(GOOD),
                     upload_dir=tmp_path / "uploads")
    with TestClient(app) as client:
        res = client.post("/api/ask", json={"question": "How are rankings fused?", "history": []})
        assert res.status_code == 200
        data = res.json()
        assert data["answer"] == GOOD
        assert data["citations"]["cited_claims"] == 1
        assert data["passages"] and data["passages"][0]["document"] == "paper.pdf"
        assert data["usage"]["calls"] == 1 and data["standalone_question"] == "How are rankings fused?"
        assert "total" in data["timings_s"]


def test_ask_followup_uses_history(setup, tmp_path):
    llm = FakeLLM(GOOD, REWRITTEN, GOOD)
    app = create_app(services_factory=lambda: setup, llm_factory=lambda: llm,
                     upload_dir=tmp_path / "uploads")
    with TestClient(app) as client:
        first = client.post("/api/ask", json={"question": "How are rankings fused?"})
        assert first.status_code == 200
        history = [{"question": "How are rankings fused?", "answer": first.json()["answer"]}]
        second = client.post("/api/ask", json={"question": "What about its efficiency?", "history": history})
        assert second.status_code == 200
        data = second.json()
        assert data["standalone_question"] == REWRITTEN
        assert data["context"]["history_turns_used"] == 1
        assert len(llm.calls) == 3 and REWRITTEN in llm.calls[2]["user"]


def test_empty_question_is_rejected(setup, tmp_path):
    app = create_app(services_factory=lambda: setup, llm_factory=lambda: FakeLLM(GOOD),
                     upload_dir=tmp_path / "uploads")
    with TestClient(app) as client:
        assert client.post("/api/ask", json={"question": "   "}).status_code == 400
        assert client.post("/api/ask", json={"question": "x" * 5000}).status_code == 422


def test_upload_and_delete_document(setup, tmp_path):
    pdf = make_sample_pdf(tmp_path / "new_paper.pdf").read_bytes()
    app = create_app(services_factory=lambda: setup, llm_factory=lambda: FakeLLM(GOOD),
                     upload_dir=tmp_path / "uploads")
    with TestClient(app) as client:
        res = client.post("/api/upload", files={"file": ("new_paper.pdf", pdf, "application/pdf")})
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "indexed" and body["chunks"] > 0 and body["document_id"]
        assert len(client.get("/api/documents").json()["documents"]) == 2
        deleted = client.delete(f"/api/documents/{body['document_id']}")
        assert deleted.status_code == 200 and deleted.json()["deleted"] == body["document_id"]
        assert len(client.get("/api/documents").json()["documents"]) == 1


def test_upload_validation(setup, tmp_path):
    app = create_app(services_factory=lambda: setup, llm_factory=lambda: FakeLLM(GOOD),
                     upload_dir=tmp_path / "uploads")
    with TestClient(app) as client:
        not_pdf = client.post("/api/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert not_pdf.status_code == 400
        fake_pdf = client.post("/api/upload", files={"file": ("bad.pdf", b"not a pdf", "application/pdf")})
        assert fake_pdf.status_code == 400
        empty = client.post("/api/upload", files={"file": ("empty.pdf", b"", "application/pdf")})
        assert empty.status_code == 400


def test_uploads_can_be_disabled(setup, tmp_path):
    app = create_app(services_factory=lambda: setup, llm_factory=lambda: FakeLLM(GOOD),
                     upload_dir=tmp_path / "uploads", allow_uploads=False)
    with TestClient(app) as client:
        assert client.get("/api/health").json()["uploads"] is False
        res = client.post("/api/upload", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")})
        assert res.status_code == 403


def test_missing_llm_key_degrades_gracefully(setup, tmp_path):
    def no_key():
        raise RuntimeError("Set the GROQ_API_KEY environment variable first.")

    app = create_app(services_factory=lambda: setup, llm_factory=no_key,
                     upload_dir=tmp_path / "uploads")
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "degraded" and "GROQ_API_KEY" in health["error"]
        assert client.get("/api/documents").status_code == 200
        res = client.post("/api/ask", json={"question": "Hi?"})
        assert res.status_code == 503 and "GROQ_API_KEY" in res.json()["detail"]
