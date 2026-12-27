import json

import httpx
import pytest
from qdrant_client import QdrantClient

import app.llm.client as llm_client
from app.agents import AgentConfig, ResearchAgent, check_answer, extract_citations
from app.agents.pipeline import parse_plan
from app.database import QdrantStore
from app.ingestion.pipeline import IngestionPipeline
from app.llm import LLMResponse, OpenAICompatClient, client_from_env
from app.retrieval import HybridRetriever
from tests.make_sample_pdf import make_sample_pdf
from tests.test_evaluation import DIM, FakeDense, FakeSparse
from tests.test_layouts import make_arxiv_like_pdf


class FakeLLM:
    """Replies from a script; records every request."""
    model = "fake-model"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, user, *, max_tokens=600, temperature=0.0):
        self.calls.append({"system": system, "user": user})
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return LLMResponse(text=text, input_tokens=100, output_tokens=20, model=self.model)


@pytest.fixture
def retriever(tmp_path):
    store = QdrantStore(QdrantClient(":memory:"), "main", DIM)
    pipeline = IngestionPipeline(store, FakeDense(), FakeSparse())
    pipeline.ingest_pdf(make_sample_pdf(tmp_path / "paper.pdf"))
    pipeline.ingest_pdf(make_arxiv_like_pdf(tmp_path / "other.pdf"))
    return HybridRetriever(store, FakeDense(), FakeSparse(), None)


PLAN_SINGLE = json.dumps({"kind": "single", "sub_queries": [
    {"query": "reciprocal rank fusion rankings pipeline", "document": "paper.pdf"}]})
PLAN_COMPARE = json.dumps({"kind": "comparison", "sub_queries": [
    {"query": "reciprocal rank fusion rankings", "document": "paper.pdf"},
    {"query": "dense and sparse signals reranker", "document": "other.pdf"}]})
GOOD = "The pipeline fuses dense and BM25 rankings with reciprocal rank fusion [1]."


def test_single_question_is_limited_to_the_named_paper(retriever):
    llm = FakeLLM(PLAN_SINGLE, GOOD)
    result = ResearchAgent(retriever, llm).ask("How are the rankings fused?")
    assert result.plan["kind"] == "single"
    assert {p.document for p in result.passages} == {"paper.pdf"}      # the document filter was applied
    assert [p.number for p in result.passages] == list(range(1, len(result.passages) + 1))
    assert result.citations["cited_claims"] == 1 and result.citations["supported_claims"] == 1
    assert result.attempts == 1 and result.usage["calls"] == 2
    assert result.usage["input_tokens"] == 200 and set(result.timings_s) >= {"plan", "retrieve", "answer", "verify", "total"}
    assert "Question: How are the rankings fused?" in llm.calls[1]["user"]


def test_comparison_gets_passages_from_every_paper(retriever):
    llm = FakeLLM(PLAN_COMPARE, "Paper one fuses rankings [1]. Paper two combines dense and sparse signals [2].")
    result = ResearchAgent(retriever, llm).ask("Compare the two papers.")
    assert result.plan["kind"] == "comparison" and len(result.plan["sub_queries"]) == 2
    assert {p.document for p in result.passages} == {"paper.pdf", "other.pdf"}
    assert {p.document for p in result.passages[:2]} == {"paper.pdf", "other.pdf"}   # round-robin order


def test_planner_can_be_switched_off(retriever):
    llm = FakeLLM(GOOD)
    result = ResearchAgent(retriever, llm, AgentConfig(use_planner=False)).ask("How are the rankings fused?")
    assert len(llm.calls) == 1 and result.plan["kind"] == "single" and result.usage["calls"] == 1


@pytest.mark.parametrize("bad_plan", ["not json at all", "{}", '{"kind": "comparison", "sub_queries": []}',
                                      '{"kind": "comparison", "sub_queries": ["only one"]}'])
def test_a_bad_plan_degrades_gracefully(retriever, bad_plan):
    result = ResearchAgent(retriever, FakeLLM(bad_plan, GOOD)).ask("How are the rankings fused?")
    assert result.plan["kind"] == "single" and result.passages and result.attempts == 1


def test_unknown_document_names_are_ignored():
    plan = parse_plan('{"kind":"single","sub_queries":[{"query":"q","document":"made_up.pdf"}]}', "q", {"a.pdf"})
    assert plan["sub_queries"][0]["document"] is None


def test_missing_citations_trigger_exactly_one_retry(retriever):
    llm = FakeLLM(PLAN_SINGLE, "The pipeline fuses dense and BM25 rankings.", GOOD)
    result = ResearchAgent(retriever, llm).ask("How are the rankings fused?")
    assert result.attempts == 2 and result.usage["calls"] == 3
    assert "had no citations" in llm.calls[2]["user"]
    assert result.citations["cited_claims"] == 1


def test_invalid_citation_numbers_trigger_a_retry_and_the_loop_stops(retriever):
    llm = FakeLLM(PLAN_SINGLE, "Rankings are fused with reciprocal rank fusion [9].")  # repeats forever
    result = ResearchAgent(retriever, llm).ask("How are the rankings fused?")
    assert result.attempts == 2 and result.citations["invalid_citations"] == [9]      # gave up after one retry


def test_abstention_is_accepted_without_retry(retriever):
    answer = "The provided papers do not contain enough information to answer."
    result = ResearchAgent(retriever, FakeLLM(PLAN_SINGLE, answer)).ask("What is the weather?")
    assert result.citations["abstained"] is True and result.attempts == 1


# ---- citation checker -------------------------------------------------------------------


class P:
    def __init__(self, text):
        self.text = text


def test_citation_parsing_handles_groups_and_adjacent_markers():
    assert extract_citations("A [1, 3]. B [2][4].") == [1, 3, 2, 4]
    assert extract_citations("no citations here") == []


def test_citation_checker_flags_invented_numbers_and_wrong_passages():
    passages = [P("The dense retriever reaches 78.4% top-20 accuracy on Natural Questions."),
                P("Bananas are rich in potassium and grow in warm climates.")]
    ok = check_answer("The dense retriever reaches 78.4% top-20 accuracy [1].", passages)
    invented = check_answer("The dense retriever reaches 99.9% top-20 accuracy [1].", passages)
    wrong = check_answer("The dense retriever reaches 78.4% top-20 accuracy [2].", passages)
    assert ok["supported_claims"] == 1 and ok["citation_precision"] == 1.0
    assert invented["supported_claims"] == 0 and wrong["supported_claims"] == 0


def test_citation_checker_merges_a_citation_that_follows_the_period():
    report = check_answer("The retriever uses dense vectors for passages. [1]",
                          [P("The retriever uses dense vectors for passages and queries.")])
    assert report["cited_claims"] == 1 and report["supported_claims"] == 1


def test_citation_checker_reports_uncited_claims():
    report = check_answer("The retriever uses dense vectors. It was trained on Wikipedia passages.",
                          [P("The retriever uses dense vectors.")])
    assert report["claims"] == 2 and report["citation_coverage"] == 0.0 and report["citation_precision"] is None


# ---- LLM client -------------------------------------------------------------------------


def _reply(text="hello", prompt=11, completion=7):
    body = {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}
    return httpx.Response(200, json=body, request=httpx.Request("POST", "http://x"))


def test_client_caches_responses_and_strips_thinking(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(llm_client.httpx, "post", lambda *a, **k: calls.append(k) or _reply("<think>hmm</think>Paris"))
    client = OpenAICompatClient("http://x/v1", "key", "m", cache_dir=tmp_path)
    first = client.complete("sys", "capital of France?")
    second = client.complete("sys", "capital of France?")
    assert first.text == "Paris" and first.cached is False and first.input_tokens == 11 and first.output_tokens == 7
    assert second.text == "Paris" and second.cached is True and len(calls) == 1
    assert calls[0]["headers"]["Authorization"] == "Bearer key"
    client.complete("sys", "a different question")
    assert len(calls) == 2


def test_client_retries_rate_limits(tmp_path, monkeypatch):
    limited = httpx.Response(429, headers={"retry-after": "1"}, request=httpx.Request("POST", "http://x"))
    queue = [limited, limited, _reply("done")]
    sleeps = []
    monkeypatch.setattr(llm_client.httpx, "post", lambda *a, **k: queue.pop(0))
    monkeypatch.setattr(llm_client.time, "sleep", sleeps.append)
    assert OpenAICompatClient("http://x/v1", "k", "m").complete("s", "u").text == "done"
    assert sleeps == [1.0, 1.0]


def test_client_gives_up_after_the_retry_limit(monkeypatch):
    limited = httpx.Response(429, request=httpx.Request("POST", "http://x"))
    monkeypatch.setattr(llm_client.httpx, "post", lambda *a, **k: limited)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    with pytest.raises(httpx.HTTPStatusError):
        OpenAICompatClient("http://x/v1", "k", "m", max_retries=2).complete("s", "u")


def test_client_from_env_needs_a_key_and_a_known_provider(monkeypatch):
    for name in ("GROQ_API_KEY", "GOOGLE_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        client_from_env("groq")
    with pytest.raises(ValueError, match="Unknown provider"):
        client_from_env("nope")
    monkeypatch.setenv("GOOGLE_API_KEY", "abc")
    monkeypatch.setenv("LLM_MODEL", "my-model")
    client = client_from_env("gemini", cache_dir=None)
    assert client.model == "my-model" and "generativelanguage" in client.base_url


def test_render_shows_answer_sources_citation_check_and_usage(retriever):
    from app.ask import render

    result = ResearchAgent(retriever, FakeLLM(PLAN_SINGLE, GOOD)).ask("How are the rankings fused?")
    text = render(result)
    assert GOOD in text and "Sources" in text and "[1] paper.pdf, pages 2" in text
    assert "1 of 1 claims cited, 1 supported" in text and "2 LLM calls" in text and "Plan: single" in text
    abstain = ResearchAgent(retriever, FakeLLM(PLAN_SINGLE, "The provided papers do not contain enough information to answer.")
                            ).ask("What is the weather?")
    assert "No answer found" in render(abstain)