"""Context management: history windowing, follow-up rewriting, passage/token budgets, listing cap."""

import json

import pytest
from qdrant_client import QdrantClient

from app.agents import AgentConfig, ResearchAgent
from app.agents.context import (
    cap_library_listing,
    detect_mentioned_documents,
    estimate_tokens,
    fit_passages,
    format_history,
    normalize_history,
    trim_history,
)
from app.agents.pipeline import clean_rewrite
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
        return LLMResponse(text=text, input_tokens=50, output_tokens=10, model=self.model)


@pytest.fixture
def retriever(tmp_path):
    store = QdrantStore(QdrantClient(":memory:"), "main", DIM)
    pipeline = IngestionPipeline(store, FakeDense(), FakeSparse())
    pipeline.ingest_pdf(make_sample_pdf(tmp_path / "paper.pdf"))
    return HybridRetriever(store, FakeDense(), FakeSparse(), None)


PLAN = json.dumps({"kind": "single", "sub_queries": [
    {"query": "dense and sparse rankings fusion", "document": "paper.pdf"}]})
GOOD = "The pipeline fuses dense and BM25 rankings with reciprocal rank fusion [1]."
REWRITTEN = "How does the paper fuse dense and BM25 rankings?"


# ---- context helpers -------------------------------------------------------


def test_normalize_history_accepts_dicts_and_pairs_and_drops_empty():
    turns = normalize_history([
        {"question": "q1", "answer": "a1"},
        ("q2", "a2"),
        {"question": "  ", "answer": "ignored"},
        "garbage",
    ])
    assert turns == [{"question": "q1", "answer": "a1"},
                     {"question": "q2", "answer": "a2"}]
    assert format_history(turns) == "User: q1\nAssistant: a1\nUser: q2\nAssistant: a2"


def test_trim_history_keeps_only_the_newest_turns():
    history = [{"question": f"q{i}", "answer": f"a{i}"} for i in range(6)]
    kept, info = trim_history(history, max_turns=2, max_tokens=1000)
    assert [t["question"] for t in kept] == ["q4", "q5"]
    assert info["history_turns_used"] == 2 and info["history_turns_dropped"] == 4


def test_trim_history_drops_oldest_turns_over_the_token_budget():
    history = [{"question": f"q{i}", "answer": "word " * 100} for i in range(4)]
    kept, info = trim_history(history, max_turns=4, max_tokens=120)
    assert [t["question"] for t in kept] == ["q3"]  # only the newest fits
    assert info["history_turns_used"] == 1 and info["history_turns_dropped"] == 3


def test_trim_history_truncates_an_oversized_newest_turn():
    history = [{"question": "what did it say?", "answer": "long " * 200}]
    kept, info = trim_history(history, max_turns=4, max_tokens=60)
    assert len(kept) == 1 and kept[0]["question"] == "what did it say?"
    assert kept[0]["answer"].endswith("…")
    assert info["history_tokens"] <= 60


def test_fit_passages_drops_from_the_tail_and_renumbers():
    passages = [{"number": 1, "document": "a.pdf", "pages": [1, 1], "section": "methods",
                 "text": "word " * 80},
                {"number": 2, "document": "b.pdf", "pages": [2, 2], "section": "results",
                 "text": "word " * 80},
                {"number": 3, "document": "c.pdf", "pages": [3, 3], "section": "results",
                 "text": "word " * 80}]
    one = estimate_tokens(passages[0]["text"]) + 20
    kept, info = fit_passages(passages, token_budget=one * 2)
    assert [p["document"] for p in kept] == ["a.pdf", "b.pdf"]
    assert [p["number"] for p in kept] == [1, 2]
    assert info["passages_kept"] == 2 and info["passages_dropped"] == 1


def test_fit_passages_truncates_the_first_passage_when_it_alone_is_too_big():
    passages = [{"number": 1, "document": "a.pdf", "pages": [1, 1], "section": "methods",
                 "text": "word " * 400}]
    kept, info = fit_passages(passages, token_budget=80)
    assert len(kept) == 1 and info["passages_truncated"] == 1
    assert info["passage_tokens"] <= 80 and kept[0]["text"].endswith("…")


def test_cap_library_listing_limits_documents_and_notes_the_rest():
    library = [{"document_name": f"p{i}.pdf", "document_title": f"Title {i}"} for i in range(5)]
    text, names = cap_library_listing(library, max_docs=2)
    assert names == {"p0.pdf", "p1.pdf"} and "p0.pdf" in text and "p4.pdf" not in text
    assert "... and 3 more documents" in text


def test_clean_rewrite_strips_labels_and_quotes_and_falls_back():
    assert clean_rewrite('Standalone question: "How does DPR train?"', "orig") == "How does DPR train?"
    assert clean_rewrite("   \n\n", "orig") == "orig"


def test_detect_mentioned_documents_uses_aliases_and_names_without_confusing_self_rag():
    library = [
        {"document_name": "dpr_karpukhin_2020.pdf", "document_title": "Dense Passage Retrieval"},
        {"document_name": "colbert_khattab_2020.pdf", "document_title": "ColBERT"},
        {"document_name": "rag_lewis_2020.pdf", "document_title": "Retrieval-Augmented Generation"},
        {"document_name": "self_rag_asai_2023.pdf", "document_title": "Self-RAG"},
        {"document_name": "custom_paper.pdf", "document_title": "My Custom Study"},
    ]
    assert detect_mentioned_documents("How do DPR and ColBERT stay efficient?", library) == [
        "dpr_karpukhin_2020.pdf", "colbert_khattab_2020.pdf"]
    assert detect_mentioned_documents("How is Self-RAG trained?", library) == ["self_rag_asai_2023.pdf"]
    assert detect_mentioned_documents("What does My Custom Study conclude?", library) == ["custom_paper.pdf"]
    assert detect_mentioned_documents("What does the paper say?", library) == []


# ---- multi-paper auto comparison routing -----------------------------------

def test_auto_compare_routes_named_two_paper_question_to_both_documents(tmp_path):
    from tests.test_layouts import make_arxiv_like_pdf

    store = QdrantStore(QdrantClient(":memory:"), "main", DIM)
    pipeline = IngestionPipeline(store, FakeDense(), FakeSparse())
    pipeline.ingest_pdf(make_sample_pdf(tmp_path / "dpr_karpukhin_2020.pdf"))
    pipeline.ingest_pdf(make_arxiv_like_pdf(tmp_path / "colbert_khattab_2020.pdf"))
    retriever = HybridRetriever(store, FakeDense(), FakeSparse(), None)

    llm = FakeLLM(GOOD)
    agent = ResearchAgent(retriever, llm, AgentConfig(use_planner=False, auto_compare=True))
    result = agent.ask("How do DPR and ColBERT stay efficient?")
    assert result.plan["kind"] == "comparison"
    assert {s["document"] for s in result.plan["sub_queries"]} == {
        "dpr_karpukhin_2020.pdf", "colbert_khattab_2020.pdf"}
    assert {p.document for p in result.passages} == {
        "dpr_karpukhin_2020.pdf", "colbert_khattab_2020.pdf"}
    assert len({p.document for p in result.passages[:2]}) == 2  # round-robin: one per paper first


def test_auto_compare_leaves_single_paper_questions_alone(retriever):
    agent = ResearchAgent(retriever, FakeLLM(GOOD),
                          AgentConfig(use_planner=False, auto_compare=True))
    result = agent.ask("What does the paper say about rankings?")
    assert result.plan["kind"] == "single" and result.plan["sub_queries"][0]["document"] is None


# ---- multi-turn agent ------------------------------------------------------


def test_follow_up_uses_history_and_rewritten_query(retriever):
    llm = FakeLLM(REWRITTEN, PLAN, GOOD)
    agent = ResearchAgent(retriever, llm)
    history = [{"question": "How are rankings fused?", "answer": "With reciprocal rank fusion [1]."}]
    result = agent.ask("What about its efficiency?", history=history)

    assert result.standalone_question == REWRITTEN
    assert result.question == "What about its efficiency?"
    assert result.context["history_turns_used"] == 1
    rewrite_call, plan_call, answer_call = llm.calls
    assert "How are rankings fused?" in rewrite_call["user"]
    assert "What about its efficiency?" in rewrite_call["user"]
    assert "How does the paper fuse dense and BM25 rankings?" in plan_call["user"]
    assert f"Question: {REWRITTEN}" in answer_call["user"]
    assert result.usage["calls"] == 3 and result.attempts == 1


def test_first_turn_makes_no_rewrite_call(retriever):
    llm = FakeLLM(PLAN, GOOD)
    result = ResearchAgent(retriever, llm).ask("How are rankings fused?")
    assert result.standalone_question == "How are rankings fused?"
    assert len(llm.calls) == 2 and result.usage["calls"] == 2
    assert result.context["history_turns_used"] == 0


def test_rewrite_can_be_switched_off(retriever):
    llm = FakeLLM(PLAN, GOOD)
    agent = ResearchAgent(retriever, llm, AgentConfig(use_rewrite=False))
    result = agent.ask("What about it?", history=[{"question": "q", "answer": "a"}])
    assert result.standalone_question == "What about it?"
    assert len(llm.calls) == 2 and "What about it?" in llm.calls[0]["user"]


def test_empty_rewrite_reply_falls_back_to_the_original_question(retriever):
    llm = FakeLLM("   \n", PLAN, GOOD)
    agent = ResearchAgent(retriever, llm)
    result = agent.ask("What about its efficiency?", history=[{"question": "q", "answer": "a"}])
    assert result.standalone_question == "What about its efficiency?"
    assert "What about its efficiency?" in llm.calls[1]["user"]


def test_failed_rewrite_call_falls_back_to_the_original_question(retriever):
    class FailRewriteLLM:
        model = "fake-model"

        def __init__(self):
            self.calls = 0

        def complete(self, system, user, *, max_tokens=600, temperature=0.0):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("rewrite failed")
            return LLMResponse(text=GOOD, input_tokens=10, output_tokens=5, model=self.model)

    llm = FailRewriteLLM()
    agent = ResearchAgent(retriever, llm, AgentConfig(use_planner=False))
    result = agent.ask("What about its efficiency?", history=[{"question": "q", "answer": "a"}])
    assert result.standalone_question == "What about its efficiency?"
    assert result.answer == GOOD and llm.calls == 2


def test_planner_listing_is_capped_and_unseen_documents_are_rejected(retriever):
    hidden_plan = json.dumps({"kind": "single", "sub_queries": [
        {"query": "q", "document": "hidden.pdf"}]})
    llm = FakeLLM(hidden_plan, GOOD)
    agent = ResearchAgent(retriever, llm, AgentConfig(max_library_docs=1))
    agent._library = lambda: [
        {"document_name": "paper.pdf", "document_id": "id1", "document_title": "Paper"},
        {"document_name": "hidden.pdf", "document_id": "id2", "document_title": "Hidden"},
    ]
    result = agent.ask("How are rankings fused?")
    planner_prompt = llm.calls[0]["user"]
    assert "- paper.pdf" in planner_prompt and "hidden.pdf" not in planner_prompt
    assert "... and 1 more documents" in planner_prompt
    assert result.plan["sub_queries"][0]["document"] is None  # not listed -> filter rejected


def test_configurable_passage_budget_limits_passages_sent_to_the_answer(retriever):
    full = ResearchAgent(retriever, FakeLLM(PLAN, GOOD)).ask("How are rankings fused?")
    full_tokens = full.context["passage_tokens"]
    budget = full_tokens // 2
    agent = ResearchAgent(retriever, FakeLLM(PLAN, GOOD), AgentConfig(passage_token_budget=budget))
    result = agent.ask("How are rankings fused?")
    assert result.context["passage_tokens"] <= budget
    assert len(result.passages) < len(full.passages) and len(result.passages) >= 1
    assert result.context["passages_dropped"] >= 1
    assert [p.number for p in result.passages] == list(range(1, len(result.passages) + 1))
