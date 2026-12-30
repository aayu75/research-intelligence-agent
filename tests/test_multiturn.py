import json

import pytest
from qdrant_client import QdrantClient

from evaluation.multiturn import aggregate, evaluate_conversation, load_conversations
from app.agents import AgentConfig, ResearchAgent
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
        return LLMResponse(text=text, input_tokens=40, output_tokens=10, model=self.model)


@pytest.fixture
def retriever(tmp_path):
    store = QdrantStore(QdrantClient(":memory:"), "main", DIM)
    pipeline = IngestionPipeline(store, FakeDense(), FakeSparse())
    pipeline.ingest_pdf(make_sample_pdf(tmp_path / "paper.pdf"))
    return HybridRetriever(store, FakeDense(), FakeSparse(), None)


CONVERSATION = {
    "id": "t-01", "type": "methodology", "base_question_id": "x",
    "setup": ["What does the paper propose?"],
    "followup": "How are its rankings fused?",
    "reference_answer": "With reciprocal rank fusion.",
    "evidence": [{"document": "paper.pdf", "pages": [2, 2],
                  "must_contain": ["reciprocal", "rank fusion"]}],
}
SETUP_ANSWER = "The paper fuses dense and BM25 rankings with reciprocal rank fusion [1]."
REWRITTEN = "How are the paper's rankings fused?"
GOOD_FOLLOW = "The pipeline fuses dense and BM25 rankings with reciprocal rank fusion [1]."
GOOD_COLD = "Rankings are fused with reciprocal rank fusion [1]."
JUDGE_OK = '{"correctness": 2, "faithfulness": 2, "reason": "accurate and supported"}'


def test_multiturn_dataset_is_well_formed():
    conversations = load_conversations()
    assert len(conversations) == 8
    ids = [c["id"] for c in conversations]
    assert len(set(ids)) == len(ids)
    for conv in conversations:
        assert conv["setup"] and all(isinstance(q, str) and q.strip() for q in conv["setup"])
        assert conv["followup"].strip() and conv["reference_answer"].strip()
        assert conv["evidence"]


def test_followup_with_history_uses_rewrite_and_cold_does_not(retriever):
    agent_llm = FakeLLM(SETUP_ANSWER, REWRITTEN, GOOD_FOLLOW, GOOD_COLD)
    judge = FakeLLM(JUDGE_OK)
    agent = ResearchAgent(retriever, agent_llm, AgentConfig(use_planner=False))
    record = evaluate_conversation(agent, CONVERSATION, judge)

    assert len(agent_llm.calls) == 4  # setup answer, rewrite, with-history answer, cold answer
    assert "What does the paper propose?" in agent_llm.calls[0]["user"]
    assert "What does the paper propose?" in agent_llm.calls[1]["user"]  # history passed to rewrite
    assert f"Question: {REWRITTEN}" in agent_llm.calls[2]["user"]
    assert "Question: How are its rankings fused?" in agent_llm.calls[3]["user"]

    with_history, cold = record["with_history"], record["without_history"]
    assert with_history["standalone_question"] == REWRITTEN
    assert cold["standalone_question"] == CONVERSATION["followup"]
    assert with_history["context"]["history_turns_used"] == 1
    assert cold["context"]["history_turns_used"] == 0
    assert with_history["metrics"]["correctness"] == 1.0 and with_history["metrics"]["faithfulness"] == 1.0
    assert with_history["metrics"]["evidence_recall"] == 1.0
    assert record["setup_usage"] == {"calls": 1, "input_tokens": 40, "output_tokens": 10}


def test_a_failing_judge_keeps_the_deterministic_metrics(retriever):
    class RaisingLLM:
        model = "bad-judge"

        def complete(self, *args, **kwargs):
            raise RuntimeError("judge down")

    agent = ResearchAgent(retriever, FakeLLM(SETUP_ANSWER, REWRITTEN, GOOD_FOLLOW, GOOD_COLD),
                          AgentConfig(use_planner=False))
    record = evaluate_conversation(agent, CONVERSATION, RaisingLLM())
    assert record["with_history"]["metrics"]["evidence_recall"] == 1.0
    assert "correctness" not in record["with_history"]["metrics"]
    assert "judge down" in record["with_history"]["judge_error"]
    assert "judge down" in record["without_history"]["judge_error"]


def test_unparseable_judge_reply_leaves_scores_absent(retriever):
    agent = ResearchAgent(retriever, FakeLLM(SETUP_ANSWER, REWRITTEN, GOOD_FOLLOW, GOOD_COLD),
                          AgentConfig(use_planner=False))
    record = evaluate_conversation(agent, CONVERSATION, FakeLLM("not json"))
    assert record["with_history"]["judge"] is None
    assert "correctness" not in record["with_history"]["metrics"]


def test_aggregate_builds_paired_comparison(retriever):
    agent = ResearchAgent(retriever, FakeLLM(SETUP_ANSWER, REWRITTEN, GOOD_FOLLOW, GOOD_COLD),
                          AgentConfig(use_planner=False))
    record = evaluate_conversation(agent, CONVERSATION, FakeLLM(JUDGE_OK))
    # artifact: make the cold answer look worse on evidence recall via its sources/metrics
    record["without_history"]["metrics"]["evidence_recall"] = 0.0
    record["without_history"]["metrics"]["full_coverage"] = 0.0
    result = aggregate([record, {**record, "id": "t-02"}])
    assert "evidence_recall" in result["paired"]
    assert result["paired"]["evidence_recall"]["mean_diff"] == 1.0
    assert result["with_history"]["n"] == 2 and result["without_history"]["n"] == 2
    # round-trips through JSON (the runner saves this structure)
    json.dumps(result)
