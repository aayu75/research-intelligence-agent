import json

import pytest
from qdrant_client import QdrantClient

import evaluation.answers as answers
from app.agents import AgentConfig, ResearchAgent
from app.database import QdrantStore
from app.ingestion.pipeline import IngestionPipeline
from app.llm import LLMResponse
from app.retrieval import HybridRetriever
from evaluation.answers import evaluate_agent, parse_judgement
from tests.make_sample_pdf import make_sample_pdf
from tests.test_evaluation import DIM, FakeDense, FakeSparse
from tests.test_layouts import make_arxiv_like_pdf

PLAN = json.dumps({"kind": "single", "sub_queries": [
    {"query": "reciprocal rank fusion rankings pipeline", "document": "paper.pdf"}]})
GOOD = "The pipeline fuses dense and BM25 rankings with reciprocal rank fusion [1]."
JUDGE_OK = '{"correctness": 2, "faithfulness": 1, "reason": "mostly supported"}'

QUESTIONS = [
    {"id": "t-01", "type": "methodology", "split": "dev", "question": "How are the rankings fused?",
     "reference_answer": "With reciprocal rank fusion.",
     "evidence": [{"document": "paper.pdf", "pages": [2, 2], "must_contain": ["reciprocal", "cross-encoder"]}]},
    {"id": "t-02", "type": "comparison", "split": "dev", "question": "Compare both papers.",
     "reference_answer": "x",
     "evidence": [{"document": "paper.pdf", "pages": [2, 2], "must_contain": ["reciprocal"]},
                  {"document": "other.pdf", "pages": [1, 1], "must_contain": ["no such text anywhere"]}]},
]


class ScriptedLLM:
    model = "scripted"

    def __init__(self, replies, fail_on=None):
        self.replies, self.calls, self.fail_on = list(replies), 0, fail_on

    def complete(self, system, user, *, max_tokens=600, temperature=0.0):
        self.calls += 1
        if self.fail_on == self.calls:
            raise RuntimeError("boom")
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return LLMResponse(text=text, input_tokens=50, output_tokens=10, model=self.model)


@pytest.fixture
def retriever(tmp_path):
    store = QdrantStore(QdrantClient(":memory:"), "main", DIM)
    pipeline = IngestionPipeline(store, FakeDense(), FakeSparse())
    pipeline.ingest_pdf(make_sample_pdf(tmp_path / "paper.pdf"))
    pipeline.ingest_pdf(make_arxiv_like_pdf(tmp_path / "other.pdf"))
    return HybridRetriever(store, FakeDense(), FakeSparse(), None)


def test_parse_judgement_clips_scores_and_survives_garbage():
    assert parse_judgement('noise {"correctness": 2, "faithfulness": 1, "reason": "ok"} noise')["faithfulness"] == 1
    assert parse_judgement('{"correctness": 9, "faithfulness": -3}') == {"correctness": 2, "faithfulness": 0, "reason": ""}
    for bad in ("no json", "{}", '{"correctness": "high", "faithfulness": 1}'):
        assert parse_judgement(bad) is None


def test_evaluate_agent_scores_retrieval_citations_and_judge(retriever):
    agent = ResearchAgent(retriever, ScriptedLLM([PLAN, GOOD]))
    result = evaluate_agent(agent, QUESTIONS[:1], judge=ScriptedLLM([JUDGE_OK]))
    m = result["metrics"]
    assert result["n_errors"] == 0
    assert m["evidence_recall"]["mean"] == 1.0 and m["full_coverage"]["mean"] == 1.0
    assert m["citation_coverage"]["mean"] == 1.0 and m["citation_precision"]["mean"] == 1.0
    assert m["correctness"]["mean"] == 1.0 and m["faithfulness"]["mean"] == 0.5 and m["abstained"]["mean"] == 0.0
    record = result["per_question"][0]
    assert record["usage"]["judge_input_tokens"] == 50 and record["sources"][0]["document"] == "paper.pdf"
    assert result["usage"]["mean_input_tokens"] == 100 and set(result["latency_s"]) == {"mean", "p50", "p95"}


def test_partial_evidence_and_by_type_breakdown(retriever):
    agent = ResearchAgent(retriever, ScriptedLLM([PLAN, GOOD, PLAN, GOOD]))  # a plan + an answer per question
    result = evaluate_agent(agent, QUESTIONS)
    comparison = next(r for r in result["per_question"] if r["id"] == "t-02")["metrics"]
    assert comparison["evidence_recall"] == 0.5 and comparison["full_coverage"] == 0.0
    assert result["by_type"]["methodology"]["evidence_recall"] == 1.0
    assert result["by_type"]["comparison"]["evidence_recall"] == 0.5 and result["by_type"]["comparison"]["n"] == 1


def test_one_failing_question_does_not_stop_the_run(retriever):
    llm = ScriptedLLM([PLAN, GOOD], fail_on=1)          # the very first call raises
    result = evaluate_agent(ResearchAgent(retriever, llm), QUESTIONS)
    assert result["n_errors"] == 1 and result["n_questions"] == 2
    assert "RuntimeError: boom" in result["per_question"][0]["error"]
    assert result["per_question"][1]["metrics"] is not None


def test_a_failing_judge_keeps_the_answer_scores(retriever):
    agent = ResearchAgent(retriever, ScriptedLLM([PLAN, GOOD]))
    result = evaluate_agent(agent, QUESTIONS[:1], judge=ScriptedLLM(["not json"]))
    record = result["per_question"][0]
    assert record["metrics"]["evidence_recall"] == 1.0 and "correctness" not in record["metrics"]
    assert "correctness" not in result["metrics"]


def test_abstentions_are_counted(retriever):
    abstain = "The provided papers do not contain enough information to answer."
    result = evaluate_agent(ResearchAgent(retriever, ScriptedLLM([PLAN, abstain])), QUESTIONS[:1])
    assert result["metrics"]["abstained"]["mean"] == 1.0 and "citation_precision" not in result["metrics"]


def test_report_and_compare_commands(retriever, tmp_path, monkeypatch, capsys):
    import argparse

    monkeypatch.setattr(answers, "RESULTS_DIR", tmp_path)
    for name, use_planner in (("agent_planner", True), ("agent_plain", False)):
        agent = ResearchAgent(retriever, ScriptedLLM([PLAN, GOOD]), AgentConfig(use_planner=use_planner))
        result = evaluate_agent(agent, QUESTIONS, judge=ScriptedLLM([JUDGE_OK]))
        result.update(name=name, split="dev", use_planner=use_planner, generator_model="g", judge_model="j")
        (tmp_path / f"answers_{name}__dev.json").write_text(json.dumps(result), encoding="utf-8")

    answers.cmd_report(argparse.Namespace(split="dev"))
    out = capsys.readouterr().out
    assert "agent_planner" in out and "agent_plain" in out and "Evidence recall" in out
    assert (tmp_path / "answers_summary_dev.md").exists()

    answers.cmd_compare(argparse.Namespace(a="agent_planner", b="agent_plain", split="dev"))
    out = capsys.readouterr().out
    assert "all questions" in out and "comparison questions only" in out and "evidence_recall" in out