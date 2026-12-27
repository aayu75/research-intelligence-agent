"""Research agent: plan -> retrieve -> answer with citations -> verify, as a LangGraph graph.

  plan      an LLM reads the question and the list of papers; a comparison question becomes one
            sub-query per paper (each limited to that paper), anything else stays one query
  retrieve  hybrid search for every sub-query, merged round-robin so each paper gets a place
  answer    an LLM answers from the numbered passages only, citing them as [n]
  verify    code checks the citations; one retry if they are missing or point at nothing
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.llm.client import LLMClient
from app.retrieval.retriever import HybridRetriever

from .citations import check_answer

PLAN_SYSTEM = "You plan document search for a library of research papers. Reply with JSON only."
PLAN_USER = """Papers in the library:
{listing}

Question: {question}

If the question compares papers, combines them, or asks what each paper says, return
{{"kind": "comparison", "sub_queries": [{{"query": "...", "document": "<file name from the list>"}}, ...]}}
with ONE sub-query per paper involved, worded with that paper's own terminology (at most 4).
Otherwise return
{{"kind": "single", "sub_queries": [{{"query": "<the question as one self-contained search query>", "document": "<file name if the question is clearly about one paper, else null>"}}]}}"""

ANSWER_SYSTEM = (
    "You are a careful research assistant. Answer using ONLY the numbered passages. "
    "After every sentence that states a fact, cite the passage(s) it came from like [1] or [2][3]. "
    "Never cite a passage you did not use. When the question compares papers, say what each paper "
    "reports separately. Be concise (at most 120 words). If the passages do not contain the answer, "
    "reply exactly: The provided papers do not contain enough information to answer."
)


@dataclass(frozen=True)
class AgentConfig:
    use_planner: bool = True
    single_top_k: int = 5  # passages for an ordinary question
    per_query: int = 3  # passages per sub-query for a comparison
    max_passages: int = 8
    max_retries: int = 1
    plan_max_tokens: int = 300
    answer_max_tokens: int = 450


class Passage(BaseModel):
    number: int
    chunk_id: str
    document: str
    title: str | None = None
    pages: list[int]
    section: str | None = None
    text: str


class AgentAnswer(BaseModel):
    question: str
    answer: str
    plan: dict
    passages: list[Passage]
    citations: dict = Field(description="code-checked citation report")
    attempts: int
    usage: dict
    timings_s: dict


class State(TypedDict, total=False):
    question: str
    plan: dict
    passages: list[dict]
    answer: str
    report: dict
    attempts: int
    feedback: str
    retry: bool
    usage: dict
    timings: dict


def parse_plan(text: str, question: str, known: set[str]) -> dict:
    """Read the planner's JSON; any problem falls back to one plain query."""
    fallback = {"kind": "single", "sub_queries": [{"query": question, "document": None}], "fallback": True}
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return fallback
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return fallback
    subs = []
    for item in (data.get("sub_queries") or [])[:4]:
        if isinstance(item, str):
            item = {"query": item, "document": None}
        if not isinstance(item, dict) or not str(item.get("query", "")).strip():
            continue
        document = item.get("document")
        subs.append({"query": str(item["query"]).strip(), "document": document if document in known else None})
    if not subs:
        return fallback
    if data.get("kind") == "comparison" and len(subs) > 1:
        return {"kind": "comparison", "sub_queries": subs}
    return {"kind": "single", "sub_queries": subs[:1]}


class ResearchAgent:
    def __init__(self, retriever: HybridRetriever, llm: LLMClient, config: AgentConfig | None = None):
        self.retriever = retriever
        self.llm = llm
        self.config = config or AgentConfig()
        self._library_cache: tuple[int, list[dict]] | None = None
        self.graph = self._build()

    # ------------------------------------------------------------------ public

    def ask(self, question: str) -> AgentAnswer:
        start = time.perf_counter()
        usage = {"calls": 0, "cached_calls": 0, "input_tokens": 0, "output_tokens": 0}
        state = self.graph.invoke({"question": question, "attempts": 0, "usage": usage, "timings": {}})
        timings = {**state["timings"], "total": round(time.perf_counter() - start, 3)}
        return AgentAnswer(
            question=question, answer=state["answer"], plan=state["plan"],
            passages=[Passage(**p) for p in state["passages"]], citations=state["report"],
            attempts=state["attempts"], usage=state["usage"], timings_s=timings,
        )

    # ------------------------------------------------------------------ graph

    def _build(self):
        graph = StateGraph(State)
        graph.add_node("plan", self._plan)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("answer", self._answer)
        graph.add_node("verify", self._verify)
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "answer")
        graph.add_edge("answer", "verify")
        graph.add_conditional_edges("verify", lambda s: "retry" if s.get("retry") else "done",
                                    {"retry": "answer", "done": END})
        return graph.compile()

    def _library(self) -> list[dict]:
        count = self.retriever.store.count()
        if self._library_cache is None or self._library_cache[0] != count:
            self._library_cache = (count, self.retriever.store.list_documents())
        return self._library_cache[1]

    def _call(self, state: State, system: str, user: str, max_tokens: int):
        response = self.llm.complete(system, user, max_tokens=max_tokens, temperature=0.0)
        old = state["usage"]
        usage = {
            "calls": old["calls"] + 1,
            "cached_calls": old["cached_calls"] + int(response.cached),
            "input_tokens": old["input_tokens"] + response.input_tokens,
            "output_tokens": old["output_tokens"] + response.output_tokens,
        }
        return response, usage

    @staticmethod
    def _timed(state: State, name: str, started: float) -> dict:
        return {**state.get("timings", {}), name: round(time.perf_counter() - started, 3)}

    def _plan(self, state: State) -> dict:
        started = time.perf_counter()
        question = state["question"]
        if not self.config.use_planner:
            plan = {"kind": "single", "sub_queries": [{"query": question, "document": None}]}
            return {"plan": plan, "timings": self._timed(state, "plan", started)}
        library = self._library()
        listing = "\n".join(f"- {d['document_name']}: {d['document_title'] or 'untitled'}" for d in library)
        response, usage = self._call(state, PLAN_SYSTEM, PLAN_USER.format(listing=listing, question=question),
                                     self.config.plan_max_tokens)
        plan = parse_plan(response.text, question, {d["document_name"] for d in library})
        return {"plan": plan, "usage": usage, "timings": self._timed(state, "plan", started)}

    def _retrieve(self, state: State) -> dict:
        started = time.perf_counter()
        plan = state["plan"]
        ids = {d["document_name"]: d["document_id"] for d in self._library()}
        comparison = plan["kind"] == "comparison"
        k = self.config.per_query if comparison else self.config.single_top_k

        lists = []
        for sub in plan["sub_queries"]:
            doc = ids.get(sub.get("document"))
            result = self.retriever.search(sub["query"], top_k=k, candidates=max(k, 10), mode="hybrid",
                                           rerank=False, document_ids=[doc] if doc else None)
            lists.append([r.chunk for r in result.results])

        merged, seen = [], set()
        for rank in range(max((len(chunks) for chunks in lists), default=0)):
            for chunks in lists:  # round-robin: every paper's best passage comes first
                if rank < len(chunks) and chunks[rank].chunk_id not in seen:
                    seen.add(chunks[rank].chunk_id)
                    merged.append(chunks[rank])
        merged = merged[: self.config.max_passages if comparison else self.config.single_top_k]
        passages = [
            {"number": i, "chunk_id": c.chunk_id, "document": c.document_name, "title": c.document_title,
             "pages": [c.page_start, c.page_end], "section": c.section, "text": c.text}
            for i, c in enumerate(merged, 1)
        ]
        return {"passages": passages, "timings": self._timed(state, "retrieve", started)}

    def _answer(self, state: State) -> dict:
        started = time.perf_counter()
        blocks = []
        for p in state["passages"]:
            pages = str(p["pages"][0]) if p["pages"][0] == p["pages"][1] else f"{p['pages'][0]}-{p['pages'][1]}"
            blocks.append(f"[{p['number']}] ({p['document']}, pages {pages}, section: {p['section'] or 'n/a'})\n{p['text']}")
        user = "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {state['question']}"
        if state.get("feedback"):
            user += "\n\n" + state["feedback"]
        response, usage = self._call(state, ANSWER_SYSTEM, user, self.config.answer_max_tokens)
        return {"answer": response.text, "attempts": state["attempts"] + 1, "usage": usage,
                "timings": self._timed(state, "answer", started)}

    def _verify(self, state: State) -> dict:
        started = time.perf_counter()
        report = check_answer(state["answer"], [SimpleNamespace(text=p["text"]) for p in state["passages"]])
        problem = ""
        if not report["abstained"]:
            n = len(state["passages"])
            if report["invalid_citations"]:
                problem = (f"Your previous answer cited passage numbers that do not exist "
                           f"({report['invalid_citations']}). Cite only [1] to [{n}].")
            elif report["cited_claims"] == 0:
                problem = ("Your previous answer had no citations. Add [n] after every sentence "
                           "that states a fact.")
        retry = bool(problem) and state["attempts"] <= self.config.max_retries
        return {"report": report, "feedback": problem if retry else "", "retry": retry,
                "timings": self._timed(state, "verify", started)}