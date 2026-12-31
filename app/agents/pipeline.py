
"""Research agent: plan -> retrieve -> answer with citations -> verify,
as a LangGraph graph.

plan: an LLM reads the question and list of papers; a comparison question
becomes one sub-query per paper (each limited to that paper), anything else
stays one query.

retrieve: hybrid search for every sub-query, merged round-robin so each
paper gets a place.

answer: LLM answers from the numbered passages only, citing them as [n].

verify: code checks the citations; one retry if they are missing or invalid.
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
from .context import (
    cap_library_listing,
    detect_mentioned_documents,
    fit_passages,
    format_history,
    trim_history,
)


REWRITE_SYSTEM = (
    "You rewrite follow-up questions about a library of research papers into "
    "standalone search queries. Reply with the rewritten question only."
)

REWRITE_USER = """Conversation so far:
{history}

Follow-up question: {question}

Rewrite the follow-up as one self-contained question that replaces pronouns and
references like "it", "its", or "that paper" with the explicit paper or topic.
Do not answer the question. Reply with the rewritten question only."""


PLAN_SYSTEM = (
    "You plan document search for a library of research papers. "
    "Reply with JSON only."
)

PLAN_USER = """Papers in the library:
{listing}

Question: {question}

If the question compares papers, combines them, or asks what each paper says,
return:
{{"kind": "comparison", "sub_queries": [{{"query": "...", "document": "<file name from the list>"}}, ...]}}
with ONE sub-query per paper involved, worded with that paper's own terminology
(at most 4).

Otherwise return:
{{"kind": "single", "sub_queries": [{{"query": "<the question as one self-contained search query>", "document": "<file name if the question is clearly about one paper, else null>"}}]}}
"""


ANSWER_SYSTEM = (
    "You are a careful research assistant. Answer using ONLY the numbered passages. "
    "After every sentence that states a fact, cite the passage(s) it came from "
    "like [1] or [2][3]. "
    "Never cite a passage you did not use. When the question compares papers, say "
    "what each paper reports separately. Be concise (at most 120 words). "
    "If the passages do not contain the answer, reply exactly: "
    "The provided papers do not contain enough information to answer."
)


@dataclass(frozen=True)
class AgentConfig:
    use_planner: bool = True
    single_top_k: int = 5
    per_query: int = 3
    max_passages: int = 8
    max_retries: int = 1
    plan_max_tokens: int = 300
    answer_max_tokens: int = 450
    # deterministic comparison routing when the planner is off: if >=2 known papers are named,
    # run one filtered search per paper. Off by default to keep evaluation configs unchanged.
    auto_compare: bool = False
    # context management
    use_rewrite: bool = True  # rewrite follow-ups using history (only when history is given)
    rewrite_max_tokens: int = 300
    max_history_turns: int = 4
    history_token_budget: int = 600
    passage_token_budget: int = 3600  # ~8 passages of up to 400 tokens + headers
    max_library_docs: int = 50  # cap on the planner's document listing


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
    standalone_question: str | None = None
    context: dict = Field(default_factory=dict, description="history/passage context trimming stats")


class State(TypedDict, total=False):
    question: str
    history: list[dict]
    standalone_question: str
    context: dict
    plan: dict
    passages: list[dict]
    answer: str
    report: dict
    attempts: int
    feedback: str
    retry: bool
    usage: dict
    timings: dict


def clean_rewrite(text: str, fallback: str) -> str:
    """First non-empty line of the rewrite reply, stripped of labels/quotes; fallback on empty."""
    for line in (text or "").splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        line = re.sub(
            r"^(?:standalone|rewritten|search)?\s*(?:question|query)\s*:\s*",
            "",
            line,
            flags=re.IGNORECASE,
        ).strip()
        line = line.strip('"').strip("'").strip()
        if line:
            return line[:500]
    return fallback


def parse_plan(text: str, question: str, known: set[str]) -> dict:
    """Read the planner's JSON; any problem falls back to one plain query."""

    fallback = {
        "kind": "single",
        "sub_queries": [{"query": question, "document": None}],
        "fallback": True,
    }

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return fallback

    try:
        data = json.loads(match.group(0))
    except (ValueError, TypeError):
        return fallback

    if not isinstance(data, dict):
        return fallback

    subs = []

    for item in (data.get("sub_queries") or [])[:4]:
        if isinstance(item, str):
            item = {"query": item, "document": None}

        if not isinstance(item, dict):
            continue

        query = str(item.get("query", "")).strip()
        if not query:
            continue

        document = item.get("document")
        if document not in known:
            document = None

        subs.append({
            "query": query,
            "document": document,
        })

    if not subs:
        return fallback

    if data.get("kind") == "comparison" and len(subs) > 1:
        return {
            "kind": "comparison",
            "sub_queries": subs,
        }

    return {
        "kind": "single",
        "sub_queries": subs[:1],
    }


class ResearchAgent:
    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMClient,
        config: AgentConfig | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.config = config or AgentConfig()
        self._library_cache: tuple[int, list[dict]] | None = None
        self.graph = self._build()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def ask(self, question: str, history: list[dict] | None = None) -> AgentAnswer:
        """Answer one question; pass previous {"question", "answer"} turns for follow-ups."""
        start = time.perf_counter()

        usage = {
            "calls": 0,
            "cached_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

        state = self.graph.invoke({
            "question": question,
            "history": list(history or []),
            "attempts": 0,
            "usage": usage,
            "timings": {},
        })

        timings = {
            **state["timings"],
            "total": round(time.perf_counter() - start, 3),
        }

        return AgentAnswer(
            question=question,
            answer=state["answer"],
            plan=state["plan"],
            passages=[Passage(**p) for p in state["passages"]],
            citations=state["report"],
            attempts=state["attempts"],
            usage=state["usage"],
            timings_s=timings,
            standalone_question=state.get("standalone_question"),
            context=state.get("context", {}),
        )

    # ------------------------------------------------------------------
    # LangGraph construction
    # ------------------------------------------------------------------

    def _build(self):
        graph = StateGraph(State)

        graph.add_node("rewrite", self._rewrite)
        graph.add_node("plan", self._plan)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("answer", self._answer)
        graph.add_node("verify", self._verify)

        graph.add_edge(START, "rewrite")
        graph.add_edge("rewrite", "plan")
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "answer")
        graph.add_edge("answer", "verify")

        graph.add_conditional_edges(
            "verify",
            lambda state: "retry" if state.get("retry") else "done",
            {
                "retry": "answer",
                "done": END,
            },
        )

        return graph.compile()

    def _library(self) -> list[dict]:
        count = self.retriever.store.count()

        if (
            self._library_cache is None
            or self._library_cache[0] != count
        ):
            self._library_cache = (
                count,
                self.retriever.store.list_documents(),
            )

        return self._library_cache[1]

    def _call(
        self,
        state: State,
        system: str,
        user: str,
        max_tokens: int,
    ):
        response = self.llm.complete(
            system,
            user,
            max_tokens=max_tokens,
            temperature=0.0,
        )

        old = state["usage"]

        usage = {
            "calls": old["calls"] + 1,
            "cached_calls": old["cached_calls"] + int(response.cached),
            "input_tokens": old["input_tokens"] + response.input_tokens,
            "output_tokens": old["output_tokens"] + response.output_tokens,
        }

        return response, usage

    @staticmethod
    def _timed(
        state: State,
        name: str,
        started: float,
    ) -> dict:
        return {
            **state.get("timings", {}),
            name: round(time.perf_counter() - started, 3),
        }

    # ------------------------------------------------------------------
    # Rewrite node (conversation context)
    # ------------------------------------------------------------------

    def _rewrite(self, state: State) -> dict:
        started = time.perf_counter()
        question = state["question"]
        raw_history = state.get("history") or []

        if not raw_history or not self.config.use_rewrite:
            return {
                "standalone_question": question,
                "history": [],
                "context": {
                    "history_turns_used": 0,
                    "history_turns_dropped": 0,
                    "history_tokens": 0,
                },
                "timings": self._timed(state, "rewrite", started),
            }

        history, history_info = trim_history(
            raw_history,
            self.config.max_history_turns,
            self.config.history_token_budget,
        )

        if not history:
            return {
                "standalone_question": question,
                "history": [],
                "context": history_info,
                "timings": self._timed(state, "rewrite", started),
            }

        try:
            response, usage = self._call(
                state,
                REWRITE_SYSTEM,
                REWRITE_USER.format(
                    history=format_history(history),
                    question=question,
                ),
                self.config.rewrite_max_tokens,
            )
            standalone = clean_rewrite(response.text, fallback=question)
        except Exception:
            # rewriting is an optimization: if it fails, answer the question as asked
            standalone = question
            usage = None

        result = {
            "standalone_question": standalone,
            "history": history,
            "context": history_info,
            "timings": self._timed(state, "rewrite", started),
        }
        if usage is not None:
            result["usage"] = usage
        return result

    # ------------------------------------------------------------------
    # Plan node
    # ------------------------------------------------------------------

    def _plan(self, state: State) -> dict:
        started = time.perf_counter()
        question = state.get("standalone_question") or state["question"]

        if not self.config.use_planner:
            if self.config.auto_compare:
                mentioned = detect_mentioned_documents(question, self._library())
                if len(mentioned) >= 2:
                    plan = {
                        "kind": "comparison",
                        "sub_queries": [
                            {"query": question, "document": name}
                            for name in mentioned[:4]
                        ],
                    }
                    return {
                        "plan": plan,
                        "timings": self._timed(state, "plan", started),
                    }
            plan = {
                "kind": "single",
                "sub_queries": [{
                    "query": question,
                    "document": None,
                }],
            }

            return {
                "plan": plan,
                "timings": self._timed(state, "plan", started),
            }

        library = self._library()
        listing, listed_names = cap_library_listing(library, self.config.max_library_docs)

        response, usage = self._call(
            state,
            PLAN_SYSTEM,
            PLAN_USER.format(
                listing=listing,
                question=question,
            ),
            self.config.plan_max_tokens,
        )

        plan = parse_plan(response.text, question, listed_names)

        return {
            "plan": plan,
            "usage": usage,
            "timings": self._timed(state, "plan", started),
        }

    # ------------------------------------------------------------------
    # Retrieve node
    # ------------------------------------------------------------------

    def _retrieve(self, state: State) -> dict:
        started = time.perf_counter()

        plan = state["plan"]

        ids = {
            doc["document_name"]: doc["document_id"]
            for doc in self._library()
        }

        comparison = plan["kind"] == "comparison"
        k = self.config.per_query if comparison else self.config.single_top_k

        lists = []

        for sub_query in plan["sub_queries"]:
            document_id = ids.get(sub_query.get("document"))

            result = self.retriever.search(
                sub_query["query"],
                top_k=k,
                candidates=max(k, 10),
                mode="hybrid",
                rerank=False,
                document_ids=[document_id] if document_id else None,
            )

            lists.append([item.chunk for item in result.results])

        # Round-robin merging gives each paper's best result a place.
        merged = []
        seen = set()

        max_rank = max(
            (len(chunks) for chunks in lists),
            default=0,
        )

        for rank in range(max_rank):
            for chunks in lists:
                if rank < len(chunks):
                    chunk = chunks[rank]

                    if chunk.chunk_id not in seen:
                        seen.add(chunk.chunk_id)
                        merged.append(chunk)

        limit = (
            self.config.max_passages
            if comparison
            else self.config.single_top_k
        )
        merged = merged[:limit]

        passages = [
            {
                "number": i,
                "chunk_id": chunk.chunk_id,
                "document": chunk.document_name,
                "title": chunk.document_title,
                "pages": [chunk.page_start, chunk.page_end],
                "section": chunk.section,
                "text": chunk.text,
            }
            for i, chunk in enumerate(merged, 1)
        ]

        passages, passage_info = fit_passages(passages, self.config.passage_token_budget)

        return {
            "passages": passages,
            "context": {**state.get("context", {}), **passage_info},
            "timings": self._timed(state, "retrieve", started),
        }

    # ------------------------------------------------------------------
    # Answer node
    # ------------------------------------------------------------------

    def _answer(self, state: State) -> dict:
        started = time.perf_counter()

        blocks = []

        for passage in state["passages"]:
            start_page, end_page = passage["pages"]

            pages = (
                str(start_page)
                if start_page == end_page
                else f"{start_page}-{end_page}"
            )

            blocks.append(
                f"[{passage['number']}] "
                f"({passage['document']}, pages {pages}, "
                f"section: {passage['section'] or 'n/a'})\n"
                f"{passage['text']}"
            )

        question = state.get("standalone_question") or state["question"]
        user = (
            "Passages:\n\n"
            + "\n\n".join(blocks)
            + f"\n\nQuestion: {question}"
        )

        if state.get("feedback"):
            user += "\n\n" + state["feedback"]

        response, usage = self._call(
            state,
            ANSWER_SYSTEM,
            user,
            self.config.answer_max_tokens,
        )

        return {
            "answer": response.text,
            "attempts": state["attempts"] + 1,
            "usage": usage,
            "timings": self._timed(state, "answer", started),
        }

    # ------------------------------------------------------------------
    # Verify node
    # ------------------------------------------------------------------

    def _verify(self, state: State) -> dict:
        started = time.perf_counter()

        report = check_answer(
            state["answer"],
            [
                SimpleNamespace(text=passage["text"])
                for passage in state["passages"]
            ],
        )

        problem = ""

        if not report["abstained"]:
            passage_count = len(state["passages"])

            if report["invalid_citations"]:
                problem = (
                    "Your previous answer cited passage numbers that do not "
                    f"exist ({report['invalid_citations']}). "
                    f"Cite only [1] to [{passage_count}]."
                )

            elif report["cited_claims"] == 0:
                problem = (
                    "Your previous answer had no citations. Add [n] after "
                    "every sentence that states a fact."
                )

        retry = (
            bool(problem)
            and state["attempts"] <= self.config.max_retries
        )

        return {
            "report": report,
            "feedback": problem if retry else "",
            "retry": retry,
            "timings": self._timed(state, "verify", started),
        }

