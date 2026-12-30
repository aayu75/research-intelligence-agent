"""Ask a question about the indexed papers.

  python -m app.ask "How is the retriever trained?"
  python -m app.ask "How do DPR and ColBERT stay efficient?" --no-planner
  python -m app.ask --chat                     # multi-turn chat; follow-ups use history

Needs a free API key: GROQ_API_KEY (default), or LLM_PROVIDER=gemini with GOOGLE_API_KEY.
"""

from __future__ import annotations

import argparse
import logging

from app.agents import AgentAnswer, AgentConfig, ResearchAgent


def render(result: AgentAnswer) -> str:
    lines = [result.answer, "", "Sources"]
    for p in result.passages:
        pages = str(p.pages[0]) if p.pages[0] == p.pages[1] else f"{p.pages[0]}-{p.pages[1]}"
        lines.append(f"  [{p.number}] {p.document}, pages {pages}, {p.section or 'no section'}")
    c, u = result.citations, result.usage
    if c["abstained"]:
        lines.append("\nNo answer found in the papers.")
    else:
        lines.append(f"\nCitations: {c['cited_claims']} of {c['claims']} claims cited, "
                     f"{c['supported_claims']} supported by the cited passage (code check)")
    if result.standalone_question and result.standalone_question != result.question:
        lines.append(f"Rewritten: {result.standalone_question}")
    ctx = result.context or {}
    if ctx.get("history_turns_used"):
        lines.append(f"Context: {ctx['history_turns_used']} history turn(s), "
                     f"passages kept {ctx.get('passages_kept', len(result.passages))}")
    lines.append(f"Plan: {result.plan['kind']} | {u['calls']} LLM calls ({u['cached_calls']} cached), "
                 f"{u['input_tokens']} in / {u['output_tokens']} out tokens | {result.timings_s['total']} s")
    return "\n".join(lines)


def chat(agent: ResearchAgent) -> None:
    """Simple multi-turn REPL; each answer becomes history for the next question."""
    history: list[dict] = []
    print("Chat mode. Type :reset to clear history, :quit to exit.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question in (":quit", ":exit"):
            break
        if question == ":reset":
            history.clear()
            print("History cleared.")
            continue
        result = agent.ask(question, history=history)
        history.append({"question": question, "answer": result.answer})
        print("\n" + render(result))


def main() -> None:
    parser = argparse.ArgumentParser(prog="app.ask")
    parser.add_argument("question", nargs="?", help="question to ask (omit with --chat)")
    parser.add_argument("--chat", action="store_true", help="multi-turn chat using conversation history")
    parser.add_argument("--no-planner", action="store_true", help="skip the planning step")
    parser.add_argument("--provider", default=None, help="groq (default) or gemini")
    args = parser.parse_args()
    if not args.chat and not args.question:
        parser.error("provide a question or use --chat")

    from app.core.services import build_services
    from app.llm import client_from_env

    logging.basicConfig(level=logging.WARNING)
    services = build_services(with_reranker=False)
    agent = ResearchAgent(services.retriever, client_from_env(args.provider),
                          AgentConfig(use_planner=not args.no_planner))
    if args.chat:
        chat(agent)
    else:
        print(render(agent.ask(args.question)))


if __name__ == "__main__":
    main()