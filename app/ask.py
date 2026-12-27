"""Ask a question about the indexed papers.

  python -m app.ask "How is the retriever trained?"
  python -m app.ask "How do DPR and ColBERT stay efficient?" --no-planner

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
    lines.append(f"Plan: {result.plan['kind']} | {u['calls']} LLM calls ({u['cached_calls']} cached), "
                 f"{u['input_tokens']} in / {u['output_tokens']} out tokens | {result.timings_s['total']} s")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="app.ask")
    parser.add_argument("question")
    parser.add_argument("--no-planner", action="store_true", help="skip the planning step")
    parser.add_argument("--provider", default=None, help="groq (default) or gemini")
    args = parser.parse_args()

    from app.core.services import build_services
    from app.llm import client_from_env

    logging.basicConfig(level=logging.WARNING)
    services = build_services(with_reranker=False)
    agent = ResearchAgent(services.retriever, client_from_env(args.provider),
                          AgentConfig(use_planner=not args.no_planner))
    print(render(agent.ask(args.question)))


if __name__ == "__main__":
    main()