"""Multi-turn follow-up evaluation: does history + follow-up rewriting help?

Each conversation has setup turn(s) that establish context, then a follow-up that uses
pronouns/ellipsis ("it", "its", "there") and can only be resolved with the history. We ask the
follow-up twice:
  with_history    the setup turn(s) come first and are passed as history, so the agent rewrites
                  the follow-up into a standalone query before retrieval;
  without_history the follow-up is asked cold (the baseline a stateless RAG system is stuck with).

Scored with the same metrics as evaluation.answers (evidence recall, citation check, LLM judge).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from .answers import judge_answer
from .metrics import matches, paired_difference, percentile, summarize
from .run import RESULTS_DIR

DATASET_PATH = Path("evaluation/multiturn_set.json")
METRICS = ["evidence_recall", "full_coverage", "abstained", "citation_coverage",
           "citation_precision", "correctness", "faithfulness"]


def load_conversations(path: str | Path = DATASET_PATH) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["conversations"]


def _score(conversation: dict, result, judge, question_for_judge: str) -> dict:
    chunks = [SimpleNamespace(document_name=p.document, page_start=p.pages[0], page_end=p.pages[1],
                              text=p.text) for p in result.passages]
    covered = [any(matches(item, c) for c in chunks) for item in conversation["evidence"]]
    report = result.citations
    metrics = {"evidence_recall": sum(covered) / len(covered), "full_coverage": float(all(covered)),
               "abstained": float(report["abstained"])}
    for name in ("citation_coverage", "citation_precision"):
        if report[name] is not None:
            metrics[name] = report[name]

    judge_error = None
    if judge is not None:
        try:
            judged, response = judge_answer(judge, question_for_judge,
                                            conversation["reference_answer"], result.passages,
                                            result.answer)
            if judged:
                metrics["correctness"] = judged["correctness"] / 2
                metrics["faithfulness"] = judged["faithfulness"] / 2
            record_judge = judged
        except Exception as exc:  # a failing judge must not lose the deterministic metrics
            judge_error = f"{type(exc).__name__}: {exc}"[:300]
            record_judge = None
    else:
        record_judge = None

    record = {
        "question": result.question,
        "standalone_question": result.standalone_question,
        "answer": result.answer,
        "metrics": metrics,
        "judge": record_judge,
        "citations": report,
        "context": result.context,
        "usage": dict(result.usage),
        "latency_s": result.timings_s["total"],
        "sources": [{"document": p.document, "pages": p.pages, "section": p.section}
                    for p in result.passages],
    }
    if judge_error:
        record["judge_error"] = judge_error
    return record


def evaluate_conversation(agent, conversation: dict, judge=None) -> dict:
    """Run the setup turns, then the follow-up with and without history."""
    setup_history = []
    setup_usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    context_text = ""
    for setup_question in conversation["setup"]:
        result = agent.ask(setup_question, history=setup_history)
        setup_history.append({"question": setup_question, "answer": result.answer})
        for key in setup_usage:
            setup_usage[key] += result.usage[key]
        context_text = setup_question

    question_for_judge = (
        f"Earlier: {context_text}\nFollow-up: {conversation['followup']}"
        if context_text else conversation["followup"]
    )
    with_history = agent.ask(conversation["followup"], history=setup_history)
    without_history = agent.ask(conversation["followup"])

    return {
        "id": conversation["id"],
        "type": conversation["type"],
        "base_question_id": conversation.get("base_question_id"),
        "setup": conversation["setup"],
        "followup": conversation["followup"],
        "reference_answer": conversation["reference_answer"],
        "setup_usage": setup_usage,
        "with_history": _score(conversation, with_history, judge, question_for_judge),
        "without_history": _score(conversation, without_history, judge, question_for_judge),
    }


def _aggregate(records: list[dict], mode: str) -> dict:
    scored = [r for r in records if r.get(mode) and r[mode].get("metrics")]
    def column(name):
        return [r[mode]["metrics"][name] for r in scored if name in r[mode]["metrics"]]
    def mean_of(values):
        return sum(values) / len(values) if values else None
    latencies = [r[mode]["latency_s"] for r in scored]
    return {
        "n": len(scored),
        "metrics": {name: summarize(column(name)) for name in METRICS if column(name)},
        "usage": {"mean_llm_calls": mean_of([r[mode]["usage"]["calls"] for r in scored]),
                  "mean_input_tokens": mean_of([r[mode]["usage"]["input_tokens"] for r in scored]),
                  "mean_output_tokens": mean_of([r[mode]["usage"]["output_tokens"] for r in scored])},
        "latency_s": {"mean": mean_of(latencies), "p50": percentile(latencies, 50),
                      "p95": percentile(latencies, 95)},
        "rewrites_changed": sum(1 for r in scored
                                if r[mode].get("standalone_question") and
                                r[mode]["standalone_question"] != r[mode]["question"]),
    }


def aggregate(records: list[dict]) -> dict:
    with_history = _aggregate(records, "with_history")
    without_history = _aggregate(records, "without_history")
    paired = {}
    for metric in ("evidence_recall", "full_coverage", "citation_precision",
                   "correctness", "faithfulness"):
        a = [r["with_history"]["metrics"][metric] for r in records
             if metric in r["with_history"]["metrics"] and metric in r["without_history"]["metrics"]]
        b = [r["without_history"]["metrics"][metric] for r in records
             if metric in r["with_history"]["metrics"] and metric in r["without_history"]["metrics"]]
        if len(a) >= 2:
            paired[metric] = paired_difference(a, b)
    return {"with_history": with_history, "without_history": without_history, "paired": paired}


def cmd_run(args) -> None:
    from app.agents import AgentConfig, ResearchAgent
    from app.core.services import build_services
    from app.llm import client_from_env

    conversations = load_conversations()[: args.limit or None]
    services = build_services(with_reranker=False)
    try:
        generator = client_from_env(args.provider)
        judge = None
        if args.judge:
            judge_provider = args.judge_provider or os.environ.get("JUDGE_PROVIDER") or (
                "gemini" if os.environ.get("GOOGLE_API_KEY") and generator.model.startswith("openai/") else None)
            judge = client_from_env(judge_provider)
            if judge.model == generator.model:
                print("WARNING: the judge is the same model as the generator; scores will be optimistic.")
        agent = ResearchAgent(services.retriever, generator, AgentConfig(use_planner=not args.no_planner))
        print(f"multiturn: {len(conversations)} conversations, planner={'off' if args.no_planner else 'on'}, "
              f"generator={generator.model}, judge={judge.model if judge else 'none'}", flush=True)

        records = []
        for conv in conversations:
            try:
                record = evaluate_conversation(agent, conv, judge)
                h, n = record["with_history"], record["without_history"]
                print(f"  {conv['id']:6} history: ev {h['metrics']['evidence_recall']:.2f} "
                      f"correct {h['metrics'].get('correctness', float('nan')):.2f} | cold: "
                      f"ev {n['metrics']['evidence_recall']:.2f} "
                      f"correct {n['metrics'].get('correctness', float('nan')):.2f}", flush=True)
            except Exception as exc:  # one failing conversation must not stop the run
                record = {"id": conv["id"], "type": conv["type"], "error": f"{type(exc).__name__}: {exc}"[:300]}
                print(f"  {conv['id']:6} ERROR {record['error'][:110]}", flush=True)
            records.append(record)
    finally:
        services.store.client.close()

    result = {
        "n_conversations": len(records),
        "generator_model": generator.model,
        "judge_model": judge.model if judge else None,
        "use_planner": not args.no_planner,
        "environment": {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "platform": platform.platform(), "python": sys.version.split()[0]},
        **aggregate(records),
        "conversations": records,
    }
    print_table(result)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "multiturn__test.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {path}")


def print_table(result: dict) -> None:
    cell = lambda block, key: (f"{block['metrics'][key]['mean']:.2f}"
                               if key in block["metrics"] else "-")
    rows = ["", "| Mode | Qs | Evidence recall | Full coverage | Citation precision | "
            "Correct | Faithful | Rewrites changed | p50 s |", "|---|---|---|---|---|---|---|---|---|"]
    for label, key in (("with history", "with_history"), ("cold (no history)", "without_history")):
        b = result[key]
        rows.append(f"| {label} | {b['n']} | {cell(b, 'evidence_recall')} | {cell(b, 'full_coverage')} | "
                    f"{cell(b, 'citation_precision')} | {cell(b, 'correctness')} | "
                    f"{cell(b, 'faithfulness')} | {b['rewrites_changed']} | "
                    f"{b['latency_s']['p50']:.2f} |")
    print("\n".join(rows))
    if result["paired"]:
        print("\nPaired (with history - cold):")
        for metric, d in result["paired"].items():
            verdict = "significant" if d["significant"] else "not significant"
            print(f"  {metric:19} {d['mean_diff']:+.3f}  95% CI [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]"
                  f"  {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluation.multiturn")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="run the multi-turn follow-up evaluation")
    p.add_argument("--judge", action="store_true", help="grade answers with a second LLM")
    p.add_argument("--no-planner", action="store_true", help="skip the planner step")
    p.add_argument("--provider", default=None, help="generator provider (groq or gemini)")
    p.add_argument("--judge-provider", default=None)
    p.add_argument("--limit", type=int, default=0, help="only the first N conversations")
    p.set_defaults(func=cmd_run)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
