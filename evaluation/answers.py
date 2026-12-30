"""Evaluate the research agent end to end: what it retrieved, how it cited, and an LLM judge.

  python -m evaluation.answers run agent_planner --split test --judge
  python -m evaluation.answers run agent_plain --split test --judge --no-planner
  python -m evaluation.answers report --split test
  python -m evaluation.answers compare agent_planner agent_plain --split test

Per question it records:
  evidence_recall / full_coverage   do the passages given to the LLM contain the golden evidence?
  citation_coverage / _precision    code check: claims that cite a passage / cited claims that it supports
  correctness / faithfulness        0-1 scores from a judge LLM (correctness vs the reference answer,
                                    faithfulness vs the passages); use a DIFFERENT model than the generator
  tokens, latency, abstentions
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from .metrics import matches, paired_difference, percentile, summarize
from .run import RESULTS_DIR, load_questions

JUDGE_SYSTEM = "You grade answers about research papers. Reply with JSON only."
JUDGE_USER = """Question: {question}

Reference answer (correct): {reference}

Passages the assistant was allowed to use:
{passages}

Assistant's answer: {answer}

Score two things, judging each against only the stated source:
- correctness (compare with the reference answer ONLY): 2 = states the same key facts as the reference, 1 = partly correct or incomplete, 0 = wrong or no answer
- faithfulness (compare with the passages ONLY, not the reference answer): 2 = every claim is supported by the passages, 1 = some claims are unsupported by the passages, 0 = mostly unsupported or invented. Extra accurate detail beyond the reference does not lower faithfulness if the passages support it, and naming the paper a passage comes from is not unfaithful. If the passages lack the answer and the assistant says so, faithfulness is 2.
Return {{"correctness": 0, "faithfulness": 0, "reason": "<one sentence naming the missing facts or the unsupported claims>"}} with your scores."""

METRICS = ["evidence_recall", "full_coverage", "abstained", "citation_coverage", "citation_precision",
           "correctness", "faithfulness"]


def parse_judgement(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        correctness, faithfulness = int(data["correctness"]), int(data["faithfulness"])
    except (ValueError, KeyError, TypeError):
        return None
    clip = lambda n: max(0, min(2, n))
    return {"correctness": clip(correctness), "faithfulness": clip(faithfulness),
            "reason": str(data.get("reason", ""))[:300]}


def judge_answer(judge, question: str, reference: str, passages, answer: str):
    block = "\n\n".join(f"[{p.number}] {p.text[:1200]}" for p in passages)
    response = judge.complete(
        JUDGE_SYSTEM,
        JUDGE_USER.format(question=question, reference=reference, passages=block, answer=answer),
        max_tokens=900, temperature=0.0)
    return parse_judgement(response.text), response


def evaluate_agent(agent, questions: list[dict], judge=None, progress=None) -> dict:
    """Ask every question; one failing question is recorded as an error and does not stop the run."""
    records = []
    for q in questions:
        record = {"id": q["id"], "type": q["type"], "question": q["question"], "metrics": None}
        try:
            result = agent.ask(q["question"])
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"[:300]
            records.append(record)
            if progress:
                progress(q["id"], record)
            continue

        chunks = [SimpleNamespace(document_name=p.document, page_start=p.pages[0], page_end=p.pages[1],
                                  text=p.text) for p in result.passages]
        covered = [any(matches(item, c) for c in chunks) for item in q["evidence"]]
        report = result.citations
        metrics = {"evidence_recall": sum(covered) / len(covered), "full_coverage": float(all(covered)),
                   "abstained": float(report["abstained"])}
        for name in ("citation_coverage", "citation_precision"):
            if report[name] is not None:
                metrics[name] = report[name]

        usage = dict(result.usage)
        judged = None
        if judge is not None:
            try:
                judged, judge_response = judge_answer(judge, q["question"], q["reference_answer"],
                                                      result.passages, result.answer)
                usage["judge_input_tokens"] = judge_response.input_tokens
                usage["judge_output_tokens"] = judge_response.output_tokens
            except Exception as exc:
                record["judge_error"] = f"{type(exc).__name__}: {exc}"[:300]
            if judged:
                metrics["correctness"] = judged["correctness"] / 2
                metrics["faithfulness"] = judged["faithfulness"] / 2

        record.update(
            metrics=metrics, answer=result.answer, plan=result.plan["kind"], attempts=result.attempts,
            citations=report, judge=judged, usage=usage, latency_s=result.timings_s["total"],
            sources=[{"document": p.document, "pages": p.pages, "section": p.section} for p in result.passages])
        records.append(record)
        if progress:
            progress(q["id"], record)

    scored = [r for r in records if r["metrics"]]
    types = sorted({r["type"] for r in scored})

    def column(name):
        return [r["metrics"][name] for r in scored if name in r["metrics"]]

    def mean_of(values):
        return sum(values) / len(values) if values else None

    latencies = [r["latency_s"] for r in scored]
    return {
        "n_questions": len(records),
        "n_errors": len(records) - len(scored),
        "metrics": {name: summarize(column(name)) for name in METRICS if column(name)},
        "by_type": {t: {"n": sum(r["type"] == t for r in scored),
                        **{m: mean_of([r["metrics"][m] for r in scored if r["type"] == t and m in r["metrics"]])
                           for m in ("evidence_recall", "correctness")}} for t in types},
        "usage": {
            "mean_llm_calls": mean_of([r["usage"]["calls"] for r in scored]),
            "mean_input_tokens": mean_of([r["usage"]["input_tokens"] for r in scored]),
            "mean_output_tokens": mean_of([r["usage"]["output_tokens"] for r in scored]),
            "mean_judge_tokens": mean_of([r["usage"].get("judge_input_tokens", 0)
                                          + r["usage"].get("judge_output_tokens", 0) for r in scored]),
        },
        "latency_s": {"mean": mean_of(latencies), "p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        "per_question": records,
    }


# --------------------------------------------------------------------------- commands


def _result_path(name: str, split: str) -> Path:
    return RESULTS_DIR / f"answers_{name}__{split}.json"


def _load(name: str, split: str) -> dict:
    path = _result_path(name, split)
    if not path.exists():
        sys.exit(f"No answer evaluation '{name}' for split '{split}'. Run it first.")
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_run(args) -> None:
    from app.agents import AgentConfig, ResearchAgent
    from app.core.services import build_services
    from app.llm import client_from_env

    questions = load_questions(args.split)[: args.limit or None]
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
        print(f"{args.name}: {len(questions)} questions, planner={'off' if args.no_planner else 'on'}, "
              f"generator={generator.model}, judge={judge.model if judge else 'none'}", flush=True)

        def progress(qid, record):
            if record["metrics"]:
                m = record["metrics"]
                print(f"  {qid:11} evidence {m['evidence_recall']:.2f}  cited {m.get('citation_coverage', 0) or 0:.2f}"
                      f"  correct {m.get('correctness', float('nan')):.2f}", flush=True)
            else:
                print(f"  {qid:11} ERROR {record['error'][:110]}", flush=True)

        result = evaluate_agent(agent, questions, judge, progress)
    finally:
        services.store.client.close()

    result.update(name=args.name, split=args.split, use_planner=not args.no_planner,
                  generator_model=generator.model, judge_model=judge.model if judge else None,
                  environment={"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "platform": platform.platform(), "python": sys.version.split()[0]})
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _result_path(args.name, args.split).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {_result_path(args.name, args.split)}  ({result['n_errors']} errors)")


def cmd_report(args) -> None:
    files = sorted(RESULTS_DIR.glob(f"answers_*__{args.split}.json"))
    if not files:
        sys.exit("No answer evaluations found for this split.")
    cell = lambda m, key: f"{m[key]['mean']:.2f}" if key in m else "-"
    rows = ["| Run | Qs | Planner | Evidence recall | Full coverage | Cited claims | Citation check | Correct | Faithful | Abstained | In tok | Out tok | p50 s |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for path in files:
        r = json.loads(path.read_text(encoding="utf-8"))
        m, u = r["metrics"], r["usage"]
        rows.append(
            f"| {r['name']} | {r['n_questions'] - r['n_errors']}/{r['n_questions']} | {'on' if r['use_planner'] else 'off'} "
            f"| {cell(m, 'evidence_recall')} | {cell(m, 'full_coverage')} | {cell(m, 'citation_coverage')} "
            f"| {cell(m, 'citation_precision')} | {cell(m, 'correctness')} | {cell(m, 'faithfulness')} "
            f"| {cell(m, 'abstained')} | {u['mean_input_tokens']:.0f} | {u['mean_output_tokens']:.0f} "
            f"| {r['latency_s']['p50']:.1f} |")
    text = f"Agent answer evaluation, split '{args.split}'\n\n" + "\n".join(rows) + "\n"
    print(text)
    (RESULTS_DIR / f"answers_summary_{args.split}.md").write_text(text, encoding="utf-8")


def cmd_compare(args) -> None:
    a, b = _load(args.a, args.split), _load(args.b, args.split)
    scored_a = {r["id"]: r for r in a["per_question"] if r["metrics"]}
    scored_b = {r["id"]: r for r in b["per_question"] if r["metrics"]}
    for label, keep in (("all questions", lambda r: True), ("comparison questions only", lambda r: r["type"] == "comparison")):
        ids = sorted(i for i in set(scored_a) & set(scored_b) if keep(scored_a[i]))
        print(f"{args.a} vs {args.b}: {label} ({len(ids)} shared)")
        for metric in ("evidence_recall", "full_coverage", "correctness", "faithfulness", "citation_precision"):
            both = [i for i in ids if metric in scored_a[i]["metrics"] and metric in scored_b[i]["metrics"]]
            if len(both) < 2:
                continue
            d = paired_difference([scored_a[i]["metrics"][metric] for i in both],
                                  [scored_b[i]["metrics"][metric] for i in both])
            verdict = "significant" if d["significant"] else "not significant"
            print(f"  {metric:19} {d['mean_diff']:+.3f}  95% CI [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]  {verdict}  (n={len(both)})")


def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluation.answers")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("name")
    p.add_argument("--split", default="test", choices=["dev", "test", "all"])
    p.add_argument("--no-planner", action="store_true")
    p.add_argument("--judge", action="store_true", help="grade answers with a second LLM")
    p.add_argument("--provider", default=None, help="generator provider (groq or gemini)")
    p.add_argument("--judge-provider", default=None)
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (smoke test)")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("--split", default="test", choices=["dev", "test", "all"])
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--split", default="test", choices=["dev", "test", "all"])
    p.set_defaults(func=cmd_compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()