"""Run retrieval experiments against the golden set.

  python -m evaluation.run baseline-index            build the fixed-size-chunk baseline index
  python -m evaluation.run run section_hybrid        run one configuration
  python -m evaluation.run run-all                   run every configuration
  python -m evaluation.run report                    table of all finished runs
  python -m evaluation.run compare A B               paired comparison with confidence interval

Use --split dev while tuning. Run --split test once, at the end, for the numbers you report.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.ingestion.chunk_models import Chunk

from .metrics import (
    METRIC_NAMES,
    count_matching,
    matches,
    paired_difference,
    percentile,
    question_metrics,
    summarize,
)

GOLDEN_PATH = Path("evaluation/golden_set.json")
RESULTS_DIR = Path("evaluation/results")
BASELINE_COLLECTION = "baseline_fixed"


@dataclass(frozen=True)
class RunConfig:
    name: str
    collection: str  # "main" = section-aware index, "baseline" = fixed-size index
    mode: str  # dense | sparse | hybrid
    rerank: bool
    candidates: int  # passages fetched before reranking (and the final depth without it)
    description: str
    per_doc: int = 0  # > 0: take this many passages from EACH document (balanced retrieval)


CONFIGS = [
    RunConfig("fixed_dense", "baseline", "dense", False, 10, "fixed-size chunks, dense only"),
    RunConfig("fixed_hybrid", "baseline", "hybrid", False, 10, "fixed-size chunks, hybrid"),
    RunConfig("section_dense", "main", "dense", False, 10, "section-aware chunks, dense only"),
    RunConfig("section_sparse", "main", "sparse", False, 10, "section-aware chunks, BM25 only"),
    RunConfig("section_hybrid", "main", "hybrid", False, 10, "section-aware chunks, hybrid (RRF)"),
    RunConfig("hybrid_rerank_c10", "main", "hybrid", True, 10, "hybrid + reranker, 10 candidates"),
    RunConfig("hybrid_rerank_c20", "main", "hybrid", True, 20, "hybrid + reranker, 20 candidates"),
    RunConfig("hybrid_rerank_c30", "main", "hybrid", True, 30, "hybrid + reranker, 30 candidates"),
    RunConfig("hybrid_rerank_c50", "main", "hybrid", True, 50, "hybrid + reranker, 50 candidates"),
    RunConfig("balanced_rerank_p2", "main", "hybrid", True, 0, "per-document top 2 + reranker", per_doc=2),
    RunConfig("balanced_rerank_p3", "main", "hybrid", True, 0, "per-document top 3 + reranker", per_doc=3),
]
CONFIG_BY_NAME = {c.name: c for c in CONFIGS}


# --------------------------------------------------------------------------- data


def load_questions(split: str, path: Path = GOLDEN_PATH) -> list[dict]:
    questions = json.loads(path.read_text(encoding="utf-8"))["questions"]
    return questions if split == "all" else [q for q in questions if q["split"] == split]


def load_corpus(client, collection: str) -> list[Chunk]:
    """Every chunk of a collection (needed to know how many relevant chunks exist)."""
    chunks, offset = [], None
    while True:
        points, offset = client.scroll(
            collection, limit=256, offset=offset, with_payload=True, with_vectors=False
        )
        chunks += [Chunk.model_validate(p.payload) for p in points]
        if offset is None:
            return chunks


# --------------------------------------------------------------------------- evaluation


def evaluate(retriever, questions: list[dict], corpus: list[Chunk], config: RunConfig,
             warmup: bool = True) -> dict:
    """Run every question through the retriever and score the results."""
    if config.rerank and retriever.reranker is None:
        raise ValueError(f"{config.name} needs a reranker")
    if config.per_doc:
        def run_search(text):
            return retriever.search_balanced(text, per_doc=config.per_doc, top_k=10,
                                             mode=config.mode, rerank=config.rerank)
    else:
        def run_search(text):
            return retriever.search(text, top_k=10, candidates=config.candidates,
                                    mode=config.mode, rerank=config.rerank)
    if warmup:  # the first call loads lazy resources and would distort latency
        run_search("warm up")

    records = []
    for q in questions:
        reachable = [item for item in q["evidence"] if count_matching(item, corpus) > 0]
        result = run_search(q["question"])
        ranked = [r.chunk for r in result.results]
        record = {
            "id": q["id"], "type": q["type"],
            "unreachable_items": len(q["evidence"]) - len(reachable),
            "latency_ms": result.timings_ms, "metrics": None,
            "retrieved": [
                {"chunk_id": r.chunk.chunk_id, "section": r.chunk.section,
                 "pages": [r.chunk.page_start, r.chunk.page_end], "score": round(r.score, 5),
                 "rerank_score": None if r.rerank_score is None else round(r.rerank_score, 3),
                 "relevant": any(matches(item, r.chunk) for item in reachable)}
                for r in result.results
            ],
        }
        if reachable:
            relevant_in_corpus = sum(any(matches(i, c) for i in reachable) for c in corpus)
            record["metrics"] = question_metrics(reachable, ranked, relevant_in_corpus)
        records.append(record)

    scored = [r for r in records if r["metrics"]]
    types = sorted({r["type"] for r in scored})
    stages = ("embed", "search", "rerank", "total")
    return {
        "config": asdict(config),
        "n_questions": len(records),
        "n_scored": len(scored),
        "unreachable": {
            "items": sum(r["unreachable_items"] for r in records),
            "questions_excluded": len(records) - len(scored),
        },
        "corpus_chunks": len(corpus),
        "metrics": {m: summarize([r["metrics"][m] for r in scored]) for m in METRIC_NAMES},
        "by_type": {
            t: {"n": sum(r["type"] == t for r in scored),
                "recall@5": sum(r["metrics"]["recall@5"] for r in scored if r["type"] == t)
                / sum(r["type"] == t for r in scored)}
            for t in types
        },
        "latency_ms": {
            s: {"mean": sum(r["latency_ms"][s] for r in records) / len(records),
                "p50": percentile([r["latency_ms"][s] for r in records], 50),
                "p95": percentile([r["latency_ms"][s] for r in records], 95)}
            for s in stages
        },
        "per_question": records,
    }


def environment(settings) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip() or None
    except Exception:
        commit = None
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit, "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0], "dense_model": settings.dense_model,
        "sparse_model": settings.sparse_model, "reranker_model": settings.reranker_model,
    }


# --------------------------------------------------------------------------- commands


def _components(need_reranker: bool):
    from app.core.config import get_settings
    from app.database.qdrant_store import create_client
    from app.retrieval.embeddings import FastEmbedDense, FastEmbedSparse
    from app.retrieval.reranker import FastEmbedReranker

    settings = get_settings()
    cache = settings.model_cache_dir
    dense = FastEmbedDense(settings.dense_model, cache_dir=cache)
    sparse = FastEmbedSparse(settings.sparse_model, cache_dir=cache)
    reranker = FastEmbedReranker(settings.reranker_model, cache_dir=cache) if need_reranker else None
    return settings, create_client(settings), dense, sparse, reranker


def _run_configs(configs: list[RunConfig], split: str) -> None:
    from app.database.qdrant_store import QdrantStore
    from app.retrieval.retriever import HybridRetriever

    questions = load_questions(split)
    settings, client, dense, sparse, reranker = _components(any(c.rerank for c in configs))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    corpora: dict[str, list[Chunk]] = {}

    for config in configs:
        collection = settings.collection if config.collection == "main" else BASELINE_COLLECTION
        if not client.collection_exists(collection):
            sys.exit(f"Collection '{collection}' not found. For the baseline run: "
                     "python -m evaluation.run baseline-index")
        corpora.setdefault(collection, load_corpus(client, collection))
        retriever = HybridRetriever(QdrantStore(client, collection, dense.dimension), dense, sparse, reranker)
        print(f"[{config.name}] {len(questions)} questions on '{collection}' ...", flush=True)
        result = evaluate(retriever, questions, corpora[collection], config)
        result.update(split=split, environment=environment(settings))
        (RESULTS_DIR / f"{config.name}__{split}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        m = result["metrics"]
        print(f"    recall@5 {m['recall@5']['mean']:.3f}  mrr@10 {m['mrr@10']['mean']:.3f}  "
              f"ndcg@10 {m['ndcg@10']['mean']:.3f}  p50 {result['latency_ms']['total']['p50']:.0f} ms  "
              f"(unreachable evidence items: {result['unreachable']['items']})")


def cmd_baseline_index(args) -> None:
    from app.database.qdrant_store import QdrantStore

    from .baseline import index_fixed_chunks

    settings, client, dense, sparse, _ = _components(False)
    store = QdrantStore(client, BASELINE_COLLECTION, dense.dimension)
    counts = index_fixed_chunks(store, dense, sparse, sorted(Path(args.raw).glob("*.pdf")))
    for name, n in counts.items():
        print(f"{n:4} chunks  {name}")
    print(f"baseline collection '{BASELINE_COLLECTION}': {store.count()} chunks")


def cmd_run(args) -> None:
    unknown = [n for n in args.names if n not in CONFIG_BY_NAME]
    if unknown:
        sys.exit(f"Unknown config {unknown}. Choose from: {', '.join(CONFIG_BY_NAME)}")
    _run_configs([CONFIG_BY_NAME[n] for n in args.names], args.split)


def cmd_run_all(args) -> None:
    _run_configs(CONFIGS, args.split)


def _load_result(name: str, split: str) -> dict:
    path = RESULTS_DIR / f"{name}__{split}.json"
    if not path.exists():
        sys.exit(f"No result for '{name}' on split '{split}'. Run it first.")
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_report(args) -> None:
    rows = ["| Config | Recall@1 | Recall@5 (95% CI) | Recall@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms |",
            "|---|---|---|---|---|---|---|---|"]
    for config in CONFIGS:
        if not (RESULTS_DIR / f"{config.name}__{args.split}.json").exists():
            continue
        r = _load_result(config.name, args.split)
        m, lat = r["metrics"], r["latency_ms"]["total"]
        r5 = m["recall@5"]
        rows.append(
            f"| {config.name} | {m['recall@1']['mean']:.3f} | {r5['mean']:.3f} "
            f"[{r5['ci_lo']:.2f}, {r5['ci_hi']:.2f}] | {m['recall@10']['mean']:.3f} | "
            f"{m['mrr@10']['mean']:.3f} | {m['ndcg@10']['mean']:.3f} | {lat['p50']:.0f} | {lat['p95']:.0f} |")
    table = "\n".join(rows)
    first = next(iter(sorted(RESULTS_DIR.glob(f"*__{args.split}.json"))), None)
    n = json.loads(first.read_text(encoding="utf-8"))["n_questions"] if first else 0
    text = f"Retrieval results, split '{args.split}' ({n} questions)\n\n{table}\n"
    print(text)
    (RESULTS_DIR / f"summary_{args.split}.md").write_text(text, encoding="utf-8")


def cmd_compare(args) -> None:
    a, b = _load_result(args.a, args.split), _load_result(args.b, args.split)
    scored_a = {r["id"]: r["metrics"] for r in a["per_question"] if r["metrics"]}
    scored_b = {r["id"]: r["metrics"] for r in b["per_question"] if r["metrics"]}
    ids = sorted(set(scored_a) & set(scored_b))
    print(f"{args.a}  vs  {args.b}   ({len(ids)} shared questions, split '{args.split}')")
    for metric in args.metric or ["recall@5", "mrr@10", "ndcg@10"]:
        d = paired_difference([scored_a[i][metric] for i in ids], [scored_b[i][metric] for i in ids])
        verdict = "significant" if d["significant"] else "not significant"
        print(f"  {metric:10} {d['mean_diff']:+.3f}  95% CI [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]  {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluation.run")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("baseline-index")
    p.add_argument("--raw", default="data/raw")
    p.set_defaults(func=cmd_baseline_index)

    p = sub.add_parser("run")
    p.add_argument("names", nargs="+")
    p.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("run-all")
    p.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    p.set_defaults(func=cmd_run_all)

    p = sub.add_parser("report")
    p.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    p.add_argument("--metric", action="append")
    p.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()