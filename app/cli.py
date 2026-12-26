"""Command line: ingest PDFs, search them, list what is indexed.

  python -m app.cli ingest data\raw            (a folder or a single PDF)
  python -m app.cli search "What are the limitations?" --top-k 5
  python -m app.cli list
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from app.core.services import build_services


def _ingest(args) -> None:
    services = build_services(with_reranker=False)
    target = Path(args.path)
    results = (
        services.pipeline.ingest_directory(target, force=args.force)
        if target.is_dir()
        else [services.pipeline.ingest_pdf(target, force=args.force)]
    )
    for r in results:
        detail = r.error or f"{r.pages} pages, {r.chunks} chunks"
        print(f"[{r.status:9}] {r.document_name}  ({detail})")
        for w in r.warnings:
            print(f"            warning: {w}")


def _search(args) -> None:
    services = build_services(with_reranker=not args.no_rerank)
    result = services.retriever.search(
        args.query, top_k=args.top_k, mode=args.mode, rerank=not args.no_rerank,
        sections=args.section or None, document_ids=args.document or None,
    )
    print(f"mode={result.mode} reranked={result.reranked} timings_ms={result.timings_ms}\n")
    for rank, r in enumerate(result.results, 1):
        c = r.chunk
        pages = f"p{c.page_start}" if c.page_start == c.page_end else f"p{c.page_start}-{c.page_end}"
        score = f"rerank={r.rerank_score:.3f}" if r.rerank_score is not None else f"score={r.score:.4f}"
        print(f"{rank}. [{c.document_name} {pages}] {' > '.join(c.section_path) or '(no section)'}  {score}")
        print(f"   {c.text[:220].replace(chr(10), ' ')}...\n")


def _list(args) -> None:
    services = build_services(with_reranker=False)
    for d in services.store.list_documents():
        print(f"{d['document_id'][:12]}  {d['chunks']:4} chunks  {d['document_name']}  {d['document_title'] or ''}")
    print(f"total chunks: {services.store.count()}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="app.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index a PDF or a folder of PDFs")
    p.add_argument("path")
    p.add_argument("--force", action="store_true", help="re-index even if already indexed")
    p.set_defaults(func=_ingest)

    p = sub.add_parser("search", help="search the indexed papers")
    p.add_argument("query")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--mode", choices=["hybrid", "dense", "sparse"], default="hybrid")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--section", action="append", help="canonical section, e.g. methods (repeatable)")
    p.add_argument("--document", action="append", help="document_id filter (repeatable)")
    p.set_defaults(func=_search)

    p = sub.add_parser("list", help="show indexed documents")
    p.set_defaults(func=_list)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()