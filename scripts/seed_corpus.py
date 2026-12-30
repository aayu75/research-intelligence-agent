"""Download the six demo papers (if missing) and ingest them into Qdrant.

Safe to run repeatedly: already downloaded PDFs are kept, and already indexed documents are
skipped by SHA-256 hash. Used by the Docker entrypoint and handy for local setup.

Usage: python scripts/seed_corpus.py [--dir data/raw]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow direct script invocation

PAPERS = {
    "beir_thakur_2021.pdf": "https://arxiv.org/pdf/2104.08663",
    "colbert_khattab_2020.pdf": "https://arxiv.org/pdf/2004.12832",
    "dpr_karpukhin_2020.pdf": "https://arxiv.org/pdf/2004.04906",
    "lost_in_middle_2023.pdf": "https://arxiv.org/pdf/2307.03172",
    "rag_lewis_2020.pdf": "https://arxiv.org/pdf/2005.11401",
    "self_rag_asai_2023.pdf": "https://arxiv.org/pdf/2310.11511",
}


def download_papers(raw_dir: Path) -> list[str]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    problems = []
    for name, url in PAPERS.items():
        target = raw_dir / name
        if target.exists() and target.stat().st_size > 10_000:
            continue
        try:
            print(f"downloading {name} ...", flush=True)
            with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
                response.raise_for_status()
                tmp = target.with_suffix(".part")
                with tmp.open("wb") as handle:
                    for chunk in response.iter_bytes(1 << 16):
                        handle.write(chunk)
                tmp.replace(target)
        except Exception as exc:  # keep going: the app still works with whatever is available
            problems.append(f"{name}: {exc}")
            print(f"  warning: could not download {name}: {exc}", file=sys.stderr)
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(prog="scripts/seed_corpus.py")
    parser.add_argument("--dir", default="data/raw")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    raw_dir = Path(args.dir)
    download_papers(raw_dir)

    try:
        from app.core.services import build_services
        services = build_services(with_reranker=False)
    except Exception as exc:
        print(f"warning: could not initialise services for seeding: {exc}", file=sys.stderr)
        return
    try:
        for result in services.pipeline.ingest_directory(raw_dir):
            detail = result.error or f"{result.pages} pages, {result.chunks} chunks"
            print(f"[{result.status:9}] {result.document_name}  ({detail})", flush=True)
        print(f"indexed documents: {len(services.store.list_documents())}, chunks: {services.store.count()}")
    finally:
        services.store.client.close()


if __name__ == "__main__":
    main()
