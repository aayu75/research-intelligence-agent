"""Usage: python -m app.ingestion paper.pdf [--json]"""
import logging
import sys

from .parser import parse_pdf

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

if len(sys.argv) < 2:
    sys.exit(__doc__)

doc = parse_pdf(sys.argv[1])
if "--json" in sys.argv:
    print(doc.model_dump_json(indent=2))
else:
    print(f"{doc.document_name}  id={doc.document_id[:12]}  pages={doc.total_pages}")
    print(f"title: {doc.detected_title or doc.metadata.title}")
    for s in doc.sections:
        print(f"  {'  ' * (s.level - 1)}{s.title}  [p{s.page_start}-{s.page_end}] {s.canonical or ''}")
    print(doc.statistics.model_dump())
    for w in doc.warnings:
        print("WARNING:", w)