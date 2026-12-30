"""Export every indexed chunk (with page numbers and section labels) to a JSONL file.

Usage (PowerShell, from the project root):
    $env:QDRANT_PATH = "data\qdrant"
    python export_chunks.py
"""
import json
from pathlib import Path

from app.core.config import get_settings
from app.database.qdrant_store import create_client

settings = get_settings()
client = create_client(settings)

out_path = Path("data/processed/chunks.jsonl")
out_path.parent.mkdir(parents=True, exist_ok=True)

count = 0
offset = None
with out_path.open("w", encoding="utf-8") as out:
    while True:
        points, offset = client.scroll(
            settings.collection, limit=256, offset=offset, with_payload=True, with_vectors=False
        )
        for point in points:
            out.write(json.dumps(point.payload, ensure_ascii=False) + "\n")
            count += 1
        if offset is None:
            break

print(f"exported {count} chunks to {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")