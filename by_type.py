"""Recall per question type for several configurations.

Usage:  python by_type.py dev hybrid_rerank_c20 balanced_rerank_p3 section_hybrid
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

split, names = sys.argv[1], sys.argv[2:]
types = ["factual", "methodology", "results", "limitations", "comparison"]

for metric in ("recall@5", "recall@10"):
    print(f"\n{metric} by question type (split '{split}')")
    print(f"{'config':22}" + "".join(f"{t:>16}" for t in types))
    for name in names:
        result = json.loads(Path(f"evaluation/results/{name}__{split}.json").read_text(encoding="utf-8"))
        groups = defaultdict(list)
        for q in result["per_question"]:
            if q["metrics"]:
                groups[q["type"]].append(q["metrics"][metric])
        cells = [f"{sum(groups[t]) / len(groups[t]):.2f} (n={len(groups[t])})" if groups[t] else "-" for t in types]
        print(f"{name:22}" + "".join(f"{c:>16}" for c in cells))