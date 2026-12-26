"""List the questions a configuration misses evidence for, with what it retrieved instead.

Usage:  python show_failures.py hybrid_rerank_c20 [dev|test]
"""
import json
import sys
from pathlib import Path

DOCS = {  # chunk ids start with the first 12 characters of the file hash
    "1925755aeb62": "BEIR", "2e487d9b96e3": "ColBERT", "3e67fc1a9977": "DPR",
    "653b29619eae": "LostMiddle", "23e3249e9a1e": "RAG", "d9eaa1398aba": "SelfRAG",
}

name = sys.argv[1]
split = sys.argv[2] if len(sys.argv) > 2 else "dev"
result = json.loads(Path(f"evaluation/results/{name}__{split}.json").read_text(encoding="utf-8"))
golden = json.loads(Path("evaluation/golden_set.json").read_text(encoding="utf-8"))["questions"]
questions = {q["id"]: q for q in golden}

misses = [r for r in result["per_question"] if r["metrics"] and r["metrics"]["recall@10"] < 1.0]
print(f"{name} on {split}: {len(misses)} of {result['n_scored']} questions miss some evidence in the top 10\n")
for r in misses:
    q = questions[r["id"]]
    print(f"{r['id']} [{r['type']}] recall@10={r['metrics']['recall@10']:.2f}  {q['question']}")
    for item in q["evidence"]:
        print(f"    needs: {item['document']} p{item['pages'][0]}-{item['pages'][1]} {item['must_contain']}")
    for rank, hit in enumerate(r["retrieved"][:3], 1):
        doc = DOCS.get(hit["chunk_id"][:12], hit["chunk_id"][:12])
        mark = "OK" if hit["relevant"] else "--"
        print(f"    #{rank} {mark} {doc} p{hit['pages'][0]}-{hit['pages'][1]}  {hit['section']}")
    print()