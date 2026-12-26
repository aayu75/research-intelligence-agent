from app.core.config import get_settings
from app.retrieval import FastEmbedDense, FastEmbedReranker, FastEmbedSparse

s = get_settings()

dense = FastEmbedDense(s.dense_model, cache_dir=s.model_cache_dir)
print("dense dimension:", dense.dimension, "| query vector length:", len(dense.embed_query("hello")))

sparse = FastEmbedSparse(s.sparse_model, cache_dir=s.model_cache_dir)
sv = sparse.embed_query("reciprocal rank fusion")
print("sparse non-zero terms:", len(sv.indices))

reranker = FastEmbedReranker(s.reranker_model, cache_dir=s.model_cache_dir)
good, bad = reranker.score(
    "What is the capital of France?",
    ["Paris is the capital and largest city of France.", "Bananas are rich in potassium."],
)
print("rerank scores:", round(good, 3), round(bad, 3))
assert good > bad, "reranker should prefer the relevant passage"
print("models ok")