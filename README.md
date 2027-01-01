# Research Intelligence Agent

A local RAG system for asking questions about a library of research papers (PDFs).
PDFs are parsed, sectioned, chunked and indexed in Qdrant with dense + sparse vectors;
a LangGraph agent answers questions with numbered citations grounded in the papers,
including multi-paper comparison questions.

The indexed corpus is 6 ML/NLP papers (DPR, ColBERT, RAG, BEIR, Lost in the Middle, Self-RAG).

**Live demo:** https://research-intelligence-agent-vcss.onrender.com — free Render tier, so the
first visit after inactivity may take ~30–60 s to wake up.

## How it works

```
PDF -> parse -> clean -> detect sections -> chunk -> embed (dense BGE + BM25 sparse) -> Qdrant
                                                                                          |
question [+ history] -> rewrite -> [planner] -> hybrid search -> passage budget -> answer -> verify
```

- **Ingestion** (`app/ingestion/`): PyMuPDF text extraction, section detection and canonical
  section names (abstract, introduction, methods, results, ...), section-aware chunking,
  SHA-256 deduplication.
- **Retrieval** (`app/retrieval/`, `app/database/`): Qdrant hybrid search (dense
  `BAAI/bge-small-en-v1.5` + sparse `Qdrant/bm25`), optional cross-encoder reranking
  (`Xenova/ms-marco-MiniLM-L-6-v2`), all run locally via FastEmbed (ONNX).
- **Agent** (`app/agents/pipeline.py`): LangGraph graph `rewrite -> plan -> retrieve -> answer -> verify`.
  The planner can split comparison questions into one sub-query per paper; the verifier
  checks citations in code and retries once with feedback when citations are missing/invalid.
- **Context management** (`app/agents/context.py`): bounded, budgeted prompts — the newest
  conversation turns that fit a turn/token budget are kept, follow-up questions are rewritten
  into standalone queries using that history, retrieved passages are trimmed to a token budget
  (drop lowest-ranked first, truncate if a single passage is too big), and the planner's
  document listing is capped. Trimming stats are returned on every answer in `result.context`.
- **LLM access** (`app/llm/client.py`): any OpenAI-compatible endpoint (Groq default, Gemini
  or custom base URL), disk-cached responses, automatic retry with backoff on 429/5xx.

## Setup

Requires Python 3.10+.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env   # then fill in GROQ_API_KEY / GOOGLE_API_KEY
```

Qdrant runs embedded by default (`QDRANT_PATH=data\qdrant`); `docker compose up -d`
works too if `QDRANT_PATH` is unset.

## Usage

```powershell
python -m app.cli ingest data\raw                 # index PDFs (or a single PDF)
python -m app.cli list                            # indexed documents
python -m app.cli search "What are the limitations?" --top-k 5
python -m app.ask "How is the retriever trained?"
python -m app.ask "How do DPR and ColBERT stay efficient?"   # comparison question
python -m app.ask "..." --no-planner              # skip the planner step
python -m app.ask --chat                          # multi-turn chat (history-aware follow-ups)
```

Context knobs live in `AgentConfig`: `max_history_turns`, `history_token_budget`,
`passage_token_budget`, `max_library_docs`, and `use_rewrite` (toggle follow-up rewriting).
Token counts use a ~4 chars/token estimate, consistent with the chunker.

## Web app & deployment

A FastAPI web app (`app/api.py` + `app/static/index.html`) exposes the pipeline with a chat UI:
ask questions, see the answer with citations and sources, upload PDFs, delete papers.

```powershell
uvicorn app.api:app --host 127.0.0.1 --port 8000     # open http://127.0.0.1:8000
python scripts/seed_corpus.py                         # download + index the 6 demo papers
```

Endpoints: `GET /api/health`, `GET /api/documents`, `POST /api/ask`
(`{"question": ..., "history": [...]}`), `POST /api/upload` (multipart `file`), `DELETE /api/documents/{id}`.
Environment: `ALLOW_UPLOADS=0` disables uploads/deletes for a read-only demo, `MAX_UPLOAD_MB=20`,
`USE_PLANNER=1` enables the planner (off by default in the API since plain retrieval scored better).

Docker image (prebuilt 6-paper index in `deploy/qdrant_seed/` + embedding models cached at
build time; listens on `$PORT`, default 7860):

```powershell
docker build -t research-agent .
docker run -p 7860:7860 -e GROQ_API_KEY=... research-agent
```

### Render (free web service)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/aayu75/research-intelligence-agent)

`render.yaml` defines a free Docker web service using the repo's `Dockerfile` and health check
`/api/health`. Click the button (or Render dashboard → New → Blueprint → connect this GitHub
repo) and set `GROQ_API_KEY` (required) and optionally `GOOGLE_API_KEY` when prompted.
Notes for the free tier: the service sleeps after inactivity (cold start reloads the baked-in
models/index), uploads and deletions are ephemeral (reset on redeploy/restart), and 512 MB RAM
is tight and everything runs single-worker.

### Streamlit Community Cloud

`streamlit_app.py` is a native Streamlit frontend over the same pipeline (chat with history,
citations/sources, PDF upload/delete). It copies the prebuilt index from `deploy/qdrant_seed/`
to a writable temp directory and downloads the embedding models on first boot.

```powershell
streamlit run streamlit_app.py        # local
```

Deploy free from the public GitHub repo:
1. Go to **share.streamlit.io** → **Create app** → **Deploy from GitHub**.
2. Repository `aayu75/research-intelligence-agent`, branch `main`, main file `streamlit_app.py`.
3. **Advanced settings → Secrets**:
   ```toml
   GROQ_API_KEY = "gsk_..."
   GOOGLE_API_KEY = "..."   # optional
   ```
4. Deploy. First boot takes ~1–2 minutes (pip install + ONNX model download); uploads and
   deletes are ephemeral in the container.

Hugging Face Spaces: `deploy/hf_space_README.md` is ready, but as of now HF requires a PRO
subscription to host Docker Spaces on free CPU; Render and Streamlit Cloud are the free paths.

## Evaluation

Three golden-set evaluations live in `evaluation/`:

- `evaluation/run.py` — retrieval experiments (dev 29 questions, test 27 questions).
- `evaluation/answers.py` — end-to-end agent answers: evidence recall, code-checked
  citations, and an LLM judge (`evaluation/results/answers_*`).
- `evaluation/multiturn.py` — multi-turn follow-ups asked with conversation history vs cold
  (no history), measuring whether history + query rewriting help (`evaluation/results/multiturn__test.json`).

Golden set: `evaluation/golden_set.json` (dev/test split, typed questions with reference
answers and evidence spans). Use `--split dev` while tuning and `--split test` once for
reported numbers.

```powershell
python -m evaluation.run run-all --split dev
python -m evaluation.run run-all --split test
python -m evaluation.run report
python -m evaluation.run compare section_hybrid hybrid_rerank_c20 --split test

python -m evaluation.answers run agent_planner --split dev --judge
python -m evaluation.answers run agent_plain --split dev --judge --no-planner
python -m evaluation.answers report --split test
python -m evaluation.answers compare agent_plain agent_planner --split test

python -m evaluation.multiturn run --judge --no-planner
```

### Retrieval results

Dev split (29 questions):

| Config | Recall@1 | Recall@5 (95% CI) | Recall@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| fixed_dense | 0.231 | 0.436 [0.26, 0.62] | 0.513 | 0.378 | 0.365 | 15 | 19 |
| fixed_hybrid | 0.231 | 0.590 [0.40, 0.77] | 0.667 | 0.426 | 0.438 | 42 | 66 |
| section_dense | 0.310 | 0.563 [0.39, 0.72] | 0.649 | 0.451 | 0.454 | 14 | 18 |
| section_sparse | 0.241 | 0.701 [0.52, 0.86] | 0.816 | 0.429 | 0.505 | 15 | 27 |
| section_hybrid | 0.276 | 0.649 [0.48, 0.81] | 0.799 | 0.452 | 0.510 | 33 | 44 |
| hybrid_rerank_c10 | 0.408 | 0.753 [0.60, 0.90] | 0.799 | 0.568 | 0.551 | 1496 | 1948 |
| hybrid_rerank_c20 | 0.397 | 0.736 [0.57, 0.88] | 0.925 | 0.587 | 0.613 | 3538 | 4868 |
| hybrid_rerank_c30 | 0.397 | 0.701 [0.53, 0.84] | 0.839 | 0.568 | 0.577 | 5501 | 6805 |
| hybrid_rerank_c50 | 0.397 | 0.701 [0.53, 0.84] | 0.787 | 0.564 | 0.560 | 9058 | 11553 |
| balanced_rerank_p2 | 0.397 | 0.580 [0.41, 0.75] | 0.580 | 0.497 | 0.455 | 2102 | 3003 |
| balanced_rerank_p3 | 0.431 | 0.638 [0.47, 0.79] | 0.649 | 0.534 | 0.516 | 3353 | 4013 |

Test split (27 questions):

| Config | Recall@1 | Recall@5 (95% CI) | Recall@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| fixed_dense | 0.217 | 0.587 [0.39, 0.78] | 0.717 | 0.384 | 0.416 | 15 | 25 |
| fixed_hybrid | 0.478 | 0.783 [0.61, 0.93] | 0.870 | 0.625 | 0.634 | 45 | 63 |
| section_dense | 0.296 | 0.605 [0.42, 0.78] | 0.679 | 0.432 | 0.461 | 15 | 23 |
| section_sparse | 0.333 | 0.778 [0.59, 0.93] | 0.833 | 0.527 | 0.598 | 15 | 19 |
| section_hybrid | **0.519** | 0.778 [0.59, 0.93] | 0.883 | 0.618 | **0.672** | 30 | 42 |
| hybrid_rerank_c10 | 0.389 | 0.809 [0.67, 0.93] | 0.883 | 0.588 | 0.625 | 1584 | 2247 |
| hybrid_rerank_c20 | 0.370 | 0.790 [0.65, 0.93] | 0.864 | 0.572 | 0.610 | 3384 | 4054 |
| hybrid_rerank_c30 | 0.370 | 0.784 [0.63, 0.91] | 0.895 | 0.565 | 0.622 | 5164 | 6722 |
| hybrid_rerank_c50 | 0.370 | 0.765 [0.60, 0.91] | 0.895 | 0.555 | 0.616 | 9271 | 11495 |
| balanced_rerank_p2 | 0.333 | 0.716 [0.54, 0.88] | 0.716 | 0.506 | 0.542 | 2143 | 2575 |
| balanced_rerank_p3 | 0.333 | 0.704 [0.52, 0.85] | 0.753 | 0.487 | 0.548 | 3182 | 3879 |

Key points:

- Section-aware chunks beat fixed-size chunks; hybrid (dense + BM25) beats dense alone.
- On the test split, `section_hybrid` has the best nDCG@10 (0.672) and Recall@1 (0.519) at ~30 ms p50 — the slow cross-encoder reranker (~1.5–9 s) does not improve ranking over it. On dev the reranker does best (nDCG 0.613 for c20 vs 0.510 for section_hybrid), so the reranker helps on the split it was tuned on but not on test.
- Balanced per-document retrieval (designed for comparison questions) guarantees every paper a place in the pool but scores lower on this golden set than plain hybrid/rerank.

### End-to-end agent results

Generator `openai/gpt-oss-20b` (Groq), judge `gemini-3.5-flash-lite`. Each split was run with planner on (`agent_planner`) and off (`agent_plain`). 0 errors on all four runs.

Test split (27 questions):

| Run | Planner | Evidence recall | Full coverage | Citation coverage | Citation precision | Judge correctness | Judge faithfulness | Abstained | In / out tokens |
|---|---|---|---|---|---|---|---|---|---|
| agent_plain | off | **0.78** | **0.78** | 0.69 | 0.79 | **0.94** | 0.91 | 0.00 | 1870 / 171 |
| agent_planner | on | 0.62 | 0.59 | 0.68 | **0.84** | 0.87 | 0.91 | 0.04 | 2667 / 344 |

Dev split (29 questions):

| Run | Planner | Evidence recall | Full coverage | Citation coverage | Citation precision | Judge correctness | Judge faithfulness | Abstained | In / out tokens |
|---|---|---|---|---|---|---|---|---|---|
| agent_plain | off | **0.65** | **0.62** | 0.61 | **0.76** | **0.90** | **0.98** | 0.03 | 1913 / 179 |
| agent_planner | on | 0.51 | 0.48 | **0.73** | 0.69 | 0.81 | 0.93 | 0.10 | 2727 / 320 |

Key points:

- **The planner hurts overall.** On test, `agent_plain` beats `agent_planner` significantly on evidence recall (+0.154, 95% CI [+0.012, +0.321]) and full coverage (+0.185, [+0.037, +0.333]); on dev the same direction is not significant (+0.144, [−0.029, +0.316]). Judge correctness/faithfulness differences are not significant on either split.
- **Why:** the planner over-triggers — it labels 13/24 single-paper dev questions (14/23 on test) as "comparison", spreading retrieval across all papers and diluting the relevant passages. On the true comparison questions (5 dev / 4 test) results are mixed and too few to conclude anything.
- **Citation check** is deterministic code (`app/agents/citations.py`): coverage = fraction of answer sentences with citations; precision = fraction of cited claims whose cited passage supports them. Both hover around 0.7–0.8; about 3–10% of questions are abstentions with the planner on.
- **Latency:** reported `latency_s` in the `answers_*.json` files comes from cached generator runs and is not meaningful. In an uncached sample of 4 test questions, `agent_plain` took p50 12.5 s (mean 9.7 s) and `agent_planner` p50 19.6 s (mean 19.2 s) end-to-end on the Groq free tier; retrieval itself is <0.3 s.
- **Judge caveat:** correctness and faithfulness come from an LLM judge, not ground truth. A manual check of ~11 test-set judge `reason` fields found most aligned, but some flawed: e.g. one misreads the answer as claiming decoder-only models lack a U-shaped curve, another penalizes faithfulness for details that were not in the reference (correctness, not faithfulness), and another conflates missing reference facts with unsupported claims. Treat judge scores as a soft signal; the deterministic evidence-recall and citation-check numbers are the primary metrics. Comparison-question slices have only 4–5 questions, so per-type results should not be over-interpreted.

### Multi-turn follow-up results

`evaluation/multiturn_set.json`: 8 two-turn conversations; the follow-up uses pronouns/ellipsis
("its", "the authors", "there") and reuses the reference answer and evidence of a golden question.
Generator `openai/gpt-oss-20b`, judge `gemini-3.5-flash-lite`, planner off.

| Mode | Qs | Evidence recall | Full coverage | Citation precision | Judge correctness | Judge faithfulness | Rewrites changed |
|---|---|---|---|---|---|---|---|
| with history | 8 | 0.94 | 0.88 | 0.71 | 1.00 | 1.00 | 8 / 8 |
| cold (no history) | 8 | 0.94 | 0.88 | 0.88 | 1.00 | 1.00 | 0 |

Key points:

- **Follow-up rewriting works:** all 8/8 follow-ups were rewritten into accurate standalone queries
  (e.g. "What about its efficiency?" after a BEIR question → "What about the efficiency of ranking
  fusion in BEIR?").
- **But it did not change end metrics on this set:** the follow-ups still contained enough topic
  keywords for cold retrieval to find the same evidence, so history vs cold was tied on evidence
  recall/correctness/faithfulness, and citation precision was slightly lower with history (0.71 vs
  0.88, n.s.). An honest negative result — the evaluation set needs harder, pronoun-only follow-ups
  (e.g. "What about it?") to show the benefit. n=8 is small and judge-scored.

## Limitations / next steps

- Fix the planner prompt (only split when ≥2 papers are explicitly involved) and re-tune on dev before re-running test; otherwise default to `--no-planner`.
- Add more comparison questions to the golden set (currently 4–5 per split).
- Make multi-turn follow-ups genuinely ambiguous without history (pronoun-only) to measure the history benefit.
- Judge prompt was tightened once (correctness vs reference only, faithfulness vs passages only); a second judge model or human labels would make judge numbers more trustworthy.
- Groq's free tier caps `gpt-oss-20b` at 100 requests/day; cached responses make reruns cheap.
- Embedded Qdrant is single-process; for a multi-user deployment run Qdrant in server mode (`QDRANT_URL`).

## Tests

```powershell
python -m pytest
```
