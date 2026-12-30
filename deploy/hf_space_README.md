---
title: Research Intelligence Agent
emoji: 📚
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Research Intelligence Agent

RAG demo: ask questions over a small library of research papers, with grounded citations.
Upload PDFs from the UI to add papers to the in-memory library for this Space.

## Secrets to set in the Space settings

- `GROQ_API_KEY` — required (generator, default `openai/gpt-oss-20b`)
- `GOOGLE_API_KEY` — optional (Gemini judge / alternate provider)
- `ALLOW_UPLOADS` — set to `0` for a read-only Q&A demo
- `MAX_UPLOAD_MB` — upload size limit (default 20)

Source code and full evaluation results: https://github.com/aayu75/research-intelligence-agent
