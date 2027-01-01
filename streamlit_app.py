"""Streamlit Community Cloud entrypoint for the Research Intelligence Agent.

Run locally:
    streamlit run streamlit_app.py

Deploy on share.streamlit.io: pick this repo and `streamlit_app.py` as the main file, then add
GROQ_API_KEY (and optionally GOOGLE_API_KEY) under the app's Secrets:
    GROQ_API_KEY = "gsk_..."
    GOOGLE_API_KEY = "..."
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Research Intelligence Agent", page_icon="📚", layout="wide")


def _load_secrets() -> None:
    """Expose Streamlit Cloud secrets as env vars for the existing config/client code."""
    try:
        secrets = st.secrets
    except Exception:
        return
    for key in ("GROQ_API_KEY", "GOOGLE_API_KEY", "LLM_PROVIDER", "LLM_MODEL",
                "LLM_BASE_URL", "LLM_API_KEY", "AUTO_COMPARE", "USE_PLANNER"):
        try:
            if key in secrets:
                os.environ[key] = str(secrets[key])
        except Exception:
            pass


_load_secrets()

from app.agents import AgentConfig, ResearchAgent  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.core.services import build_services  # noqa: E402
from app.llm import LLMError, client_from_env  # noqa: E402


@st.cache_resource(show_spinner="Loading embedding models and the paper index…")
def load_resources() -> dict:
    workdir = Path(tempfile.mkdtemp(prefix="research_agent_"))
    qdrant_dir = workdir / "qdrant"
    seed_dir = Path("deploy/qdrant_seed")
    if seed_dir.exists():
        shutil.copytree(seed_dir, qdrant_dir)
    local_models = Path("data/models")
    model_cache = str(local_models) if local_models.exists() else str(workdir / "models")
    settings = Settings(
        qdrant_path=str(qdrant_dir),
        model_cache_dir=model_cache,
        collection="research_chunks",
    )
    services = build_services(settings, with_reranker=False)
    agent = None
    llm_error = None
    try:
        llm = client_from_env(cache_dir=None)
        agent = ResearchAgent(
            services.retriever,
            llm,
            AgentConfig(
                use_planner=os.environ.get("USE_PLANNER", "0").lower() in ("1", "true", "yes"),
                auto_compare=os.environ.get("AUTO_COMPARE", "1").lower() in ("1", "true", "yes"),
            ),
        )
    except Exception as exc:  # missing key etc.: let the UI stay up and show the message
        llm_error = str(exc)
    return {
        "services": services,
        "agent": agent,
        "llm_error": llm_error,
        "lock": threading.Lock(),
        "upload_dir": workdir / "uploads",
    }


def normalize_math(text: str) -> str:
    """Convert LaTeX \\(...\\) / \\[...\\] delimiters to $...$ / $$...$$ for Streamlit markdown."""
    import re

    text = re.sub(r"\\\[(.+?)\\\]", lambda m: f"$$\n{m.group(1).strip()}\n$$", text, flags=re.DOTALL)
    return re.sub(r"\\\((.+?)\\\)", lambda m: f"${m.group(1).strip()}$", text, flags=re.DOTALL)


def render_assistant_content(record: dict) -> None:
    if record.get("standalone_question") and record["standalone_question"] != record.get("question"):
        st.caption(f"Rewritten for search: {record['standalone_question']}")
    st.markdown(normalize_math(record["answer"]))

    citations = record.get("citations") or {}
    if citations:
        if citations.get("abstained"):
            st.warning("No answer found in the indexed papers.")
        else:
            cited = citations.get("cited_claims", 0)
            claims = citations.get("claims", 0)
            supported = citations.get("supported_claims", 0)
            precision = citations.get("citation_precision")
            precision_text = f" · {precision:.0%} of cited claims supported" if precision is not None else ""
            st.caption(f"Citations: {cited}/{claims} claims cited · {supported} supported{precision_text}")
    passages = record.get("passages") or []
    if passages:
        with st.expander(f"Sources ({len(passages)})"):
            for passage in passages:
                pages = (str(passage["pages"][0]) if passage["pages"][0] == passage["pages"][1]
                         else f"{passage['pages'][0]}-{passage['pages'][1]}")
                st.markdown(f"**[{passage['number']}] {passage['document']}** · p. {pages} · "
                            f"{passage.get('section') or 'no section'}")
                st.caption(passage["text"][:400] + ("…" if len(passage["text"]) > 400 else ""))


resources = load_resources()
services, agent, lock = resources["services"], resources["agent"], resources["lock"]

if "messages" not in st.session_state:
    st.session_state.messages = []
if "history" not in st.session_state:
    st.session_state.history = []

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Demo library")
    docs = services.store.list_documents()
    st.caption(f"{len(docs)} papers · {services.store.count()} chunks")

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded is not None and st.button("Upload & index"):
        upload_dir = resources["upload_dir"]
        upload_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in Path(uploaded.name).name)
        if not safe.lower().endswith(".pdf"):
            safe += ".pdf"
        target = upload_dir / safe
        target.write_bytes(uploaded.getvalue())
        with lock:
            try:
                result = services.pipeline.ingest_pdf(target)
                st.success(f"{result.document_name}: {result.status} ({result.chunks} chunks)")
            except Exception as exc:
                st.error(f"Could not ingest PDF: {exc}")
        st.rerun()

    for doc in docs:
        cols = st.columns([5, 1])
        cols[0].markdown(f"**{doc['document_name']}**  \n{doc['chunks']} chunks")
        if cols[1].button("×", key=f"del_{doc['document_id']}", help="Delete paper"):
            with lock:
                services.store.delete_document(doc["document_id"])
            st.rerun()

    if st.button("New conversation"):
        st.session_state.messages = []
        st.session_state.history = []
        st.rerun()

# ------------------------------------------------------------------ main chat
st.title("Research Intelligence Agent")
st.caption("Ask questions across the indexed papers — answers are grounded in cited passages. "
           "Follow-ups remember the conversation.")

if resources["llm_error"]:
    st.error(f"LLM is not configured: {resources['llm_error']}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render_assistant_content(message["record"])

if not st.session_state.messages:
    st.markdown("Try one of these:")
    examples = [
        "What does the BEIR benchmark show about BM25?",
        "How does DPR's dual-encoder architecture work?",
        "What is late interaction in ColBERT?",
        "How do DPR and ColBERT stay efficient?",
    ]
    cols = st.columns(2)
    clicked = None
    for i, example in enumerate(examples):
        if cols[i % 2].button(example, key=f"example_{i}", use_container_width=True):
            clicked = example
else:
    clicked = None

question = st.chat_input("Ask a question about the papers…")
prompt = clicked or question
if prompt and agent is not None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                with lock:
                    result = agent.ask(prompt, history=st.session_state.history)
                record = {
                    "question": result.question,
                    "answer": result.answer,
                    "standalone_question": result.standalone_question,
                    "citations": result.citations,
                    "passages": [p.model_dump() for p in result.passages],
                    "plan": result.plan,
                    "context": result.context,
                    "usage": result.usage,
                    "timings_s": result.timings_s,
                }
                render_assistant_content(record)
                st.session_state.messages.append({"role": "assistant", "content": result.answer, "record": record})
                st.session_state.history.append({"question": prompt, "answer": result.answer})
            except LLMError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")
elif prompt and agent is None:
    st.error("Cannot answer: configure GROQ_API_KEY in Streamlit Secrets first.")
