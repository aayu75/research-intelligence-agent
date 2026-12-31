"""FastAPI demo: ask questions about the indexed papers, optionally upload new PDFs.

Run locally:
    uvicorn app.api:app --host 0.0.0.0 --port 8000

Environment:
    GROQ_API_KEY / GOOGLE_API_KEY   LLM credentials (same as the CLI)
    QDRANT_PATH / QDRANT_URL        where the index lives (embedded path by default)
    UPLOAD_DIR                      where uploaded PDFs are stored (data/uploads)
    ALLOW_UPLOADS=0                 disable the upload/delete endpoints (read-only demo)
    MAX_UPLOAD_MB=20                upload size cap
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.agents import AgentConfig, ResearchAgent
from app.ingestion.parser import PDFIngestionError
from app.llm import LLMError

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
MAX_QUESTION_CHARS = 1000


class HistoryTurn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(default="", max_length=8000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=12)


def _safe_filename(name: str | None) -> str:
    base = Path(name or "paper.pdf").name
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not base.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files can be uploaded.")
    return base or "paper.pdf"


def create_app(*, services_factory=None, llm_factory=None, upload_dir: str | Path | None = None,
               allow_uploads: bool | None = None, max_upload_mb: int | None = None) -> FastAPI:
    """Build the app; factories are injectable for tests."""
    upload_root = Path(upload_dir or os.environ.get("UPLOAD_DIR", "data/uploads"))
    uploads_enabled = (os.environ.get("ALLOW_UPLOADS", "1").lower() not in ("0", "false", "no")
                       if allow_uploads is None else allow_uploads)
    max_mb = max_upload_mb or int(os.environ.get("MAX_UPLOAD_MB", "20"))

    def default_services():
        from app.core.services import build_services
        return build_services(with_reranker=False)

    def default_llm():
        from app.llm import client_from_env
        return client_from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = None
        app.state.agent = None
        app.state.error = None
        app.state.llm_error = None
        app.state.lock = threading.Lock()
        try:
            app.state.services = (services_factory or default_services)()
        except Exception as exc:
            logger.exception("service initialisation failed")
            app.state.error = f"{type(exc).__name__}: {exc}"
        try:
            llm = (llm_factory or default_llm)()
        except Exception as exc:
            logger.exception("LLM client initialisation failed")
            app.state.llm_error = str(exc)
            llm = None
        if app.state.services is not None and llm is not None:
            app.state.agent = ResearchAgent(
                app.state.services.retriever, llm,
                AgentConfig(
                    use_planner=os.environ.get("USE_PLANNER", "0").lower() in ("1", "true", "yes"),
                    auto_compare=os.environ.get("AUTO_COMPARE", "1").lower() in ("1", "true", "yes"),
                ),
            )
        try:
            yield
        finally:
            services = app.state.services
            if services is not None:
                try:
                    services.store.client.close()
                except Exception:
                    pass

    app = FastAPI(title="Research Intelligence Agent", version="1.0", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health():
        services = app.state.services
        ready = app.state.agent is not None
        return {
            "status": "ok" if ready else "degraded",
            "ready": ready,
            "uploads": uploads_enabled,
            "documents": len(services.store.list_documents()) if services is not None else 0,
            "chunks": services.store.count() if services is not None else 0,
            "error": app.state.error or app.state.llm_error,
        }

    @app.get("/api/documents")
    def documents():
        services = app.state.services
        if services is None:
            raise HTTPException(status_code=503, detail=app.state.error or "Services are not available.")
        return {"documents": [
            {"document_id": d["document_id"], "document_name": d["document_name"],
             "document_title": d.get("document_title"), "chunks": d.get("chunks", 0)}
            for d in services.store.list_documents()
        ]}

    @app.post("/api/ask")
    def ask(request: AskRequest):
        agent = app.state.agent
        if agent is None:
            detail = app.state.error or app.state.llm_error or "The agent is not available."
            raise HTTPException(status_code=503, detail=detail)
        question = request.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question cannot be empty.")
        history = [turn.model_dump() for turn in request.history][-8:]
        try:
            with app.state.lock:
                result = agent.ask(question, history=history)
        except LLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            extra = " (free-tier quota reached; try again later)" if code == 429 else ""
            raise HTTPException(status_code=502, detail=f"LLM provider returned HTTP {code}{extra}.")
        except Exception as exc:
            logger.exception("ask failed")
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
        return {
            "question": result.question,
            "answer": result.answer,
            "standalone_question": result.standalone_question,
            "plan": result.plan,
            "passages": [p.model_dump() for p in result.passages],
            "citations": result.citations,
            "context": result.context,
            "usage": result.usage,
            "timings_s": result.timings_s,
            "attempts": result.attempts,
        }

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...)):
        if not uploads_enabled:
            raise HTTPException(status_code=403, detail="Uploads are disabled on this deployment.")
        services = app.state.services
        if services is None:
            raise HTTPException(status_code=503, detail=app.state.error or "Services are not available.")
        filename = _safe_filename(file.filename)
        data = await file.read()
        if len(data) == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        if len(data) > max_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail=f"File is larger than {max_mb} MB.")
        if not data.startswith(b"%PDF"):
            raise HTTPException(status_code=400, detail="The uploaded file does not look like a PDF.")
        upload_root.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(data).hexdigest()[:12]
        path = upload_root / f"{digest}_{filename}"
        path.write_bytes(data)
        try:
            with app.state.lock:
                result = services.pipeline.ingest_pdf(path, force=False)
        except (PDFIngestionError, FileNotFoundError, OSError) as exc:
            path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Could not ingest the PDF: {exc}")
        return result.model_dump()

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: str):
        if not uploads_enabled:
            raise HTTPException(status_code=403, detail="Deleting documents is disabled on this deployment.")
        services = app.state.services
        if services is None:
            raise HTTPException(status_code=503, detail=app.state.error or "Services are not available.")
        known = {d["document_id"] for d in services.store.list_documents()}
        if document_id not in known:
            raise HTTPException(status_code=404, detail="Document not found.")
        with app.state.lock:
            services.store.delete_document(document_id)
        return {"deleted": document_id}

    return app


app = create_app()


if __name__ == "__main__":  # python -m app.api
    import uvicorn

    uvicorn.run("app.api:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
