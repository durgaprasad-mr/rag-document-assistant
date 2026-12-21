import logging
import os
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pypdf.errors import PyPdfError

from .auth import authenticated_workspace
from .ingest import UploadTooLargeError, ingest_pdf
from .rag_pipeline import (
    AnswerUnavailableError,
    add_documents,
    delete_document,
    generate_answer,
    list_documents,
)

Workspace = Annotated[str, Depends(authenticated_workspace)]

DEFAULT_ALLOWED_ORIGINS = "http://localhost:8501,http://127.0.0.1:8501"
DEFAULT_MAX_UPLOAD_MB = 25


def allowed_origins() -> list[str]:
    """CORS origins from ALLOWED_ORIGINS, defaulting to the local Streamlit UI.

    A wildcard is never the default: set ALLOWED_ORIGINS explicitly (comma
    separated) when the UI is served from another origin.
    """
    raw = os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def max_upload_bytes() -> int:
    try:
        megabytes = float(os.getenv("MAX_UPLOAD_MB", str(DEFAULT_MAX_UPLOAD_MB)))
    except ValueError:
        megabytes = DEFAULT_MAX_UPLOAD_MB
    return max(1, int(megabytes * 1024 * 1024))


app = FastAPI(title="DocIntel — RAG Document Assistant", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


class AskRequest(BaseModel):
    query: str = Field(max_length=2000)
    # How many reranked chunks ground the answer.
    top_k: int = Field(default=3, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
def upload_pdf(workspace: Workspace, file: UploadFile = File(...)):
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    limit = max_upload_bytes()
    too_large = HTTPException(
        status_code=413,
        detail=f"PDF is too large. The upload limit is {limit // (1024 * 1024)} MB "
        "(set MAX_UPLOAD_MB to change it).",
    )
    if file.size is not None and file.size > limit:
        raise too_large

    try:
        chunks = ingest_pdf(file, filename, max_bytes=limit)
    except UploadTooLargeError:
        raise too_large from None
    except (PyPdfError, ValueError):
        raise HTTPException(
            status_code=400, detail="The PDF could not be read or contains no text."
        ) from None

    document_id = str(uuid4())
    indexed = add_documents(workspace, document_id, chunks)
    return {
        "document_id": document_id,
        "filename": filename,
        "chunks_uploaded": len(chunks),
        "chunks_indexed": indexed,
    }


@app.post("/ask")
def ask(request: AskRequest, workspace: Workspace):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        return generate_answer(query, workspace, top_k=request.top_k)
    except AnswerUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except Exception:
        # Upstream LLM/vector-store failures are a 502 with a plain
        # message; details go to the server log, not to the client.
        logging.getLogger(__name__).exception("Answer generation failed")
        raise HTTPException(
            status_code=502,
            detail="Answer generation failed. Please try again.",
        ) from None


@app.get("/documents")
def documents(workspace: Workspace, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return {"documents": list_documents(workspace)}


@app.delete("/documents/{document_id}", status_code=204)
def remove_document(document_id: UUID, workspace: Workspace):
    if not delete_document(workspace, str(document_id)):
        raise HTTPException(status_code=404, detail="Document not found.")
    return Response(status_code=204)
