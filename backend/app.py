import os
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf.errors import PyPdfError

from .auth import authenticated_workspace
from .ingest import ingest_pdf
from .rag_pipeline import add_documents, delete_document, generate_answer, list_documents

Workspace = Annotated[str, Depends(authenticated_workspace)]

app = FastAPI(title="RAG Document Assistant", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",")],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    query: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
def upload_pdf(workspace: Workspace, file: UploadFile = File(...)):
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        chunks = ingest_pdf(file, filename)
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
    return generate_answer(query, workspace)


@app.get("/documents")
def documents(workspace: Workspace, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return {"documents": list_documents(workspace)}


@app.delete("/documents/{document_id}", status_code=204)
def remove_document(document_id: UUID, workspace: Workspace):
    if not delete_document(workspace, str(document_id)):
        raise HTTPException(status_code=404, detail="Document not found.")
    return Response(status_code=204)
