import hashlib
import hmac
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, Depends, Response
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from langchain_chroma import Chroma
from backend.ingest import PyPDFLoader, RecursiveCharacterTextSplitter
from backend.rag_pipeline import get_embeddings, generate_answer

app = FastAPI(title="Document Intelligence")
bearer = HTTPBearer(auto_error=False)

def owner(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    try:
        raw = os.getenv("WORKSPACE_KEYS", "{}").strip()
        keys = json.loads(raw)
        if isinstance(keys, str):
            keys = json.loads(keys)
        if not isinstance(keys, dict):
            raise ValueError("Expected workspace mapping")
        if any(not name.strip() or not isinstance(key, str) or len(key) < 32
               for name, key in keys.items()) or len(set(keys.values())) != len(keys):
            raise ValueError("Expected distinct workspace keys")
    except ValueError:
        raise HTTPException(503, "Authentication configuration invalid")
    if credentials and isinstance(keys, dict):
        for name, key in keys.items():
            if isinstance(key, str) and len(key) >= 32 and hmac.compare_digest(key.encode(), credentials.credentials.encode()):
                return hashlib.sha256(name.encode()).hexdigest()
    raise HTTPException(401, "Invalid workspace credentials")

def workspace_store(identity):
    return Chroma(collection_name="workspace_"+identity[:48], embedding_function=get_embeddings(), persist_directory=os.getenv("CHROMA_PATH", "./chroma_db"))


def document_id_for_chunk(chunk_id: str) -> str:
    # Uploaded documents already use <PDF digest>-<chunk number> identifiers.
    return chunk_id.rsplit("-", 1)[0]

class AskRequest(BaseModel):
    query: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/documents")
def documents(response: Response, identity: str = Depends(owner)):
    result = workspace_store(identity).get(include=["metadatas"])
    counts = Counter(
        (document_id_for_chunk(chunk_id), (metadata or {}).get("document_name", "Unknown"))
        for chunk_id, metadata in zip(result["ids"], result.get("metadatas") or [])
    )
    response.headers["Cache-Control"] = "no-store"
    return {"documents": [
        {"document_id": document_id, "name": name, "chunks": count}
        for (document_id, name), count in counts.items()
    ]}


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str, identity: str = Depends(owner)):
    if not re.fullmatch(r"[a-f0-9]{64}", document_id):
        raise HTTPException(404, "Document not found")
    store = workspace_store(identity)
    chunks = [
        chunk_id for chunk_id in store.get(include=[])["ids"]
        if document_id_for_chunk(chunk_id) == document_id
    ]
    if not chunks:
        raise HTTPException(404, "Document not found")
    store.delete(ids=chunks)
    return Response(status_code=204)

@app.post("/upload")
def upload(file: UploadFile = File(...), identity: str = Depends(owner)):
    name = Path(file.filename or "").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDFs are supported")
    data = file.file.read(20*1024*1024+1)
    if len(data)>20*1024*1024:
        raise HTTPException(413, "Maximum PDF size is 20 MB")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(400, "Invalid PDF signature")
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"upload.pdf"
            path.write_bytes(data)
            chunks = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100).split_documents(PyPDFLoader(str(path)).load())
    except Exception:
        raise HTTPException(422, "Unable to read PDF")
    chunks = [c for c in chunks if c.page_content.strip()]
    if not chunks:
        raise HTTPException(422, "No readable text found")
    digest = hashlib.sha256(data).hexdigest()
    for c in chunks:
        c.metadata = {"document_name":name,"source":name,"page":c.metadata.get("page",0)}
    workspace_store(identity).add_documents(chunks, ids=[digest+"-"+str(i) for i in range(len(chunks))])
    return {"document_id": digest, "filename": name, "chunks_indexed": len(chunks)}

@app.post("/ask")
def ask(request: AskRequest, identity: str = Depends(owner)):
    query = request.query.strip()
    if not query or len(query)>4000:
        raise HTTPException(400, "Invalid query length")
    return generate_answer(query, store=workspace_store(identity))
