import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from backend import rag_pipeline
from backend.app import allowed_origins, app, max_upload_bytes
from backend.evaluate import run_evaluation, validate_test_cases
from backend.ingest import UploadTooLargeError, ingest_pdf

ROOT = Path(__file__).resolve().parent.parent
ALICE = {"Authorization": "Bearer " + "a" * 43}


@pytest.fixture
def authed_client(monkeypatch):
    monkeypatch.setenv("DOCINTEL_USERS", json.dumps({"alice": "a" * 43}))
    return TestClient(app)


def test_cors_default_is_local_ui_not_wildcard(monkeypatch):
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    origins = allowed_origins()
    assert "*" not in origins
    assert origins == ["http://localhost:8501", "http://127.0.0.1:8501"]


def test_cors_origins_can_be_configured(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://example.com, https://app.example.com")
    assert allowed_origins() == ["https://example.com", "https://app.example.com"]


def test_upload_size_limit_defaults_and_env(monkeypatch):
    monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)
    assert max_upload_bytes() == 25 * 1024 * 1024
    monkeypatch.setenv("MAX_UPLOAD_MB", "2")
    assert max_upload_bytes() == 2 * 1024 * 1024
    monkeypatch.setenv("MAX_UPLOAD_MB", "not-a-number")
    assert max_upload_bytes() == 25 * 1024 * 1024


def test_oversized_upload_is_rejected_with_413(authed_client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.000001")  # effectively 1 byte
    response = authed_client.post(
        "/upload",
        headers=ALICE,
        files={"file": ("big.pdf", b"%PDF-" + b"x" * 2048, "application/pdf")},
    )
    assert response.status_code == 413
    assert "too large" in response.json()["detail"]


def test_ingest_enforces_limit_while_streaming():
    upload = SimpleNamespace(file=BytesIO(b"x" * 4096))
    with pytest.raises(UploadTooLargeError):
        ingest_pdf(upload, "big.pdf", max_bytes=1024)


def test_missing_openai_key_is_503_not_500(authed_client, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    doc = Document(
        page_content="relevant chunk",
        metadata={"document_name": "notes.pdf", "page": 0},
    )
    monkeypatch.setattr(rag_pipeline, "hybrid_retrieve", lambda q, w: [doc])
    monkeypatch.setattr(rag_pipeline, "rerank", lambda q, docs, top_n=3: docs)
    response = authed_client.post(
        "/ask", headers=ALICE, json={"query": "what does it say?"}
    )
    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]


def test_get_llm_raises_clear_error_without_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    with pytest.raises(rag_pipeline.AnswerUnavailableError):
        rag_pipeline.get_llm()


def test_list_documents_tolerates_missing_metadata():
    store = Mock()
    store.get.return_value = {
        "metadatas": [
            None,
            {},
            {"document_name": "orphan.pdf"},  # legacy chunk, no document_id
            {"document_id": "doc-1"},  # no filename recorded
            {"document_id": "doc-1", "document_name": "a.pdf"},
            {"document_id": "doc-2", "source": "b.pdf"},
        ]
    }
    with patch("backend.rag_pipeline.get_vector_store", return_value=store):
        documents = rag_pipeline.list_documents("workspace")
    by_id = {(d["document_id"], d["filename"]): d["chunks_indexed"] for d in documents}
    assert by_id[("doc-1", "Unknown document")] == 1
    assert by_id[("doc-1", "a.pdf")] == 1
    assert by_id[("doc-2", "b.pdf")] == 1
    assert len(documents) == 3


def test_placeholder_evaluation_refuses_to_run():
    with pytest.raises(RuntimeError, match="placeholder"):
        validate_test_cases()
    with pytest.raises(RuntimeError, match="placeholder"):
        run_evaluation("workspace")


def test_real_evaluation_cases_pass_validation():
    validate_test_cases(
        [{"question": "When is the exam?", "answer": "12 May.", "contexts": ["..."]}]
    )
    with pytest.raises(RuntimeError):
        validate_test_cases([])


def test_compose_frontend_points_at_backend_service():
    compose = (ROOT / "docker-compose.yml").read_text()
    assert "BACKEND_URL: http://backend:8000" in compose


def test_dockerignore_excludes_secrets_and_local_state():
    ignore = (ROOT / ".dockerignore").read_text().splitlines()
    assert ".env" in ignore
    assert ".git" in ignore
    assert "chroma_db" in ignore


def test_ui_is_light_with_one_accent():
    ui = (ROOT / "frontend" / "ui.py").read_text()
    assert "#202124" not in ui  # old dark sidebar
    assert "#e9e0f4" not in ui  # old multi-colour metric cards
    assert "#dcefe2" not in ui
    assert "background:#ffffff" in ui
    assert "#2563eb" in ui  # the single blue accent
