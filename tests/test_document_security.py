import json
from io import BytesIO
from types import SimpleNamespace
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from backend import rag_pipeline
from backend.app import app

ALICE = {"Authorization": "Bearer " + "a" * 43}
BOB = {"Authorization": "Bearer " + "b" * 43}
UNKNOWN_DOCUMENT = "11111111-1111-4111-8111-111111111111"


def pdf_bytes(text):
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }),
        }),
    })
    contents = DecodedStreamObject()
    contents.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(contents)
    data = BytesIO()
    writer.write(data)
    return data.getvalue()


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("DOCINTEL_USERS", json.dumps({"alice": "a" * 43, "bob": "b" * 43}))
    monkeypatch.setattr(rag_pipeline, "CHROMA_PATH", str(tmp_path))
    embeddings = DeterministicFakeEmbedding(size=8)
    monkeypatch.setattr(rag_pipeline, "get_embeddings", lambda: embeddings)
    monkeypatch.setattr(rag_pipeline, "rerank", lambda query, documents: documents)
    monkeypatch.setattr(
        rag_pipeline, "ChatOpenAI",
        lambda **kwargs: SimpleNamespace(
            invoke=lambda messages: SimpleNamespace(content=messages[1][1])
        ),
    )
    legacy = Chroma(
        collection_name="documents", embedding_function=embeddings,
        persist_directory=str(tmp_path),
    )
    legacy.add_texts(["legacy shared document"])
    rag_pipeline.get_vector_store.cache_clear()
    with TestClient(app) as test_client:
        yield test_client
    rag_pipeline.get_vector_store.cache_clear()


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer " + "x" * 43},
                                     {"X-User-ID": "alice"}])
def test_protected_endpoints_require_valid_authentication(client, headers):
    requests = [
        ("POST", "/upload", {"files": {"file": ("notes.pdf", b"unused", "application/pdf")}}),
        ("POST", "/ask", {"json": {"query": "find notes"}}),
        ("GET", "/documents", {}),
        ("DELETE", f"/documents/{UNKNOWN_DOCUMENT}", {}),
    ]
    for method, path, arguments in requests:
        response = client.request(method, path, headers=headers, **arguments)
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"


def test_duplicate_tokens_disable_authentication(client, monkeypatch):
    monkeypatch.setenv("DOCINTEL_USERS", json.dumps({"alice": "a" * 43, "bob": "a" * 43}))
    assert client.get("/documents", headers=ALICE).status_code == 503


def test_users_have_separate_indexes_and_can_delete_only_their_documents(client):
    def upload(headers, text):
        response = client.post(
            "/upload", headers=headers,
            files={"file": ("reports.pdf", pdf_bytes(text), "application/pdf")},
        )
        assert response.status_code == 200, response.text
        document = response.json()
        UUID(document["document_id"])
        assert document["filename"] == "reports.pdf"
        return document["document_id"]

    def library(headers):
        response = client.get("/documents", headers=headers)
        assert response.status_code == 200
        return {document["document_id"] for document in response.json()["documents"]}

    def ask(headers):
        response = client.post("/ask", headers=headers, json={"query": "report details"})
        assert response.status_code == 200
        return response.json()

    assert library(ALICE) == set()
    assert ask(ALICE)["sources"] == []
    alice_first = upload(ALICE, "Alice first confidential report")
    alice_second = upload(ALICE, "Alice second confidential report")
    bob_first = upload(BOB, "Bob confidential report")

    assert library(ALICE) == {alice_first, alice_second}
    assert library(BOB) == {bob_first}
    alice_answer = ask({**ALICE, "X-User-ID": "bob"})
    assert "Alice first confidential report" in alice_answer["answer"]
    assert "Bob confidential report" not in alice_answer["answer"]
    assert "legacy shared document" not in alice_answer["answer"]
    assert all("Alice" in source["snippet"] for source in alice_answer["sources"])
    assert "Bob confidential report" in ask(BOB)["answer"]
    assert "Alice" not in ask(BOB)["answer"]

    assert client.delete(f"/documents/{alice_first}", headers=BOB).status_code == 404
    assert library(ALICE) == {alice_first, alice_second}
    assert client.delete(f"/documents/{alice_first}", headers=ALICE).status_code == 204
    assert client.delete(f"/documents/{alice_first}", headers=ALICE).status_code == 404
    rag_pipeline.get_vector_store.cache_clear()
    assert library(ALICE) == {alice_second}
    assert "Alice first confidential report" not in ask(ALICE)["answer"]
    assert library(BOB) == {bob_first}
    assert client.delete(f"/documents/{alice_second}", headers=ALICE).status_code == 204
    assert ask(ALICE)["sources"] == []


def test_invalid_pdf_is_rejected_without_creating_a_document(client):
    response = client.post(
        "/upload", headers=ALICE,
        files={"file": ("bad.pdf", b"not a PDF", "application/pdf")},
    )
    assert response.status_code == 400
    assert client.get("/documents", headers=ALICE).json() == {"documents": []}
