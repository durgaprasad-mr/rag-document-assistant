import hashlib
import json

from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from backend import app as backend


def credentials(token):
    return {"Authorization": f"Bearer {token}"}


def test_workspace_document_deletion(monkeypatch, tmp_path):
    alice_key, bob_key = "a" * 40, "b" * 40
    monkeypatch.setenv("WORKSPACE_KEYS", json.dumps({"alice": alice_key, "bob": bob_key}))
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path))
    embeddings = DeterministicFakeEmbedding(size=8)
    monkeypatch.setattr(backend, "get_embeddings", lambda: embeddings)
    alice = credentials(alice_key)
    bob = credentials(bob_key)
    document_id = "a" * 64
    second_document_id = "b" * 64
    path = f"/documents/{document_id}"

    # Stage data in the original format, with the same PDF indexed by two owners.
    for user in ("alice", "bob"):
        store = backend.workspace_store(hashlib.sha256(user.encode()).hexdigest())
        store.add_texts(
            [f"Private report for {user}"],
            metadatas=[{"document_name": "report.pdf", "page": 0}],
            ids=[f"{document_id}-0"],
        )
    alice_store = backend.workspace_store(hashlib.sha256(b"alice").hexdigest())
    alice_store.add_texts(
        ["Second report"], metadatas=[{"document_name": "report.pdf", "page": 0}],
        ids=[f"{second_document_id}-0"],
    )

    with TestClient(backend.app) as client:
        assert client.delete(path).status_code == 401
        assert client.delete(path, headers=credentials("z" * 40)).status_code == 401
        assert client.delete(f"/documents/{second_document_id}", headers=bob).status_code == 404
        assert client.get("/documents", headers=alice).headers["Cache-Control"] == "no-store"
        assert len(client.get("/documents", headers=alice).json()["documents"]) == 2
        assert client.delete(path, headers=alice).status_code == 204
        assert client.delete(path, headers=alice).status_code == 404
        assert client.get("/documents", headers=alice).json() == {
            "documents": [{"document_id": second_document_id, "name": "report.pdf", "chunks": 1}],
        }
        assert client.get("/documents", headers=bob).json() == {
            "documents": [{"document_id": document_id, "name": "report.pdf", "chunks": 1}],
        }
        assert alice_store.get(include=["documents"])["documents"] == ["Second report"]


def test_duplicate_workspace_keys_are_rejected(monkeypatch):
    key = "a" * 40
    monkeypatch.setenv("WORKSPACE_KEYS", json.dumps({"alice": key, "bob": key}))
    with TestClient(backend.app) as client:
        assert client.get("/documents", headers=credentials(key)).status_code == 503
