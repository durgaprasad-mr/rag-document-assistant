from fastapi.testclient import TestClient
from unittest.mock import patch, Mock
from backend.app import app

def test_auth_required():
    client = TestClient(app)
    assert client.get("/documents").status_code == 401
    assert client.post("/ask", json={"query":"test"}).status_code == 401

def test_workspace_isolation(monkeypatch):
    monkeypatch.setenv("WORKSPACE_KEYS", '{"alice":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bob":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}')
    client = TestClient(app)
    store = Mock()
    store.get.return_value = {"ids": [], "metadatas": []}
    with patch("backend.app.workspace_store", return_value=store) as scoped:
        for key in ("a"*32, "b"*32):
            assert client.get("/documents", headers={"Authorization":"Bearer "+key}).status_code == 200
        assert scoped.call_args_list[0] != scoped.call_args_list[1]
