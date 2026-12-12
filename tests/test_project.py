from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import app


def test_project_layout():
    assert Path("backend/app.py").exists()
    assert Path("backend/ingest.py").exists()
    assert Path("backend/rag_pipeline.py").exists()


def test_required_directories_exist():
    assert Path("frontend").is_dir()
    assert Path("data").is_dir()


def test_health_endpoint():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
