import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

INDEX_PATH = "./faiss_index"


@pytest.fixture(scope="module")
def client():
    from main import app
    return TestClient(app)


def test_health(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_empty_query_returns_400(client) -> None:
    response = client.post("/query", json={"query": ""})
    assert response.status_code == 400


def test_query_response_schema(client) -> None:
    if not Path(f"{INDEX_PATH}/index.faiss").exists():
        pytest.skip("FAISS index not built yet — run python ingest.py first")
    has_key = any(os.environ.get(k) for k in ("AZURE_OPENAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"))
    if not has_key:
        pytest.skip("No LLM API key set — set AZURE_OPENAI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY")
    response = client.post("/query", json={"query": "What is the revenue trend?"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert "confidence" in data
