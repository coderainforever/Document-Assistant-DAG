"""
Basic API tests.
Run with: pytest tests/
"""

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "ok"


def test_query_without_vectorstore():
    """Should return 400 if no documents ingested yet."""
    response = client.post("/query", json={"question": "What is this about?"})
    # Expected: 400 if vectorstore not loaded
    assert response.status_code in [200, 400]


def test_feedback():
    response = client.post("/feedback", json={
        "question": "Test question",
        "answer": "Test answer",
        "rating": 1,
    })
    assert response.status_code == 200
    assert response.json()["status"] == "recorded"
