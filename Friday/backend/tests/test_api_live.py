"""Live API tests â€” real RAG store, real Ollama, real FridayAgent.

Requires:
  - Ollama running with qwen3:1.7b
  - The RAG vector store built (data/text_files indexed, e.g. via
    `uv run python scripts/demo_grounded_answer.py` or run_pipeline).

These exercise the true request path: HTTP -> RAG -> AgentScope -> Ollama.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    """One shared TestClient (and therefore one event loop).

    The FridayAgent's OllamaChatModel holds an ``ollama.AsyncClient``
    bound to the event loop it was created in.  Under uvicorn there is a
    single long-lived loop so this is never an issue in production, but
    each ``TestClient`` context spins up a fresh loop â€” a new client per
    test would detach the shared agent from its loop.  Sharing one
    TestClient keeps every request on the same loop the agent was
    initialized in.
    """
    with TestClient(app) as c:
        yield c


@pytest.mark.live
class TestApiLive:

    def test_health_live(self, client):
        """GET /health reports ok with Ollama up and the model ready."""
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["ollama"]["available"] is True
        assert body["ollama"]["model_ready"] is True
        assert "qwen3:1.7b" in body["ollama"]["models"]
        assert body["rag"]["available"] is True

    def test_chat_live(self, client):
        """POST /api/chat answers a grounded question end to end."""
        resp = client.post(
            "/api/chat",
            json={"question": "What is supervised learning?"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["model"] == "qwen3:1.7b"
        assert len(body["answer"]) > 10
        # The answer should be grounded in the indexed text files.
        assert "label" in body["answer"].lower() or "supervis" in body["answer"].lower()
        # Sources come from the indexed text files.
        assert any(
            s["file_name"] == "ml_intro.txt" for s in body["sources"]
        )

    def test_chat_offtopic_live(self, client):
        """POST /api/chat states insufficiency for out-of-index questions."""
        resp = client.post(
            "/api/chat",
            json={"question": "What is the airspeed velocity of an unladen swallow?"},
        )
        assert resp.status_code == 200
        body = resp.json()
        lower = body["answer"].lower()
        possible = [
            "does not contain",
            "not contain",
            "insufficient",
            "no information",
            "cannot",
            "do not",
        ]
        assert any(p in lower for p in possible), body["answer"]

    def test_chat_isolated_across_requests_live(self, client):
        """Two consecutive requests do not leak each other's answers."""
        r1 = client.post(
            "/api/chat", json={"question": "What is supervised learning?"}
        )
        r2 = client.post(
            "/api/chat", json={"question": "What is Python?"}
        )
        assert r1.status_code == 200
        assert r2.status_code == 200
        a1 = r1.json()["answer"]
        a2 = r2.json()["answer"]
        # Each answer should address its own question.
        assert "supervis" in a1.lower() or "label" in a1.lower()
        assert "python" in a2.lower() or "programming" in a2.lower()
