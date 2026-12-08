"""FastAPI endpoint tests (mocked â€” no network, no Ollama).

Coverage:
  - GET /health (ollama up/down, structure)
  - POST /api/chat valid request (one generation call, structure, sources)
  - Invalid questions (empty, whitespace, too long) -> 422
  - RAG retrieval failure -> 502
  - Ollama unavailable (httpx.ConnectError) -> 503
  - Ollama model missing (ollama.ResponseError 404) -> 503
  - Unexpected internal error -> 500
  - Source serialization to SourceOut
  - Exactly one agent generation call per request
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import ollama
import pytest
from fastapi.testclient import TestClient

from app.agent.friday_agent import AnswerResult, SourceRef
from app.dependencies import get_agent
from app.main import app


@pytest.fixture(autouse=True)
def _clean_overrides():
    """Clear dependency overrides around every test (shared app object)."""
    app.dependency_overrides.clear()
    yield
    app.dependency_overrides.clear()


def make_result(
    text: str = "A grounded answer. (Source 1)",
    sources: list[SourceRef] | None = None,
) -> AnswerResult:
    return AnswerResult(
        text=text,
        sources=sources or [SourceRef("ml_intro.txt", "txt", [1])],
        model="qwen3:1.7b",
        eval_count=42,
    )


def make_rag_result(context: str = "Retrieved context text.", chunks_count: int = 1):
    """Fake QueryResult with mock retrieved chunks (Phase 7A)."""
    mock_chunks = []
    for i in range(chunks_count):
        mock_chunks.append(
            SimpleNamespace(
                chunk_id=f"data/ml_intro.txt::c{i}",
                text=f"Sample chunk text {i}",
                distance=0.3 + (i * 0.1),
                similarity=0.7 - (i * 0.1),
                source="data/ml_intro.txt",
                file_name="ml_intro.txt",
                file_type="txt",
                page=1 if i == 0 else None,
                chunk_index=i,
                chunk_total=chunks_count,
            )
        )

    return SimpleNamespace(
        question="q",
        chunks=mock_chunks,
        context=context,
        sources=[
            {"file_name": "ml_intro.txt", "file_type": "txt", "pages": [1]},
        ],
    )


# --------------------------------------------------------------------- #
# GET /health
# --------------------------------------------------------------------- #


class TestHealth:

    def test_health_ok(self):
        """Health returns 200 with all subsystems up."""
        mock_service = MagicMock()
        mock_service.health.return_value = {
            "available": True,
            "model_ready": True,
            "models": ["qwen3:1.7b"],
        }

        from app.dependencies import get_health_service

        app.dependency_overrides[get_health_service] = lambda: mock_service

        with patch("rag.vector_store.get_vector_store") as mock_store:
            mock_store.return_value.get_collection_info.return_value = {
                "name": "rag_documents",
                "count": 7,
                "vector_store_dir": "/x",
            }
            client = TestClient(app)
            resp = client.get("/health")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["ollama"]["available"] is True
        assert body["ollama"]["model_ready"] is True
        assert body["rag"]["available"] is True
        assert body["rag"]["indexed_chunks"] == 7

    def test_health_degraded_when_ollama_down(self):
        """Health reports degraded when Ollama is unreachable."""
        mock_service = MagicMock()
        mock_service.health.return_value = {
            "available": False,
            "model_ready": False,
            "models": [],
        }
        from app.dependencies import get_health_service

        app.dependency_overrides[get_health_service] = lambda: mock_service

        with patch("rag.vector_store.get_vector_store") as mock_store:
            mock_store.return_value.get_collection_info.return_value = {
                "name": "rag_documents",
                "count": 7,
                "vector_store_dir": "/x",
            }
            client = TestClient(app)
            resp = client.get("/health")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["ollama"]["available"] is False

    def test_health_degraded_when_model_missing(self):
        """Health reports degraded when the model is not pulled."""
        mock_service = MagicMock()
        mock_service.health.return_value = {
            "available": True,
            "model_ready": False,
            "models": ["llama3:8b"],
        }
        from app.dependencies import get_health_service

        app.dependency_overrides[get_health_service] = lambda: mock_service

        with patch("rag.vector_store.get_vector_store") as mock_store:
            mock_store.return_value.get_collection_info.return_value = {
                "name": "rag_documents",
                "count": 7,
                "vector_store_dir": "/x",
            }
            client = TestClient(app)
            resp = client.get("/health")

        body = resp.json()
        assert body["status"] == "degraded"
        assert body["ollama"]["model_ready"] is False

    def test_health_survives_rag_failure(self):
        """Health still returns 200 when the RAG store cannot be opened."""
        mock_service = MagicMock()
        mock_service.health.return_value = {
            "available": True,
            "model_ready": True,
            "models": ["qwen3:1.7b"],
        }
        from app.dependencies import get_health_service

        app.dependency_overrides[get_health_service] = lambda: mock_service

        with patch(
            "rag.vector_store.get_vector_store",
            side_effect=RuntimeError("chroma lock"),
        ):
            client = TestClient(app)
            resp = client.get("/health")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["rag"]["available"] is False


# --------------------------------------------------------------------- #
# POST /api/chat
# --------------------------------------------------------------------- #


class TestChatValid:

    def test_valid_chat_request(self):
        """A valid request returns 200 with answer/sources/model."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(return_value=make_result())
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result()):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat",
                    json={"question": "What is supervised learning?"},
                )

        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"].startswith("A grounded answer.")
        assert body["model"] == "qwen3:1.7b"
        assert len(body["sources"]) == 1
        assert body["sources"][0]["file_name"] == "ml_intro.txt"
        assert body["sources"][0]["file_type"] == "txt"
        assert body["sources"][0]["pages"] == [1]

        # Phase 7A: Verify retrieval_details are included
        assert "retrieval_details" in body
        assert body["retrieval_details"] is not None

    def test_exactly_one_generation_call(self):
        """The agent must be called exactly once per request."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(return_value=make_result())
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result()):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat", json={"question": "Any question?"}
                )

        assert resp.status_code == 200
        assert mock_agent.answer_question.await_count == 1

    def test_context_passed_to_agent(self):
        """The RAG context and sources are forwarded to the agent."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(return_value=make_result())
        app.dependency_overrides[get_agent] = lambda: mock_agent

        rag = make_rag_result(context="UNIQUE-CONTEXT-MARKER")
        with patch("rag.pipeline.query_pipeline", return_value=rag):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat", json={"question": "What is X?"}
                )

        assert resp.status_code == 200
        kwargs = mock_agent.answer_question.await_args.kwargs
        assert "UNIQUE-CONTEXT-MARKER" in kwargs["context"]
        assert kwargs["sources"] == rag.sources
        assert kwargs["question"] == "What is X?"

    def test_question_stripped_before_processing(self):
        """Leading/trailing whitespace in the question is stripped."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(return_value=make_result())
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result()) as qp:
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat", json={"question": "  padded question  "}
                )

        assert resp.status_code == 200
        kwargs = mock_agent.answer_question.await_args.kwargs
        assert kwargs["question"] == "padded question"

    def test_empty_context_still_answers(self):
        """Retrieval with no hits yields empty context; agent still called."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(return_value=make_result(text="No info."))
        app.dependency_overrides[get_agent] = lambda: mock_agent

        empty_rag = make_rag_result(context="")
        with patch("rag.pipeline.query_pipeline", return_value=empty_rag):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat", json={"question": "What is Y?"}
                )

        assert resp.status_code == 200
        kwargs = mock_agent.answer_question.await_args.kwargs
        assert kwargs["context"] == ""

    def test_source_serialization_multiple(self):
        """Multiple sources serialize into the response list."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(
            return_value=make_result(
                sources=[
                    SourceRef("a.pdf", "pdf", [1, 2]),
                    SourceRef("b.txt", "txt", []),
                ]
            )
        )
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result()):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat", json={"question": "Multi-source?"}
                )

        body = resp.json()
        assert len(body["sources"]) == 2
        assert body["sources"][0] == {
            "file_name": "a.pdf", "file_type": "pdf", "pages": [1, 2]
        }
        assert body["sources"][1] == {
            "file_name": "b.txt", "file_type": "txt", "pages": []
        }


class TestRetrievalDetails:
    """Phase 7A: Tests for retrieval transparency details."""

    def test_retrieval_details_included_in_response(self):
        """Every chat response includes retrieval_details."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(return_value=make_result())
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result(chunks_count=2)):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat",
                    json={"question": "What is X?"},
                )

        assert resp.status_code == 200
        body = resp.json()
        assert "retrieval_details" in body
        assert body["retrieval_details"] is not None

    def test_retrieval_details_chunk_count(self):
        """Retrieval details report the correct chunk count."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(return_value=make_result())
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result(chunks_count=3)):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat",
                    json={"question": "What is X?"},
                )

        body = resp.json()
        assert body["retrieval_details"]["retrieved_chunk_count"] == 3
        assert len(body["retrieval_details"]["chunks"]) == 3

    def test_retrieval_details_chunk_rank(self):
        """Chunks in retrieval details have correct rank order."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(return_value=make_result())
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result(chunks_count=3)):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat",
                    json={"question": "What is X?"},
                )

        body = resp.json()
        for rank, chunk in enumerate(body["retrieval_details"]["chunks"], start=1):
            assert chunk["rank"] == rank

    def test_retrieval_details_distance_similarity(self):
        """Chunks include distance and similarity values."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(return_value=make_result())
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result(chunks_count=1)):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat",
                    json={"question": "What is X?"},
                )

        body = resp.json()
        chunk = body["retrieval_details"]["chunks"][0]
        assert "distance" in chunk
        assert "similarity" in chunk
        assert isinstance(chunk["distance"], float)
        assert isinstance(chunk["similarity"], float)
        # Verify similarity = 1 - distance
        assert abs(chunk["similarity"] - (1.0 - chunk["distance"])) < 0.01

    def test_retrieval_details_chunk_metadata(self):
        """Chunks include full metadata (ID, text, file info)."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(return_value=make_result())
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result(chunks_count=1)):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat",
                    json={"question": "What is X?"},
                )

        body = resp.json()
        chunk = body["retrieval_details"]["chunks"][0]
        assert "chunk_id" in chunk
        assert "text" in chunk
        assert "source" in chunk
        assert "file_name" in chunk
        assert "file_type" in chunk
        assert "page" in chunk

    def test_retrieval_details_source_summary(self):
        """Retrieval details include source-level summary with share."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(return_value=make_result())
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result(chunks_count=1)):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat",
                    json={"question": "What is X?"},
                )

        body = resp.json()
        assert "sources" in body["retrieval_details"]
        assert len(body["retrieval_details"]["sources"]) == 1
        source = body["retrieval_details"]["sources"][0]
        assert "file_name" in source
        assert "file_type" in source
        assert "retrieved_chunk_count" in source
        assert "source_share" in source
        assert source["source_share"] == 100.0  # Only one source
        assert source["retrieved_chunk_count"] == 1

    def test_retrieval_details_empty_chunks(self):
        """Retrieval details handle empty retrieval results."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(return_value=make_result(text="No context available."))
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result(context="", chunks_count=0)):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat",
                    json={"question": "What is X?"},
                )

        body = resp.json()
        assert body["retrieval_details"]["retrieved_chunk_count"] == 0
        assert body["retrieval_details"]["chunks"] == []
        assert body["retrieval_details"]["sources"] == []


class TestChatValidation:

    def test_empty_question_422(self):
        mock_agent = MagicMock()
        app.dependency_overrides[get_agent] = lambda: mock_agent
        with TestClient(app) as client:
            resp = client.post("/api/chat", json={"question": ""})
        assert resp.status_code == 422
        mock_agent.answer_question.assert_not_called()

    def test_whitespace_question_422(self):
        with TestClient(app) as client:
            resp = client.post("/api/chat", json={"question": "   \n\t  "})
        assert resp.status_code == 422

    def test_missing_question_422(self):
        with TestClient(app) as client:
            resp = client.post("/api/chat", json={})
        assert resp.status_code == 422

    def test_overlong_question_422(self):
        with TestClient(app) as client:
            resp = client.post(
                "/api/chat", json={"question": "x" * 5000}
            )
        assert resp.status_code == 422

    def test_non_string_question_422(self):
        with TestClient(app) as client:
            resp = client.post("/api/chat", json={"question": 12345})
        assert resp.status_code == 422


class TestChatFailures:

    def test_rag_failure_502(self):
        """A RAG retrieval exception maps to 502 with a clean message."""
        mock_agent = MagicMock()
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch(
            "rag.pipeline.query_pipeline",
            side_effect=RuntimeError("chroma exploded"),
        ):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat", json={"question": "What is Z?"}
                )

        assert resp.status_code == 502
        assert "chroma" not in resp.json()["detail"].lower()
        mock_agent.answer_question.assert_not_called()

    def test_ollama_unavailable_503(self):
        """httpx.ConnectError from the agent maps to 503."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(
            side_effect=httpx.ConnectError("connection refused")
        )
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result()):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat", json={"question": "What is Z?"}
                )

        assert resp.status_code == 503
        assert "Ollama" in resp.json()["detail"]

    def test_ollama_model_missing_503(self):
        """ollama.ResponseError (404 model not found) maps to 503."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(
            side_effect=ollama.ResponseError(
                "model 'qwen3:1.7b' not found", status_code=404
            )
        )
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result()):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat", json={"question": "What is Z?"}
                )

        assert resp.status_code == 503
        assert "pull" in resp.json()["detail"]

    def test_unexpected_error_500(self):
        """An unexpected exception maps to a clean 500 without internals."""
        mock_agent = MagicMock()
        mock_agent.answer_question = AsyncMock(
            side_effect=RuntimeError("secret stack / token xyz")
        )
        app.dependency_overrides[get_agent] = lambda: mock_agent

        with patch("rag.pipeline.query_pipeline", return_value=make_rag_result()):
            with TestClient(app) as client:
                resp = client.post(
                    "/api/chat", json={"question": "What is Z?"}
                )

        assert resp.status_code == 500
        assert "secret" not in resp.json()["detail"]
        assert "unexpected" in resp.json()["detail"].lower()


class TestRoot:

    def test_root_banner(self):
        with TestClient(app) as client:
            resp = client.get("/")
        assert resp.status_code == 200
        assert resp.json()["name"] == "Friday API"
