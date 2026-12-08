"""Unit tests for the Ollama service â€” all HTTP calls mocked.

Run with:
    cd Friday/backend
    uv run pytest tests/ -v

Live integration tests are in test_ollama_live.py, marked ``live``.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from app.services.ollama_service import (
    GenerationResult,
    OllamaGenerationError,
    OllamaModelMissingError,
    OllamaService,
    OllamaUnavailableError,
)


# ------------------------------------------------------------------ helpers --

def _settings(**overrides: Any) -> Settings:
    """Backend settings pointing at a dummy host (never actually called)."""
    base = {
        "ollama_host": "http://ollama-test:11434",
        "ollama_model": "qwen3:1.7b",
        "ollama_timeout": 10.0,
        "ollama_num_predict": 512,
        "ollama_temperature": 0.2,
    }
    base.update(overrides)
    return Settings(**base)


def _mock_client(responses: list[httpx.Response] | httpx.Response,
                 raise_exc: Exception | None = None) -> httpx.Client:
    """Build an httpx.Client with a MockTransport replaying *responses*.

    A single Response is returned for every request; a list is consumed in
    order (one per request).
    """
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if raise_exc is not None:
            raise raise_exc
        if isinstance(responses, httpx.Response):
            return responses
        if not responses:
            raise AssertionError("Mock transport received more requests than expected")
        return responses.pop(0)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    # Attach call log for assertions.
    client._test_calls = calls  # type: ignore[attr-defined]
    return client


def _generate_response(answer: str = "The answer.", model: str = "qwen3:1.7b",
                       eval_count: int = 42) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "response": answer,
            "thinking": "",          # think:false keeps this empty
            "done": True,
            "done_reason": "stop",
            "eval_count": eval_count,
        },
    )


SAMPLE_SOURCES = [
    {"source": "data/text_files/ml_intro.txt", "file_name": "ml_intro.txt",
     "file_type": "txt", "pages": []},
    {"source": "data/pdf/paper.pdf", "file_name": "paper.pdf",
     "file_type": "pdf", "pages": [3, 7]},
]

SAMPLE_CONTEXT = (
    "[Source 1: ml_intro.txt]\n"
    "Supervised learning uses labelled data to train models.\n\n"
    "---\n\n"
    "[Source 2: paper.pdf, page 3]\n"
    "Attention mechanisms compute weighted sums of value vectors."
)


# ===================================================== successful generation ==


class TestSuccessfulGeneration:
    def test_returns_generation_result(self):
        client = _mock_client(_generate_response("Answer text here."))
        service = OllamaService(settings=_settings(), client=client)
        result = service.generate_grounded_answer(
            "What is supervised learning?", SAMPLE_CONTEXT, SAMPLE_SOURCES
        )
        assert isinstance(result, GenerationResult)
        assert result.answer == "Answer text here."
        assert result.model == "qwen3:1.7b"
        assert result.eval_count == 42

    def test_answer_text_is_stripped(self):
        client = _mock_client(_generate_response("  padded answer  \n"))
        service = OllamaService(settings=_settings(), client=client)
        result = service.generate_grounded_answer("q", "ctx")
        assert result.answer == "padded answer"

    def test_sources_attached_unchanged(self):
        client = _mock_client(_generate_response("ok"))
        service = OllamaService(settings=_settings(), client=client)
        result = service.generate_grounded_answer(
            "q", SAMPLE_CONTEXT, SAMPLE_SOURCES
        )
        assert result.sources == SAMPLE_SOURCES
        assert result.sources[1]["pages"] == [3, 7]

    def test_sources_default_to_empty_list(self):
        client = _mock_client(_generate_response("ok"))
        service = OllamaService(settings=_settings(), client=client)
        result = service.generate_grounded_answer("q", SAMPLE_CONTEXT)
        assert result.sources == []

    def test_thinking_never_leaks_into_answer(self):
        # Even if the server ignores think:false, the answer must contain
        # ONLY the response field, never the thinking field.
        response = httpx.Response(200, json={
            "model": "qwen3:1.7b",
            "response": "The final answer.",
            "thinking": "chain of thought that must never appear",
            "done": True,
            "eval_count": 10,
        })
        client = _mock_client(response)
        service = OllamaService(settings=_settings(), client=client)
        result = service.generate_grounded_answer("q", SAMPLE_CONTEXT)
        assert "chain of thought" not in result.answer
        assert result.answer == "The final answer."


# ==================================================== request construction ==


class TestRequestConstruction:
    def test_question_included_in_prompt(self):
        client = _mock_client(_generate_response())
        service = OllamaService(settings=_settings(), client=client)
        service.generate_grounded_answer(
            "What is the attention mechanism?", SAMPLE_CONTEXT
        )
        body = json.loads(client._test_calls[0].read())
        assert "What is the attention mechanism?" in body["prompt"]

    def test_context_included_in_prompt(self):
        client = _mock_client(_generate_response())
        service = OllamaService(settings=_settings(), client=client)
        service.generate_grounded_answer("q", SAMPLE_CONTEXT)
        body = json.loads(client._test_calls[0].read())
        assert "Supervised learning uses labelled data" in body["prompt"]
        assert "Attention mechanisms compute weighted sums" in body["prompt"]
        assert "ml_intro.txt" in body["prompt"]
        assert "paper.pdf" in body["prompt"]

    def test_grounding_instructions_in_prompt(self):
        client = _mock_client(_generate_response())
        service = OllamaService(settings=_settings(), client=client)
        service.generate_grounded_answer("q", SAMPLE_CONTEXT)
        body = json.loads(client._test_calls[0].read())
        prompt = body["prompt"]
        # The four grounding rules from the spec.
        assert "ONLY the document context" in prompt
        assert "Do not invent facts" in prompt
        assert "do not contain enough information" in prompt
        assert "Source" in prompt  # citation instruction present

    def test_model_name_sent(self):
        client = _mock_client(_generate_response())
        service = OllamaService(settings=_settings(ollama_model="qwen3:1.7b"), client=client)
        service.generate_grounded_answer("q", SAMPLE_CONTEXT)
        body = json.loads(client._test_calls[0].read())
        assert body["model"] == "qwen3:1.7b"

    def test_think_false_sent(self):
        # Verified live: "think": false is what suppresses reasoning output.
        client = _mock_client(_generate_response())
        service = OllamaService(settings=_settings(), client=client)
        service.generate_grounded_answer("q", SAMPLE_CONTEXT)
        body = json.loads(client._test_calls[0].read())
        assert body["think"] is False
        assert body["stream"] is False

    def test_options_sent(self):
        client = _mock_client(_generate_response())
        service = OllamaService(settings=_settings(
            ollama_temperature=0.5, ollama_num_predict=256
        ), client=client)
        service.generate_grounded_answer("q", SAMPLE_CONTEXT)
        body = json.loads(client._test_calls[0].read())
        assert body["options"]["temperature"] == 0.5
        assert body["options"]["num_predict"] == 256

    def test_endpoint_is_api_generate(self):
        client = _mock_client(_generate_response())
        service = OllamaService(settings=_settings(), client=client)
        service.generate_grounded_answer("q", SAMPLE_CONTEXT)
        assert str(client._test_calls[0].url).endswith("/api/generate")


# ====================================================== empty context case ==


class TestEmptyContext:
    def test_empty_context_uses_placeholder_in_prompt(self):
        client = _mock_client(_generate_response())
        service = OllamaService(settings=_settings(), client=client)
        service.generate_grounded_answer("What is quantum physics?", "")
        body = json.loads(client._test_calls[0].read())
        assert "No relevant document context was found" in body["prompt"]

    def test_whitespace_context_uses_placeholder(self):
        client = _mock_client(_generate_response())
        service = OllamaService(settings=_settings(), client=client)
        service.generate_grounded_answer("q", "   \n\n  ")
        body = json.loads(client._test_calls[0].read())
        assert "No relevant document context was found" in body["prompt"]

    def test_none_context_uses_placeholder(self):
        client = _mock_client(_generate_response())
        service = OllamaService(settings=_settings(), client=client)
        service.generate_grounded_answer("q", None)  # type: ignore[arg-type]
        body = json.loads(client._test_calls[0].read())
        assert "No relevant document context was found" in body["prompt"]

    def test_empty_context_still_generates(self):
        # The call must go through to the model, not short-circuit locally â€”
        # the model is the single response authority (Phase 3 spec).
        client = _mock_client(_generate_response("I cannot answer from the docs."))
        service = OllamaService(settings=_settings(), client=client)
        result = service.generate_grounded_answer("q", "")
        assert result.answer == "I cannot answer from the docs."


# ====================================================== input validation ==


class TestInputValidation:
    def test_empty_question_raises(self):
        client = _mock_client(_generate_response())
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaGenerationError, match="Question must not be empty"):
            service.generate_grounded_answer("", SAMPLE_CONTEXT)

    def test_whitespace_question_raises(self):
        client = _mock_client(_generate_response())
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaGenerationError):
            service.generate_grounded_answer("   \n  ", SAMPLE_CONTEXT)


# ====================================================== connection errors ==


class TestConnectionErrors:
    def test_connection_refused_raises_unavailable(self):
        client = _mock_client(None, raise_exc=httpx.ConnectError("refused"))
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaUnavailableError, match="Cannot reach Ollama"):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)

    def test_connect_timeout_raises_unavailable(self):
        client = _mock_client(None, raise_exc=httpx.ConnectTimeout("timed out"))
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaUnavailableError):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)

    def test_read_timeout_raises_unavailable(self):
        client = _mock_client(None, raise_exc=httpx.ReadTimeout("timed out"))
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaUnavailableError):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)

    def test_pool_timeout_raises_unavailable(self):
        client = _mock_client(None, raise_exc=httpx.PoolTimeout("pool"))
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaUnavailableError):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)

    def test_unavailable_error_mentions_host(self):
        client = _mock_client(None, raise_exc=httpx.ConnectError("refused"))
        service = OllamaService(settings=_settings(
            ollama_host="http://localhost:99999"
        ), client=client)
        with pytest.raises(OllamaUnavailableError, match="localhost:99999"):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)


# ====================================================== model unavailable ==


class TestModelMissing:
    def test_404_not_found_raises_model_missing(self):
        response = httpx.Response(404, json={"error": "model 'qwen3:1.7b' not found"})
        client = _mock_client(response)
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaModelMissingError, match="not installed"):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)

    def test_model_missing_error_suggests_pull(self):
        response = httpx.Response(404, json={"error": "model 'qwen3:1.7b' not found"})
        client = _mock_client(response)
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaModelMissingError, match="ollama pull qwen3:1.7b"):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)

    def test_404_without_not_found_text_raises_generation_error(self):
        # A 404 that isn't a model-missing error falls through to the
        # generic generation error.
        response = httpx.Response(404, text="some other not found")
        client = _mock_client(response)
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaGenerationError, match="HTTP 404"):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)


# ====================================================== empty answer case ==


class TestEmptyAnswer:
    def test_empty_response_raises_generation_error(self):
        # Verified live: a low num_predict can make the model burn all
        # tokens on thinking and return an empty response string.
        response = httpx.Response(200, json={
            "model": "qwen3:1.7b",
            "response": "",
            "thinking": "all budget spent reasoning",
            "done": True,
            "done_reason": "length",
            "eval_count": 50,
        })
        client = _mock_client(response)
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaGenerationError, match="empty answer"):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)

    def test_whitespace_response_raises_generation_error(self):
        response = httpx.Response(200, json={
            "response": "   \n  ", "model": "qwen3:1.7b", "done": True,
        })
        client = _mock_client(response)
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaGenerationError, match="empty answer"):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)

    def test_missing_response_key_raises_generation_error(self):
        response = httpx.Response(200, json={"done": True})
        client = _mock_client(response)
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaGenerationError, match="empty answer"):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)


# ====================================================== server errors ==


class TestServerErrors:
    def test_http_500_raises_generation_error(self):
        response = httpx.Response(500, text="internal server error")
        client = _mock_client(response)
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaGenerationError, match="HTTP 500"):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)

    def test_non_json_body_raises_generation_error(self):
        response = httpx.Response(200, text="this is not json")
        client = _mock_client(response)
        service = OllamaService(settings=_settings(), client=client)
        with pytest.raises(OllamaGenerationError, match="non-JSON"):
            service.generate_grounded_answer("q", SAMPLE_CONTEXT)


# ====================================================== health check ==


class TestHealth:
    def test_health_ok_with_model(self):
        response = httpx.Response(200, json={
            "models": [{"name": "qwen3:1.7b"}, {"name": "llama3:8b"}]
        })
        client = _mock_client(response)
        service = OllamaService(settings=_settings(), client=client)
        health = service.health()
        assert health["available"] is True
        assert health["model_ready"] is True
        assert "qwen3:1.7b" in health["models"]
        assert "llama3:8b" in health["models"]

    def test_health_ok_model_missing(self):
        response = httpx.Response(200, json={"models": [{"name": "llama3:8b"}]})
        client = _mock_client(response)
        service = OllamaService(settings=_settings(), client=client)
        health = service.health()
        assert health["available"] is True
        assert health["model_ready"] is False

    def test_health_unavailable(self):
        client = _mock_client(None, raise_exc=httpx.ConnectError("refused"))
        service = OllamaService(settings=_settings(), client=client)
        health = service.health()
        assert health["available"] is False
        assert health["model_ready"] is False
        assert "error" in health

    def test_health_never_raises(self):
        client = _mock_client(None, raise_exc=httpx.ReadTimeout("timeout"))
        service = OllamaService(settings=_settings(), client=client)
        health = service.health()  # must not raise
        assert health["available"] is False


# ====================================================== singleton ==


class TestSingleton:
    def test_get_ollama_service_returns_same_instance(self, monkeypatch):
        from app.services import ollama_service as mod
        monkeypatch.setattr(mod, "_service", None)
        s1 = mod.get_ollama_service()
        s2 = mod.get_ollama_service()
        assert s1 is s2
        # Reset so later tests get a fresh instance.
        monkeypatch.setattr(mod, "_service", None)
