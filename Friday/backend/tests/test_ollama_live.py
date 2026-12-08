"""LIVE integration tests against a running local Ollama.

These tests require:
  * Ollama running at http://localhost:11434
  * Model qwen3:1.7b pulled

Run with:
    cd Friday/backend
    uv run pytest tests/test_ollama_live.py -m live -v

They are marked ``live`` and are deselected by default.
"""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.services.ollama_service import (
    GenerationResult,
    OllamaService,
)

pytestmark = pytest.mark.live

LIVE_HOST = "http://localhost:11434"
LIVE_MODEL = "qwen3:1.7b"


def _live_settings() -> Settings:
    return Settings(
        ollama_host=LIVE_HOST,
        ollama_model=LIVE_MODEL,
        ollama_timeout=300.0,
        ollama_num_predict=1024,
    )


@pytest.fixture(scope="module")
def live_service() -> OllamaService:
    return OllamaService(settings=_live_settings())


SAMPLE_CONTEXT = (
    "[Source 1: ml_intro.txt]\n"
    "Machine learning is a field of artificial intelligence where systems "
    "learn patterns from data. Supervised learning uses labelled examples: "
    "each training input comes with the correct output, and the model "
    "learns to map inputs to outputs.\n\n"
    "---\n\n"
    "[Source 2: ml_intro.txt]\n"
    "Unsupervised learning finds structure in data without labels, for "
    "example clustering similar customers together."
)

SAMPLE_SOURCES = [
    {"source": "data/text_files/ml_intro.txt", "file_name": "ml_intro.txt",
     "file_type": "txt", "pages": []},
]


class TestLiveOllama:
    def test_health_reports_available_and_model_ready(self, live_service):
        health = live_service.health()
        assert health["available"] is True, "Ollama is not running â€” start it first"
        assert health["model_ready"] is True, (
            f"qwen3:1.7b not found. Installed: {health['models']}. "
            "Run: ollama pull qwen3:1.7b"
        )

    def test_grounded_answer_generated(self, live_service):
        result = live_service.generate_grounded_answer(
            "What is supervised learning?", SAMPLE_CONTEXT, SAMPLE_SOURCES
        )
        assert isinstance(result, GenerationResult)
        assert len(result.answer) > 10
        assert result.model == LIVE_MODEL
        assert result.eval_count > 0

    def test_answer_mentions_source(self, live_service):
        result = live_service.generate_grounded_answer(
            "What is supervised learning?", SAMPLE_CONTEXT, SAMPLE_SOURCES
        )
        # The grounding prompt requires (Source n) citations â€” the answer
        # should reference the source label when it uses the context.
        assert "Source 1" in result.answer or "ml_intro" in result.answer

    def test_sources_preserved_in_result(self, live_service):
        result = live_service.generate_grounded_answer(
            "What is supervised learning?", SAMPLE_CONTEXT, SAMPLE_SOURCES
        )
        assert result.sources == SAMPLE_SOURCES
        assert result.sources[0]["file_name"] == "ml_intro.txt"

    def test_empty_context_says_insufficient(self, live_service):
        result = live_service.generate_grounded_answer(
            "What is the airspeed velocity of an unladen swallow?", "", []
        )
        # Per the prompt rules the model must clearly state insufficiency.
        lowered = result.answer.lower()
        assert (
            "not contain" in lowered
            or "do not contain" in lowered
            or "insufficient" in lowered
            or "no relevant" in lowered
        ), f"Unexpected answer for empty context: {result.answer[:200]}"

    def test_answer_contains_no_thinking_leak(self, live_service):
        result = live_service.generate_grounded_answer(
            "What is supervised learning?", SAMPLE_CONTEXT, SAMPLE_SOURCES
        )
        # Thinking-mode leakage would show reasoning markers.
        assert "Okay, so" not in result.answer
        assert "Let me think" not in result.answer
