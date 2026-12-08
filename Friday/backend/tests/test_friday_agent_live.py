"""Live integration tests for FridayAgent with real Ollama qwen3:1.7b.

These tests require:
  - Ollama running at http://localhost:11434
  - qwen3:1.7b model pulled and available
  - Real API calls to Ollama

Tests verify:
  - End-to-end question answering with RAG context
  - Thinking suppression (no chain-of-thought in output)
  - Source reference preservation
  - Empty context handling
  - Actual answer generation
"""

from __future__ import annotations

import pytest

from app.agent.friday_agent import AnswerResult, FridayAgent
from app.core.config import Settings


@pytest.mark.live
class TestFridayAgentLive:
    """Live tests with real Ollama qwen3:1.7b."""

    @pytest.fixture
    async def agent(self):
        """Create a FridayAgent with real Ollama backend."""
        settings = Settings(
            ollama_host="http://localhost:11434",
            ollama_model="qwen3:1.7b",
            ollama_temperature=0.2,
            ollama_timeout=180,
        )
        agent = FridayAgent(settings)
        await agent._ensure_initialized()
        return agent

    @pytest.mark.asyncio
    async def test_basic_grounded_answer(self, agent):
        """Test that FridayAgent generates a grounded answer with context."""
        question = "What is supervised learning?"
        context = """\
Supervised learning is a type of machine learning where the algorithm \
learns from labeled data. The algorithm is trained using pairs of input \
and correct output values. This approach is widely used in classification \
and regression tasks."""
        sources = [
            {"file_name": "ml_intro.txt", "file_type": "txt", "pages": [1]},
        ]

        result = await agent.answer_question(question, context, sources)

        assert isinstance(result, AnswerResult)
        assert result.text  # Non-empty answer
        assert len(result.text) > 20  # Reasonable length
        assert len(result.sources) == 1
        assert result.sources[0].file_name == "ml_intro.txt"
        assert result.model == "qwen3:1.7b"

    @pytest.mark.asyncio
    async def test_thinking_suppression(self, agent):
        """Test that thinking (chain-of-thought) is suppressed.

        qwen3:1.7b is a thinking model. With thinking_enable=False,
        the response should contain the answer without intermediate
        reasoning or <thinking> tags.
        """
        question = "What is 2 + 2?"
        context = "Basic arithmetic: 2 + 2 equals 4."

        result = await agent.answer_question(question, context, [])

        # Verify no thinking markers in the answer
        assert "<think" not in result.text.lower()
        assert "thinking:" not in result.text.lower()
        # Answer should be concise (not filled with reasoning)
        assert len(result.text) < 500  # Reasonable upper bound

    @pytest.mark.asyncio
    async def test_empty_context_handling(self, agent):
        """Test that the agent handles empty context gracefully."""
        question = "What is supervised learning?"
        context = ""  # Empty

        result = await agent.answer_question(question, context, [])

        assert isinstance(result, AnswerResult)
        # Agent should state that context is insufficient
        assert result.text
        # Should mention lack of context or refuse to answer
        lower_text = result.text.lower()
        # Either states insufficient context, or generic "I cannot" response
        possible_responses = [
            "context does not contain",
            "not contain",
            "insufficient",
            "no context",
            "cannot answer",
            "no information",
        ]
        assert any(phrase in lower_text for phrase in possible_responses)

    @pytest.mark.asyncio
    async def test_source_preservation(self, agent):
        """Test that sources are preserved in the result."""
        question = "What is machine learning?"
        context = "Machine learning is a subset of artificial intelligence."
        sources = [
            {"file_name": "ai.pdf", "file_type": "pdf", "pages": [1, 2, 3]},
            {"file_name": "ml_notes.txt", "file_type": "txt", "pages": [5]},
        ]

        result = await agent.answer_question(question, context, sources)

        assert len(result.sources) == 2
        assert result.sources[0].file_name == "ai.pdf"
        assert result.sources[0].file_type == "pdf"
        assert result.sources[0].pages == [1, 2, 3]
        assert result.sources[1].file_name == "ml_notes.txt"
        assert result.sources[1].pages == [5]

    @pytest.mark.asyncio
    async def test_multiple_sources_context(self, agent):
        """Test with multiple sources in the context."""
        question = "What is neural networks?"
        context = """\
Neural networks are computational models inspired by biological neural networks.
They consist of interconnected nodes that process information.
Deep learning uses neural networks with multiple layers."""
        sources = [
            {"file_name": "nn_basics.txt", "file_type": "txt", "pages": [1]},
            {"file_name": "deep_learning.pdf", "file_type": "pdf", "pages": [10]},
        ]

        result = await agent.answer_question(question, context, sources)

        assert isinstance(result, AnswerResult)
        assert result.text
        assert len(result.sources) == 2

    @pytest.mark.asyncio
    async def test_contextual_answer_quality(self, agent):
        """Test that the answer is contextually appropriate."""
        question = "According to the context, what is Python?"
        context = "Python is a high-level programming language known for its simplicity and readability."

        result = await agent.answer_question(question, context, [])

        # Answer should reference the context (Python as language)
        lower_text = result.text.lower()
        assert "python" in lower_text or "language" in lower_text or "programming" in lower_text

    @pytest.mark.asyncio
    async def test_respects_context_boundary(self, agent):
        """Test that the agent doesn't invent facts outside the context."""
        question = "What year was the first moon landing?"
        context = "This document is about machine learning, not space exploration."

        result = await agent.answer_question(question, context, [])

        # Agent should refuse to answer (since context doesn't have this info)
        lower_text = result.text.lower()
        possible_refusals = [
            "context does not contain",
            "not found",
            "insufficient",
            "cannot",
            "no information",
        ]
        assert any(phrase in lower_text for phrase in possible_refusals)

    @pytest.mark.asyncio
    async def test_response_extraction_clean(self, agent):
        """Test that response text extraction produces clean output."""
        question = "What is the capital of France?"
        context = "The capital of France is Paris, known for the Eiffel Tower."

        result = await agent.answer_question(question, context, [])

        # Response should be properly extracted without formatting artifacts
        assert result.text  # Non-empty
        assert not result.text.startswith(" ")  # No leading whitespace
        assert not result.text.endswith(" \n")  # No excessive trailing whitespace

    @pytest.mark.asyncio
    async def test_handles_long_context(self, agent):
        """Test that the agent handles reasonably long context."""
        question = "What is the main topic discussed?"
        # Create a moderately long context
        context = " ".join(
            [
                "Machine learning is a subset of artificial intelligence.",
                "It enables computers to learn from data without explicit programming.",
                "Common applications include image recognition, natural language processing, and recommendation systems.",
                "Supervised learning uses labeled data, while unsupervised learning finds patterns in unlabeled data.",
            ]
            * 2
        )

        result = await agent.answer_question(question, context, [])

        assert isinstance(result, AnswerResult)
        assert result.text  # Should generate an answer
